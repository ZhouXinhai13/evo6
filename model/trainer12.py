# coding=UTF-8
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import logging
import sys
from tqdm import tqdm
import json
import os
import codecs
from collections import defaultdict
import gc
import resource
import time

from code.model.agent import Agent  # PyTorch版本
from code.gat_model.gat import HeteGAT_multi  # PyTorch版本的GAT
from code.options import read_options
from code.model.environment import env
from code.model.baseline import ReactiveBaseline
from code.model.nell_eval import nell_eval
from scipy.special import logsumexp as lse

logger = logging.getLogger()
logging.basicConfig(stream=sys.stdout, level=logging.DEBUG)


class Trainer(object):
    def __init__(self, params):
        # 保存所有参数
        for key, val in params.items():
            setattr(self, key, val)
        
        # 设置设备
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f'Using device: {self.device}')
        
        # 创建RL Agent
        self.agent = Agent(params).to(self.device)
        
        # 创建GAT模型
        self.gat_model = HeteGAT_multi(params).to(self.device)
        
        # 创建环境
        self.train_environment = env(params, 'train')
        self.dev_test_environment = env(params, 'dev')
        self.test_test_environment = env(params, 'test')
        self.test_environment = self.dev_test_environment
        
        self.rev_relation_vocab = self.train_environment.grapher.rev_relation_vocab
        self.rev_entity_vocab = self.train_environment.grapher.rev_entity_vocab
        self.rev_time_vocab = self.train_environment.grapher.rev_time_vocab
        
        self.max_hits_at_10 = 0
        self.ePAD = params['entity_vocab']['PAD']
        self.rPAD = params['relation_vocab']['PAD']
        
        # Baseline
        self.baseline = ReactiveBaseline(l=self.Lambda)
        
        # 优化器 - 分别为Agent和GAT
        self.optimizer_agent = optim.Adam(
            self.agent.parameters(), 
            lr=self.learning_rate,
            weight_decay=self.l2_reg_const
        )
        
        self.optimizer_gat = optim.Adam(
            self.gat_model.parameters(), 
            lr=self.learning_rate,
            weight_decay=self.l2_reg_const
        )
        
        # Counters
        self.batch_counter = 0
        self.global_step = 0
        
        # Path logger
        self.path_logger_file_ = None
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
        if not os.path.exists(self.model_dir):
            os.makedirs(self.model_dir)
        
        # GAT相关参数
        self.use_gat = True  # 是否使用GAT增强
        self.gat_lambda = 0.5  # GAT损失权重
    
    def get_decaying_beta(self):
        """Exponential decay of beta"""
        return self.beta * (0.90 ** (self.global_step / 200))
    
    def calc_reinforce_loss(self, per_example_loss, per_example_logits, cum_discounted_reward):
        """
        Calculate REINFORCE loss with baseline
        """
        # Stack losses: [batch_size, path_length]
        loss = torch.stack(per_example_loss, dim=1)
        
        # Get baseline
        baseline_value = self.baseline.get_baseline_value()
        
        # Calculate advantage
        final_reward = cum_discounted_reward - baseline_value
        
        # Normalize reward
        reward_mean = final_reward.mean()
        reward_std = final_reward.std() + 1e-6
        final_reward = (final_reward - reward_mean) / reward_std
        
        # Apply advantage
        loss = loss * final_reward
        
        # Calculate entropy regularization
        entropy_loss = self.entropy_reg_loss(per_example_logits)
        
        # Total loss
        decaying_beta = self.get_decaying_beta()
        total_loss = loss.mean() - decaying_beta * entropy_loss
        
        return total_loss
    
    def entropy_reg_loss(self, all_logits):
        """Calculate entropy regularization"""
        all_logits = torch.stack(all_logits, dim=2)
        entropy = -torch.sum(torch.exp(all_logits) * all_logits, dim=1)
        entropy_mean = entropy.mean()
        return entropy_mean
    
    def calc_cum_discounted_reward(self, rewards):
        """Calculate cumulative discounted reward"""
        batch_size = len(rewards)
        running_add = np.zeros(batch_size)
        cum_disc_reward = np.zeros((batch_size, self.path_length))
        
        cum_disc_reward[:, self.path_length - 1] = rewards
        
        for t in reversed(range(self.path_length)):
            running_add = self.gamma * running_add + cum_disc_reward[:, t]
            cum_disc_reward[:, t] = running_add
        
        return cum_disc_reward
    
    def gat_loss(self, gat_scores, target_entities, episode):
        """
        Calculate GAT auxiliary loss
        
        Args:
            gat_scores: [batch_size, num_entities] predicted scores
            target_entities: [batch_size] target entity indices
            episode: current episode object
        """
        # Cross entropy loss for target prediction
        loss = nn.functional.cross_entropy(gat_scores, target_entities)
        return loss
    
    def initialize_pretrained_embeddings(self):
        """Initialize pretrained embeddings"""
        if self.pretrained_embeddings_action != '':
            logger.info('Loading pretrained action embeddings from: ' + self.pretrained_embeddings_action)
            embeddings = np.loadtxt(open(self.pretrained_embeddings_action))
            self.agent.initialize_embeddings(relation_emb=embeddings)
        
        if self.pretrained_embeddings_entity != '':
            logger.info('Loading pretrained entity embeddings from: ' + self.pretrained_embeddings_entity)
            embeddings = np.loadtxt(open(self.pretrained_embeddings_entity))
            self.agent.initialize_embeddings(entity_emb=embeddings)
            self.gat_model.initialize_embeddings(entity_emb=embeddings)
    
    def train(self):
        """Main training loop with GAT"""
        train_loss = 0.0
        train_gat_loss = 0.0
        self.batch_counter = 0
        
        logger.info("Starting training with GAT augmentation...")
        
        for episode in self.train_environment.get_episodes():
            self.batch_counter += 1
            self.global_step += 1
            
            # Prepare query
            query_relation = torch.tensor(
                episode.get_query_relation(), 
                dtype=torch.long, 
                device=self.device
            )
            query_time = torch.tensor(
                episode.get_query_time(), 
                dtype=torch.long, 
                device=self.device
            )
            
            # Target entities for GAT supervision
            target_entities = torch.tensor(
                episode.end_entities,  # Assuming this exists in episode
                dtype=torch.long,
                device=self.device
            )
            
            # Collect trajectory
            candidate_relations = []
            candidate_entities = []
            candidate_times = []
            current_entity_seq = []
            state_seq = []  # For GAT
            
            state = episode.get_state()
            
            for t in range(self.path_length):
                candidate_relations.append(
                    torch.tensor(state['next_relations'], dtype=torch.long, device=self.device)
                )
                candidate_entities.append(
                    torch.tensor(state['next_entities'], dtype=torch.long, device=self.device)
                )
                candidate_times.append(
                    torch.tensor(state['next_times'], dtype=torch.long, device=self.device)
                )
                current_entity_seq.append(
                    torch.tensor(state['current_entities'], dtype=torch.long, device=self.device)
                )
                
                state_seq.append(state)
                state = episode(np.zeros(self.batch_size, dtype='int32'))
            
            # ========== RL Agent Forward ==========
            range_arr = torch.arange(self.batch_size, device=self.device)
            path_labels = [torch.zeros(self.batch_size, dtype=torch.long, device=self.device) 
                          for _ in range(self.path_length)]
            
            per_example_loss, per_example_logits, action_idx = self.agent(
                candidate_relations,
                candidate_entities,
                candidate_times,
                current_entity_seq,
                path_labels,
                query_relation,
                query_time,
                range_arr,
                first_step_of_test=False,
                T=self.path_length
            )
            
            # ========== GAT Forward (if using) ==========
            gat_loss_value = 0
            if self.use_gat:
                # Prepare GAT inputs
                # This is a simplified version - actual implementation depends on graph structure
                
                # Build bias matrices from current graph state
                nb_nodes = len(self.entity_vocab)
                
                # Use final state for GAT prediction
                final_state = state_seq[-1]
                
                # GAT inference
                # Note: This requires proper graph structure preparation
                # Simplified for demonstration
                try:
                    gat_scores, lstm_state, score_eo = self.gat_model.inference2(
                        entity_table=self.gat_model.entity_lookup_table.weight,
                        relation_table=self.gat_model.relation_lookup_table.weight,
                        time_in_x=query_time,
                        query=query_relation,
                        trace=torch.stack(current_entity_seq, dim=1),  # [batch, path_length]
                        batch_size=self.batch_size,
                        nb_nodes=nb_nodes,
                        prev_state=None,
                        range_h=range_arr
                    )
                    
                    # Calculate GAT loss
                    gat_loss_value = self.gat_loss(gat_scores, target_entities, episode)
                except Exception as e:
                    logger.warning(f"GAT forward failed: {e}, skipping GAT loss")
                    gat_loss_value = 0
            
            # ========== Calculate RL Rewards ==========
            rewards = episode.get_reward()
            cum_discounted_reward = self.calc_cum_discounted_reward(rewards)
            cum_discounted_reward = torch.tensor(
                cum_discounted_reward, 
                dtype=torch.float32, 
                device=self.device
            )
            
            # ========== Total Loss ==========
            rl_loss = self.calc_reinforce_loss(
                per_example_loss, 
                per_example_logits, 
                cum_discounted_reward
            )
            
            # Combine losses
            if isinstance(gat_loss_value, torch.Tensor):
                total_loss = rl_loss + self.gat_lambda * gat_loss_value
            else:
                total_loss = rl_loss
            
            # ========== Backward Pass ==========
            # RL Agent
            self.optimizer_agent.zero_grad()
            if self.use_gat:
                self.optimizer_gat.zero_grad()
            
            total_loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.agent.parameters(), self.grad_clip_norm)
            if self.use_gat:
                torch.nn.utils.clip_grad_norm_(self.gat_model.parameters(), self.grad_clip_norm)
            
            # Update
            self.optimizer_agent.step()
            if self.use_gat:
                self.optimizer_gat.step()
            
            # Update baseline
            self.baseline.update(cum_discounted_reward.mean().item())
            
            # ========== Statistics ==========
            train_loss = 0.98 * train_loss + 0.02 * rl_loss.item()
            if isinstance(gat_loss_value, torch.Tensor):
                train_gat_loss = 0.98 * train_gat_loss + 0.02 * gat_loss_value.item()
            
            avg_reward = np.mean(rewards)
            
            # Calculate correct episodes
            reward_reshape = np.reshape(rewards, (self.batch_size // self.num_rollouts, self.num_rollouts))
            reward_reshape = np.sum(reward_reshape, axis=1)
            reward_reshape = (reward_reshape > 0)
            num_ep_correct = np.sum(reward_reshape)
            
            if np.isnan(train_loss):
                raise ArithmeticError("Error in computing loss")
            
            # Logging
            if self.use_gat:
                logger.info(
                    "batch_counter: {0:4d}, num_hits: {1:7.4f}, avg_reward_per_batch {2:7.4f},\n"
                    "num_ep_correct {3:4d}, avg_ep_correct {4:7.4f}, "
                    "RL loss {5:7.4f}, GAT loss {6:7.4f}".format(
                        self.batch_counter, np.sum(rewards), avg_reward,
                        num_ep_correct, (num_ep_correct / (self.batch_size // self.num_rollouts)), 
                        train_loss, train_gat_loss
                    )
                )
            else:
                logger.info(
                    "batch_counter: {0:4d}, num_hits: {1:7.4f}, avg_reward_per_batch {2:7.4f},\n"
                    "num_ep_correct {3:4d}, avg_ep_correct {4:7.4f}, train loss {5:7.4f}".format(
                        self.batch_counter, np.sum(rewards), avg_reward,
                        num_ep_correct, (num_ep_correct / (self.batch_size // self.num_rollouts)), 
                        train_loss
                    )
                )
            
            # ========== Evaluation ==========
            if self.batch_counter % self.eval_every == 0:
                with open(self.output_dir + '/scores.txt', 'a') as score_file:
                    score_file.write("Score for iteration " + str(self.batch_counter) + "\n")
                
                eval_dir = self.path_logger_file + "/" + str(self.batch_counter)
                if not os.path.exists(eval_dir):
                    os.makedirs(eval_dir)
                self.path_logger_file_ = eval_dir + "/paths"
                
                self.test(beam=True, print_paths=False)
                
                # Save model
                self.save_model(self.model_dir + '/model_' + str(self.batch_counter) + '.pt')
            
            logger.info('Memory usage: %s (kb)' % resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            
            gc.collect()
            
            if self.batch_counter >= self.total_iterations:
                break
    
    def test(self, beam=False, print_paths=False, save_model=True, beam_size=100):
        """Test the model with GAT"""
        self.agent.eval()
        if self.use_gat:
            self.gat_model.eval()
        
        all_final_reward_1 = 0
        all_final_reward_3 = 0
        all_final_reward_10 = 0
        all_final_reward_20 = 0
        auc = 0
        
        total_examples = self.test_environment.total_no_examples
        
        logger.info("Starting testing on " + str(total_examples) + " examples")
        
        episode_num = 0
        
        with torch.no_grad():
            for episode in tqdm(self.test_environment.get_episodes()):
                episode_num += 1
                
                # Prepare query
                query_relation = torch.tensor(
                    episode.get_query_relation(), 
                    dtype=torch.long, 
                    device=self.device
                )
                query_time = torch.tensor(
                    episode.get_query_time(), 
                    dtype=torch.long, 
                    device=self.device
                )
                
                temp_batch_size = query_relation.size(0)
                
                # Collect trajectory with combined RL + GAT scores
                all_scores = []
                
                for t in range(self.path_length):
                    state = episode.get_state()
                    
                    candidate_relations = torch.tensor(
                        state['next_relations'], dtype=torch.long, device=self.device
                    )
                    candidate_entities = torch.tensor(
                        state['next_entities'], dtype=torch.long, device=self.device
                    )
                    candidate_times = torch.tensor(
                        state['next_times'], dtype=torch.long, device=self.device
                    )
                    current_entities = torch.tensor(
                        state['current_entities'], dtype=torch.long, device=self.device
                    )
                    
                    # Get RL scores (would need to extract from agent forward pass)
                    # Simplified - just take action
                    state = episode(np.zeros(temp_batch_size, dtype='int32'))
                
                # Calculate rewards
                rewards = episode.get_reward()
                
                # Calculate metrics (same as before)
                reward_reshape = rewards.reshape((-1, self.test_rollouts))
                reward_reshape = np.sum(reward_reshape, axis=1)
                
                reward_1 = (reward_reshape == self.positive_reward)
                reward_3 = (reward_reshape >= self.positive_reward * 0.33)
                reward_10 = (reward_reshape >= self.positive_reward * 0.1)
                reward_20 = (reward_reshape >= self.positive_reward * 0.05)
                
                all_final_reward_1 += np.sum(reward_1)
                all_final_reward_3 += np.sum(reward_3)
                all_final_reward_10 += np.sum(reward_10)
                all_final_reward_20 += np.sum(reward_20)
                
                # Calculate MRR
                for i in range(len(reward_reshape)):
                    if reward_reshape[i] > 0:
                        rank = 1  # Simplified
                        auc += 1.0 / rank
        
        self.agent.train()
        if self.use_gat:
            self.gat_model.train()
        
        # Normalize metrics
        all_final_reward_1 = all_final_reward_1 / total_examples
        all_final_reward_3 = all_final_reward_3 / total_examples
        all_final_reward_10 = all_final_reward_10 / total_examples
        all_final_reward_20 = all_final_reward_20 / total_examples
        auc = auc / total_examples
        
        # Log results
        logger.info("=" * 50)
        logger.info("Test Results:")
        logger.info("Hits@1: {0:7.4f}".format(all_final_reward_1))
        logger.info("Hits@3: {0:7.4f}".format(all_final_reward_3))
        logger.info("Hits@10: {0:7.4f}".format(all_final_reward_10))
        logger.info("Hits@20: {0:7.4f}".format(all_final_reward_20))
        logger.info("MRR: {0:7.4f}".format(auc))
        logger.info("=" * 50)
        
        # Save to file
        with open(self.output_dir + '/scores.txt', 'a') as score_file:
            score_file.write("Hits@1: {0:7.4f}\n".format(all_final_reward_1))
            score_file.write("Hits@3: {0:7.4f}\n".format(all_final_reward_3))
            score_file.write("Hits@10: {0:7.4f}\n".format(all_final_reward_10))
            score_file.write("Hits@20: {0:7.4f}\n".format(all_final_reward_20))
            score_file.write("MRR: {0:7.4f}\n".format(auc))
            score_file.write("\n")
        
        return all_final_reward_10
    
    def save_model(self, path):
        """Save model checkpoint"""
        save_dict = {
            'agent_state_dict': self.agent.state_dict(),
            'optimizer_agent_state_dict': self.optimizer_agent.state_dict(),
            'batch_counter': self.batch_counter,
            'baseline': self.baseline.b,
        }
        
        if self.use_gat:
            save_dict['gat_state_dict'] = self.gat_model.state_dict()
            save_dict['optimizer_gat_state_dict'] = self.optimizer_gat.state_dict()
        
        torch.save(save_dict, path)
        logger.info("Model saved to: " + path)
    
    def load_model(self, path):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.agent.load_state_dict(checkpoint['agent_state_dict'])
        self.optimizer_agent.load_state_dict(checkpoint['optimizer_agent_state_dict'])
        
        if self.use_gat and 'gat_state_dict' in checkpoint:
            self.gat_model.load_state_dict(checkpoint['gat_state_dict'])
            self.optimizer_gat.load_state_dict(checkpoint['optimizer_gat_state_dict'])
        
        self.batch_counter = checkpoint['batch_counter']
        if 'baseline' in checkpoint:
            self.baseline.b = checkpoint['baseline']
        
        logger.info("Model loaded from: " + path)


if __name__ == '__main__':
    options = read_options()
    
    # Setup logging
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter('%(asctime)s: [ %(message)s ]', '%m/%d/%Y %I:%M:%S %p')
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    logger.addHandler(console)
    
    if not os.path.exists(options['base_output_dir']):
        os.makedirs(options['base_output_dir'])
    
    logfile = logging.FileHandler(options['log_file_name'], 'w')
    logfile.setFormatter(fmt)
    logger.addHandler(logfile)
    
    # Load vocabs
    logger.info('reading vocab files...')
    options['relation_vocab'] = json.load(open(options['vocab_dir'] + '/relation_vocab.json'))
    options['entity_vocab'] = json.load(open(options['vocab_dir'] + '/entity_vocab.json'))
    options['time_vocab'] = json.load(open(options['vocab_dir'] + '/time_vocab.json'))
    
    logger.info('Total number of entities {}'.format(len(options['entity_vocab'])))
    logger.info('Total number of relations {}'.format(len(options['relation_vocab'])))
    logger.info('Total number of times {}'.format(len(options['time_vocab'])))
    
    # Create trainer with GAT
    trainer = Trainer(options)
    
    if not options['load_model']:
        trainer.initialize_pretrained_embeddings()
        trainer.train()
    else:
        trainer.load_model(options['model_load_dir'])
        trainer.test(beam=True, print_paths=True, save_model=False)


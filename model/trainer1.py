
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

from code.model.agent import Agent
from code.options import read_options
from code.model.environment import env
from code.model.baseline import ReactiveBaseline
from code.model.nell_eval import nell_eval
from scipy.special import logsumexp as lse
# 或者只隐藏特定模块的 WARNING
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)



class Trainer(object):
    def __init__(self, params):
        # 保存所有参数
        for key, val in params.items():
            setattr(self, key, val)
        
        # ========== 任务类型配置 ==========
        self.task_type = params.get('task_type', 'entity')
        self.entity_weight = params.get('entity_weight', 1.0)
        self.relation_weight = params.get('relation_weight', 1.0)
        
        # 设置设备
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f'Using device: {self.device}')
        logger.info(f'Task type: {self.task_type}')
        
        # 创建模型
        self.agent = Agent(params).to(self.device)
        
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
                # ✅✅ 添加这些行：创建 ID 到名字的反向映射
        self.id2entity = {v: k for k, v in self.entity_vocab.items()}
        self.id2relation = {v: k for k, v in self.relation_vocab.items()}
        self.id2time = {v: k for k, v in self.time_vocab.items()}
        # ========== ✅ 新增: 构建 all_answers 映射 ==========
        self._build_all_answers_mapping(params)
        
        # Baseline
        self.baseline = ReactiveBaseline(l=self.Lambda)
        
        # Optimizer
        self.optimizer = optim.Adam(
            self.agent.parameters(), 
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
    
    def _build_all_answers_mapping(self, params):
        """
        ✅ 新增方法: 预先构建所有正确答案的映射
        用于 Filtered 评估
        """
        logger.info("Building all_answers mapping for filtered evaluation...")
        
        self.all_answers_dict = defaultdict(set)
        
        # 读取所有数据集 (train/dev/test)
        data_dir = params['data_input_dir']
        entity_vocab = params['entity_vocab']
        relation_vocab = params['relation_vocab']
        
        for split in ['train.txt', 'dev.txt', 'test.txt']:
            file_path = os.path.join(data_dir, split)
            if not os.path.exists(file_path):
                continue
            
            with open(file_path, 'r') as f:
                for line in f:
                    parts = line.strip().split('\t')
                    if len(parts) < 3:
                        continue
                    
                    e1 = entity_vocab.get(parts[0], entity_vocab['PAD'])
                    rel = relation_vocab.get(parts[1], relation_vocab['PAD'])
                    e2 = entity_vocab.get(parts[2], entity_vocab['PAD'])
                    
                    # 存储: (头实体, 关系) -> 所有正确尾实体
                    self.all_answers_dict[(e1, rel)].add(e2)
        
        logger.info(f"Built all_answers mapping with {len(self.all_answers_dict)} unique queries")
    
    def get_decaying_beta(self):
        """Exponential decay of beta"""
        return self.beta * (0.90 ** (self.global_step / 200))
    
    def calc_reinforce_loss(self, per_example_loss, per_example_logits, cum_discounted_reward):
        """Calculate REINFORCE loss with baseline"""
        # Stack losses: [batch_size, path_length]
        loss = torch.stack(per_example_loss, dim=1)
        
        # Get baseline
        baseline_value = self.baseline.get_baseline_value()
        
        # Calculate advantage
        final_reward = cum_discounted_reward - baseline_value
        
        # ========== ✅ 改进: 更稳健的奖励标准化 ==========
        reward_mean = final_reward.mean()
        reward_std = final_reward.std()
        
        # 只在标准差足够大时才标准化
        if reward_std > 1e-3:
            final_reward = (final_reward - reward_mean) / (reward_std + 1e-6)
        else:
            # 如果所有奖励都相同(std接近0),只做中心化
            final_reward = final_reward - reward_mean
            if self.batch_counter % 100 == 0:
                logger.warning(f"Reward std too small ({reward_std:.6f}), skip normalization")
        
        # Apply advantage to loss
        loss = loss * final_reward.unsqueeze(1)
        
        # Calculate entropy regularization
        entropy_loss = self.entropy_reg_loss(per_example_logits)
        
        # Total loss
        decaying_beta = self.get_decaying_beta()
        total_loss = loss.mean() - decaying_beta * entropy_loss
        
        return total_loss
    
    def entropy_reg_loss(self, all_logits):
        """Calculate entropy regularization"""
        # Stack: [batch_size, max_actions, path_length]
        all_logits = torch.stack(all_logits, dim=2)
        
        # Entropy: -sum(p * log(p))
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
    
    def train(self):
        """Main training loop - 支持双任务"""
        train_loss = 0.0
        self.batch_counter = 0
        
        logger.info("Starting training...")
        
        for episode in self.train_environment.get_episodes():
            self.batch_counter += 1
            self.global_step += 1
            
            # 获取任务类型
            task_type = episode.get_task_type()
            
            # 获取目标实体 (关系预测时需要)
            target_entity = None
            if task_type == 'relation':
                target_entity_np = episode.get_target_entity()
                if target_entity_np is not None:
                    target_entity = torch.tensor(
                        target_entity_np,
                        dtype=torch.long,
                        device=self.device
                    )
            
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
            
            # Collect trajectory
            candidate_relations = []
            candidate_entities = []
            candidate_times = []
            current_entity_seq = []
            all_actions = []
            
            state = episode.get_state()
            range_arr = torch.arange(self.batch_size, device=self.device)
            
            # Rollout 循环
            for t in range(self.path_length):
                # Collect current state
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
                
                with torch.no_grad():
                    _, step_logits, step_action = self.agent(
                        [candidate_relations[-1]],
                        [candidate_entities[-1]],
                        [candidate_times[-1]],
                        [current_entity_seq[-1]],
                        [None],
                        query_relation,
                        query_time,
                        range_arr,
                        first_step_of_test=False,
                        T=1,
                        task_type=task_type,
                        target_entity=target_entity
                    )
                    
                    if isinstance(step_action, list):
                        action_idx = step_action[0]
                    else:
                        action_idx = step_action
                    
                    all_actions.append(action_idx)
                
                # Take action in environment
                state = episode(action_idx.cpu().numpy())
            
            # Get final rewards
            rewards = episode.get_reward()
            
            # 完整前向传播
            path_labels = [None for _ in range(self.path_length)]
            per_example_loss, per_example_logits, _ = self.agent(
                candidate_relations,
                candidate_entities,
                candidate_times,
                current_entity_seq,
                path_labels,
                query_relation,
                query_time,
                range_arr,
                first_step_of_test=False,
                T=self.path_length,
                task_type=task_type,
                target_entity=target_entity
            )
            
            # Calculate cumulative discounted reward
            cum_discounted_reward = self.calc_cum_discounted_reward(rewards)
            cum_discounted_reward = torch.tensor(
                cum_discounted_reward, 
                dtype=torch.float32, 
                device=self.device
            )
            
            # Calculate loss
            loss = self.calc_reinforce_loss(
                per_example_loss, 
                per_example_logits, 
                cum_discounted_reward
            )
            
            # 双任务加权
            if self.task_type == 'both':
                if task_type == 'entity':
                    loss = loss * self.entity_weight
                else:
                    loss = loss * self.relation_weight
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.agent.parameters(), self.grad_clip_norm)
            self.optimizer.step()
            
            # Update baseline
            self.baseline.update(cum_discounted_reward.mean().item())
            
            # Statistics
            train_loss = 0.98 * train_loss + 0.02 * loss.item()
            avg_reward = np.mean(rewards)
            
            # Calculate correct episodes
            num_episodes = len(rewards) // self.num_rollouts
            reward_reshape = np.reshape(rewards, (num_episodes, self.num_rollouts))
            reward_reshape = np.sum(reward_reshape, axis=1)
            reward_reshape = (reward_reshape > 0)
            num_ep_correct = np.sum(reward_reshape)
            
            if np.isnan(train_loss):
                raise ArithmeticError("Error in computing loss")
            
            logger.info(
                "[{0}] batch_counter: {1:4d}, num_hits: {2:7.4f}, avg_reward_per_batch {3:7.4f},\n"
                "num_ep_correct {4:4d}, avg_ep_correct {5:7.4f}, train loss {6:7.4f}".format(
                    task_type.upper(),
                    self.batch_counter, 
                    np.sum(rewards), 
                    avg_reward,
                    num_ep_correct, 
                    (num_ep_correct / num_episodes), 
                    train_loss
                )
            )
            
            # Evaluation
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
        """
        ✅✅ 系统化修复所有维度不匹配问题
        """
        self.agent.eval()
        
        results = {
            'entity': {'hits_1': 0, 'hits_3': 0, 'hits_10': 0, 'hits_20': 0, 'mrr': 0, 'count': 0},
            'relation': {'hits_1': 0, 'hits_3': 0, 'hits_10': 0, 'hits_20': 0, 'mrr': 0, 'count': 0}
        }
        
        logger.info("Starting testing...")
        episode_num = 0
        
        with torch.no_grad():
            for episode in tqdm(self.test_environment.get_episodes()):
                episode_num += 1
                task_type = episode.get_task_type()
                
                # ========== 步骤 1: 获取原始数据 ==========
                query_relation = torch.tensor(episode.get_query_relation(), dtype=torch.long, device=self.device)
                query_time = torch.tensor(episode.get_query_time(), dtype=torch.long, device=self.device)
                temp_batch_size = query_relation.size(0)
                
                if beam:
                    unique_start_entities = np.unique(episode.start_entities)
                    num_examples = len(unique_start_entities)
                    
                    # ========== 步骤 2: 计算调整后的 batch_size ==========
                    if temp_batch_size % num_examples != 0:
                        logger.warning(f"Episode {episode_num}: batch_size {temp_batch_size} is not divisible by {num_examples} unique queries")
                        
                        actual_rollouts = temp_batch_size // num_examples
                        adjusted_batch_size = num_examples * actual_rollouts
                        
                        logger.warning(f"  Adjusted batch_size to {adjusted_batch_size} ({num_examples} × {actual_rollouts})")
                        
                        # ========== 步骤 3: 统一截断所有数据 ==========
                        # 3.1 截断 tensor 数据
                        query_relation = query_relation[:adjusted_batch_size]
                        query_time = query_time[:adjusted_batch_size]
                        
                        # 3.2 截断 episode 的 numpy 数组
                        episode.start_entities = episode.start_entities[:adjusted_batch_size]
                        episode.end_entities = episode.end_entities[:adjusted_batch_size]
                        episode.query_relations = episode.query_relations[:adjusted_batch_size]
                        episode.query_times = episode.query_times[:adjusted_batch_size]
                        episode.current_entities = episode.current_entities[:adjusted_batch_size]
                        episode.current_times = episode.current_times[:adjusted_batch_size]
                        
                        # 3.3 截断可选的数据
                        if hasattr(episode, 'target_relations') and episode.target_relations is not None:
                            episode.target_relations = episode.target_relations[:adjusted_batch_size]
                        
                        if hasattr(episode, 'target_entities') and episode.target_entities is not None:
                            episode.target_entities = episode.target_entities[:adjusted_batch_size]
                        
                        if hasattr(episode, 'prev_action') and episode.prev_action is not None:
                            episode.prev_action = episode.prev_action[:adjusted_batch_size]
                        
                        # 3.4 更新 episode 的 batch_size
                        episode.batch_size = adjusted_batch_size
                        temp_batch_size = adjusted_batch_size
                    else:
                        actual_rollouts = temp_batch_size // num_examples
                        adjusted_batch_size = temp_batch_size
                    
                    # ========== 步骤 4: 在截断后获取所有依赖数据 ==========
                    # 4.1 获取 target_entity（relation 预测任务需要）
                    target_entity = None
                    if task_type == 'relation':
                        target_entity_np = episode.get_target_entity()
                        if target_entity_np is not None:
                            # 确保大小正确
                            if target_entity_np.shape[0] != adjusted_batch_size:
                                logger.warning(f"target_entity size {target_entity_np.shape[0]} != {adjusted_batch_size}, truncating")
                                target_entity_np = target_entity_np[:adjusted_batch_size]
                            target_entity = torch.tensor(target_entity_np, dtype=torch.long, device=self.device)
                    
                    # 4.2 获取 state（基于调整后的 batch）
                    state = episode.get_state()
                    
                    # 4.3 创建 range_arr
                    range_arr = torch.arange(num_examples, device=self.device)
                    
                    # ========== 步骤 5: 调试日志（前 3 个 episode）==========
                    if episode_num <= 3:
                        logger.debug(f"Episode {episode_num}:")
                        logger.debug(f"  batch_size={adjusted_batch_size}, num_examples={num_examples}, rollouts={actual_rollouts}")
                        logger.debug(f"  query_relation shape: {query_relation.shape}")
                        logger.debug(f"  range_arr shape: {range_arr.shape}")
                        if target_entity is not None:
                            logger.debug(f"  target_entity shape: {target_entity.shape}")
                    
                    # ========== 步骤 6: Rollout 循环 ==========
                    for t in range(self.path_length):
                        # 获取候选动作
                        candidate_relations = torch.tensor(state['next_relations'], dtype=torch.long, device=self.device)
                        candidate_entities = torch.tensor(state['next_entities'], dtype=torch.long, device=self.device)
                        candidate_times = torch.tensor(state['next_times'], dtype=torch.long, device=self.device)
                        current_entities = torch.tensor(state['current_entities'], dtype=torch.long, device=self.device)
                        
                        prev_action = None
                        if hasattr(episode, 'prev_action') and episode.prev_action is not None:
                            prev_action = episode.prev_action
                        
                        # 调用 agent
                        _, step_logits, step_action = self.agent(
                            [candidate_relations],
                            [candidate_entities],
                            [candidate_times],
                            [current_entities],
                            [prev_action],
                            query_relation,
                            query_time,
                            range_arr,
                            first_step_of_test=True,
                            T=1,
                            task_type=task_type,
                            target_entity=target_entity
                        )
                        
                        # 处理 action
                        if isinstance(step_action, list):
                            action_idx = step_action[0]
                        else:
                            action_idx = step_action
                        
                        # ✅ 简化版本
                        if action_idx.size(0) != adjusted_batch_size:
                            logger.error(f"Size mismatch: {action_idx.size(0)} != {adjusted_batch_size}")
                            break
                        
                        # 调试信息
                        if t == 0 and episode_num == 1:
                            unique_total = torch.unique(action_idx).size(0)
                            logger.info(f"\n🎲 Diversity Check at Step {t}:")
                            logger.info(f"   Total unique actions: {unique_total}/{adjusted_batch_size}")
                            
                            # 检查第一个查询
                            actions_first = action_idx[:actual_rollouts].cpu().numpy()
                            unique_first = len(set(actions_first))
                            logger.info(f"   First query - unique: {unique_first}/{actual_rollouts}")
                            logger.info(f"   First query - sample: {actions_first[:10]}")
                        
                        # 执行动作
                        state = episode(action_idx.cpu().numpy())
                    
                    # ========== 步骤 7: 计算评估指标 ==========
                    rewards = episode.get_reward()
                    final_predictions = episode.get_final_predictions()
                    targets = episode.get_target()
                    
                    # Reshape
                    try:
                        reward_reshape = rewards.reshape((num_examples, actual_rollouts))
                        predictions_reshape = final_predictions.reshape((num_examples, actual_rollouts))
                        targets_reshape = targets.reshape((num_examples, actual_rollouts))
                    except ValueError as e:
                        logger.error(f"Reshape error in episode {episode_num}: {e}")
                        logger.error(f"  Expected: {num_examples} × {actual_rollouts} = {num_examples * actual_rollouts}")
                        logger.error(f"  Got: rewards={rewards.size}, predictions={final_predictions.size}")
                        continue
                    
                    # 获取用于查询的数据
                    start_entities = episode.start_entities.reshape((num_examples, actual_rollouts))
                    query_relations_np = query_relation.cpu().numpy().reshape((num_examples, actual_rollouts))
                    
                    # ========== 步骤 8: 计算排名 ==========
                    for i in range(num_examples):
                        sample_predictions = predictions_reshape[i]
                        sample_rewards = reward_reshape[i]
                        target = targets_reshape[i][0]
                        
                        head_entity = start_entities[i][0]
                        query_rel = query_relations_np[i][0]
                        
                        # 聚合预测分数
                        pred_scores = defaultdict(float)
                        for j, pred in enumerate(sample_predictions):
                            reward = sample_rewards[j]
                            if reward > 0:
                                pred_scores[pred] += 10000.0
                            else:
                                pred_scores[pred] += 0.001
                        
                        # # Filtered 评估
                        # all_correct_answers = self.all_answers_dict.get((head_entity, query_rel), set())
                        
                        # filtered_pred_scores = {}
                        # for pred, score in pred_scores.items():
                        #     if pred == target or pred not in all_correct_answers:
                        #         filtered_pred_scores[pred] = score
                        # ✅✅ 关键修复：关系预测不使用 Filtered 评估
                        task_type = episode.get_task_type() 
                        # ✅ 添加调试
                        # ✅ 添加调试（只在第一个episode的第一个样本）
                        if episode_num == 1 and i == 0:
                            import sys
                            print(f"\n🔍 DEBUG: task_type = '{task_type}', is_relation = {task_type == 'relation'}", file=sys.stderr, flush=True)
                            print(f"   len(pred_scores) = {len(pred_scores)}", file=sys.stderr, flush=True)

                        # 根据任务类型选择评估方式
                        if task_type == 'relation':
                            # 关系预测：使用所有预测的关系作为候选（不做filtering）
                            filtered_pred_scores = dict(pred_scores)
                            
                            # ✅ 验证日志
                            if episode_num == 1 and i == 0:
                                print(f"✅ Entered RELATION branch - NO FILTERING", file=sys.stderr, flush=True)
                                print(f"   len(filtered_pred_scores) = {len(filtered_pred_scores)}\n", file=sys.stderr, flush=True)
                        else:
                            # 实体预测：使用 Filtered 评估
                            all_correct_answers = self.all_answers_dict.get((head_entity, query_rel), set())
                            filtered_pred_scores = {}
                            for pred, score in pred_scores.items():
                                if pred == target or pred not in all_correct_answers:
                                    filtered_pred_scores[pred] = score
                            
                            # ✅ 验证日志（这个分支不应该被执行）
                            if episode_num == 1 and i == 0:
                                print(f"❌ WARNING: Entered ENTITY branch (unexpected for relation task!)", file=sys.stderr, flush=True)
                                print(f"   len(filtered_pred_scores) = {len(filtered_pred_scores)}\n", file=sys.stderr, flush=True)

                        #过滤no op
                        no_op_id = self.relation_vocab.get('NO_OP')
                        if no_op_id is not None and no_op_id in filtered_pred_scores:
                            del filtered_pred_scores[no_op_id]
                        sorted_preds = sorted(filtered_pred_scores.items(), key=lambda x: x[1], reverse=True)
                        ranked_ids = [pred for pred, score in sorted_preds]
                        
                        rank = ranked_ids.index(target) + 1 if target in ranked_ids else len(ranked_ids) + 1
                        # ✅✅✅ 添加调试日志
                        if episode_num == 1 and i == 0:
                            # logger.info(f"=== Evaluation Settings ===")
                            # logger.info(f"Total number of relations: {len(self.relation_vocab)}")
                            # logger.info(f"Number of candidates in this sample: {len(filtered_pred_scores)}")
                            # logger.info(f"Sample predictions (unique): {len(set(sample_predictions))}")
                            # logger.info(f"=== Debug Info ===")
                            # logger.info(f"Target relation ID: {target}")
                            # logger.info(f"Top 5 predicted relations with scores:")
                            logger.info(f"=== Prediction Analysis ===")
                            logger.info(f"Sample predictions (all 25):")
                            logger.info(f"  {sample_predictions}")
                            logger.info(f"Sample rewards:")
                            logger.info(f"  {sample_rewards}")
                            logger.info(f"Aggregated pred_scores:")
                            for pred_id, score in sorted(pred_scores.items(), key=lambda x: x[1], reverse=True):
                                rel_name = self.id2relation.get(pred_id, f"ID_{pred_id}")
                                logger.info(f"  {rel_name} (ID {pred_id}): score={score:.4f}")                            
                            logger.info(f"=== Comprehensive Debug Info ===")
                            
                            # 1. 评估设置
                            logger.info(f"--- Evaluation Settings ---")
                            logger.info(f"Total relations in vocab: {len(self.relation_vocab)}")
                            logger.info(f"Candidates in this sample: {len(filtered_pred_scores)}")
                            logger.info(f"Unique predictions: {len(set(sample_predictions))}")
                            logger.info(f"Sample size (rollouts): {len(sample_predictions)}")
                            
                            # 2. 配置参数
                            logger.info(f"--- Config Parameters ---")
                            logger.info(f"num_rollouts: {getattr(self, 'num_rollouts', 'N/A')}")
                            logger.info(f"path_length: {getattr(self, 'path_length', 'N/A')}")
                            logger.info(f"batch_size: {getattr(self, 'batch_size', 'N/A')}")
                            logger.info(f"test_rollouts: {getattr(self, 'test_rollouts', 'N/A')}") 
                            
                            # 3. 目标和预测
                            logger.info(f"--- Target and Predictions ---")
                            logger.info(f"Target relation ID: {target}")
                            target_rel_name = self.id2relation.get(target, f"ID_{target}")
                            logger.info(f"Target relation name: {target_rel_name}")
                            
                            # 4. Top 5 预测
                            logger.info(f"--- Top 5 Predictions ---")
                            for idx, (pred, score) in enumerate(sorted_preds[:5], 1):
                                rel_name = self.id2relation.get(pred, f"ID_{pred}")
                                is_target = "✅ TARGET" if pred == target else ""
                                logger.info(f"  {idx}. {rel_name} (ID {pred}): {score:.4f} {is_target}")
                            
                            # 5. 目标排名信息
                            logger.info(f"--- Target Ranking ---")
                            logger.info(f"Target score: {pred_scores.get(target, 0.0):.4f}")
                            logger.info(f"Target rank: {rank}")
                            
                            # 6. 奖励统计
                            logger.info(f"--- Reward Statistics ---")
                            logger.info(f"Successful rollouts: {np.sum(sample_rewards > 0)}/{len(sample_rewards)}")
                            logger.info(f"Average reward: {np.mean(sample_rewards):.4f}")
                            
                            # 7. 预测分布
                            logger.info(f"--- Prediction Distribution ---")
                            from collections import Counter
                            pred_counts = Counter(sample_predictions)
                            logger.info(f"Top 3 most common predictions:")
                            for pred, count in pred_counts.most_common(3):
                                rel_name = self.id2relation.get(pred, f"ID_{pred}")
                                logger.info(f"  {rel_name} (ID {pred}): {count} times")                            
                            for pred, score in sorted_preds[:5]:
                                # 如果有 relation ID 到名字的映射
                                rel_name = self.id2relation.get(pred, f"ID_{pred}")
                                logger.info(f"  {rel_name} (ID {pred}): {score:.2f}")
                            logger.info(f"Target relation score: {pred_scores.get(target, 0.0):.2f}")
                            logger.info(f"Target rank: {rank}")                        
                        # 更新指标
                        if rank <= 1:
                            results[task_type]['hits_1'] += 1
                        if rank <= 3:
                            results[task_type]['hits_3'] += 1
                        if rank <= 10:
                            results[task_type]['hits_10'] += 1
                        if rank <= 20:
                            results[task_type]['hits_20'] += 1
                        
                        results[task_type]['mrr'] += 1.0 / rank
                        results[task_type]['count'] += 1
        
        self.agent.train()
        
        # ========== 步骤 9: 输出结果 ==========
        logger.info("=" * 50)
        
        if self.task_type in ['entity', 'both']:
            count = results['entity']['count']
            if count > 0:
                logger.info(">>> ENTITY PREDICTION:")
                logger.info(f"Hits@1:  {results['entity']['hits_1'] / count:.4f}")
                logger.info(f"Hits@3:  {results['entity']['hits_3'] / count:.4f}")
                logger.info(f"Hits@10: {results['entity']['hits_10'] / count:.4f}")
                logger.info(f"Hits@20: {results['entity']['hits_20'] / count:.4f}")
                logger.info(f"MRR:     {results['entity']['mrr'] / count:.4f}")
        
        if self.task_type in ['relation', 'both']:
            count = results['relation']['count']
            if count > 0:
                logger.info(">>> RELATION PREDICTION:")
                logger.info(f"Hits@1:  {results['relation']['hits_1'] / count:.4f}")
                logger.info(f"Hits@3:  {results['relation']['hits_3'] / count:.4f}")
                logger.info(f"Hits@10: {results['relation']['hits_10'] / count:.4f}")
                logger.info(f"Hits@20: {results['relation']['hits_20'] / count:.4f}")
                logger.info(f"MRR:     {results['relation']['mrr'] / count:.4f}")
        
        logger.info("=" * 50)
        
        # Return Hits@10
        if self.task_type == 'entity':
            return results['entity']['hits_10'] / results['entity']['count'] if results['entity']['count'] > 0 else 0
        elif self.task_type == 'relation':
            return results['relation']['hits_10'] / results['relation']['count'] if results['relation']['count'] > 0 else 0
        else:
            return ((results['entity']['hits_10'] / max(results['entity']['count'], 1)) + 
                    (results['relation']['hits_10'] / max(results['relation']['count'], 1))) / 2



    
    def save_model(self, path):
        """Save model checkpoint"""
        torch.save({
            'model_state_dict': self.agent.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'batch_counter': self.batch_counter,
            'baseline': self.baseline.b,
        }, path)
        logger.info("Model saved to: " + path)
    
    def load_model(self, path):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.agent.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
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
    
    # Create trainer
    trainer = Trainer(options)
    
    if not options['load_model']:
        trainer.initialize_pretrained_embeddings()
        trainer.train()
    else:
        trainer.load_model(options['model_load_dir'])
        trainer.test(beam=True, print_paths=True, save_model=False)


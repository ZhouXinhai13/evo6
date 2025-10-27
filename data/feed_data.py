# # coding=UTF-8
# from tqdm import tqdm
# import json
# import numpy as np
# from collections import defaultdict
# import csv
# import random
# import os
# import datetime
# import logging

# logger = logging.getLogger(__name__)


# class RelationEntityBatcher():
#     def __init__(self, input_dir, batch_size, entity_vocab, relation_vocab, time_vocab, 
#                  mode="train", num_rollouts=20, task_type="entity"):
#         """
#         ✅ 修改: 添加 num_rollouts 参数
        
#         Args:
#             input_dir: 数据目录
#             batch_size: 基础批次大小
#             entity_vocab: 实体词汇表
#             relation_vocab: 关系词汇表
#             time_vocab: 时间词汇表
#             mode: 'train', 'dev', 或 'test'
#             num_rollouts: 每个查询的rollout数量
#             task_type: 'entity', 'relation', 或 'both'
#         """
#         self.input_dir = input_dir
#         self.input_file = input_dir + '/{0}.txt'.format(mode)
#         self.batch_size = batch_size
#         self.num_rollouts = num_rollouts  # ✅ 新增
#         self.task_type = task_type
#         self.mode = mode
        
#         print('Reading vocab...')
#         self.entity_vocab = entity_vocab
#         self.relation_vocab = relation_vocab
#         self.time_vocab = time_vocab
        
#         # ========== 虚拟关系占位符 ==========
#         # 用于关系预测时隐藏真实关系
#         self.dummy_relation_id = self.relation_vocab.get('DUMMY_START_RELATION', 
#                                                           self.relation_vocab.get('PAD', 0))
        
#         self.create_triple_store(self.input_file)
        
#         # ✅ 计算总样本数（考虑rollouts）
#         self.total_no_examples = len(self.store) * self.num_rollouts
        
#         print(f"{mode} batcher loaded:")
#         print(f"  - task_type: {task_type}")
#         print(f"  - batch_size: {batch_size}")
#         print(f"  - num_rollouts: {num_rollouts}")
#         print(f"  - total_examples: {self.total_no_examples}")

#     def get_next_batch(self):
#         """✅ 废弃的方法，保留向后兼容"""
#         if self.mode == 'train':
#             return self.yield_next_batch_train()
#         else:
#             return self.yield_next_batch_test()
    
#     def get_episodes(self):
#         """✅ 新增：与 environment.py 兼容的接口"""
#         if self.mode == 'train':
#             return self.yield_next_batch_train()
#         else:
#             return self.yield_next_batch_test()

#     def create_triple_store(self, input_file):
#         """构建答案集 - 支持实体和关系预测"""
#         # 实体预测答案集: {(e1, r): {e2_1, e2_2, ...}}
#         self.store_all_correct = defaultdict(set)
        
#         # 关系预测答案集: {(e1, e2): {r1, r2, ...}}
#         self.store_all_correct_relations = defaultdict(set)
        
#         self.store = []
        
#         if self.mode == 'train':
#             with open(input_file) as raw_input_file:
#                 csv_file = csv.reader(raw_input_file, delimiter='\t')
#                 for line in csv_file:
#                     e1 = self.entity_vocab[line[0]]
#                     r = self.relation_vocab[line[1]]
#                     e2 = self.entity_vocab[line[2]]
#                     t = self.time_vocab[line[3]]
#                     self.store.append([e1, r, e2, t])
                    
#                     # 实体预测答案
#                     self.store_all_correct[(e1, r)].add(e2)
                    
#                     # 关系预测答案
#                     self.store_all_correct_relations[(e1, e2)].add(r)
                    
#             self.store = np.array(self.store)
#         else:
#             # 测试模式
#             with open(input_file) as raw_input_file:
#                 csv_file = csv.reader(raw_input_file, delimiter='\t')
#                 for line in csv_file:
#                     e1 = line[0]
#                     r = line[1]
#                     e2 = line[2]
#                     t = line[3]
#                     if e1 in self.entity_vocab and e2 in self.entity_vocab:
#                         e1 = self.entity_vocab[e1]
#                         r = self.relation_vocab[r]
#                         e2 = self.entity_vocab[e2]
#                         t = self.time_vocab[t]
#                         self.store.append([e1, r, e2, t])
#             self.store = np.array(self.store)

#             # 从图数据中构建完整答案集
#             graph_file = os.path.join(self.input_dir, 'graph.txt')
#             if os.path.exists(graph_file):
#                 with open(graph_file) as raw_input_file:
#                     csv_file = csv.reader(raw_input_file, delimiter='\t')
#                     for line in csv_file:
#                         e1 = line[0]
#                         r = line[1]
#                         e2 = line[2]
#                         t = line[3]
#                         if e1 in self.entity_vocab and e2 in self.entity_vocab and t in self.time_vocab:
#                             e1 = self.entity_vocab[e1]
#                             r = self.relation_vocab[r]
#                             e2 = self.entity_vocab[e2]
#                             t = self.time_vocab[t]
                            
#                             # 实体预测答案
#                             self.store_all_correct[(e1, r)].add(e2)
                            
#                             # 关系预测答案
#                             self.store_all_correct_relations[(e1, e2)].add(r)
#             else:
#                 logger.warning(f"Graph file not found: {graph_file}")
        
#         logger.info(f"Loaded {len(self.store)} unique triples")
#         logger.info(f"Entity prediction answer sets: {len(self.store_all_correct)}")
#         logger.info(f"Relation prediction answer sets: {len(self.store_all_correct_relations)}")

#     def yield_next_batch_train(self):
#         """✅ 修改：训练批次生成 - 扩展rollouts"""
#         while True:
#             # 决定当前批次的任务类型
#             if self.task_type == 'both':
#                 current_task = np.random.choice(['entity', 'relation'])
#             else:
#                 current_task = self.task_type
            
#             # 随机选择时间点
#             random_t = np.random.randint(1, len(self.time_vocab))
#             t_index = np.where(self.store[:, 3] == random_t)
#             if t_index[0].shape[0] == 0:
#                 continue
            
#             # 采样批次
#             store_t = self.store[t_index[0], :]
#             batch_idx = np.random.randint(0, store_t.shape[0], size=self.batch_size)
#             batch = store_t[batch_idx, :]
            
#             e1 = batch[:, 0]
#             r = batch[:, 1]  # 真实关系
#             e2 = batch[:, 2]
#             t = batch[:, 3]
            
#             # ========== ✅ 扩展 rollouts ==========
#             # 每个样本复制 num_rollouts 次
#             e1_expanded = np.repeat(e1, self.num_rollouts)
#             r_expanded = np.repeat(r, self.num_rollouts)
#             e2_expanded = np.repeat(e2, self.num_rollouts)
#             t_expanded = np.repeat(t, self.num_rollouts)
            
#             # 根据任务类型收集答案（注意这里不需要扩展）
#             if current_task == 'entity':
#                 # 实体预测: (e1, r, ?, t) → e2
#                 all_answers = []
#                 for i in range(e1.shape[0]):
#                     all_answers.append(self.store_all_correct[(e1[i], r[i])])
                
#                 # 组装返回数据（格式与 environment.py 兼容）
#                 batch_data = []
#                 for i in range(self.batch_size):
#                     for j in range(self.num_rollouts):
#                         idx = i * self.num_rollouts + j
#                         # 每个样本: (e1, r, e2, t)
#                         batch_data.append((
#                             e1_expanded[idx],
#                             r_expanded[idx],
#                             e2_expanded[idx],
#                             t_expanded[idx]
#                         ))
                
#                 yield batch_data
            
#             else:  # relation
#                 # ✅ 关系预测: (e1, ?, e2, t) → r
#                 query_r_expanded = np.full_like(r_expanded, self.dummy_relation_id)
                
#                 all_answers = []
#                 for i in range(e1.shape[0]):
#                     all_answers.append(self.store_all_correct_relations[(e1[i], e2[i])])
                
#                 # 组装返回数据
#                 batch_data = []
#                 for i in range(self.batch_size):
#                     for j in range(self.num_rollouts):
#                         idx = i * self.num_rollouts + j
#                         # 每个样本: (e1, query_r, e2, t, target_r)
#                         # 注意：第5个元素是目标关系
#                         batch_data.append((
#                             e1_expanded[idx],
#                             query_r_expanded[idx],
#                             e2_expanded[idx],
#                             t_expanded[idx],
#                             r_expanded[idx]  # 目标关系
#                         ))
                
#                 yield batch_data

#     def yield_next_batch_test(self):
#         """✅ 修改：测试批次生成 - 扩展rollouts"""
#         # 决定测试的任务列表
#         if self.task_type == 'both':
#             test_tasks = ['entity', 'relation']
#         else:
#             test_tasks = [self.task_type]
        
#         # 对每个任务分别生成测试批次
#         for current_task in test_tasks:
#             remaining_triples = self.store.shape[0]
#             current_idx = 0
            
#             while remaining_triples > 0:
#                 # 确定批次范围
#                 if remaining_triples >= self.batch_size:
#                     batch_idx = np.arange(current_idx, current_idx + self.batch_size)
#                     current_idx += self.batch_size
#                     remaining_triples -= self.batch_size
#                 else:
#                     batch_idx = np.arange(current_idx, self.store.shape[0])
#                     current_idx += batch_idx.shape[0]
#                     remaining_triples = 0
                
#                 batch = self.store[batch_idx, :]
                
#                 # ========== 处理时间一致性 ==========
#                 t = batch[:, 3]
#                 t_list = t.tolist()
#                 t_set = set(t_list)
                
#                 if len(t_set) == 1:
#                     e1 = batch[:, 0]
#                     r = batch[:, 1]
#                     e2 = batch[:, 2]
#                     t = batch[:, 3]
#                 else:
#                     # 只取相同时间的前缀
#                     count = 0
#                     t0 = t[0]
#                     for i in range(batch.shape[0]):
#                         if t[i] == t0:
#                             count += 1
#                         else:
#                             break
#                     e1 = batch[0:count, 0]
#                     r = batch[0:count, 1]
#                     e2 = batch[0:count, 2]
#                     t = batch[0:count, 3]
#                     current_idx -= batch.shape[0] - count
#                     remaining_triples += batch.shape[0] - count
                
#                 # ========== ✅ 扩展 rollouts ==========
#                 actual_batch_size = e1.shape[0]
#                 e1_expanded = np.repeat(e1, self.num_rollouts)
#                 r_expanded = np.repeat(r, self.num_rollouts)
#                 e2_expanded = np.repeat(e2, self.num_rollouts)
#                 t_expanded = np.repeat(t, self.num_rollouts)
                
#                 # 根据任务类型收集答案
#                 if current_task == 'entity':
#                     # 实体预测
#                     all_answers = []
#                     for i in range(e1.shape[0]):
#                         all_answers.append(self.store_all_correct[(e1[i], r[i])])
                    
#                     # 组装返回数据
#                     batch_data = []
#                     for i in range(actual_batch_size):
#                         for j in range(self.num_rollouts):
#                             idx = i * self.num_rollouts + j
#                             batch_data.append((
#                                 e1_expanded[idx],
#                                 r_expanded[idx],
#                                 e2_expanded[idx],
#                                 t_expanded[idx]
#                             ))
                    
#                     yield batch_data
                
#                 else:  # relation
#                     # ✅ 关系预测
#                     query_r_expanded = np.full_like(r_expanded, self.dummy_relation_id)
                    
#                     all_answers = []
#                     for i in range(e1.shape[0]):
#                         all_answers.append(self.store_all_correct_relations[(e1[i], e2[i])])
                    
#                     # 组装返回数据
#                     batch_data = []
#                     for i in range(actual_batch_size):
#                         for j in range(self.num_rollouts):
#                             idx = i * self.num_rollouts + j
#                             batch_data.append((
#                                 e1_expanded[idx],
#                                 query_r_expanded[idx],
#                                 e2_expanded[idx],
#                                 t_expanded[idx],
#                                 r_expanded[idx]  # 目标关系
#                             ))
                    
#                     yield batch_data


# # ========== ✅ 测试代码 ==========
# if __name__ == '__main__':
#     import json
#     import logging
    
#     logging.basicConfig(level=logging.INFO)
    
#     # 测试路径
#     data_dir = "datasets/data_preprocessed/icews14"
#     vocab_dir = os.path.join(data_dir, "vocab")
    
#     # 加载词汇表
#     with open(os.path.join(vocab_dir, 'entity_vocab.json')) as f:
#         entity_vocab = json.load(f)
#     with open(os.path.join(vocab_dir, 'relation_vocab.json')) as f:
#         relation_vocab = json.load(f)
#     with open(os.path.join(vocab_dir, 'time_vocab.json')) as f:
#         time_vocab = json.load(f)
    
#     print(f"Vocab sizes - Entities: {len(entity_vocab)}, Relations: {len(relation_vocab)}, Times: {len(time_vocab)}")
    
#     # 测试 batcher
#     batcher = RelationEntityBatcher(
#         input_dir=data_dir,
#         batch_size=4,
#         entity_vocab=entity_vocab,
#         relation_vocab=relation_vocab,
#         time_vocab=time_vocab,
#         mode='train',
#         num_rollouts=20,
#         task_type='entity'
#     )
    
#     print("\nTesting train batcher:")
#     batch_gen = batcher.yield_next_batch_train()
#     batch = next(batch_gen)
#     print(f"Batch size: {len(batch)} (should be {4 * 20} = 80)")
#     print(f"First sample: {batch[0]}")
#     print(f"Sample format: (e1, r, e2, t)")
    
#     # 测试测试集
#     test_batcher = RelationEntityBatcher(
#         input_dir=data_dir,
#         batch_size=4,
#         entity_vocab=entity_vocab,
#         relation_vocab=relation_vocab,
#         time_vocab=time_vocab,
#         mode='test',
#         num_rollouts=100,
#         task_type='entity'
#     )
    
#     print("\nTesting test batcher:")
#     test_gen = test_batcher.yield_next_batch_test()
#     test_batch = next(test_gen)
#     print(f"Test batch size: {len(test_batch)} (should be <= {4 * 100} = 400)")
#     print(f"First test sample: {test_batch[0]}")
# coding=UTF-8
from tqdm import tqdm
import json
import numpy as np
from collections import defaultdict
import csv
import random
import os
import datetime
import logging

logger = logging.getLogger(__name__)


class RelationEntityBatcher():
    def __init__(self, input_dir, batch_size, entity_vocab, relation_vocab, time_vocab, 
                 mode="train", num_rollouts=20, task_type="entity"):
        """
        ✅ 完整修复的 Batcher
        
        Args:
            input_dir: 数据目录
            batch_size: 基础批次大小
            entity_vocab: 实体词汇表
            relation_vocab: 关系词汇表
            time_vocab: 时间词汇表
            mode: 'train', 'dev', 或 'test'
            num_rollouts: 每个查询的rollout数量
            task_type: 'entity', 'relation', 或 'both'
        """
        self.input_dir = input_dir
        self.input_file = input_dir + '/{0}.txt'.format(mode)
        self.batch_size = batch_size
        self.num_rollouts = num_rollouts
        self.task_type = task_type
        self.mode = mode
        
        print('Reading vocab...')
        self.entity_vocab = entity_vocab
        self.relation_vocab = relation_vocab
        self.time_vocab = time_vocab
        
        # 虚拟关系占位符
        self.dummy_relation_id = self.relation_vocab.get('DUMMY_START_RELATION', 
                                                          self.relation_vocab.get('PAD', 0))
        
        self.create_triple_store(self.input_file)
        
        # 计算总样本数（考虑rollouts）
        self.total_no_examples = len(self.store) * self.num_rollouts
        
        print(f"{mode} batcher loaded:")
        print(f"  - task_type: {task_type}")
        print(f"  - batch_size: {batch_size}")
        print(f"  - num_rollouts: {num_rollouts}")
        print(f"  - total_examples: {self.total_no_examples}")

    def create_triple_store(self, input_file):
        """构建答案集 - 支持实体和关系预测"""
        # 实体预测答案集: {(e1, r): {e2_1, e2_2, ...}}
        self.store_all_correct = defaultdict(set)
        
        # 关系预测答案集: {(e1, e2): {r1, r2, ...}}
        self.store_all_correct_relations = defaultdict(set)
        
        self.store = []
        
        if self.mode == 'train':
            with open(input_file) as raw_input_file:
                csv_file = csv.reader(raw_input_file, delimiter='\t')
                for line in csv_file:
                    e1 = self.entity_vocab[line[0]]
                    r = self.relation_vocab[line[1]]
                    e2 = self.entity_vocab[line[2]]
                    t = self.time_vocab[line[3]]
                    self.store.append([e1, r, e2, t])
                    
                    # 实体预测答案
                    self.store_all_correct[(e1, r)].add(e2)
                    
                    # 关系预测答案
                    self.store_all_correct_relations[(e1, e2)].add(r)
                    
            self.store = np.array(self.store)
        else:
            # 测试模式
            with open(input_file) as raw_input_file:
                csv_file = csv.reader(raw_input_file, delimiter='\t')
                for line in csv_file:
                    e1 = line[0]
                    r = line[1]
                    e2 = line[2]
                    t = line[3]
                    if e1 in self.entity_vocab and e2 in self.entity_vocab:
                        e1 = self.entity_vocab[e1]
                        r = self.relation_vocab[r]
                        e2 = self.entity_vocab[e2]
                        t = self.time_vocab[t]
                        self.store.append([e1, r, e2, t])
            self.store = np.array(self.store)

            # 从图数据中构建完整答案集
            graph_file = os.path.join(self.input_dir, 'graph.txt')
            if os.path.exists(graph_file):
                with open(graph_file) as raw_input_file:
                    csv_file = csv.reader(raw_input_file, delimiter='\t')
                    for line in csv_file:
                        e1 = line[0]
                        r = line[1]
                        e2 = line[2]
                        t = line[3]
                        if e1 in self.entity_vocab and e2 in self.entity_vocab and t in self.time_vocab:
                            e1 = self.entity_vocab[e1]
                            r = self.relation_vocab[r]
                            e2 = self.entity_vocab[e2]
                            t = self.time_vocab[t]
                            
                            # 实体预测答案
                            self.store_all_correct[(e1, r)].add(e2)
                            
                            # 关系预测答案
                            self.store_all_correct_relations[(e1, e2)].add(r)
            else:
                logger.warning(f"Graph file not found: {graph_file}")
        
        logger.info(f"Loaded {len(self.store)} unique triples")
        logger.info(f"Entity prediction answer sets: {len(self.store_all_correct)}")
        logger.info(f"Relation prediction answer sets: {len(self.store_all_correct_relations)}")

    def yield_next_batch_train(self):
        """
        ✅ 完整修复：训练批次生成
        返回: (batch_data, all_answers_dict)
        """
        while True:
            # 决定当前批次的任务类型
            if self.task_type == 'both':
                current_task = np.random.choice(['entity', 'relation'])
            else:
                current_task = self.task_type
            
            # 随机选择时间点
            random_t = np.random.randint(1, len(self.time_vocab))
            t_index = np.where(self.store[:, 3] == random_t)
            if t_index[0].shape[0] == 0:
                continue
            
            # 采样批次
            store_t = self.store[t_index[0], :]
            batch_idx = np.random.randint(0, store_t.shape[0], size=self.batch_size)
            batch = store_t[batch_idx, :]
            
            e1 = batch[:, 0]
            r = batch[:, 1]
            e2 = batch[:, 2]
            t = batch[:, 3]
            
            # 扩展 rollouts
            e1_expanded = np.repeat(e1, self.num_rollouts)
            r_expanded = np.repeat(r, self.num_rollouts)
            e2_expanded = np.repeat(e2, self.num_rollouts)
            t_expanded = np.repeat(t, self.num_rollouts)
            
            if current_task == 'entity':
                # ========== 实体预测任务 ==========
                # 构建答案集字典
                all_answers_dict = {}
                for i in range(e1.shape[0]):
                    answers = self.store_all_correct[(e1[i], r[i])]
                    for j in range(self.num_rollouts):
                        idx = i * self.num_rollouts + j
                        all_answers_dict[(e1_expanded[idx], r_expanded[idx])] = answers
                
                # 组装批次数据: (e1, r, e2, t)
                batch_data = []
                for i in range(self.batch_size):
                    for j in range(self.num_rollouts):
                        idx = i * self.num_rollouts + j
                        batch_data.append((
                            e1_expanded[idx],
                            r_expanded[idx],
                            e2_expanded[idx],
                            t_expanded[idx]
                        ))
                
                yield batch_data, all_answers_dict
            
            else:  # relation
                # ========== 关系预测任务 ==========
                # 使用虚拟关系
                query_r_expanded = np.full_like(r_expanded, self.dummy_relation_id)
                
                # 构建答案集字典
                all_answers_dict = {}
                for i in range(e1.shape[0]):
                    answers = self.store_all_correct_relations[(e1[i], e2[i])]
                    for j in range(self.num_rollouts):
                        idx = i * self.num_rollouts + j
                        all_answers_dict[(e1_expanded[idx], e2_expanded[idx])] = answers
                
                # 组装批次数据: (e1, query_r, e2, t, target_r)
                batch_data = []
                for i in range(self.batch_size):
                    for j in range(self.num_rollouts):
                        idx = i * self.num_rollouts + j
                        batch_data.append((
                            e1_expanded[idx],
                            query_r_expanded[idx],
                            e2_expanded[idx],
                            t_expanded[idx],
                            r_expanded[idx]  # 目标关系
                        ))
                
                yield batch_data, all_answers_dict

    def yield_next_batch_test(self):
        """
        ✅ 完整修复：测试批次生成
        返回: (batch_data, all_answers_dict)
        """
        # 决定测试的任务列表
        if self.task_type == 'both':
            test_tasks = ['entity', 'relation']
        else:
            test_tasks = [self.task_type]
        
        for current_task in test_tasks:
            remaining_triples = self.store.shape[0]
            current_idx = 0
            
            while remaining_triples > 0:
                # 确定批次范围
                if remaining_triples >= self.batch_size:
                    batch_idx = np.arange(current_idx, current_idx + self.batch_size)
                    current_idx += self.batch_size
                    remaining_triples -= self.batch_size
                else:
                    batch_idx = np.arange(current_idx, self.store.shape[0])
                    current_idx += batch_idx.shape[0]
                    remaining_triples = 0
                
                batch = self.store[batch_idx, :]
                
                # 处理时间一致性
                t = batch[:, 3]
                t_list = t.tolist()
                t_set = set(t_list)
                
                if len(t_set) == 1:
                    e1 = batch[:, 0]
                    r = batch[:, 1]
                    e2 = batch[:, 2]
                    t = batch[:, 3]
                else:
                    # 只取相同时间的前缀
                    count = 0
                    t0 = t[0]
                    for i in range(batch.shape[0]):
                        if t[i] == t0:
                            count += 1
                        else:
                            break
                    e1 = batch[0:count, 0]
                    r = batch[0:count, 1]
                    e2 = batch[0:count, 2]
                    t = batch[0:count, 3]
                    current_idx -= batch.shape[0] - count
                    remaining_triples += batch.shape[0] - count
                
                # 扩展 rollouts
                actual_batch_size = e1.shape[0]
                e1_expanded = np.repeat(e1, self.num_rollouts)
                r_expanded = np.repeat(r, self.num_rollouts)
                e2_expanded = np.repeat(e2, self.num_rollouts)
                t_expanded = np.repeat(t, self.num_rollouts)
                
                if current_task == 'entity':
                    # ========== 实体预测任务 ==========
                    # 构建答案集字典
                    all_answers_dict = {}
                    for i in range(e1.shape[0]):
                        answers = self.store_all_correct[(e1[i], r[i])]
                        for j in range(self.num_rollouts):
                            idx = i * self.num_rollouts + j
                            all_answers_dict[(e1_expanded[idx], r_expanded[idx])] = answers
                    
                    # 组装批次数据
                    batch_data = []
                    for i in range(actual_batch_size):
                        for j in range(self.num_rollouts):
                            idx = i * self.num_rollouts + j
                            batch_data.append((
                                e1_expanded[idx],
                                r_expanded[idx],
                                e2_expanded[idx],
                                t_expanded[idx]
                            ))
                    
                    yield batch_data, all_answers_dict
                
                else:  # relation
                    # ========== 关系预测任务 ==========
                    # 使用虚拟关系
                    query_r_expanded = np.full_like(r_expanded, self.dummy_relation_id)
                    
                    # 构建答案集字典
                    all_answers_dict = {}
                    for i in range(e1.shape[0]):
                        answers = self.store_all_correct_relations[(e1[i], e2[i])]
                        for j in range(self.num_rollouts):
                            idx = i * self.num_rollouts + j
                            all_answers_dict[(e1_expanded[idx], e2_expanded[idx])] = answers
                    
                    # 组装批次数据
                    batch_data = []
                    for i in range(actual_batch_size):
                        for j in range(self.num_rollouts):
                            idx = i * self.num_rollouts + j
                            batch_data.append((
                                e1_expanded[idx],
                                query_r_expanded[idx],
                                e2_expanded[idx],
                                t_expanded[idx],
                                r_expanded[idx]  # 目标关系
                            ))
                    
                    yield batch_data, all_answers_dict


# ========== 测试代码 ==========
if __name__ == '__main__':
    import json
    import logging
    
    logging.basicConfig(level=logging.INFO)
    
    # 测试路径
    data_dir = "datasets/data_preprocessed/icews14"
    vocab_dir = os.path.join(data_dir, "vocab")
    
    # 加载词汇表
    with open(os.path.join(vocab_dir, 'entity_vocab.json')) as f:
        entity_vocab = json.load(f)
    with open(os.path.join(vocab_dir, 'relation_vocab.json')) as f:
        relation_vocab = json.load(f)
    with open(os.path.join(vocab_dir, 'time_vocab.json')) as f:
        time_vocab = json.load(f)
    
    print(f"Vocab sizes - Entities: {len(entity_vocab)}, Relations: {len(relation_vocab)}, Times: {len(time_vocab)}")
    
    # 测试实体预测
    print("\n" + "="*70)
    print("Testing ENTITY PREDICTION batcher:")
    print("="*70)
    
    entity_batcher = RelationEntityBatcher(
        input_dir=data_dir,
        batch_size=4,
        entity_vocab=entity_vocab,
        relation_vocab=relation_vocab,
        time_vocab=time_vocab,
        mode='train',
        num_rollouts=20,
        task_type='entity'
    )
    
    batch_gen = entity_batcher.yield_next_batch_train()
    batch_data, all_answers = next(batch_gen)
    
    print(f"Batch size: {len(batch_data)} (should be {4 * 20} = 80)")
    print(f"First sample: {batch_data[0]}")
    print(f"Sample format: (e1, r, e2, t)")
    print(f"All answers dict size: {len(all_answers)}")
    print(f"Sample answer: {list(all_answers.items())[0]}")
    
    # 测试关系预测
    print("\n" + "="*70)
    print("Testing RELATION PREDICTION batcher:")
    print("="*70)
    
    relation_batcher = RelationEntityBatcher(
        input_dir=data_dir,
        batch_size=4,
        entity_vocab=entity_vocab,
        relation_vocab=relation_vocab,
        time_vocab=time_vocab,
        mode='train',
        num_rollouts=20,
        task_type='relation'
    )
    
    rel_batch_gen = relation_batcher.yield_next_batch_train()
    rel_batch_data, rel_all_answers = next(rel_batch_gen)
    
    print(f"Batch size: {len(rel_batch_data)} (should be {4 * 20} = 80)")
    print(f"First sample: {rel_batch_data[0]}")
    print(f"Sample format: (e1, query_r, e2, t, target_r)")
    print(f"All answers dict size: {len(rel_all_answers)}")
    print(f"Sample answer: {list(rel_all_answers.items())[0]}")
    
    # 测试测试集
    print("\n" + "="*70)
    print("Testing TEST MODE batcher:")
    print("="*70)
    
    test_batcher = RelationEntityBatcher(
        input_dir=data_dir,
        batch_size=4,
        entity_vocab=entity_vocab,
        relation_vocab=relation_vocab,
        time_vocab=time_vocab,
        mode='test',
        num_rollouts=50,
        task_type='relation'
    )
    
    test_gen = test_batcher.yield_next_batch_test()
    test_batch_data, test_all_answers = next(test_gen)
    
    print(f"Test batch size: {len(test_batch_data)}")
    print(f"First test sample: {test_batch_data[0]}")
    print(f"Test answers dict size: {len(test_all_answers)}")

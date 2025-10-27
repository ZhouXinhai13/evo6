# coding=UTF-8
from collections import defaultdict
import logging
import numpy as np
import csv
import os

logger = logging.getLogger(__name__)


class RelationEntityGrapher:
    def __init__(self, triple_store, relation_vocab, entity_vocab, time_vocab, max_num_actions):
        """
        ✅ 修改: 支持目录和文件路径,修复 IsADirectoryError
        """
        self.ePAD = entity_vocab['PAD']
        self.rPAD = relation_vocab['PAD']
        self.tPAD = time_vocab.get('PAD', 0)
        
        # ========== ✅ 修复: 处理目录路径 ==========
        if os.path.isdir(triple_store):
            # 如果是目录,查找可能的图文件
            possible_files = ['graph.txt', 'train.txt', 'train_graph.txt', 'kg.txt']
            found = False
            for filename in possible_files:
                filepath = os.path.join(triple_store, filename)
                if os.path.isfile(filepath):
                    self.triple_store = filepath
                    found = True
                    logger.info(f"Found graph file: {filepath}")
                    break
            
            if not found:
                raise FileNotFoundError(
                    f"Cannot find graph file in directory: {triple_store}\n"
                    f"Expected one of: {possible_files}"
                )
        else:
            # 如果直接是文件路径
            if not os.path.isfile(triple_store):
                raise FileNotFoundError(f"Graph file not found: {triple_store}")
            self.triple_store = triple_store
        # ========== 修复结束 ==========
        
        self.relation_vocab = relation_vocab
        self.entity_vocab = entity_vocab
        self.time_vocab = time_vocab
        self.max_num_actions = max_num_actions
        
        # Initialize storage
        self.store = defaultdict(list)
        self.array_store = np.ones(
            (len(entity_vocab), max_num_actions, 3), 
            dtype=np.int32
        )
        self.array_store[:, :, 0] *= self.ePAD  # entities
        self.array_store[:, :, 1] *= self.rPAD  # relations
        self.array_store[:, :, 2] *= self.tPAD  # times
        
        self.masked_array_store = None

        # Reverse vocabularies
        self.rev_relation_vocab = {v: k for k, v in relation_vocab.items()}
        self.rev_entity_vocab = {v: k for k, v in entity_vocab.items()}
        self.rev_time_vocab = {v: k for k, v in time_vocab.items()}

        # Build graph
        logger.info(f"Building knowledge graph from: {self.triple_store}")
        self.create_graph()
        logger.info("Knowledge graph constructed successfully")

    def create_graph(self):
        """Create bidirectional knowledge graph"""
        triple_count = 0
        
        with open(self.triple_store, 'r', encoding='utf-8') as triple_file_raw:
            triple_file = csv.reader(triple_file_raw, delimiter='\t')
            for line in triple_file:
                if len(line) < 3:
                    continue
                
                # Parse triple
                e1_name = line[0]
                r_name = line[1]
                e2_name = line[2]
                t_name = line[3] if len(line) > 3 else 'PAD'
                
                # Get IDs from vocab
                e1 = self.entity_vocab.get(e1_name, None)
                r = self.relation_vocab.get(r_name, None)
                e2 = self.entity_vocab.get(e2_name, None)
                
                if e1 is None or r is None or e2 is None:
                    continue
                
                # Get inverse relation
                r_inv = self.relation_vocab.get(r_name + '_inverse', None)
                if r_inv is None:
                    logger.warning(f"Inverse relation not found: {r_name}_inverse")
                    continue
                
                # Get time ID
                t = self.time_vocab.get(t_name, self.tPAD)
                
                # Add forward and backward edges
                self.store[e1].append((r, e2, t))
                self.store[e2].append((r_inv, e1, t))
                
                triple_count += 1
        
        logger.info(f"Loaded {triple_count} triples")
        
        # ========== ✅ 修改: 改进 array_store 构建逻辑 ==========
        # Convert to array format with NO_OP action
        no_op_relation = self.relation_vocab.get('NO_OP', self.rPAD)
        
        for e1 in self.store:
            # First action is always NO_OP (stay at current entity)
            self.array_store[e1, 0, 0] = e1
            self.array_store[e1, 0, 1] = no_op_relation
            self.array_store[e1, 0, 2] = self.tPAD
            
            # Add other actions
            num_actions = 1
            for r, e2, t in self.store[e1]:
                if num_actions >= self.max_num_actions:
                    break
                self.array_store[e1, num_actions, 0] = e2
                self.array_store[e1, num_actions, 1] = r
                self.array_store[e1, num_actions, 2] = t
                num_actions += 1
        
        # Free memory
        del self.store
        self.store = None
        # ========== 修改结束 ==========
        
        logger.info(f"Array store created with shape: {self.array_store.shape}")

    def return_next_actions(self, current_entities, start_entities, query_relations, 
                           query_times, pre_action_times, answers, all_correct_answers, 
                           last_step, rollouts):
        """
        ✅ 修改: 改进动作过滤逻辑,支持双任务和 Filtered 评估
        
        Args:
            current_entities: [batch_size] 当前实体
            start_entities: [batch_size] 起始实体
            query_relations: [batch_size] 查询关系
            query_times: [batch_size] 查询时间
            pre_action_times: [batch_size] 上一步的时间
            answers: [batch_size] 正确答案
            all_correct_answers: dict, {example_idx: set of correct answer IDs}
            last_step: bool, 是否是最后一步
            rollouts: int, 每个查询的rollout数量
        
        Returns:
            ret: [batch_size, max_num_actions, 3] 可选动作
                 ret[:,:,0] = next entities
                 ret[:,:,1] = relations
                 ret[:,:,2] = times
        """
        # Get possible actions for current entities
        ret = self.array_store[current_entities, :, :].copy()
        
        for i in range(current_entities.shape[0]):
            # ========== ✅ 修改1: 在起始节点过滤查询关系 ==========
            # 防止agent在第一步就直接走查询关系到答案
            if current_entities[i] == start_entities[i]:
                times = ret[i, :, 2]
                relations = ret[i, :, 1]
                entities = ret[i, :, 0]

                # Mask out the query relation that leads directly to answer
                mask = np.logical_and(
                    np.logical_and(relations == query_relations[i], entities == answers[i]),
                    times == query_times[i]
                )
                ret[i, :, 0][mask] = self.ePAD
                ret[i, :, 1][mask] = self.rPAD
            
            # ========== ✅ 修改2: 最后一步过滤其他正确答案 (Filtered 评估) ==========
            if last_step:
                entities = ret[i, :, 0]
                relations = ret[i, :, 1]
                
                # Get the current correct answer
                correct_e2 = answers[i]
                
                # Get example index (considering rollouts)
                example_idx = i // rollouts
                
                # Filter out other correct answers
                if example_idx in all_correct_answers:
                    other_correct = all_correct_answers[example_idx]
                    
                    for j in range(entities.shape[0]):
                        # Keep the current correct answer, remove others
                        if entities[j] in other_correct and entities[j] != correct_e2:
                            entities[j] = self.ePAD
                            relations[j] = self.rPAD
            
            # ========== ✅ 修改3: 时间约束过滤 ==========
            # Filter out actions that happen after the query time
            times = ret[i, :, 2]
            time_mask = (query_times[i] - times) < 0
            ret[i, :, 0][time_mask] = self.ePAD
            ret[i, :, 1][time_mask] = self.rPAD
            # ========== 修改结束 ==========

        return ret
    
    def get_entity_neighbors(self, entity_id):
        """
        ✅ 新增方法: 获取实体的所有邻居 (用于 GAT)
        
        Returns:
            list of (relation_id, neighbor_id, time_id)
        """
        neighbors = []
        actions = self.array_store[entity_id]
        
        for action in actions:
            neighbor_id, relation_id, time_id = action
            if neighbor_id != self.ePAD and relation_id != self.rPAD:
                neighbors.append((relation_id, neighbor_id, time_id))
        
        return neighbors
    
    def build_subgraph(self, entity_ids, k_hop=2):
        """
        ✅ 新增方法: 构建子图 (用于 GAT)
        
        Args:
            entity_ids: list of entity IDs
            k_hop: 子图的跳数
        
        Returns:
            subgraph_entities: set of entity IDs in subgraph
            edges: list of (src, relation, dst, time) tuples
        """
        subgraph_entities = set(entity_ids)
        edges = []
        
        current_frontier = set(entity_ids)
        
        for hop in range(k_hop):
            next_frontier = set()
            
            for entity in current_frontier:
                neighbors = self.get_entity_neighbors(entity)
                
                for rel_id, neighbor_id, time_id in neighbors:
                    edges.append((entity, rel_id, neighbor_id, time_id))
                    
                    if neighbor_id not in subgraph_entities:
                        next_frontier.add(neighbor_id)
                        subgraph_entities.add(neighbor_id)
            
            current_frontier = next_frontier
            
            if not current_frontier:
                break
        
        return subgraph_entities, edges

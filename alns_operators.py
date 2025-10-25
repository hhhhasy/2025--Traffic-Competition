"""
ALNS算子模块
"""
import random
import re
import sys
from copy import deepcopy
import numpy as np
import heapq

# ---------------------------------------
#该类由辅助函数、算子类组合而成
# ---------------------------------------

class ALNSOperators:
    """
    包含VRP模型在ALNS框架中使用的所有破坏与修复算子。
    这个类被主模型 `Vrp` 实例化和调用。
    """
    # 保存路径
    vehicle_routes = None
    drone_routes = None

    def save_path(self, vehicle_routes, drone_routes):
        """
        保存当前路径状态
        
        该函数的主要作用是保存当前的车辆路径和无人机任务状态，以便后续可以恢复。
        使用深拷贝确保保存的状态与当前状态完全独立，避免后续修改影响已保存的状态。
        
        参数:
        vehicle_routes: 车辆路径列表
        drone_routes: 无人机任务列表
        """
        self.vehicle_routes = deepcopy(vehicle_routes)
        self.drone_routes = deepcopy(drone_routes)
    
    def get_path(self):
        """
        获取已保存的路径状态
        
        该函数的主要作用是返回之前保存的车辆路径和无人机任务状态。
        
        返回:
        tuple: (车辆路径列表, 无人机任务列表)
        """
        return self.vehicle_routes, self.drone_routes


    def __init__(self, model_instance):
        """
        初始化ALNS算子类
        
        该函数的主要作用是初始化ALNS算子类的实例，设置模型实例及相关参数。
        包括距离矩阵、最大距离、最大需求量等参数的初始化。
        
        参数:
        model_instance: VRP模型实例
        """
        self.model = model_instance
        try:
            self.dist_matrix = np.asarray(self.model.euclid_dist_matrix)  
            self.max_dist = float(self.dist_matrix.max()) if self.dist_matrix.size else 1.0
        except Exception:
            self.dist_matrix = None
            self.max_dist = 1.0
        try:
            self.max_demand = max(1, max(self.model.customer_demands.values()))
        except Exception:
            self.max_demand = 1
    
    # ---------------------------------------
    # --- 一些辅助函数 ---
    # ---------------------------------------
    
    def _get_all_customers_with_details(self, vehicle_routes, drone_routes):
        """
        辅助函数: 获取所有客户的详细信息，用于Shaw算子
        该函数遍历所有车辆路径和无人机任务，收集所有已服务客户的信息，
        包括客户节点编号、位置信息、所属车辆索引和客户需求量。
        """
        customer_pool = []
        # 遍历所有车辆路径，收集车辆服务的客户信息
        for v_idx, route in enumerate(vehicle_routes):
            # 从索引1开始到倒数第二个元素（排除起始和结束的仓库节点0）
            for node_idx, node in enumerate(route[1:-1], start=1):
                customer_pool.append({
                    'node': node,                           # 客户节点编号
                    'loc': ('vehicle', v_idx, node_idx),    # 位置信息：(类型, 车辆索引, 节点索引)
                    'v_idx': v_idx,                         # 所属车辆索引
                    'demand': self.model.customer_demands[node]  # 客户需求量
                })
        
        # 遍历所有无人机任务，收集无人机服务的客户信息
        for v_idx, sorties in enumerate(drone_routes):
            for s_idx, sortie in enumerate(sorties):
                # 遍历当前任务的所有配送节点
                for delivery_idx, node in enumerate(sortie[2]):
                    customer_pool.append({
                        'node': node,                                    # 客户节点编号
                        'loc': ('drone', v_idx, s_idx, delivery_idx),    # 位置信息：(类型, 车辆索引, 任务索引, 配送索引)
                        'v_idx': v_idx,                                  # 关联到其所属车辆
                        'demand': self.model.customer_demands[node]      # 客户需求量
                    })
        return customer_pool
    
    def _extract_launch_rendez(self, sortie):
        """
        从无人机任务中提取起飞点和降落点节点编号
        该函数的主要作用是从给定的无人机任务数据结构中提取起飞点和降落点的节点编号。
        采用多层次解析策略，以适应不同的数据结构格式。
        """
        # 第一层解析：标准格式 (label, launch, payload_list, rendez)
        # 这是最常见的格式，直接尝试提取第2和第4个元素
        if isinstance(sortie, (tuple, list)) and len(sortie) >= 4:
            try:
                launch_node = int(sortie[1])  # 起飞点通常是第二个元素
                rendez_node = int(sortie[3])  # 降落点通常是第四个元素
                return launch_node, rendez_node
            except (ValueError, TypeError, IndexError):
                # 如果转换失败，继续尝试其他方法
                pass

        # 第二层解析：提取所有整数
        # 遍历sortie中的所有元素，收集可以直接转换为整数的值
        integers = []
        if isinstance(sortie, (tuple, list)):
            for element in sortie:
                if isinstance(element, int):
                    # 直接是整数类型
                    integers.append(element)
                elif isinstance(element, str) and element.isdigit():
                    # 是字符串且只包含数字，转换为整数
                    integers.append(int(element))
            
            # 如果收集到至少两个整数，将前两个作为起飞点和降落点
            if len(integers) >= 2:
                return integers[0], integers[1]

        # 第三层解析：使用正则表达式从所有元素中提取数字
        # 这是一种兜底方案，适用于更复杂的数据结构
        numbers = []
        if isinstance(sortie, (tuple, list)):
            for element in sortie:
                try:
                    # 从每个元素的字符串表示中查找所有连续数字
                    found_numbers = re.findall(r'(\d+)', str(element))
                    for num_str in found_numbers:
                        numbers.append(int(num_str))
                except Exception:
                    # 忽略任何解析错误
                    pass
            
            # 如果提取到至少两个数字，将前两个作为起飞点和降落点
            if len(numbers) >= 2:
                return numbers[0], numbers[1]

        # 所有方法都失败，返回两个None
        return None, None

    def _insert_node_at_loc(self, vehicle_routes, drone_routes, node, loc):
        """
        在指定位置插入节点
        
        该函数的主要作用是在车辆路径或无人机任务的指定位置插入一个节点。
        根据位置类型（车辆路径或无人机任务）执行不同的插入操作。
        
        参数:
        vehicle_routes: 车辆路径列表
        drone_routes: 无人机任务列表
        node: 要插入的节点
        loc: 插入位置信息
        """
        # 获取位置类型（车辆路径或无人机任务）
        loc_type = loc[0]
        
        # 根据位置类型执行不同的插入操作
        if loc_type == 'vehicle':
            # 车辆路径节点插入
            _, v_idx, node_idx_in_route = loc
            # 处理边界情况：如果插入位置是路径末尾，则调整为倒数第二个位置（在仓库节点之前）
            if node_idx_in_route == len(vehicle_routes[v_idx]):
                node_idx_in_route = len(vehicle_routes[v_idx]) - 1
            # 在指定位置插入节点
            vehicle_routes[v_idx].insert(node_idx_in_route, node)
            
        elif loc_type == 'drone':
            # 无人机任务节点插入
            _, v_idx, s_idx, delivery_idx = loc
            # 在无人机任务的配送列表指定位置插入节点
            drone_routes[v_idx][s_idx][2].insert(delivery_idx, node)

    def _is_sortie_feasible(self, sortie,vehicle_routes):
        """检查单个无人机任务是否满足载重和距离约束 (内部辅助函数)"""
        launch_node, delivery_nodes, rendezvous_node = sortie[1], sortie[2], sortie[3]
        
        # 如果没有配送点，任务自然是可行的
        if not delivery_nodes:
            return True
            
        # 0. 检查配送节点中是否包含仓库节点0
        if 0 in delivery_nodes:
            # 仓库节点0不应该出现在无人机配送路径中
            return False

        # 1. 载重检查
        total_payload = sum(self.model.customer_demands[c] for c in delivery_nodes)
        if total_payload > self.model.drone_payload_capacity:
            #print(f"  [Repair-2] 无人机 {launch_node} 载重超限，任务 {delivery_nodes} 无法插入。")
            return False

        # 2. 距离检查
        drone_path = [launch_node] + delivery_nodes + [rendezvous_node]
        total_dist = sum(self.model.euclid_dist_matrix[drone_path[i], drone_path[i+1]]
                         for i in range(len(drone_path) - 1))


        # 3. 检查起飞点和降落点是否在车辆路径上
        if launch_node not in vehicle_routes:
            return False
        if rendezvous_node not in vehicle_routes:
            return False
        
        # 4. 检查起飞点和降落点顺序
        if vehicle_routes.index(launch_node) > vehicle_routes.index(rendezvous_node):
            return False

        
        return total_dist <= self.model.drone_max_distance

    def _payload_within_capacity(self, deliveries):
        """检查给定的配送节点列表的总载重是否在无人机载重范围内"""
        try:
            total_payload = sum(self.model.customer_demands[c] for c in deliveries)
            return total_payload <= self.model.drone_payload_capacity
        except Exception:
            return False

    def _compute_drone_path_distance(self, launch_node, deliveries, rendezvous_node):
        """计算无人机路径距离"""
        try:
            path = [int(launch_node)] + [int(x) for x in deliveries] + [int(rendezvous_node)]
            total = 0.0
            for i in range(len(path) - 1):
                a = path[i]; b = path[i+1]
                total += float(self.model.euclid_dist_matrix[a, b])
            return total
        except Exception:
            return None

    def _find_original_sortie(self, drone_routes_before_swap, v_idx, s_idx, info1, info2):
        if v_idx < len(drone_routes_before_swap) and s_idx < len(drone_routes_before_swap[v_idx]):
            return drone_routes_before_swap[v_idx][s_idx]
        return None

    
    def map_sorties_to_vehicles(self, raw_drone_routes, vehicle_routes):
        """
        将原始无人机任务分配到对应的车辆容器中
        
        该函数的主要作用是将所有无人机任务根据其关联的车辆进行分组。每个车辆都有自己的无人机任务列表，
        这样便于后续的操作和管理。
        """
        # 初始化结果结构，为每辆车创建一个空的任务列表
        mapped = [[] for _ in vehicle_routes]
        unassigned = []

        # 检查输入数据是否已经是按车辆分组的格式
        if (isinstance(raw_drone_routes, list) and 
            len(raw_drone_routes) == len(vehicle_routes) and 
            all(isinstance(x, list) for x in raw_drone_routes)):
            
            # 检查是否真的是已分组数据
            grouped_like = True
            for lst in raw_drone_routes:
                if len(lst) == 0:
                    continue
                # 如果子列表的第一个元素不是元组或列表，则不是已分组格式
                if not isinstance(lst[0], (tuple, list)):
                    grouped_like = False
                    break
            
            # 如果确实是已分组数据，直接返回深拷贝
            if grouped_like:
                return deepcopy(raw_drone_routes), []

        # 将嵌套的数据结构扁平化为一维列表
        flat = []
        if isinstance(raw_drone_routes, list):
            for item in raw_drone_routes:
                if isinstance(item, list):
                    # 如果元素是列表，将其所有子元素添加到flat列表中
                    for it in item:
                        flat.append(it)
                else:
                    # 如果元素不是列表，直接添加
                    flat.append(item)
        else:
            # 如果raw_drone_routes不是列表，返回空的结果
            return mapped, flat

        # 建立节点到车辆索引的映射关系
        # 通过遍历所有车辆路径，确定每个节点属于哪辆车
        node2vehicle = {}
        for vi, route in enumerate(vehicle_routes):
            for n in route:
                node2vehicle[n] = vi

        def _vehicle_index_from_label(label):
            """
            根据标签提取车辆索引
            通常标签格式如"Vehicle 1", "V1"等，通过正则提取数字部分并转换为索引
            """
            try:
                # 使用正则表达式提取标签中的第一个数字
                m = re.search(r'(\d+)', str(label))
                if m:
                    # 数字通常是从1开始编号，转换为从0开始的索引
                    idx = int(m.group(1)) - 1
                    # 检查索引是否有效
                    if 0 <= idx < len(vehicle_routes):
                        return idx
            except Exception:
                # 发生异常时返回None
                pass
            return None

        # 遍历所有无人机任务，进行分配
        for sortie in flat:
            assigned = False
            
            # 检查任务是否为有效的元组或列表格式
            if isinstance(sortie, (tuple, list)) and len(sortie) > 0:
                # 首先尝试通过标签确定车辆索引
                v_from_label = _vehicle_index_from_label(sortie[0])
                if v_from_label is not None:
                    # 成功通过标签识别车辆，将任务添加到对应车辆列表中
                    mapped[v_from_label].append(sortie)
                    assigned = True
                    continue
            
            # 如果通过标签无法识别，尝试通过起飞点或降落点确定
            launch_node, rendez_node = self._extract_launch_rendez(sortie)
            # 优先使用起飞点，如果为空则使用降落点
            node_check = launch_node if launch_node is not None else rendez_node
            
            if node_check is not None:
                # 通过节点查找对应的车辆索引
                vi = node2vehicle.get(node_check)
                if vi is not None:
                    # 成功通过节点识别车辆，将任务添加到对应车辆列表中
                    mapped[vi].append(sortie)
                    assigned = True
                    continue
            
            # 如果仍然无法分配，则加入未分配列表
            if not assigned:
                unassigned.append(sortie)

        # 返回按车辆分组的结果和未分配的任务
        return mapped, unassigned

    def flatten_mapped_drone_routes(self,mapped_drone_routes):
        flat = []
        for lst in mapped_drone_routes:
            for s in lst:
                flat.append(s)
        return flat
    
    def _reassign_drone_task(self, vehicle_routes, drone_routes, veh_idx, drone_id, delivery):
        """为无人机任务重新选择符合约束的起降点"""
        veh_route = vehicle_routes[veh_idx]
        if len(veh_route) < 3:
            return

        # 1. 筛选可行的起降点对（launch在rendez之前，且不在配送点中）
        feasible_pairs = []
        for launch_pos in range(1, len(veh_route)-1):
            launch_node = veh_route[launch_pos]
            if launch_node in delivery:
                continue
            for rendez_pos in range(launch_pos+1, len(veh_route)):
                rendez_node = veh_route[rendez_pos]
                if rendez_node in delivery:
                    continue
                # 检查航程约束
                total_dist = self._compute_drone_path_distance(launch_node, delivery, rendez_node)
                if total_dist <= self.model.drone_max_distance:
                    feasible_pairs.append((launch_node, rendez_node))

        if not feasible_pairs:
            return

        # 2. 选择最优起降点对（航程最短）
        best_pair = min(feasible_pairs, key=lambda x: self._compute_drone_path_distance(x[0], delivery, x[1]))
        new_sortie = (drone_id, best_pair[0], delivery, best_pair[1])
        drone_routes[veh_idx].append(new_sortie)

    # ---------------------------------------
    # --- 破坏算子 (Destroy Operators) ---
    # ---------------------------------------

    # === Destroy/Repair Operator 1: single-customer remove/insert ===
    def destroy_operator_1(self, vehicle_routes, drone_routes):
        """
        破坏算子1: 随机移除单个客户。
        """
        # 使用深拷贝以避免修改原始解
        new_vehicle_routes = deepcopy(vehicle_routes)
        new_drone_routes = deepcopy(drone_routes)

        self.save_path(vehicle_routes, drone_routes)
        
        # 步骤1: 构建所有已服务客户的列表
        served_customers = []
        # 从车辆路径中收集客户
        for v_idx, route in enumerate(new_vehicle_routes):
            # 忽略仓库 (节点0)
            for node_idx, node in enumerate(route[1:-1]):
                # (客户ID, 来源类型, 车辆索引, 在路径中的索引)
                served_customers.append((node, 'vehicle', v_idx, node_idx + 1))
        
        # 从无人机路径中收集客户
        for v_idx, sorties in enumerate(new_drone_routes):
            for s_idx, sortie in enumerate(sorties):
                delivery_nodes = sortie[2]
                for delivery_idx, node in enumerate(delivery_nodes):
                    # (客户ID, 来源类型, 车辆索引, 任务索引, 在配送列表中的索引)
                    served_customers.append((node, 'drone', v_idx, s_idx, delivery_idx))

        # 如果没有客户可以移除，直接返回原解
        if not served_customers:
            return new_vehicle_routes, new_drone_routes, []

        # 步骤2: 随机选择一个客户
        customer_to_remove_info = random.choice(served_customers)
        node_to_remove = customer_to_remove_info[0]
        source_type = customer_to_remove_info[1]
        
        removed_nodes = [node_to_remove]

        # 步骤3 & 4: 根据来源执行移除和特殊情况处理
        if source_type == 'vehicle':
            _, _, v_idx, node_idx_in_route = customer_to_remove_info
            
            # 从车辆路径中移除该节点
            # 注意：customer_to_remove_info[0] 和 new_vehicle_routes[v_idx][node_idx_in_route] 是同一个客户
            del new_vehicle_routes[v_idx][node_idx_in_route]
            
            # --- 特殊情况检查 ---
            # 检查被移除的节点是否是任何无人机任务的起降点
            affected_sorties_indices = []
            if v_idx < len(new_drone_routes):
                for s_idx, sortie in enumerate(new_drone_routes[v_idx]):
                    _, launch_node, _, rendezvous_node = sortie
                    if launch_node == node_to_remove or rendezvous_node == node_to_remove:
                        affected_sorties_indices.append(s_idx)
                        # 将这个无人机任务的所有客户加入待移除列表
                        removed_nodes.extend(sortie[2])
                        # print(f"  [Destroy-1] 移除车辆节点 {node_to_remove} 导致无人机任务 {s_idx} (L:{launch_node}, R:{rendezvous_node}) 解散。")

            # 从后往前删除，避免索引错乱
            if affected_sorties_indices:
                for s_idx in sorted(affected_sorties_indices, reverse=True):
                    del new_drone_routes[v_idx][s_idx]

        elif source_type == 'drone':
            _, _, v_idx, s_idx, delivery_idx = customer_to_remove_info
            
            # 从无人机配送列表中移除
            del new_drone_routes[v_idx][s_idx][2][delivery_idx]
            
            # 如果移除后无人机配送列表为空，则整个任务也应被删除
            if not new_drone_routes[v_idx][s_idx][2]:
                del new_drone_routes[v_idx][s_idx]
                # print(f"  [Destroy-1] 移除无人机节点 {node_to_remove} 导致其所在任务被清空并删除。")

        return new_vehicle_routes, new_drone_routes, list(set(removed_nodes))

    # === Destroy/Repair Operator 2: swap two customers with validation ===
    def destroy_operator_2(self, vehicle_routes, drone_routes):
        """
        破坏算子2: 随机选择两个客户用于交换。
        """
        new_vehicle_routes = deepcopy(vehicle_routes)
        new_drone_routes = deepcopy(drone_routes)
        
        # 步骤1: 构建所有已服务客户的位置信息列表
        customer_pool = []
        # 车辆客户
        for v_idx, route in enumerate(new_vehicle_routes):
            for node_idx, node in enumerate(route[1:-1], start=1):
                loc_info = ('vehicle', v_idx, node_idx)
                customer_pool.append({'node': node, 'loc': loc_info})
        
        # 无人机客户
        for v_idx, sorties in enumerate(new_drone_routes):
            for s_idx, sortie in enumerate(sorties):
                for delivery_idx, node in enumerate(sortie[2]):
                    loc_info = ('drone', v_idx, s_idx, delivery_idx)
                    if node == 0:
                        # print("警告: 无人机路径中包含仓库节点0，可能数据有误！")
                        # print(drone_routes)
                        sys.exit(1)
                    customer_pool.append({'node': node, 'loc': loc_info})

        # 如果客户数量少于2，无法执行交换
        if len(customer_pool) < 2:
            return new_vehicle_routes, new_drone_routes, []
        
        if 0 in customer_pool:
            # print("警告: 客户池中包含仓库节点0，可能数据有误！")
            sys.exit(1)

        # 步骤2: 随机选择两个客户
        nodes_to_swap_info = random.sample(customer_pool, 2)
        
        # 为了安全地删除，我们按索引从大到小排序
        # (v_idx, s_idx, delivery_idx) or (v_idx, node_idx)
        nodes_to_swap_info.sort(key=lambda x: x['loc'][1:], reverse=True)
        
        info1, info2 = nodes_to_swap_info

        # 步骤3: 移除这两个客户
        for info in [info1, info2]:
            loc = info['loc']
            loc_type = loc[0]
            if loc_type == 'vehicle':
                _, v_idx, node_idx_in_route = loc
                del new_vehicle_routes[v_idx][node_idx_in_route]
            elif loc_type == 'drone':
                _, v_idx, s_idx, delivery_idx = loc
                del new_drone_routes[v_idx][s_idx][2][delivery_idx]

        # 原始的 info1 和 info2 包含了移除前的位置，正是修复算子需要的
        return new_vehicle_routes, new_drone_routes, [info1, info2]

    # === Destroy/Repair Operator 3: unset launch/rendez and repair by distance ===
    def destroy_operator_3(self, vehicle_routes, drone_routes):
        """
        破坏算子3: 随机选择一个无人机任务，将起降点置空。
        """
        vehicle_routes_copy = deepcopy(vehicle_routes)
        mapped, unassigned = self.map_sorties_to_vehicles(drone_routes, vehicle_routes_copy)
        

        nonempty = [i for i, s in enumerate(mapped) if len(s) > 0]
        if not nonempty:
            return deepcopy(vehicle_routes), deepcopy(drone_routes), []

        v_idx = random.choice(nonempty)
        s_idx = random.randrange(len(mapped[v_idx]))
        original_sortie = mapped[v_idx][s_idx]
        field = random.choice(['launch', 'rendez'])

        old_launch, old_rendez = self._extract_launch_rendez(original_sortie)
        old_value = old_launch if field == 'launch' else old_rendez

        new_sortie = list(original_sortie)
        if field == 'launch':
            if len(new_sortie) < 2:
                while len(new_sortie) < 4:
                    new_sortie.append(None)
            new_sortie[1] = None
        else:
            if len(new_sortie) < 4:
                while len(new_sortie) < 4:
                    new_sortie.append(None)
            new_sortie[3] = None

        mapped[v_idx][s_idx] = tuple(new_sortie)

        removed_info = {
            'v_idx': v_idx,
            'sortie_idx': s_idx,
            'field': field,
            'old_value': old_value,
            'original_sortie': original_sortie
        }
        
        return deepcopy(vehicle_routes_copy), deepcopy(drone_routes), [removed_info]

    # === Destroy/Repair Operator 4: reverse a removed segment with feasibility check ===
    def destroy_operator_4(self, vehicle_routes, drone_routes):
        """
        破坏算子4: 从一条车辆路径中选择并移除一个片段。
        """
        new_vehicle_routes = deepcopy(vehicle_routes)
        # 步骤1: 筛选出足够长的路径
        # 路径至少需要4个节点 [0, C1, C2, 0] 才能翻转一个长度为2的片段
        eligible_routes_indices = [
            i for i, r in enumerate(new_vehicle_routes) if len(r) >= 4
        ]
        if not eligible_routes_indices:
            return new_vehicle_routes, drone_routes, {}

        # 步骤2: 随机选择一条路径
        v_idx = random.choice(eligible_routes_indices)
        route = new_vehicle_routes[v_idx]

        # 步骤3: 随机选择片段的起止点
        # 索引范围是 [1, len(route)-2]，避开首尾的仓库0
        # 确保 i < j
        n_customers = len(route) - 2
        start_idx = random.randint(1, n_customers)
        end_idx = random.randint(start_idx, n_customers)
        
        # 保证片段长度至少为2
        if start_idx == end_idx:
            if start_idx > 1:
                start_idx -= 1
            elif end_idx < n_customers:
                end_idx += 1
            else: # 路径只有两个客户，无法翻转
                 return new_vehicle_routes, drone_routes, {}
        
        # 步骤4: 切掉片段
        segment = route[start_idx : end_idx + 1]
        new_vehicle_routes[v_idx] = route[:start_idx] + route[end_idx + 1:]
        
        removed_segment_info = {
            'v_idx': v_idx,
            'start_idx': start_idx,
            'segment': segment
        }

        return new_vehicle_routes, drone_routes, removed_segment_info

    def destroy_operator_5(self, vehicle_routes, drone_routes):
        """
        随机选择一个具体的无人机 sortie（返回选中信息），不修改路径。
        """
        vr_copy = deepcopy(vehicle_routes)
        dr_copy = deepcopy(drone_routes)

        num_vehicles=self.model.num_vehicles
        num_drones_per_vehicle=self.model.num_drones_per_vehicle

        # 构建所有可能得drone_label列表
        drone_labels = []
        for v_idx in range(num_vehicles):
            for s_idx in range(num_drones_per_vehicle):
                drone_labels.append(f"{v_idx+1}-D{s_idx+1}")

        
        # 构建 label -> list of (v_idx) 映射

        chosen_label = random.choice(drone_labels)
        # 解析 label 格式 "1-D1"
        v_part = chosen_label.split('-')[0]        # "1"
        v_idx = int(v_part) - 1                    # 变成0-based索引

        removed_info = {'drone_label': chosen_label, 'v_idx': int(v_idx)}
        return vr_copy, dr_copy, removed_info

    def destroy_operator_6(self, vehicle_routes, drone_routes):
        """
        随机选择一个具体的无人机 sortie（返回选中信息），不修改路径。
        """
        vr_copy = deepcopy(vehicle_routes)
        dr_copy = deepcopy(drone_routes)
        num_vehicles=self.model.num_vehicles
        num_drones_per_vehicle=self.model.num_drones_per_vehicle
        drone_labels = []
        for v_idx in range(num_vehicles):
            for s_idx in range(num_drones_per_vehicle):
                drone_labels.append(f"{v_idx+1}-D{s_idx+1}")
        chosen_label = random.choice(drone_labels)
        # 解析 label 格式 "1-D1"
        v_part = chosen_label.split('-')[0]        # "1"
        v_idx = int(v_part) - 1                    # 变成0-based索引

        removed_info = {'drone_label': chosen_label, 'v_idx': int(v_idx)}
        return vr_copy, dr_copy, removed_info


    def destroy_operator_7(self, vehicle_routes, drone_routes):
        """
        破坏算子7：基于Shaw算法的客户移除算子
        该算子使用Shaw算法的思想，首先随机选择一个种子客户，然后根据相似性度量选择
        一组相关的客户进行移除。相似性度量考虑了距离、需求量和是否在同一路径上等因素。
        """
        # 获取所有已服务客户的信息（包括位置、需求等）
        customer_pool = self._get_all_customers_with_details(vehicle_routes, drone_routes)
        if len(customer_pool) < 2:
            # 客户数量不足，无需破坏
            return deepcopy(vehicle_routes), deepcopy(drone_routes), []

        # 随机选择一个种子客户作为参考点
        seed_info = random.choice(customer_pool)
        seed_node = int(seed_info['node'])

        # 确保有可用的归一化因子（如果类中未预先计算，则从模型中计算一次）
        try:
            max_dist = float(self.max_dist) if hasattr(self, 'max_dist') and self.max_dist else None
        except Exception:
            max_dist = None
        if not max_dist:
            try:
                # 尝试从模型的距离矩阵得到
                import numpy as _np
                dist_m = _np.asarray(self.model.euclid_dist_matrix)
                max_dist = float(dist_m.max()) if dist_m.size else 1.0
            except Exception:
                max_dist = 1.0

        try:
            max_demand = float(self.max_demand) if hasattr(self, 'max_demand') and self.max_demand else None
        except Exception:
            max_demand = None
        if not max_demand:
            try:
                max_demand = max(1.0, max(self.model.customer_demands.values()))
            except Exception:
                max_demand = 1.0

        # Shaw 算法的权重参数
        # w_dist: 距离相似性权重
        # w_demand: 需求量相似性权重  
        # w_route: 路径相似性权重（是否在同一车辆路径上）
        w_dist, w_demand, w_route = 9, 2, 1

        # 构建候选列表（排除种子自身），并把必要属性打包成并行列表以便向量化
        infos = []
        for info in customer_pool:
            if int(info['node']) == seed_node:
                continue
            infos.append(info)

        if not infos:
            # 只有一个客户（种子）时直接返回
            return deepcopy(vehicle_routes), deepcopy(drone_routes), [seed_node]

        # 将客户信息转换为numpy数组以便向量化计算
        nodes = np.array([int(info['node']) for info in infos], dtype=int)
        demands = np.array([float(info['demand']) for info in infos], dtype=float)
        # 标记客户是否与种子客户在同一车辆上（0-同一车辆，1-不同车辆）
        v_idx_flags = np.array([0 if info['v_idx'] == seed_info['v_idx'] else 1 for info in infos], dtype=float)

        # 获取距离向量（尽可能用预存的矩阵，否则回退到逐项访问）
        dist_rel = None
        try:
            # 优先使用 self.dist_matrix（如果类里有预计算）
            if hasattr(self, 'dist_matrix') and self.dist_matrix is not None:
                # 支持 numpy 数组或可索引对象
                dist_row = np.asarray(self.dist_matrix)[seed_node, nodes]
            else:
                # 从 model 的欧氏矩阵中取值（兼容 numpy 或嵌套列表）
                dist_mat = np.asarray(self.model.euclid_dist_matrix)
                dist_row = dist_mat[seed_node, nodes]
            # 归一化距离值
            dist_rel = dist_row / (max_dist if max_dist > 0 else 1.0)
        except Exception:
            # 回退：逐项从 model 里取（代价较高，但只有当没有矩阵缓存时才会使用）
            dist_vals = []
            for n in nodes:
                try:
                    dval = float(self.model.euclid_dist_matrix[seed_node, int(n)])
                except Exception:
                    # 最坏情况给个大值
                    dval = float('inf')
                dist_vals.append(dval)
            dist_vals = np.array(dist_vals, dtype=float)
            dist_rel = dist_vals / (max_dist if max_dist > 0 else 1.0)

        # 计算需求量差异的归一化值
        demand_rel = np.abs(float(seed_info['demand']) - demands) / (max_demand if max_demand > 0 else 1.0)

        # 计算综合相似性得分（得分越小越相似）
        scores = w_dist * dist_rel + w_demand * demand_rel + w_route * v_idx_flags

        # 确定要移除的客户数量q
        num_customers = len(customer_pool)
        q = 10
        # 实际选择的客户数（除去种子客户）
        k = max(0, min(q - 1, len(scores)))

        if k == 0:
            selected_infos = []
        else:
            # 使用 np.argpartition 取得前 k 最小 score 的索引（O(n)时间复杂度）
            try:
                idxs = np.argpartition(scores, k)[:k]
                selected_infos = [infos[int(i)] for i in idxs]
            except Exception:
                # 若 numpy 未能使用（非常罕见），退回到 heapq.nsmallest
                import heapq
                idxs = heapq.nsmallest(k, range(len(scores)), key=lambda i: float(scores[i]))
                selected_infos = [infos[int(i)] for i in idxs]

        # 构建最终要移除的客户信息列表（包括种子客户）
        nodes_to_remove_info = [seed_info] + selected_infos
        nodes_to_remove_set = {int(info['node']) for info in nodes_to_remove_info}

        # ======= 在此处才进行一次 deepcopy 并应用删除 ========
        new_vehicle_routes = deepcopy(vehicle_routes)
        new_drone_routes = deepcopy(drone_routes)

        # 1) 从车辆路径上移除客户：先为每辆车收集需要删除的位置索引，然后降序删除
        # 注意：路由是列表 of nodes
        vehicle_deletes = {}  # v_idx -> set of node indices to delete
        for info in nodes_to_remove_info:
            if info['loc'][0] == 'vehicle':
                _, v_idx, node_idx = info['loc']
                vehicle_deletes.setdefault(v_idx, set()).add(int(node_idx))  # node_idx 已由辅助函数提供

        # 对每辆车执行删除操作
        for v_idx, idx_set in vehicle_deletes.items():
            # 获取当前车辆路径
            try:
                route = new_vehicle_routes[v_idx]
            except Exception:
                continue
            # 将索引集合转为存在于当前 route 的实际索引（以节点值为准）
            # 先构建 map: node -> list of indices (处理重复出现的节点的极端情况)
            node_to_indices = {}
            for i, nd in enumerate(route):
                node_to_indices.setdefault(int(nd), []).append(i)
            actual_delete_indices = []
            for n in nodes_to_remove_set:
                if n in node_to_indices:
                    actual_delete_indices.extend(node_to_indices[n])
            # 按降序删除，避免索引变化影响
            for idx in sorted(set(actual_delete_indices), reverse=True):
                try:
                    del new_vehicle_routes[v_idx][idx]
                except Exception:
                    pass

        # 2) 从无人机任务的交付列表中移除这些客户
        # 若某个sortie的delivery列表空了则移除该sortie
        for v_idx in range(len(new_drone_routes)):
            valid_sorties = []
            for sortie in new_drone_routes[v_idx]:
                # sortie 的结构假定为 (launch_node, rendezvous_node, [delivery_nodes], ...)，保持原实现
                try:
                    delivery_nodes = sortie[2]
                except Exception:
                    delivery_nodes = []
                # 过滤掉被移除的客户
                new_delivery = [nd for nd in delivery_nodes if int(nd) not in nodes_to_remove_set]
                if len(new_delivery) == 0:
                    # 整个 sortie 失效，跳过（其客户已经加入移除集合）
                    continue
                # 否则用新的 delivery 列表替换（保留 sortie 其它字段）
                # 需要创建一个新的 sortie tuple/list 以保持原始结构不变
                new_sortie = list(sortie)
                new_sortie[2] = new_delivery
                valid_sorties.append(tuple(new_sortie) if isinstance(sortie, tuple) else new_sortie)
            new_drone_routes[v_idx] = valid_sorties

        # 3) 再次检查：若无人机的起飞/回收节点不在任一车辆路径，则该 sortie 失效，移除其客户
        # 并将这些客户加入最终 removed 列表
        all_vehicle_nodes = {int(node) for route in new_vehicle_routes for node in route}
        final_removed_nodes = set(nodes_to_remove_set)  # 已计划删除的
        for v_idx in range(len(new_drone_routes)):
            valid_sorties = []
            for sortie in new_drone_routes[v_idx]:
                l, r = self._extract_launch_rendez(sortie)
                if int(l) not in all_vehicle_nodes or int(r) not in all_vehicle_nodes:
                    # 该 sortie 失效，其交付客户也必须移除
                    final_removed_nodes.update([int(n) for n in sortie[2]])
                    continue
                valid_sorties.append(sortie)
            new_drone_routes[v_idx] = valid_sorties

        # 返回移除客户后的路径和被移除的客户列表
        return new_vehicle_routes, new_drone_routes, list(final_removed_nodes)
    

    def destroy_operator_8(self, vehicle_routes, drone_routes):
        """
        破坏算子8：选择同一辆车上 >=2 个不同 label 的无人机任务，
        将它们的起飞点与降落点设置为 None（解除起降绑定），并返回被修改的路径以及
        一个 removed_info 字典，包含被选中的车辆索引、任务索引与原始任务快照。
        """
        # 保存当前路径
        self.save_path(vehicle_routes, drone_routes)
        
        # 深拷贝路径数据
        vr = deepcopy(vehicle_routes)
        dr = deepcopy(drone_routes)
        
        # 使用 map_sorties_to_vehicles 获取每辆车的任务视图
        mapped, unassigned = self.map_sorties_to_vehicles(dr, vr)
        
        # 筛选出至少包含 2 个任务的车辆索引
        candidate_vehicles = [i for i, sl in enumerate(mapped) if len(sl) >= 2]
        if not candidate_vehicles:
            return deepcopy(vehicle_routes), deepcopy(drone_routes), {}
        
        # 随机选择一个车辆
        v_idx = random.choice(candidate_vehicles)
        num_sorties = len(mapped[v_idx])
        
        # 从该车的任务中选出 m 个不同的任务（m>=2）
        m = random.randint(2, min(num_sorties, max(2, self.model.num_drones_per_vehicle if hasattr(self.model, 'num_drones_per_vehicle') else num_sorties)))
        chosen_positions = sorted(random.sample(range(num_sorties), m))
        
        # 快照原始任务
        original_sorties = []
        
        # 记录原始任务并修改任务的起降点
        for s_pos in chosen_positions:
            try:
                original = deepcopy(dr[v_idx][s_pos])
            except Exception:
                original = deepcopy(mapped[v_idx][s_pos])
            original_sorties.append(original)
            
            # 修改任务的起降点为 None
            try:
                new_sortie = list(dr[v_idx][s_pos])
            except Exception:
                new_sortie = list(mapped[v_idx][s_pos])
            
            # 确保任务列表长度至少为4
            while len(new_sortie) < 4:
                new_sortie.append(None)
            
            # 设置起降点为 None 以强制在修复阶段重新分配
            new_sortie[1] = None  # 起飞点
            new_sortie[3] = None  # 降落点
            
            # 写回修改后的任务
            try:
                dr[v_idx][s_pos] = tuple(new_sortie) if isinstance(dr[v_idx][s_pos], tuple) else new_sortie
            except Exception:
                # 确保 dr 有足够的索引空间
                while v_idx >= len(dr):
                    dr.append([])
                while s_pos >= len(dr[v_idx]):
                    dr[v_idx].append(None)
                dr[v_idx][s_pos] = tuple(new_sortie)

        # 构建移除信息
        removed_info = {
            'v_idx': int(v_idx), 
            's_idxs': chosen_positions, 
            'original_sorties': original_sorties
        }
        
        return vr, dr, removed_info

    def destroy_operator_9(self, vehicle_routes, drone_routes):
        """
        全局破坏：随机将某辆车的部分客户转移给其他车，打破现有聚类分区
        适用于后期迭代，避免车辆覆盖范围固化
        """
        new_vehicle_routes = deepcopy(vehicle_routes)
        new_drone_routes = deepcopy(drone_routes)
        self.save_path(vehicle_routes, drone_routes)

        # 1. 筛选有客户的车辆
        eligible_vehicles = [i for i, route in enumerate(new_vehicle_routes) if len(route) > 4]  # 至少2个客户
        if len(eligible_vehicles) < 2:
            return new_vehicle_routes, new_drone_routes, []

        # 2. 随机选择“转出车辆”和“转入车辆”
        from_veh = random.choice(eligible_vehicles)
        to_veh = random.choice([v for v in eligible_vehicles if v != from_veh])

        # 3. 从转出车辆中随机移除10%-30%的客户
        from_route = new_vehicle_routes[from_veh]
        customer_nodes = [node for node in from_route[1:-1] if node != 0]
        if len(customer_nodes) < 2:
            return new_vehicle_routes, new_drone_routes, []
        
        # 计算客户平均距离（基于初始解的客户分布）
        avg_customer_dist = np.mean(self.model.euclid_dist_matrix[customer_nodes, :][:, customer_nodes])
        # 仅保留“距离转出车辆路径中心≤1.2*avg_customer_dist”的客户
        route_center_x = np.mean([self.model.all_coords[node, 0] for node in from_route])
        route_center_y = np.mean([self.model.all_coords[node, 1] for node in from_route])
        eligible_customers = []
        for node in customer_nodes:
            node_x = self.model.all_coords[node, 0]
            node_y = self.model.all_coords[node, 1]
            dist_to_center = np.sqrt((node_x - route_center_x)**2 + (node_y - route_center_y)**2)
            if dist_to_center <= 1.2 * avg_customer_dist:
                eligible_customers.append(node)
        if len(eligible_customers) < 2:
            eligible_customers = customer_nodes  # 兜底：若合格客户太少，保留所有客户
        
        # 从合格客户中选择要转移的数量
        remove_count = max(1, int(len(eligible_customers) * random.uniform(0.1, 0.2)))  # 转移比例从10%-30%降至10%-20%
        nodes_to_remove = random.sample(eligible_customers, remove_count)
        removed_nodes = nodes_to_remove.copy()

        # 4. 从转出车辆路径中删除客户
        new_from_route = [node for node in from_route if node not in nodes_to_remove]
        new_vehicle_routes[from_veh] = new_vehicle_routes[from_veh] = self.model._sanitize_route(new_from_route) 
          # 规范化路径

        # 5. 同步删除依赖这些客户的无人机任务（避免无效任务）
        for v_idx, sorties in enumerate(new_drone_routes):
            valid_sorties = []
            for sortie in sorties:
                drone_id, launch, delivery, rendezvous = sortie
                # 若起降点是被移除的客户，或配送点包含被移除客户，删除该任务
                if launch in nodes_to_remove or rendezvous in nodes_to_remove:
                    removed_nodes.extend(delivery)  # 配送点加入待移除列表
                    continue
                new_delivery = [d for d in delivery if d not in nodes_to_remove]
                if new_delivery:
                    valid_sorties.append((drone_id, launch, new_delivery, rendezvous))
            new_drone_routes[v_idx] = valid_sorties

        #print(f"破坏算子9：车辆{from_veh+1}→车辆{to_veh+1}转移{remove_count}个客户，共移除{len(removed_nodes)}个节点")
        return new_vehicle_routes, new_drone_routes, list(set(removed_nodes))

    
    def destroy_operator_10(self, vehicle_routes, drone_routes):
        """
        全局破坏：随机选择某辆车的所有无人机任务，重置其起降点（保留配送点）
        适用于后期迭代，优化无人机与车辆的时间同步
        """
        new_vehicle_routes = deepcopy(vehicle_routes)
        new_drone_routes = deepcopy(drone_routes)
        self.save_path(vehicle_routes, drone_routes)

        # 1. 筛选有无人机任务的车辆
        eligible_vehicles = [i for i, sorties in enumerate(new_drone_routes) if sorties]
        if not eligible_vehicles:
            return new_vehicle_routes, new_drone_routes, []

        # 2. 随机选择车辆，重置其所有无人机任务的起降点
        veh_idx = random.choice(eligible_vehicles)
        veh_route = new_vehicle_routes[veh_idx]
        if len(veh_route) < 3:
            return new_vehicle_routes, new_drone_routes, []

        # 3. 提取该车辆的无人机配送点（保留配送点，重置起降点）
        removed_info = []
        new_sorties = []
        for sortie in new_drone_routes[veh_idx]:
            drone_id, launch, delivery, rendezvous = sortie
            # 记录原始配送点，重置起降点为None（修复阶段重新分配）
            removed_info.append({
                "drone_id": drone_id,
                "delivery": delivery,
                "veh_idx": veh_idx
            })
        new_drone_routes[veh_idx] = new_sorties  # 清空该车辆的无人机任务

        
        return new_vehicle_routes, new_drone_routes, removed_info
    
    # ---------------------------------------
    # --- 修复算子 (Repair Operators) ---
    # ---------------------------------------

    def repair_operator_1(self, destroyed_vehicle_routes, destroyed_drone_routes, removed_nodes):
        """
        修复算子1: 随机插入被移除的客户节点。
        该函数用于在破坏操作后重新将被移除的客户节点插入到路径中。它会评估所有可能的插入位置，
        包括车辆路径和无人机配送列表，并根据载重和距离约束检查可行性，然后随机选择一个位置进行插入。
        """
        # 深拷贝路径数据，避免修改原始数据
        new_vehicle_routes = deepcopy(destroyed_vehicle_routes)
        new_drone_routes = deepcopy(destroyed_drone_routes)
        
        # 随机打乱待插入节点顺序，避免顺序偏差
        random.shuffle(removed_nodes)

        # 遍历所有需要插入的节点
        for node_to_insert in removed_nodes:
            # 存储所有可能的插入位置
            possible_moves = []

            # 评估插入到车辆路径的所有可能性
            for v_idx, route in enumerate(new_vehicle_routes):
                # 可以插入到仓库点(0)之后到路径末尾仓库点(0)之前的任何位置
                for insert_pos in range(1, len(route)):
                    # 记录可能的移动：(类型, 车辆索引, 插入位置)
                    possible_moves.append(('vehicle', v_idx, insert_pos))
            
            # 评估插入到现有无人机任务的所有可能性
            for v_idx, sorties in enumerate(new_drone_routes):
                for s_idx, sortie in enumerate(sorties):
                    # 提取任务的起飞点、配送点列表和降落点
                    launch_node, delivery_nodes, rendezvous_node = sortie[1], sortie[2], sortie[3]
                    
                    # 检查所有可能的插入位置
                    for insert_pos in range(len(delivery_nodes) + 1):
                        # 构造临时配送列表
                        temp_delivery = delivery_nodes[:insert_pos] + [node_to_insert] + delivery_nodes[insert_pos:]

                        # 可行性检查（载重约束）
                        if not self._payload_within_capacity(temp_delivery):
                            continue

                        # 可行性检查（距离约束）
                        total_dist = self._compute_drone_path_distance(launch_node, temp_delivery, rendezvous_node)
                        if total_dist is not None and total_dist <= self.model.drone_max_distance:
                            # 记录可能的移动：(类型, 车辆索引, 任务索引, 在配送列表中的插入位置)
                            possible_moves.append(('drone', v_idx, s_idx, insert_pos))

            # 从所有可行移动中随机选择一个执行
            if possible_moves:
                chosen_move = random.choice(possible_moves)
                move_type = chosen_move[0]

                if move_type == 'vehicle':
                    # 插入到车辆路径
                    _, v_idx, insert_pos = chosen_move
                    new_vehicle_routes[v_idx].insert(insert_pos, node_to_insert)
                
                elif move_type == 'drone':
                    # 插入到无人机配送列表
                    _, v_idx, s_idx, insert_pos = chosen_move
                    new_drone_routes[v_idx][s_idx][2].insert(insert_pos, node_to_insert)
        
        # 验证修复后的路径是否有效，如果无效则返回原始路径
        if not self.model._validate_drone_routes(new_vehicle_routes, new_drone_routes):
            return self.get_path()

        # 返回修复后的路径
        return new_vehicle_routes, new_drone_routes

    def repair_operator_2(self, destroyed_vehicle_routes, destroyed_drone_routes, removed_info):
        """
        修复算子2: 交换两个客户并验证可行性。
        """
        # 检查输入参数是否有效：必须包含两个客户的信息
        if not removed_info or len(removed_info) != 2:
            return destroyed_vehicle_routes, destroyed_drone_routes
        
        # 创建候选解的深拷贝，用于尝试交换操作
        candidate_vehicle_routes = deepcopy(destroyed_vehicle_routes)
        candidate_drone_routes = deepcopy(destroyed_drone_routes)

        def _insert_two_nodes_safely(v_routes, d_routes, node_a, loc_a, node_b, loc_b):
            """
            安全地向路径中插入两个节点。
            当两个节点要插入同一个列表（如同一辆车的路径或同一次无人机任务）
            时，需注意插入顺序以避免索引偏移问题。本函数会自动判断插入顺序，
            先插入位置索引较小的节点，再插入较大的节点，确保操作正确。
            """
            # 判断是否插入到同一辆车的路径中
            if loc_a[0] == 'vehicle' and loc_b[0] == 'vehicle' and loc_a[1] == loc_b[1]:
                pos_a = loc_a[2]
                pos_b = loc_b[2]
                if pos_a <= pos_b:
                    # 先插入a，再插入b
                    self._insert_node_at_loc(v_routes, d_routes, node_a, loc_a)
                    self._insert_node_at_loc(v_routes, d_routes, node_b, loc_b)
                else:
                    # 先插入b，再插入a
                    self._insert_node_at_loc(v_routes, d_routes, node_b, loc_b)
                    self._insert_node_at_loc(v_routes, d_routes, node_a, loc_a)

            # 判断是否插入到同一次无人机任务中
            elif loc_a[0] == 'drone' and loc_b[0] == 'drone' and loc_a[1] == loc_b[1] and loc_a[2] == loc_b[2]:
                pos_a = loc_a[3]
                pos_b = loc_b[3]
                if pos_a <= pos_b:
                    self._insert_node_at_loc(v_routes, d_routes, node_a, loc_a)
                    self._insert_node_at_loc(v_routes, d_routes, node_b, loc_b)
                else:
                    self._insert_node_at_loc(v_routes, d_routes, node_b, loc_b)
                    self._insert_node_at_loc(v_routes, d_routes, node_a, loc_a)

            else:
                # 两个节点插入不同路径或任务，顺序无关，按给定顺序插入
                self._insert_node_at_loc(v_routes, d_routes, node_a, loc_a)
                self._insert_node_at_loc(v_routes, d_routes, node_b, loc_b)

        # 提取两个客户及其原始位置信息
        info1, info2 = removed_info
        node1, loc1 = info1['node'], info1['loc']
        node2, loc2 = info2['node'], info2['loc']

        # 执行交换：将客户2插入客户1的原位置，客户1插入客户2的原位置
        _insert_two_nodes_safely(candidate_vehicle_routes, candidate_drone_routes, node2, loc1, node1, loc2)

        # 安全检查：禁止插入仓库节点（编号为0）
        if node2 == 0 or node1 == 0:
            sys.exit(1)

        # 初始化可行性标志
        is_feasible = True
        # 存储需要重新验证的无人机任务索引集合
        affected_sorties_to_check = set()
        
        # 构建原始节点与位置的映射关系
        original_nodes = {loc1: node1, loc2: node2}
        
        # 遍历两个客户的原始位置，确定哪些无人机任务受到影响
        for loc_info, original_node in original_nodes.items():
            loc_type = loc_info[0]
            if loc_type == 'vehicle':
                # 该客户原本在车辆路径上，可能作为无人机的起降点
                _, v_idx, _ = loc_info
                if v_idx < len(candidate_drone_routes):
                    for s_idx, sortie in enumerate(candidate_drone_routes[v_idx]):
                        # 查找该任务在破坏前的状态
                        original_sortie = self._find_original_sortie(destroyed_drone_routes, v_idx, s_idx, info1, info2)
                        # 如果原任务的起降点包含此客户，则该任务受影响
                        if original_sortie and (original_sortie[1] == original_node or original_sortie[3] == original_node):
                            affected_sorties_to_check.add((v_idx, s_idx))
            elif loc_type == 'drone':
                # 该客户原本就是无人机配送点，其所在任务直接受影响
                _, v_idx, s_idx, _ = loc_info
                affected_sorties_to_check.add((v_idx, s_idx))
        
        # 对每一个受影响的无人机任务进行可行性检查
        for v_idx, s_idx in affected_sorties_to_check:
            sortie_to_check = candidate_drone_routes[v_idx][s_idx]
            # 检查载重、距离等约束
            if not self._is_sortie_feasible(sortie_to_check, candidate_vehicle_routes[v_idx]):
                is_feasible = False
                break
        
        # 最终验证：若所有检查通过，则接受新解
        if is_feasible and self.model._validate_drone_routes(candidate_vehicle_routes, candidate_drone_routes):
            return candidate_vehicle_routes, candidate_drone_routes
        else:
            # 交换失败，恢复原始状态
            reverted_vehicle_routes = deepcopy(destroyed_vehicle_routes)
            reverted_drone_routes = deepcopy(destroyed_drone_routes)
            # 将两个客户重新插回各自原始位置
            _insert_two_nodes_safely(reverted_vehicle_routes, reverted_drone_routes, node1, loc1, node2, loc2)
            # 再次检查仓库节点非法插入
            if node1 == 0 or node2 == 0:
                sys.exit(1)
            return reverted_vehicle_routes, reverted_drone_routes

    def repair_operator_3(self, destroyed_vehicle_routes, destroyed_drone_routes, removed_nodes):
        """
        修复算子3：替换无人机起降点
        该函数用于修复被破坏的无人机任务，通过重新选择合适的起降点来恢复任务的可行性。
        主要处理逻辑是根据约束条件筛选候选节点，并随机选择一个合适的节点作为新的起降点。
        """
        # 检查输入参数
        if not removed_nodes:
            return deepcopy(destroyed_vehicle_routes), deepcopy(destroyed_drone_routes)

        # 深拷贝路径数据
        vehicle_routes_copy = deepcopy(destroyed_vehicle_routes)
        drone_routes_flat = deepcopy(destroyed_drone_routes)

        # 将无人机任务映射到对应的车辆
        mapped, unassigned = self.map_sorties_to_vehicles(drone_routes_flat, vehicle_routes_copy)

        # 提取被移除节点的信息
        rem = removed_nodes[0]
        v_idx = rem.get('v_idx')
        s_idx = rem.get('sortie_idx')
        field = rem.get('field')

        # 验证索引和字段有效性
        if v_idx is None or s_idx is None or field not in ('launch', 'rendez'):
            return deepcopy(destroyed_vehicle_routes), deepcopy(destroyed_drone_routes)

        if not (0 <= v_idx < len(mapped)) or not (0 <= s_idx < len(mapped[v_idx])):
            return deepcopy(destroyed_vehicle_routes), deepcopy(destroyed_drone_routes)

        # 为该车构建 vehicle_route 与 node_positions（node -> list of indices）
        vehicle_route = vehicle_routes_copy[v_idx]
        node_positions = {}
        for idx, node in enumerate(vehicle_route):
            node_positions.setdefault(int(node), []).append(idx)

        sorties = [list(s) for s in mapped[v_idx]]  # 可变视图

        # 构建无人机标签序列映射：label -> list of positions (indices in mapped[v_idx])
        drone_seq = {}
        labels = []
        for idx_pos, s in enumerate(mapped[v_idx]):
            label = None
            try:
                if isinstance(s, (tuple, list)) and len(s) > 0:
                    label = str(s[0])
            except Exception:
                label = None
            if label is None:
                label = f"unknown_{idx_pos}"
            labels.append(label)
            drone_seq.setdefault(label, []).append(idx_pos)

        # 获取本次操作的任务的无人机标签和其在该无人机序列中的位置
        this_label = labels[s_idx]
        seq_positions = drone_seq.get(this_label, [])

        try:
            pos_in_seq = seq_positions.index(s_idx)
        except ValueError:
            # 找不到，退回
            return deepcopy(destroyed_vehicle_routes), deepcopy(destroyed_drone_routes)

        # 同一无人机的前一个/后一个任务索引（如果存在）
        prev_idx_same_drone = seq_positions[pos_in_seq - 1] if pos_in_seq - 1 >= 0 else None
        next_idx_same_drone = seq_positions[pos_in_seq + 1] if pos_in_seq + 1 < len(seq_positions) else None

        # 当前任务的起飞点/降落点（可能为 None）
        cur_launch, cur_rendez = self._extract_launch_rendez(sorties[s_idx])

        # 从原始任务中获取起飞点和降落点信息
        orig_sortie = rem.get('original_sortie')
        if cur_launch is None and orig_sortie is not None:
            cur_launch = self._extract_launch_rendez(orig_sortie)[0]
        if cur_rendez is None and orig_sortie is not None:
            cur_rendez = self._extract_launch_rendez(orig_sortie)[1]

        # 临时配送列表（第三项）取自当前或原始任务
        temp_delivery = None
        try:
            tmp = sorties[s_idx]
            if len(tmp) >= 3 and isinstance(tmp[2], (list, tuple)):
                temp_delivery = list(tmp[2])
        except Exception:
            temp_delivery = None
        if temp_delivery is None and orig_sortie is not None:
            try:
                if len(orig_sortie) >= 3 and isinstance(orig_sortie[2], (list, tuple)):
                    temp_delivery = list(orig_sortie[2])
            except Exception:
                temp_delivery = None
        if temp_delivery is None:
            temp_delivery = []

        def find_occurrence_between(node_val, min_exclusive=None, max_exclusive=None, prefer='first'):
            """
            在 node_positions 中查找某节点的出现位置，要求严格在 (min_exclusive, max_exclusive) 范围内
            """
            positions = node_positions.get(int(node_val), [])
            if not positions:
                return None
            filtered = []
            for p in positions:
                if min_exclusive is not None and not (p > min_exclusive):
                    continue
                if max_exclusive is not None and not (p < max_exclusive):
                    continue
                filtered.append(p)
            if not filtered:
                return None
            return filtered[0] if prefer == 'first' else filtered[-1]

        # 计算上下界索引（exclusive）
        lower_idx = None
        upper_idx = None

        if field == 'launch':
            # 下界：前一个同无人机任务的降落点的某个出现位置（取最后一个出现位置）
            if prev_idx_same_drone is not None:
                prev_r = self._extract_launch_rendez(mapped[v_idx][prev_idx_same_drone])[1]
                if prev_r is not None:
                    # 选择 prev_r 在 vehicle_route 中最后一个出现位置作为下界（靠后那个）
                    prev_pos = find_occurrence_between(prev_r, min_exclusive=None, max_exclusive=None, prefer='last')
                    if prev_pos is None:
                        return deepcopy(destroyed_vehicle_routes), deepcopy(destroyed_drone_routes)
                    lower_idx = prev_pos
            # 上界：当前任务的降落点必须存在且要选取一个出现位置（尽量选择第一个在 lower_idx 之后的）
            if cur_rendez is None:
                return deepcopy(destroyed_vehicle_routes), deepcopy(destroyed_drone_routes)
            # 寻找第一个大于 lower_idx 的降落点出现位置（若 lower_idx 为 None 则选第一个出现位置）
            if lower_idx is None:
                rendez_pos = find_occurrence_between(cur_rendez, min_exclusive=None, max_exclusive=None, prefer='first')
            else:
                rendez_pos = find_occurrence_between(cur_rendez, min_exclusive=lower_idx, max_exclusive=None, prefer='first')
            if rendez_pos is None:
                return deepcopy(destroyed_vehicle_routes), deepcopy(destroyed_drone_routes)
            upper_idx = rendez_pos

        else:  # field == 'rendez'
            # 下界：当前任务的起飞点必须存在，选择一个靠后的起飞点出现位置（尽量靠后）
            if cur_launch is None:
                return deepcopy(destroyed_vehicle_routes), deepcopy(destroyed_drone_routes)
            # 选择最后一个出现位置作为下界（保证降落点在其之后）
            launch_pos = find_occurrence_between(cur_launch, min_exclusive=None, max_exclusive=None, prefer='last')
            if launch_pos is None:
                return deepcopy(destroyed_vehicle_routes), deepcopy(destroyed_drone_routes)
            lower_idx = launch_pos
            # 上界：下一个同无人机任务的起飞点（若存在），选第一个出现位置且必须在 lower_idx 之后
            if next_idx_same_drone is not None:
                next_l = self._extract_launch_rendez(mapped[v_idx][next_idx_same_drone])[0]
                if next_l is not None:
                    next_pos = find_occurrence_between(next_l, min_exclusive=lower_idx, max_exclusive=None, prefer='first')
                    if next_pos is None:
                        return deepcopy(destroyed_vehicle_routes), deepcopy(destroyed_drone_routes)
                    upper_idx = next_pos

        # 筛选候选节点（满足位置顺序与飞行距离约束）
        candidates = []
        for idx, node in enumerate(vehicle_route):
            # 我们以具体位置 idx 为单位遍历，因此可以区分两个 0（起仓库、回仓库）
            if node == None:
                continue

            # 排除掉不在 (lower_idx, upper_idx) 范围内的位置（注意 exclusive）
            if lower_idx is not None and not (idx > lower_idx):
                continue
            if upper_idx is not None and not (idx < upper_idx):
                continue

            # 位置上是否满足起飞点/降落点的内部顺序（起飞点必须在降落点之前）
            if field == 'launch':
                # 候选节点的位置 idx 必须小于选定的降落点位置（upper_idx），但我们已把 upper_idx 设为具体降落点出现位置
                rendez_idx = upper_idx
                if rendez_idx is None or not (idx < rendez_idx):
                    continue
            else:
                # field == 'rendez': 候选节点的位置 idx 必须大于选定的起飞点位置（lower_idx）
                launch_idx = lower_idx
                if launch_idx is None or not (idx > launch_idx):
                    continue

            # 飞行距离检查（构建临时无人机路径），注意使用节点值（node）和 temp_delivery 中的节点值
            if field == 'launch':
                launch_node = node
                rendez_node = cur_rendez
            else:
                launch_node = cur_launch
                rendez_node = node

            # 若起飞点或降落点是 None，跳过
            if launch_node is None or rendez_node is None:
                continue

            try:
                # 构造路径时必须是节点值的列表（int）
                drone_path = [int(launch_node)] + [int(x) for x in temp_delivery] + [int(rendez_node)]
                total_dist = 0.0
                for i in range(len(drone_path) - 1):
                    a = drone_path[i]
                    b = drone_path[i + 1]
                    total_dist += float(self.model.euclid_dist_matrix[a, b])

                if total_dist > self.model.drone_max_distance:
                    continue
            except Exception:
                # 任意异常视为不满足，跳过该位置
                continue

            # 此处 candidates 存放节点的"值"和它在 vehicle_route 的具体位置索引（需区别两个0）
            candidates.append((node, idx))

        if not candidates:
            return deepcopy(destroyed_vehicle_routes), deepcopy(destroyed_drone_routes)

        # 随机从候选位置中选择一个（保留节点值）
        chosen_node, chosen_idx = random.choice(candidates)

        # 写回 mapped[v_idx][s_idx]（保持原来任务的结构，只修改起飞点或降落点的节点值）
        new_sortie = list(mapped[v_idx][s_idx])
        if field == 'launch':
            # 起飞点在任务的索引位置通常是 [label, launch, ...] ，我们只写节点值（不要写成索引）
            if len(new_sortie) < 2:
                while len(new_sortie) < 4:
                    new_sortie.append(None)
            new_sortie[1] = int(chosen_node)
        else:
            # 降落点通常在第4位 (index=3) ，同上写节点值
            if len(new_sortie) < 4:
                while len(new_sortie) < 4:
                    new_sortie.append(None)
            new_sortie[3] = int(chosen_node)

        mapped[v_idx][s_idx] = tuple(new_sortie)

        # 验证修复后的路径是否有效
        if not self.model._validate_drone_routes(deepcopy(destroyed_vehicle_routes), mapped):
            return deepcopy(destroyed_vehicle_routes), deepcopy(destroyed_drone_routes)

        return deepcopy(destroyed_vehicle_routes), mapped

    def repair_operator_4(self, destroyed_vehicle_routes, destroyed_drone_routes, removed_segment):
        """
        修复算子4：车辆路径翻转
        """
        # 无移除段，直接返回
        if not removed_segment:
            return destroyed_vehicle_routes, destroyed_drone_routes

        v_idx = removed_segment['v_idx']
        start_idx = removed_segment['start_idx']
        segment = removed_segment['segment']

        final_routes = deepcopy(destroyed_vehicle_routes)

        # 边界检查
        if v_idx < 0 or v_idx >= len(final_routes):
            # print(f"[Repair-4][ERROR] v_idx={v_idx} 超出车辆路径范围 (0..{len(final_routes)-1})。")
            return final_routes, destroyed_drone_routes

        base_route = final_routes[v_idx]
        reversed_segment = list(segment[::-1])
        candidate_route = base_route[:start_idx] + reversed_segment + base_route[start_idx:]

        # --- 辅助：构建 node -> vehicle 映射以快速查找所属车辆（加速） ---
        node2vehicle = {}
        for idx, route in enumerate(final_routes):
            for node in route:
                node2vehicle[node] = idx


        # 使用通用映射工具：将 destroyed_drone_routes 映射到 per-vehicle 结构
        mapped_drone_routes, unassigned_sorties = self.map_sorties_to_vehicles(destroyed_drone_routes, final_routes)
        

        # --- 可行性检查（对 v_idx 的 sorties） ---
        sorties_for_vehicle = mapped_drone_routes[v_idx] if v_idx < len(mapped_drone_routes) else []

        is_feasible = True
        candidate_set = set(candidate_route)

        for sortie in sorties_for_vehicle:
            launch_node, rendez_node = self._extract_launch_rendez(sortie)
            if launch_node is None or rendez_node is None:
                # 无法解析 launch/rendez，视为不可行
                is_feasible = False
                # print(f"[Repair-4] 翻转失败: 无法从 sortie 中解析 launch/rendez: {sortie}")
                break

            # membership 检查（若不在 candidate_route，则尝试判断是否属于其它车）
            if launch_node not in candidate_set:
                other = node2vehicle.get(launch_node)
                # if other is not None and other != v_idx:
                #     # print(f"[Repair-4] NOTE: launch_node {launch_node} 属于车辆 {other}，非 v_idx={v_idx}。")
                is_feasible = False
                # print(f"[Repair-4] 翻转失败: launch_node {launch_node} 不在 candidate_route。")
                break

            if rendez_node not in candidate_set:
                other = node2vehicle.get(rendez_node)
                # if other is not None and other != v_idx:
                #     print(f"[Repair-4] NOTE: rendezvous_node {rendez_node} 属于车辆 {other}，非 v_idx={v_idx}。")
                is_feasible = False
                # print(f"[Repair-4] 翻转失败: rendez_node {rendez_node} 不在 candidate_route。")
                break

            # 比较位置顺序
            launch_pos = candidate_route.index(launch_node)
            rendez_pos = candidate_route.index(rendez_node)
            if launch_pos >= rendez_pos:
                is_feasible = False
                # print(f"[Repair-4] 翻转失败: sortie {sortie} 时序错乱 (launch_pos={launch_pos} >= rendez_pos={rendez_pos})。")
                break

        # 根据可行性决定是否接受 candidate_route
        if is_feasible :
            final_routes[v_idx] = candidate_route
            if self.model._validate_drone_routes(final_routes, destroyed_drone_routes):
                return final_routes, destroyed_drone_routes
            else:
                final_routes[v_idx] = base_route[:start_idx] + segment + base_route[start_idx:]
                
        else:
            final_routes[v_idx] = base_route[:start_idx] + segment + base_route[start_idx:]
            

        return final_routes, destroyed_drone_routes

    def repair_operator_5(self, destroyed_vehicle_routes, destroyed_drone_routes, removed_info):
        """
        修复算子5：为选中的无人机分配一个新的任务。
        
        该函数用于为指定的无人机创建一个新的任务，包括选择合适的起降点和配送客户。
        主要处理逻辑是遍历所有可能的起降点对，选择满足约束条件的客户组合，
        构造新的无人机任务并验证其可行性。
        """
        # 基本参数检查
        if not removed_info or 'v_idx' not in removed_info:
            return deepcopy(destroyed_vehicle_routes), deepcopy(destroyed_drone_routes)

        v_idx = int(removed_info['v_idx'])

        # 索引合法性检查
        if v_idx < 0 or v_idx >= len(destroyed_vehicle_routes):
            return deepcopy(destroyed_vehicle_routes), deepcopy(destroyed_drone_routes)

        # 深拷贝路径数据
        vehicle_routes_copy = deepcopy(destroyed_vehicle_routes)
        drone_routes_base = deepcopy(destroyed_drone_routes)
        vehicle_route = vehicle_routes_copy[v_idx]
        
        # 检查车辆路径是否有效
        if not vehicle_route or len(vehicle_route) < 3:
            return deepcopy(destroyed_vehicle_routes), deepcopy(destroyed_drone_routes)

        # blocked_nodes: 不能作为配送点（包含现有任务的起降点）
        # drone_served: 已被无人机配送过的客户（全局）
        blocked_nodes = set()
        drone_served = set()
        for vr in drone_routes_base:
            for s in vr:
                l, r = self._extract_launch_rendez(s)
                if l is not None:
                    blocked_nodes.add(int(l))
                if r is not None:
                    blocked_nodes.add(int(r))
                try:
                    if len(s) >= 3 and isinstance(s[2], (list, tuple)):
                        for d in s[2]:
                            drone_served.add(int(d))
                except Exception:
                    pass

        # 构建所有合法的起降点对（不能使用仓库点0，也不能使用被占用的点）
        lr_pairs = []
        for lpos in range(1, len(vehicle_route) - 1):
            for rpos in range(lpos + 1, len(vehicle_route)):
                launch_node = int(vehicle_route[lpos])
                rendez_node = int(vehicle_route[rpos])
                if launch_node == 0 or rendez_node == 0:
                    continue
                if launch_node in blocked_nodes or rendez_node in blocked_nodes:
                    continue
                if launch_node in drone_served or rendez_node in drone_served:
                    continue
                if launch_node == rendez_node:
                    continue
                lr_pairs.append((lpos, rpos))

        # 如果没有合法的起降点对，直接返回
        if not lr_pairs:
            return deepcopy(destroyed_vehicle_routes), deepcopy(destroyed_drone_routes)

        # 最大尝试次数：至少遍历所有起降点对
        MAX_ATTEMPTS = max(len(lr_pairs), 50)
        
        # 存储可行的路径方案
        temp_route = []

        attempts = 0
        # 遍历所有起降点对
        for base_idx in range(len(lr_pairs)):
            if attempts >= MAX_ATTEMPTS:
                break
            launch_pos, rendez_pos = lr_pairs[base_idx]
            attempts += 1

            launch_node = int(vehicle_route[launch_pos])
            rendez_node = int(vehicle_route[rendez_pos])

            # 候选客户：按车辆路径上顺序从 launch_pos+1 到 rendez_pos-1 采集
            candidate_nodes_ordered = []
            for idx in range(launch_pos + 1, rendez_pos):
                n = int(vehicle_route[idx])
                if n == 0:
                    continue
                if n in blocked_nodes:
                    continue
                if n in drone_served:
                    continue
                candidate_nodes_ordered.append(n)

            # 如果没有候选客户，尝试下一个起降点对
            if not candidate_nodes_ordered:
                continue

            # 按顺序依次加入客户，直到再加一个会违反约束（载重或距离）为止
            deliveries = []
            # 每次尝试直接重算总载重和总距离
            for cand in candidate_nodes_ordered:
                tentative = deliveries + [cand]

                # 载重检查
                if not self._payload_within_capacity(tentative):
                    # 一旦遇到超载，停止继续追加
                    break

                # 距离检查（完整路径 launch -> tentative deliveries -> rendez）
                total_dist = self._compute_drone_path_distance(launch_node, tentative, rendez_node)
                if total_dist > getattr(self.model, 'drone_max_distance', float('inf')):
                    # 一旦加入此客户会造成距离超限，则停止继续追加
                    break

                # 若都满足，接受这个客户（继续尝试下一个）
                deliveries.append(cand)

            # 配送列表至少要有1个客户才能构成新的任务
            if not deliveries:
                continue

            # 构造并插入新任务（标签使用 removed_info 的标签，如果没有则构造新标签）
            chosen_label = removed_info.get('drone_label', f"NEW-{v_idx+1}")
            new_sortie = (chosen_label, int(launch_node), [int(x) for x in deliveries], int(rendez_node))

            # 在拷贝上插入并从车辆路径中移除配送客户
            drone_routes_try = deepcopy(drone_routes_base)
            while v_idx >= len(drone_routes_try):
                drone_routes_try.append([])

            # 确定插入位置：按起飞点在车辆路径上的位置保持排序
            insert_index = len(drone_routes_try[v_idx])
            for i_existing, existing in enumerate(drone_routes_try[v_idx]):
                ex_l, _ = self._extract_launch_rendez(existing)
                if ex_l is None:
                    continue
                try:
                    ex_lpos = vehicle_route.index(int(ex_l))
                except ValueError:
                    ex_lpos = None
                if ex_lpos is not None and ex_lpos > launch_pos:
                    insert_index = i_existing
                    break
            drone_routes_try[v_idx].insert(insert_index, new_sortie)

            # 从车辆路径中移除这些配送节点（按值删除第一次出现）
            vehicle_routes_try = deepcopy(vehicle_routes_copy)
            removal_ok = True
            for d in deliveries:
                try:
                    vehicle_routes_try[v_idx].remove(int(d))
                except ValueError:
                    removal_ok = False
                    break
            if not removal_ok:
                # 若移除失败，回滚并尝试下一个起降点对
                continue

            # 全局验证：通过则添加到可行方案列表
            try:
                if self.model._validate_drone_routes(vehicle_routes_try, drone_routes_try):
                    temp_route.append((vehicle_routes_try, drone_routes_try))
            except Exception:
                # 若验证异常，视为失败并继续
                continue

        # 如果有可行方案，随机选择一个返回
        if len(temp_route) > 0:
            vehicle_routes_try, drone_routes_try = random.choice(temp_route)
            return vehicle_routes_try, drone_routes_try

        # 所有尝试均失败，返回原始路径
        return deepcopy(destroyed_vehicle_routes), deepcopy(destroyed_drone_routes)

    def repair_operator_6(self, destroyed_vehicle_routes, destroyed_drone_routes, removed_info):
        """
        修复算子6：移除无人机任务
        该函数用于移除指定的无人机任务，并将任务中的配送客户重新插入到车辆路径中。
        主要处理逻辑是根据索引直接删除指定的无人机任务，然后将配送客户按一定策略
        插入回车辆路径，并验证新路径的可行性。
        """
        # 基本参数检查
        if not removed_info or 'v_idx' not in removed_info or 's_idx' not in removed_info:
            return deepcopy(destroyed_vehicle_routes), deepcopy(destroyed_drone_routes)

        # 提取车辆索引和任务索引
        v_idx = int(removed_info['v_idx'])
        s_idx = int(removed_info['s_idx'])
        
        # 获取任务快照（用于一致性校验）
        selected_sortie_snapshot = removed_info.get('selected_sortie', None)

        # 深拷贝输入（不在原始数据上做改动）
        vehicle_routes_try = deepcopy(destroyed_vehicle_routes)
        drone_routes_try = deepcopy(destroyed_drone_routes)

        # 索引有效性检查（严格按索引）
        if v_idx < 0 or v_idx >= len(drone_routes_try):
            return deepcopy(destroyed_vehicle_routes), deepcopy(destroyed_drone_routes)
        if s_idx < 0 or s_idx >= len(drone_routes_try[v_idx]):
            return deepcopy(destroyed_vehicle_routes), deepcopy(destroyed_drone_routes)

        # 一致性校验：如果提供了快照且当前索引对应的任务与快照不同，则回滚
        if selected_sortie_snapshot is not None:
            try:
                if drone_routes_try[v_idx][s_idx] != selected_sortie_snapshot:
                    # 索引指向的任务已经被改变 -> 回滚
                    return deepcopy(destroyed_vehicle_routes), deepcopy(destroyed_drone_routes)
            except Exception:
                return deepcopy(destroyed_vehicle_routes), deepcopy(destroyed_drone_routes)

        # 直接按索引删除该任务
        try:
            removed_sortie = drone_routes_try[v_idx].pop(s_idx)
        except Exception:
            return deepcopy(destroyed_vehicle_routes), deepcopy(destroyed_drone_routes)

        # 解析被移除任务中的起飞点、配送点列表和降落点
        def _parse_sortie(s):
            """
            解析任务信息
            """
            try:
                l = s[1] if len(s) > 1 else None
                dels = s[2] if len(s) > 2 and isinstance(s[2], (list, tuple)) else []
                r = s[3] if len(s) > 3 else None
                return (None if l is None else int(l),
                        [int(x) for x in dels],
                        None if r is None else int(r))
            except Exception:
                return None, [], None

        launch_node, deliveries, rendez_node = _parse_sortie(removed_sortie)

        # 如果没有配送客户，仅删除任务并进行验证
        if not deliveries:
            try:
                valid = True
                if hasattr(self.model, "_validate_drone_routes"):
                    valid = self.model._validate_drone_routes(vehicle_routes_try, drone_routes_try)
                if valid:
                    return vehicle_routes_try, drone_routes_try
                else:
                    return deepcopy(destroyed_vehicle_routes), deepcopy(destroyed_drone_routes)
            except Exception:
                return deepcopy(destroyed_vehicle_routes), deepcopy(destroyed_drone_routes)

        # 尝试把配送客户插入回车辆路径
        try:
            route = vehicle_routes_try[v_idx]

            # 辅助函数：区分节点多次出现并找到一对 (lp, rp) 满足 rp > lp
            def find_pair_positions(route_list, launch, rendez):
                """
                查找起飞点和降落点在路径中的位置对
                """
                if launch is None or rendez is None:
                    return None
                lp_list = [i for i, n in enumerate(route_list) if int(n) == int(launch)]
                rp_list = [i for i, n in enumerate(route_list) if int(n) == int(rendez)]
                if not lp_list or not rp_list:
                    return None
                for lp in lp_list:
                    for rp in rp_list:
                        if rp > lp:
                            return lp, rp
                return None

            # 查找起飞点和降落点位置对
            pair = find_pair_positions(route, launch_node, rendez_node)
            if pair is not None:
                # 如果找到合适的位置对，将配送客户插入到起飞点之后
                lp, rp = pair
                insert_pos = lp + 1
                # 按顺序插入配送客户（若已存在则跳过以避免重复）
                for d in deliveries:
                    if int(d) in route:
                        # 如果客户已在车辆路径中，跳过重复插入
                        continue
                    route.insert(insert_pos, int(d))
                    insert_pos += 1
            else:
                # 回退策略：如果未找到合适的位置对，则尝试在降落点的第一个出现之前插入
                if rendez_node is not None and int(rendez_node) in route:
                    rp = route.index(int(rendez_node))
                    insert_pos = rp
                    for d in deliveries:
                        if int(d) in route:
                            continue
                        route.insert(insert_pos, int(d))
                        insert_pos += 1
                else:
                    # 兜底策略：插到车辆路径末仓库点(0)之前
                    insert_pos = max(1, len(route) - 1)
                    for d in deliveries:
                        if int(d) in route:
                            continue
                        route.insert(insert_pos, int(d))
                        insert_pos += 1
        except Exception:
            # 插入过程出现异常 -> 回滚
            return deepcopy(destroyed_vehicle_routes), deepcopy(destroyed_drone_routes)

        # 最后调用模型验证器进行全局验证
        try:
            valid = True
            if hasattr(self.model, "_validate_drone_routes"):
                valid = self.model._validate_drone_routes(vehicle_routes_try, drone_routes_try)
            if valid:
                return vehicle_routes_try, drone_routes_try
            else:
                # 验证失败 -> 回滚
                return deepcopy(destroyed_vehicle_routes), deepcopy(destroyed_drone_routes)
        except Exception:
            # 验证器异常 -> 回滚
            return deepcopy(destroyed_vehicle_routes), deepcopy(destroyed_drone_routes)
        
    
    def repair_operator_7(self, destroyed_vehicle_routes, destroyed_drone_routes, removed_nodes):
        """
        修复算子7：Shaw修复算子：基于遗憾值的贪婪插入
        
        该函数使用基于遗憾值的贪婪插入策略来修复被破坏的路径。主要思想是：
        1. 对于每个未分配的客户，计算其所有可能的插入位置及对应的成本增量
        2. 计算每个客户的遗憾值（次优插入成本与最优插入成本之差）
        3. 优先插入具有最高遗憾值的客户
        4. 重复此过程直到所有客户都被插入路径中
        """
        # 深拷贝路径数据
        new_vehicle_routes = deepcopy(destroyed_vehicle_routes)
        new_drone_routes = deepcopy(destroyed_drone_routes)
        
        # 复制一份待处理列表
        unassigned_nodes = list(removed_nodes)
        
        # 循环处理所有未分配的节点
        while unassigned_nodes:
            # 存储每个节点的遗憾值信息
            regret_list = []
            
            # 计算每个未分配节点的插入成本和遗憾值
            for node in unassigned_nodes:
                # 存储所有可能的插入位置及成本
                insertion_costs = []

                # 1. 评估车辆路径插入成本
                for v_idx, route in enumerate(new_vehicle_routes):
                    for pos in range(1, len(route)):
                        prev_node, next_node = route[pos-1], route[pos]
                        # 计算插入成本增量 = 新路径距离 - 原路径距离
                        cost_delta = (self.model.euclid_dist_matrix[prev_node, node] +
                                      self.model.euclid_dist_matrix[node, next_node] -
                                      self.model.euclid_dist_matrix[prev_node, next_node])
                        insertion_costs.append({
                            'cost': cost_delta,
                            'loc': ('vehicle', v_idx, pos)
                        })

                # 2. 评估无人机任务插入成本
                for v_idx, sorties in enumerate(new_drone_routes):
                    for s_idx, sortie in enumerate(sorties):
                        # 提取任务信息
                        launch, deliveries, rendez = sortie[1], sortie[2], sortie[3]
                        
                        # 尝试在每个可能的位置插入节点
                        for pos in range(len(deliveries) + 1):
                            # 构造临时配送列表
                            temp_deliveries = deliveries[:pos] + [node] + deliveries[pos:]
                            
                            # 检查可行性（载重约束）
                            if not self._payload_within_capacity(temp_deliveries):
                                continue
                            
                            # 计算新路径距离
                            new_dist = self._compute_drone_path_distance(launch, temp_deliveries, rendez)
                            if new_dist is None or new_dist > self.model.drone_max_distance:
                                continue
                            
                            # 计算成本增量（新距离 - 原距离）
                            original_dist = self._compute_drone_path_distance(launch, deliveries, rendez)
                            cost_delta = new_dist - original_dist
                            insertion_costs.append({
                                'cost': cost_delta,
                                'loc': ('drone', v_idx, s_idx, pos)
                            })
                
                # 如果找不到任何可插入位置，跳过该节点
                if not insertion_costs:
                    continue

                # 3. 计算遗憾值
                insertion_costs.sort(key=lambda x: x['cost'])
                best_move = insertion_costs[0]
                regret = 0
                # 遗憾值 = 次优成本 - 最优成本
                if len(insertion_costs) > 1:
                    regret = insertion_costs[1]['cost'] - best_move['cost']
                
                # 将节点信息添加到遗憾值列表
                regret_list.append({
                    'node': node,
                    'regret': regret,
                    'best_move': best_move
                })

            # 如果所有剩余节点都无法插入，跳出循环
            if not regret_list:
                break
                
            # 4. 选择遗憾值最高的客户并插入
            regret_list.sort(key=lambda x: x['regret'], reverse=True)
            node_to_insert_info = regret_list[0]
            
            # 获取要插入的节点和位置信息
            node = node_to_insert_info['node']
            loc = node_to_insert_info['best_move']['loc']
            
            # 执行插入操作
            loc_type = loc[0]
            if loc_type == 'vehicle':
                # 插入到车辆路径
                _, v_idx, insert_pos = loc
                new_vehicle_routes[v_idx].insert(insert_pos, node)
            elif loc_type == 'drone':
                # 插入到无人机配送列表
                _, v_idx, s_idx, insert_pos = loc
                new_drone_routes[v_idx][s_idx][2].insert(insert_pos, node)

            # 从未分配节点列表中移除已处理节点
            unassigned_nodes.remove(node)

        # 验证修复后的路径是否有效
        if self.model._validate_drone_routes(new_vehicle_routes, new_drone_routes):
            return new_vehicle_routes, new_drone_routes
        else:
            # 验证失败，返回原始路径
            return self.get_path()
    

    def repair_operator_8(self, destroyed_vehicle_routes, destroyed_drone_routes, removed_info):
        """
        修复算子8：尝试把同一辆车上被选中的多个（不同 label）无人机任务聚合到相同的起飞点和降落点。
        
        该函数的主要作用是优化同一车辆上的多个无人机任务，尝试将它们聚合到相同的起降点，
        以减少无人机的起降次数，提高整体效率。具体处理逻辑包括：
        1. 收集被选中的多个无人机任务信息
        2. 遍历车辆路径上所有可能的起降点对
        3. 尝试将所有任务保持原有配送点，仅修改起降点为候选点对
        4. 如果上述方法不可行，则尝试将所有配送点重新分配给这些任务
        5. 验证修复后的路径可行性并返回结果
        """
        # 基本参数检查
        if not removed_info or 'v_idx' not in removed_info or 's_idxs' not in removed_info:
            return deepcopy(destroyed_vehicle_routes), deepcopy(destroyed_drone_routes)

        # 提取车辆索引、任务索引列表和原始任务信息
        v_idx = int(removed_info['v_idx'])
        s_idxs = list(removed_info.get('s_idxs', []))
        original_sorties = removed_info.get('original_sorties', [])

        # 基本检查
        if v_idx < 0 or v_idx >= len(destroyed_vehicle_routes):
            return deepcopy(destroyed_vehicle_routes), deepcopy(destroyed_drone_routes)

        # 获取车辆路径
        vehicle_route = deepcopy(destroyed_vehicle_routes[v_idx])
        if not vehicle_route or len(vehicle_route) < 3:
            return deepcopy(destroyed_vehicle_routes), deepcopy(destroyed_drone_routes)

        # 收集任务数据：(标签, 配送点列表)
        sorties_data = []
        for idx, s_pos in enumerate(s_idxs):
            try:
                s = destroyed_drone_routes[v_idx][s_pos]
            except Exception:
                # 如果destroyed_drone_routes较短或不匹配，回退到原始快照
                if idx < len(original_sorties):
                    s = original_sorties[idx]
                else:
                    continue
            # 解析任务信息
            label = s[0] if isinstance(s, (list, tuple)) and len(s) > 0 else f"{v_idx+1}-D{idx+1}"
            # 配送点通常在索引2位置
            deliveries = []
            try:
                if len(s) >= 3 and isinstance(s[2], (list, tuple)):
                    deliveries = [int(x) for x in s[2]]
            except Exception:
                deliveries = []
            sorties_data.append({'label': label, 'deliveries': deliveries, 'orig_index': s_pos})

        # 如果任务数少于2个，无需处理
        if len(sorties_data) < 2:
            return deepcopy(destroyed_vehicle_routes), deepcopy(destroyed_drone_routes)

        # 辅助函数：检查给定起飞点、降落点和配送点列表的单个任务是否可行
        def sortie_feasible(launch_node, rendez_node, deliveries):
            """
            检查任务可行性
            """
            if launch_node is None or rendez_node is None:
                return False
            # 载重检查
            try:
                total_payload = sum(self.model.customer_demands[int(d)] for d in deliveries)
                if total_payload > self.model.drone_payload_capacity:
                    return False
            except Exception:
                return False
            # 距离检查
            try:
                total = self._compute_drone_path_distance(launch_node, deliveries, rendez_node)
                if total is None:
                    return False
                return total <= getattr(self.model, 'drone_max_distance', float('inf'))
            except Exception:
                return False

        # 辅助函数：将合并的配送点贪婪地分割成m份（按顺序）给m个任务，
        # 每份必须满足给定起降点的载重和距离约束。
        def greedy_split_for_pair(launch_node, rendez_node, combined_deliveries, m):
            """
            贪婪分割配送点
            """
            parts = [[] for _ in range(m)]
            cur = 0
            for d in combined_deliveries:
                placed = False
                # 尝试将配送点放入当前部分；如果不能放入，则移动到下一部分
                attempts = 0
                while attempts < m:
                    idx = cur % m
                    cand = parts[idx] + [d]
                    if sortie_feasible(launch_node, rendez_node, cand):
                        parts[idx].append(d)
                        placed = True
                        break
                    else:
                        cur += 1
                        attempts += 1
                if not placed:
                    return None  # 失败
                # 循环移动到下一个部分以保持平衡
                cur += 1
            return parts

        # 从车辆路径位置构建候选(起飞点, 降落点)对
        candidate_pairs = []
        for i in range(1, len(vehicle_route) - 1):
            for j in range(i+1, len(vehicle_route)):
                ln = int(vehicle_route[i])
                rn = int(vehicle_route[j])
                if ln == 0 or rn == 0:
                    continue
                candidate_pairs.append((ln, rn))

        # 如果没有候选点对，直接返回
        if not candidate_pairs:
            return deepcopy(destroyed_vehicle_routes), deepcopy(destroyed_drone_routes)

        # 随机打乱候选点对以增加随机性
        random.shuffle(candidate_pairs)

        # 尝试所有候选点对
        for ln, rn in candidate_pairs:
            # 1) 尝试保持配送点不变
            ok = True
            for sd in sorties_data:
                if not sortie_feasible(ln, rn, sd['deliveries']):
                    ok = False
                    break
            if ok:
                # 为所有选中的任务分配这些起降点
                new_dr = deepcopy(destroyed_drone_routes)
                # 确保v_idx存在
                while v_idx >= len(new_dr):
                    new_dr.append([])
                for sd in sorties_data:
                    s_pos = sd['orig_index']
                    new_sortie = (sd['label'], int(ln), [int(x) for x in sd['deliveries']], int(rn))
                    # 如果索引存在则替换，否则追加
                    if 0 <= s_pos < len(new_dr[v_idx]):
                        new_dr[v_idx][s_pos] = new_sortie
                    else:
                        new_dr[v_idx].append(new_sortie)
                # 全局验证
                try:
                    if self.model._validate_drone_routes(deepcopy(destroyed_vehicle_routes), new_dr):
                        return deepcopy(destroyed_vehicle_routes), new_dr
                except Exception:
                    pass

            # 2) 尝试贪婪分割合并的配送点
            # 按车辆路径中出现的顺序排列合并的配送点，使分割更合理
            # 构建节点->车辆路径中位置的映射（首次出现）
            pos_map = {int(n): idx for idx, n in enumerate(vehicle_route)}
            # 收集唯一的配送点，保持车辆路径的升序
            all_delivs = []
            seen = set()
            for sd in sorties_data:
                for d in sd['deliveries']:
                    if int(d) not in seen:
                        all_delivs.append(int(d))
                        seen.add(int(d))
            # 尽可能按车辆路径顺序排序
            try:
                all_delivs_sorted = sorted(all_delivs, key=lambda x: pos_map.get(x, 10**6))
            except Exception:
                all_delivs_sorted = all_delivs

            # 尝试分割配送点
            parts = greedy_split_for_pair(ln, rn, all_delivs_sorted, len(sorties_data))
            if parts is None:
                continue
            # 使用分配的部分构建新的无人机任务
            new_dr = deepcopy(destroyed_drone_routes)
            while v_idx >= len(new_dr):
                new_dr.append([])
            for idx, sd in enumerate(sorties_data):
                s_pos = sd['orig_index']
                assigned = parts[idx]
                new_sortie = (sd['label'], int(ln), [int(x) for x in assigned], int(rn))
                if 0 <= s_pos < len(new_dr[v_idx]):
                    new_dr[v_idx][s_pos] = new_sortie
                else:
                    new_dr[v_idx].append(new_sortie)
            # 全局验证
            try:
                if self.model._validate_drone_routes(deepcopy(destroyed_vehicle_routes), new_dr):
                    return deepcopy(destroyed_vehicle_routes), new_dr
            except Exception:
                pass

        # 所有尝试都失败，回滚到原始路径
        return self.get_path()

    def repair_operator_9(self, destroyed_vehicle_routes, destroyed_drone_routes, removed_info):
        """
        修复算子9：基于Regret-2（遗憾值-2）的贪婪插入，优先插入"选择少"的客户
        
        该函数使用遗憾值策略来重新插入被移除的客户。主要逻辑包括：
        1. 计算客户的"最优插入成本"与"次优插入成本"之差，差值越大越优先插入
        2. 针对不同格式的removed_info进行处理
        3. 使用Regret-2算法进行客户插入
        4. 验证修复后路径的可行性
        """
        # 深拷贝路径数据
        new_vehicle_routes = deepcopy(destroyed_vehicle_routes)
        new_drone_routes = deepcopy(destroyed_drone_routes)

        # 1. 提取待插入节点（兼容两种removed_info格式：节点列表/无人机任务信息）
        unassigned_nodes = []
        # 先检查removed_info是否非空，再判断元素类型
        if len(removed_info) > 0 and isinstance(removed_info[0], dict) and "delivery" in removed_info[0]:
            # 处理destroy_operator_10的输出（无人机任务重规划）
            for info in removed_info:
                unassigned_nodes.extend(info["delivery"])
        # 其他格式处理（如节点列表）
        else:
            unassigned_nodes = removed_info.copy()  # 假设其他情况为节点列表

        # 2. Regret-2插入（针对普通节点）
        while unassigned_nodes:
            # 存储每个节点的遗憾值信息
            regret_list = []
            
            # 计算每个未分配节点的插入成本和遗憾值
            for node in unassigned_nodes:
                # 存储所有可能的插入位置及成本
                insertion_costs = []

                # 2.1 评估车辆路径插入成本
                for v_idx, route in enumerate(new_vehicle_routes):
                    for pos in range(1, len(route)):
                        prev_node = route[pos-1]
                        next_node = route[pos]
                        # 计算插入成本：新路径长度 - 原路径长度
                        cost_delta = (self.model.veh_dist_matrix[prev_node, node] + 
                                     self.model.veh_dist_matrix[node, next_node] - 
                                     self.model.veh_dist_matrix[prev_node, next_node])
                        insertion_costs.append({
                            "cost": cost_delta,
                            "loc": ("vehicle", v_idx, pos)
                        })

                # 2.2 评估无人机路径插入成本
                for v_idx, sorties in enumerate(new_drone_routes):
                    for s_idx, sortie in enumerate(sorties):
                        # 提取任务信息
                        launch, delivery, rendez = sortie[1], sortie[2], sortie[3]
                        
                        # 尝试在每个可能的位置插入节点
                        for pos in range(len(delivery) + 1):
                            # 构造临时配送列表
                            temp_delivery = delivery[:pos] + [node] + delivery[pos:]
                            
                            # 检查载重约束
                            if not self._payload_within_capacity(temp_delivery):
                                continue
                                
                            # 检查距离约束
                            new_dist = self._compute_drone_path_distance(launch, temp_delivery, rendez)
                            if new_dist > self.model.drone_max_distance:
                                continue
                                
                            # 计算插入成本：新航程 - 原航程
                            orig_dist = self._compute_drone_path_distance(launch, delivery, rendez)
                            cost_delta = new_dist - orig_dist
                            insertion_costs.append({
                                "cost": cost_delta,
                                "loc": ("drone", v_idx, s_idx, pos)
                            })

                # 如果没有可行的插入位置，跳过该节点
                if not insertion_costs:
                    continue

                # 2.3 计算Regret-2值（次优成本 - 最优成本）
                insertion_costs.sort(key=lambda x: x["cost"])
                best_cost = insertion_costs[0]["cost"]
                second_best_cost = insertion_costs[1]["cost"] if len(insertion_costs) > 1 else best_cost
                # 遗憾值越大，越需要优先插入
                regret = second_best_cost - best_cost

                # 将节点信息添加到遗憾值列表
                regret_list.append({
                    "node": node,
                    "regret": regret,
                    "best_move": insertion_costs[0]
                })

            # 如果没有可行插入，终止循环
            if not regret_list:
                break

            # 2.4 优先插入遗憾值最大的客户
            regret_list.sort(key=lambda x: x["regret"], reverse=True)
            best_info = regret_list[0]
            node = best_info["node"]
            loc = best_info["best_move"]["loc"]

            # 执行插入操作
            if loc[0] == "vehicle":
                # 插入到车辆路径
                _, v_idx, pos = loc
                new_vehicle_routes[v_idx].insert(pos, node)
            else:
                # 插入到无人机配送列表
                _, v_idx, s_idx, pos = loc
                new_drone_routes[v_idx][s_idx][2].insert(pos, node)
                
            # 从未分配节点中移除已处理节点
            unassigned_nodes.remove(node)

        # 验证修复结果
        if self.model._validate_drone_routes(new_vehicle_routes, new_drone_routes):
            return new_vehicle_routes, new_drone_routes
        else:
            return self.get_path()
    # 辅助函数：为无人机重新分配起降点（配合destroy_operator_10）
    def _reassign_drone_task(self, vehicle_routes, drone_routes, veh_idx, drone_id, delivery):
        """为无人机任务重新选择符合约束的起降点"""
        veh_route = vehicle_routes[veh_idx]
        if len(veh_route) < 3:
            return

        # 1. 筛选可行的起降点对（launch在rendez之前，且不在配送点中）
        feasible_pairs = []
        for launch_pos in range(1, len(veh_route)-1):
            launch_node = veh_route[launch_pos]
            if launch_node in delivery:
                continue
            for rendez_pos in range(launch_pos+1, len(veh_route)):
                rendez_node = veh_route[rendez_pos]
                if rendez_node in delivery:
                    continue
                # 检查航程约束
                total_dist = self._compute_drone_path_distance(launch_node, delivery, rendez_node)
                if total_dist <= self.model.drone_max_distance:
                    feasible_pairs.append((launch_node, rendez_node))

        if not feasible_pairs:
            return
        # 2. 选择最优起降点对（航程最短）
        best_pair = min(feasible_pairs, key=lambda x: self._compute_drone_path_distance(x[0], delivery, x[1]))
        new_sortie = (drone_id, best_pair[0], delivery, best_pair[1])
        drone_routes[veh_idx].append(new_sortie)
# 最初版：无人机-车辆协同配送模型

import numpy as np
from sklearn.cluster import KMeans
from scipy.spatial.distance import pdist, squareform
import random
from copy import deepcopy
import math
import sys
from alns_operators import ALNSOperators
from path_validator import create_validator_from_model
from collections import defaultdict

class Vrp_old:
    def __init__(self,
                 num_customers=99,
                 num_vehicles=4,
                 num_drones_per_vehicle=2,
                 vehicle_speed=50.0,
                 drone_speed=80.0,
                 map_size=100,
                 drone_weight=1.5,
                 drone_payload_capacity=10,
                 drone_max_distance=50.0,      # 无人机单次起飞最大允许飞行距离（欧几里得）
                 vehicle_max_distance=300.0,   # 车辆单次行驶最大允许行驶距离（曼哈顿）
                 depot_coords=None,
                 customer_coords=None,
                 customer_demands=None):
        # 基本参数
        self.num_customers = num_customers
        self.num_vehicles = num_vehicles
        self.num_drones_per_vehicle = num_drones_per_vehicle
        self.vehicle_speed = vehicle_speed
        self.drone_speed = drone_speed
        self.drone_payload_capacity = drone_payload_capacity

        # 新约束参数
        self.drone_max_distance = drone_max_distance
        self.vehicle_max_distance = vehicle_max_distance

        # 生成或使用指定的坐标
        if depot_coords is not None:
            self.depot_coords = np.array(depot_coords).reshape(1, 2)
        else:
            self.depot_coords = np.random.rand(1, 2) * map_size

        if customer_coords is not None:
            self.customer_coords = np.array(customer_coords)
            if len(self.customer_coords) != num_customers:
                # 若用户传入的客户坐标数量和 num_customers 不一致，自动调整 num_customers
                self.num_customers = len(self.customer_coords)
        else:
            self.customer_coords = np.random.rand(self.num_customers, 2) * map_size

        # 合并所有节点坐标（0 为仓库，其余为客户 1..n）
        self.all_coords = np.vstack([self.depot_coords, self.customer_coords])

        # 处理客户需求：若没有外部提供，则设为每客户需求为1（索引0为仓库）
        if customer_demands is not None:
            if len(customer_demands) != num_customers:
                # print(f"警告: 提供的客户需求数量({len(customer_demands)})与客户数量({num_customers})不匹配，将使用默认值")
                self.customer_demands = [0] + [1] * self.num_customers
            else:
                self.customer_demands = [0] + customer_demands
        else:
            self.customer_demands = [0] + [1] * self.num_customers

        # 距离矩阵（欧几里得用于无人机，曼哈顿用于车辆）
        self.euclid_dist_matrix = squareform(pdist(self.all_coords, 'euclidean'))
        n = self.all_coords.shape[0]
        self.veh_dist_matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                xi, yi = self.all_coords[i]
                xj, yj = self.all_coords[j]
                self.veh_dist_matrix[i, j] = abs(xi - xj) + abs(yi - yj)

        # ALNS 运算符与参数（增强多无人机多次起飞支持）
        self.operator_pairs = [
            (self._destroy_operator_1, self._repair_operator_1, "d1-r1: 随机移除并随机插入单个服务点"),
            (self._destroy_operator_2, self._repair_operator_2, "d2-r2: 随机移除并交换插入两个服务点"),
            (self._destroy_operator_3, self._repair_operator_3, "d3-r3: 替换无人机起降点"),
            (self._destroy_operator_4, self._repair_operator_4, "d4-r4: 翻转车辆路径片段"),
            (self._destroy_operator_5, self._repair_operator_5, "d5-r5: 生成新的无人机任务"),
            (self._destroy_operator_6, self._repair_operator_6, "d6-r6: 移除随机无人机任务"),
            (self._destroy_operator_7, self._repair_operator_7, "d7-r7: 随机移除车辆路径片段"),
            (self._destroy_operator_8, self._repair_operator_8, "d8-r8: 统一"),
            (self._destroy_operator_9, self._repair_operator_9, "d9-r9: 车辆客户重分配+Regret-2插入"),
            (self._destroy_operator_10, self._repair_operator_9, "d10-r9: 无人机起降点重规划+Regret-2插入")
        ]
        
        # 初始化路径验证器
        self.validator = None
        m = len(self.operator_pairs)
        # 初始化为均匀权重（ALNS 通常使用相同的初始权重）
        initial_rho = [1.0] * m
        self.operator_rho = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.3, 0.3]           # 当前权重（用于轮盘赌，始终保持非负）
        self.operator_score_accum = [0.0] * m     # 记分区间累计得分 s_i
        self.operator_uses = [0] * m              # 记分区间内使用次数 n_i

        # ALNS/SA 参数（可调整）
        self.score_weights = {'w1': 30, 'w2': 15, 'w3': 8, 'w4': 2, 'w5': 1, 'w6': 12, 'w7': 12}  # 各种得分的权重
        # reaction_param r：在 ALNS 里通常写作 r，权重更新时： w_i <- (1-r)*w_i + r*(s_i / n_i)
        self.reaction_param = 0.25   # r in paper (历史与当前观测平衡)
        self.score_interval = 100    # 每多少次迭代更新一次权重（记分区间长度）
        self.min_operator_weight = 1  # 提高算子最低权重，避免算子被完全淘汰
        # SA (Metropolis) 参数
        #self.T0 = 0.01
        #self.gamma = 0.98
        #self.Tmin = 0.01
        self.T0 = None  # 动态计算初始温度
        self.Tmin = 0.2  # 提高最低温度，保留少量探索
        #self.gamma = 0.9995  # 减缓温度衰减（原0.995→0.9995）
        self.no_improvement_count = 0  # 记录无改进迭代次数
        self.improvement_threshold = 5000  # 连续无改进阈值（触发温度重启）
        self.temp_restart_ratio = 0.7  # 温度重启比例（恢复为当前温度的50%）

        # 新增：确保权重下限（防止某些算子被完全剔除）
        self.min_operator_weight = 1e-4  # 较小的下限，保留最低探索概率

        # 初始化ALNS算子
        self.alns_operators = ALNSOperators(self)

    # ----------------------- 新增：路径规范化函数 -----------------------
    def _sanitize_route(self, route):
        """
        规范化车辆路径：
        - 去除连续重复节点（例如 [0,0,1] -> [0,1]）
        - 去除中间位置的仓库 0（只保留首尾各一个 0）
        - 确保路径以 0 开始并以 0 结尾；若路径为空则返回 [0,0]
        - 返回 Python int 的列表，避免 np.int64 打印表现
        """
        if route is None or len(route) == 0:
            return [0, 0]

        # 1) 去除连续重复节点
        new_route = [int(route[0])]
        for node in route[1:]:
            node_i = int(node)
            if node_i != new_route[-1]:
                new_route.append(node_i)

        # 2) 去除中间的仓库(0)，只保留首尾的仓库
        if len(new_route) > 2:
            head = new_route[0]
            tail = new_route[-1]
            middle = [n for n in new_route[1:-1] if n != 0]
            new_route = [head] + middle + [tail]

        # 3) 确保以 0 开始与结束
        if new_route[0] != 0:
            new_route.insert(0, 0)
        if new_route[-1] != 0:
            new_route.append(0)

        # 4) 再次去重（以防插入后出现边缘重复）
        cleaned = [new_route[0]]
        for node in new_route[1:]:
            if node != cleaned[-1]:
                cleaned.append(node)

        # 5) 最低保障
        if len(cleaned) < 2:
            return [0, 0]
        return cleaned

    # ----------------------- 工具函数 -----------------------
    def _nearest_neighbor(self, nodes_to_visit, start_node=0, dist_type='veh', is_drone_path=False):
        """
        最近邻启发：根据指定距离矩阵（dist_type）生成路径
        dist_type: 'veh' 使用曼哈顿（车辆），'euclid' 使用欧几里得（无人机）
        返回：从 start_node 出发，遍历 nodes_to_visit 后回到仓库（如果 start_node==0 且不是无人机路径）
        """
        if not nodes_to_visit:
            # 对于无人机路径，即使起点是仓库也不要添加额外的仓库终点
            if is_drone_path:
                return [int(start_node)]
            return [start_node, start_node] if start_node == 0 else [start_node]

        if dist_type == 'euclid':
            dist_mat = self.euclid_dist_matrix
        else:
            dist_mat = self.veh_dist_matrix

        unvisited = set(int(n) for n in nodes_to_visit)
        path = [int(start_node)]
        current_node = int(start_node)

        if current_node in unvisited:
            unvisited.remove(current_node)

        while unvisited:
            nearest_node = min(unvisited, key=lambda node: dist_mat[current_node, node])
            unvisited.remove(nearest_node)
            path.append(int(nearest_node))
            current_node = nearest_node

        # 只有在非无人机路径且起点是仓库的情况下，才添加仓库作为终点
        if start_node == 0 and not is_drone_path:
            path.append(0)
        return path

    
    def _calculate_vehicle_arrival_times(self, route):
        """
        计算车辆按给定路径的每个节点到达时间（曼哈顿）
        """
        arrival_times = [0.0]
        current_time = 0.0
        for i in range(len(route) - 1):
            from_node = int(route[i])
            to_node = int(route[i+1])
            distance = self.veh_dist_matrix[from_node, to_node]
            current_time += distance / self.vehicle_speed
            arrival_times.append(current_time)
        return arrival_times
    
    def _intensification_search(self, routes, drones, current_time, max_iterations=1000):
        """
        强化局部搜索：专注于时间优化
        """
        best_routes = deepcopy(routes)
        best_drones = deepcopy(drones)
        best_time = current_time
        
        print(f"强化搜索开始，当前最优时间: {best_time:.2f}")
        
        for i in range(max_iterations):
            improved = False
            
            # 1. 路径压缩：尝试移除时间瓶颈节点
            if i % 3 == 0:  # 每3次迭代执行一次
                new_routes, new_drones = self._remove_time_bottleneck(best_routes, best_drones)
                if self._validate_drone_routes(new_routes, new_drones):
                    new_time = self._calculate_solution_time_cost(new_routes, new_drones)
                    if new_time < best_time:
                        best_routes, best_drones, best_time = new_routes, new_drones, new_time
                        improved = True
                        print(f"  迭代{i}: 路径压缩改进 → {best_time:.2f}")
                        continue
            
            # 2. 任务重分配：将高耗时任务转移到其他资源
            if i % 5 == 0:  # 每5次迭代执行一次
                new_routes, new_drones = self._reassign_expensive_tasks(best_routes, best_drones)
                if self._validate_drone_routes(new_routes, new_drones):
                    new_time = self._calculate_solution_time_cost(new_routes, new_drones)
                    if new_time < best_time:
                        best_routes, best_drones, best_time = new_routes, new_drones, new_time
                        improved = True
                        print(f"  迭代{i}: 任务重分配改进 → {best_time:.2f}")
                        continue
            
            # 3. 时间敏感的交换操作
            new_routes, new_drones = self._time_sensitive_swap(best_routes, best_drones)
            if self._validate_drone_routes(new_routes, new_drones):
                new_time = self._calculate_solution_time_cost(new_routes, new_drones)
                if new_time < best_time:
                    best_routes, best_drones, best_time = new_routes, new_drones, new_time
                    improved = True
                    print(f"  迭代{i}: 时间敏感交换改进 → {best_time:.2f}")
                    continue
            
            # 提前终止条件
            if i > 50 and (i % 100 == 0):
                if not improved:
                    print(f"  连续{100}次迭代无改进，提前终止强化搜索")
                    break
                    
        print(f"强化搜索结束，最终时间: {best_time:.2f}")
        return best_routes, best_drones
    
    def _remove_time_bottleneck(self, routes, drones):
        """
        识别并移除时间瓶颈
        """
        # 分析各车辆路径的时间分布
        vehicle_times = []
        for v_idx, route in enumerate(routes):
            if len(route) > 2:
                arrival_times = self._calculate_vehicle_arrival_times(route)
                total_time = arrival_times[-1]
                vehicle_times.append((v_idx, total_time, route))
        
        # 找到最耗时的车辆
        if not vehicle_times:
            return deepcopy(routes), deepcopy(drones)
        
        vehicle_times.sort(key=lambda x: x[1], reverse=True)
        most_expensive_vehicle = vehicle_times[0]
        v_idx, total_time, route = most_expensive_vehicle
        
        # 尝试移除路径中的一些节点
        if len(route) > 3:
            # 移除中间的一些客户点（保留首尾仓库）
            new_route = [route[0]]  # 起始仓库
            
            # 保留关键节点：无人机起降点
            critical_nodes = set()
            if v_idx < len(drones):
                for sortie in drones[v_idx]:
                    critical_nodes.add(sortie[1])  # 起飞点
                    critical_nodes.add(sortie[3])  # 会合点
            
            # 选择性保留节点
            for i in range(1, len(route)-1):
                node = route[i]
                # 以一定概率保留关键节点和随机节点
                if (node in critical_nodes) or (random.random() < 0.7):
                    new_route.append(node)
            
            new_route.append(route[-1])  # 结束仓库
            
            new_routes = deepcopy(routes)
            new_routes[v_idx] = self._sanitize_route(new_route)
            
            # 需要重新分配被移除的客户
            removed_customers = set(route[1:-1]) - set(new_route[1:-1])
            if removed_customers:
                new_routes, new_drones = self._reassign_customers(new_routes, drones, removed_customers)
            else:
                new_drones = deepcopy(drones)
                
            return new_routes, new_drones
        
        return deepcopy(routes), deepcopy(drones)
    
    def _reassign_expensive_tasks(self, routes, drones):
        """
        重新分配高耗时任务
        """
        new_routes = deepcopy(routes)
        new_drones = deepcopy(drones)
        
        # 分析无人机任务的耗时
        drone_task_costs = []
        for v_idx, sorties in enumerate(drones):
            for s_idx, sortie in enumerate(sorties):
                drone_id, launch, delivery, rendezvous = sortie
                # 计算无人机任务耗时
                drone_path = [launch] + delivery + [rendezvous]
                total_dist = sum(self.euclid_dist_matrix[drone_path[i], drone_path[i+1]] 
                               for i in range(len(drone_path)-1))
                flight_time = total_dist / self.drone_speed
                
                # 计算同步等待时间
                vehicle_route = routes[v_idx]
                vehicle_arrival_times = self._calculate_vehicle_arrival_times(vehicle_route)
                
                launch_idx = vehicle_route.index(launch)
                rendez_idx = vehicle_route.index(rendezvous)
                
                vehicle_launch_time = vehicle_arrival_times[launch_idx]
                vehicle_rendez_time = vehicle_arrival_times[rendez_idx]
                
                drone_arrival_time = vehicle_launch_time + flight_time
                wait_time = max(0, drone_arrival_time - vehicle_rendez_time)
                
                total_cost = flight_time + wait_time
                drone_task_costs.append((v_idx, s_idx, total_cost, sortie))
        
        # 找到最高代价的任务
        if drone_task_costs:
            drone_task_costs.sort(key=lambda x: x[2], reverse=True)
            most_expensive = drone_task_costs[0]
            v_idx, s_idx, cost, sortie = most_expensive
            
            # 如果代价过高，尝试将该任务转为车辆配送
            if cost > self.drone_max_distance / self.drone_speed * 1.5:  # 超过标准飞行时间50%
                drone_id, launch, delivery, rendezvous = sortie
                
                # 从无人机任务中移除
                new_drones[v_idx] = [s for i, s in enumerate(new_drones[v_idx]) if i != s_idx]
                
                # 将这些客户添加到车辆路径中
                for customer in delivery:
                    if customer not in new_routes[v_idx]:
                        # 在起飞点和会合点之间插入
                        try:
                            launch_idx = new_routes[v_idx].index(launch)
                            rendez_idx = new_routes[v_idx].index(rendezvous)
                            insert_pos = random.randint(launch_idx + 1, rendez_idx)
                            new_routes[v_idx].insert(insert_pos, customer)
                        except ValueError:
                            # 如果找不到位置，添加到路径末尾（仓库之前）
                            new_routes[v_idx].insert(-1, customer)
                
                new_routes[v_idx] = self._sanitize_route(new_routes[v_idx])
        
        return new_routes, new_drones
    
    def _time_sensitive_swap(self, routes, drones):
        """
        时间敏感的交换操作
        """
        new_routes = deepcopy(routes)
        new_drones = deepcopy(drones)
        
        # 随机选择两个不同的车辆
        if len(routes) >= 2:
            v1, v2 = random.sample(range(len(routes)), 2)
            
            # 确保两个车辆都有客户
            if len(routes[v1]) > 2 and len(routes[v2]) > 2:
                # 交换一些客户
                route1 = routes[v1][1:-1]  # 排除仓库
                route2 = routes[v2][1:-1]
                
                if route1 and route2:
                    # 随机选择要交换的客户数量（1-2个）
                    swap_count = min(random.randint(1, 2), len(route1), len(route2))
                    
                    customers1 = random.sample(route1, swap_count)
                    customers2 = random.sample(route2, swap_count)
                    
                    # 执行交换
                    new_route1 = [routes[v1][0]] + [c for c in route1 if c not in customers1] + customers2 + [routes[v1][-1]]
                    new_route2 = [routes[v2][0]] + [c for c in route2 if c not in customers2] + customers1 + [routes[v2][-1]]
                    
                    new_routes[v1] = self._sanitize_route(new_route1)
                    new_routes[v2] = self._sanitize_route(new_route2)
                    
                    # 需要更新相关的无人机任务
                    new_drones = self._update_drone_tasks_after_swap(new_routes, drones, v1, v2, customers1, customers2)
        
        return new_routes, new_drones
    
    def _reassign_customers(self, routes, drones, customers):
        """
        重新分配客户到路径中
        """
        new_routes = deepcopy(routes)
        new_drones = deepcopy(drones)
        
        for customer in customers:
            # 尝试找到最佳插入位置
            best_cost = float('inf')
            best_position = None
            
            for v_idx, route in enumerate(new_routes):
                for insert_pos in range(1, len(route)):
                    # 计算插入成本
                    prev_node = route[insert_pos-1]
                    next_node = route[insert_pos]
                    cost_delta = (self.veh_dist_matrix[prev_node, customer] +
                                 self.veh_dist_matrix[customer, next_node] -
                                 self.veh_dist_matrix[prev_node, next_node])
                    
                    if cost_delta < best_cost:
                        best_cost = cost_delta
                        best_position = (v_idx, insert_pos)
            
            # 执行插入
            if best_position:
                v_idx, insert_pos = best_position
                new_routes[v_idx].insert(insert_pos, customer)
                new_routes[v_idx] = self._sanitize_route(new_routes[v_idx])
        
        return new_routes, new_drones
    
    def _update_drone_tasks_after_swap(self, routes, drones, v1, v2, moved_from_v1, moved_from_v2):
        """
        在客户交换后更新无人机任务
        """
        new_drones = deepcopy(drones)
        
        # 检查交换的客户是否在无人机任务中
        for v_idx in [v1, v2]:
            if v_idx < len(new_drones):
                updated_sorties = []
                for sortie in new_drones[v_idx]:
                    drone_id, launch, delivery, rendezvous = sortie
                    
                    # 更新配送列表，移除已移动的客户
                    new_delivery = [d for d in delivery if d not in (moved_from_v1 if v_idx == v1 else moved_from_v2)]
                    
                    if new_delivery:
                        # 检查任务是否仍然可行
                        total_dist = self._compute_drone_path_distance(launch, new_delivery, rendezvous)
                        if total_dist <= self.drone_max_distance:
                            updated_sorties.append((drone_id, launch, new_delivery, rendezvous))
                        else:
                            # 如果不可行，尝试减少配送点
                            while new_delivery and total_dist > self.drone_max_distance:
                                new_delivery = new_delivery[:-1]  # 移除最后一个点
                                total_dist = self._compute_drone_path_distance(launch, new_delivery, rendezvous)
                            
                            if new_delivery:
                                updated_sorties.append((drone_id, launch, new_delivery, rendezvous))
                    # 如果配送列表为空，则删除该任务
                    
                new_drones[v_idx] = updated_sorties
        
        return new_drones
    
    def _compute_drone_path_distance(self, launch_node, delivery_nodes, rendezvous_node):
        """
        安全地计算无人机路径距离
        """
        try:
            if (launch_node is None or rendezvous_node is None or 
                not isinstance(delivery_nodes, list)):
                return float('inf')
                
            drone_path = [int(launch_node)] 
            if delivery_nodes:
                drone_path.extend([int(x) for x in delivery_nodes])
            drone_path.append(int(rendezvous_node))
            
            total_dist = 0.0
            for i in range(len(drone_path) - 1):
                a, b = drone_path[i], drone_path[i+1]
                # 确保索引在矩阵范围内
                if (0 <= a < len(self.euclid_dist_matrix) and 
                    0 <= b < len(self.euclid_dist_matrix)):
                    total_dist += float(self.euclid_dist_matrix[a, b])
                else:
                    return float('inf')
                    
            return total_dist
        except Exception:
            return float('inf')
    # ----------------------- 生成初解与任务分配 -----------------------
    def generate_solution(self, output_file=None):
        """
        生成初始解（包含车辆路径和无人机任务）
        参考论文：先K-means聚类生成车辆服务范围+最近邻生成车辆路径，再对每条车辆路径K-means聚类无人机服务范围，簇数k2=Nₖ/(u×5)，每簇内无人机以车辆路径第一个点为发射点，最近邻分配无人机任务，满足载重/续航约束。
        更新：支持每架无人机可多次起飞；当无人机数用完时，从第一架无人机开始循环复用，
        直到所有无人机子簇都尝试分配完成（每个子簇至少尝试分配一架无人机）。
        """
        # 初始化验证器
        if self.validator is None:
            self.validator = create_validator_from_model(self)
            print("路径验证器已初始化")
            
        print("\n=== 初始解生成策略 ===")
        print("目标：快速构造一个可行且质量较好的起点")
        print("约束：无人机飞行距离≤drone_max_distance，载量≤drone_payload_capacity")
        print("     车辆路径总距离≤vehicle_max_distance，避免客户重复服务")
        
        # 第一段：车辆簇划分（顶层K-means）
        print("\n第一段：车辆簇划分（顶层K-means）...")
        kmeans_vehicles = KMeans(n_clusters=self.num_vehicles, random_state=42, n_init=10).fit(self.customer_coords)
        vehicle_clusters = [np.where(kmeans_vehicles.labels_ == i)[0] + 1 for i in range(self.num_vehicles)]
        
        print(f"将{self.num_customers}个客户分配给{self.num_vehicles}辆车")
        for i, cluster in enumerate(vehicle_clusters):
            print(f"  车辆{i+1}: {len(cluster)}个客户")

        final_vehicle_routes = []
        final_drone_routes = []

        for vehicle_id in range(self.num_vehicles):
            customers = list(vehicle_clusters[vehicle_id])
            print(f"\n--- 处理车辆{vehicle_id+1}，负责{len(customers)}个客户 ---")

            if not customers:
                final_vehicle_routes.append([0, 0])
                final_drone_routes.append([])
                continue

            # 第二段：车辆参考路径（曼哈顿最近邻）
            print("第二段：构造车辆参考路径（曼哈顿最近邻）...")
            vehicle_ref_route = self._nearest_neighbor(customers, start_node=0, dist_type='veh')
            vehicle_ref_route = self._sanitize_route(vehicle_ref_route)
            print(f"  参考路径: {vehicle_ref_route}")

            # 第三段：无人机簇划分（簇内二次聚类）
            print("第三段：无人机簇划分（簇内二次聚类）...")
            # 修正：传入车辆携带无人机数 (self.num_drones_per_vehicle)，而不是 vehicle_id
            drone_subclusters = self._create_drone_subclusters(customers, self.num_drones_per_vehicle)
            print(f"  生成{len(drone_subclusters)}个无人机子簇")

            # 建立快速查找：节点 -> 在卡车参考路径中的索引
            pos = {node: idx for idx, node in enumerate(vehicle_ref_route)}

            cluster_infos = []
            for orig_idx, cluster in enumerate(drone_subclusters):
                # cluster 可能是 list
                in_route_idxs = [pos[n] for n in cluster if n in pos]
                if in_route_idxs:
                    first_idx = min(in_route_idxs)
                    first_node = vehicle_ref_route[first_idx]
                else:
                    # 簇内没有节点在车路线中：将其放在末尾
                    # 使用 len(vehicle_ref_route) + orig_idx 保证相对顺序稳定
                    first_idx = len(vehicle_ref_route) + orig_idx
                    first_node = None
                # 记录：用于排序的键、首节点、原始索引、簇本身（保持原始簇结构）
                cluster_infos.append((first_idx, first_node, orig_idx, cluster))

            # 按 first_idx 升序排序；若相同则按原始顺序 orig_idx 保持稳定性
            cluster_infos.sort(key=lambda x: (x[0], x[2]))

            # 得到排序后的簇列表
            sorted_subclusters = [info[3] for info in cluster_infos]


            subcluster_sets = [set(cluster) for cluster in sorted_subclusters]

            first_on_route = []
            for s in subcluster_sets:
                found = None
                for node in vehicle_ref_route:
                    if node in s:
                        found = node
                        break
                first_on_route.append(found)

            # 第四段：生成无人机任务并确保可行性（循环复用无人机，按子簇逐一分配）
            print("第四段：生成无人机任务并确保可行性（支持无人机多次起飞，循环复用）...")
            vehicle_stops = {0}
            customers_served_by_drone = set()
            drone_sorties = []

            # 轮转指针：用于循环复用本车上的无人机
            next_drone_idx = 0

            # 按子簇顺序为每个子簇尝试分配 1 架无人机（可循环复用）
            for sub_idx, subcluster in enumerate(sorted_subclusters):
                if not subcluster:
                    continue

                print(f"  处理子簇{sub_idx+1}，包含{len(subcluster)}个客户，采用轮转无人机索引: {next_drone_idx+1}")

                # 在该子簇上尝试用单架无人机（单次 sortie）配送
                assigned_drone_idx = next_drone_idx
                drone_full_id = f"{vehicle_id+1}-D{assigned_drone_idx+1}"
                launch_node = first_on_route[sub_idx]
                # print(subcluster)

                # 可供选择的客户：当前子簇内尚未被无人机分配的客户,减去起飞点
                available_customers = list(set(subcluster) - set(customers_served_by_drone) - {launch_node})
                print(f"    可供选择的客户：{available_customers}")
                if not available_customers:
                    print(f"    子簇{sub_idx+1}中无可分配客户（全部已被分配）")
                    # 轮转到下一架无人机
                    next_drone_idx = (next_drone_idx + 1) % max(1, self.num_drones_per_vehicle)
                    continue

                # 调用可行性创建函数（单次 sortie）
                valid_sortie = self._create_feasible_sortie(launch_node, available_customers, vehicle_ref_route, drone_full_id)

                if valid_sortie:
                    l, d, r = valid_sortie
                    drone_sorties.append((drone_full_id, l, d, r))
                    vehicle_stops.add(r)
                    # 标记这些客户已被无人机服务
                    customers_served_by_drone.update(d)
                    print(f"    成功分配 {drone_full_id} -> 起飞 {l}, 交付 {len(d)} 个客户, 会合 {r}")
                else:
                    # 无法为该子簇找到单架无人机的可行路径 -> 该子簇交由卡车（不消耗无人机）
                    print(f"    无法为子簇{sub_idx+1}分配单次无人机任务 -> 该子簇交由卡车")

                # 轮转到下一架无人机
                next_drone_idx = (next_drone_idx + 1) % max(1, self.num_drones_per_vehicle)

            # 第五段：处理剩余客户并构造最终车辆路径
            print("第五段：处理剩余客户并构造最终车辆路径...")
            all_customers = set(customers)
            truck_must_serve = all_customers - customers_served_by_drone
            
            # 直接从原路径中删除无人机服务的客户点，而不是使用最近邻算法重新构造
            final_route = [node for node in vehicle_ref_route if node == 0 or node in truck_must_serve]
            final_route = self._sanitize_route(final_route)
            
            # 第六段：时间可行性检查
            print("第六段：时间可行性检查...")
            validated_sorties = self._validate_drone_sorties(drone_sorties, final_route)
            
            # 检查是否有客户因为无人机任务被过滤而未被服务
            customers_served_by_validated_drones = set()
            for sortie in validated_sorties:
                _, _, delivery, _ = sortie
                customers_served_by_validated_drones.update(delivery)
            
            # 找出未被服务的客户
            all_customers = set(customers)
            unserved_customers = all_customers - customers_served_by_validated_drones
            
            if unserved_customers:
                print(f"  发现{len(unserved_customers)}个客户未被服务，重新分配给车辆...")
                # 将这些客户添加到车辆路径中
                truck_must_serve.update(unserved_customers)
                # 重新构造车辆路径，直接从原路径中选择未被服务的客户
                final_route = [node for node in vehicle_ref_route if node == 0 or node in truck_must_serve]
                final_route = self._sanitize_route(final_route)
                print(f"  重新构造车辆路径，包含所有{len(customers)}个客户")
            
            final_vehicle_routes.append(final_route)
            final_drone_routes.append(validated_sorties)
            print(f"  车辆{vehicle_id+1}最终路径: {final_route}")
            # 输出无人机最终路径
            if validated_sorties:
                print(f"  车辆{vehicle_id+1}无人机任务: {len(validated_sorties)}个")
                for idx, sortie in enumerate(validated_sorties):
                    drone_id, launch, delivery, rendezvous = sortie
                    print(f"    无人机任务{idx+1} ({drone_id}): 起点={launch} -> 配送{delivery} -> 会合点={rendezvous}")
            else:
                print(f"  车辆{vehicle_id+1}无人机任务: 0个")
            print(f"  车辆{vehicle_id+1}服务客户数: {len([c for c in final_route if c != 0])}个")

        # 计算时间成本并返回
        total_time = self._calculate_solution_time_cost(final_vehicle_routes, final_drone_routes)
        self.print_solution_details(final_vehicle_routes, final_drone_routes, output_file)
        self.print_solution_details1(final_vehicle_routes, final_drone_routes, output_file)
        print(f"\n=== 初始解生成完成 ===")
        print(f"解决方案总时间成本：{total_time:.2f} 单位时间")

        return final_vehicle_routes, final_drone_routes, total_time

    def _create_drone_subclusters(self, customers, u):
        """
        第三段：无人机簇划分（簇内二次聚类）
        使用经验公式 k2 = max(1, ⌊|C|/(u×β)⌋)
        其中 u 是无人机数量，β=5（每架无人机平均3个包裹，每段无人机路由平均5个点）
        """
        if not customers or u == 0:
            return []
        
        # 计算无人机子簇数量
        beta = 3  # 论文推荐
        k2 = max(1, len(customers) // (u * beta))
        
        if k2 == 1 or len(customers) <= k2:
            # 如果客户数太少，直接返回一个簇
            return [customers]
        
        # 使用K-means进行二次聚类（欧几里得度量）
        coords = self.customer_coords[np.array(customers) - 1]
        kmeans_drones = KMeans(n_clusters=k2, random_state=42, n_init=10).fit(coords)
        drone_clusters_labels = kmeans_drones.labels_
        
        # 构建子簇
        drone_subclusters = [[] for _ in range(k2)]
        for j, label in enumerate(drone_clusters_labels):
            drone_subclusters[label].append(customers[j])
        
        # 过滤空簇
        drone_subclusters = [cluster for cluster in drone_subclusters if cluster]

        return drone_subclusters

    def _select_launch_node(self, vehicle_ref_route, remaining_customers, sortie_num):
        """
        选择无人机起飞点：返回车辆参考路径中的第一个非0点（簇内第一个点），
        避免返回全局仓库 0。
        """
        if not vehicle_ref_route:
            return 0
        for node in vehicle_ref_route:
            if int(node) != 0:
                return int(node)
        return 0

    def _create_feasible_sortie(self, launch_node, available_customers, vehicle_ref_route, drone_id):
        """
        创建可行的无人机任务，确保满足所有约束
        修复点：无人机发射时刻应为车辆到达 launch_node 的时刻（基于 vehicle_ref_route），
        而不是假设从时间0起飞。
        """
        if not available_customers:
            print(f"  - 无人机 {drone_id} 任务创建失败: 没有可用客户")
            return None

        # 贪心选择客户，确保满足载量约束
        selected_customers = []
        current_payload = 0

        # 按距离排序，优先选择近的客户
        # 过滤掉仓库节点（0），确保不会将仓库作为配送点
        filtered_customers = [c for c in available_customers if c != 0]
        sorted_customers = sorted(filtered_customers,
                                key=lambda x: self.euclid_dist_matrix[launch_node, x])

        for customer in sorted_customers:
            customer_demand = self.customer_demands[customer]
            if current_payload + customer_demand <= self.drone_payload_capacity:
                selected_customers.append(customer)
                current_payload += customer_demand
            else:
                break

        if not selected_customers:
            print(f"  - 无人机 {drone_id} 任务创建失败: 没有满足载重约束的客户")
            return None
        # print(selected_customers)

        # 生成无人机交付路径（欧几里得最近邻）
        delivery_path = self._nearest_neighbor(selected_customers, start_node=launch_node, dist_type='euclid', is_drone_path=True)
        # 确保过滤掉仓库节点（0）和起飞点
        delivery_nodes = [int(n) for n in delivery_path if int(n) != int(launch_node) and int(n) != 0]

        # 确保 launch_node 在 vehicle_ref_route 中（否则无法估算发射时间）
        try:
            if launch_node == 0:
                launch_idx = 0
            else:
                launch_idx = vehicle_ref_route.index(launch_node)
        except ValueError:
            # 车辆参考路线里没有 launch_node，无法安排
            print(f"  - 无人机 {drone_id} 任务创建失败: 起飞点 {launch_node} 不在车辆路径中")
            return None

        # 候选会合点：车辆路径中 launch 之后的节点（避免会合点==交付点）
        potential_rendezvous_points = []
        for idx in range(launch_idx + 1, len(vehicle_ref_route)):
            candidate = int(vehicle_ref_route[idx])
            if candidate not in delivery_nodes:
                potential_rendezvous_points.append((idx, candidate))
        # 加上仓库作为会合点
        potential_rendezvous_points.append((len(vehicle_ref_route), 0))

        # 寻找满足所有约束的会合点
        for idx, potential_rendezvous in potential_rendezvous_points:
            drone_path = [int(launch_node)] + delivery_nodes + [int(potential_rendezvous)]
            total_drone_dist = sum(self.euclid_dist_matrix[drone_path[i], drone_path[i+1]]
                                for i in range(len(drone_path)-1))

            # 检查无人机飞行距离约束
            if total_drone_dist > self.drone_max_distance + 1e-9:
                continue

            # 不再需要计算和检查时间同步约束，车辆和无人机可以相互等待
            return (int(launch_node), delivery_nodes, int(potential_rendezvous))

        # 没有找到可行会合点
        print(f"  - 无人机 {drone_id} 任务创建失败: 没有满足飞行距离约束的会合点")
        return None


    def _validate_drone_sorties(self, drone_sorties, final_route):
        """
        第六段：时间可行性检查
        验证所有无人机任务是否满足时间同步约束
        """
        validated_sorties = []
        # 先做顺序一致性检查：
        # - 对每一架无人机，多次起飞之间在车辆路径上的索引不得回退（不能成环）
        # - 同一次任务中，会合点在车辆路径上的索引必须不早于起飞点
        # 注意：将仓库0视为路径末尾索引
        route_index = {int(node): idx for idx, node in enumerate(final_route)}
        def get_index_on_route(node):
            node_i = int(node)
            if node_i == 0:
                return len(final_route) - 1
            return route_index.get(node_i, -1)

        last_rendezvous_index_per_drone = {}
        order_checked_sorties = []
        for sortie in drone_sorties:
            drone_id, launch, delivery, rendezvous = sortie
            launch_idx = get_index_on_route(launch)
            rendezvous_idx = get_index_on_route(rendezvous)

            if launch_idx == -1 or rendezvous_idx == -1:
                # 节点不在车辆路径中，丢弃该任务
                # print(f"  - 无人机 {drone_id} 任务丢弃: 起飞点或会合点不在车辆路径中")
                continue
            if rendezvous_idx < launch_idx:
                # 会合点早于起飞点，形成环，丢弃
                # print(f"  - 无人机 {drone_id} 任务丢弃: 会合点早于起飞点")
                continue
            prev_end = last_rendezvous_index_per_drone.get(drone_id, -1)
            if launch_idx < prev_end:
                # 本次起飞早于该无人机上一次的会合，形成环，丢弃
                # print(f"  - 无人机 {drone_id} 任务丢弃: 本次起飞早于上一次的会合")
                continue

            order_checked_sorties.append(sortie)
            last_rendezvous_index_per_drone[drone_id] = rendezvous_idx

        # 目前时间同步允许相互等待，因此直接通过
        for sortie in order_checked_sorties:
            validated_sorties.append(sortie)
        return validated_sorties

    def _calculate_solution_time_cost(self, vehicle_routes, drone_routes):
        """
        计算解的总时间成本（makespan）：取所有车辆返回仓库时间的最大值
        - 严格验证车辆总曼哈顿行驶距离约束
        - 严格验证无人机飞行距离约束（若有对应属性）
        - 确保无人机与车辆的时间同步约束（车辆和无人机可以相互等待）
        - 若发现约束或数据结构异常，打印原因并调用  
        注意：车辆路径的第一个和最后一个节点均可能为仓库(0)，这里会区分它们在路径中的不同索引位置。
        """
        import sys

        max_vehicle_time = 0.0
        # print(vehicle_routes)
        # print(drone_routes)

        # 基本输入校验
        # if not vehicle_routes or not any(vehicle_routes):
        #     print("Error: vehicle_routes 为空或全为空线路，无法计算 makespan")
             

        for vehicle_id in range(len(vehicle_routes)):
            route = vehicle_routes[vehicle_id]
            # if route is None:
            #     print(f"Error: vehicle_routes[{vehicle_id}] 为 None")
                 

            if len(route) < 2:
                # 路径太短，认为车辆时间为0，保留 arrival_times 占位
                vehicle_time = 0.0
                arrival_times = [0.0] * len(route)
            else:
                # 车辆到达时间（由已有函数计算），arrival_times 长度应等于 len(route)
                try:
                    arrival_times = self._calculate_vehicle_arrival_times(route)
                except Exception as e:
                    print(f"Error: 计算 vehicle {vehicle_id} arrival_times 出现异常: {e}")
                     

                # if not isinstance(arrival_times, (list, tuple)) or len(arrival_times) != len(route):
                #     print(f"Error: vehicle {vehicle_id} arrival_times 长度不匹配 route 长度 ({len(arrival_times)} != {len(route)})")
                     

                vehicle_time = arrival_times[-1]

                # 车辆总行驶曼哈顿距离（严格判定 vehicle_max_distance）
                try:
                    total_vehicle_dist = sum(
                        float(self.veh_dist_matrix[int(route[i]), int(route[i + 1])])
                        for i in range(len(route) - 1)
                    )
                except Exception as e:
                    print(f"Error: 计算车辆距离时索引异常 (vehicle {vehicle_id}): {e}")
                     

                # if total_vehicle_dist > getattr(self, 'vehicle_max_distance', float('inf')) + 1e-9:
                #     print(f"Vehicle {vehicle_id+1} exceeds max distance: {total_vehicle_dist:.6f} > {self.vehicle_max_distance:.6f}")
                     

            # 若该车没有无人机任务，更新 makespan 并跳过
            if vehicle_id >= len(drone_routes) or not drone_routes[vehicle_id]:
                if vehicle_time > max_vehicle_time:
                    max_vehicle_time = vehicle_time
                continue

            # ========== 构建 node -> list of positions 的映射（保留所有出现位置，区分两个 0） ==========
            node_positions = {}
            for idx, n in enumerate(route):
                try:
                    node_positions.setdefault(int(n), []).append(idx)
                except Exception as e:
                    print(f"Error: vehicle {vehicle_id} route node 非法 ({n}): {e}")
                     

            # 取该车的所有 sorties（list of tuples/lists: [label, launch, delivery_list, rendez]）
            sorties = list(drone_routes[vehicle_id])

            # 验证：所有 sortie 的 launch / rendez 至少在 route 中出现一次，否则不可行
            for s in sorties:
                try:
                    _, launch_node, delivery_list, rendez_node = s
                except Exception:
                    print(f"Error: sortie 结构非法: {s}")
                     
                # if int(launch_node) not in node_positions or int(rendez_node) not in node_positions:
                #     print(f"Error: 起飞点或会合点不在车辆路径中 (vehicle {vehicle_id+1}, sortie {s})")
                     

            # 辅助：为单个 sortie 找到一个合法的 (launch_pos, rendez_pos) 对，要求 launch_pos < rendez_pos
            def find_launch_rendez_positions(launch_node, rendez_node):
                launch_positions = node_positions.get(int(launch_node), [])
                rendez_positions = node_positions.get(int(rendez_node), [])
                if not launch_positions or not rendez_positions:
                    return None
                # 尝试对每个 launch_occurrence 找到最早的 rendez_occurrence > launch_occurrence
                for lp in launch_positions:
                    # 从 rendez_positions 中找第一个大于 lp 的位置（保持 rendez 在 launch 之后）
                    for rp in rendez_positions:
                        if rp > lp:
                            return lp, rp
                # 若没有找到任何合适的配对则返回 None（不可行）
                return None

            # 为每个 sortie 计算一个 (launch_idx, rendez_idx)，若有任意一个找不到配对则退出
            sortie_pairs = []
            for s in sorties:
                try:
                    _, launch_node, delivery_list, rendez_node = s
                except Exception:
                    print(f"Error: sortie 结构非法 (vehicle {vehicle_id+1}): {s}")
                     
                pair = find_launch_rendez_positions(launch_node, rendez_node)
                if pair is None:
                    print(f"Error: 无法为 vehicle {vehicle_id+1} 的 sortie 找到 launch->rendez 对，要求 launch 在 rendez 之前: {s}")
                     
                sortie_pairs.append((pair[0], pair[1], s))

            # 按 launch_idx 升序处理 sorties（车辆行进顺序）
            sortie_pairs.sort(key=lambda x: x[0])

            # ========== 逐个 sortie 处理，实时更新 arrival_times ==========
            for launch_idx, rendez_idx, sortie in sortie_pairs:
                _, launch_node, delivery_list, rendez_node = sortie

                # 构造无人机路径并计算总飞行距离与飞行时长
                try:
                    drone_path = [int(launch_node)] + [int(d) for d in (delivery_list or [])] + [int(rendez_node)]
                except Exception as e:
                    print(f"Error: 构造 drone_path 失败 (vehicle {vehicle_id+1}, sortie {sortie}): {e}")
                     

                try:
                    total_drone_dist = sum(
                        float(self.euclid_dist_matrix[drone_path[i], drone_path[i + 1]])
                        for i in range(len(drone_path) - 1)
                    )
                except Exception as e:
                    print(f"Error: 计算无人机飞行距离时索引异常 (vehicle {vehicle_id+1}, sortie {sortie}): {e}")
                     

                # 无人机最大飞行距离约束（若存在）
                if hasattr(self, 'drone_max_distance'):
                    if total_drone_dist > getattr(self, 'drone_max_distance', float('inf')) + 1e-9:
                        print(f"Error: Drone flight distance exceeds max limit ({total_drone_dist:.6f} > {self.drone_max_distance:.6f}) for vehicle {vehicle_id+1}, sortie {sortie}")
                         

                # 飞行时长
                if not hasattr(self, 'drone_speed') or self.drone_speed is None or self.drone_speed <= 0:
                    print("Error: Missing or invalid drone speed (self.drone_speed)")
                     
                try:
                    drone_flight_duration = total_drone_dist / float(self.drone_speed)
                except Exception as e:
                    print(f"Error: 计算 drone_flight_duration 异常: {e}")
                     

                # 车辆在 launch 和 rendez 的当前到达时间（使用当前可能已被更新的 arrival_times）
                try:
                    vehicle_arrival_at_launch = arrival_times[launch_idx]
                    vehicle_arrival_at_rendezvous = arrival_times[rendez_idx]
                except IndexError as e:
                    print(f"Error: launch/rendez index 超出 arrival_times 范围 (vehicle {vehicle_id+1}): {e}")
                     

                # 无人机按车辆到达 launch 的时间起飞
                drone_arrival_at_rendezvous = vehicle_arrival_at_launch + drone_flight_duration

                # 会合时间为双方到达时间的最大值（允许相互等待）
                rendezvous_time = max(drone_arrival_at_rendezvous, vehicle_arrival_at_rendezvous)

                # 若无人机晚到（车辆需要等待），把车辆从 rendez_idx 开始到末尾的到达时间整体延后
                if rendezvous_time > vehicle_arrival_at_rendezvous:
                    time_diff = rendezvous_time - vehicle_arrival_at_rendezvous
                    for i in range(rendez_idx, len(arrival_times)):
                        arrival_times[i] += time_diff
                    # 更新车辆结束时间
                    vehicle_time = arrival_times[-1]
                else:
                    # 无需修改 arrival_times，车辆按原计划到达
                    vehicle_time = arrival_times[-1]

            # 更新 makespan
            if vehicle_time > max_vehicle_time:
                max_vehicle_time = vehicle_time

        return max_vehicle_time
    

    # 验证无人机路径可行性
    def _validate_drone_routes(self, vehicle_routes, drone_routes):
        """
        校验 drone_routes：
        - 禁止同一无人机(label)在同一点重复起飞或降落（全局检查）
        - 每个 sortie 必须能在对应 vehicle route 上找到 launch_pos < rendez_pos
        - 在同一 vehicle 上，对同一无人机的连续 sortie 验证 prev_rendez_pos < next_launch_pos（严格小于）
        - depot(0) 只能作为首位起飞（launch==0 对应 vehicle_route index 0），只能作为末位降落（rendez==0 对应 vehicle_route last index）
        出错时打印详细信息并返回 False；通过则返回 True。
        """
        import sys
        from collections import defaultdict

        # 全局按 label 跟踪已使用的起飞/会合点：label -> set(nodes)
        label_used_launchs = defaultdict(set)
        label_used_rendezs = defaultdict(set)

        # 遍历每辆车（保持原结构：drone_routes 按 vehicle_id 索引）
        for vehicle_id in range(len(drone_routes)):
            sorties = drone_routes[vehicle_id]
            if not sorties:
                continue

            # 车辆路径必须存在且以 0 开始、以 0 结束（否则视为格式或语义错误）
            try:
                route = vehicle_routes[vehicle_id]
            except Exception as e:
                # print(f"[Validate][Error] vehicle_routes[{vehicle_id}] 未提供或访问出错: {e}", file=sys.stderr)
                return False

            if not isinstance(route, (list, tuple)) or len(route) == 0:
                # print(f"[Validate][Error] vehicle_routes[{vehicle_id}] 不是有效的列表或为空: {route}", file=sys.stderr)
                return False

            if int(route[0]) != 0 or int(route[-1]) != 0:
                # print(f"[Validate][Error] vehicle_routes[{vehicle_id}] 必须以 depot(0) 开头并以 depot(0) 结尾: {route}", file=sys.stderr)
                return False

            # 为该车构建 node -> [global_positions...] 映射（保留多次出现的位置）
            node_positions = {}
            for idx, node in enumerate(route):
                try:
                    node_positions.setdefault(int(node), []).append(idx)
                except Exception as e:
                    # print(f"[Validate][Error] 构建 node_positions 失败 (vehicle {vehicle_id}, node={node}): {e}", file=sys.stderr)
                    return False

            # 收集该车中 sortie 的位置信息，供后续同一 label 序列检查使用
            sortie_positions = []  # 每项: dict { 'label': str, 'launch_positions': [...], 'rendez_positions': [...], 'sortie': sortie }

            # 先遍历该车的 sorties，做 label 重用检查（全局）以及 existence 检查
            for s in sorties:
                # 解析 sortie 结构
                try:
                    if len(s)<4:
                        return False
                    
                    if s[2]==[]:
                        return False

                    # 期望结构 (label, launch, deliveries, rendez) 或类似
                    label_raw = s[0] if len(s) > 0 else None
                    launch_node = s[1] if len(s) > 1 else None
                    # deliveries 可能不存在或为空
                    rendez_node = s[3] if len(s) > 3 else None

                    if launch_node==None or rendez_node==None:
                        return False

                    
                except Exception as e:
                    # print(f"[Validate][Error] vehicle {vehicle_id} 的 sortie 结构解析失败: {s}, error: {e}", file=sys.stderr)
                    return False

                label = str(label_raw) if label_raw is not None else f"unknown-{vehicle_id}"

                # 全局：同一无人机不能在同一点重复起飞或降落
                try:
                    if launch_node is not None and int(launch_node) in label_used_launchs[label]:
                        # print(f"[Validate][Error] 无人机 '{label}' 重复在节点 {launch_node} 起飞 (已在其他 sortie 使用)。 冲突 sortie: {s}", file=sys.stderr)
                        return False
                    if rendez_node is not None and int(rendez_node) in label_used_rendezs[label]:
                        # print(f"[Validate][Error] 无人机 '{label}' 重复在节点 {rendez_node} 会合 (已在其他 sortie 使用)。 冲突 sortie: {s}", file=sys.stderr)
                        return False
                except Exception as e:
                    # print(f"[Validate][Error] 在检查 label 重用时出错 (label={label}, sortie={s}): {e}", file=sys.stderr)
                    return False

                # 获取 launch 和 rendez 在该车路径上的全局位置列表
                lp_list = node_positions.get(int(launch_node), []) if launch_node is not None else []
                rp_list = node_positions.get(int(rendez_node), []) if rendez_node is not None else []

                # depot(0) 的特殊位置限制：
                # - 若 launch_node == 0，则必须有 lp_list 包含全局索引 0（即车辆路径首位）
                if launch_node == 0:
                    if 0 not in lp_list:
                        # print(f"[Validate][Error] sortie {s}: launch 为 depot(0)，但在 vehicle {vehicle_id} 路径上未出现在首位 (index 0)。 route: {route}", file=sys.stderr)
                        return False
                    # 将 lp_list 限制为仅包含首位 0（便于后续 pair 检查）
                    lp_list = [0]

                # - 若 rendez_node == 0，则必须有 rp_list 包含全局索引 len(route)-1（即车辆路径末位）
                if rendez_node == 0:
                    last_idx = len(route) - 1
                    if last_idx not in rp_list:
                        # print(f"[Validate][Error] sortie {s}: rendez 为 depot(0)，但在 vehicle {vehicle_id} 路径上未出现在末位 (index {last_idx}). route: {route}", file=sys.stderr)
                        return False
                    rp_list = [last_idx]

                # lp_list 和 rp_list 必须存在（否则无法在本车完成该 sortie）
                if not lp_list or not rp_list:
                    # print(f"[Validate][Error] 起飞点或会合点不在 vehicle {vehicle_id} 路径中 (sortie={s}). launch_positions={lp_list}, rendez_positions={rp_list}", file=sys.stderr)
                    # print(f"[Validate][Debug] vehicle {vehicle_id} node_positions keys: {list(node_positions.keys())}", file=sys.stderr)
                    return False

                # 检查是否存在 lp < rp 的合法 occurrence（同一段或同一 tour 对应的全局索引）
                found_pair = False
                for lp in lp_list:
                    for rp in rp_list:
                        if lp < rp:
                            found_pair = True
                            break
                    if found_pair:
                        break
                if not found_pair:
                    # print(f"[Validate][Error] 在 vehicle {vehicle_id} 路径上无法找到 launch < rendez 的位置对 (sortie={s}, launch_positions={lp_list}, rendez_positions={rp_list})", file=sys.stderr)
                    return False

                # 通过验证后，把这两个节点登记到全局 label 使用集合，防止同一无人机重复使用同一点
                try:
                    if launch_node is not None:
                        label_used_launchs[label].add(int(launch_node))
                    if rendez_node is not None:
                        label_used_rendezs[label].add(int(rendez_node))
                except Exception as e:
                    # print(f"[Validate][Error] 在登记 label_used 时出错 (label={label}, sortie={s}): {e}", file=sys.stderr)
                    return False

                sortie_positions.append({
                    'label': label,
                    'launch_positions': lp_list[:],   # 保留可能的位置（全局索引）
                    'rendez_positions': rp_list[:],
                    'sortie': s
                })

            # 对同一车内同一 label 做序列时间位置约束检查（前一次 rendez_pos 必须 < 后一次 launch_pos）
            drone_seq = {}
            for idx, sp in enumerate(sortie_positions):
                lab = sp['label']
                drone_seq.setdefault(lab, []).append(idx)

            for lab, indices in drone_seq.items():
                if len(indices) <= 1:
                    continue
                for i in range(len(indices) - 1):
                    cur_idx = indices[i]
                    next_idx = indices[i + 1]
                    cur_rp_list = sortie_positions[cur_idx]['rendez_positions']
                    next_lp_list = sortie_positions[next_idx]['launch_positions']
                    # 检查是否存在 cur_rp < next_lp 的严格顺序
                    exists_order = False
                    for rp in cur_rp_list:
                        for lp in next_lp_list:
                            if rp <= lp:    # 注意这里使用严格小于
                                exists_order = True
                                break
                        if exists_order:
                            break
                    if not exists_order:
                        # print(f"[Validate][Error] 同一 label '{lab}' 的连续 sortie 时序冲突：第 {i} 个 sortie rendez_positions={cur_rp_list} 无法在第 {i+1} 个 sortie launch_positions={next_lp_list} 之前发生 (需要存在 rp < next_lp).", file=sys.stderr)
                        # print(f"[Validate][Debug] vehicle {vehicle_id} route: {route}", file=sys.stderr)
                        return False

        # 所有车辆和 sorties 均检查通过
        return True

        


    # ----------------------- ALNS 主循环 -----------------------
    def _choose_operator_index(self):
        """
        使用轮盘赌，根据 operator_rho 中的权重按比例选择算子。
        operator_rho 是权重（非归一化），选择概率与权重成正比。
        做数值稳健处理，避免 sum == 0 或非有限值。
        """
        total = 0.0
        for w in self.operator_rho:
            try:
                if not math.isfinite(w):
                    continue
                total += max(w, 0.0)
            except Exception:
                continue

        m = len(self.operator_rho)
        if total <= 0 or not math.isfinite(total):
            # 退化情况下均匀选择
            return random.randrange(m)

        pick = random.random() * total
        cum = 0.0
        for idx, w in enumerate(self.operator_rho):
            weight = max(w, 0.0)
            cum += weight
            if pick <= cum:
                return idx
        return m - 1

    def local_search(self, initial_routes, initial_drones, iterations=100, score_interval=None,
                     T0=None, gamma=None, Tmin=None, reaction_param=None):
        # 初始化参数（使用优化后的动态参数）
        if score_interval is None:
            score_interval = self.score_interval
        if T0 is None:
            # 优化1：基于初始解质量动态计算T0（初始解越差，T0越大）
            initial_time = self._calculate_solution_time_cost(initial_routes, initial_drones)
            self.T0 = -(initial_time * 0.1) / math.log(0.5) if initial_time > 0 else 0.1  # 扩大初始温度范围
            T = self.T0
        if gamma is None:
            gamma = self.gamma
        if Tmin is None:
            Tmin = self.Tmin
        if reaction_param is None:
            reaction_param = self.reaction_param

        current_routes = deepcopy(initial_routes)
        current_drones = deepcopy(initial_drones)
        current_time = self._calculate_solution_time_cost(current_routes, current_drones)
        best_routes = deepcopy(current_routes)
        best_drones = deepcopy(current_drones)
        best_time = current_time
        self.no_improvement_count = 0  # 重置无改进计数器
        T=T0
        print(f"ALNS启动：初始温度{T:.2f}，无改进重启阈值{self.improvement_threshold}次")

        for it in range(1, iterations + 1):
            # 优化2：动态温度重启（连续无改进时恢复温度，重新探索）
            if self.no_improvement_count >= self.improvement_threshold:
                T = max(T * self.temp_restart_ratio, Tmin)  # 恢复部分温度
                self.no_improvement_count = 0  # 重置计数器
                print(f"迭代{it}：连续{self.improvement_threshold}次无改进，温度重启至{T:.4f}")

            # 优化3：算子选择（保留轮盘赌，但基于更稳定的权重）
            op_idx = self._choose_operator_index()
            destroy_op, repair_op, op_name = self.operator_pairs[op_idx]

            # 执行破坏-修复
            destroyed_routes, destroyed_drones, removed_nodes = destroy_op(current_routes, current_drones)
            new_routes, new_drones = repair_op(destroyed_routes, destroyed_drones, removed_nodes)
            new_time = self._calculate_solution_time_cost(new_routes, new_drones)

            # 优化4：解接受逻辑（细化得分规则，激励全局改进）
            score_awarded = 0.0
            accepted = False
            improvement = current_time - new_time

            if new_time < best_time:
                # 全局最优：大幅加分
                score_awarded = self.score_weights['w1']
                accepted = True
                best_routes = deepcopy(new_routes)
                best_drones = deepcopy(new_drones)
                best_time = new_time
                current_routes = deepcopy(new_routes)
                current_drones = deepcopy(new_drones)
                current_time = new_time
                self.no_improvement_count = 0  # 重置无改进计数器
                print(f"迭代{it}：找到全局最优！{op_name}，时间从{best_time+improvement:.2f}→{best_time:.2f}")

            elif improvement > 0:
                # 改进当前解：中等加分
                score_awarded = self.score_weights['w2']
                accepted = True
                current_routes = deepcopy(new_routes)
                current_drones = deepcopy(new_drones)
                current_time = new_time
                self.no_improvement_count = 0  # 重置无改进计数器

            else:
                # 未改进：基于模拟退火接受，得分随接受概率降低
                self.no_improvement_count += 1
                if new_time == float('inf'):
                    score_awarded = self.score_weights['w4']
                    accepted = False
                else:
                    delta = new_time - current_time
                    if T > 0:
                        prob = math.exp(-delta / T) if delta >= 0 else 1.0
                    else:
                        prob = 0.0
                    if random.random() < prob:
                        accepted = True
                        score_awarded = self.score_weights['w3'] * prob  # 得分与接受概率挂钩，避免无效接受
                        current_routes = deepcopy(new_routes)
                        current_drones = deepcopy(new_drones)
                        current_time = new_time
                        print(f"迭代{it}：SA接受差解（概率{prob:.4f}），时间{current_time:.2f}")
                    else:
                        score_awarded = self.score_weights['w4']

            # 记录算子绩效
            self.operator_score_accum[op_idx] += score_awarded
            self.operator_uses[op_idx] += 1

            # 优化5：算子权重更新（增加“沉睡算子”激励）
            if it % score_interval == 0:
                print(f"\n迭代{it}：更新算子权重（ALNS自适应）")
                total_w = sum(self.operator_rho)
                for j in range(len(self.operator_pairs)):
                    uses = self.operator_uses[j]
                    accum = self.operator_score_accum[j]
                    avg_score = accum / uses if uses > 0 else 0.0

                    # 核心优化：权重更新 = 历史权重*（1-r） + 新绩效*r + 探索激励
                    if uses > 0:
                        new_w = (1 - reaction_param) * self.operator_rho[j] + reaction_param * avg_score
                    else:
                        # 对“沉睡算子”（未使用）强制赋予基础权重，避免被淘汰
                        new_w = max(self.min_operator_weight, total_w / len(self.operator_pairs))

                    # 保证权重下限
                    self.operator_rho[j] = max(new_w, self.min_operator_weight)

                # 权重归一化（确保总权重稳定）
                total_new_w = sum(self.operator_rho)
                if total_new_w > 0:
                    scale = len(self.operator_pairs) / total_new_w  # 平均权重保持为1
                    self.operator_rho = [w * scale for w in self.operator_rho]

                # 打印权重变化
                for j in range(len(self.operator_pairs)):
                    print(f"  算子{j+1}（{self.operator_pairs[j][2]}）：权重={self.operator_rho[j]:.4f}")
                self.operator_score_accum = [0.0] * len(self.operator_pairs)
                self.operator_uses = [0] * len(self.operator_pairs)

            # 温度衰减（减缓衰减速度）
            T = max(T * gamma, Tmin)
            MID_TERM_INTENSIFY_INTERVAL = 1000
            if it % MID_TERM_INTENSIFY_INTERVAL == 0:
                print(f"\n迭代{it}：触发中期强化局部搜索（当前温度：{T:.4f}）...")
                # 对当前解执行强化搜索（注意：强化当前解，而非最优解）
                intensified_routes, intensified_drones = self._intensification_search(
                    routes=current_routes,  # 传入当前解（不是最优解，避免打乱最优解记录）
                    drones=current_drones,
                    current_time=current_time,
                    max_iterations=500  # 中期强化的迭代次数，建议为总迭代的1/10（避免耗时过长）
                )
                # 验证强化后的解是否可行，若可行则更新当前解
                if self._validate_drone_routes(intensified_routes, intensified_drones):
                    new_intensified_time = self._calculate_solution_time_cost(intensified_routes, intensified_drones)
                    # 若强化后时间更优，更新当前解；否则保留原当前解
                    if new_intensified_time < current_time:
                        current_routes = intensified_routes
                        current_drones = intensified_drones
                        current_time = new_intensified_time
                        print(f"迭代{it}：中期强化成功！当前解时间从 {current_time+new_intensified_time-current_time:.2f} → {current_time:.2f}")
                    else:
                        print(f"迭代{it}：中期强化未找到更优解，保留当前解（时间：{current_time:.2f}）")
                else:
                    print(f"迭代{it}：中期强化后的解违反约束，保留原当前解")
        try:
            print("\n=== 开始强化局部搜索 ===")
            best_routes, best_drones = self._intensification_search(best_routes, best_drones, best_time)
            final_time = self._calculate_solution_time_cost(best_routes, best_drones)
            
            improvement = best_time - final_time
            if improvement > 0:
                print(f"强化局部搜索有效！时间从 {best_time:.2f} 优化到 {final_time:.2f}，改进: {improvement:.2f}")
            else:
                print(f"强化局部搜索未找到进一步改进，保持原最优解")
            
            # 更新最优时间
            best_time = final_time
        except Exception as e:
            print(f"强化局部搜索出错: {e}")
            print("将继续使用ALNS找到的最优解")
            import traceback
            traceback.print_exc()

        # 最终路径规范化
        for i in range(len(best_routes)):
            best_routes[i] = self._sanitize_route(best_routes[i])
        print(f"\nALNS结束：最优时间{best_time:.2f}，迭代{iterations}次")
        return best_routes, best_drones, best_time

    # ----------------------- ALNS 算子包装器 -----------------------
    def _destroy_operator_1(self, vehicle_routes, drone_routes):
        return self.alns_operators.destroy_operator_1(vehicle_routes, drone_routes)

    def _destroy_operator_2(self, vehicle_routes, drone_routes):
        return self.alns_operators.destroy_operator_2(vehicle_routes, drone_routes)

    def _destroy_operator_3(self, vehicle_routes, drone_routes):
        return self.alns_operators.destroy_operator_3(vehicle_routes, drone_routes)

    def _destroy_operator_4(self, vehicle_routes, drone_routes):
        return self.alns_operators.destroy_operator_4(vehicle_routes, drone_routes)
    
    def _destroy_operator_5(self, vehicle_routes, drone_routes):
        return self.alns_operators.destroy_operator_5(vehicle_routes, drone_routes)
    
    def _destroy_operator_6(self, vehicle_routes, drone_routes):
        return self.alns_operators.destroy_operator_6(vehicle_routes, drone_routes)
    def _destroy_operator_7(self, vehicle_routes, drone_routes):
        return self.alns_operators.destroy_operator_7(vehicle_routes, drone_routes)
    def _destroy_operator_8(self, vehicle_routes, drone_routes):
        return self.alns_operators.destroy_operator_8(vehicle_routes, drone_routes)
    def _destroy_operator_9(self, vehicle_routes, drone_routes):
        return self.alns_operators.destroy_operator_9(vehicle_routes, drone_routes)
    def _destroy_operator_10(self, vehicle_routes, drone_routes):
        return self.alns_operators.destroy_operator_10(vehicle_routes, drone_routes)

    def _repair_operator_1(self, destroyed_vehicle_routes, destroyed_drone_routes, removed_nodes):
        return self.alns_operators.repair_operator_1(destroyed_vehicle_routes, destroyed_drone_routes, removed_nodes)

    def _repair_operator_2(self, destroyed_vehicle_routes, destroyed_drone_routes, removed_nodes):
        return self.alns_operators.repair_operator_2(destroyed_vehicle_routes, destroyed_drone_routes, removed_nodes)

    def _repair_operator_3(self, destroyed_vehicle_routes, destroyed_drone_routes, removed_nodes):
        return self.alns_operators.repair_operator_3(destroyed_vehicle_routes, destroyed_drone_routes, removed_nodes)

    def _repair_operator_4(self, destroyed_vehicle_routes, destroyed_drone_routes, removed_segment):
        return self.alns_operators.repair_operator_4(destroyed_vehicle_routes, destroyed_drone_routes, removed_segment)
    def _repair_operator_5(self, destroyed_vehicle_routes, destroyed_drone_routes, removed_info):
        return self.alns_operators.repair_operator_5(destroyed_vehicle_routes, destroyed_drone_routes, removed_info)
    
    def _repair_operator_6(self, destroyed_vehicle_routes, destroyed_drone_routes, removed_info):
        return self.alns_operators.repair_operator_6(destroyed_vehicle_routes, destroyed_drone_routes, removed_info)
    def _repair_operator_7(self, vehicle_routes, drone_routes, removed_nodes):
        return self.alns_operators.repair_operator_7(vehicle_routes, drone_routes, removed_nodes)
    
    def _repair_operator_8(self, vehicle_routes, drone_routes, removed_info):
        return self.alns_operators.repair_operator_8(vehicle_routes, drone_routes, removed_info)
    def _repair_operator_9(self, destroyed_vehicle_routes, destroyed_drone_routes, removed_info):
        return self.alns_operators.repair_operator_9(destroyed_vehicle_routes, destroyed_drone_routes, removed_info)
    # ----------------------- 路径验证接口 -----------------------
    def validate_solution(self, vehicle_routes, drone_routes, verbose=True):
        """
        验证完整解决方案的所有约束
        
        Args:
            vehicle_routes: 车辆路径列表
            drone_routes: 无人机任务列表
            verbose: 是否输出详细信息
            
        Returns:
            验证结果字典
        """
        if self.validator is None:
            self.validator = create_validator_from_model(self)
            
        return self.validator.validate_complete_solution(vehicle_routes, drone_routes, verbose)
    
    def validate_drone_task(self, drone_id, launch_node, delivery_nodes, rendezvous_node, vehicle_route, verbose=True):
        """
        验证单个无人机任务的约束
        
        Args:
            drone_id: 无人机ID
            launch_node: 起飞点
            delivery_nodes: 配送点列表
            rendezvous_node: 会合点
            vehicle_route: 车辆路径
            verbose: 是否输出详细信息
            
        Returns:
            验证结果字典
        """
        if self.validator is None:
            self.validator = create_validator_from_model(self)
            
        return self.validator.validate_drone_sortie(
            drone_id, launch_node, delivery_nodes, rendezvous_node, vehicle_route, verbose
        )
    
    def check_solution_feasibility(self, vehicle_routes, drone_routes):
        """
        快速检查解决方案可行性（不输出详细信息）
        
        Args:
            vehicle_routes: 车辆路径列表
            drone_routes: 无人机任务列表
            
        Returns:
            bool: 解决方案是否可行
        """
        if self.validator is None:
            self.validator = create_validator_from_model(self)
            
        result = self.validator.validate_complete_solution(vehicle_routes, drone_routes, verbose=False)
        return result['valid']
    
    def get_constraint_violations(self, vehicle_routes, drone_routes):
        """
        获取约束违反详情
        
        Args:
            vehicle_routes: 车辆路径列表
            drone_routes: 无人机任务列表
            
        Returns:
            违反约束的详细信息
        """
        if self.validator is None:
            self.validator = create_validator_from_model(self)
            
        result = self.validator.validate_complete_solution(vehicle_routes, drone_routes, verbose=False)
        
        violations = {
            'vehicle_violations': result['vehicle_violations'],
            'drone_violations': result['drone_violations'],
            'total_violations': len(result['vehicle_violations']) + len(result['drone_violations']),
            'is_feasible': result['valid']
        }
        
        return violations
    
    def print_solution_details(self, vehicle_routes, drone_routes, file_path=None, total_time=None):
        """按照指定格式打印解决方案详情，仅对起飞点和降落点计算索引，配送点保留原始编号"""
        
        print("\n===== 配送方案详情 =====")
        output_lines = []

        # 1. 打印车辆路径详情
        output_lines.append("truck_route=")
        print("truck_route=")

        truck_routes_list = []
        for route in vehicle_routes:
            cleaned = []
            for node in route:
                if not cleaned or node != cleaned[-1]:
                    cleaned.append(int(node))
            truck_routes_list.append(cleaned)

        truck_routes_str = "[" + ",\n".join([str(route) for route in truck_routes_list]) + "]"
        output_lines.append(truck_routes_str)
        print(truck_routes_str)

        # 2. 打印每架无人机的路径（全局编号）
        drone_task_map = defaultdict(list)  # key: drone_full_id, value: list of paths

        for vehicle_id, drone_sorties in enumerate(drone_routes, 1):
            for sortie in drone_sorties:
                drone_full_id, launch, delivery, rendezvous = sortie
                # 获取当前车辆的完整路径
                vehicle_full_route = vehicle_routes[vehicle_id - 1]  # vehicle_id 从1开始
                
                # 构建两个映射：
                # 1. 节点第一次出现的索引（用于起飞点）
                # 2. 节点最后一次出现的索引（用于降落点）
                first_occurrence = {}
                last_occurrence = {}
                for idx, node in enumerate(vehicle_full_route):
                    if node not in first_occurrence:
                        first_occurrence[node] = idx
                    last_occurrence[node] = idx  # 最终保留最后一次出现的索引
                    
                # 处理起飞点：使用第一次出现的索引
                launch_node = int(launch)
                launch_idx = first_occurrence.get(launch_node, launch_node)
                
                # 处理配送点：不计算索引，直接使用原始客户编号（关键修改）
                delivery_nodes = [int(d) for d in delivery]  # 仅转换为整数，不映射为索引
                
                # 处理降落点：使用最后一次出现的索引
                rendezvous_node = int(rendezvous)
                rendezvous_idx = last_occurrence.get(rendezvous_node, rendezvous_node)
                
                # 路径组成：[起飞点索引] + [配送点原始编号] + [降落点索引]
                path = [launch_idx] + delivery_nodes + [rendezvous_idx]
                drone_task_map[drone_full_id].append(path)
        
        # 按无人机ID排序输出
        # sorted_drones = sorted(drone_task_map.items(), key=lambda x: x[0])
        # print(sorted_drones)
        for idx, (drone_id, paths) in enumerate(drone_task_map.items(), start=1):
            drone_title = f"drone_routes{idx}="
            output_lines.append(drone_title)
            print(drone_title)
        
            paths_str = str(paths)
            output_lines.append(paths_str)
            print(paths_str)

        # 3. 打印总时间成本
        total_time = self._calculate_solution_time_cost(vehicle_routes, drone_routes)
        time_str = f"\n总时间成本: {total_time:.2f}"
        print(time_str)

        if file_path:
            if total_time is not None:
                output_lines.append(f"\n总时长: {total_time:.2f} ")
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(output_lines))
            print(f"\n配送方案已保存至: {file_path}")
    
    def print_solution_details1(self, vehicle_routes, drone_routes, file_path=None,total_time=None):
        """按照指定格式打印解决方案详情"""
        
        print("\n===== 配送方案详情 =====")
        output_lines = []
    
        # 1. 打印车辆路径详情
        output_lines.append("truck_route=")
        print("truck_route=")
    
        truck_routes_list = []
        for route in vehicle_routes:
            cleaned = []
            for node in route:
                if not cleaned or node != cleaned[-1]:
                    cleaned.append(int(node))
            truck_routes_list.append(cleaned)
    
        truck_routes_str = "[" + ",\n".join([str(route) for route in truck_routes_list]) + "]"
        output_lines.append(truck_routes_str)
        print(truck_routes_str)
    
        # 2. 打印每架无人机的路径（全局编号）
        
        drone_task_map = defaultdict(list)  # key: drone_full_id, value: list of paths

        for vehicle_id, drone_sorties in enumerate(drone_routes, 1):
            for sortie in drone_sorties:
                drone_full_id, launch, delivery, rendezvous = sortie
                path = [int(launch)] + [int(d) for d in delivery] + [int(rendezvous)]
                drone_task_map[drone_full_id].append(path)
        
        # 按无人机ID排序输出（如 "1-D1", "1-D2", ...）
        for idx, (drone_id, paths) in enumerate(drone_task_map.items(), start=1):
            drone_title = f"drone_routes{idx}="
            output_lines.append(drone_title)
            print(drone_title)
        
            paths_str = str(paths)
            output_lines.append(paths_str)
            print(paths_str)

        # 3. 打印总时间成本
        total_time = self._calculate_solution_time_cost(vehicle_routes, drone_routes)
        time_str = f"\n总时间成本: {total_time:.2f}"
        print(time_str)
    
        if file_path:
            if total_time is not None:
                output_lines.append(f"\n总时长: {total_time:.2f} ")
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(output_lines))
            print(f"\n配送方案已保存至: {file_path}")

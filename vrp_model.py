"""
vrp模型模块 具体实现ALNS搜索 -改进版
"""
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
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

LOCAL_SEARCH_THREAD = 16

class Vrp:
    def __init__(self,
                 num_customers=99,
                 num_vehicles=4,
                 num_drones_per_vehicle=2,
                 vehicle_speed=50.0,
                 drone_speed=80.0,
                 map_size=100,
                 drone_weight=1.5,
                 drone_payload_capacity=10,
                 drone_max_distance=50.0,
                 vehicle_max_distance=300.0,
                 depot_coords=None,
                 customer_coords=None,
                 customer_demands=None,
                 seed=None):
        
        # ----------------------- 基本参数设置 -----------------------
        self.num_customers = num_customers
        self.num_vehicles = num_vehicles
        self.num_drones_per_vehicle = num_drones_per_vehicle
        self.vehicle_speed = vehicle_speed
        self.drone_speed = drone_speed
        self.drone_payload_capacity = drone_payload_capacity
        self.drone_max_distance = drone_max_distance
        self.vehicle_max_distance = vehicle_max_distance

        # ----------------------- 坐标生成与处理 -----------------------
        # 如果提供了仓库坐标，则使用提供的坐标；否则，在地图范围内随机生成
        if depot_coords is not None:
            self.depot_coords = np.array(depot_coords).reshape(1, 2)
        else:
            self.depot_coords = np.random.rand(1, 2) * map_size
        # 处理客户坐标：如果提供了客户坐标，则使用它们，并据此更新客户数量
        # 否则，根据num_customers在地图范围内随机生成客户坐标
        if customer_coords is not None:
            self.customer_coords = np.array(customer_coords)
            if len(self.customer_coords) != num_customers:
                self.num_customers = len(self.customer_coords)
        else:
            self.customer_coords = np.random.rand(self.num_customers, 2) * map_size
        # 将仓库和所有客户坐标合并为一个数组，索引0为仓库
        self.all_coords = np.vstack([self.depot_coords, self.customer_coords])

        # ----------------------- 客户需求处理 -----------------------
        # 如果提供了客户需求列表，则使用它；否则，为每个客户生成默认需求（例如1单位）
        # 在最终的需求列表中，仓库的需求为0，因此列表以0开头
        if customer_demands is not None:
            if len(customer_demands) != num_customers:
                self.customer_demands = [0] + [1] * self.num_customers
            else:
                self.customer_demands = [0] + customer_demands
        else:
            self.customer_demands = [0] + [1] * self.num_customers

        # ----------------------- 距离矩阵计算 -----------------------
        # 计算所有节点（仓库+客户）之间的欧几里得距离矩阵，用于无人机路径规划
        self.euclid_dist_matrix = squareform(pdist(self.all_coords, 'euclidean'))
        
        # 计算所有节点之间的曼哈顿距离矩阵，用于车辆路径规划
        n = self.all_coords.shape[0]
        self.veh_dist_matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                xi, yi = self.all_coords[i]
                xj, yj = self.all_coords[j]
                self.veh_dist_matrix[i, j] = abs(xi - xj) + abs(yi - yj)

        # ----------------------- ALNS算法算子与参数配置 -----------------------
        # 定义ALNS算法中使用的破坏-修复算子对及其描述
        self.operator_pairs = [
            (self._destroy_operator_1, self._repair_operator_1, "d1-r1: 随机移除并随机插入单个服务点"),
            (self._destroy_operator_2, self._repair_operator_2, "d2-r2: 随机移除并交换插入两个服务点"),
            (self._destroy_operator_3, self._repair_operator_3, "d3-r3: 替换无人机起降点"),
            (self._destroy_operator_4, self._repair_operator_4, "d4-r4: 翻转车辆路径片段"),
            (self._destroy_operator_5, self._repair_operator_5, "d5-r5: 生成新的无人机任务"),
            (self._destroy_operator_6, self._repair_operator_6, "d6-r6: 移除随机无人机任务"),
            (self._destroy_operator_7, self._repair_operator_7, "d7-r7: 随机移除车辆路径片段"),
            (self._destroy_operator_8, self._repair_operator_8, "d8-r8: 统一无人机起降点"),
            (self._destroy_operator_9, self._repair_operator_9, "d9-r9: 车辆客户重分配+Regret-2插入"),
            (self._destroy_operator_10, self._repair_operator_9, "d10-r9: 无人机起降点重规划+Regret-2插入")
        ]
        self.validator = None
        
        # 初始化ALNS算子权重、得分累积器和使用计数器
        m = len(self.operator_pairs)
        initial_rho = [1.0] * m
        self.operator_rho = initial_rho[:]
        self.operator_score_accum = [0.0] * m
        self.operator_uses = [0] * m
        
        # 设置ALNS评分规则的权重
        self.score_weights = {'w1': 20, 'w2': 10, 'w3': 10, 'w4': 10}
        self.reaction_param = 0.3      # 反应因子，用于动态调整算子权重
        self.score_interval = 1000     # 每隔多少次迭代计算一次算子得分
        self.min_operator_weight = 1e-4 # 算子权重的最小值
        self.T0 = None                 # 初始温度（由其他方法设置）
        self.Tmin = 0.2                # 模拟退火的最低温度
        self.gamma = 0.9995            # 温度衰减系数
        self.no_improvement_count = 0  # 未改进次数计数器
        self.improvement_threshold = 10000 # 触发重启的无改进阈值
        self.temp_restart_ratio = 0.6  # 重启时温度恢复到初始温度的比例
        self.alns_operators = ALNSOperators(self)

        # ----------------------- x轴分区策略参数 -----------------------
        # 是否启用基于x轴坐标的分区策略，将区域划分为近区（车辆服务）和远区（无人机服务）
        self.x_based_partition = False  
        # 近区所占x轴总范围的比例（0-1之间），数值越大，车辆服务的范围越广
        self.near_zone_ratio = 0.98    
        
        # 计算客户点的x轴坐标范围
        if self.num_customers > 0:
            self.x_min = np.min(self.customer_coords[:, 0])
            self.x_max = np.max(self.customer_coords[:, 0])
        else:
            self.x_min = 0.0
            self.x_max = 100.0
        
        # 根据比例计算近区的x轴边界，车辆服务的客户x坐标不应超过此值
        self.near_zone_x_max = self.x_min + (self.x_max - self.x_min) * self.near_zone_ratio


    # ----------------------- 工具函数 -----------------------
    def _nearest_neighbor(self, nodes_to_visit, start_node=0, dist_type='veh', is_drone_path=False):
        """
        最近邻启发式算法：根据指定距离矩阵生成路径
        """
        # 如果没有需要访问的节点
        if not nodes_to_visit:
            # 对于无人机路径，即使起点是仓库也不要添加额外的仓库终点
            if is_drone_path:
                return [int(start_node)]
            # 车辆路径且起点是仓库，则返回[仓库, 仓库]；否则返回[起点]
            return [start_node, start_node] if start_node == 0 else [start_node]

        # 根据距离类型选择距离矩阵
        if dist_type == 'euclid':
            dist_mat = self.euclid_dist_matrix
        else:
            dist_mat = self.veh_dist_matrix
        # 初始化未访问节点集合和路径
        unvisited = set(int(n) for n in nodes_to_visit)
        path = [int(start_node)]
        current_node = int(start_node)
        # 如果起始节点在未访问列表中，则移除它
        if current_node in unvisited:
            unvisited.remove(current_node)
        # 循环访问所有未访问节点
        while unvisited:
            # 找到距离当前节点最近的未访问节点
            nearest_node = min(unvisited, key=lambda node: dist_mat[current_node, node])
            # 将最近节点从未访问集合中移除
            unvisited.remove(nearest_node)
            # 将最近节点添加到路径中
            path.append(int(nearest_node))
            # 更新当前节点
            current_node = nearest_node
        # 只有在非无人机路径且起点是仓库的情况下，才添加仓库作为终点
        if start_node == 0 and not is_drone_path:
            path.append(0)
        return path
    
    
    
    
    def _calculate_vehicle_arrival_times(self, route):
        """
        计算车辆按给定路径的每个节点到达时间（基于曼哈顿距离）
        """
        # 初始化到达时间列表，起点时间为0
        arrival_times = [0.0]
        current_time = 0.0
        # 遍历路径中的每一段
        for i in range(len(route) - 1):
            # 获取起始节点和目标节点
            from_node = int(route[i])
            to_node = int(route[i+1])
            # 计算两点间的曼哈顿距离
            distance = self.veh_dist_matrix[from_node, to_node]
            # 根据车辆速度计算行驶时间并累加到当前时间
            current_time += distance / self.vehicle_speed
            # 将到达时间添加到列表中
            arrival_times.append(current_time)
        return arrival_times
    
    def _reclaim_missing_customers(self, veh_routes, drn_routes):
        """
        1. 先用 Regret-2 插回；
        2. 若仍有漏，直接为每个遗漏顾客新建一个单点无人机任务（launch=rendez=0）；
        返回 (new_veh_routes, new_drn_routes)
        """
        all_cust = set(range(1, self.num_customers + 1))
        served = set()
        for r in veh_routes:
            served.update(r)
        for v_sorties in drn_routes:
            for _, _, dels, _ in v_sorties:
                served.update(dels)
        missing = list(all_cust - served)
        if not missing:
            return veh_routes, drn_routes
        # 第一步：Regret-2 正常插
        new_v, new_d = self.alns_operators.repair_operator_9(
            deepcopy(veh_routes), deepcopy(drn_routes), missing)
        # 第二步：再检查一次，若还有漏，终极兜底
        served2 = set()
        for r in new_v:
            served2.update(r)
        for v_sorties in new_d:
            for _, _, dels, _ in v_sorties:
                served2.update(dels)
        still_missing = list(all_cust - served2)
        # ---------- 终极兜底：每人一架“单点任务” ----------
        for cust in still_missing:
            # 随机选一辆车（0 号车兜底）
            v_idx = 0
            drone_id = f"R-{cust}"
            # 新建单点任务：launch=rendez=0，仅服务该顾客
            new_d[v_idx].append((drone_id, 0, [cust], 0))
            print(f"[终极兜底] 顾客 {cust} 被新建单点任务 {drone_id}")

        return new_v, new_d
    
    def _sanitize_route(self, route):
        """
        规范化车辆路径：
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
    # ----------------------- 生成初解与任务分配 -----------------------
    def generate_solution_kmeans(self, output_file=None):
        """
        生成初始解（包含车辆路径和无人机任务） 使用kmeans聚类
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

    
    def generate_solution(self, output_file=None):
        """
        生成初始解，基于x轴分区分配客户
        
        该函数的主要作用是生成车辆路径和无人机任务的初始解。采用x轴分区策略，
        将客户分为近区（由卡车服务）和远区（无人机服务）两部分，然后为每辆车
        生成路径和相应的无人机任务。
        """
        # 初始化路径验证器
        if self.validator is None:
            self.validator = create_validator_from_model(self)
        # 第一段：车辆簇划分（修改为x轴分区+近区聚类）
        customers = [i for i in range(1, self.num_customers + 1)]
        # 1. 按x轴分区：拆分近区（卡车）和远区（无人机）客户
        near_zone_customers = []
        far_zone_customers = []
        for cust_id in customers:
            cust_idx = cust_id - 1
            cust_x = self.customer_coords[cust_idx, 0]
            if cust_x <= self.near_zone_x_max:
                near_zone_customers.append(cust_id)
            else:
                far_zone_customers.append(cust_id)
    
        # 2. 仅对近区客户做KMeans聚类（卡车不服务远区）
        if len(near_zone_customers) == 0:
            # 无近区客户，卡车路径为空
            vehicle_clusters = [[0] for _ in range(self.num_vehicles)]
        else:
            if self.num_vehicles > 1:
                # 近区客户二维KMeans（x+y，避免卡车跨区）
                near_zone_coords = self.customer_coords[np.array(near_zone_customers) - 1]
                kmeans_vehicles = KMeans(n_clusters=self.num_vehicles, random_state=42, n_init=10).fit(near_zone_coords)
                vehicle_clusters = [
                    [near_zone_customers[j] for j in np.where(kmeans_vehicles.labels_ == i)[0]] 
                    for i in range(self.num_vehicles)
                ]
            else:
                # 单辆车：直接分配所有近区客户
                vehicle_clusters = [near_zone_customers]
        
        
        # 初始化最终路径和无人机任务列表
        final_vehicle_routes = []
        final_drone_routes = []
        
        # 为每辆车生成路径和无人机任务
        for vehicle_id in range(self.num_vehicles):
            # 卡车仅处理近区客户
            custs = list(vehicle_clusters[vehicle_id])
            
            # 如果没有客户，直接添加空路径
            if not custs:
                final_vehicle_routes.append([0, 0])
                final_drone_routes.append([])
                continue
            # 生成卡车参考路径
            vehicle_ref_route = self._nearest_neighbor(custs, start_node=0, dist_type='veh')
            # 第三段：无人机簇划分（新增：加入远区客户）
            # 无人机服务：近区未被卡车服务的客户 + 全部远区客户
            drone_custs = list(set(near_zone_customers) - set(vehicle_ref_route[1:-1])) + far_zone_customers
            # 校验远区客户是否已纳入无人机任务池
            missing_far = set(far_zone_customers) - set(drone_custs)
            if missing_far:
                # 确保所有远区客户被包含
                drone_custs.extend(missing_far)
            # 如果没有无人机客户，直接添加车辆路径
            if not drone_custs:
                final_vehicle_routes.append(vehicle_ref_route)
                final_drone_routes.append([])
                continue
            # 无人机子簇划分
            drone_subclusters = self._create_drone_subclusters(drone_custs, self.num_drones_per_vehicle)
            # 第四段：生成无人机任务（修改：优先从卡车最远端节点起飞）
            drone_sorties = []
            next_drone_idx = 0
            # 为每个子簇生成无人机任务
            for sub_idx, subcluster in enumerate(drone_subclusters):
                if not subcluster:
                    continue
                # 无人机ID
                assigned_drone_idx = next_drone_idx
                drone_full_id = f"{vehicle_id+1}-D{assigned_drone_idx+1}"
                # 选择卡车路径中x轴最大的节点作为起飞点（近区边界）
                non_depot_nodes = [node for node in vehicle_ref_route if node != 0]
                if non_depot_nodes:
                    # 按x轴降序排序，取最远端节点
                    non_depot_nodes.sort(
                        key=lambda n: self.customer_coords[int(n)-1, 0] if int(n) != 0 else -float('inf'),
                        reverse=True
                    )
                    launch_node = non_depot_nodes[0]
                else:
                    launch_node = 0
                
                # 生成可行无人机任务
                available_customers = list(set(subcluster) - {launch_node})
                valid_sortie = self._create_feasible_sortie(launch_node, available_customers, vehicle_ref_route, drone_full_id)
                if valid_sortie:
                    l, d, r = valid_sortie
                    drone_sorties.append((drone_full_id, l, d, r))
                next_drone_idx = (next_drone_idx + 1) % max(1, self.num_drones_per_vehicle)
            # 第五段：最终车辆路径
            truck_must_serve = set(custs) - set([d for s in drone_sorties for d in s[2]])
            final_route = [node for node in vehicle_ref_route if node == 0 or node in truck_must_serve]
            # 第六段：验证
            validated_sorties, dropped = self._validate_drone_sorties(drone_sorties, final_route)
            if dropped:
                # 把丢掉的顾客用 Regret-2 插回当前车辆-无人机体系
                final_vehicle_routes, final_drone_routes = self.alns_operators.repair_operator_9(
            deepcopy(final_vehicle_routes), deepcopy(final_drone_routes), dropped)
            final_vehicle_routes.append(final_route)
            final_drone_routes.append(validated_sorties)
        # 计算总时间并返回
        total_time = self._calculate_solution_time_cost(final_vehicle_routes, final_drone_routes)
        self.print_solution_details(final_vehicle_routes, final_drone_routes, output_file)
        return final_vehicle_routes, final_drone_routes, total_time

    def _create_drone_subclusters(self, customers, u):
        """
        无人机子簇划分
        """
        # 如果没有客户或无人机数量为0，返回空列表
        if not customers or u == 0:
            return []
        # 计算子簇数量
        beta = 5
        k2 = max(1, len(customers) // (u * beta))
        # 如果子簇数量为1或客户数量小于等于子簇数量，直接返回所有客户作为一个簇
        if k2 == 1 or len(customers) <= k2:
            return [customers]
        # 使用KMeans算法对客户进行聚类
        coords = self.customer_coords[np.array(customers) - 1]
        kmeans_drones = KMeans(n_clusters=k2, random_state=42, n_init=10).fit(coords)
        drone_clusters_labels = kmeans_drones.labels_
        drone_subclusters = [[] for _ in range(k2)]
        # 根据聚类结果将客户分配到不同的子簇
        for j, label in enumerate(drone_clusters_labels):
            drone_subclusters[label].append(customers[j])
            
        # 返回非空的子簇列表
        return [cluster for cluster in drone_subclusters if cluster]

    
    def _create_feasible_sortie(self, launch_node, available_customers, vehicle_ref_route, drone_id):
        """
        创建可行的无人机任务
        该函数的主要作用是为指定的无人机创建一个可行的任务，包括选择合适的客户、
        生成配送路径和选择会合点。任务必须满足载重和飞行距离等约束条件。
        """
        # 检查是否有可用客户
        if not available_customers:
            return None
        # 贪心选择客户（载重约束）
        selected_customers = []
        current_payload = 0
        # 过滤掉仓库节点
        filtered_customers = [c for c in available_customers if c != 0]
        # 按距离起飞点的远近排序客户
        sorted_customers = sorted(filtered_customers, key=lambda x: self.euclid_dist_matrix[launch_node, x])
        # 依次选择满足载重约束的客户
        for customer in sorted_customers:
            customer_demand = self.customer_demands[customer]
            if current_payload + customer_demand <= self.drone_payload_capacity:
                selected_customers.append(customer)
                current_payload += customer_demand
            else:
                break
        # 如果没有选择到任何客户，返回None
        if not selected_customers:
            return None
        # 生成配送路径与会合点
        delivery_path = self._nearest_neighbor(selected_customers, start_node=launch_node, dist_type='euclid', is_drone_path=True)
        delivery_nodes = [int(n) for n in delivery_path if int(n) != int(launch_node) and int(n) != 0]
        # 查找起飞点在车辆路径中的索引
        try:
            launch_idx = vehicle_ref_route.index(launch_node) if launch_node != 0 else 0
        except ValueError:
            return None
        # 候选会合点
        potential_rendezvous_points = []
        for idx in range(launch_idx + 1, len(vehicle_ref_route)):
            candidate = int(vehicle_ref_route[idx])
            if candidate not in delivery_nodes:
                potential_rendezvous_points.append((idx, candidate))
        potential_rendezvous_points.append((len(vehicle_ref_route), 0))
        # 选择可行会合点
        available = []
        for idx, potential_rendezvous in potential_rendezvous_points:
            # 构造无人机完整路径
            drone_path = [int(launch_node)] + delivery_nodes + [int(potential_rendezvous)]
            # 计算总飞行距离
            total_drone_dist = sum(self.euclid_dist_matrix[drone_path[i], drone_path[i+1]] for i in range(len(drone_path)-1))
            # 检查是否满足飞行距离约束
            if total_drone_dist <= self.drone_max_distance + 1e-9:
                available.append([int(launch_node), delivery_nodes, int(potential_rendezvous)])
        # 如果有可行的会合点，随机选择一个
        if available:
            random.shuffle(available)
            random_choice = random.choice(available)
            return random_choice[0], random_choice[1], random_choice[2]
        # 没有满足约束的会合点，返回None
        return None


    def _validate_drone_sorties(self, drone_sorties, final_route):
        """
        验证无人机任务
        该函数的主要作用是验证生成的无人机任务是否满足所有约束条件，
        包括起飞点和会合点必须在车辆路径中、会合点必须在起飞点之后等。
        """
        # 初始化有效任务列表和被丢弃的客户列表
        validated = []
        dropped_customers = []
        # 创建车辆路径中节点到索引的映射
        route_index = {int(n): i for i, n in enumerate(final_route)}
        # 记录每个无人机的最后会合点索引
        last_rendezvous_index_per_drone = {}
        # 验证每个无人机任务
        for sortie in drone_sorties:
            # 提取任务信息
            drone_id, launch, delivery, rendezvous = sortie
            # 获取起飞点和会合点在车辆路径中的索引
            launch_idx   = route_index.get(int(launch),   -1)
            rendez_idx   = route_index.get(int(rendezvous), -1)
            # 检查任务是否合规
            # 不合规条件：起飞点或会合点不在车辆路径中，或会合点在起飞点之前，或起飞点在上一次会合点之前
            if (launch_idx == -1 or rendez_idx == -1 or
                rendez_idx <= launch_idx or
                launch_idx < last_rendezvous_index_per_drone.get(drone_id, -1)):
                # 不合规任务被丢弃，并记录其中的客户
                dropped_customers.extend(delivery)
                continue
            # 合规任务添加到有效列表中
            validated.append(sortie)
            # 更新该无人机的最后会合点索引
            last_rendezvous_index_per_drone[drone_id] = rendez_idx
        # 返回有效任务列表和被丢弃的客户列表
        return validated, dropped_customers

    def _calculate_solution_time_cost(self, vehicle_routes, drone_routes):
        """
        计算解的总时间成本（makespan）：取所有车辆返回仓库时间的最大值。
        该函数的主要作用是计算整个配送方案的时间成本
        """
        # 初始化最大车辆时间
        max_vehicle_time = 0.0
        # 遍历每辆车的路径
        for vehicle_id in range(len(vehicle_routes)):
            route = vehicle_routes[vehicle_id]
            # 如果路径长度小于2（只有起点和终点），则时间为0
            if len(route) < 2:
                vehicle_time = 0.0
                arrival_times = [0.0] * len(route)
            else:
                # 计算车辆基础到达时间（可能会被之后的无人机等待修改）
                try:
                    arrival_times = self._calculate_vehicle_arrival_times(route)
                except Exception:
                    # 如果无法计算到达时间，则把该车时间设为 0，跳过后续处理
                    arrival_times = [0.0] * len(route)
                vehicle_time = arrival_times[-1]
            # 如果该车没有无人机任务，直接更新 makespan
            if vehicle_id >= len(drone_routes) or not drone_routes[vehicle_id]:
                if vehicle_time > max_vehicle_time:
                    max_vehicle_time = vehicle_time
                continue
            # 构建 node -> list of positions 的映射（保留所有出现位置）
            node_positions = {}
            for idx, n in enumerate(route):
                try:
                    node_positions.setdefault(int(n), []).append(idx)
                except Exception:
                    pass
            # 取该车的所有 sorties（每个 sortie 形如 [label, launch, delivery_list, rendez]）
            sorties = list(drone_routes[vehicle_id])
            # 辅助函数：为单个 sortie 找到一个合法的 (launch_pos, rendez_pos) 对，要求 launch_pos < rendez_pos
            def find_launch_rendez_positions(launch_node, rendez_node):
                launch_positions = node_positions.get(int(launch_node), [])
                rendez_positions = node_positions.get(int(rendez_node), [])
                if not launch_positions or not rendez_positions:
                    return None
                for lp in launch_positions:
                    # 找第一个 rendez_positions 中 > lp 的位置
                    for rp in rendez_positions:
                        if rp > lp:
                            return lp, rp
                return None
            # 为每个 sortie 计算对应的 (launch_idx, rendez_idx)，并把能配对的按 rendez_idx 聚合
            rendez_map = {}  # rendez_idx -> list of (launch_idx, sortie)
            for s in sorties:
                try:
                    _, launch_node, delivery_list, rendez_node = s
                except Exception:
                    continue
                pair = find_launch_rendez_positions(launch_node, rendez_node)
                if pair is None:
                    continue
                lp, rp = pair
                rendez_map.setdefault(rp, []).append((lp, s))
            # 按车辆路径顺序逐点处理
            for i in range(len(route)):
                # 如果没有任何无人机在此点会合，跳过
                if i not in rendez_map:
                    continue
                # 当前车辆在该点的到达时间
                try:
                    vehicle_arrival_at_i = arrival_times[i]
                except IndexError:
                    continue
                # 计算落在此点的所有 sortie 引起的等待，取最大值
                max_wait_at_i = 0.0
                for launch_idx, sortie in rendez_map[i]:
                    _, launch_node, delivery_list, rendez_node = sortie
                    # 构造无人机路径节点序列（以节点ID为元素）
                    try:
                        drone_path = [int(launch_node)] + [int(d) for d in (delivery_list or [])] + [int(rendez_node)]
                    except Exception:
                        continue
                    # 计算无人机总飞行距离（欧氏）
                    try:
                        total_drone_dist = sum(
                            float(self.euclid_dist_matrix[drone_path[k], drone_path[k + 1]])
                            for k in range(len(drone_path) - 1)
                        )
                    except Exception:
                        continue
                    # 检查无人机最大飞行距离（如果存在）
                    if hasattr(self, 'drone_max_distance'):
                        if total_drone_dist > getattr(self, 'drone_max_distance', float('inf')) + 1e-9:
                            pass
                    # 检查速度
                    if not hasattr(self, 'drone_speed') or self.drone_speed is None or self.drone_speed <= 0:
                        # 无法计算飞行时长则跳过该 sortie
                        continue
                    try:
                        drone_flight_duration = total_drone_dist / float(self.drone_speed)
                    except Exception:
                        continue
                    # 车辆在 launch 的到达时间（注意：launch_idx < i，所以 arrival_times[launch_idx] 应为最终/当前值）
                    try:
                        vehicle_arrival_at_launch = arrival_times[launch_idx]
                    except IndexError:
                        continue
                    # 无人机到达 rendez 的时间（以车辆到达 launch 的时间为起飞时刻）
                    drone_arrival_at_rendez = vehicle_arrival_at_launch + drone_flight_duration
                    # 车辆计划到达 rendez 的时间（当前可能已被以前的等待更新）
                    try:
                        vehicle_arrival_at_rendez = arrival_times[i]  # 因为 i == rendez_idx
                    except IndexError:
                        continue
                    # 若无人机晚到，车辆需等待的量
                    wait_needed = max(0.0, drone_arrival_at_rendez - vehicle_arrival_at_rendez)
                    if wait_needed > max_wait_at_i:
                        max_wait_at_i = wait_needed
                # 若本点有等待（取最大），一次性把它加到之后所有节点
                if max_wait_at_i > 1e-12:
                    for j in range(i, len(arrival_times)):
                        arrival_times[j] += max_wait_at_i
                    # 更新车辆结束时间
                    vehicle_time = arrival_times[-1]
            # 更新 makespan
            if vehicle_time > max_vehicle_time:
                max_vehicle_time = vehicle_time

        return max_vehicle_time

          
    # 验证无人机路径可行性
    def _validate_drone_routes(self, vehicle_routes, drone_routes):
        """
        校验无人机路径可行性
        该函数的主要作用是验证生成的无人机任务是否满足所有约束条件，包括：
        1. 禁止同一无人机在同一点重复起飞或降落
        2. 每个任务必须能在对应车辆路径上找到合法的起飞点和降落点位置对
        3. 在同一车辆上，同一无人机的连续任务需要满足时间顺序约束
        4. 仓库点(0)只能作为车辆路径的起点和终点
        """
        # 全局按标签跟踪已使用的起飞/会合点：标签 -> 节点集合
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
            except Exception:
                return False

            if not isinstance(route, (list, tuple)) or len(route) == 0:
                return False
            if int(route[0]) != 0 or int(route[-1]) != 0:
                return False
            # 为该车构建节点->位置列表映射（保留多次出现的位置）
            node_positions = {}
            for idx, node in enumerate(route):
                try:
                    node_positions.setdefault(int(node), []).append(idx)
                except Exception:
                    return False
            # 收集该车中任务的位置信息，供后续同一标签序列检查使用
            # 每项: dict { 'label': str, 'launch_positions': [...], 'rendez_positions': [...], 'sortie': sortie }
            sortie_positions = []
            # 先遍历该车的任务，做标签重用检查（全局）以及存在性检查
            for s in sorties:
                # 解析任务结构
                try:
                    if len(s)<4:
                        return False
                    if s[2]==[]:
                        return False

                    # 期望结构 (标签, 起飞点, 配送点列表, 降落点) 或类似
                    label_raw = s[0] if len(s) > 0 else None
                    launch_node = s[1] if len(s) > 1 else None
                    # 配送点可能不存在或为空
                    rendez_node = s[3] if len(s) > 3 else None
                    if launch_node==None or rendez_node==None:
                        return False
                except Exception:
                    return False

                label = str(label_raw) if label_raw is not None else f"unknown-{vehicle_id}"
                # 全局：同一无人机不能在同一点重复起飞或降落
                try:
                    if launch_node is not None and int(launch_node) in label_used_launchs[label]:
                        return False
                    if rendez_node is not None and int(rendez_node) in label_used_rendezs[label]:
                        return False
                except Exception:
                    return False
                # 获取起飞点和降落点在该车路径上的全局位置列表
                lp_list = node_positions.get(int(launch_node), []) if launch_node is not None else []
                rp_list = node_positions.get(int(rendez_node), []) if rendez_node is not None else []
                # 仓库点(0)的特殊位置限制：
                # - 若起飞点为0，则必须在车辆路径首位（索引0）
                if launch_node == 0:
                    if 0 not in lp_list:
                        return False
                    # 将位置列表限制为仅包含首位0（便于后续配对检查）
                    lp_list = [0]
                # - 若降落点为0，则必须在车辆路径末位（索引len(route)-1）
                if rendez_node == 0:
                    last_idx = len(route) - 1
                    if last_idx not in rp_list:
                        return False
                    rp_list = [last_idx]
                # 位置列表必须存在（否则无法在本车完成该任务）
                if not lp_list or not rp_list:
                    return False
                # 检查是否存在 lp < rp 的合法位置对（同一段或同一路径对应的全局索引）
                found_pair = False
                for lp in lp_list:
                    for rp in rp_list:
                        if lp < rp:
                            found_pair = True
                            break
                    if found_pair:
                        break
                if not found_pair:
                    return False
                # 通过验证后，把这两个节点登记到全局标签使用集合，防止同一无人机重复使用同一点
                try:
                    if launch_node is not None:
                        label_used_launchs[label].add(int(launch_node))
                    if rendez_node is not None:
                        label_used_rendezs[label].add(int(rendez_node))
                except Exception:
                    return False
                sortie_positions.append({
                    'label': label,
                    'launch_positions': lp_list[:],   # 保留可能的位置（全局索引）
                    'rendez_positions': rp_list[:],
                    'sortie': s
                })

            # 对同一车内同一标签做序列时间位置约束检查（前一次降落位置必须小于后一次起飞位置）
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
                            if rp <= lp:    # 注意这里使用小于等于
                                exists_order = True
                                break
                        if exists_order:
                            break
                    if not exists_order:
                        return False

        # 所有车辆和任务均检查通过
        return True

        
    # ----------------------- ALNS 主循环 -----------------------
    def _choose_operator_index(self):
        """
        使用轮盘赌，根据 operator_rho 中的权重按比例选择算子。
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

    # ----------------------- 并行化局部搜索-----------------------
    def local_search_parallel(self, initial_routes, initial_drones, iterations=100, score_interval=None,
                            T0=None, gamma=None, Tmin=None, reaction_param=None):
        """
        并行局部搜索算法（ALNS）
        该函数实现了一个并行化的自适应大邻域搜索算法，用于优化车辆路径和无人机任务分配。
        算法结合了模拟退火机制和算子权重自适应调整策略，通过多线程并行处理提高搜索效率。
        """
        # 初始化参数
        if score_interval is None:
            score_interval = self.score_interval
        if T0 is None:
            initial_time = self._calculate_solution_time_cost(initial_routes, initial_drones)
            self.T0 = -(initial_time * 0.1) / math.log(0.5) if initial_time > 0 else 0.1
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
        self.no_improvement_count = 0
        T = T0
        
        print(f"并行ALNS启动：线程数{LOCAL_SEARCH_THREAD}，初始温度{T:.2f}")

        # 创建线程锁，用于保护共享变量的线程安全
        best_lock = threading.Lock()
        current_lock = threading.Lock()
        operator_lock = threading.Lock()

        def process_iteration(iteration_num):
            """
            处理单次迭代的内部函数
            """
            nonlocal T, current_routes, current_drones, current_time, best_routes, best_drones, best_time
            
            # 动态温度重启检查
            with current_lock:
                local_no_improvement = self.no_improvement_count
                if local_no_improvement >= self.improvement_threshold:
                    T = max(T * self.temp_restart_ratio, Tmin)
                    self.no_improvement_count = 0
                    if iteration_num % 100 == 0:  # 减少日志输出频率
                        print(f"迭代{iteration_num}：温度重启至{T:.4f}")
            # 算子选择
            with operator_lock:
                op_idx = self._choose_operator_index()
                destroy_op, repair_op, op_name = self.operator_pairs[op_idx]
            # 执行破坏-修复
            with current_lock:
                local_current_routes = deepcopy(current_routes)
                local_current_drones = deepcopy(current_drones)
                local_current_time = current_time

            destroyed_routes, destroyed_drones, removed_nodes = destroy_op(local_current_routes, local_current_drones)
            new_routes, new_drones = repair_op(destroyed_routes, destroyed_drones, removed_nodes)
            new_time = self._calculate_solution_time_cost(new_routes, new_drones)

            # 解接受逻辑
            score_awarded = 0.0
            improvement = local_current_time - new_time
    
            with best_lock, current_lock:
                if new_time < best_time:
                    # 全局最优
                    score_awarded = self.score_weights['w1']
                    best_routes = deepcopy(new_routes)
                    best_drones = deepcopy(new_drones)
                    best_time = new_time
                    current_routes = deepcopy(new_routes)
                    current_drones = deepcopy(new_drones)
                    current_time = new_time
                    self.no_improvement_count = 0
                    
                elif improvement > 0:
                    # 改进当前解
                    score_awarded = self.score_weights['w2']
                    current_routes = deepcopy(new_routes)
                    current_drones = deepcopy(new_drones)
                    current_time = new_time
                    self.no_improvement_count = 0
                    
                else:
                    # 未改进：基于模拟退火接受
                    self.no_improvement_count += 1
                    if new_time == float('inf'):
                        score_awarded = self.score_weights['w4']
                    else:
                        delta = new_time - local_current_time
                        if T > 0:
                            prob = math.exp(-delta / T) if delta >= 0 else 1.0
                        else:
                            prob = 0.0
                        if random.random() < prob:
                            score_awarded = self.score_weights['w3'] * prob
                            current_routes = deepcopy(new_routes)
                            current_drones = deepcopy(new_drones)
                            current_time = new_time
                        else:
                            score_awarded = self.score_weights['w4']

            # 记录算子绩效加锁
            with operator_lock:
                self.operator_score_accum[op_idx] += score_awarded
                self.operator_uses[op_idx] += 1

            # 权重更新（加锁）
            with operator_lock:
                if iteration_num % score_interval == 0:
                    if iteration_num % (score_interval * 10) == 0:  # 减少日志频率
                        print(f"\n迭代{iteration_num}：更新算子权重，当前最优 {best_time:.2f}")
                    
                    total_w = sum(self.operator_rho)
                    for j in range(len(self.operator_pairs)):
                        uses = self.operator_uses[j]
                        accum = self.operator_score_accum[j]
                        avg_score = accum / uses if uses > 0 else 0.0

                        if uses > 0:
                            new_w = (1 - reaction_param) * self.operator_rho[j] + reaction_param * avg_score
                        else:
                            new_w = max(self.min_operator_weight, total_w / len(self.operator_pairs))

                        self.operator_rho[j] = max(new_w, self.min_operator_weight)

                    # 权重归一化
                    total_new_w = sum(self.operator_rho)
                    if total_new_w > 0:
                        scale = len(self.operator_pairs) / total_new_w
                        self.operator_rho = [w * scale for w in self.operator_rho]

                    self.operator_score_accum = [0.0] * len(self.operator_pairs)
                    self.operator_uses = [0] * len(self.operator_pairs)

            # 温度衰减
            with current_lock:
                T = max(T * gamma, Tmin)

            return iteration_num

        # 使用线程池并行处理迭代
        with ThreadPoolExecutor(max_workers=LOCAL_SEARCH_THREAD) as executor:
            future_to_iter = {
                executor.submit(process_iteration, it): it 
                for it in range(1, iterations + 1)
            }
            
            # 收集完成的任务
            completed_count = 0
            for future in as_completed(future_to_iter):
                iter_num = future_to_iter[future]
                try:
                    future.result()
                    completed_count += 1
                    if completed_count % 100 == 0:  # 每100轮输出进度
                        print(f"进度: {completed_count}/{iterations}，当前最优: {best_time:.2f}")
                except Exception as exc:
                    print(f'迭代 {iter_num} 产生异常: {exc}')


        print(f"\n并行ALNS结束：最优时间{best_time:.2f}，迭代{iterations}次，使用{LOCAL_SEARCH_THREAD}线程")
        return best_routes, best_drones, best_time



    # ----------------------- 常规局部搜索 -----------------------
    def local_search(self, initial_routes, initial_drones, iterations=100, score_interval=None,
                     T0=None, gamma=None, Tmin=None, reaction_param=None):
        # 原有参数初始化（保持不变）
        if score_interval is None:
            score_interval = self.score_interval
        if T0 is None:
            initial_time = self._calculate_solution_time_cost(initial_routes, initial_drones)
            self.T0 = -(initial_time * 0.1) / math.log(0.5) if initial_time > 0 else 0.1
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
        self.no_improvement_count = 0
        T = T0

        if self.x_based_partition:
            print(f"\n【ALNS算子权重调整】")
            print(f"  算子4（车辆片段翻转）权重：{self.operator_rho[3]:.4f}（原权重×0.5）")
            print(f"  算子10（无人机重规划）权重：{self.operator_rho[9]:.4f}（原权重×2.0）")

        print(f"ALNS启动：初始温度{T:.2f}，迭代次数{iterations}次")
        for it in range(1, iterations + 1):
            # 优化2：动态温度重启（连续无改进时恢复温度，重新探索）
            if self.no_improvement_count >= self.improvement_threshold:
                T = max(T * self.temp_restart_ratio, Tmin)  # 恢复部分温度
                self.no_improvement_count = 0  # 重置计数器
                print(f"迭代{it}：连续{self.improvement_threshold}次无改进，温度重启至{T:.4f}")
            # 算子选择
            op_idx = self._choose_operator_index()
            destroy_op, repair_op, op_name = self.operator_pairs[op_idx]
            # 执行破坏-修复
            destroyed_routes, destroyed_drones, removed_nodes = destroy_op(current_routes, current_drones)
            new_routes, new_drones = repair_op(destroyed_routes, destroyed_drones, removed_nodes)
            new_time = self._calculate_solution_time_cost(new_routes, new_drones)
            # 解接受逻辑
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
                # print(f"迭代{it}：找到全局最优！{op_name}，时间从{best_time+improvement:.2f}→{best_time:.2f}")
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
                        # print(f"迭代{it}：SA接受差解（概率{prob:.4f}），时间{current_time:.2f}")
                    else:
                        score_awarded = self.score_weights['w4']
            # 记录算子绩效
            self.operator_score_accum[op_idx] += score_awarded
            self.operator_uses[op_idx] += 1
            # 优化5：算子权重更新（增加“沉睡算子”激励）
            if it % score_interval == 0:
                print(f"\n迭代{it}：更新算子权重（ALNS自适应） best {best_time:.2f}）")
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
                # # 打印权重变化
                # for j in range(len(self.operator_pairs)):
                #     print(f"  算子{j+1}（{self.operator_pairs[j][2]}）：权重={self.operator_rho[j]:.4f}")
                self.operator_score_accum = [0.0] * len(self.operator_pairs)
                self.operator_uses = [0] * len(self.operator_pairs)

            # 温度衰减（减缓衰减速度）
            T = max(T * gamma, Tmin)
            #新增取回遗漏顾客
        current_routes, current_drones = self._reclaim_missing_customers(
            current_routes, current_drones)
        current_time = self._calculate_solution_time_cost(current_routes, current_drones)
        if current_time < best_time:          # 可能因此改进
            best_routes, best_drones, best_time = \
                deepcopy(current_routes), deepcopy(current_drones), current_time
        # 最终路径规范化与返回（原有逻辑，保持不变）
        for i in range(len(best_routes)):
            best_routes[i] = self._sanitize_route(best_routes[i])
        print(f"\nALNS结束：最优时间{best_time:.2f}，迭代{iterations}次（x轴分区策略生效）")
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
        """
        # 如果验证器未初始化，则创建验证器
        if self.validator is None:
            self.validator = create_validator_from_model(self)
        # 调用验证器验证完整解决方案
        return self.validator.validate_complete_solution(vehicle_routes, drone_routes, verbose)
    
    def validate_drone_task(self, drone_id, launch_node, delivery_nodes, rendezvous_node, vehicle_route, verbose=True):
        """
        验证单个无人机任务的约束
        """
        # 如果验证器未初始化，则创建验证器
        if self.validator is None:
            self.validator = create_validator_from_model(self)
        # 调用验证器验证单个无人机任务
        return self.validator.validate_drone_sortie(
            drone_id, launch_node, delivery_nodes, rendezvous_node, vehicle_route, verbose
        )
    
    def check_solution_feasibility(self, vehicle_routes, drone_routes):
        """
        快速检查解决方案可行性
        """
        # 如果验证器未初始化，则创建验证器
        if self.validator is None:
            self.validator = create_validator_from_model(self)
        # 验证完整解决方案
        result = self.validator.validate_complete_solution(vehicle_routes, drone_routes, verbose=False)
        # 返回解决方案是否有效
        return result['valid']
    
    def get_constraint_violations(self, vehicle_routes, drone_routes):
        """
        获取约束违反详情
        """
        # 如果验证器未初始化，则创建验证器
        if self.validator is None:
            self.validator = create_validator_from_model(self)
            
        # 验证完整解决方案
        result = self.validator.validate_complete_solution(vehicle_routes, drone_routes, verbose=False)
        # 构造违反约束的详细信息
        violations = {
            'vehicle_violations': result['vehicle_violations'],
            'drone_violations': result['drone_violations'],
            'total_violations': len(result['vehicle_violations']) + len(result['drone_violations']),
            'is_feasible': result['valid']
        }
        
        return violations
    

    # ----------------------- 输出函数 -----------------------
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
        
        drone_task_map = defaultdict(list)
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

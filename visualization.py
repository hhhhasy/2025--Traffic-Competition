"""
路径可视化模块
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

class Visualization:
    """
    可视化和打印功能模块
    """
    def __init__(self, vrp_model, dataset_id=None):
        self.vrp_model = vrp_model
        self.vrp_model = vrp_model
        self.dataset_id = dataset_id  # 存储数据集编号
    
    def _calculate_route_segment_times(self, route):
        """计算车辆路径各路段的时间信息"""
        segment_times = []
        for i in range(len(route) - 1):
            from_node = int(route[i])
            to_node = int(route[i+1])
            distance = self.vrp_model.veh_dist_matrix[from_node, to_node]
            time = distance / self.vrp_model.vehicle_speed
            segment_times.append({
                'from': from_node,
                'to': to_node,
                'distance': distance,
                'time': time
            })
        return segment_times

    def _calculate_drone_segment_times(self, sortie):
        """计算无人机任务各路段的时间信息"""
        drone_id, launch, delivery, rendezvous = sortie
        drone_path = [int(launch)] + [int(d) for d in delivery] + [int(rendezvous)]
        segment_times = []
        for i in range(len(drone_path) - 1):
            from_node = drone_path[i]
            to_node = drone_path[i+1]
            distance = self.vrp_model.euclid_dist_matrix[from_node, to_node]
            time = distance / self.vrp_model.drone_speed
            segment_times.append({
                'from': from_node,
                'to': to_node,
                'distance': distance,
                'time': time
            })
        return segment_times

    def print_solution_details(self, vehicle_routes, drone_routes):
        """打印解决方案详细时间信息（车辆使用曼哈顿，无人机使用欧几里得）"""
        print("\n===== 路径时间详细信息 =====")

        total_solution_time = self.vrp_model._calculate_solution_time_cost(vehicle_routes, drone_routes)

        # 统计无人机使用情况
        drone_usage_stats = {}
        for vehicle_id, drone_sorties in enumerate(drone_routes):
            for sortie in drone_sorties:
                drone_id = sortie[0]
                if drone_id not in drone_usage_stats:
                    drone_usage_stats[drone_id] = 0
                drone_usage_stats[drone_id] += 1

        print(f"\n无人机使用统计:")
        for drone_id, sortie_count in drone_usage_stats.items():
            print(f"  {drone_id}: {sortie_count} 次起飞")

        # 车辆路径详情
        for vehicle_id, route in enumerate(vehicle_routes):
            print(f"\n车辆 {vehicle_id+1} 路径详情: {route}")
            if not route or len(route) < 2:
                print("  路径为空或无效.")
                continue

            segments = self._calculate_route_segment_times(route)
            vehicle_total_time = sum(seg['time'] for seg in segments)

            cumulative_time = 0.0
            # for i, seg in enumerate(segments):
            #     cumulative_time += seg['time']
            #     from_desc = "仓库" if seg['from'] == 0 else f"客户 {seg['from']}"
            #     to_desc = "仓库" if seg['to'] == 0 else f"客户 {seg['to']}"
            #     print(f"  路段 {i+1}: {from_desc} -> {to_desc}")
            #     print(f"    距离(曼哈顿): {seg['distance']:.2f}, 时间: {seg['time']:.2f}, 累计时间: {cumulative_time:.2f}")

            print(f"  车辆 {vehicle_id+1} 总时间: {vehicle_total_time:.2f}")

        # 无人机任务详情 - 增强多无人机多次起飞显示
        for vehicle_id, drone_sorties in enumerate(drone_routes):
            if not drone_sorties:
                continue

            print(f"\n车辆 {vehicle_id+1} 的无人机任务详情:")
            
            # 按无人机ID分组显示
            drone_groups = {}
            for sortie in drone_sorties:
                drone_id = sortie[0]
                if drone_id not in drone_groups:
                    drone_groups[drone_id] = []
                drone_groups[drone_id].append(sortie)
            
            for drone_id, sorties in drone_groups.items():
                print(f"  {drone_id} (共 {len(sorties)} 次起飞):")
                for sortie_idx, sortie in enumerate(sorties):
                    _, launch, delivery, rendezvous = sortie
                    # 将 delivery 强制转换为 Python int 列表，保证打印友好且无 np.int64
                    delivery_ints = [int(x) for x in delivery]
                    segments = self._calculate_drone_segment_times((drone_id, int(launch), delivery_ints, int(rendezvous)))
                    drone_total_time = sum(seg['time'] for seg in segments)

                    launch_desc = "仓库" if int(launch) == 0 else f"客户 {int(launch)}"
                    rendezvous_desc = "仓库" if int(rendezvous) == 0 else f"客户 {int(rendezvous)}"

                    print(f"    起飞 {sortie_idx+1}: {launch_desc} -> {delivery_ints} -> {rendezvous_desc}")
                    cumulative_time = 0.0
                    # for i, seg in enumerate(segments):
                    #     cumulative_time += seg['time']
                    #     from_desc = "仓库" if seg['from'] == 0 else f"客户 {seg['from']}"
                    #     to_desc = "仓库" if seg['to'] == 0 else f"客户 {seg['to']}"
                    #     print(f"      路段 {i+1}: {from_desc} -> {to_desc}")
                    #     print(f"        距离(欧几里得): {seg['distance']:.2f}, 时间: {seg['time']:.2f}, 累计时间: {cumulative_time:.2f}")

                    print(f"      本次飞行总时间: {drone_total_time:.2f}")

        # 总时间说明
        print("\n===== 总时间计算说明 =====")
        print("1. 总时间由所有车辆返回仓库的时间中最大的那个决定（makespan）")
        print("2. 车辆距离/时间按曼哈顿度量；无人机按欧几里得度量")
        print("3. 支持每架无人机多次起飞，每次起飞独立计算约束")
        print("4. 若车辆或无人机违反最大距离或载量约束，则视为不可行解（inf）")
        if total_solution_time == float('inf'):
            print("\n最终解决方案无效（可能存在距离/同步/约束问题）。")
        else:
            print(f"\n本次解决方案的总时间为 {total_solution_time:.2f}")
    
    def plot_solution1(self, vehicle_routes, drone_routes):
        """绘制解决方案的可视化图（纵坐标轴放大3倍，y值不变）"""
        # 增大画布尺寸以适应放大后的纵轴（适当增加高度）
        fig = plt.figure(figsize=(15, 10))  # 高度从20调整为30，避免内容拥挤
        vehicle_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        
        # 无人机颜色配置
        import matplotlib.cm as cm
        drone_cmap = cm.get_cmap('tab20')
        drone_color_map = {}
        drone_counter = 0    
        # -------------------------- 1. 绘制仓库（y值不变） --------------------------
        depot_x = self.vrp_model.depot_coords[0, 0]
        depot_y = self.vrp_model.depot_coords[0, 1]  # y值不变
        plt.scatter(
            depot_x,
            depot_y,
            c='red',
            s=250,
            marker='s',
            label='Depot (0)',
            zorder=5
        )
        plt.text(
            depot_x + 1,
            depot_y + 1,  # 文本位置y值不变
            "Depot",
            fontsize=12,
            fontweight='bold'
        )
        # -------------------------- 2. 绘制客户点（y值不变） --------------------------
        # 收集所有客户点的y值，用于计算纵轴范围
        customer_ys = []
        for i in range(self.vrp_model.num_customers):
            x, y = self.vrp_model.customer_coords[i]  # y值不变
            customer_ys.append(y)
            customer_id = i + 1
            plt.text(
                x + 0.5,
                y + 0.5,  # 文本位置y值不变
                str(customer_id),
                fontsize=7,
                ha='left',
                va='bottom',
                color='black',
                fontweight='normal',
                zorder=10
            )
        
        # -------------------------- 3. 绘制车辆路径（y值不变） --------------------------
        vehicle_patches = []
        # 收集车辆路径的y值
        vehicle_ys = []
        for vehicle_id, route in enumerate(vehicle_routes):
            if not route or len(route) < 2: 
                continue
            color = vehicle_colors[vehicle_id % len(vehicle_colors)]
            x = [self.vrp_model.all_coords[int(node), 0] for node in route]
            y = [self.vrp_model.all_coords[int(node), 1] for node in route]  # y值不变
            vehicle_ys.extend(y)  # 收集y值
            plt.plot(x, y, c=color, linewidth=2, alpha=0.8, marker='o', markersize=6, zorder=3)
            vehicle_patches.append(mpatches.Patch(color=color, label=f'Vehicle {vehicle_id+1}'))
        
        # -------------------------- 4. 绘制无人机路径（y值不变） --------------------------
        drone_patches = []
        used_drone_labels = set()
        # 收集无人机路径的y值
        drone_ys = []
        for vehicle_id, sorties in enumerate(drone_routes):
            if not sorties:
                continue
            for sortie in sorties:
                drone_id, launch, delivery, rendezvous = sortie
                if drone_id not in drone_color_map:
                    color = drone_cmap(drone_counter / 20)
                    drone_color_map[drone_id] = color
                    drone_counter = (drone_counter + 1) % 20
                drone_path = [int(launch)] + [int(d) for d in delivery] + [int(rendezvous)]
                x = [self.vrp_model.all_coords[node, 0] for node in drone_path]
                y = [self.vrp_model.all_coords[node, 1] for node in drone_path]  # y值不变
                drone_ys.extend(y)  # 收集y值
                plt.plot(
                    x, y, 
                    c=drone_color_map[drone_id], 
                    linestyle='--', 
                    linewidth=1.5, 
                    alpha=0.9, 
                    marker='d', 
                    markersize=4, 
                    zorder=4
                )
                if drone_id not in used_drone_labels:
                    drone_patches.append(mpatches.Patch(
                        color=drone_color_map[drone_id],
                        linestyle='--',
                        label=f'Drone {drone_id}'
                    ))
                    used_drone_labels.add(drone_id)
        
        # -------------------------- 5. 调整纵轴范围（核心：放大3倍） --------------------------
        # 收集所有相关y值（仓库+客户+车辆+无人机）
        all_ys = [depot_y] + customer_ys + vehicle_ys + drone_ys
        if all_ys:
            min_y = min(all_ys)
            max_y = max(all_ys)
            y_range = max_y - min_y  # 原始y值范围
            
            # 计算新的纵轴范围：保持数据居中，范围压缩为原来的1/3（视觉放大3倍）
            # 若原始范围为0（所有点y值相同），则设置一个默认小范围
            if y_range == 0:
                y_mid = min_y
                new_half_range = 5  # 默认半范围
            else:
                y_mid = (min_y + max_y) / 2  # 中点
                new_half_range = y_range / 6  # 原始范围的1/6（总范围为1/3）
            
            # 设置新的纵轴范围
            plt.ylim(y_mid - new_half_range, y_mid + new_half_range)
        
        # -------------------------- 6. 图例与画布 --------------------------
        legend_handles = [
            mpatches.Patch(color='red', label='Depot (0)'),
            mpatches.Patch(color='black', label='Customer (Number)')
        ] + vehicle_patches + drone_patches
        
        plt.legend(
            handles=legend_handles, 
            loc='upper left', 
            bbox_to_anchor=(1.02, 1), 
            borderaxespad=0.,
            fontsize=10
        )
        
        plt.title('Vehicle and Drone Delivery Routes (Y-axis Scaled 3x)', fontsize=16)
        plt.xlabel('X Coordinate', fontsize=14)
        plt.ylabel('Y Coordinate (Scaled 3x)', fontsize=14)  # 标注纵轴已放大
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.axis('auto')  # 关闭等比例，允许纵轴单独放大
        plt.tight_layout(rect=[0, 0, 0.85, 1])
        plt.show()
    
    def plot_solution(self, vehicle_routes, drone_routes):
        """绘制解决方案的可视化图（修改后：顾客点无圆圈+编号缩小）"""
        # 增大画布尺寸以适应客户数量多的情况
        fig = plt.figure(figsize=(40, 20))
        vehicle_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        
        # -------------------------- 新增：无人机颜色配置（不变） --------------------------
        import matplotlib.cm as cm
        drone_cmap = cm.get_cmap('tab20')
        drone_color_map = {}
        drone_counter = 0    
    
        # -------------------------- 1. 绘制仓库（不变） --------------------------
        plt.scatter(
            self.vrp_model.depot_coords[0, 0],
            self.vrp_model.depot_coords[0, 1],
            c='red',
            s=250,
            marker='s',
            label='Depot (0)',
            zorder=5
        )
        plt.text(
            self.vrp_model.depot_coords[0, 0] + 1,
            self.vrp_model.depot_coords[0, 1] + 1,
            "Depot",
            fontsize=12,
            fontweight='bold'
        )
    
        # 【修改】客户编号：缩小字体+黑色+轻微偏移（避免与路径重叠）
        for i in range(self.vrp_model.num_customers):
            x, y = self.vrp_model.customer_coords[i]  # 客户坐标
            customer_id = i + 1  # 客户编号（1~N）
            plt.text(
                x + 0.5,  # 水平偏移0.5，避免与路径线条重叠
                y + 0.5,  # 垂直偏移0.5，避免与路径线条重叠
                str(customer_id),
                fontsize=7,  # 编号缩小（原12→7，可根据需求调整为6~8）
                ha='left',  # 水平左对齐，配合偏移更灵活
                va='bottom',  # 垂直下对齐
                color='black',  # 黑色编号更醒目（无圆圈时避免看不见）
                fontweight='normal',  # 取消加粗，避免显得拥挤
                zorder=10  # 置于最上层，确保不被路径遮挡
            )
    
        # -------------------------- 3. 绘制车辆路径（不变） --------------------------
        vehicle_patches = []
        for vehicle_id, route in enumerate(vehicle_routes):
            if not route or len(route) < 2: 
                continue
            color = vehicle_colors[vehicle_id % len(vehicle_colors)]
            x = [self.vrp_model.all_coords[int(node), 0] for node in route]
            y = [self.vrp_model.all_coords[int(node), 1] for node in route]
            plt.plot(x, y, c=color, linewidth=2, alpha=0.8, marker='o', markersize=6, zorder=3)
            vehicle_patches.append(mpatches.Patch(color=color, label=f'Vehicle {vehicle_id+1}'))
    
        # -------------------------- 4. 绘制无人机路径（不变） --------------------------
        drone_patches = []
        used_drone_labels = set()
        for vehicle_id, sorties in enumerate(drone_routes):
            if not sorties:
                continue
            for sortie in sorties:
                drone_id, launch, delivery, rendezvous = sortie
                # 无人机颜色分配（不变）
                if drone_id not in drone_color_map:
                    color = drone_cmap(drone_counter / 20)
                    drone_color_map[drone_id] = color
                    drone_counter = (drone_counter + 1) % 20
                # 绘制无人机路径（不变）
                drone_path = [int(launch)] + [int(d) for d in delivery] + [int(rendezvous)]
                x = [self.vrp_model.all_coords[node, 0] for node in drone_path]
                y = [self.vrp_model.all_coords[node, 1] for node in drone_path]
                plt.plot(
                    x, y, 
                    c=drone_color_map[drone_id], 
                    linestyle='--', 
                    linewidth=1.5, 
                    alpha=0.9, 
                    marker='d', 
                    markersize=4, 
                    zorder=4
                )
                # 无人机图例（不变）
                if drone_id not in used_drone_labels:
                    drone_patches.append(mpatches.Patch(
                        color=drone_color_map[drone_id],
                        linestyle='--',
                        label=f'Drone {drone_id}'
                    ))
                    used_drone_labels.add(drone_id)
    
        # -------------------------- 5. 图例与画布（仅调整客户图例） --------------------------
        # 【修改】客户图例：从“灰色圆形”改为“黑色编号”的文字说明
        legend_handles = [
            mpatches.Patch(color='red', label='Depot (0)'),
            mpatches.Patch(color='black', label='Customer (Number)')  # 客户图例改为黑色（对应编号颜色）
        ] + vehicle_patches + drone_patches
        
        plt.legend(
            handles=legend_handles, 
            loc='upper left', 
            bbox_to_anchor=(1.02, 1), 
            borderaxespad=0.,
            fontsize=10
        )
        if self.dataset_id:
            title = f'Vehicle and Drone Delivery Routes - Dataset {self.dataset_id}'
        else:
            title = 'Vehicle and Drone Delivery Routes'
        
        plt.title(title, fontsize=16)
        plt.xlabel('X Coordinate', fontsize=14)
        plt.ylabel('Y Coordinate', fontsize=14)
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.axis('equal')
        plt.tight_layout(rect=[0, 0, 0.85, 1])
        plt.show()

    def plot_initial_solution(self, vehicle_routes, drone_routes):
        """可视化初始解"""
        self.plot_solution1(vehicle_routes, drone_routes)
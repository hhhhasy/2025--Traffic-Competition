# -*- coding: utf-8 -*-
# -*- coding: utf-8 -*-
"""
无人机-车辆协同配送路径批量可视化
"""
import os
import re
import json
import numpy as np
from typing import List, Tuple, Dict
from collections import defaultdict
import ast
import matplotlib.pyplot as plt
# -------------------------- 1. 基础配置） --------------------------
INSTANCE_PREFIX = "Instance"
JSON_PREFIX = ""
INSTANCE_SUFFIX = ".txt"
JSON_SUFFIX = ".json"
TOTAL_INSTANCES = 10
base_dir = os.path.dirname(os.path.abspath(__file__))

# 验证依赖文件）
required_files = ["vrp_model.py", "visualization.py", "path_validator.py"]
for file in required_files:
    file_path = os.path.join(base_dir, file)
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"依赖文件缺失：{file_path}")

# -------------------------- 2. 导入核心类） --------------------------
try:
    from vrp_model import Vrp
except ImportError as e:
    raise ImportError(f"导入模型失败：{e}")
try:
    from visualization import Visualization
except ImportError as e:
    raise ImportError(f"导入绘图类失败：{e}")
try:
    from path_validator import create_validator_from_model
except ImportError as e:
    raise ImportError(f"导入验证器失败：{e}")

# -------------------------- 3. 工具函数（重点改parse_instance_file） --------------------------
def load_param_from_json(json_path: str) -> Tuple[List[List[float]], List[List[float]], List[float], Dict]:
    """读取json参数）"""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    depot_coords = [[data["depot"]["x"], data["depot"]["y"]]]
    customer_coords = []
    customer_demands = []
    sorted_locations = sorted(data["locations"], key=lambda x: int(x["name"].replace("loc", "")))
    for loc in sorted_locations:
        customer_coords.append([loc["x"], loc["y"]])
        customer_demands.append(loc["demand"])
    config_params = {
        "num_trucks": data["the_number_of_trucks"],
        "num_drones_per_truck": data["the_number_of_dronescarried_by_each_truck"],
        "vehicle_speed": data["the_speed_of_the_truck"],
        "drone_speed": data["the_speed_of_the_drone"],
        "drone_max_capacity": data["the_maximum_capacity_of_the_drone"],
        "drone_max_distance": data["the_maximum_distance_of_the_drone"],
        "vehicle_max_distance": data["the_maximum_distance_of_the_truck"]
    }
    return depot_coords, customer_coords, customer_demands, config_params

def init_vrp_model(
    depot_coords: List[List[float]],
    customer_coords: List[List[float]],
    customer_demands: List[float],
    config_params: Dict
) -> Vrp:
    """初始化模型）"""
    model = Vrp(
        num_customers=len(customer_coords),
        num_vehicles=config_params["num_trucks"],
        num_drones_per_vehicle=config_params["num_drones_per_truck"],
        vehicle_speed=config_params["vehicle_speed"],
        drone_speed=config_params["drone_speed"],
        drone_payload_capacity=config_params["drone_max_capacity"],
        drone_max_distance=config_params["drone_max_distance"],
        vehicle_max_distance=config_params["vehicle_max_distance"],
        depot_coords=depot_coords,
        customer_coords=customer_coords,
        customer_demands=customer_demands
    )
    if model.validator is None:
        model.validator = create_validator_from_model(model)
    return model

def parse_instance_file(instance_path: str, num_trucks: int, num_drones_per_truck: int) -> Tuple[List[List[int]], List[List[Tuple]]]:
    """
    解析Instance文件（修改后：支持无人机索引→车辆节点ID转换）
    """
    with open(instance_path, "r", encoding="utf-8") as f:
        content = f.read().strip()
    
    # -------------------------- 解析车辆路径） --------------------------
    truck_route_pattern = r"truck_route=(\[\[.*?\]\])"
    truck_route_match = re.search(truck_route_pattern, content, re.DOTALL)
    if not truck_route_match:
        raise ValueError(f"未找到truck_route：{os.path.basename(instance_path)}")
    
    truck_route_str = re.sub(r'\s+', '', truck_route_match.group(1))
    truck_route_str = truck_route_str.replace("][", "],[")
    try:
        vehicle_routes = ast.literal_eval(truck_route_str)
    except SyntaxError:
        raise SyntaxError(f"truck_route格式错误：{os.path.basename(instance_path)}")
    vehicle_routes = [[int(node) for node in route] for route in vehicle_routes]
    
    # 验证车辆路径格式）
    for idx, route in enumerate(vehicle_routes):
        if len(route) < 2 or route[0] != 0 or route[-1] != 0:
            raise ValueError(f"车辆{idx+1}路径需以0开头/结尾：{route}")
    
    # -------------------------- 解析无人机路径（核心修改：索引转节点ID） --------------------------
    drone_route_pattern = r"drone_routes(\d+)=(\[\[.*?\]\])"
    drone_routes_matches = re.findall(drone_route_pattern, content, re.DOTALL)
    if not drone_routes_matches:
        raise ValueError(f"未找到drone_routes：{os.path.basename(instance_path)}")
    
    drone_routes_matches.sort(key=lambda x: int(x[0]))
    drone_paths_list = []
    for drone_id, drone_str in drone_routes_matches:
        cleaned_drone_str = re.sub(r'\s+', '', drone_str)
        cleaned_drone_str = cleaned_drone_str.replace("][", "],[")
        try:
            drone_paths = ast.literal_eval(cleaned_drone_str)
        except SyntaxError:
            raise SyntaxError(f"drone_routes{drone_id}格式错误")
        drone_paths_list.append(drone_paths)
    
    # 无人机路径分组+索引转换
    drone_ids = [f"{truck_idx+1}-D{drone_idx+1}" 
                 for truck_idx in range(num_trucks) 
                 for drone_idx in range(num_drones_per_truck)]
    drone_routes = [[] for _ in range(num_trucks)]
    
    for drone_idx, (drone_id, paths) in enumerate(zip(drone_ids, drone_paths_list)):
        vehicle_idx = drone_idx // num_drones_per_truck  # 确定无人机所属车辆
        if vehicle_idx >= num_trucks:
            print(f"⚠️ 无人机{drone_id}超出车辆数量，跳过")
            break
        
        # 获取当前车辆的完整路径（用于索引→节点ID转换）
        vehicle_route = vehicle_routes[vehicle_idx]
        vehicle_route_len = len(vehicle_route)
        
        for path in paths:
            path = [int(node) for node in path]
            if len(path) < 2:
                print(f"⚠️ 无人机{drone_id}路径过短（{path}），跳过")
                continue
            
            # -------------------------- 关键：索引转换为车辆节点ID --------------------------
            # 1. 提取无人机路径中的“起飞索引”和“降落索引”
            launch_idx = path[0]    # 起飞点在车辆路径的索引（如Instance1中的1）
            rendezvous_idx = path[-1]# 降落点在车辆路径的索引（如Instance1中的2）
            delivery = path[1:-1]   # 配送客户ID）
            
            # 2. 验证索引合法性（避免超出车辆路径长度）
            if launch_idx < 0 or launch_idx >= vehicle_route_len:
                raise ValueError(
                    f"无人机{drone_id}起飞索引{launch_idx}无效！"
                    f"车辆{vehicle_idx+1}路径长度为{vehicle_route_len}（索引0~{vehicle_route_len-1}）"
                )
            if rendezvous_idx < 0 or rendezvous_idx >= vehicle_route_len:
                raise ValueError(
                    f"无人机{drone_id}降落索引{rendezvous_idx}无效！"
                    f"车辆{vehicle_idx+1}路径长度为{vehicle_route_len}（索引0~{vehicle_route_len-1}）"
                )
            
            # 3. 索引→节点ID转换（如索引1→58，索引2→72）
            launch_node = vehicle_route[launch_idx]    # 起飞节点ID
            rendezvous_node = vehicle_route[rendezvous_idx]# 降落节点ID
            
            # 4. 打印转换信息（方便验证）
            print(f"  无人机{drone_id}：起飞索引{launch_idx}→节点{launch_node}，降落索引{rendezvous_idx}→节点{rendezvous_node}，配送客户{delivery}")
            
            # 5. 构造最终无人机任务（用节点ID代替索引）
            sortie = (drone_id, launch_node, delivery, rendezvous_node)
            drone_routes[vehicle_idx].append(sortie)
    
    return vehicle_routes, drone_routes

def plot_single_instance(instance_idx: int) -> None:
    """处理单个实例，仅打印信息优化）"""
    instance_filename = f"{INSTANCE_PREFIX}{instance_idx}{INSTANCE_SUFFIX}"
    json_filename = f"{JSON_PREFIX}{instance_idx}{JSON_SUFFIX}"
    instance_path = os.path.join(base_dir, instance_filename)
    json_path = os.path.join(base_dir, json_filename)
    
    if not os.path.exists(instance_path):
        raise FileNotFoundError(f"Instance{instance_idx}缺失：{instance_filename}")
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"json{instance_idx}缺失：{json_filename}")
    
    print(f"\n=== 处理实例 {instance_idx} ===")
    print(f"Instance文件：{instance_filename}")
    print(f"JSON文件：{json_filename}")
    
    # 读取参数）
    depot_coords, customer_coords, customer_demands, config = load_param_from_json(json_path)
    print(f"配置：{config['num_trucks']}辆卡车，每车{config['num_drones_per_truck']}架无人机")
    
    # 初始化模型）
    vrp_model = init_vrp_model(depot_coords, customer_coords, customer_demands, config)
    
    # 解析Instance（修改后会打印索引转换信息）
    print(f"\n无人机索引→车辆节点ID转换信息：")
    vehicle_routes, drone_routes = parse_instance_file(
        instance_path,
        num_trucks=config["num_trucks"],
        num_drones_per_truck=config["num_drones_per_truck"]
    )
    print(f"解析完成：{len(vehicle_routes)}条车辆路径，{sum(len(d) for d in drone_routes)}个无人机任务")
    
    vis = Visualization(vrp_model,data_name=str(instance_idx))
        # 调用绘图方法
    vis.plot_solution1(vehicle_routes, drone_routes)
    
    # 先保存图片（缓冲区有数据，正常保存）
    save_filename = f"instance{instance_idx}_visualization.png"
    save_path = os.path.join(base_dir, save_filename)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    
    # 再显示图像（可选，根据需要保留）
    plt.show()
    
    # 最后关闭图像，释放资源
    plt.close()
    print(f"实例{instance_idx}处理完成，图片保存为：{save_filename}")

# -------------------------- 4. 批量处理主函数） --------------------------
def batch_plot_all_instances() -> None:
    print("="*50)
    print("无人机-车辆协同配送路径批量可视化（支持索引转换）")
    print("="*50)
    
    for instance_idx in range(1, TOTAL_INSTANCES + 1):
        try:
            plot_single_instance(instance_idx)
        except Exception as e:
            print(f"❌ 实例{instance_idx}处理失败：{str(e)}")
            print("⚠️ 跳过该实例")
            continue
    
    print(f"\n=== 批量处理结束 ===")
    print(f"图片保存路径：{base_dir}")

if __name__ == "__main__":
    batch_plot_all_instances()
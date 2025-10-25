"""
数据加载模块
"""
import json
import os

def load_data_from_json(json_file_path, verbose=False):
    """
    从JSON文件加载数据集
    返回包含所有参数的字典
    """
    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 提取参数
        params = {
            'num_vehicles': data['the_number_of_trucks'],
            'num_drones_per_vehicle': data['the_number_of_dronescarried_by_each_truck'],
            'vehicle_speed': data['the_speed_of_the_truck'],
            'drone_speed': data['the_speed_of_the_drone'],
            'drone_payload_capacity': data['the_maximum_capacity_of_the_drone'],
            'drone_max_distance': data['the_maximum_distance_of_the_drone'],
            'vehicle_max_distance': data['the_maximum_distance_of_the_truck'],
            'num_customers': data['number_of_nodes'],
            'depot_coords': [data['depot']['x'], data['depot']['y']],
            'customer_coords': [],
            'customer_demands': []
        }
        
        # 提取客户坐标和需求
        for location in data['locations']:
            params['customer_coords'].append([location['x'], location['y']])
            params['customer_demands'].append(location['demand'])
        
        if verbose:
            print(f"成功从 {json_file_path} 加载数据:")
            print(f"  - 车辆数量: {params['num_vehicles']}")
            print(f"  - 每车无人机数量: {params['num_drones_per_vehicle']}")
            print(f"  - 客户数量: {params['num_customers']}")
            print(f"  - 仓库坐标: {params['depot_coords']}")
            print(f"  - 无人机最大载量: {params['drone_payload_capacity']}")
            print(f"  - 无人机最大飞行距离: {params['drone_max_distance']}")
            print(f"  - 车辆最大行驶距离: {params['vehicle_max_distance']}")
        
        return params
        
    except FileNotFoundError:
        print(f"错误: 找不到文件 {json_file_path}")
        return None
    except json.JSONDecodeError as e:
        print(f"错误: JSON文件格式错误 - {e}")
        return None
    except KeyError as e:
        print(f"错误: JSON文件缺少必要的字段 - {e}")
        return None
    except Exception as e:
        print(f"错误: 读取文件时发生未知错误 - {e}")
        return None

def list_available_data_files(data_dir="data"):
    """
    列出可用的数据文件
    """
    if not os.path.exists(data_dir):
        return []
    
    json_files = []
    for file in os.listdir(data_dir):
        if file.endswith('.json'):
            json_files.append(os.path.join(data_dir, file))
    
    return sorted(json_files)

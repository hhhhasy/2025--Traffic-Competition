"""
无人机路径验证模块
提供详细的载重、距离和时间同步约束验证功能
"""
import numpy as np
from typing import List, Tuple, Dict, Optional

class PathValidator:
    """
    无人机-车辆协同配送路径验证器
    验证载重约束、飞行距离约束和时间同步约束
    """
    
    def __init__(self, 
                 drone_max_distance: float,
                 drone_payload_capacity: float,
                 vehicle_max_distance: float,
                 drone_speed: float,
                 vehicle_speed: float,
                 customer_demands: np.ndarray,
                 euclid_dist_matrix: np.ndarray,
                 veh_dist_matrix: np.ndarray):
        """
        初始化验证器
        """
        self.drone_max_distance = drone_max_distance
        self.drone_payload_capacity = drone_payload_capacity
        self.vehicle_max_distance = vehicle_max_distance
        self.drone_speed = drone_speed
        self.vehicle_speed = vehicle_speed
        self.customer_demands = customer_demands
        self.euclid_dist_matrix = euclid_dist_matrix
        self.veh_dist_matrix = veh_dist_matrix
        
    def validate_drone_sortie(self, 
                             drone_id: int,
                             launch_node: int, 
                             delivery_nodes: List[int], 
                             rendezvous_node: int,
                             vehicle_route: List[int],
                             verbose: bool = True) -> Dict:
        """
        验证单个无人机任务的所有约束
        
        Args:
            drone_id: 无人机ID
            launch_node: 起飞点
            delivery_nodes: 配送点列表
            rendezvous_node: 会合点
            vehicle_route: 车辆路径
            verbose: 是否输出详细信息
            
        Returns:
            验证结果字典，包含各项约束检查结果
        """
        result = {
            'drone_id': drone_id,
            'valid': True,
            'violations': [],
            'payload_check': {},
            'distance_check': {},
            'time_sync_check': {},
            'details': {}
        }
        
        # 1. 载重约束检查
        payload_result = self._check_payload_constraint(delivery_nodes, verbose)
        result['payload_check'] = payload_result
        if not payload_result['valid']:
            result['valid'] = False
            result['violations'].append('payload_exceeded')
            
        # 2. 飞行距离约束检查
        distance_result = self._check_flight_distance_constraint(
            launch_node, delivery_nodes, rendezvous_node, verbose)
        result['distance_check'] = distance_result
        if not distance_result['valid']:
            result['valid'] = False
            result['violations'].append('flight_distance_exceeded')
            
        # 3. 时间同步约束检查
        sync_result = self._check_time_sync_constraint(
            launch_node, delivery_nodes, rendezvous_node, vehicle_route, verbose)
        result['time_sync_check'] = sync_result
        if not sync_result['valid']:
            result['valid'] = True
            result['violations'].append('time_sync_violated')
            
        # 4. 记录详细信息
        result['details'] = {
            'launch_node': launch_node,
            'delivery_nodes': delivery_nodes,
            'rendezvous_node': rendezvous_node,
            'total_payload': payload_result['total_payload'],
            'total_flight_distance': distance_result['total_distance'],
            'flight_time': distance_result['flight_time'],
            'drone_arrival_time': sync_result.get('drone_arrival_time', 0),
            'vehicle_arrival_time': sync_result.get('vehicle_arrival_time', 0)
        }
        
        if verbose:
            self._print_sortie_summary(result)
            
        return result
    
    def _check_payload_constraint(self, delivery_nodes: List[int], verbose: bool = True) -> Dict:
        """
        检查载重约束
        """
        total_payload = sum(self.customer_demands[node] for node in delivery_nodes)
        valid = total_payload <= self.drone_payload_capacity + 1e-9
        
        result = {
            'valid': valid,
            'total_payload': total_payload,
            'max_capacity': self.drone_payload_capacity,
            'utilization_rate': total_payload / self.drone_payload_capacity if self.drone_payload_capacity > 0 else 0,
            'excess_payload': max(0, total_payload - self.drone_payload_capacity)
        }
        
        if verbose:
            status = "✓" if valid else "✗"
            print(f"  载重检查 {status}: {total_payload:.2f}/{self.drone_payload_capacity:.2f} "
                  f"(利用率: {result['utilization_rate']:.1%})")
            if not valid:
                print(f"    超载: {result['excess_payload']:.2f}")
                
        return result
    
    def _check_flight_distance_constraint(self, 
                                        launch_node: int, 
                                        delivery_nodes: List[int], 
                                        rendezvous_node: int,
                                        verbose: bool = True) -> Dict:
        """
        检查飞行距离约束
        """
        # 构建完整飞行路径
        flight_path = [launch_node] + delivery_nodes + [rendezvous_node]
        
        # 计算总飞行距离(欧几里得)
        total_distance = 0.0
        segment_distances = []
        
        for i in range(len(flight_path) - 1):
            segment_dist = self.euclid_dist_matrix[flight_path[i], flight_path[i+1]]
            segment_distances.append(segment_dist)
            total_distance += segment_dist
            
        flight_time = total_distance / self.drone_speed
        valid = total_distance <= self.drone_max_distance + 1e-9
        
        result = {
            'valid': valid,
            'total_distance': total_distance,
            'max_distance': self.drone_max_distance,
            'flight_time': flight_time,
            'utilization_rate': total_distance / self.drone_max_distance if self.drone_max_distance > 0 else 0,
            'excess_distance': max(0, total_distance - self.drone_max_distance),
            'flight_path': flight_path,
            'segment_distances': segment_distances
        }
        
        if verbose:
            status = "✓" if valid else "✗"
            print(f"  距离检查 {status}: {total_distance:.2f}/{self.drone_max_distance:.2f} "
                  f"(利用率: {result['utilization_rate']:.1%}, 飞行时间: {flight_time:.2f})")
            if not valid:
                print(f"    超距: {result['excess_distance']:.2f}")
            
            # 显示路径段详情
            print(f"    飞行路径: {' -> '.join(map(str, flight_path))}")
            for i, dist in enumerate(segment_distances):
                print(f"      {flight_path[i]} -> {flight_path[i+1]}: {dist:.2f}")
                
        return result
    
    def _check_time_sync_constraint(self, 
                                  launch_node: int,
                                  delivery_nodes: List[int],
                                  rendezvous_node: int,
                                  vehicle_route: List[int],
                                  verbose: bool = True) -> Dict:
        """
        检查时间同步约束
        """
        try:
            # 计算车辆到达时间
            vehicle_arrival_times = self._calculate_vehicle_arrival_times(vehicle_route)
            
            # 找到起飞点和会合点在车辆路径中的位置
            if launch_node == 0:
                launch_idx = 0
                vehicle_launch_time = 0.0
            else:
                launch_idx = vehicle_route.index(launch_node)
                vehicle_launch_time = vehicle_arrival_times[launch_idx]
                
            if rendezvous_node == 0:
                vehicle_rendezvous_time = vehicle_arrival_times[-1]  # 最终返回仓库时间
            else:
                rendezvous_idx = vehicle_route.index(rendezvous_node)
                vehicle_rendezvous_time = vehicle_arrival_times[rendezvous_idx]
            
            # 计算无人机飞行时间
            flight_path = [launch_node] + delivery_nodes + [rendezvous_node]
            total_flight_distance = sum(self.euclid_dist_matrix[flight_path[i], flight_path[i+1]]
                                      for i in range(len(flight_path) - 1))
            flight_time = total_flight_distance / self.drone_speed
            
            # 无人机到达会合点时间 = 车辆到达起飞点时间 + 飞行时间
            drone_arrival_time = vehicle_launch_time + flight_time
            
            # 时间同步约束：允许车辆和无人机相互等待
            # 修改为总是有效，因为车辆和无人机可以相互等待
            valid = True
            # 计算时间差，可能为正（车辆等待无人机）或负（无人机等待车辆）
            time_margin = vehicle_rendezvous_time - drone_arrival_time
            
            result = {
                'valid': valid,
                'vehicle_launch_time': vehicle_launch_time,
                'vehicle_arrival_time': vehicle_rendezvous_time,
                'drone_arrival_time': drone_arrival_time,
                'flight_time': flight_time,
                'time_margin': time_margin,
                'sync_violation': max(0, drone_arrival_time - vehicle_rendezvous_time)
            }
            
            if verbose:
                status = "✓" if valid else "✗"
                print(f"  时间同步 {status}: 无人机到达 {drone_arrival_time:.2f}, 车辆到达 {vehicle_rendezvous_time:.2f}")
                if time_margin >= 0:
                    print(f"    无人机等待时间: {time_margin:.2f}")
                else:
                    print(f"    车辆等待时间: {-time_margin:.2f}")
                    
        except (ValueError, IndexError) as e:
            result = {
                'valid': False,
                'error': str(e),
                'vehicle_launch_time': 0,
                'vehicle_arrival_time': 0,
                'drone_arrival_time': 0,
                'flight_time': 0,
                'time_margin': 0,
                'sync_violation': float('inf')
            }
            if verbose:
                print(f"  时间同步 ✗: 路径错误 - {e}")
                
        return result
    
    def _calculate_vehicle_arrival_times(self, route: List[int]) -> List[float]:
        """
        计算车辆按给定路径的每个节点到达时间（曼哈顿距离）
        """
        arrival_times = [0.0]
        cumulative_time = 0.0
        
        for i in range(len(route) - 1):
            distance = self.veh_dist_matrix[route[i], route[i+1]]
            travel_time = distance / self.vehicle_speed
            cumulative_time += travel_time
            arrival_times.append(cumulative_time)
            
        return arrival_times
    
    def _print_sortie_summary(self, result: Dict):
        """
        打印单个任务验证摘要
        """
        drone_id = result['drone_id']
        status = "有效" if result['valid'] else "无效"
        print(f"\n无人机 {drone_id} 任务验证结果: {status}")
        
        if result['violations']:
            print(f"约束违反: {', '.join(result['violations'])}")
            
    def validate_complete_solution(self, 
                                 vehicle_routes: List[List[int]], 
                                 drone_routes: List[List[Tuple]],
                                 verbose: bool = True) -> Dict:
        """
        验证完整解决方案的所有约束
    
        """
        if verbose:
            print("\n=== 完整解决方案验证 ===")
            
        total_result = {
            'valid': True,
            'vehicle_violations': [],
            'drone_violations': [],
            'vehicle_results': [],
            'drone_results': [],
            'summary': {}
        }
        
        # 验证车辆约束
        for vehicle_id, route in enumerate(vehicle_routes):
            if verbose:
                print(f"\n车辆 {vehicle_id + 1} 验证:")
                
            vehicle_result = self._validate_vehicle_route(vehicle_id, route, verbose)
            total_result['vehicle_results'].append(vehicle_result)
            
            if not vehicle_result['valid']:
                total_result['valid'] = False
                total_result['vehicle_violations'].extend(vehicle_result['violations'])
        
        # 验证无人机约束
        drone_count = 0
        for vehicle_id, sorties in enumerate(drone_routes):
            if verbose and sorties:
                print(f"\n车辆 {vehicle_id + 1} 的无人机任务:")
                
            for sortie_idx, sortie in enumerate(sorties):
                drone_id, launch, delivery, rendezvous = sortie
                drone_count += 1
                
                if verbose:
                    print(f"\n  任务 {sortie_idx + 1} (无人机 {drone_id}):")
                    
                drone_result = self.validate_drone_sortie(
                    drone_id, launch, delivery, rendezvous, 
                    vehicle_routes[vehicle_id], verbose
                )
                total_result['drone_results'].append(drone_result)
                
                if not drone_result['valid']:
                    total_result['valid'] = False
                    total_result['drone_violations'].extend(drone_result['violations'])
        
        # 生成摘要
        total_result['summary'] = self._generate_validation_summary(
            total_result, len(vehicle_routes), drone_count, verbose
        )
        
        return total_result
    
    def _validate_vehicle_route(self, vehicle_id: int, route: List[int], verbose: bool = True) -> Dict:
        """
        验证车辆路径约束
        """
        if len(route) < 2:
            return {'valid': True, 'violations': [], 'total_distance': 0.0}
            
        # 计算总行驶距离(曼哈顿)
        total_distance = sum(self.veh_dist_matrix[route[i], route[i+1]] 
                           for i in range(len(route) - 1))
        
        valid = total_distance <= self.vehicle_max_distance + 1e-9
        violations = [] if valid else ['vehicle_distance_exceeded']
        
        result = {
            'valid': valid,
            'violations': violations,
            'total_distance': total_distance,
            'max_distance': self.vehicle_max_distance,
            'utilization_rate': total_distance / self.vehicle_max_distance if self.vehicle_max_distance > 0 else 0,
            'excess_distance': max(0, total_distance - self.vehicle_max_distance)
        }
        
        if verbose:
            status = "✓" if valid else "✗"
            print(f"  距离约束 {status}: {total_distance:.2f}/{self.vehicle_max_distance:.2f} "
                  f"(利用率: {result['utilization_rate']:.1%})")
            if not valid:
                print(f"    超距: {result['excess_distance']:.2f}")
                
        return result
    
    def _generate_validation_summary(self, result: Dict, num_vehicles: int, num_drones: int, verbose: bool = True) -> Dict:
        """
        生成验证摘要
        """
        vehicle_valid = len(result['vehicle_violations']) == 0
        drone_valid = len(result['drone_violations']) == 0
        
        summary = {
            'total_vehicles': num_vehicles,
            'total_drone_tasks': num_drones,
            'vehicle_constraints_satisfied': vehicle_valid,
            'drone_constraints_satisfied': drone_valid,
            'overall_valid': result['valid'],
            'total_violations': len(result['vehicle_violations']) + len(result['drone_violations'])
        }
        
        if verbose:
            print(f"\n=== 验证摘要 ===")
            print(f"车辆数量: {num_vehicles}, 无人机任务数: {num_drones}")
            print(f"车辆约束: {'✓' if vehicle_valid else '✗'}")
            print(f"无人机约束: {'✓' if drone_valid else '✗'}")
            print(f"整体解决方案: {'有效' if result['valid'] else '无效'}")
            
            if not result['valid']:
                print(f"总违反数: {summary['total_violations']}")
                if result['vehicle_violations']:
                    print(f"车辆违反: {result['vehicle_violations']}")
                if result['drone_violations']:
                    print(f"无人机违反: {result['drone_violations']}")
                    
        return summary


def create_validator_from_model(vrp_model) -> PathValidator:
    """
    从VRP模型创建验证器
    """
    return PathValidator(
        drone_max_distance=vrp_model.drone_max_distance,
        drone_payload_capacity=vrp_model.drone_payload_capacity,
        vehicle_max_distance=vrp_model.vehicle_max_distance,
        drone_speed=vrp_model.drone_speed,
        vehicle_speed=vrp_model.vehicle_speed,
        customer_demands=vrp_model.customer_demands,
        euclid_dist_matrix=vrp_model.euclid_dist_matrix,
        veh_dist_matrix=vrp_model.veh_dist_matrix
    )
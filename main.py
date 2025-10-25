"""
主函数
进行ALNS搜索 加入并行技术
"""
import argparse
import os
import math
import time
from data_loader import load_data_from_json
from vrp_model import Vrp
from visualization import Visualization
import concurrent.futures
import warnings
warnings.filterwarnings("ignore", message="KMeans is known to have a memory leak on Windows with MKL")

def process_dataset(data_path, iterations, gamma, customers):
    """处理单个数据集并返回结果"""
    # 检查数据文件是否存在
    if not os.path.exists(data_path):
        print(f"错误: 数据文件 {data_path} 不存在")
        return None
    
    # 从JSON文件加载数据
    print(f"正在从 {data_path} 加载数据...")
    data_params = load_data_from_json(data_path)
    
    if data_params is None:
        print("数据加载失败，跳过该数据集")
        return None
    
    # 处理客户数量
    total_customers = data_params['num_customers'] - 1  # 减1是因为JSON中的number_of_nodes包含了仓库
    if customers is not None:
        if customers > total_customers:
            print(f"警告: 指定的客户数量({customers})超过数据集中的客户数量({total_customers})")
            print(f"将使用数据集中的所有客户({total_customers})")
            num_customers = total_customers
        elif customers <= 0:
            print(f"错误: 客户数量必须大于0，当前指定: {customers}")
            return None
        else:
            num_customers = customers
            print(f"使用指定的客户数量: {num_customers} (数据集总共有{total_customers}个客户)")
    else:
        num_customers = total_customers
        print(f"使用数据集中的所有客户: {num_customers}")
    
    # 截取指定数量的客户数据
    customer_coords = data_params['customer_coords'][:num_customers]
    customer_demands = data_params['customer_demands'][:num_customers]
    
    # 创建VRP模型实例
    vrp_model = Vrp(
        num_customers=num_customers,
        num_vehicles=data_params['num_vehicles'],
        num_drones_per_vehicle=data_params['num_drones_per_vehicle'],
        vehicle_speed=data_params['vehicle_speed'],
        drone_speed=data_params['drone_speed'],
        drone_payload_capacity=data_params['drone_payload_capacity'],
        drone_max_distance=data_params['drone_max_distance'],
        vehicle_max_distance=data_params['vehicle_max_distance'],
        depot_coords=data_params['depot_coords'],
        customer_coords=customer_coords,
        customer_demands=customer_demands
    )

    # 创建可视化对象
    visualizer = Visualization(vrp_model)

    print("生成初始解决方案...")
    initial_vehicle_routes, initial_drone_routes, initial_time = vrp_model.generate_solution()

    print("可视化初始解...")
    # visualizer.plot_initial_solution(initial_vehicle_routes, initial_drone_routes)

    if initial_time == float('inf'):
        print("\n未能生成有效的初始解，跳过该数据集。")
        return None

    # 动态设置初始温度
    init_v, init_d, init_t = vrp_model.generate_solution()
    if init_t == float('inf'):
        print("⚠️  初始解无效，跳过")
        return None

    # 动态初始温度
    dynamic_T0 = -(init_t * 0.05) / math.log(0.3) * 1.2

    data_name = os.path.splitext(os.path.basename(data_path))[0]

    print(f"ALNS 优化中（{1000000:,} 轮，gamma={0.992}，T0={dynamic_T0:.2f}）...")
    dynamic_T0 = -(initial_time * 0.05) / math.log(0.3) if initial_time > 0 else 0.01
    print(f"\n动态计算的初始温度 T0: {dynamic_T0:.4f}")

    print(f"\n对数据集 {data_name} 进行 ALNS 优化迭代 (迭代次数: {iterations})... ")
    best_vehicle_routes, best_drone_routes, best_time = vrp_model.local_search_parallel(
        initial_routes=initial_vehicle_routes,
        initial_drones=initial_drone_routes,
        iterations=iterations,
        T0=dynamic_T0,
        gamma=gamma
    )

    print(f"\n优化完成，最终最优时间：{best_time:.2f} 单位时间")
    validation_result = vrp_model.validate_solution(best_vehicle_routes, best_drone_routes, verbose=True)
    visualizer.print_solution_details(best_vehicle_routes, best_drone_routes)
    # visualizer.plot_solution(best_vehicle_routes, best_drone_routes)
    
    # 输出配送方案文件
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    
    
    # 保存初始解，文件名包含迭代次数
    initial_file = f"{data_name}_initial_iter_{iterations}_{timestamp}.txt"
    vrp_model.print_solution_details(initial_vehicle_routes, initial_drone_routes, initial_file)
    print(f"\n初始解已保存至: {initial_file}")

    # 保存最优解，文件名包含迭代次数
    best_file = f"{data_name}_best_iter_{iterations}_{timestamp}.txt"
    vrp_model.print_solution_details(best_vehicle_routes, best_drone_routes, best_file)
    print(f"无人机起降点为车辆路径索引形式最优解已保存至: {best_file}")
    
    # 保存最优解（客户编号形式），文件名包含迭代次数
    bestpoint_file = f"{data_name}_bestpoint_iter_{iterations}_{timestamp}.txt"
    vrp_model.print_solution_details1(best_vehicle_routes, best_drone_routes, bestpoint_file)
    print(f"无人机起降点为客户编号形式最优解已保存至: {bestpoint_file}")
    
    print(f"\n=== 对比汇总 ===")
    print(f"初始解总时间: {initial_time:.2f}")
    print(f"最优解总时间: {best_time:.2f}")
    print(f"优化提升: {(initial_time - best_time) / initial_time * 100:.1f}%")
    
    return {
        'data_name': data_name,
        'iterations': iterations,
        'initial_time': initial_time,
        'best_time': best_time,
        'improvement': (initial_time - best_time) / initial_time * 100 if initial_time > 0 else 0
    }

def main():
    # 设置命令行参数
    parser = argparse.ArgumentParser(description='多车辆与多无人机协同配送问题求解')
    # 移除了--data和--iterations参数，因为我们将自动处理多个数据集和迭代次数
    parser.add_argument('--gamma', '-g', type=float, default=0.999,
                       help='模拟退火温度衰减系数 (默认: 0.995)')
    parser.add_argument('--customers', '-c', type=int, default=None,
                       help='指定客户数量 (默认: 使用数据集中的所有客户)')
    parser.add_argument('--data-dir', '-dir', type=str, default='data',
                       help='数据集目录 (默认: data)')
    parser.add_argument('--max-workers', type=int, default=8,
                   help='线程池最大工作线程数')
    
    args = parser.parse_args()
    
    # 定义要处理的数据集编号（1到10）
    dataset_numbers = range(1, 11)  # 1到10
    
    # 定义要运行的迭代次数
    iterations_list = [1000000]  # 100万, 200万, 500万, 1000万
    
    # 存储所有结果用于最终汇总
    all_results = []
    
    # 遍历所有数据集
    tasks = []
    for dataset_num in dataset_numbers:
        data_path = os.path.join(args.data_dir, f"{dataset_num}.json")
        print(f"\n{'='*50}")
        print(f"开始处理数据集: {dataset_num}")
        print(f"{'='*50}\n")
        
        # 对每个数据集运行不同的迭代次数
        for iterations in iterations_list:
           tasks.append((data_path, iterations, args.gamma, args.customers))
    
    # 使用线程池并行处理所有任务
    print(f"\n开始并行处理 {len(tasks)} 个任务...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        future_to_task = {
            executor.submit(process_dataset, data_path, iterations, gamma, customers): 
            (data_path, iterations) 
            for data_path, iterations, gamma, customers in tasks
        }
        
        for future in concurrent.futures.as_completed(future_to_task):
            data_path, iterations = future_to_task[future]
            dataset_name = os.path.splitext(os.path.basename(data_path))[0]
            
            try:
                result = future.result()
                if result:
                    all_results.append(result)
                    print(f"\n完成: 数据集 {dataset_name}, 迭代次数 {iterations}")
                else:
                    print(f"\n失败: 数据集 {dataset_name}, 迭代次数 {iterations}")
            except Exception as e:
                print(f"\n异常: 数据集 {dataset_name}, 迭代次数 {iterations}, 错误: {e}")
                
    
    # 打印所有结果汇总
    print(f"\n{'='*60}")
    print("所有数据集和迭代次数的处理结果汇总")
    print(f"{'='*60}")
    print(f"{'数据集':<10} {'迭代次数':<10} {'初始时间':<10} {'最优时间':<10} {'优化提升(%)':<15}")
    print("-"*60)
    for result in all_results:
        print(f"{result['data_name']:<10} {result['iterations']:<10} {result['initial_time']:<10.2f} {result['best_time']:<10.2f} {result['improvement']:<15.2f}")
    
    # 保存汇总结果到文件
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    summary_file = f"summary_results_{timestamp}.txt"
    with open(summary_file, 'w') as f:
        f.write("所有数据集和迭代次数的处理结果汇总\n")
        f.write(f"生成时间: {timestamp}\n")
        f.write("="*60 + "\n")
        f.write(f"{'数据集':<10} {'迭代次数':<10} {'初始时间':<10} {'最优时间':<10} {'优化提升(%)':<15}\n")
        f.write("-"*60 + "\n")
        for result in all_results:
            f.write(f"{result['data_name']:<10} {result['iterations']:<10} {result['initial_time']:<10.2f} {result['best_time']:<10.2f} {result['improvement']:<15.2f}\n")
    
    print(f"\n汇总结果已保存至: {summary_file}")

if __name__ == "__main__":
    main()

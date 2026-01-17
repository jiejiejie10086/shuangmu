import os

# 输入文件夹路径
input_folder = r"D:/NUDT_Item/Anti-UAV/Data/2025_12_27/rtk（real）"
# 设定的列数（从1开始计数）
target_column = 10  # 第10列是海拔高度；第3列是维度；第5列是经度
# 用于判定的值，最大值与最小值差值的绝对值
threshold = 0.03

# 遍历所有文件夹和文件
print("开始检测RTK数据...")
print(f"输入文件夹: {input_folder}")
print(f"目标列(1-based): {target_column}（海拔高度，单位：米）")
print(f"阈值: {threshold}（米）")
print("=" * 60)

total_files = 0
error_files = 0
first_line_processed = False

for root, dirs, files in os.walk(input_folder):
    for file in files:
        if file.endswith('.log'):
            total_files += 1
            file_path = os.path.join(root, file)
            column_values = []
            
            # 读取文件内容
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        line = line.strip()
                        if line.startswith('$GNGGA'):
                            parts = line.split(',')
                            # 列数从1开始计数，所以需要减1
                            zero_based_column = target_column - 1
                            
                            # 打印第一次处理的第一行数据详情
                            if not first_line_processed:
                                first_line_processed = True
                                print(f"\n📋 第一次处理的数据行详情:")
                                print(f"   文件路径: {file_path}")
                                print(f"   完整行内容: {line}")
                                print(f"   列数: {len(parts)}")
                                print(f"   各列值:")
                                for i, part in enumerate(parts):
                                    print(f"     列{i+1}: '{part}'")
                                print(f"   目标列(1-based): {target_column}")
                                if len(parts) > zero_based_column:
                                    print(f"   目标列值: '{parts[zero_based_column]}'")
                                print("=" * 60)
                            
                            if len(parts) > zero_based_column:
                                # 检查该列是否有值
                                if parts[zero_based_column]:
                                    try:
                                        value = float(parts[zero_based_column])
                                        column_values.append(value)
                                    except ValueError:
                                        continue
            except Exception as e:
                print(f"读取文件失败: {file_path}, 错误: {e}")
                continue
            
            # 检查最大值和最小值的差值
            if len(column_values) > 1:
                max_value = max(column_values)
                min_value = min(column_values)
                diff = abs(max_value - min_value)
                
                if diff >= threshold:
                    error_files += 1
                    print(f"\n⚠️  错误文件: {file_path}")
                    print(f"   文件名: {file}")
                    print(f"   最大值: {max_value:.6f}")
                    print(f"   最小值: {min_value:.6f}")
                    print(f"   差值: {diff:.6f}")
                    print(f"   阈值: {threshold}")
                    print("=" * 60)

print(f"\n检测完成!")
print(f"总文件数: {total_files}")
print(f"错误文件数: {error_files}")
print(f"错误率: {error_files/total_files*100:.2f}%" if total_files > 0 else "无文件检测")
print("=" * 60)
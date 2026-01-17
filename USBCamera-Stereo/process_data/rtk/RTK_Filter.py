import os

# 输入文件夹路径
input_folder = r"D:\NUDT_Item\Anti-UAV\Data\2025_12_27\test\rtk"

# 遍历所有文件夹和文件
print("开始筛选RTK数据...")
print(f"输入文件夹: {input_folder}")
print("筛选条件: 定位质量=4, HDOP=0.4, 差分延迟=1.0, 保留卫星数量最多的行")
print("=" * 80)

total_files = 0
processed_files = 0

for root, dirs, files in os.walk(input_folder):
    for file in files:
        if file.endswith('.log'):
            total_files += 1
            file_path = os.path.join(root, file)
            filtered_lines = []
            max_satellites = 0
            
            # 第一次遍历：筛选符合条件的行，并找出最大卫星数量
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line.startswith('$GNGGA'):
                        parts = line.split(',')
                        if len(parts) >= 15:
                            try:
                                # 定位质量指示符（第7列）
                                fix_quality = int(parts[6])
                                # 用于解算的卫星数量（第8列）
                                satellites = int(parts[7]) if parts[7] else 0
                                # 水平精度因子（第9列）
                                hdop = float(parts[8]) if parts[8] else 0.0
                                # 差分延迟（第14列）
                                differential_age = float(parts[13]) if parts[13] else 0.0
                                
                                # 筛选条件：定位质量=4, HDOP=0.4, 差分延迟=1.0
                                if fix_quality == 4 and abs(hdop - 0.4) < 0.01 and abs(differential_age - 1.0) < 0.01:
                                    filtered_lines.append((line, satellites))
                                    max_satellites = max(max_satellites, satellites)
                            except ValueError:
                                continue
            
            # 第二次筛选：保留卫星数量最多的行
            final_lines = [line for line, satellites in filtered_lines if satellites == max_satellites]
            
            # 覆盖原有文件
            if final_lines:
                with open(file_path, 'w', encoding='utf-8') as f:
                    for line in final_lines:
                        f.write(line + '\n')
                processed_files += 1
                print(f"✅ 处理文件: {file_path}")
                print(f"   原始行数量: {len(filtered_lines)} (符合条件)")
                print(f"   最大卫星数量: {max_satellites}")
                print(f"   保留行数量: {len(final_lines)}")
                print("=" * 80)
            else:
                print(f"❌ 跳过文件: {file_path}")
                print(f"   没有符合条件的行")
                print("=" * 80)

print(f"\n筛选完成!")
print(f"总文件数: {total_files}")
print(f"处理文件数: {processed_files}")
print("=" * 80)
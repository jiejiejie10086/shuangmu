import os
import numpy as np

input_folder  = r"D:\NUDT_Item\Anti-UAV\Data\2025_12_27\test\rtk"
output_folder = r"D:\NUDT_Item\Anti-UAV\Data\2025_12_27\test"

if not os.path.exists(output_folder):
    os.makedirs(output_folder)

def dms_to_deg(dms):
    degrees = int(dms / 100)
    minutes = dms - degrees * 100
    return degrees + minutes / 60

output_lines = []
output_lines.append("CPs=[")

# 遍历所有子文件夹
for root, dirs, files in os.walk(input_folder):
    if root == input_folder:
        continue
    
    folder_name = os.path.basename(root)
    output_lines.append(f"% {folder_name}")
    
    for file in files:
        if file.endswith('.txt') or file.endswith('.log'):
            file_path = os.path.join(root, file)
            file_name = os.path.splitext(file)[0]
            data = []
            
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line.startswith('$GNGGA'):
                        parts = line.split(',')
                        if len(parts) >= 15:
                            try:
                                lat_dms = float(parts[2]) if parts[2] else 0.0
                                lon_dms = float(parts[4]) if parts[4] else 0.0
                                alt = float(parts[9]) if parts[9] else 0.0
                                geoid = float(parts[11]) if parts[11] else 0.0
                                data.append([lat_dms, lon_dms, alt, geoid])
                            except ValueError:
                                continue
            
            if data:
                data_array = np.array(data)
                avg_lat_dms = np.mean(data_array[:, 0])
                avg_lon_dms = np.mean(data_array[:, 1])
                avg_alt = np.mean(data_array[:, 2])
                avg_geoid = np.mean(data_array[:, 3])
                
                avg_lat_deg = dms_to_deg(avg_lat_dms)
                avg_lon_deg = dms_to_deg(avg_lon_dms)
                total_height = avg_alt + avg_geoid
                
                line = f"{avg_lat_deg:.8f} {avg_lon_deg:.8f} {total_height:.3f}  % {file_name}"
                output_lines.append(line)
    
    output_lines.append("")

output_lines.append("]")

output_file = os.path.join(output_folder, "RTK_Results.txt")
with open(output_file, 'w', encoding='utf-8') as f:
    f.write('\n'.join(output_lines))
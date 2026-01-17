import numpy as np
import cv2
import json

"""
相机标定脚本
读取rtk_and_pix.json文件中的数据
分别处理左右相机的共点和特有点
输出含所有标定参数的.json文件
"""

# 输入数据：导入库下方可以添加输入数据，或通过命令行参数指定输入文件
INPUT_JSON = "rtk_and_pix.json"
OUTPUT_JSON = "calibration_results.json"

# 图像尺寸（假设为1920x1080）
DEFAULT_IMAGE_SIZE = (1920, 1080)


def lla2ned(lla, ref_lla):
    """将经纬高坐标转换为NED坐标系"""
    lat_rad = np.radians(lla[0])
    lon_rad = np.radians(lla[1])
    ref_lat_rad = np.radians(ref_lla[0])
    ref_lon_rad = np.radians(ref_lla[1])

    # WGS84椭球参数
    a = 6378137.0  # 长半轴
    e2 = 0.00669437999014  # 第一偏心率平方

    # 子午圈曲率半径
    N = a / np.sqrt(1 - e2 * np.sin(lat_rad) ** 2)
    N_ref = a / np.sqrt(1 - e2 * np.sin(ref_lat_rad) ** 2)

    # 转换为ECEF
    x = (N + lla[2]) * np.cos(lat_rad) * np.cos(lon_rad)
    y = (N + lla[2]) * np.cos(lat_rad) * np.sin(lon_rad)
    z = (N * (1 - e2) + lla[2]) * np.sin(lat_rad)

    # 参考点ECEF
    x_ref = (N_ref + ref_lla[2]) * np.cos(ref_lat_rad) * np.cos(ref_lon_rad)
    y_ref = (N_ref + ref_lla[2]) * np.cos(ref_lat_rad) * np.sin(ref_lon_rad)
    z_ref = (N_ref * (1 - e2) + ref_lla[2]) * np.sin(ref_lat_rad)

    # ECEF到NED的旋转矩阵
    R = np.array([
        [-np.sin(ref_lat_rad) * np.cos(ref_lon_rad), -np.sin(ref_lat_rad) * np.sin(ref_lon_rad), np.cos(ref_lat_rad)],
        [-np.sin(ref_lon_rad), np.cos(ref_lon_rad), 0],
        [-np.cos(ref_lat_rad) * np.cos(ref_lon_rad), -np.cos(ref_lat_rad) * np.sin(ref_lon_rad), -np.sin(ref_lat_rad)]
    ])

    # NED坐标
    ned = R @ np.array([x - x_ref, y - y_ref, z - z_ref])
    return ned


def find_common_points(left_rtk, right_rtk, tolerance=1e-6):
    """查找左右相机控制点中的共点
    Args:
        left_rtk: 左相机控制点RTK数据
        right_rtk: 右相机控制点RTK数据
        tolerance: 坐标匹配容差
    Returns:
        common_points: 共点列表
        left_unique: 左相机特有点
        right_unique: 右相机特有点
        left_common_indices: 左相机中共点的索引
        right_common_indices: 右相机中共点的索引
    """
    left_rtk_set = set(tuple(np.round(pt, 6)) for pt in left_rtk)
    right_rtk_set = set(tuple(np.round(pt, 6)) for pt in right_rtk)
    
    # 共点
    common_points = list(left_rtk_set.intersection(right_rtk_set))
    
    # 特有点
    left_unique = list(left_rtk_set - right_rtk_set)
    right_unique = list(right_rtk_set - left_rtk_set)
    
    # 查找共点在原始列表中的索引
    left_common_indices = []
    right_common_indices = []
    
    for pt in common_points:
        # 找到左相机中对应的索引
        for i, left_pt in enumerate(left_rtk):
            if np.allclose(np.round(left_pt, 6), pt, atol=tolerance):
                left_common_indices.append(i)
                break
        
        # 找到右相机中对应的索引
        for i, right_pt in enumerate(right_rtk):
            if np.allclose(np.round(right_pt, 6), pt, atol=tolerance):
                right_common_indices.append(i)
                break
    
    return {
        "common_points": np.array(common_points),
        "left_unique": np.array(left_unique),
        "right_unique": np.array(right_unique),
        "left_common_indices": left_common_indices,
        "right_common_indices": right_common_indices
    }


def calibrate_camera(CPs, pixel_rc, platform_vertices_lla, image_size):
    """相机标定函数
    Args:
        CPs: 控制点RTK数据
        pixel_rc: 像素坐标
        platform_vertices_lla: 平台顶点
        image_size: 图像尺寸
    Returns:
        calibration_result: 标定结果字典
    """
    # 将顶点转换到以左相机为原点的NED坐标系
    ned_vertices = np.zeros((3, 3))
    for i in range(3):
        ned_vertices[i, :] = lla2ned(platform_vertices_lla[i, :], platform_vertices_lla[0, :])
    
    # 建立平台坐标系
    # X轴：从左相机指向右相机
    x_axis = ned_vertices[1, :] - ned_vertices[0, :]
    x_axis = x_axis / np.linalg.norm(x_axis)
    
    # Z轴：从左相机指向顶点3，并正交化
    z_temp = ned_vertices[2, :] - ned_vertices[0, :]
    z_axis = z_temp - np.dot(z_temp, x_axis) * x_axis
    z_axis = z_axis / np.linalg.norm(z_axis)
    
    # Y轴：通过叉积得到
    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis / np.linalg.norm(y_axis)
    
    # 构建从NED到平台坐标系的旋转矩阵
    R_ned_to_platform = np.vstack([y_axis, x_axis, z_axis])
    
    # 准备标定数据
    object_points = []
    image_points = []
    
    for i in range(len(CPs)):
        # 计算控制点在平台坐标系中的坐标（世界坐标）
        ned_point = lla2ned(CPs[i, :], platform_vertices_lla[0, :])
        platform_point = R_ned_to_platform @ ned_point
        object_points.append(platform_point)
        
        # 对应的像素坐标
        pixel_point = pixel_rc[i, :]
        image_points.append(pixel_point)
    
    # 将列表转换为OpenCV所需的格式
    object_points = np.array(object_points, dtype=np.float32)
    image_points = np.array(image_points, dtype=np.float32)
    
    # 提供初始相机矩阵猜测
    fx_guess = 2.0 * image_size[0]
    fy_guess = 2.0 * image_size[1]
    cx_guess = image_size[0] * 0.5
    cy_guess = image_size[1] * 0.5
    
    initial_camera_matrix = np.array([
        [fx_guess, 0, cx_guess],
        [0, fy_guess, cy_guess],
        [0, 0, 1]
    ], dtype=np.float32)
    
    # 定义标定标志
    flags = (
        cv2.CALIB_USE_INTRINSIC_GUESS |  # 使用初始猜测
        cv2.CALIB_RATIONAL_MODEL |      # 使用完整的径向畸变模型（k1-k3）
        cv2.CALIB_FIX_K4 |              # 固定更高阶畸变系数
        cv2.CALIB_FIX_K5 |
        cv2.CALIB_FIX_K6                # 固定k6，只使用k1-k3
    )
    
    # 执行标定
    retval, camera_matrix, distortion_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        [object_points],  # 世界坐标，需要是列表格式
        [image_points],  # 像素坐标，需要是列表格式
        image_size,      # 图像尺寸
        initial_camera_matrix,  # 初始相机矩阵
        None,            # 初始畸变系数
        flags=flags      # 优化标志
    )
    
    # 计算重投影误差并进行异常值检测
    errors = []
    for i in range(len(object_points)):
        # 将世界坐标投影到图像平面
        img_points_proj, _ = cv2.projectPoints(
            object_points[i:i+1], rvecs[0], tvecs[0], camera_matrix, distortion_coeffs
        )
        # 计算投影误差
        error = cv2.norm(image_points[i], img_points_proj[0][0], cv2.NORM_L2)
        errors.append(error)
    
    # 检测异常值，使用3σ准则
    errors = np.array(errors)
    mean_error_initial = np.mean(errors)
    std_error = np.std(errors)
    threshold = 3 * std_error  # 3σ准则
    
    # 筛选正常点
    valid_indices = np.where(errors < threshold)[0]
    
    # 如果有异常值，重新进行标定
    if len(valid_indices) < len(object_points):
        # 选择有效点
        valid_object_points = object_points[valid_indices]
        valid_image_points = image_points[valid_indices]
        
        # 重新执行标定
        retval, camera_matrix, distortion_coeffs, rvecs, tvecs = cv2.calibrateCamera(
            [valid_object_points],  # 筛选后的世界坐标
            [valid_image_points],  # 筛选后的像素坐标
            image_size,      # 图像尺寸
            initial_camera_matrix,  # 初始相机矩阵
            None,            # 初始畸变系数
            flags=flags      # 优化标志
        )
        
        # 重新计算重投影误差
        total_error = 0
        for i in range(len(valid_object_points)):
            img_points_proj, _ = cv2.projectPoints(
                valid_object_points[i:i+1], rvecs[0], tvecs[0], camera_matrix, distortion_coeffs
            )
            error = cv2.norm(valid_image_points[i], img_points_proj[0][0], cv2.NORM_L2)
            total_error += error
        
        mean_error = total_error / len(valid_object_points)
    else:
        # 没有异常值，使用初始结果
        mean_error = mean_error_initial
    
    # 将旋转向量转换为旋转矩阵
    R, _ = cv2.Rodrigues(rvecs[0])
    
    # 提取内参
    fx = camera_matrix[0, 0]
    fy = camera_matrix[1, 1]
    cx = camera_matrix[0, 2]
    cy = camera_matrix[1, 2]
    
    # 提取畸变系数（只保留前5个：k1, k2, p1, p2, k3）
    distortion = distortion_coeffs[0][:5].tolist()
    
    # 整理结果
    calibration_result = {
        "calibration_success": bool(retval),
        "image_size": image_size,
        "intrinsic_matrix": camera_matrix.tolist(),
        "distortion_coeffs": distortion,
        "rotation_vector": rvecs[0].tolist(),
        "rotation_matrix": R.tolist(),
        "translation_vector": tvecs[0].tolist(),
        "focal_length": {
            "fx": float(fx),
            "fy": float(fy)
        },
        "principal_point": {
            "cx": float(cx),
            "cy": float(cy)
        },
        "mean_reprojection_error": float(mean_error),
        "initial_mean_reprojection_error": float(mean_error_initial),
        "outliers_detected": len(errors) - len(valid_indices),
        "valid_points_used": len(valid_indices),
        "total_points": len(errors),
        "platform_to_ned_rotation": R_ned_to_platform.tolist(),
        "ned_vertices": ned_vertices.tolist(),
        "object_points": object_points.tolist(),
        "image_points": image_points.tolist(),
        "reprojection_errors": errors.tolist(),
        "valid_indices": valid_indices.tolist()
    }
    
    return calibration_result


def main():
    """相机标定主函数"""
    print("=== 开始相机标定 ===")
    
    # Step 1: 读取rtk_and_pix.json文件数据
    print(f"读取输入文件: {INPUT_JSON}")
    with open(INPUT_JSON, 'r') as f:
        data = json.load(f)
    
    # 提取数据
    left_data = data['left_camera']
    right_data = data['right_camera']
    platform_data = data['platform']
    
    # 提取左右相机数据
    left_CPs = np.array(left_data['control_points_rtk'])  # 左相机控制点RTK数据
    left_pixel_rc = np.array(left_data['drone_pixel_coordinates'])  # 左相机像素坐标
    
    right_CPs = np.array(right_data['control_points_rtk'])  # 右相机控制点RTK数据
    right_pixel_rc = np.array(right_data['drone_pixel_coordinates'])  # 右相机像素坐标
    
    # 平台顶点数据
    platform_vertices_lla = np.array(platform_data['vertices_lla'])
    
    print(f"左相机控制点数量: {len(left_CPs)}")
    print(f"右相机控制点数量: {len(right_CPs)}")
    print(f"平台顶点数量: {len(platform_vertices_lla)}")
    
    # Step 2: 查找共点和特有点
    print("\n=== 查找共点和特有点 ===")
    point_analysis = find_common_points(left_CPs, right_CPs)
    
    print(f"共点数量: {len(point_analysis['common_points'])}")
    print(f"左相机特有点数量: {len(point_analysis['left_unique'])}")
    print(f"右相机特有点数量: {len(point_analysis['right_unique'])}")
    
    # Step 3: 分别对左右相机进行标定
    print("\n=== 左相机标定 ===")
    left_calibration = calibrate_camera(
        left_CPs,
        left_pixel_rc,
        platform_vertices_lla,
        DEFAULT_IMAGE_SIZE
    )
    
    print("\n=== 右相机标定 ===")
    right_calibration = calibrate_camera(
        right_CPs,
        right_pixel_rc,
        platform_vertices_lla,
        DEFAULT_IMAGE_SIZE
    )
    
    # Step 4: 整理所有结果
    print("\n=== 整理标定结果 ===")
    
    # 共点的像素坐标
    left_common_pixels = left_pixel_rc[point_analysis['left_common_indices']].tolist()
    right_common_pixels = right_pixel_rc[point_analysis['right_common_indices']].tolist()
    
    # 完整的标定结果
    full_results = {
        "calibration_time": "auto_generated",
        "platform_vertices_lla": platform_vertices_lla.tolist(),
        "point_analysis": {
            "common_points": [list(pt) for pt in point_analysis['common_points']],
            "left_unique": [list(pt) for pt in point_analysis['left_unique']],
            "right_unique": [list(pt) for pt in point_analysis['right_unique']],
            "left_common_indices": point_analysis['left_common_indices'],
            "right_common_indices": point_analysis['right_common_indices'],
            "left_common_pixels": left_common_pixels,
            "right_common_pixels": right_common_pixels
        },
        "left_camera": left_calibration,
        "right_camera": right_calibration
    }
    
    # Step 5: 将结果保存到.json文件
    print(f"\n保存标定结果到: {OUTPUT_JSON}")
    with open(OUTPUT_JSON, 'w') as f:
        json.dump(full_results, f, indent=2)
    
    print("\n=== 标定完成 ===")
    print(f"左相机平均重投影误差: {left_calibration['mean_reprojection_error']:.4f} 像素")
    print(f"右相机平均重投影误差: {right_calibration['mean_reprojection_error']:.4f} 像素")
    print(f"标定参数已保存到 {OUTPUT_JSON}")
    print(f"共点数量: {len(point_analysis['common_points'])}")
    print(f"左相机特有点: {len(point_analysis['left_unique'])}")
    print(f"右相机特有点: {len(point_analysis['right_unique'])}")


if __name__ == "__main__":
    main()
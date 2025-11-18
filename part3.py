import numpy as np
import cv2
import sys
from scipy.spatial import KDTree
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

# --- 1. 辅助函数：重构观测图 ---

def re_find_pnp_indices(pts2_from_12, pts2_from_23, threshold=1.0):
    """
    重新运行 part2 中的 KDTree 逻辑，以找出哪些 2-3 匹配
    对应于已知的 1-2 点云。
    返回:
    pnp_indices_in_23: 一个集合，包含 data_23 中被 PnP 使用的索引。
    map_23_to_12: 一个字典，{data_23 索引: data_12 索引}
    """
    tree = KDTree(pts2_from_12)
    dist, indices_in_12 = tree.query(pts2_from_23, k=1)
    
    pnp_indices_in_23 = set()
    map_23_to_12 = {}

    for i in range(len(dist)):
        if dist[i] < threshold:
            pnp_indices_in_23.add(i)
            # data_23 的第 i 个点 匹配 data_12 的第 indices_in_12[i] 个点
            map_23_to_12[i] = indices_in_12[i]
            
    return pnp_indices_in_23, map_23_to_12

def build_observation_map(data_12, data_23, all_points_3d):
    """
    重建 BA 所需的观测图
    """
    pts1_12 = data_12['pts1'] # Img1
    pts2_12 = data_12['pts2'] # Img2
    
    pts2_23 = data_23['pts1'] # Img2
    pts3_23 = data_23['pts2'] # Img3
    
    N_12 = len(pts1_12)
    
    # 重跑 PnP 匹配逻辑
    pnp_indices_in_23, map_23_to_12 = re_find_pnp_indices(pts2_12, pts2_23)
    
    # points_2d: (N_obs, 2) 观测到的2D点
    # camera_indices: (N_obs,) 对应的相机索引 (0, 1, 2)
    # point_indices: (N_obs,) 对应的3D点索引
    
    list_points_2d = []
    list_camera_indices = []
    list_point_indices = []
    
    # 跟踪 3D 点在 `all_points_3d` 中的原始 2D 来源（用于着色）
    # key: 3D点索引, value: (img_path, (x, y))
    point_2d_origins = {}

    # --- 1. 1-2 匹配 (产生 3D 点 0 到 N_12-1) ---
    for i in range(N_12):
        # 观测 1 (Img1)
        list_points_2d.append(pts1_12[i])
        list_camera_indices.append(0)
        list_point_indices.append(i)
        
        # 观测 2 (Img2)
        list_points_2d.append(pts2_12[i])
        list_camera_indices.append(1)
        list_point_indices.append(i)
        
        # 记录这个 3D 点的来源 (使用 img1)
        point_2d_origins[i] = ('00000023.jpg', pts1_12[i])

    # --- 2. 2-3 匹配 (连接到现有 3D 点 或 产生新 3D 点) ---
    
    # 新的 3D 点索引从 N_12 开始
    current_new_point_index = N_12
    
    for i in range(len(pts2_23)):
        if i in pnp_indices_in_23:
            # --- PnP 观测 (连接到现有 3D 点) ---
            # 这是一个已知的 3D 点，我们只添加 Img3 的观测
            
            # 找到它对应的 1-2 匹配中的 3D 点索引
            corresponding_12_index = map_23_to_12[i]
            
            # 观测 3 (Img3)
            list_points_2d.append(pts3_23[i])
            list_camera_indices.append(2)
            list_point_indices.append(corresponding_12_index)
            
        else:
            # --- 新三角化观测 (产生新 3D 点) ---
            # 这是 part2 中的 new_points_3d
            
            # 观测 1 (Img2)
            list_points_2d.append(pts2_23[i])
            list_camera_indices.append(1)
            list_point_indices.append(current_new_point_index)
            
            # 观测 2 (Img3)
            list_points_2d.append(pts3_23[i])
            list_camera_indices.append(2)
            list_point_indices.append(current_new_point_index)
            
            # 记录这个 3D 点的来源 (使用 img2)
            point_2d_origins[current_new_point_index] = ('00000024.jpg', pts2_23[i])

            current_new_point_index += 1

    # 验证
    n_points_from_ba = current_new_point_index
    n_points_from_part2 = len(all_points_3d)
    
    if n_points_from_ba != n_points_from_part2:
        print(f"警告: 观测图重建可能存在问题。")
        print(f"  > BA 逻辑推断出 {n_points_from_ba} 个点。")
        print(f"  > part2.py 加载了 {n_points_from_part2} 个点。")
        # 尽管有警告，但通常 BA 逻辑是正确的
    
    n_points = n_points_from_part2
    
    return (
        np.array(list_points_2d), 
        np.array(list_camera_indices), 
        np.array(list_point_indices), 
        point_2d_origins,
        n_points
    )

# --- 2. BA 辅助函数 (用于 Scipy) ---

def rotate(points, rot_vec):
    """ 罗德里格斯变换 """
    R, _ = cv2.Rodrigues(rot_vec)
    return R @ points

def project(points_3d, camera_params, K):
    """ 
    将 3D 点投影到相机平面
    camera_params: 6D 向量 (3 for R_vec, 3 for t_vec)
    """
    R_vec = camera_params[:3]
    t_vec = camera_params[3:]
    
    # P_cam = R @ P_world + t
    points_cam = rotate(points_3d.T, R_vec) + t_vec.reshape(3, 1)
    
    # P_img = K @ P_cam
    points_proj = K @ points_cam
    
    # 归一化 [u, v, 1] = [U, V, W] / W
    points_img = points_proj[:2] / points_proj[2]
    return points_img.T

def pack_params(pose1, pose2, pose3, points_3d):
    """ 将所有参数打包成一个 1D 向量 """
    
    # pose1 (Img1) 是固定的世界原点 [R=I, t=0]
    
    # 转换 R 矩阵为 R 向量 (罗德里格斯)
    R_vec2, _ = cv2.Rodrigues(pose2[:3, :3])
    t_vec2 = pose2[:3, 3]
    
    R_vec3, _ = cv2.Rodrigues(pose3[:3, :3])
    t_vec3 = pose3[:3, 3]

    # [R2, t2, R3, t3]
    camera_params = np.hstack((R_vec2.flatten(), t_vec2.flatten(), 
                               R_vec3.flatten(), t_vec3.flatten()))
    
    # 展平 3D 点
    points_params = points_3d.flatten()
    
    return np.hstack((camera_params, points_params))

def unpack_params(params, n_points):
    """ 从 1D 向量中解包参数 """
    
    # 相机参数 (2 个可动相机，每个 6 个参数)
    n_cam_params = 12 
    camera_params = params[:n_cam_params].reshape((2, 6))
    
    # 3D 点
    points_params = params[n_cam_params:]
    points_3d = points_params.reshape((n_points, 3))
    
    # 重建 3x4 投影矩阵 P
    P0 = np.hstack((np.eye(3), np.zeros((3, 1)))) # 固定
    
    R2, _ = cv2.Rodrigues(camera_params[0, :3])
    t2 = camera_params[0, 3:]
    P1 = np.hstack((R2, t2.reshape(3, 1)))
    
    R3, _ = cv2.Rodrigues(camera_params[1, :3])
    t3 = camera_params[1, 3:]
    P2 = np.hstack((R3, t3.reshape(3, 1)))
    
    # 注意：这里 P 是 3x4 [R|t] 外参。
    # 作业要求 4x4 ，我们稍后转换
    return [P0, P1, P2], points_3d

def bundle_adjustment_residuals(params, K, n_points, points_2d, camera_indices, point_indices):
    """
    BA 的核心：计算重投影误差
    """
    
    # 1. 解包参数
    # Cam0 (pose1) 是固定的: R=[I], t=[0]
    cam_params_list = [
        np.zeros(6), # Cam0
        params[0:6], # Cam1 (pose2)
        params[6:12] # Cam2 (pose3)
    ]
    points_3d = params[12:].reshape((n_points, 3))
    
    # 2. 获取当前观测对应的 3D 点和相机参数
    points_3d_obs = points_3d[point_indices]
    
    # 动态构建相机参数列表 (很慢，但易于理解)
    # camera_params_obs = np.array([cam_params_list[i] for i in camera_indices])
    
    # 3. 计算投影
    # 我们需要逐点计算，因为 project 函数不是完全向量化的
    
    errors = []
    
    for i in range(len(point_indices)):
        cam_idx = camera_indices[i]
        point_idx = point_indices[i]
        
        cam_params = cam_params_list[cam_idx]
        point_3d = points_3d[point_idx]
        
        # 投影
        point_proj = project(point_3d.reshape(1, 3), cam_params, K)
        
        # 计算误差
        error = point_proj.flatten() - points_2d[i]
        errors.append(error)
        
    return np.array(errors).flatten() # (N_obs * 2,)

def build_sparsity_matrix(n_points, camera_indices, point_indices):
    """
    构建雅可比稀疏矩阵，极大加速 Scipy
    """
    n_obs = len(point_indices)
    
    # 参数: 2*6 (cam) + 3*n_points
    n_params = 12 + 3 * n_points
    
    A = lil_matrix((n_obs * 2, n_params), dtype=int)
    
    # 填充稀疏矩阵
    for i in range(n_obs):
        cam_idx = camera_indices[i]
        point_idx = point_indices[i]
        
        row = i * 2
        
        # 误差[i] 受哪个相机参数影响?
        if cam_idx > 0: # Cam 0 是固定的，不参与优化
            cam_param_start = (cam_idx - 1) * 6
            A[row:row+2, cam_param_start:cam_param_start+6] = 1
            
        # 误差[i] 受哪个 3D 点参数影响?
        point_param_start = 12 + point_idx * 3
        A[row:row+2, point_param_start:point_param_start+3] = 1
        
    return A

# --- 3. 主执行流程 ---

if __name__ == "__main__":
    
    print("--- Part 3: BA 优化与点云滤波 ---")
    
    # --- 步骤 1: 加载所有需要的数据 ---
    try:
        data_12 = np.load('step5_part1_results_12.npz')
        data_23 = np.load('step5_part1_results_23.npz')
        data_sfm = np.load('step6_sfm_results.npz')
        
        K = data_sfm['K']
        initial_pose1 = data_sfm['pose1'] # 4x4
        initial_pose2 = data_sfm['pose2'] # 4x4
        initial_pose3 = data_sfm['pose3'] # 4x4
        initial_points_3d = data_sfm['points_3d']
        
        print("所有 .npz 文件加载成功。")
    except FileNotFoundError as e:
        print(f"错误: 缺少文件 {e.filename}。")
        print("请确保 part1 (两次) 和 part2 都已成功运行。")
        sys.exit()

    # --- 步骤 2: 重建观测图 ---
    print("步骤 2: 正在重建观测图...")
    (points_2d, 
     camera_indices, 
     point_indices, 
     point_2d_origins,
     n_points) = build_observation_map(data_12, data_23, initial_points_3d)
     
    # 确保 n_points 匹配
    if n_points != len(initial_points_3d):
        print(f"警告：点云数量不匹配 ({n_points} vs {len(initial_points_3d)})。")
        print("将使用 part2 的点云数量。")
        n_points = len(initial_points_3d)

    print(f"  > 重建完成。共 {n_points} 个 3D 点。")
    print(f"  > 共 {len(points_2d)} 个 2D 观测点。")

    # --- 步骤 3: 准备 BA 参数 ---
    print("步骤 3: 准备 BA 初始参数...")
    
    # 打包为 1D 向量
    params_0 = pack_params(initial_pose1, initial_pose2, initial_pose3, initial_points_3d)
    
    # 计算初始误差
    residuals_0 = bundle_adjustment_residuals(params_0, K, n_points, points_2d, camera_indices, point_indices)
    initial_error = np.mean(np.linalg.norm(residuals_0.reshape(-1, 2), axis=1))
    print(f"  > BA 前平均重投影误差: {initial_error:.4f} 像素")
    
    # 构建稀疏矩阵
    sparsity_matrix = build_sparsity_matrix(n_points, camera_indices, point_indices)
    print("  > 稀疏矩阵构建完成。")

    # --- 步骤 7: 执行 BA 优化 ---
    print("\n--- 步骤 (7): 执行 BA 优化 ---")
    print("... 正在运行 least_squares，这可能需要几分钟 ...")
    
    res = least_squares(
        bundle_adjustment_residuals,
        params_0,
        jac_sparsity=sparsity_matrix,
        verbose=2, # 显示优化过程
        x_scale='jac',
        ftol=1e-8,
        method='trf',
        args=(K, n_points, points_2d, camera_indices, point_indices)
    )

    print("  > BA 优化完成。")

    # --- 步骤 8: 剔除错误点 ---
    print("\n--- 步骤 (8): 剔除错误点 ---")
    
    # 1. 解包优化后的结果
    params_final = res.x
    final_poses_rt, final_points_3d = unpack_params(params_final, n_points)
    
    # 2. 计算最终的重投影误差
    # res.fun 包含了最终的扁平化误差 (N_obs * 2,)
    final_errors_per_obs = np.linalg.norm(res.fun.reshape(-1, 2), axis=1)
    final_mean_error = np.mean(final_errors_per_obs)
    print(f"  > BA 后平均重投影误差 (所有点): {final_mean_error:.4f} 像素")

    # 3. 按 3D 点分组计算平均误差
    point_errors = {} # {point_idx: [error1, error2, ...]}
    for obs_idx, point_idx in enumerate(point_indices):
        if point_idx not in point_errors:
            point_errors[point_idx] = []
        point_errors[point_idx].append(final_errors_per_obs[obs_idx])
        
    mean_error_per_point = np.zeros(n_points)
    for point_idx, errors in point_errors.items():
        mean_error_per_point[point_idx] = np.mean(errors)
        
    # 4. 根据阈值删除点 
    # (阈值可以调整，比如设为 1.0 或 2.0 像素)
    error_threshold = 1.0
    
    clean_point_mask = (mean_error_per_point < error_threshold)
    clean_point_indices = np.where(clean_point_mask)[0]
    
    # 最终的 "干净" 点云
    clean_points_3d = final_points_3d[clean_point_mask]
    
    n_removed = n_points - len(clean_points_3d)
    print(f"  > 错误点剔除完成。")
    print(f"  > 阈值 = {error_threshold} 像素。")
    print(f"  > 剔除了 {n_removed} 个点，剩余 {len(clean_points_3d)} 个点。")
    
    # --- 步骤 9: 保存最终结果 (为下一步做准备) ---
    print("\n--- 步骤 9: 保存最终结果 ---")
    
    # 将 3x4 [R|t] 转换为 4x4 外参矩阵 
    pose1_final = np.eye(4)
    
    pose2_final = np.eye(4)
    pose2_final[0:3, :] = final_poses_rt[1]
    
    pose3_final = np.eye(4)
    pose3_final[0:3, :] = final_poses_rt[2]

    # 收集干净点云对应的 2D 原始点（用于着色）
    clean_pts_2d_origins = []
    for idx in clean_point_indices:
        # 查找这个 3D 点的原始 2D 来源
        if idx in point_2d_origins:
            clean_pts_2d_origins.append(point_2d_origins[idx])
        else:
            # 备用：随便找一个
            clean_pts_2d_origins.append(('00000023.jpg', (0,0))) 

    np.savez('step8_ba_results.npz',
             K=K,
             final_pose1=pose1_final,
             final_pose2=pose2_final,
             final_pose3=pose3_final,
             clean_points_3d=clean_points_3d,
             clean_pts_2d_origins=np.array(clean_pts_2d_origins, dtype=object)
             )
             
    print("已将优化后的位姿和干净的点云保存到 'step8_ba_results.npz'")
    print("\n--- Part 3 结束 ---")
    
    print("\n--- 最终优化结果（用于报告） ---")
    print(f"最终平均重投影误差 (仅内点): {np.mean(mean_error_per_point[clean_point_mask]):.4f} 像素")
    print("\n最终相机位姿 (Pose 1 - Img1):")
    print(pose1_final)
    print("\n最终相机位姿 (Pose 2 - Img2):")
    print(pose2_final)
    print("\n最终相机位姿 (Pose 3 - Img3):")
    print(pose3_final)
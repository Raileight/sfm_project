import cv2
import numpy as np

def compute_fundamental_matrix(pts1, pts2):
    """
    使用8点法计算基础矩阵 F (使用NumPy SVD)
    pts1 和 pts2 必须是 (8, 2) 的形状
    """
    if pts1.shape != (8, 2) or pts2.shape != (8, 2):
        raise ValueError("8点法需要刚好8个点对")

    # 归一化 (非常重要，否则数值不稳定)
    # T1, T2 是归一化矩阵
    pts1_norm, T1 = normalize_points(pts1)
    pts2_norm, T2 = normalize_points(pts2)

    # 构建 A 矩阵 (Ax = 0)
    A = np.zeros((8, 9))
    for i in range(8):
        x1, y1 = pts1_norm[i]
        x2, y2 = pts2_norm[i]
        A[i] = [x2*x1, x2*y1, x2, y2*x1, y2*y1, y2, x1, y1, 1]

    # 2. SVD分解 A = U * S * V.T
    # F 的元素是 V.T 的最后一行 (或 V 的最后一列)
    U, S, Vt = np.linalg.svd(A)
    F_norm = Vt[-1].reshape(3, 3)

    # 3. 强制 F 的秩为 2
    Uf, Sf, Vft = np.linalg.svd(F_norm)
    Sf[2] = 0 # 将最小的奇异值设为0
    F_norm = Uf @ np.diag(Sf) @ Vft

    # 4. 反归一化 F = T2.T * F_norm * T1
    F = T2.T @ F_norm @ T1
    
    # 再次归一化F[2,2] = 1
    F = F / F[2, 2]
    
    return F

def normalize_points(pts):
    """ 归一化点，使其均值为0，平均距离为 sqrt(2) """
    mean = np.mean(pts, axis=0)
    centered_pts = pts - mean
    
    scale = np.sqrt(2) / np.mean(np.linalg.norm(centered_pts, axis=1))
    
    T = np.array([
        [scale, 0, -scale * mean[0]],
        [0, scale, -scale * mean[1]],
        [0, 0, 1]
    ])
    
    pts_h = np.hstack((pts, np.ones((len(pts), 1))))
    pts_norm_h = (T @ pts_h.T).T
    
    return pts_norm_h[:, :2], T

def calculate_sampson_distance(F, pt1, pt2):
    """
    计算 Sampson 距离 (几何误差)
    pt1, pt2 是 (N, 2) 数组
    """
    # 转换为齐次坐标 (N, 3)
    pt1_h = np.hstack((pt1, np.ones((len(pt1), 1))))
    pt2_h = np.hstack((pt2, np.ones((len(pt2), 1))))
    
    # F * x
    F_x = (F @ pt1_h.T).T  # (N, 3)
    # x'T * F
    xt_F = (pt2_h @ F.T)   # (N, 3)
    
    # x'T * F * x
    x_F_x = np.sum(pt2_h * F_x, axis=1) # (N,)
    
    # (Fx)_1^2 + (Fx)_2^2 + (x'F)_1^2 + (x'F)_2^2
    denom = F_x[:, 0]**2 + F_x[:, 1]**2 + xt_F[:, 0]**2 + xt_F[:, 1]**2
    
    # 避免除以0
    denom[denom == 0] = 1e-10
    
    return (x_F_x**2) / denom

def hand_written_ransac(pts1, pts2, iterations=2000, threshold=1.0):
    """
    手写 RANSAC 循环
    pts1, pts2: (N, 2) 形状的数组，N是初始匹配点数
    """
    best_inliers_count = 0
    best_F = None
    best_inlier_mask = None
    num_points = len(pts1)
    
    if num_points < 8:
        print("RANSAC 失败：匹配点数不足8个")
        return None, np.zeros(num_points, dtype=bool)

    for i in range(iterations):
        # 1. 随机采样8个点
        indices = np.random.choice(num_points, 8, replace=False)
        sample_pts1 = pts1[indices]
        sample_pts2 = pts2[indices]
        
        # 2. 计算模型 F
        try:
            F = compute_fundamental_matrix(sample_pts1, sample_pts2)
        except np.linalg.LinAlgError:
            continue # SVD 失败，跳过此次迭代

        # 3. 计算所有点的几何误差 (Sampson distance)
        errors = calculate_sampson_distance(F, pts1, pts2)
        
        # 4. 统计 Inliers
        inlier_mask = errors < threshold
        inliers_count = np.sum(inlier_mask)
        
        # 5. 更新最佳模型
        if inliers_count > best_inliers_count:
            best_inliers_count = inliers_count
            best_F = F
            best_inlier_mask = inlier_mask
            
    print(f"RANSAC 完成。迭代 {iterations} 次，阈值 {threshold}")
    print(f"  > 找到 {best_inliers_count} 个内点 (Inliers)")
    return best_F, best_inlier_mask
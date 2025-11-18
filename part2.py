import numpy as np
from scipy.spatial import KDTree
import sys
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from PIL import Image
import plotly.graph_objects as go

# --- 1. 辅助函数 (数学实现) ---

def calculate_E_from_F(F, K):
    """ 从 F 和 K 计算本质矩阵 E """
    # E = K^T * F * K
    E = K.T @ F @ K
    
    # 根据SVD“清理”E，确保其奇异值是 (s, s, 0)
    U, S, Vt = np.linalg.svd(E)
    S = np.diag([(S[0] + S[1]) / 2, (S[0] + S[1]) / 2, 0])
    E_cleaned = U @ S @ Vt
    return E_cleaned

def decompose_E(E):
    """ 
    分解本质矩阵 E 得到四个可能的 (R, t) 
    返回 (R1, R2, t1, t2)
    """
    U, S, Vt = np.linalg.svd(E)
    
    # t 是 U 的最后一列
    t = U[:, 2]
    
    W = np.array([[0, -1, 0], 
                  [1,  0, 0], 
                  [0,  0, 1]])
    
    # 两个可能的 R
    R1 = U @ W @ Vt
    R2 = U @ W.T @ Vt
    
    # 确保 R 是右手系 (det(R) = 1)
    if np.linalg.det(R1) < 0:
        R1 = -R1
    if np.linalg.det(R2) < 0:
        R2 = -R2
        
    # 返回四种组合 (R1, t), (R1, -t), (R2, t), (R2, -t)
    return R1, R2, t

def triangulate_point_dlt(P1, P2, pt1, pt2):
    """
    使用 DLT 算法对单个点进行三角化
    P1, P2: 3x4 投影矩阵
    pt1, pt2: 图像上的 (x, y) 坐标
    """
    # 构造 DLT 矩阵 A (4x4)
    A = np.zeros((4, 4))
    A[0] = pt1[0] * P1[2, :] - P1[0, :]
    A[1] = pt1[1] * P1[2, :] - P1[1, :]
    A[2] = pt2[0] * P2[2, :] - P2[0, :]
    A[3] = pt2[1] * P2[2, :] - P2[1, :]
    
    # SVD 求解 A * X = 0
    U, S, Vt = np.linalg.svd(A)
    X_h = Vt[-1, :] # X_h 是 V 的最后一行
    
    # 归一化 (X_h[3] 是尺度)
    X_h = X_h / X_h[3]
    
    return X_h[:3] # 返回 (X, Y, Z)

def triangulate_points(P1, P2, pts1, pts2):
    """ 遍历所有点并进行三角化 """
    points_3d = np.zeros((len(pts1), 3))
    for i in range(len(pts1)):
        points_3d[i] = triangulate_point_dlt(P1, P2, pts1[i], pts2[i])
    return points_3d

def cheirality_check(K, R1, R2, t, pts1, pts2):
    """
    执行手性检查 (cheirality check) 来选择正确的 (R, t) 组合
    """
    P1 = K @ np.hstack((np.eye(3), np.zeros((3, 1))))
    
    # 四种可能的 P2
    candidates = [
        (R1, t),
        (R1, -t),
        (R2, t),
        (R2, -t)
    ]
    
    best_P2 = None
    best_R = None
    best_t = None
    best_points_3d = None
    max_positive_z = -1

    for R, t_vec in candidates:
        P2 = K @ np.hstack((R, t_vec.reshape(-1, 1)))
        
        # 1. 三角化所有点
        points_3d = triangulate_points(P1, P2, pts1, pts2)
        
        # 2. 检查相机1 (P1) 的 Z 坐标
        # P1 的坐标系很简单, z = points_3d[:, 2]
        positive_z1 = np.sum(points_3d[:, 2] > 0)
        
        # 3. 检查相机2 (P2) 的 Z 坐标
        # 需要将 3D 点转换到 P2 的坐标系
        # X_cam2 = R * X_world + t  (这是错的)
        # X_world = R.T * (X_cam2 - t_vec)
        # X_cam2 = R @ X_world + t_vec (这是PnP的)
        # 变换: X_cam = R @ (X_world - C) = R @ X_world + (-R @ C)
        # t = -R @ C  ->  C = -R.T @ t
        # 我们用 P2 = K[R|t], R 和 t 是从 cam1 -> cam2
        # 3D点在 cam2 坐标系: X_cam2 = R @ X_world + t_vec
        
        points_3d_cam2 = (R @ points_3d.T).T + t_vec
        positive_z2 = np.sum(points_3d_cam2[:, 2] > 0)
        
        # 两个相机都必须看到点在前方
        total_positive = positive_z1 + positive_z2
        
        if total_positive > max_positive_z:
            max_positive_z = total_positive
            best_P2 = P2
            best_R = R
            best_t = t_vec
            best_points_3d = points_3d
            
    return best_P2, best_R, best_t, best_points_3d

def find_pnp_correspondences(pts2_from_12, points_3d_12, pts2_from_23, pts3_from_23, threshold=1.0):
    """
    使用 KDTree 查找 3D-2D 对应关系
    """
    # pts2_from_12 对应 points_3d_12
    # pts2_from_23 对应 pts3_from_23
    # 我们需要找到 pts2_from_12 和 pts2_from_23 中相同的点
    
    tree = KDTree(pts2_from_23)
    # 查询 pts2_from_12 中的每个点 在 pts2_from_23 中的最近邻
    dist, indices_in_23 = tree.query(pts2_from_12, k=1)
    
    pnp_3d = []
    pnp_2d = []
    pnp_indices_in_23 = [] # 记录我们用了 2-3 匹配中的哪些索引

    for i in range(len(dist)):
        if dist[i] < threshold:
            # 找到了一个匹配!
            # 3D 点 (来自 1-2 匹配)
            pnp_3d.append(points_3d_12[i])
            
            # 对应的 2D 点 (来自 2-3 匹配)
            pnp_2d.append(pts3_from_23[indices_in_23[i]])
            
            pnp_indices_in_23.append(indices_in_23[i])
            
    return np.array(pnp_3d), np.array(pnp_2d), set(pnp_indices_in_23)

def solve_pnp_dlt(points_3d, points_2d, K):
    """
    使用 DLT 算法手写 PnP (至少需要6个点)
    解 3x4 投影矩阵 P
    """
    N = len(points_3d)
    A = np.zeros((2 * N, 12))
    
    for i in range(N):
        X, Y, Z = points_3d[i]
        u, v = points_2d[i]
        
        X_h = np.array([X, Y, Z, 1.0])
        
        # A[2*i] = [X, Y, Z, 1,   0, 0, 0, 0,   -u*X, -u*Y, -u*Z, -u]
        A[2*i, 0:4] = X_h
        A[2*i, 8:12] = -u * X_h
        
        # A[2*i+1] = [0, 0, 0, 0,   X, Y, Z, 1,   -v*X, -v*Y, -v*Z, -v]
        A[2*i+1, 4:8] = X_h
        A[2*i+1, 8:12] = -v * X_h
        
    # SVD 求解 A * p = 0
    U, S, Vt = np.linalg.svd(A)
    P_vec = Vt[-1, :] # P 的12个元素
    P_raw = P_vec.reshape((3, 4))
    
    # --- 从 P 中分解 R 和 t ---
    # P = K [R | t]  =>  K_inv * P = [R | t]
    
    # 注意：P 只是按某个尺度求解的，我们需要校正尺度和 R
    
    RT_raw = np.linalg.inv(K) @ P_raw
    
    R_raw = RT_raw[:, :3]
    t_raw = RT_raw[:, 3]
    
    # 使用 SVD "清理" R，使其成为一个正交矩阵
    U_r, S_r, Vt_r = np.linalg.svd(R_raw)
    R = U_r @ Vt_r
    
    # 确保 R 是右手系
    if np.linalg.det(R) < 0:
        R = -R
        
    # 计算尺度 (使用 R 的第一个奇异值)
    scale = S_r[0] 
    # 或者使用 R_raw[0,0] / R[0,0]
    
    # 尺度也适用于 t
    t = t_raw / scale
    
    # 重新构造 P_final
    P_final = K @ np.hstack((R, t.reshape(-1, 1)))
    
    return P_final, R, t

def get_point_colors_from_image(points_2d, image_path):
    """
    从图片中获取2D点对应的RGB颜色
    points_2d: Nx2 数组，包含图像坐标 (x, y)
    image_path: 图片路径
    返回: Nx3 数组，每行是 RGB 颜色 (0-1范围)
    """
    try:
        img = Image.open(image_path)
        img_array = np.array(img)
        
        colors = []
        for pt in points_2d:
            x, y = int(round(pt[0])), int(round(pt[1]))
            # 确保坐标在图像范围内
            y = max(0, min(y, img_array.shape[0] - 1))
            x = max(0, min(x, img_array.shape[1] - 1))
            
            if len(img_array.shape) == 3:  # 彩色图像
                rgb = img_array[y, x, :3]  # 取前3个通道
            else:  # 灰度图像
                gray = img_array[y, x]
                rgb = np.array([gray, gray, gray])
            
            colors.append(rgb / 255.0)  # 归一化到 0-1
        
        return np.array(colors)
    except Exception as e:
        print(f"警告：无法从 {image_path} 读取颜色，使用默认颜色。错误: {e}")
        return np.ones((len(points_2d), 3)) * 0.5  # 灰色

def visualize_and_save_point_cloud(points_3d, colors, output_path='point_cloud.png', 
                                   title='3D Point Cloud', elev=30, azim=45):
    """
    可视化3D点云并保存为图片
    points_3d: Nx3 数组，3D点坐标
    colors: Nx3 数组，每个点的RGB颜色 (0-1范围)
    output_path: 输出图片路径
    title: 图表标题
    elev, azim: 视角参数
    """
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')
    
    # 绘制点云
    ax.scatter(points_3d[:, 0], points_3d[:, 1], points_3d[:, 2], 
               c=colors, marker='o', s=1, alpha=0.6)
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(title)
    
    # 设置视角
    ax.view_init(elev=elev, azim=azim)
    
    # 保存图片
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"点云可视化已保存到: {output_path}")
    
    # 可选：也显示图片
    # plt.show()
    plt.close()

def visualize_interactive_point_cloud(points_3d, colors, output_path='point_cloud_interactive.html',
                                     title='Interactive 3D Point Cloud'):
    """
    创建交互式3D点云可视化（使用plotly）
    points_3d: Nx3 数组，3D点坐标
    colors: Nx3 数组，每个点的RGB颜色 (0-1范围)
    output_path: 输出HTML文件路径
    title: 图表标题
    """
    # 将颜色转换为RGB字符串格式
    colors_rgb = [f'rgb({int(c[0]*255)}, {int(c[1]*255)}, {int(c[2]*255)})' for c in colors]
    
    # 创建3D散点图
    fig = go.Figure(data=[go.Scatter3d(
        x=points_3d[:, 0],
        y=points_3d[:, 1],
        z=points_3d[:, 2],
        mode='markers',
        marker=dict(
            size=2,
            color=colors_rgb,
            opacity=0.8
        ),
        text=[f'Point {i}<br>X: {points_3d[i,0]:.2f}<br>Y: {points_3d[i,1]:.2f}<br>Z: {points_3d[i,2]:.2f}' 
              for i in range(len(points_3d))],
        hoverinfo='text'
    )])
    
    # 更新布局
    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title='X',
            yaxis_title='Y',
            zaxis_title='Z',
            aspectmode='data'
        ),
        width=1200,
        height=900,
        hovermode='closest'
    )
    
    # 保存为HTML文件
    fig.write_html(output_path)
    print(f"交互式点云可视化已保存到: {output_path}")
    print(f"请用浏览器打开 {output_path} 查看交互式点云")
    
    # 可选：在默认浏览器中打开
    # import webbrowser
    # webbrowser.open(output_path)

# --- 2. 主执行流程 ---

if __name__ == "__main__":
    
    print("--- Part 2: SfM 初始化与 PnP ---")

    # ==========================================================
    # ！！！关键：请在此处填入你自己的相机内参矩阵 K ！！！
    # ==========================================================
    try:
        # 示例K (来自Freiburg数据集)
        # K = np.array([
        #     [517.3, 0, 318.6],
        #     [0, 516.5, 255.3],
        #     [0, 0, 1]
        # ])
        
        # K = np.array([
        #     [2759.48, 0, 1520.69],
        #     [0, 2764.16, 1006.81],
        #     [0, 0, 1]
        # ])
        
        # ！！！ 在此替换为你自己的 K 矩阵 ！！！
        K = np.array([
            [2892.33, 0, 823.206],
            [0, 2883.18, 619.069],
            [0, 0, 1]
        ]) 
        if K[0,0] == 1.0:
            print("警告：你正在使用一个单位矩阵 K。请在 'part2.py' 中填入你正确的相机内参！")
        
    except:
        print("错误：无法设置K矩阵。")
        sys.exit()

    # --- 步骤 (4): 初始化 (Img1, Img2) ---
    print("\n--- 步骤 (4): 初始化 (Img1, Img2) ---")
    
    try:
        data_12 = np.load('step5_part1_results_12.npz')
        F_12 = data_12['F']
        inlier_pts1_12 = data_12['pts1'] # Img1 上的点
        inlier_pts2_12 = data_12['pts2'] # Img2 上的点
        print("加载 'step5_part1_results_12.npz' 成功。")
    except FileNotFoundError:
        print("错误：未找到 'step5_part1_results_12.npz'。")
        print("请先运行 part1.py (img1, img2) 并将结果重命名。")
        sys.exit()

    # 1. 计算 E
    E_12 = calculate_E_from_F(F_12, K)
    
    # 2. 分解 E
    R1_12, R2_12, t_12_cand = decompose_E(E_12)
    
    # 3. 手性检查与三角化
    P1 = K @ np.hstack((np.eye(3), np.zeros((3, 1)))) # P1 是世界原点
    P2, R_12, t_12, points_3d_12 = cheirality_check(K, R1_12, R2_12, t_12_cand, inlier_pts1_12, inlier_pts2_12)
    
    print(f"初始化完成。三角化 {len(points_3d_12)} 个点。")
    print(f"相机2 (Img2) 的位姿 (R_12):\n{R_12}")
    print(f"相机2 (Img2) 的位姿 (t_12):\n{t_12}")
    
    # --- 步骤 (5): 加入新图像 (Img3) ---
    print("\n--- 步骤 (5): 加入新图像 (Img3) ---")

    try:
        data_23 = np.load('step5_part1_results_23.npz')
        # pts1 来自 img2, pts2 来自 img3
        inlier_pts2_23 = data_23['pts1'] 
        inlier_pts3_23 = data_23['pts2']
        print("加载 'step5_part1_results_23.npz' 成功。")
    except FileNotFoundError:
        print("错误：未找到 'step5_part1_results_23.npz'。")
        print("请先运行 part1.py (img2, img3) 并将结果重命名。")
        sys.exit()

    # 1. 寻找 3D-2D 对应关系 
    pnp_3d, pnp_2d, pnp_indices_in_23 = find_pnp_correspondences(
        inlier_pts2_12,  # Img2 点 (有 3D 对应)
        points_3d_12,    # 3D 点
        inlier_pts2_23,  # Img2 点 (有 Img3 对应)
        inlier_pts3_23   # Img3 点
    )
    
    print(f"为 PnP 找到了 {len(pnp_3d)} 个 3D-2D 对应点。")
    
    if len(pnp_3d) < 6:
        print("错误：PnP 对应点不足 (需要至少6个)，无法求解相机位姿。")
        sys.exit()
        
    # 2. 手写 PnP 求解 P3 
    P3, R_13, t_13 = solve_pnp_dlt(pnp_3d, pnp_2d, K)
    
    print(f"PnP 完成。")
    print(f"相机3 (Img3) 的位姿 (R_13):\n{R_13}")
    print(f"相机3 (Img3) 的位姿 (t_13):\n{t_13}")
    
    # --- 步骤 (6): 三角化新点 ---
    print("\n--- 步骤 (6): 三角化新点 (Img2, Img3) ---")
    
    # 找到那些在 2-3 匹配中，但 *未被* PnP 使用的点
    new_tri_pts_2 = []
    new_tri_pts_3 = []
    
    for i in range(len(inlier_pts2_23)):
        if i not in pnp_indices_in_23:
            new_tri_pts_2.append(inlier_pts2_23[i])
            new_tri_pts_3.append(inlier_pts3_23[i])
            
    if len(new_tri_pts_2) > 0:
        # 使用 P2 和 P3 三角化新点 
        new_points_3d = triangulate_points(P2, P3, new_tri_pts_2, new_tri_pts_3)
        print(f"三角化 {len(new_points_3d)} 个新点。")
        
        # 合并点云
        all_points_3d = np.vstack((points_3d_12, new_points_3d))
        # 合并对应的2D点（用于获取颜色）
        all_pts_2d_for_color = np.vstack((inlier_pts2_12, new_tri_pts_2))
    else:
        print("没有新的点可供三角化。")
        all_points_3d = points_3d_12
        all_pts_2d_for_color = inlier_pts2_12
        
    print(f"\n总点云数量: {len(all_points_3d)}")

    # --- 7. 保存结果 ---
    
    # 将 R, t 转换为 4x4 外参矩阵
    # P_world = [R|t] * P_cam  (这是 PnP)
    # P_cam = [R.T | -R.T @ t] * P_world
    
    # 或者，我们保存 P 矩阵 (3x4)，或者 4x4 的外参
    # 作业要求：4x4 的外参矩阵 [cite: 24]
    
    # 外参矩阵 (从世界坐标系 -> 相机坐标系)
    pose1 = np.eye(4) # Img1 是世界原点
    
    pose2 = np.eye(4)
    pose2[0:3, 0:3] = R_12
    pose2[0:3, 3] = t_12
    
    pose3 = np.eye(4)
    pose3[0:3, 0:3] = R_13
    pose3[0:3, 3] = t_13

    # 注意：PnP(DLT) 和 E 分解 得到的 R, t 定义可能不同
    # P = K[R|t] 中，[R|t] 是世界到相机的变换
    # 所以 pose2 和 pose3 已经是我们想要的外参矩阵了
    
    np.savez('step6_sfm_results.npz',
             K=K,
             pose1=pose1,
             pose2=pose2,
             pose3=pose3,
             points_3d=all_points_3d)
             
    print("\n已保存位姿和 3D 点云到 'step6_sfm_results.npz'")

    # --- 8. 可视化点云 ---
    print("\n--- 步骤 (7): 可视化点云 ---")
    
    # 从图片中获取点的颜色
    # 假设图片在当前目录下，名称为 img1.jpg, img2.jpg 等
    # 请根据实际情况修改图片路径
    img_path = '00000023.jpg'  # 使用 img2 的颜色（因为大部分点来自 img1-img2 匹配）
    
    colors = None
    try:
        colors = get_point_colors_from_image(all_pts_2d_for_color, img_path)
        print(f"成功从 {img_path} 读取颜色信息")
    except:
        pass
    
    if colors is None:
        print("警告：无法读取图片，使用随机颜色")
        colors = np.random.rand(len(all_points_3d), 3)
    
    # 可视化并保存多个视角（静态图片）
    visualize_and_save_point_cloud(all_points_3d, colors, 
                                   output_path='point_cloud_view1.png',
                                   title='3D Point Cloud (View 1)',
                                   elev=30, azim=45)
    
    visualize_and_save_point_cloud(all_points_3d, colors, 
                                   output_path='point_cloud_view2.png',
                                   title='3D Point Cloud (View 2)',
                                   elev=10, azim=120)
    
    visualize_and_save_point_cloud(all_points_3d, colors, 
                                   output_path='point_cloud_top_view.png',
                                   title='3D Point Cloud (Top View)',
                                   elev=90, azim=0)
    
    # 创建交互式可视化
    print("\n--- 生成交互式点云可视化 ---")
    try:
        visualize_interactive_point_cloud(all_points_3d, colors,
                                         output_path='point_cloud_interactive.html',
                                         title='Interactive 3D Point Cloud - 可拖动查看')
    except Exception as e:
        print(f"警告：无法创建交互式可视化。错误: {e}")
        print("提示：请确保已安装 plotly 库: pip install plotly")

    print("\n--- Part 2 结束 ---")
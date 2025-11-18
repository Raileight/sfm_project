import numpy as np
import cv2
import sys
import plotly.graph_objects as go # <-- 从 part2.py 导入
from PIL import Image # <-- 辅助 get_colors...

# --- 1. 辅助函数 (来自 Part 4) ---

def get_colors_for_points(origins):
    """
    根据 'clean_pts_2d_origins' 加载图像并提取颜色。
    origins: (N,) shape, 包含 (image_path, (x, y)) 的数组
    """
    colors = []
    loaded_images = {} # 图像缓存，避免重复读取
    
    print(f"  > 正在为 {len(origins)} 个点提取颜色...")
    
    for origin in origins:
        img_path, coords = origin
        
        try:
            # 检查图像是否已加载
            if img_path not in loaded_images:
                # 使用 PIL 打开以处理不同图像格式，然后转为 OpenCV
                pil_img = Image.open(img_path)
                img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
                if img is None:
                    raise FileNotFoundError(f"未找到图片: {img_path}")
                loaded_images[img_path] = img
            
            img = loaded_images[img_path]
            
            # 获取坐标并提取 BGR 颜色
            x, y = int(round(coords[0])), int(round(coords[1]))
            
            # 边界检查
            y = max(0, min(y, img.shape[0] - 1))
            x = max(0, min(x, img.shape[1] - 1))
            
            b, g, r = img[y, x]
            colors.append((r, g, b)) # 保存为 RGB
            
        except Exception as e:
            print(f"警告：无法为 {img_path} @ {coords} 提取颜色。错误: {e}")
            colors.append((128, 128, 128)) # 使用灰色作为默认值
            
    return np.array(colors) # 返回 (0-255) RGB

def save_point_cloud_txt(points_3d, colors, filename='point_cloud.txt'):
    """
    保存点云为 [id x y z r g b] 格式的 txt 文件
    """
    with open(filename, 'w') as f:
        for i in range(len(points_3d)):
            x, y, z = points_3d[i]
            r, g, b = colors[i]
            f.write(f"{i} {x} {y} {z} {r} {g} {b}\n")
    print(f"  > 已保存 {len(points_3d)} 个点到 '{filename}'")

def save_poses_txt(pose1, pose2, pose3, filename='poses.txt'):
    """
    保存 4x4 外参矩阵到 txt 文件
    """
    with open(filename, 'w') as f:
        f.write("--- Pose 1 (Img 1) ---\n")
        f.write(np.array2string(pose1))
        f.write("\n\n--- Pose 2 (Img 2) ---\n")
        f.write(np.array2string(pose2))
        f.write("\n\n--- Pose 3 (Img 3) ---\n")
        f.write(np.array2string(pose3))
    print(f"  > 已保存 3 个位姿到 '{filename}'")

def calculate_pose_errors(P_gt1, P_gt2, P_gt3, P_est1, P_est2, P_est3):
    """
    计算相对位姿误差（旋转和平移的角度）
    返回 1-2、1-3 和 2-3 之间的误差
    """
    
    def get_relative_pose(P_a, P_b):
        # P_a_b = P_b * P_a^-1
        return P_b @ np.linalg.inv(P_a)

    def get_error_metrics(P_rel_gt, P_rel_est):
        # 1. 旋转误差
        R_gt = P_rel_gt[:3, :3]
        R_est = P_rel_est[:3, :3]
        
        # R_err = R_gt * R_est^T
        R_err_mat = R_gt @ R_est.T
        
        # 转换为轴角
        trace = np.trace(R_err_mat)
        rot_err_rad = np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))
        rot_err_deg = np.degrees(rot_err_rad)
        
        # 2. 平移误差 (角度)
        t_gt = P_rel_gt[:3, 3]
        t_est = P_rel_est[:3, 3]
        
        # 归一化
        t_gt_norm = t_gt / (np.linalg.norm(t_gt) + 1e-6)
        t_est_norm = t_est / (np.linalg.norm(t_est) + 1e-6)
        
        # 计算夹角
        dot_product = np.clip(np.dot(t_gt_norm, t_est_norm), -1.0, 1.0)
        trans_err_rad = np.arccos(dot_product)
        trans_err_deg = np.degrees(trans_err_rad)
        
        return rot_err_deg, trans_err_deg

    # 计算估计的相对位姿
    P_rel_est_12 = get_relative_pose(P_est1, P_est2)
    P_rel_est_13 = get_relative_pose(P_est1, P_est3)
    P_rel_est_23 = get_relative_pose(P_est2, P_est3)
    
    # 计算真值的相对位姿
    P_rel_gt_12 = get_relative_pose(P_gt1, P_gt2)
    P_rel_gt_13 = get_relative_pose(P_gt1, P_gt3)
    P_rel_gt_23 = get_relative_pose(P_gt2, P_gt3)

    err_12 = get_error_metrics(P_rel_gt_12, P_rel_est_12)
    err_13 = get_error_metrics(P_rel_gt_13, P_rel_est_13)
    err_23 = get_error_metrics(P_rel_gt_23, P_rel_est_23)

    return err_12, err_13, err_23

# --- 2. 辅助函数 (来自 Part 2) ---

def visualize_interactive_point_cloud(points_3d, colors, output_path='point_cloud_interactive.html',
                                     title='Interactive 3D Point Cloud'):
    """
    创建交互式3D点云可视化（使用plotly）
    points_3d: Nx3 数组，3D点坐标
    colors: Nx3 数组，每个点的RGB颜色 (0-1范围)
    output_path: 输出HTML文件路径
    title: 图表标题
    """
    # 将 0-1 范围的颜色转换为 'rgb(255, 0, 0)' 字符串格式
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
    print(f"  > 交互式点云可视化已保存到: {output_path}")
    print(f"  > 请用浏览器打开 {output_path} 查看交互式点云")

# --- 3. 主执行流程 ---

if __name__ == "__main__":
    
    print("--- Part 4: 生成最终提交结果 (含交互式点云) ---")
    
    # --- 步骤 1: 加载 Part 3 的结果 ---
    try:
        data = np.load('step8_ba_results.npz', allow_pickle=True)
        final_pose1 = data['final_pose1']
        final_pose2 = data['final_pose2']
        final_pose3 = data['final_pose3']
        clean_points_3d = data['clean_points_3d']
        clean_pts_2d_origins = data['clean_pts_2d_origins']
    except FileNotFoundError:
        print("错误: 'step8_ba_results.npz' 未找到。")
        print("请确保你已经成功运行 part3.py。")
        sys.exit()

    print(f"步骤 1: 成功加载 'step8_ba_results.npz'。")
    print(f"  > 优化后的点云数量: {len(clean_points_3d)}")

    # --- 步骤 2: 生成 poses.txt ---
    print("\n步骤 2: 正在保存位姿...")
    save_poses_txt(final_pose1, final_pose2, final_pose3, 'poses.txt')

    # --- 步骤 3: 提取颜色并保存 point_cloud.txt ---
    print("\n步骤 3: 正在提取颜色并保存点云 (TXT)...")
    colors_255 = get_colors_for_points(clean_pts_2d_origins) # (0-255) RGB
    save_point_cloud_txt(clean_points_3d, colors_255, 'point_cloud.txt')

    # --- 步骤 3.5: 生成交互式点云 (HTML) ---
    print("\n步骤 3.5: 正在生成交互式点云 (HTML)...")
    # 将颜色从 0-255 范围归一化到 0-1 范围
    colors_01 = colors_255 / 255.0
    visualize_interactive_point_cloud(clean_points_3d, colors_01,
                                     output_path='final_point_cloud_interactive.html',
                                     title='Final Cleaned 3D Point Cloud (Interactive)')

    # --- 步骤 4: 计算误差并生成 summary.txt ---
    print("\n步骤 4: 正在计算误差...")
    
    # 4.1. 重投影误差
    try:
        reprojection_error = float(input("请输入 part3.py 最终输出的'最终平均重投影误差 (仅内点)' (例如 0.3421): "))
    except ValueError:
        print("输入无效。使用 0.0 作为默认值。")
        reprojection_error = 0.0

    # 4.2. 位姿误差
    # ==========================================================
    # ！！！关键：请在此处填入你作业中提供的 4x4 真值外参矩阵 ！！！
    # ==========================================================

    P_gt1 = np.array([
            [0.0333426, -0.891497, 0.451799, -295.083],
            [0.428953, 0.421062, 0.799191, -501.735],
            [-0.902711, 0.167153, 0.396449, 407.882],
            [0.0, 0.0, 0.0, 1.0]
        ])
    P_gt2 = np.array([
            [0.264733, -0.847168, 0.460677, -309.358],
            [0.392519, 0.531021, 0.750963, -468.705],
            [-0.880821, -0.01798, 0.473108, 356.303],
            [0.0, 0.0, 0.0, 1.0]
        ])
    P_gt3 = np.array([
            [0.481513, -0.753669, 0.447357, -308.866],
            [0.331135, 0.629034, 0.703325, -434.898],
            [-0.811477, -0.190525, 0.552454, 301.313],
            [0.0, 0.0, 0.0, 1.0]
        ])

    if np.array_equal(P_gt1, np.eye(4)) or np.array_equal(P_gt2, np.eye(4)):
        print("\n警告：你正在使用默认的单位矩阵作为真值。")
        print("请在 part4.py 脚本中填入正确的 P_gt1, P_gt2, P_gt3 真值矩阵。")
        (rot_err_12, trans_err_12) = (0.0, 0.0)
        (rot_err_13, trans_err_13) = (0.0, 0.0)
        (rot_err_23, trans_err_23) = (0.0, 0.0)
    else:
        (err_12, err_13, err_23) = calculate_pose_errors(P_gt1, P_gt2, P_gt3, final_pose1, final_pose2, final_pose3)
        (rot_err_12, trans_err_12) = err_12
        (rot_err_13, trans_err_13) = err_13
        (rot_err_23, trans_err_23) = err_23
        
    print(f"  > 位姿误差 (1-2): 旋转 {rot_err_12:.4f} 度, 平移 {trans_err_12:.4f} 度")
    print(f"  > 位姿误差 (1-3): 旋转 {rot_err_13:.4f} 度, 平移 {trans_err_13:.4f} 度")
    print(f"  > 位姿误差 (2-3): 旋转 {rot_err_23:.4f} 度, 平移 {trans_err_23:.4f} 度")

    # 4.3. 保存 summary.txt
    with open('summary.txt', 'w') as f:
        f.write(f"点云数量: {len(clean_points_3d)}\n")
        f.write(f"重投影误差(像素): {reprojection_error}\n")
        f.write("\n--- 位姿误差 (度) ---\n")
        f.write(f"PoseError_1-2_Rotation(deg): {rot_err_12}\n")
        f.write(f"PoseError_1-2_Translation(deg): {trans_err_12}\n")
        f.write(f"PoseError_1-3_Rotation(deg): {rot_err_13}\n")
        f.write(f"PoseError_1-3_Translation(deg): {trans_err_13}\n")
        f.write(f"PoseError_2-3_Rotation(deg): {rot_err_23}\n")
        f.write(f"PoseError_2-3_Translation(deg): {trans_err_23}\n")
    print(f"  > 已保存误差总结到 'summary.txt'")
    
    print("\n--- Part 4 运行完毕 ---")
    print("所有编程部分的提交文件已生成。")
    print("(包括 final_point_cloud_interactive.html)")
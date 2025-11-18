import cv2
import numpy as np
from brute_force_match import hand_written_brute_force_knn
from RANSAC import hand_written_ransac, calculate_sampson_distance
from epilines import draw_epilines
from pysift import computeKeypointsAndDescriptors

# --- 1. 读取图片 ---

tag = 23

try:
    img1 = cv2.imread('00000023.jpg')
    img2 = cv2.imread('00000024.jpg')
    img1_gray = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    img2_gray = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    
    if img1 is None or img2 is None:
        raise FileNotFoundError
    
except FileNotFoundError:
    print("错误：图片不存在。")

print("步骤 1: 图像读取完成。")


# 对两张图分别执行检测和描述
kps1, descs1 = computeKeypointsAndDescriptors(img1_gray)
kps2, descs2 = computeKeypointsAndDescriptors(img2_gray)

#sift = cv2.SIFT_create()
#kps1, descs1 = sift.detectAndCompute(img1_gray, None)
#kps2, descs2 = sift.detectAndCompute(img2_gray, None)

# 将KeyPoint对象转换为NumPy数组，方便后续处理
# pts1 和 pts2 的形状为 (N, 2)
pts1 = np.array([kp.pt for kp in kps1])
pts2 = np.array([kp.pt for kp in kps2])


print(f"步骤 2: 特征提取完成。图1点数: {len(kps1)}, 图2点数: {len(kps2)}")


# 可视化并保存结果
img_kps1 = cv2.drawKeypoints(img1, kps1, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
img_kps2 = cv2.drawKeypoints(img2, kps2, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
cv2.imwrite(f'keypoint{tag}_img2.png', img_kps2)
cv2.imwrite(f'keypoint{tag}_img1.png', img_kps1)
print(f"  > 已保存 'keypoint{tag}_img1.png' 和 'keypoint{tag}_img2.png'")

# 检查描述子是否为空
if descs1 is None or descs2 is None or len(descs1) == 0 or len(descs2) == 0:
    print("错误：特征点提取失败或数量为0，后续步骤无法进行。")
    # 在这里可以停止脚本
else:
    print(f"  > 描述子1形状: {descs1.shape}, 描述子2形状: {descs2.shape}")

# --- 3. 手写暴力匹配 (Brute-Force) ---
# 执行匹配
raw_matches_indices = hand_written_brute_force_knn(descs1, descs2, k=3, ratio=0.80)

print(f"步骤 3: 暴力匹配完成。初始匹配点数: {len(raw_matches_indices)}")

# 可视化并保存结果
# 转换回 DMatch 对象以便于OpenCV绘图
dmatches = [cv2.DMatch(_queryIdx=idx1, _trainIdx=idx2, _distance=0) for idx1, idx2 in raw_matches_indices]
img_raw_matches = cv2.drawMatches(img1, kps1, img2, kps2, dmatches, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
cv2.imwrite(f'raw_matches{tag}.png', img_raw_matches)
print(f"  > 已保存 'step3_raw_matches{tag}.png'")

# --- 4. 手写RANSAC与几何验证 ---
# --- 执行RANSAC ---
# 准备RANSAC的输入点 (N, 2)
ransac_pts1 = np.array([pts1[idx1] for idx1, idx2 in raw_matches_indices])
ransac_pts2 = np.array([pts2[idx2] for idx1, idx2 in raw_matches_indices])

F_matrix, inlier_mask = hand_written_ransac(ransac_pts1, ransac_pts2, iterations=3000, threshold=1.0)

# --- 保存RANSAC结果 ---
if F_matrix is not None:
    print(f"步骤 4: RANSAC 几何验证完成。")
    print("  > 计算得到的基础矩阵 F:")
    print(F_matrix)

    # 可视化并保存结果
    # 筛选出 Inlier DMatch 对象
    inlier_dmatches = [dmatches[i] for i in range(len(dmatches)) if inlier_mask[i]]
    
    img_ransac_matches = cv2.drawMatches(img1, kps1, img2, kps2, inlier_dmatches, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    cv2.imwrite(f'ransac_matches{tag}.png', img_ransac_matches)
    print(f"  > 已保存 'ransac_matches{tag}.png'")
else:
    print("步骤 4: RANSAC 失败，未能找到模型。")

# --- 5. 验证匹配精度 (误差计算与核线可视化) ---

if F_matrix is not None:
    # 1. 计算最终误差
    inlier_pts1 = ransac_pts1[inlier_mask]
    inlier_pts2 = ransac_pts2[inlier_mask]
    final_errors = calculate_sampson_distance(F_matrix, inlier_pts1, inlier_pts2)
    mean_error = np.mean(final_errors)
    
    print(f"步骤 5: 精度验证完成。")
    print(f"  > RANSAC 内点的平均 Sampson 距离 (几何误差): {mean_error:.4f} 像素")

    # 2. 可视化核线
    # 选择10个点来可视化
    sample_indices = np.random.choice(len(inlier_pts1), 10, replace=False)
    img1_epilines, img2_epilines = draw_epilines(img1, img2, F_matrix, inlier_pts1[sample_indices], inlier_pts2[sample_indices])
    
    # 拼接图像
    h1, w1 = img1_epilines.shape[:2]
    h2, w2 = img2_epilines.shape[:2]
    vis_epilines = np.zeros((max(h1, h2), w1 + w2, 3), dtype=np.uint8)
    vis_epilines[:h1, :w1] = img1_epilines
    vis_epilines[:h2, w1:] = img2_epilines

    cv2.imwrite(f'epilines{tag}.png', vis_epilines)
    print(f"  > 已保存 'epilines{tag}.png'")
    
    # 最终保存所有结果
    np.savez(f'step5_part1_results_{tag}.npz',
             F=F_matrix,
             pts1=inlier_pts1,
             pts2=inlier_pts2,
             kps1_full=pts1,
             kps2_full=pts2,
             descs1_full=descs1,
             descs2_full=descs2,
             inlier_mask=inlier_mask)
    print(f"  > 已将基础矩阵 F 和内点保存到 'step5_part1_results_{tag}.npz'")

else:
    print("步骤 5: RANSAC失败，跳过误差计算和核线可视化。")

print("\n--- Part 1 结束 ---")

import numpy as np
from scipy.spatial.distance import cdist # 用于暴力匹配

def hand_written_brute_force_knn(descs1, descs2, k=2, ratio=0.75):
    """
    使用 NumPy/SciPy 手写暴力匹配
    descs1: (N, 128)
    descs2: (M, 128)
    """
    # 1. 计算描述子之间的欧氏距离
    # dists[i, j] 表示 descs1[i] 和 descs2[j] 之间的距离
    dists = cdist(descs1, descs2, 'euclidean')
    
    # 2. 对每一行（descs1中的每个点）找到最近的 k 个邻居
    # argsort 会返回排序后的索引
    indices = np.argsort(dists, axis=1)[:, :k] # (N, k)
    
    # 3. 提取这 k 个邻居的距离
    # (这里需要一些NumPy索引技巧)
    k_dists = np.array([dists[i, indices[i]] for i in range(len(dists))]) # (N, k)

    # 4. 应用 Lowe's Ratio Test
    good_matches = []
    for i in range(len(k_dists)):
        if k_dists[i, 0] < ratio * k_dists[i, 1]:
            # 这是一个 "好" 匹配
            # 存储 (img1中的索引, img2中的索引)
            good_matches.append((i, indices[i, 0]))
            
    return good_matches
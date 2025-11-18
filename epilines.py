import cv2
import numpy as np

def draw_epilines(img1, img2, F, pts1, pts2):
    """
    在图像上绘制核线
    F: 基础矩阵
    pts1, pts2: (N, 2) 形状的内点
    """
    img1_color = img1.copy()
    img2_color = img2.copy()
    
    # 转换为齐次坐标
    pts1_h = np.hstack((pts1, np.ones((len(pts1), 1))))
    pts2_h = np.hstack((pts2, np.ones((len(pts2), 1))))

    # 1. 在图2上绘制对应图1特征点的核线
    # l' = F * x
    lines2 = (F @ pts1_h.T).T # (N, 3)
    for l, pt1, pt2 in zip(lines2, pts1, pts2):
        color = tuple(np.random.randint(0, 255, 3).tolist())
        x0, y0 = 0, -l[2] / l[1] # 计算线与y轴的交点
        x1, y1 = img2.shape[1], -(l[2] + l[0] * img2.shape[1]) / l[1] # 计算线与x=width的交点
        
        img2_color = cv2.line(img2_color, (int(x0), int(y0)), (int(x1), int(y1)), color, 1)
        img2_color = cv2.circle(img2_color, (int(pt2[0]), int(pt2[1])), 5, color, -1)
        
    # 2. 在图1上绘制对应图2特征点的核线
    # l = x'T * F
    lines1 = (pts2_h @ F.T) # (N, 3)
    for l, pt1, pt2 in zip(lines1, pts1, pts2):
        color = tuple(np.random.randint(0, 255, 3).tolist())
        x0, y0 = 0, -l[2] / l[1]
        x1, y1 = img1.shape[1], -(l[2] + l[0] * img1.shape[1]) / l[1]
        
        img1_color = cv2.line(img1_color, (int(x0), int(y0)), (int(x1), int(y1)), color, 1)
        img1_color = cv2.circle(img1_color, (int(pt1[0]), int(pt1[1])), 5, color, -1)

    return img1_color, img2_color
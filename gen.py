import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt

from config import CFG

def generate_pattern(cfg: CFG) -> np.ndarray:
    """
    RGBW 4行 × 横方向グラデーションのパターンを生成。
    Coarse 調整用: 等間隔 n_grad_steps の長方形。
    4隅に ArUco マーカー設置。
    """
    w, h = cfg.pattern_size
    # pad = 60                                  # マージン
    pad = cfg.pad
    canvas = np.ones((h, w, 3), np.uint8) * 255

    # グラデーション領域
    grad_h = (h - 2 * pad) // 4
    grad_w = w - 2 * pad

    xs = np.linspace(0, 255, cfg.n_grad_steps).astype(int)

    # 行方向 : R, G, B, W
    base_colors = [
        np.array([1, 0, 0]),
        np.array([0, 1, 0]),
        np.array([0, 0, 1]),
        np.array([1, 1, 1]),
    ]

    for row, base in enumerate(base_colors):
        y0 = pad + row * grad_h
        for i, v in enumerate(xs):
            x0 = pad + int(i * grad_w / cfg.n_grad_steps)
            x1 = pad + int((i + 1) * grad_w / cfg.n_grad_steps)
            color = (base * v).astype(np.uint8).tolist()
            cv.rectangle(canvas, (x0, y0), (x1, y0 + grad_h), color, -1)

    # ArUco マーカー
    aruco_dict = cv.aruco.getPredefinedDictionary(cfg.dict_name)
    marker_size = 120
    positions = [
        (0, 0),                 # 左上: id 0
        (w - marker_size, 0),   # 右上: id 1
        (w - marker_size, h - marker_size),  # 右下: id 2
        (0, h - marker_size),   # 左下: id 3
    ]
    for pos, mid in zip(positions, cfg.marker_ids):
        marker = cv.aruco.generateImageMarker(aruco_dict, mid, marker_size)
        x, y = pos
        canvas[y:y+marker_size, x:x+marker_size] = cv.cvtColor(marker, cv.COLOR_GRAY2BGR)

    # add margin outside
    canvas = cv.copyMakeBorder(canvas, pad, pad, pad, pad, cv.BORDER_CONSTANT, value=(255, 255, 255))

    return canvas

c = CFG()
c.marker_ids = [0, 1, 2, 3]  # 基準マーカー ID
img_ref = generate_pattern(c)
cv.imwrite("pattern_ref.png", img_ref)

c.marker_ids = [10, 11, 12, 13]  # 調整対象マーカー ID
img_tgt = generate_pattern(c)
cv.imwrite("pattern_tgt.png", img_tgt)

from dataclasses import dataclass
import cv2 as cv

@dataclass
class CFG:
    pattern_size: tuple[int, int] = (1920, 1080)   # 必ず発行パターンと同一
    n_grad_steps: int = 64+1
    blur_kernel: int = 5
    pad: int = 120
    # ArUco
    dict_name: int = cv.aruco.DICT_4X4_50
    ids_ref:  tuple[int, int, int, int] = (0, 1, 2, 3)      # 基準
    ids_tgt:  tuple[int, int, int, int] = (10, 11, 12, 13)  # 調整対象

C = CFG()

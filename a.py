import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Dict, List, Tuple

from config import CFG, C  # cfg.py から設定をインポート


params = cv.aruco.DetectorParameters()
params.adaptiveThreshWinSizeMin  = 3     # default 3
params.adaptiveThreshWinSizeMax  = 30    # default 23
params.adaptiveThreshWinSizeStep = 5     # default 10
params.adaptiveThreshConstant    = 7     # default 7
params.minMarkerPerimeterRate    = 0.005  # default 0.03
params.maxMarkerPerimeterRate    = 4.0   # default 4.0
# detector = cv.aruco.ArucoDetector(cv.aruco.getPredefinedDictionary(C.dict_name), params)

# ──────────────────────────────────────
# 1. ArUco 検出 → 射影補正
# ──────────────────────────────────────
def find_homography(frame_bgr: np.ndarray,
                    ids_need: tuple[int, int, int, int],
                    cfg: CFG = C) -> np.ndarray | None:
    """
    指定した 4 ID がそろえば homography (3×3) を返す。なければ None。
    """
    aruco_dict = cv.aruco.getPredefinedDictionary(cfg.dict_name)
    corners, ids, _ = cv.aruco.detectMarkers(frame_bgr, aruco_dict, parameters=params)
    if ids is None:
        return None

    ids = ids.flatten()
    pts: Dict[int, np.ndarray] = {}
    for cid, corner in zip(ids, corners):
        if cid in ids_need:
            pts[cid] = corner[0].mean(axis=0)   # centroid

    if len(pts) != 4:
        return None

    # ids_need の順で並べる: [LU, RU, RD, LD]
    src = np.float32([pts[i] for i in ids_need])
    w, h = cfg.pattern_size
    dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    H = cv.getPerspectiveTransform(src, dst)
    return H


def warp(frame_bgr: np.ndarray, H: np.ndarray, cfg: CFG = C) -> np.ndarray:
    w, h = cfg.pattern_size
    return cv.warpPerspective(frame_bgr, H, (w, h))


# ──────────────────────────────────────
# 2. グラデーション値抽出
# ──────────────────────────────────────
def extract_gradients(warped_bgr: np.ndarray, cfg: CFG = C) -> Dict[str, np.ndarray]:
    h = warped_bgr.shape[0]
    grad_h = (h - 2 * cfg.pad) // 4
    # warped_blur = cv.GaussianBlur(warped_bgr, (cfg.blur_kernel, cfg.blur_kernel), 0)
    warped_blur = warped_bgr.copy()

    rows = ("R", "G", "B", "W")
    out = {}
    for r, tag in enumerate(rows):
        y0 = cfg.pad + r * grad_h
        strip = warped_blur[y0:y0 + grad_h, cfg.pad:-cfg.pad]              # (H, W, 3)
        step_w = strip.shape[1] / cfg.n_grad_steps
        vals = []
        for i in range(cfg.n_grad_steps):
            x0 = int(i     * step_w)
            x1 = int((i+1) * step_w)
            patch = strip[:, x0:x1]
            mean_rgb = patch.reshape(-1, 3).mean(axis=0)[::-1]  # BGR→RGB
            vals.append(mean_rgb)
        out[tag] = np.stack(vals)   # (n,3)
    return out


# ──────────────────────────────────────
# 3. Matplotlib ライブプロット準備
# ──────────────────────────────────────
def init_plot(cfg: CFG = C):
    plt.ion()
    fig, axes = plt.subplots(4, 3, figsize=(10, 8), sharex=True, sharey=True)
    xs = np.linspace(0, 255, cfg.n_grad_steps)

    lines = {}  # {(row, col, 'ref'|'tgt'): Line2D}

    for r, tag in enumerate(("R", "G", "B", "W")):
        for c, (ch, col) in enumerate(zip("RGB", "rgb")):
            ax = axes[r, c]
            if r == 0: ax.set_title(f"{ch}")
            if c == 0: ax.set_ylabel(tag)
            if r == 3: ax.set_xlabel("Input (0–255)")
            ax.set_xlim(0, 255); ax.set_ylim(0, 260)
            ax.grid(True)

            l_ref, = ax.plot(xs, np.zeros_like(xs), color=col, label="Ref")
            l_tgt, = ax.plot(xs, np.zeros_like(xs), color=col, linestyle="--", label="Tgt")
            lines[(r, c, 'ref')] = l_ref
            lines[(r, c, 'tgt')] = l_tgt

    handles = [lines[(0,0,'ref')], lines[(0,0,'tgt')]]
    fig.legend(handles, ["Ref", "Tgt"], loc="upper right")
    fig.tight_layout()
    return fig, lines


def update_plot(lines, data_ref, data_tgt, cfg: CFG = C):
    xs = np.linspace(0, 255, cfg.n_grad_steps)
    for r, tag in enumerate(("R", "G", "B", "W")):
        for c in range(3):
            if data_ref:
                lines[(r, c, 'ref')].set_ydata(data_ref[tag][:, c])
            if data_tgt:
                lines[(r, c, 'tgt')].set_ydata(data_tgt[tag][:, c])
            # # update yaxis limits
            # if data_ref or data_tgt:
            #     ma = max(
            #         data_ref[tag][:, c].max() if data_ref else 0,
            #         data_tgt[tag][:, c].max() if data_tgt else 0
            #     )
            #     lines[(r, c, 'ref')].axes.set_ylim(0, ma + 20)
            #     lines[(r, c, 'tgt')].axes.set_ylim(0, ma + 20)
    plt.draw(); plt.pause(0.001)


# ──────────────────────────────────────
# 4. メインループ
# ──────────────────────────────────────
def main():
    cap = cv.VideoCapture(0)   # OS により backend を調整
    if not cap.isOpened():
        raise RuntimeError("Webカメラを開けません")

    fig, lines = init_plot()
    print("Press ESC to quit")

    latest_ref = None
    latest_tgt = None

    last_href = None
    last_htgt = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 低解像度プレビュー用に縮小
        # preview = cv.resize(frame, (0,0), fx=0.5, fy=0.5)
        # cv.imshow("preview", preview)
        cv.imshow("Camera Feed", frame)

        # ── 基準モニタ
        H_ref = find_homography(frame, C.ids_ref)
        if H_ref is not None:
            print("Found reference markers")
            last_href = H_ref

        if last_href is not None:
            warped = warp(frame, last_href)
            latest_ref = extract_gradients(warped)

        # ── 調整対象モニタ
        H_tgt = find_homography(frame, C.ids_tgt)
        if H_tgt is not None:
            print("Found target markers")
            last_htgt = H_tgt

        if last_htgt is not None:
            warped = warp(frame, last_htgt)
            latest_tgt = extract_gradients(warped)

        # グラフ更新
        update_plot(lines, latest_ref, latest_tgt)

        # 終了判定
        if cv.waitKey(1) & 0xFF == 27:   # ESC
            break

    cap.release()
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()

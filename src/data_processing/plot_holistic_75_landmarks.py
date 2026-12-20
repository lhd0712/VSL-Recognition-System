"""Vẽ sơ đồ toàn cảnh 75 điểm mốc MediaPipe Holistic (225D) dùng trong đồ án VSL400.

Hiển thị:
- Panel A: Khung hình thật VSL400 (000044.mp4, "Cửa sổ", Frame 36/67) phủ đủ 75 khớp thật.
- Panel B: Sơ đồ giải phẫu 33 khớp Pose [126:225] đánh số rõ 0..32 (phân 3 vùng).
- Panel C: Phóng to 21 khớp Tay phải [0:63] & 21 khớp Tay trái [63:126] đánh số rõ 0..20.
- Panel D: Cấu trúc thanh vector 225D tĩnh + 225D vận tốc = Tensor (64 × 450D) & Face Mesh bị loại bỏ.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VIDEO_PATH = PROJECT_ROOT / "data" / "raw" / "Part_1" / "split_1" / "front_view" / "000044.mp4"
NPY_PATH = PROJECT_ROOT / "data" / "processed" / "landmarks_holistic" / "Part_1" / "front_view" / "000044_001.npy"
OUT_PATH = PROJECT_ROOT / "reports" / "figures" / "fig_holistic_75_landmarks_overview.png"

FRAME_IDX = 36

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Ngón cái (Thumb)
    (0, 5), (5, 6), (6, 7), (7, 8),        # Ngón trỏ (Index)
    (0, 9), (9, 10), (10, 11), (11, 12),   # Ngón giữa (Middle)
    (0, 13), (13, 14), (14, 15), (15, 16), # Ngón áp út (Ring)
    (0, 17), (17, 18), (18, 19), (19, 20), # Ngón út (Pinky)
    (5, 9), (9, 13), (13, 17),             # Cung lòng bàn tay
]

POSE_FACE_CONN = [(0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10)]
POSE_UPPER_CONN = [
    (11, 12),
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
]
POSE_LOWER_CONN = [
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
]

COLOR_RH = "#dc2626"      # Đỏ - Tay phải
COLOR_LH = "#16a34a"      # Xanh lá - Tay trái
COLOR_HEAD = "#d97706"    # Cam đậm - Pose đầu (0..10)
COLOR_UPPER = "#2563eb"   # Xanh dương - Pose thân trên (11..22)
COLOR_LOWER = "#7c3aed"   # Tím - Pose hông & chân (23..32)
COLOR_FACE_DROP = "#64748b"


def pose_color(idx: int) -> str:
    if idx <= 10:
        return COLOR_HEAD
    if idx <= 22:
        return COLOR_UPPER
    return COLOR_LOWER


def draw_real_frame_panel(ax: plt.Axes, img_rgb: np.ndarray, rh: np.ndarray, lh: np.ndarray, pose: np.ndarray) -> None:
    ax.set_facecolor("#f1f5f9")
    # Ảnh video chiếm khung [0, 1] x [0, 1]
    ax.imshow(img_rgb, extent=(0.0, 1.0, 1.0, 0.0), aspect="equal")
    # Vùng ngoài khung dưới (y > 1.0) cho khớp ngoại suy
    ax.add_patch(patches.Rectangle((0.0, 1.0), 1.0, 0.28, facecolor="#e2e8f0", edgecolor="none", zorder=0))
    ax.axhline(1.0, color="#334155", linestyle="--", linewidth=1.2, zorder=2)
    ax.text(
        0.5, 1.245,
        "Vùng ngoài mép dưới khung hình (y > 1,0): Khớp chân 25..32 do MediaPipe ngoại suy",
        ha="center", va="center", fontsize=8.5, color="#475569", style="italic", zorder=3,
    )

    # Vẽ Pose (33 khớp)
    for a, b in POSE_FACE_CONN:
        ax.plot([pose[a, 0], pose[b, 0]], [pose[a, 1], pose[b, 1]], color=COLOR_HEAD, lw=1.6, alpha=0.9, zorder=4)
    for a, b in POSE_UPPER_CONN:
        ax.plot([pose[a, 0], pose[b, 0]], [pose[a, 1], pose[b, 1]], color=COLOR_UPPER, lw=2.2, alpha=0.9, zorder=4)
    for a, b in POSE_LOWER_CONN:
        ls = "--" if (pose[a, 1] > 1.0 or pose[b, 1] > 1.0) else "-"
        ax.plot([pose[a, 0], pose[b, 0]], [pose[a, 1], pose[b, 1]], color=COLOR_LOWER, lw=2.0, linestyle=ls, alpha=0.85, zorder=4)

    for idx in range(33):
        c = pose_color(idx)
        ax.scatter(pose[idx, 0], pose[idx, 1], s=26, color=c, edgecolors="white", linewidths=0.7, zorder=5)

    # Điểm trung tâm ngực (Chest-Centering)
    chest = (pose[11, :2] + pose[12, :2]) / 2.0
    ax.scatter(chest[0], chest[1], s=140, marker="*", color="#facc15", edgecolors="#1e293b", linewidths=0.9, zorder=7)
    ax.annotate(
        "Gốc ngực (11+12)/2",
        xy=(chest[0], chest[1]), xytext=(0.50, 0.70),
        ha="center", va="center", fontsize=8.4, fontweight="bold", color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.2", fc="#fef08a", ec="#ca8a04", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#854d0e", lw=1.0), zorder=8,
    )

    # Vẽ 2 bàn tay (42 khớp)
    for pts, col in [(rh, COLOR_RH), (lh, COLOR_LH)]:
        for a, b in HAND_CONNECTIONS:
            ax.plot([pts[a, 0], pts[b, 0]], [pts[a, 1], pts[b, 1]], color=col, lw=1.8, zorder=6)
        ax.scatter(pts[:, 0], pts[:, 1], s=22, color=col, edgecolors="white", linewidths=0.6, zorder=7)

    # Chú thích vùng mặt đã bỏ 478 điểm
    ax.annotate(
        "Face Mesh (478 điểm)\nĐÃ BỎ (mặt bị làm mờ)",
        xy=(pose[0, 0], pose[0, 1] - 0.01), xytext=(0.50, 0.14),
        ha="center", va="center", fontsize=8.8, fontweight="bold", color="#334155",
        bbox=dict(boxstyle="round,pad=0.35", fc="#f8fafc", ec="#64748b", lw=1.0, ls="--"),
        arrowprops=dict(arrowstyle="->", color="#475569", lw=1.1), zorder=8,
    )

    # Chú thích 2 tay đặt gọn ra 2 bên với mũi tên chỉ vào cổ tay
    ax.annotate(
        "Tay phải\n(21 khớp)",
        xy=(rh[0, 0], rh[0, 1]), xytext=(0.24, 0.52),
        ha="center", va="center", fontsize=8.5, fontweight="bold", color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.22", fc="#fee2e2", ec=COLOR_RH, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=COLOR_RH, lw=1.1), zorder=8,
    )
    ax.annotate(
        "Tay trái\n(21 khớp)",
        xy=(lh[0, 0], lh[0, 1]), xytext=(0.76, 0.52),
        ha="center", va="center", fontsize=8.5, fontweight="bold", color="#166534",
        bbox=dict(boxstyle="round,pad=0.22", fc="#dcfce7", ec=COLOR_LH, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=COLOR_LH, lw=1.1), zorder=8,
    )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(1.28, 0.0)
    ax.set_xlabel("Trục x (chuẩn hóa [0, 1] từ trái → phải)", fontsize=9.5, color="#334155")
    ax.set_ylabel("Trục y (chuẩn hóa từ trên → dưới)", fontsize=9.5, color="#334155")
    ax.set_title(
        "A. Dữ liệu thật VSL400 (000044.mp4 · Từ 'Cửa sổ' · Frame 36/67)\n"
        "75 khớp trích xuất giữ lại (225 chiều) phủ trên khung hình gốc 1080×1080",
        fontsize=11, fontweight="bold", color="#0f172a", pad=10,
    )
    ax.tick_params(labelsize=8.5, colors="#475569")


def draw_pose_diagram_panel(ax: plt.Axes) -> None:
    ax.set_facecolor("#f8fafc")
    # Tọa độ chuẩn giải phẫu dễ đọc (x in [0,1], y in [0,1] với y=0 trên cùng)
    pts = {
        0:  (0.50, 0.14),   # Nose
        1:  (0.535, 0.105), # Left eye inner
        2:  (0.56, 0.105),  # Left eye
        3:  (0.585, 0.105), # Left eye outer
        4:  (0.465, 0.105), # Right eye inner
        5:  (0.44, 0.105),  # Right eye
        6:  (0.415, 0.105), # Right eye outer
        7:  (0.625, 0.125), # Left ear
        8:  (0.375, 0.125), # Right ear
        9:  (0.535, 0.175), # Mouth left
        10: (0.465, 0.175), # Mouth right
        11: (0.66, 0.28),   # Left shoulder
        12: (0.34, 0.28),   # Right shoulder
        13: (0.76, 0.42),   # Left elbow
        14: (0.24, 0.42),   # Right elbow
        15: (0.83, 0.56),   # Left wrist
        16: (0.17, 0.56),   # Right wrist
        17: (0.88, 0.62),   # Left pinky
        18: (0.12, 0.62),   # Right pinky
        19: (0.85, 0.64),   # Left index
        20: (0.15, 0.64),   # Right index
        21: (0.80, 0.61),   # Left thumb
        22: (0.20, 0.61),   # Right thumb
        23: (0.60, 0.56),   # Left hip
        24: (0.40, 0.56),   # Right hip
        25: (0.61, 0.74),   # Left knee
        26: (0.39, 0.74),   # Right knee
        27: (0.61, 0.89),   # Left ankle
        28: (0.39, 0.89),   # Right ankle
        29: (0.58, 0.94),   # Left heel
        30: (0.42, 0.94),   # Right heel
        31: (0.67, 0.94),   # Left foot index
        32: (0.33, 0.94),   # Right foot index
    }

    # Vẽ khung mặt ellipse mờ để dễ hình dung vùng đầu
    ax.add_patch(patches.Ellipse((0.50, 0.13), 0.23, 0.14, fc="#fef3c7", ec="#f59e0b", lw=1.0, ls=":", alpha=0.65, zorder=1))

    for a, b in POSE_FACE_CONN:
        ax.plot([pts[a][0], pts[b][0]], [pts[a][1], pts[b][1]], color=COLOR_HEAD, lw=1.6, zorder=2)
    for a, b in POSE_UPPER_CONN:
        ax.plot([pts[a][0], pts[b][0]], [pts[a][1], pts[b][1]], color=COLOR_UPPER, lw=2.8, zorder=2)
    for a, b in POSE_LOWER_CONN:
        ax.plot([pts[a][0], pts[b][0]], [pts[a][1], pts[b][1]], color=COLOR_LOWER, lw=2.4, zorder=2)

    # Điểm Chest-Centering giữa vai 11-12
    ax.scatter(0.50, 0.28, s=160, marker="*", color="#facc15", edgecolors="#1e293b", lw=0.9, zorder=5)
    ax.text(0.50, 0.245, "Chest (11+12)/2\n(gốc mới GĐ04)", ha="center", va="bottom",
            fontsize=8, fontweight="bold", color="#854d0e")

    # Gốc hông mặc định MediaPipe (23+24)/2
    ax.scatter(0.50, 0.56, s=75, marker="D", color="#e9d5ff", edgecolors="#6d28d9", lw=1.1, zorder=4)
    ax.text(0.50, 0.59, "Hông (23+24)/2\n(gốc z=0 thô)", ha="center", va="top",
            fontsize=7.6, color="#5b21b6", style="italic")

    # Offset nhãn cho từng khớp Pose để không đè nhau
    label_offsets = {
        0:  (0.0,  0.022),
        1:  (0.005, -0.024),
        2:  (0.015, -0.042),
        3:  (0.032, -0.024),
        4:  (-0.005, -0.024),
        5:  (-0.015, -0.042),
        6:  (-0.032, -0.024),
        7:  (0.036, 0.005),
        8:  (-0.036, 0.005),
        9:  (0.035, 0.014),
        10: (-0.035, 0.014),
        11: (0.035, -0.018),
        12: (-0.035, -0.018),
        13: (0.040, -0.010),
        14: (-0.040, -0.010),
        15: (0.042, -0.015),
        16: (-0.042, -0.015),
        17: (0.042, 0.004),
        18: (-0.042, 0.004),
        19: (0.015, 0.035),
        20: (-0.015, 0.035),
        21: (-0.036, 0.020),
        22: (0.036, 0.020),
        23: (0.038, -0.010),
        24: (-0.038, -0.010),
        25: (0.040, 0.0),
        26: (-0.040, 0.0),
        27: (0.040, -0.010),
        28: (-0.040, -0.010),
        29: (-0.028, 0.028),
        30: (0.028, 0.028),
        31: (0.042, 0.015),
        32: (-0.042, 0.015),
    }

    for idx, (x, y) in pts.items():
        col = pose_color(idx)
        size = 80 if idx in (11, 12, 23, 24) else 52
        ax.scatter(x, y, s=size, color=col, edgecolors="white", lw=0.9, zorder=4)
        dx, dy = label_offsets[idx]
        ax.text(
            x + dx, y + dy, str(idx),
            ha="center", va="center", fontsize=8.3, fontweight="bold", color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec=col, lw=0.7, alpha=0.92),
            zorder=6,
        )

    # Hộp chú giải 3 nhóm Pose đặt gọn ở đáy Panel B (transAxes y=0.015 là đáy!)
    legend_text = (
        "• 0–10 (Cam): 11 điểm vùng đầu thô (mũi, mắt, tai, miệng)\n"
        "• 11–22 (Xanh): 12 điểm thân trên (vai 11–12, khuỷu 13–14, cổ/bàn tay 15–22)\n"
        "• 23–32 (Tím): 10 điểm hông, gối, cổ/bàn chân (ngoại suy khi quay nửa thân)"
    )
    ax.text(
        0.50, 0.015, legend_text,
        ha="center", va="bottom", fontsize=7.8, color="#1e293b",
        bbox=dict(boxstyle="round,pad=0.32", fc="white", ec="#cbd5e1", lw=0.9),
        transform=ax.transAxes, zorder=7,
    )

    ax.set_xlim(0.02, 0.98)
    ax.set_ylim(1.16, 0.02)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(
        "B. Tư thế Pose — 33 khớp [126:225] (99 chiều)\nĐánh số đầy đủ 0..32 theo chuẩn BlazePose",
        fontsize=11, fontweight="bold", color="#0f172a", pad=10,
    )


def compute_hand_label_offsets(pts_2d: np.ndarray, span: float) -> dict[int, tuple[float, float]]:
    """Chọn vị trí đặt nhãn tối ưu quanh từng khớp để không nhãn nào chồng đè lên nhau."""
    placed: list[np.ndarray] = []
    offsets: dict[int, tuple[float, float]] = {}

    # Cổ tay 0 luôn đặt xuống dưới nổi bật
    w_off = np.array([0.0, span * 0.10])
    offsets[0] = (float(w_off[0]), float(w_off[1]))
    placed.append(pts_2d[0] + w_off)

    # Đặt các đầu ngón tay trước (đẩy thẳng ra ngoài theo hướng ngón), rồi tới các khớp bên trong
    order = [4, 8, 12, 16, 20, 1, 5, 9, 13, 17, 2, 3, 6, 7, 10, 11, 14, 15, 18, 19]
    parent_map = {
        1: 0, 2: 1, 3: 2, 4: 3,
        5: 0, 6: 5, 7: 6, 8: 7,
        9: 0, 10: 9, 11: 10, 12: 11,
        13: 0, 14: 13, 15: 14, 16: 15,
        17: 0, 18: 17, 19: 18, 20: 19,
    }
    radii = [span * 0.068, span * 0.092, span * 0.118]
    angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)

    for idx in order:
        p = pts_2d[idx]
        if idx in (4, 8, 12, 16, 20):
            u = p - pts_2d[parent_map[idx]]
            u = u / (np.linalg.norm(u) + 1e-6)
            off = u * (span * 0.085)
            cand_pos = p + off
            if all(np.linalg.norm(cand_pos - q) > span * 0.095 for q in placed):
                offsets[idx] = (float(off[0]), float(off[1]))
                placed.append(cand_pos)
                continue

        best_score = -1e9
        best_off = np.array([0.0, span * 0.07])
        for r in radii:
            for ang in angles:
                off = np.array([r * np.cos(ang), r * np.sin(ang)])
                pos = p + off
                # Khoảng cách tới tất cả nhãn đã đặt (ưu tiên cao nhất)
                min_lbl_dist = min(np.linalg.norm(pos - q) for q in placed)
                # Khoảng cách tới các khớp khác
                other_dists = [np.linalg.norm(pos - pts_2d[j]) for j in range(21) if j != idx]
                min_joint_dist = min(other_dists)
                # Phạt nhẹ nếu bán kính lớn để nhãn luôn bám gần khớp chủ của nó
                score = min(min_lbl_dist, span * 0.14) * 2.0 + min(min_joint_dist, span * 0.10) - r * 0.28
                if score > best_score:
                    best_score = score
                    best_off = off
        offsets[idx] = (float(best_off[0]), float(best_off[1]))
        placed.append(p + best_off)

    return offsets


def draw_hand_panel(ax: plt.Axes, pts: np.ndarray, title: str, color: str, bg_tint: str) -> None:
    ax.set_facecolor(bg_tint)
    pts2d = pts[:, :2]

    for a, b in HAND_CONNECTIONS:
        ax.plot([pts2d[a, 0], pts2d[b, 0]], [pts2d[a, 1], pts2d[b, 1]], color=color, lw=2.3, zorder=2)

    xs, ys = pts2d[:, 0], pts2d[:, 1]
    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = ys.min(), ys.max()
    cx, cy = (x_min + x_max) / 2.0, (y_min + y_max) / 2.0
    span = max(x_max - x_min, y_max - y_min, 0.05)
    half = span * 0.72

    offsets = compute_hand_label_offsets(pts2d, span)
    for idx in range(21):
        is_wrist = (idx == 0)
        sz = 115 if is_wrist else 48
        fc = "#facc15" if is_wrist else color
        ec = "#0f172a" if is_wrist else "white"
        ax.scatter(pts2d[idx, 0], pts2d[idx, 1], s=sz, color=fc, edgecolors=ec, lw=1.1, zorder=4)
        dx, dy = offsets[idx]
        lbl = f"0 (Cổ tay)" if is_wrist else str(idx)
        ax.text(
            pts2d[idx, 0] + dx, pts2d[idx, 1] + dy, lbl,
            ha="center", va="center",
            fontsize=7.8 if not is_wrist else 8.2,
            fontweight="bold", color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.13", fc="#fef08a" if is_wrist else "white", ec=color, lw=0.75, alpha=0.94),
            zorder=6,
        )

    ax.text(
        0.02, 0.03,
        "1–4: Cái · 5–8: Trỏ · 9–12: Giữa · 13–16: Áp út · 17–20: Út",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=7.6, color="#334155",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cbd5e1", lw=0.7, alpha=0.9),
    )

    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy + half, cy - half)  # invert_yaxis để tay đứng đúng chiều ảnh
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=10.2, fontweight="bold", color="#0f172a", pad=7)


def draw_vector_bar_panel(ax: plt.Axes) -> None:
    ax.set_facecolor("white")
    ax.set_xlim(0, 295)
    ax.set_ylim(0, 10)
    ax.axis("off")

    blocks = [
        (0,   63, "#fee2e2", COLOR_RH,    "Tay phải [0:63]\n21 khớp × 3 (x,y,z) = 63D"),
        (63,  63, "#dcfce7", COLOR_LH,    "Tay trái [63:126]\n21 khớp × 3 (x,y,z) = 63D"),
        (126, 33, "#fef3c7", COLOR_HEAD,  "Pose đầu [126:159]\n0..10 (11×3 = 33D)"),
        (159, 36, "#dbeafe", COLOR_UPPER, "Pose thân trên [159:195]\n11..22 (12×3 = 36D)"),
        (195, 30, "#ede9fe", COLOR_LOWER, "Pose hông/chân\n[195:225] (30D)"),
    ]

    for x0, w, fc, ec, label in blocks:
        rect = patches.FancyBboxPatch(
            (x0 + 0.6, 3.6), w - 1.2, 4.4,
            boxstyle="round,pad=0.2,rounding_size=0.4",
            facecolor=fc, edgecolor=ec, linewidth=1.8,
        )
        ax.add_patch(rect)
        ax.text(x0 + w / 2.0, 5.8, label, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#0f172a")

    # Dấu ngoặc tổng 225D
    ax.plot([0.6, 224.4], [2.6, 2.6], color="#0f172a", lw=1.6)
    ax.plot([0.6, 0.6], [2.6, 3.2], color="#0f172a", lw=1.6)
    ax.plot([224.4, 224.4], [2.6, 3.2], color="#0f172a", lw=1.6)
    ax.text(
        112.5, 1.35,
        "Tổng vector trích xuất MediaPipe = 75 khớp × 3 (x, y, z) = 225D tọa độ tĩnh   →   + 225D vận tốc (ΔP_t)   =   Tensor đầu vào (64 × 450D)",
        ha="center", va="center", fontsize=10.2, fontweight="bold", color="#0f172a",
    )

    # Khối Face Mesh đã loại bỏ bên phải
    drop_rect = patches.FancyBboxPatch(
        (233, 3.6), 60, 4.4,
        boxstyle="round,pad=0.2,rounding_size=0.4",
        facecolor="#f1f5f9", edgecolor=COLOR_FACE_DROP, linewidth=1.6, linestyle="--", hatch="//",
    )
    ax.add_patch(drop_rect)
    ax.text(
        263, 5.8,
        "Face Mesh: 478 điểm (1.434D)\nĐÃ LOẠI BỎ (mặt bị làm mờ)",
        ha="center", va="center", fontsize=8.8, fontweight="bold", color="#334155",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.88),
    )

    ax.set_title(
        "D. Cấu trúc Vector Đặc trưng 225D → 450D tại mỗi khung hình (tổng 553 điểm gốc MediaPipe → giữ lại 75 điểm)",
        fontsize=11, fontweight="bold", color="#0f172a", loc="left", pad=4,
    )


def main() -> None:
    plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    cap.set(cv2.CAP_PROP_POS_FRAMES, FRAME_IDX)
    ret, frame_bgr = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError(f"Không đọc được frame {FRAME_IDX} từ {VIDEO_PATH}")
    img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    arr = np.load(NPY_PATH)
    vec = arr[FRAME_IDX]
    rh = vec[:63].reshape(21, 3)
    lh = vec[63:126].reshape(21, 3)
    pose = vec[126:225].reshape(33, 3)

    fig = plt.figure(figsize=(20, 12.2), dpi=200, facecolor="white")
    outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[4.7, 1.15], hspace=0.16)
    top = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], width_ratios=[1.22, 1.15, 0.95], wspace=0.12)
    hands_sub = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=top[2], hspace=0.18)

    ax_real = fig.add_subplot(top[0])
    ax_pose = fig.add_subplot(top[1])
    ax_rh = fig.add_subplot(hands_sub[0])
    ax_lh = fig.add_subplot(hands_sub[1])
    ax_bar = fig.add_subplot(outer[1])

    draw_real_frame_panel(ax_real, img_rgb, rh, lh, pose)
    draw_pose_diagram_panel(ax_pose)
    draw_hand_panel(ax_rh, rh, "C1. Tay phải — 21 khớp [0:63] (63 chiều)\n(Tọa độ thật Frame 36)", COLOR_RH, "#fff5f5")
    draw_hand_panel(ax_lh, lh, "C2. Tay trái — 21 khớp [63:126] (63 chiều)\n(Tọa độ thật Frame 36)", COLOR_LH, "#f0fdf4")
    draw_vector_bar_panel(ax_bar)

    fig.suptitle(
        "TOÀN BỘ 75 ĐIỂM MỐC MEDIAPIPE HOLISTIC (225D) TRONG ĐỒ ÁN VSL400\n"
        "Tay phải (21 khớp)  +  Tay trái (21 khớp)  +  Tư thế Pose (33 khớp)  =  75 khớp × 3 (x, y, z) = 225 chiều",
        fontsize=14.5, fontweight="bold", color="#0f172a", y=0.975,
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(left=0.04, right=0.98, top=0.885, bottom=0.03)
    fig.savefig(OUT_PATH, dpi=200, facecolor="white")
    plt.close(fig)

    # Copy sang thư mục artifact để hiển thị/đối chiếu nhanh
    art_dir = Path(r"C:\Users\LHD\.gemini\antigravity\brain\abcf0403-ed01-4e88-985d-8dc62236283b")
    if art_dir.exists():
        shutil.copy2(OUT_PATH, art_dir / OUT_PATH.name)

    print(f"Saved: {OUT_PATH} ({OUT_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

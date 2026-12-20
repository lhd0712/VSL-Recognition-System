"""Tiền xử lý không gian-thời gian 348D sạch cho VSL400 thời gian thực.

Giữ tương thích tuyệt đối với `src/data_processing/build_cache_348d.py` để bảo đảm
tín hiệu từ webcam trực tuyến khớp với không gian đặc trưng đã huấn luyện.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.interpolate import interp1d

TARGET_FRAMES_DEFAULT = 64


def impute_zero_frames(sequence: np.ndarray) -> np.ndarray:
    """Nội suy tuyến tính điền khuyết các khung hình 0 trên 3 cụm độc lập (RH, LH, Pose)."""
    seq = np.asarray(sequence, dtype=np.float32)
    if seq.ndim != 2 or seq.shape[1] != 225:
        raise ValueError(f"Kỳ vọng mảng (T, 225), nhận được {seq.shape}")
    T, _ = seq.shape
    if T == 0:
        return np.zeros((1, 225), dtype=np.float32)

    out = seq.copy()
    for start, end in ((0, 63), (63, 126), (126, 225)):
        sub = out[:, start:end]
        zero_mask = np.all(sub == 0, axis=1)
        if np.any(zero_mask) and not np.all(zero_mask):
            valid = np.where(~zero_mask)[0]
            all_idx = np.arange(T)
            for d in range(end - start):
                y = sub[valid, d]
                f = interp1d(
                    valid,
                    y,
                    kind="linear",
                    bounds_error=False,
                    fill_value=(y[0], y[-1]),
                )
                out[:, start + d] = f(all_idx)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def resample_sequence(
    sequence: np.ndarray,
    target_frames: int = TARGET_FRAMES_DEFAULT,
) -> np.ndarray:
    """Nội suy tuyến tính theo trục thời gian đưa chuỗi về đúng `target_frames` khung hình."""
    seq = np.asarray(sequence, dtype=np.float32)
    T, D = seq.shape
    if T == target_frames:
        return seq.astype(np.float32)
    if T == 1:
        return np.repeat(seq, target_frames, axis=0).astype(np.float32)
    orig_idx = np.linspace(0.0, 1.0, T)
    target_idx = np.linspace(0.0, 1.0, target_frames)
    f = interp1d(orig_idx, seq, axis=0, kind="linear")
    return np.nan_to_num(f(target_idx), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def normalize_spatial(sequence: np.ndarray) -> np.ndarray:
    """Chuẩn hóa Wrist-Centering cho 2 bàn tay (giữ khớp 0) và Chest-Centering cho Pose."""
    out = np.asarray(sequence, dtype=np.float32).copy()
    T = out.shape[0]

    # 1. Bàn tay phải: trừ khớp cổ tay 0 khỏi 20 khớp ngón tay (1..20), giữ nguyên khớp 0
    rh = out[:, :63].reshape(T, 21, 3)
    rh[:, 1:, :] -= rh[:, 0:1, :]
    out[:, :63] = rh.reshape(T, 63)

    # 2. Bàn tay trái: trừ khớp cổ tay 0 khỏi 20 khớp ngón tay (1..20), giữ nguyên khớp 0
    lh = out[:, 63:126].reshape(T, 21, 3)
    lh[:, 1:, :] -= lh[:, 0:1, :]
    out[:, 63:126] = lh.reshape(T, 63)

    # 3. Pose: trừ trung điểm hai khớp vai (11, 12) và chia độ rộng hai vai
    pose = out[:, 126:225].reshape(T, 33, 3)
    l_sh = pose[:, 11:12, :]
    r_sh = pose[:, 12:13, :]
    chest = (l_sh + r_sh) / 2.0
    width = np.linalg.norm(l_sh - r_sh, axis=-1, keepdims=True)
    width = np.where(np.isnan(width) | (width < 1e-4), 1.0, width)
    pose = (pose - chest) / width
    out[:, 126:225] = pose.reshape(T, 99)

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def select_upper_body_195d(normalized_225: np.ndarray) -> np.ndarray:
    """Lọc bỏ 10 khớp thân dưới Pose 23..32 để chuyển từ 225D sang 195D (chuẩn bị cho 390D)."""
    # RH[0:63] + LH[63:126] + Pose[0..22] -> Pose[126 : 126 + 23*3 = 195]
    return normalized_225[:, :195].astype(np.float32)


def select_body_mouth_hip_174d(normalized_225: np.ndarray) -> np.ndarray:
    """Giữ 21 tay phải + 21 tay trái + Pose[9..24] (miệng, vai-khuỷu-cổ tay, tam giác tay Pose, hông) -> 174D."""
    # RH[0:63] + LH[63:126] = [0:126]; Pose[9..24] = [126 + 27 : 126 + 75] = [153:201]
    return np.concatenate([normalized_225[:, :126], normalized_225[:, 153:201]], axis=-1).astype(np.float32)


def compute_velocity_features(sequence: np.ndarray) -> np.ndarray:
    """Ghép nối tọa độ tĩnh và sai phân vận tốc tức thời [P || Delta_P]."""
    seq = np.asarray(sequence, dtype=np.float32)
    vel = np.zeros_like(seq)
    vel[1:] = seq[1:] - seq[:-1]
    res = np.concatenate([seq, vel], axis=-1)
    return np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def preprocess_sequence(
    raw_seq_225: np.ndarray,
    target_frames: int = TARGET_FRAMES_DEFAULT,
    feature_mode: Literal["348D", "390D", "450D"] = "348D",
) -> np.ndarray:
    """Biến đổi chuỗi landmark thô `(T, 225)` thành tensor `(target_frames, 348)` chuẩn 348D."""
    seq = impute_zero_frames(raw_seq_225)
    seq = resample_sequence(seq, target_frames=target_frames)
    seq = normalize_spatial(seq)
    if feature_mode == "348D":
        seq = select_body_mouth_hip_174d(seq)
    elif feature_mode == "390D":
        seq = select_upper_body_195d(seq)
    elif feature_mode != "450D":
        raise ValueError(f"feature_mode không hợp lệ: {feature_mode!r}")
    return compute_velocity_features(seq)

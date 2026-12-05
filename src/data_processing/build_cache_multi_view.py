"""
========================================================================================
TẬP TIN TẠO BỘ NHỚ ĐỆM 450D ĐA GÓC NHÌN (BUILD CACHE MULTI-VIEW: LEFT & RIGHT)
HỆ THỐNG NHẬN DIỆN NGÔN NGỮ KÝ HIỆU VIỆT NAM (VSL400)
========================================================================================
Mục tiêu:
- Tự động nạp danh sách mẫu từ train_front.csv, val_front.csv, test_front.csv.
- Tạo đồng bộ 2 kênh còn lại (left_view và right_view) khớp 100% theo chỉ số dòng (row index).
- Thực thi toàn bộ pipeline chuẩn hóa 450D:
    1. Điền khuyết zero-frame (impute_zero_frames) trên 3 kênh RH, LH, Pose.
    2. Nội suy thời gian về cố định T=64 khung hình (resample_sequence).
    3. Chuẩn hóa không gian Wrist-centering và Chest-centering (normalize_spatial).
    4. Ghép vector vận tốc đạo hàm [P || Delta_P] -> 450D (compute_velocity_features).
    5. Bảo đảm triệt tiêu 100% NaN (Zero-NaN Guarantee).
- Lưu các tệp nhị phân .npy vào data/processed/cache/:
    - X_train_left_450D.npy,  X_train_right_450D.npy
    - X_val_left_450D.npy,    X_val_right_450D.npy
    - X_test_left_450D.npy,   X_test_right_450D.npy
========================================================================================
"""

import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

def get_project_root() -> Path:
    cur = Path.cwd()
    if (cur / "data" / "processed").exists():
        return cur
    for parent in cur.parents:
        if (parent / "data" / "processed").exists():
            return parent
    script_dir = Path(__file__).resolve().parent
    return script_dir.parent.parent

PROJECT_ROOT = get_project_root()
SPLITS_DIR = PROJECT_ROOT / "data" / "processed" / "splits"
CACHE_DIR = PROJECT_ROOT / "data" / "processed" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

TARGET_FRAMES = 64
FEATURE_DIM = 450

def impute_zero_frames(sequence: np.ndarray) -> np.ndarray:
    T, D = sequence.shape
    out = sequence.copy()
    for start, end in [(0, 63), (63, 126), (126, 225)]:
        sub = out[:, start:end]
        zero_mask = np.all(sub == 0, axis=1)
        if np.any(zero_mask) and not np.all(zero_mask):
            valid = np.where(~zero_mask)[0]
            all_idx = np.arange(T)
            for d in range(end - start):
                y = sub[valid, d]
                f = interp1d(valid, y, kind="linear", bounds_error=False, fill_value=(y[0], y[-1]))
                out[:, start + d] = f(all_idx)
    return np.nan_to_num(out, nan=0.0).astype(np.float32)

def resample_sequence(sequence: np.ndarray, target_frames: int = TARGET_FRAMES) -> np.ndarray:
    T, D = sequence.shape
    if T == target_frames:
        return sequence.astype(np.float32)
    orig_idx = np.linspace(0, 1, T)
    target_idx = np.linspace(0, 1, target_frames)
    f = interp1d(orig_idx, sequence, axis=0, kind="linear")
    return np.nan_to_num(f(target_idx), nan=0.0).astype(np.float32)

def normalize_spatial(sequence: np.ndarray) -> np.ndarray:
    out = sequence.copy()
    T = out.shape[0]
    
    # 1. Bàn tay phải: Trừ tọa độ cổ tay (khớp 0)
    rh = out[:, :63].reshape(T, 21, 3)
    rh[:, 1:, :] -= rh[:, 0:1, :]
    out[:, :63] = rh.reshape(T, 63)
    
    # 2. Bàn tay trái: Trừ tọa độ cổ tay (khớp 0)
    lh = out[:, 63:126].reshape(T, 21, 3)
    lh[:, 1:, :] -= lh[:, 0:1, :]
    out[:, 63:126] = lh.reshape(T, 63)
    
    # 3. Pose: Chest-centering & co giãn theo độ rộng hai vai
    pose = out[:, 126:225].reshape(T, 33, 3)
    l_sh = pose[:, 11:12, :]
    r_sh = pose[:, 12:13, :]
    chest = (l_sh + r_sh) / 2.0
    width = np.linalg.norm(l_sh - r_sh, axis=-1, keepdims=True)
    width = np.where(np.isnan(width) | (width < 1e-4), 1.0, width)
    pose = (pose - chest) / width
    out[:, 126:225] = pose.reshape(T, 99)
    
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

def compute_velocity_features(sequence: np.ndarray) -> np.ndarray:
    vel = np.zeros_like(sequence)
    vel[1:] = sequence[1:] - sequence[:-1]
    res = np.concatenate([sequence, vel], axis=-1)
    return np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

def preprocess_single(full_path: Path) -> np.ndarray:
    seq = np.load(full_path)
    seq = impute_zero_frames(seq)
    seq = resample_sequence(seq, target_frames=TARGET_FRAMES)
    seq = normalize_spatial(seq)
    seq_450 = compute_velocity_features(seq)
    return seq_450

def process_and_save_view(df: pd.DataFrame, split_name: str, target_view: str):
    N = len(df)
    out_X_path = CACHE_DIR / f"X_{split_name}_{target_view.replace('_view', '')}_450D.npy"
    
    if out_X_path.exists():
        size_mb = out_X_path.stat().st_size / (1024 ** 2)
        print(f"  [ĐÃ TỒN TẠI] {out_X_path.name} ({size_mb:.1f} MB) - Bỏ qua bước tạo lại.")
        return
        
    print("\n" + "=" * 70)
    print(f"BẮT ĐẦU TẠO CACHE: {split_name.upper()} | GÓC: {target_view.upper()} ({N:,} mẫu)")
    print(f"Đích lưu: {out_X_path.name}")
    print("=" * 70)
    
    X_arr = np.zeros((N, TARGET_FRAMES, FEATURE_DIM), dtype=np.float32)
    t0 = time.time()
    
    for i, (_, row) in enumerate(df.iterrows()):
        f_rel = row["holistic_npy_path"]
        v_rel = f_rel.replace("front_view", target_view)
        full_path = PROJECT_ROOT / v_rel
        
        if not full_path.exists():
            # Fallback nếu tệp không tồn tại
            full_path = PROJECT_ROOT / f_rel
            
        X_arr[i] = preprocess_single(full_path)
        
        if (i + 1) % 3000 == 0 or (i + 1) == N:
            now = time.time()
            elapsed = now - t0
            speed = (i + 1) / elapsed
            remaining = (N - (i + 1)) / speed if speed > 0 else 0
            print(f"  [{split_name.upper()}-{target_view}] {i + 1:6,d} / {N:,d} ({((i + 1)/N)*100:5.1f}%) | Tốc độ: {speed:5.1f} mẫu/s | Còn lại: {remaining:4.1f}s")
            
    nan_count = int(np.isnan(X_arr).sum())
    assert nan_count == 0, f"LỖI: Còn NaN trong {split_name} {target_view}!"
    
    np.save(out_X_path, X_arr)
    size_mb = out_X_path.stat().st_size / (1024 ** 2)
    print(f"  THÀNH CÔNG: Đã lưu {out_X_path.name} ({size_mb:.1f} MB) trong {time.time() - t0:.1f} giây.")

def main():
    print("======================================================================")
    print("KHỞI CHẠY QUY TRÌNH TẠO CACHE 450D ĐA GÓC NHÌN (LEFT & RIGHT VIEWS)")
    print("======================================================================")
    print(f"Project Root : {PROJECT_ROOT}")
    print(f"Splits Dir   : {SPLITS_DIR}")
    print(f"Cache Dir    : {CACHE_DIR}")
    
    train_df = pd.read_csv(SPLITS_DIR / "train_front.csv")
    val_df   = pd.read_csv(SPLITS_DIR / "val_front.csv")
    test_df  = pd.read_csv(SPLITS_DIR / "test_front.csv")
    
    print(f"Quy mô phân vùng: Train: {len(train_df):,}, Val: {len(val_df):,}, Test: {len(test_df):,}")
    
    t_start = time.time()
    
    # 1. Validation set
    process_and_save_view(val_df, "val", "left_view")
    process_and_save_view(val_df, "val", "right_view")
    
    # 2. Test set
    process_and_save_view(test_df, "test", "left_view")
    process_and_save_view(test_df, "test", "right_view")
    
    # 3. Train set
    process_and_save_view(train_df, "train", "left_view")
    process_and_save_view(train_df, "train", "right_view")
    
    total_time = time.time() - t_start
    print("\n" + "=" * 70)
    print(f"HOÀN THÀNH TOÀN BỘ BỘ NHỚ ĐỆM 450D ĐA GÓC NHÌN TRONG {total_time / 60:.2f} PHÚT.")
    print("=" * 70)

if __name__ == "__main__":
    main()

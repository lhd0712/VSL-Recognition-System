"""Tạo bộ đệm đặc trưng 348D sạch từ cache 450D hiện có và đối chiếu khớp tuyệt đối với preprocess_sequence.

Cấu trúc 58 khớp được giữ lại trong 348D:
- 21 khớp tay phải (0:63) + 21 khớp tay trái (63:126)
- 16 khớp Pose[9..24] (153:201): miệng (9,10), vai-khuỷu-cổ tay (11..16), tam giác tay Pose (17..22), hông (23,24)
- Loại bỏ Pose[0..8] (mũi, mắt, tai) và Pose[25..32] (gối, mắt cá, bàn chân)
-> 174D tĩnh + 174D sai phân vận tốc = 348D.
"""

from __future__ import annotations

import csv
import shutil
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.realtime.preprocess import preprocess_sequence

CACHE_450_DIR = PROJECT_ROOT / "data" / "processed" / "cache"
CACHE_348_DIR = PROJECT_ROOT / "data" / "processed" / "cache_348d"
TEST_FRONT_CSV = PROJECT_ROOT / "data" / "processed" / "splits" / "test_front.csv"

IDX_348D = np.r_[0:126, 153:201, 225:351, 378:426]
CHUNK_SIZE = 2048


def slice_450_to_348_file(src_path: Path, dst_path: Path) -> tuple[tuple[int, ...], int]:
    """Cắt tensor (N, 64, 450) -> (N, 64, 348) theo từng khối để tiết kiệm RAM."""
    arr_in = np.load(src_path, mmap_mode="r")
    n, t, d = arr_in.shape
    if t != 64 or d != 450:
        raise ValueError(f"Kỳ vọng shape (N, 64, 450), nhận được {arr_in.shape} tại {src_path}")

    arr_out = np.lib.format.open_memmap(
        dst_path,
        mode="w+",
        dtype=np.float32,
        shape=(n, 64, 348),
    )
    nan_count = 0
    for start in range(0, n, CHUNK_SIZE):
        end = min(n, start + CHUNK_SIZE)
        chunk = np.asarray(arr_in[start:end], dtype=np.float32)[:, :, IDX_348D]
        if not np.all(np.isfinite(chunk)):
            nan_count += int(np.sum(~np.isfinite(chunk)))
            chunk = np.nan_to_num(chunk, nan=0.0, posinf=0.0, neginf=0.0)
        arr_out[start:end] = chunk
    arr_out.flush()
    del arr_out
    del arr_in
    return (n, 64, 348), nan_count


def verify_against_raw_preprocess(num_samples: int = 5) -> None:
    """Đối chiếu lát cắt 348D với hàm preprocess_sequence(raw_225, feature_mode='348D') trên mẫu thật."""
    X_test_348 = np.load(CACHE_348_DIR / "X_test_front_348D.npy", mmap_mode="r")
    with TEST_FRONT_CSV.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    step = max(1, len(rows) // num_samples)
    sample_indices = [i * step for i in range(num_samples)]
    max_diff = 0.0
    for idx in sample_indices:
        npy_rel = rows[idx]["npy_path"]
        raw_path = PROJECT_ROOT / npy_rel
        raw_225 = np.load(raw_path)
        expected = preprocess_sequence(raw_225, target_frames=64, feature_mode="348D")
        got = np.asarray(X_test_348[idx], dtype=np.float32)
        diff = float(np.max(np.abs(expected - got)))
        max_diff = max(max_diff, diff)
        if not np.allclose(expected, got, atol=1e-5):
            raise AssertionError(
                f"Sai lệch tại sample idx={idx} ({npy_rel}): max_diff={diff:.8f}"
            )
    print(f"[OK] Đối chiếu {num_samples} mẫu thô với preprocess_sequence('348D') khớp tuyệt đối (max_diff={max_diff:.2e})")


def main() -> None:
    t0 = time.time()
    CACHE_348_DIR.mkdir(parents=True, exist_ok=True)
    assert len(IDX_348D) == 348, f"Độ dài IDX_348D phải bằng 348, hiện có {len(IDX_348D)}"

    splits = ("train", "val", "test")
    views = ("front", "left", "right")
    for sp in splits:
        for vw in views:
            src = CACHE_450_DIR / f"X_{sp}_{vw}_450D.npy"
            dst = CACHE_348_DIR / f"X_{sp}_{vw}_348D.npy"
            if not src.exists():
                raise FileNotFoundError(f"Thiếu tệp nguồn 450D: {src}")
            shape, nans = slice_450_to_348_file(src, dst)
            print(f"[CACHE 348D] {dst.name:26s} | shape={shape} | non_finite={nans}")
            if nans != 0:
                raise ValueError(f"Phát hiện {nans} giá trị NaN/Inf trong {dst}")

        y_src = CACHE_450_DIR / f"y_{sp}_front.npy"
        y_dst = CACHE_348_DIR / f"y_{sp}_front.npy"
        shutil.copy2(y_src, y_dst)
        y_arr = np.load(y_dst)
        print(f"[LABEL 348D] {y_dst.name:26s} | shape={y_arr.shape} | range=[{int(y_arr.min())}, {int(y_arr.max())}]")

    verify_against_raw_preprocess(num_samples=5)
    print(f"Hoàn tất dựng toàn bộ cache 348D trong {time.time() - t0:.2f} giây -> {CACHE_348_DIR}")


if __name__ == "__main__":
    main()

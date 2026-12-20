"""Kiểm chứng tự động và đo kiểm độ trễ đầu-cuối (416×416 + dự phòng Pose + 2 mô hình song song)."""

from __future__ import annotations

import csv
import json
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import RealtimeConfig
from .gesture_buffer import GestureBuffer
from .holistic_extractor import FrameExtractionResult, HolisticExtractor, draw_overlay, prepare_square_frame
from .inference_engine import VSLInferenceEngine
from .preprocess import preprocess_sequence
from .server import start_server


def check_preprocessing(cfg: RealtimeConfig) -> dict:
    print("\n=== 1. KIỂM CHỨNG TIỀN XỬ LÝ 450D & CHẾ ĐỘ MỞ 390D ===")
    X_cache = np.load(cfg.project_root / "data/processed/cache/X_test_front_450D.npy", mmap_mode="r")
    with cfg.test_front_csv.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))[:20]

    max_diff = 0.0
    for i, row in enumerate(rows):
        raw_npy = np.load(cfg.project_root / row["holistic_npy_path"])
        out_450 = preprocess_sequence(raw_npy, target_frames=64, feature_mode="450D")
        diff = float(np.max(np.abs(out_450 - X_cache[i])))
        max_diff = max(max_diff, diff)

        out_390 = preprocess_sequence(raw_npy, target_frames=64, feature_mode="390D")
        assert out_390.shape == (64, 390), f"Sai shape 390D: {out_390.shape}"
        assert not np.isnan(out_390).any(), "Phát hiện NaN trong 390D"

    print(f"  - Sai lệch tối đa so với cache X_test_front_450D (20 mẫu): {max_diff:.2e}")
    assert max_diff < 1e-5, f"Sai lệch quá ngưỡng: {max_diff}"
    return {"max_abs_diff_450d": max_diff, "shape_390d_ok": True}


def check_pose_blur_fallback(cfg: RealtimeConfig) -> dict:
    print("\n=== 2. KIỂM CHỨNG DỰ PHÒNG CỔ TAY POSE KHI BÀN TAY BỊ MỜ ===")
    buf = GestureBuffer(cfg, mode="tbl")

    def _frame(t_idx: int, has_hand: bool) -> FrameExtractionResult:
        arr = np.zeros(225, dtype=np.float32)
        wx = 0.45 + 0.03 * np.sin(t_idx * 0.6)
        wy = 0.42 + 0.015 * np.cos(t_idx * 0.6)
        if has_hand:
            arr[0:2] = [wx, wy]
            arr[12*3 : 12*3 + 2] = [wx, wy - 0.08]
        # Cổ tay Pose 15, 16 và vai 11, 12 luôn bám kể cả khi bàn tay bị nhòe
        arr[126 + 11*3 : 126 + 11*3 + 2] = [0.6, 0.4]
        arr[126 + 12*3 : 126 + 12*3 + 2] = [0.4, 0.4]
        arr[126 + 16*3 : 126 + 16*3 + 2] = [wx, wy]
        return FrameExtractionResult(
            landmarks_225=arr,
            has_right_hand=has_hand,
            has_left_hand=False,
            has_pose=True,
            left_elbow_deg=170.0,
            right_elbow_deg=110.0,
            max_wrist_conf=0.90 if has_hand else 0.75,
            shoulder_width=0.20,
            hands_in_signing_zone=has_hand,
            pose_wrist_in_zone=True,
            latency_ms=10.0,
        )

    emitted = []
    # 6 khung đầu có tay -> 4 khung giữa mất tay hoàn toàn do nhòe -> 6 khung có tay -> 8 khung đứng yên
    sources_seen = set()
    for t in range(16):
        blur_loss = (6 <= t <= 9)
        seq, st = buf.push(_frame(t, has_hand=not blur_loss))
        sources_seen.add(st.motion_source)
        if seq is not None:
            emitted.append(seq)
    for _ in range(8):
        # Đứng yên sau khi hết cử chỉ
        seq, st = buf.push(_frame(15, has_hand=True))
        if seq is not None:
            emitted.append(seq)

    print(f"  - Nguồn chuyển động ghi nhận: {sorted(sources_seen)} | Chuỗi chốt: {[len(c) for c in emitted]} | Sự kiện: {st.last_event}")
    assert "pose_fallback" in sources_seen, "Không kích hoạt dự phòng cổ tay Pose khi tay bị mờ!"
    assert len(emitted) == 1 and len(emitted[0]) >= 14, f"Bị ngắt non giữa đoạn nhòe! {[len(c) for c in emitted]}"
    return {"pose_fallback_triggered": True, "emitted_len": len(emitted[0])}


def check_live_mp4_pipeline(cfg: RealtimeConfig, engine: VSLInferenceEngine) -> list[dict]:
    print(f"\n=== 3. KIỂM CHỨNG LUỒNG MP4 -> MEDIAPIPE ({cfg.mediapipe_input_size}×{cfg.mediapipe_input_size}) -> EXP 2.2 ===")
    with cfg.test_front_csv.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    pick_indices = [0, 200, 500, 1200, 2000]
    results = []
    sz = int(cfg.mediapipe_input_size)
    with HolisticExtractor(cfg) as extractor:
        for idx in pick_indices:
            r = rows[idx]
            vid = str(r["video_id"]).zfill(6)
            part = int(r["part"])
            gt_gloss = r["gloss"]
            mp4_path = cfg.raw_root / f"Part_{part}" / f"split_{part}" / "front_view" / f"{vid}.mp4"

            cap = cv2.VideoCapture(str(mp4_path))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            seq = []
            f_idx = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                sq = cv2.resize(frame, (sz, sz), interpolation=cv2.INTER_AREA)
                ext = extractor.extract_frame(sq, timestamp_ms=int(round(f_idx * 1000.0 / fps)), assume_square=True)
                seq.append(ext.landmarks_225)
                f_idx += 1
            cap.release()
            extractor.reset_stream()

            pred = engine.predict_single(np.asarray(seq, dtype=np.float32), top_k=5)
            top1_ok = pred.top_glosses[0] == gt_gloss
            top5_ok = gt_gloss in pred.top_glosses
            print(
                f"  - #{vid} (GT: {gt_gloss}) -> Top-1: {pred.top_glosses[0]} ({pred.top_probs[0]*100:.1f}%) "
                f"| Top1={'OK' if top1_ok else 'MISS'} | Top5={'OK' if top5_ok else 'MISS'} | Infer={pred.infer_ms:.2f} ms"
            )
            results.append(
                {
                    "video_id": vid,
                    "ground_truth": gt_gloss,
                    "top1_pred": pred.top_glosses[0],
                    "top1_ok": top1_ok,
                    "top5_ok": top5_ok,
                }
            )
    return results


def benchmark_e2e(cfg: RealtimeConfig, engine: VSLInferenceEngine) -> dict:
    sz = int(cfg.mediapipe_input_size)
    print(f"\n=== 4. BENCHMARK ĐỘ TRỄ ĐẦU-CUỐI ({sz}×{sz}, 100 KHUNG HÌNH THỰC TẾ) ===")
    with cfg.test_front_csv.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))[:5]

    frames_pool: list[np.ndarray] = []
    for row in rows:
        vid = str(row["video_id"]).zfill(6)
        part = int(row["part"])
        p = cfg.raw_root / f"Part_{part}" / f"split_{part}" / "front_view" / f"{vid}.mp4"
        cap = cv2.VideoCapture(str(p))
        while len(frames_pool) < 120:
            ret, frm = cap.read()
            if not ret:
                break
            frames_pool.append(frm)
        cap.release()
        if len(frames_pool) >= 120:
            break

    cap_crop_ms, mp_ms, draw_ms, prep_ms, inf_s_ms, inf_t_ms, e2e_frame_ms = [], [], [], [], [], [], []
    seq_64 = []

    with HolisticExtractor(cfg) as extractor:
        for idx, frm in enumerate(frames_pool[:15]):
            sq = prepare_square_frame(frm, cfg.framing_mode)
            if sq.shape[0] != sz:
                sq = cv2.resize(sq, (sz, sz), interpolation=cv2.INTER_AREA)
            _ = extractor.extract_frame(sq, timestamp_ms=idx * 33, assume_square=True)

        for idx, frm in enumerate(frames_pool[15:115]):
            t0 = time.perf_counter()
            sq = prepare_square_frame(frm, cfg.framing_mode)
            if sq.shape[0] != sz:
                sq = cv2.resize(sq, (sz, sz), interpolation=cv2.INTER_AREA)
            t1 = time.perf_counter()

            ext = extractor.extract_frame(sq, timestamp_ms=(idx + 15) * 33, assume_square=True)
            t2 = time.perf_counter()

            vis = draw_overlay(sq, ext, mirror_display=True)
            _, _ = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
            t3 = time.perf_counter()

            cap_crop_ms.append((t1 - t0) * 1000.0)
            mp_ms.append(ext.latency_ms)
            draw_ms.append((t3 - t2) * 1000.0)
            e2e_frame_ms.append((t3 - t0) * 1000.0)
            seq_64.append(ext.landmarks_225)

    raw_clip = np.asarray(seq_64[:64], dtype=np.float32)
    for _ in range(30):
        ps = engine.predict_single(raw_clip, top_k=5)
        pt = engine.predict_tristream(raw_clip, raw_clip, raw_clip, top_k=5)
        prep_ms.append(ps.preprocess_ms)
        inf_s_ms.append(ps.infer_ms)
        inf_t_ms.append(pt.infer_ms)

    def _stats(arr: list[float]) -> dict[str, float]:
        a = np.asarray(arr, dtype=np.float64)
        return {
            "mean": round(float(np.mean(a)), 2),
            "median": round(float(np.median(a)), 2),
            "p95": round(float(np.percentile(a, 95)), 2),
        }

    frame_stats = _stats(e2e_frame_ms)
    total_gesture_single = _stats([p + i for p, i in zip(prep_ms, inf_s_ms)])
    stream_fps = round(1000.0 / max(1e-3, frame_stats["mean"]), 1)
    worst_case_ms = round(frame_stats["mean"] + total_gesture_single["mean"], 2)
    worst_case_fps = round(1000.0 / max(1e-3, worst_case_ms), 1)

    report = {
        "feature_mode": cfg.feature_mode,
        "mediapipe_input_size": sz,
        "device": engine.device_summary,
        "num_frames_measured": len(e2e_frame_ms),
        "per_frame_stages_ms": {
            "crop_resize": _stats(cap_crop_ms),
            "mediapipe_holistic": _stats(mp_ms),
            "draw_jpeg": _stats(draw_ms),
            "total_per_frame": frame_stats,
        },
        "per_gesture_stages_ms": {
            "preprocess_450d": _stats(prep_ms),
            "infer_exp2_2": _stats(inf_s_ms),
            "infer_exp3_1": _stats(inf_t_ms),
            "total_per_gesture_single": total_gesture_single,
        },
        "streaming_fps_mean": stream_fps,
        "trigger_frame_total_ms_mean": worst_case_ms,
        "trigger_frame_fps": worst_case_fps,
    }

    out_json = cfg.reports_dir / "realtime_e2e_benchmark.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"  - Per-frame E2E ({sz}×{sz}): {frame_stats['mean']:.2f} ms (P95={frame_stats['p95']:.2f} ms) -> {stream_fps} FPS\n"
        f"  - Trigger frame (+450D + Exp 2.2): {worst_case_ms:.2f} ms -> {worst_case_fps} FPS\n"
        f"  - Đã lưu: {out_json}"
    )

    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=160)
    labels = [
        f"Đệm/co giãn {sz}×{sz}",
        f"MediaPipe {sz}×{sz}\n(75 khớp, CPU)",
        "Vẽ xương & nén JPEG",
        "Chuẩn hóa 450D\n(khi chốt cử chỉ)",
        f"Suy luận Exp 2.2\n({engine.device_summary})",
        f"Suy luận Exp 3.1\n({engine.device_summary})",
    ]
    means = [
        report["per_frame_stages_ms"]["crop_resize"]["mean"],
        report["per_frame_stages_ms"]["mediapipe_holistic"]["mean"],
        report["per_frame_stages_ms"]["draw_jpeg"]["mean"],
        report["per_gesture_stages_ms"]["preprocess_450d"]["mean"],
        report["per_gesture_stages_ms"]["infer_exp2_2"]["mean"],
        report["per_gesture_stages_ms"]["infer_exp3_1"]["mean"],
    ]
    p95s = [
        report["per_frame_stages_ms"]["crop_resize"]["p95"],
        report["per_frame_stages_ms"]["mediapipe_holistic"]["p95"],
        report["per_frame_stages_ms"]["draw_jpeg"]["p95"],
        report["per_gesture_stages_ms"]["preprocess_450d"]["p95"],
        report["per_gesture_stages_ms"]["infer_exp2_2"]["p95"],
        report["per_gesture_stages_ms"]["infer_exp3_1"]["p95"],
    ]
    y = np.arange(len(labels))
    h = 0.36
    bars1 = ax.barh(y - h / 2, means, height=h, label="Trung bình (Mean ms)", color="#2563eb")
    bars2 = ax.barh(y + h / 2, p95s, height=h, label="Phân vị 95% (P95 ms)", color="#f59e0b")
    ax.axvline(33.33, color="#dc2626", linestyle="--", linewidth=1.3, label="Ngưỡng 30 FPS (33,33 ms)")

    for bar in list(bars1) + list(bars2):
        w_val = bar.get_width()
        ax.text(w_val + 0.5, bar.get_y() + bar.get_height() / 2, f"{w_val:.2f} ms", va="center", fontsize=8.3)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Thời gian xử lý (ms)", fontsize=10)
    ax.set_title(
        f"Phân rã độ trễ đầu-cuối pipeline trực tuyến VSL400 ({sz}×{sz})\n"
        f"(Luồng khung hình: {stream_fps} FPS · Khung chốt từ Exp 2.2: {worst_case_fps} FPS)",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlim(0, max(38.0, max(p95s) * 1.25))
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()

    out_fig = cfg.reports_dir / "figures" / "fig07_1_realtime_e2e_benchmark.png"
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=160)
    plt.close(fig)
    print(f"  - Đã lưu biểu đồ: {out_fig}")
    return report


def smoke_test_webserver(cfg: RealtimeConfig) -> dict:
    print("\n=== 5. KIỂM THỬ WEB SERVER 1 TRANG (2 MÔ HÌNH + UPLOAD VIDEO + TINH CHỈNH) ===")
    httpd, app = start_server(
        host="127.0.0.1",
        port=0,
        feature_mode=cfg.feature_mode,
        live_model_mode="both",
        open_browser=False,
    )
    port = httpd.server_address[1]
    base = f"http://127.0.0.1:{port}"
    srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    srv_thread.start()

    try:
        with urllib.request.urlopen(f"{base}/", timeout=5) as r:
            assert r.status == 200
            html = r.read().decode("utf-8")
            assert "tab-replay" not in html and "Tải &amp; Chạy video" in html

        with urllib.request.urlopen(f"{base}/api/health", timeout=5) as r:
            health = json.loads(r.read().decode("utf-8"))
            assert health["ok"] and health["single_loaded"] and health["tri_loaded"]
            assert health["mediapipe_input_size"] == 416

        # Test POST /api/config + POST /api/config/reset
        req_cfg = urllib.request.Request(
            f"{base}/api/config",
            data=json.dumps(
                {
                    "motion_start_thresh": 0.05,
                    "motion_stop_ratio": 0.45,
                    "tbl_min_frames": 9,
                    "tbl_end_patience": 7,
                    "tbl_elbow_angle_deg": 150.0,
                    "min_hand_conf": 0.40,
                    "min_confidence": 0.65,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_cfg, timeout=5) as r:
            c_res = json.loads(r.read().decode("utf-8"))
            assert c_res["ok"] and c_res["state"]["tunable"]["tbl_min_frames"] == 9

        req_rst = urllib.request.Request(f"{base}/api/config/reset", data=b"{}", method="POST")
        with urllib.request.urlopen(req_rst, timeout=5) as r:
            r_res = json.loads(r.read().decode("utf-8"))
            assert r_res["ok"] and r_res["state"]["tunable"]["tbl_min_frames"] == 6

        # Test POST /api/upload_video with a real MP4 from Test
        sample_mp4 = cfg.raw_root / "Part_2" / "split_2" / "front_view" / "005078.mp4"
        mp4_bytes = sample_mp4.read_bytes()
        req_up = urllib.request.Request(
            f"{base}/api/upload_video?filename=005078_test.mp4&whole_clip=1",
            data=mp4_bytes,
            headers={"Content-Type": "application/octet-stream"},
            method="POST",
        )
        with urllib.request.urlopen(req_up, timeout=10) as r:
            up_res = json.loads(r.read().decode("utf-8"))
            assert up_res["ok"] is True

        # Wait for whole_clip prediction to finish (~66 frames @ 25fps -> ~3.0s)
        st = None
        for _ in range(30):
            time.sleep(0.35)
            with urllib.request.urlopen(f"{base}/api/state", timeout=5) as r:
                st = json.loads(r.read().decode("utf-8"))
            if st["top_k_single"] and st["top_k_tri"]:
                break

        assert st is not None and len(st["top_k_single"]) > 0 and len(st["top_k_tri"]) > 0
        with urllib.request.urlopen(f"{base}/api/frame", timeout=5) as r:
            jpg = r.read()
            assert jpg[:2] == b"\xff\xd8"

        req_stop = urllib.request.Request(f"{base}/api/camera/stop", data=b"{}", method="POST")
        with urllib.request.urlopen(req_stop, timeout=5) as r:
            assert r.status == 200

        print(
            f"  - Upload video #005078 -> Single Top-1: {st['top_k_single'][0]['gloss']} ({st['top_k_single'][0]['prob']*100:.1f}%) "
            f"| Tri Top-1: {st['top_k_tri'][0]['gloss']} ({st['top_k_tri'][0]['prob']*100:.1f}%)"
        )
        return {
            "ok": True,
            "single_top1": st["top_k_single"][0]["gloss"],
            "tri_top1": st["top_k_tri"][0]["gloss"],
        }
    finally:
        app.live.stop()
        httpd.shutdown()
        httpd.server_close()


def main() -> None:
    cfg = RealtimeConfig(feature_mode="450D")
    engine = VSLInferenceEngine(cfg, load_single_on_init=True)
    engine.ensure_tri_loaded()
    print(f"Thiết bị suy luận TensorFlow: {engine.device_summary}")

    r1 = check_preprocessing(cfg)
    r2 = check_pose_blur_fallback(cfg)
    r3 = check_live_mp4_pipeline(cfg, engine)
    r4 = benchmark_e2e(cfg, engine)
    r5 = smoke_test_webserver(cfg)

    print("\n=== TỔNG KẾT KIỂM CHỨNG NHÓM A ===")
    print("  1. Preprocess parity:", r1)
    print("  2. Pose blur fallback:", r2)
    print("  3. Live MP4 416×416:", sum(x["top1_ok"] for x in r3), "/", len(r3), "Top-1 |", sum(x["top5_ok"] for x in r3), "/", len(r3), "Top-5")
    print("  4. E2E FPS (416×416):", r4["streaming_fps_mean"], "FPS (stream) |", r4["trigger_frame_fps"], "FPS (trigger frame)")
    print("  5. Web UI & Upload smoke test:", r5)


if __name__ == "__main__":
    main()

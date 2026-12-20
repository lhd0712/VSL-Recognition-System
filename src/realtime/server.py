"""Máy chủ Web cục bộ 1 trang cho hệ thống nhận diện VSL400 thời gian thực (Giai đoạn 07).

Tính năng chính:
- Đọc webcam ở 1280x720 MJPG 30 FPS với luồng đọc tách biệt (chống dồn trễ).
- Thu nhỏ ảnh đưa vào MediaPipe Holistic về 416x416, ngưỡng bám tay 0.35 + dự phòng Pose 15/16.
- Chạy song song cả 2 mô hình Đơn góc (Exp 2.2) và Đa góc (Exp 3.1 Tri-Stream [v,v,v]).
- Hỗ trợ chạy cả Webcam trực tiếp, Video có sẵn tải từ máy tính và Video mẫu Test VSL400.
"""

from __future__ import annotations

import argparse
import csv
import json
import socketserver
import tempfile
import threading
import time
import unicodedata
import uuid
import webbrowser
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qs, unquote, urlparse

import cv2
import numpy as np

from .config import RealtimeConfig
from .gesture_buffer import DetectionMode, GestureBuffer, PredictionStabilizer
from .holistic_extractor import HolisticExtractor, draw_overlay, prepare_square_frame
from .inference_engine import VSLInferenceEngine
from .one_euro_filter import OneEuroFilter225D

MAX_UPLOAD_BYTES = 150 * 1024 * 1024
ALLOWED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def normalize_vi(text: str) -> str:
    if not text:
        return ""
    text = text.replace("đ", "d").replace("Đ", "D")
    nfd = unicodedata.normalize("NFD", text)
    return " ".join("".join(ch for ch in nfd if unicodedata.category(ch) != "Mn").lower().split())


class TestCatalog:
    """Chỉ mục 3.429 mẫu tập kiểm thử độc lập (Test Signer-Disjoint) phục vụ mô phỏng."""

    def __init__(self, config: RealtimeConfig) -> None:
        self.config = config
        self.samples: list[dict[str, Any]] = []
        self.by_id: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.config.test_front_csv.exists():
            return
        with self.config.test_front_csv.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                vid = str(row.get("video_id", "")).strip().zfill(6)
                signer = str(row.get("signer_id", "")).strip().zfill(3)
                gloss = str(row.get("gloss", "")).strip()
                label = int(float(row.get("label", 0)))
                part = int(float(row.get("part", 0)))
                num_frames = int(float(row.get("num_frames", 0)))
                raw_front = str(
                    self.config.raw_root / f"Part_{part}" / f"split_{part}" / "front_view" / f"{vid}.mp4"
                )
                entry = {
                    "video_id": vid,
                    "signer_id": signer,
                    "gloss": gloss,
                    "gloss_norm": normalize_vi(gloss),
                    "label": label,
                    "part": part,
                    "num_frames": num_frames,
                    "raw_front": raw_front,
                }
                self.samples.append(entry)
                self.by_id[vid] = entry

    def search(
        self,
        query: str = "",
        limit: int = 400,
        signer: str = "",
        distinct_gloss: bool = False,
    ) -> dict[str, Any]:
        q = query.strip()
        q_norm = normalize_vi(q)
        signer_clean = signer.strip()

        matched: list[dict[str, Any]] = []
        seen_glosses: set[str] = set()
        for s in self.samples:
            if signer_clean and s["signer_id"] != signer_clean:
                continue
            if q and (
                q_norm not in s["gloss_norm"]
                and q.lower() not in s["video_id"]
                and q != s["signer_id"]
            ):
                continue
            matched.append(
                {
                    "video_id": s["video_id"],
                    "signer_id": s["signer_id"],
                    "gloss": s["gloss"],
                    "label": s["label"],
                    "part": s["part"],
                    "num_frames": s["num_frames"],
                }
            )

        if distinct_gloss and not q:
            unique_items: list[dict[str, Any]] = []
            for item in matched:
                if item["gloss"] not in seen_glosses:
                    seen_glosses.add(item["gloss"])
                    unique_items.append(item)
            unique_items.sort(key=lambda x: normalize_vi(x["gloss"]))
            return {
                "matched_total": len(matched),
                "items": unique_items[:limit],
            }

        return {
            "matched_total": len(matched),
            "items": matched[:limit],
        }


class _LatestFrameReader:
    """Luồng đọc webcam chuyên biệt chỉ giữ khung hình mới nhất để triệt tiêu trễ hàng đợi."""

    def __init__(self, cap: cv2.VideoCapture) -> None:
        self._cap = cap
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_seq: int = 0
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            ok, frm = self._cap.read()
            if ok and frm is not None:
                with self._lock:
                    self._latest_frame = frm
                    self._latest_seq += 1
            else:
                time.sleep(0.01)

    def read_latest(self, last_seq: int, timeout: float = 0.25) -> tuple[int, Optional[np.ndarray]]:
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline and not self._stop.is_set():
            with self._lock:
                if self._latest_seq != last_seq and self._latest_frame is not None:
                    return self._latest_seq, self._latest_frame.copy()
            time.sleep(0.004)
        return last_seq, None

    def close(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._cap.release()


def _make_placeholder_jpeg(message: str) -> bytes:
    canvas = np.zeros((416, 416, 3), dtype=np.uint8)
    canvas[:] = (20, 29, 46)
    cv2.putText(
        canvas, "VSL400 Realtime Demo", (72, 185),
        cv2.FONT_HERSHEY_SIMPLEX, 0.72, (147, 197, 253), 2, cv2.LINE_AA,
    )
    cv2.putText(
        canvas, message, (40, 228),
        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (226, 232, 240), 1, cv2.LINE_AA,
    )
    ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return buf.tobytes() if ok else b""


class LiveSession:
    """Phiên xử lý nền cho Webcam thật, Video tải lên hoặc Video mẫu Test VSL400."""

    def __init__(
        self,
        config: RealtimeConfig,
        engine: VSLInferenceEngine,
        catalog: TestCatalog,
    ) -> None:
        self.config = config
        self.engine = engine
        self.catalog = catalog

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._running = False
        self._source_type = "idle"  # idle | camera | video | upload
        self._source_label = "Chưa bật nguồn video"
        self._camera_index = 0
        self._mirror_display = True
        self._model_mode: str = config.live_model_mode
        self._initial_model_mode: str = config.live_model_mode
        self._need_extractor_reload = False
        self._last_error = ""

        self._buffer = GestureBuffer(config=config, mode="tbl")
        self._stabilizer = PredictionStabilizer(config=config)
        self._one_euro = OneEuroFilter225D(
            min_cutoff=config.one_euro_min_cutoff,
            beta=config.one_euro_beta,
        )

        self._latest_jpeg: bytes = _make_placeholder_jpeg("Bat Webcam, Tai Video hoac Mo phong Test")
        self._frame_seq = 0
        self._expected_gloss = ""
        self._top_k_single: list[dict[str, Any]] = []
        self._top_k_tri: list[dict[str, Any]] = []
        self._pred_meta_single: Optional[dict[str, Any]] = None
        self._pred_meta_tri: Optional[dict[str, Any]] = None
        self._last_gate_weights: Optional[dict[str, float]] = None
        self._history: list[dict[str, Any]] = []
        self._uploaded_temp_path: Optional[Path] = None

        self._latency: dict[str, float] = {
            "capture_ms": 0.0,
            "mediapipe_ms": 0.0,
            "draw_ms": 0.0,
            "preprocess_ms": 0.0,
            "infer_ms_single": 0.0,
            "infer_ms_tri": 0.0,
            "frame_total_ms": 0.0,
            "fps": 0.0,
        }
        self._buffer_state: dict[str, Any] = {
            "mode": "tbl",
            "state": "IDLE",
            "buffered_frames": 0,
            "active_hand": False,
            "in_signing_zone": False,
            "motion_energy": 0.0,
            "motion_source": "none",
            "min_elbow_deg": 180.0,
            "progress_ratio": 0.0,
            "last_event": "Sẵn sàng",
        }

    def start_camera(self, camera_index: int = 0) -> dict[str, Any]:
        self.stop()
        cap = cv2.VideoCapture(
            int(camera_index), cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else 0
        )
        if not cap.isOpened():
            cap = cv2.VideoCapture(int(camera_index))
        if not cap.isOpened():
            with self._lock:
                self._last_error = (
                    f"Không mở được webcam chỉ số {camera_index}. "
                    "Hãy kiểm tra kết nối hoặc chọn tải video/mô phỏng mẫu Test."
                )
                self._latest_jpeg = _make_placeholder_jpeg(f"Khong mo duoc Webcam {camera_index}")
                self._frame_seq += 1
            return {"ok": False, "error": self._last_error}

        if self.config.camera_use_mjpg:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.config.camera_width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.config.camera_height))
        cap.set(cv2.CAP_PROP_FPS, int(self.config.camera_fps))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        with self._lock:
            self._stop_event.clear()
            self._running = True
            self._source_type = "camera"
            self._camera_index = int(camera_index)
            self._source_label = f"Webcam #{camera_index} (MJPG {self.config.camera_width}×{self.config.camera_height})"
            self._expected_gloss = ""
            self._last_error = ""
            self._buffer.reset()
            self._stabilizer.reset()

        self._thread = threading.Thread(
            target=self._run_loop,
            args=(cap, False, False, False),
            daemon=True,
        )
        self._thread.start()
        return {"ok": True}

    def start_video_simulation(self, video_id: str) -> dict[str, Any]:
        sample = self.catalog.by_id.get(str(video_id).zfill(6))
        if sample is None:
            return {"ok": False, "error": f"Không tìm thấy mẫu Test {video_id}"}
        mp4_path = Path(sample["raw_front"])
        if not mp4_path.exists():
            return {"ok": False, "error": f"Không tồn tại tệp video: {mp4_path}"}

        self.stop()
        cap = cv2.VideoCapture(str(mp4_path))
        if not cap.isOpened():
            return {"ok": False, "error": f"OpenCV không mở được video {mp4_path.name}"}

        with self._lock:
            self._stop_event.clear()
            self._running = True
            self._source_type = "video"
            self._source_label = f"Mẫu Test #{sample['video_id']} (Nhãn gốc: {sample['gloss']})"
            self._expected_gloss = sample["gloss"]
            self._last_error = ""
            self._buffer.reset()
            self._stabilizer.reset()

        self._thread = threading.Thread(
            target=self._run_loop,
            args=(cap, True, True, True),
            daemon=True,
        )
        self._thread.start()
        return {"ok": True, "sample": {"video_id": sample["video_id"], "gloss": sample["gloss"]}}

    def start_uploaded_video(
        self,
        video_path: Path,
        display_name: str,
        whole_clip: bool = True,
    ) -> dict[str, Any]:
        self.stop()
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return {"ok": False, "error": f"Không giải mã được tệp video {display_name}"}

        with self._lock:
            self._uploaded_temp_path = video_path
            self._stop_event.clear()
            self._running = True
            self._source_type = "upload"
            self._source_label = f"Video từ máy: {display_name} ({'trọn clip' if whole_clip else 'tự cắt cử chỉ'})"
            self._expected_gloss = ""
            self._last_error = ""
            self._buffer.reset()
            self._stabilizer.reset()

        self._thread = threading.Thread(
            target=self._run_loop,
            args=(cap, False, True, whole_clip),
            daemon=True,
        )
        self._thread.start()
        return {"ok": True, "filename": display_name, "whole_clip": whole_clip}

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.5)
        self._thread = None
        with self._lock:
            self._running = False
            self._source_type = "idle"
            self._source_label = "Đã dừng"
            self._latest_jpeg = _make_placeholder_jpeg("Da dung phien - Chon nguon de chay")
            self._frame_seq += 1
            if self._uploaded_temp_path is not None and self._uploaded_temp_path.exists():
                try:
                    self._uploaded_temp_path.unlink()
                except OSError:
                    pass
                self._uploaded_temp_path = None

    def update_config(
        self,
        mode: Optional[DetectionMode] = None,
        mirror_display: Optional[bool] = None,
        min_confidence: Optional[float] = None,
        framing_mode: Optional[str] = None,
        motion_start_thresh: Optional[float] = None,
        motion_stop_ratio: Optional[float] = None,
        model_mode: Optional[str] = None,
        tbl_min_frames: Optional[int] = None,
        tbl_end_patience: Optional[int] = None,
        tbl_elbow_angle_deg: Optional[float] = None,
        tbl_wrist_margin_ratio: Optional[float] = None,
        tbl_min_duration_sec: Optional[float] = None,
        tbl_rest_hold_sec: Optional[float] = None,
        tbl_end_hold_sec: Optional[float] = None,
        enable_one_euro: Optional[bool] = None,
        min_hand_conf: Optional[float] = None,
        temperature: Optional[float] = None,
        min_margin: Optional[float] = None,
        ood_max_entropy: Optional[float] = None,
        enable_ood_filter: Optional[bool] = None,
    ) -> dict[str, Any]:
        effective_model_mode = (
            None
            if self.config.lock_model_mode
            else (model_mode if model_mode in ("both", "single", "tristream") else None)
        )
        target_mm = effective_model_mode if effective_model_mode is not None else self._model_mode
        if target_mm in ("both", "tristream"):
            self.engine.ensure_tri_loaded()
        if target_mm in ("both", "single"):
            self.engine.ensure_single_loaded()

        with self._lock:
            if mode is not None and mode in ("tbl", "sliding", "manual"):
                self._buffer.set_mode(mode)
                self._stabilizer.reset()
            if mirror_display is not None:
                self._mirror_display = bool(mirror_display)
            if min_confidence is not None:
                self.config.min_confidence = max(0.10, min(0.95, float(min_confidence)))
            if temperature is not None:
                self.config.temperature = round(max(0.50, min(2.50, float(temperature))), 2)
            if min_margin is not None:
                self.config.min_margin = round(max(0.00, min(0.60, float(min_margin))), 2)
            if ood_max_entropy is not None:
                self.config.ood_max_entropy = round(max(0.15, min(0.95, float(ood_max_entropy))), 2)
            if enable_ood_filter is not None:
                self.config.enable_ood_filter = bool(enable_ood_filter)
            if framing_mode is not None and framing_mode in ("letterbox", "crop"):
                self.config.framing_mode = framing_mode  # type: ignore[assignment]
            if motion_stop_ratio is not None:
                self.config.motion_stop_ratio = max(0.20, min(0.75, float(motion_stop_ratio)))
            if motion_start_thresh is not None:
                self.config.motion_start_thresh = max(0.010, min(0.150, float(motion_start_thresh)))
            self.config.motion_stop_thresh = round(
                self.config.motion_start_thresh * self.config.motion_stop_ratio, 4
            )
            if tbl_min_frames is not None:
                self.config.tbl_min_frames = max(4, min(40, int(tbl_min_frames)))
            if tbl_end_patience is not None:
                self.config.tbl_end_patience = max(2, min(15, int(tbl_end_patience)))
            if tbl_elbow_angle_deg is not None:
                self.config.tbl_elbow_angle_deg = max(120.0, min(175.0, float(tbl_elbow_angle_deg)))
            if tbl_wrist_margin_ratio is not None:
                self.config.tbl_wrist_margin_ratio = max(0.45, min(1.50, float(tbl_wrist_margin_ratio)))
            if tbl_min_duration_sec is not None:
                self.config.tbl_min_duration_sec = max(0.12, min(1.50, float(tbl_min_duration_sec)))
            if tbl_rest_hold_sec is not None:
                self.config.tbl_rest_hold_sec = max(0.10, min(1.50, float(tbl_rest_hold_sec)))
            if tbl_end_hold_sec is not None:
                self.config.tbl_end_hold_sec = max(0.08, min(2.00, float(tbl_end_hold_sec)))
            if enable_one_euro is not None:
                self.config.enable_one_euro = bool(enable_one_euro)
                self._one_euro.reset()
            if min_hand_conf is not None:
                new_hc = max(0.20, min(0.80, float(min_hand_conf)))
                if abs(new_hc - self.config.min_hand_landmarks_confidence) > 1e-4:
                    self.config.min_hand_landmarks_confidence = new_hc
                    self._need_extractor_reload = True
            if effective_model_mode is not None:
                self._model_mode = effective_model_mode
                self.config.live_model_mode = effective_model_mode  # type: ignore[assignment]
                self._stabilizer.reset()
        return self.get_state()

    def reset_config_defaults(self) -> dict[str, Any]:
        target_mm = self._initial_model_mode
        if target_mm in ("both", "single"):
            self.engine.ensure_single_loaded()
        if target_mm in ("both", "tristream"):
            self.engine.ensure_tri_loaded()
        with self._lock:
            old_hc = self.config.min_hand_landmarks_confidence
            self.config.reset_tunable_defaults()
            self._model_mode = target_mm
            self.config.live_model_mode = target_mm  # type: ignore[assignment]
            self._mirror_display = True
            self._buffer.set_mode("tbl")
            self._stabilizer.reset()
            self._one_euro.reset()
            if abs(old_hc - self.config.min_hand_landmarks_confidence) > 1e-4:
                self._need_extractor_reload = True
        return self.get_state()

    def _run_live_predictions(self, seq: np.ndarray) -> dict[str, Any]:
        """Chạy song song hoặc đơn lẻ tùy theo `_model_mode`."""
        with self._lock:
            mm = self._model_mode

        sv_dict: Optional[dict[str, Any]] = None
        tri_dict: Optional[dict[str, Any]] = None
        if mm in ("both", "single"):
            sv_dict = self.engine.predict_single(seq, top_k=5).to_dict()
        if mm in ("both", "tristream"):
            tri_dict = self.engine.predict_tristream(seq, seq, seq, top_k=5).to_dict()
        return {"model_mode": mm, "single": sv_dict, "tri": tri_dict}

    def toggle_manual(self) -> dict[str, Any]:
        with self._lock:
            recording, seq = self._buffer.toggle_manual()
        if seq is not None:
            bundle = self._run_live_predictions(seq)
            self._record_prediction(bundle, mode_label="manual", seq_len=len(seq), add_history=True)
        return {"recording": recording, "state": self.get_state()}

    def undo_history(self) -> dict[str, Any]:
        with self._lock:
            if self._history:
                self._history.pop(0)
        return self.get_state()

    def clear_history(self) -> dict[str, Any]:
        with self._lock:
            self._history.clear()
        return self.get_state()

    @staticmethod
    def _extract_pred_meta(res: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
        if res is None:
            return None
        return {
            "top1_gloss": res.get("top1_gloss", ""),
            "top1_prob": res.get("top1_prob", 0.0),
            "margin": res.get("margin", 0.0),
            "norm_entropy": res.get("norm_entropy", 0.0),
            "temperature": res.get("temperature", 1.0),
            "is_ood": bool(res.get("is_ood", False)),
            "ood_reason": res.get("ood_reason", ""),
        }

    def _record_prediction(
        self,
        bundle: dict[str, Any],
        mode_label: str,
        seq_len: int,
        add_history: bool = True,
    ) -> Optional[str]:
        now_str = datetime.now().strftime("%H:%M:%S")
        sv = bundle["single"]
        tri = bundle["tri"]
        primary = sv if sv is not None else tri
        prep_ms = sv["preprocess_ms"] if sv is not None else (tri["preprocess_ms"] if tri else 0.0)
        event_override: Optional[str] = None

        with self._lock:
            if sv is not None:
                self._top_k_single = sv["top_k"]
                self._pred_meta_single = self._extract_pred_meta(sv)
                self._latency["infer_ms_single"] = sv["infer_ms"]
            else:
                self._top_k_single = []
                self._pred_meta_single = None
                self._latency["infer_ms_single"] = 0.0

            if tri is not None:
                self._top_k_tri = tri["top_k"]
                self._pred_meta_tri = self._extract_pred_meta(tri)
                self._last_gate_weights = tri.get("gate_weights")
                self._latency["infer_ms_tri"] = tri["infer_ms"]
            else:
                self._top_k_tri = []
                self._pred_meta_tri = None
                self._last_gate_weights = None
                self._latency["infer_ms_tri"] = 0.0

            self._latency["preprocess_ms"] = prep_ms

            if primary is not None:
                is_live_mode = mode_label not in ("manual", "whole_clip")
                if is_live_mode and self.config.enable_ood_filter and primary.get("is_ood", False):
                    event_override = f"Từ chối OOD ({primary.get('ood_reason', 'chưa rõ cử chỉ')})"
                elif add_history:
                    min_c = self.config.min_confidence if is_live_mode else 0.0
                    if primary["top1_prob"] >= min_c:
                        self._history.insert(
                            0,
                            {
                                "gloss": primary["top1_gloss"],
                                "prob": primary["top1_prob"],
                                "tri_gloss": tri["top1_gloss"] if (sv is not None and tri is not None) else None,
                                "tri_prob": tri["top1_prob"] if (sv is not None and tri is not None) else None,
                                "mode": mode_label,
                                "frames": seq_len,
                                "time": now_str,
                            },
                        )
                        self._history = self._history[:30]
        return event_override

    def _run_loop(
        self,
        cap: cv2.VideoCapture,
        assume_square: bool,
        is_file: bool,
        whole_clip: bool,
    ) -> None:
        extractor: Optional[HolisticExtractor] = None
        cam_reader: Optional[_LatestFrameReader] = None if is_file else _LatestFrameReader(cap)

        try:
            extractor = HolisticExtractor(self.config)
            file_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            if not np.isfinite(file_fps) or file_fps <= 1.0 or file_fps > 60.0:
                file_fps = 25.0
            frame_interval = 1.0 / file_fps

            frame_idx = 0
            cam_seq = 0
            pass_idx = 0
            whole_frames: list[np.ndarray] = []
            with self._lock:
                self._one_euro.reset()

            while not self._stop_event.is_set():
                t_loop0 = time.perf_counter()

                # Kiểm tra đổi ngưỡng bám tay động
                with self._lock:
                    need_reload = self._need_extractor_reload
                    self._need_extractor_reload = False
                if need_reload and extractor is not None:
                    extractor.reset_stream()

                if cam_reader is not None:
                    cam_seq, frame = cam_reader.read_latest(cam_seq, timeout=0.25)
                    t_cap = (time.perf_counter() - t_loop0) * 1000.0
                    if frame is None:
                        continue
                else:
                    ret, frame = cap.read()
                    t_cap = (time.perf_counter() - t_loop0) * 1000.0
                    if not ret or frame is None:
                        if is_file:
                            if whole_clip and len(whole_frames) >= 4:
                                seq_arr = np.asarray(whole_frames, dtype=np.float32)
                                bundle = self._run_live_predictions(seq_arr)
                                self._record_prediction(
                                    bundle,
                                    mode_label="whole_clip",
                                    seq_len=len(seq_arr),
                                    add_history=(pass_idx == 0),
                                )
                                with self._lock:
                                    self._buffer_state["last_event"] = (
                                        f"Đã dự đoán trọn video ({len(seq_arr)} khung)"
                                    )
                            elif not whole_clip:
                                with self._lock:
                                    tail = self._buffer.flush(min_frames=4)
                                if tail is not None:
                                    bundle = self._run_live_predictions(tail)
                                    self._record_prediction(
                                        bundle,
                                        mode_label=self._buffer.mode,
                                        seq_len=len(tail),
                                        add_history=(pass_idx == 0),
                                    )

                            if self._stop_event.wait(1.5):
                                break
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            extractor.reset_stream()
                            frame_idx = 0
                            pass_idx += 1
                            whole_frames.clear()
                            with self._lock:
                                self._buffer.reset()
                                self._stabilizer.reset()
                                self._one_euro.reset()
                            continue
                        time.sleep(0.02)
                        continue

                with self._lock:
                    cur_framing = self.config.framing_mode
                    mirror = self._mirror_display and (not is_file)
                    mp_size = int(self.config.mediapipe_input_size)

                square = frame if assume_square else prepare_square_frame(frame, cur_framing)
                if square.shape[0] != mp_size:
                    interp = cv2.INTER_AREA if square.shape[0] > mp_size else cv2.INTER_LINEAR
                    square = cv2.resize(square, (mp_size, mp_size), interpolation=interp)

                ts_s = (frame_idx / file_fps) if is_file else time.perf_counter()
                ts_ms = int(round(ts_s * 1000.0)) if is_file else None
                ext = extractor.extract_frame(square, timestamp_ms=ts_ms, assume_square=True)

                with self._lock:
                    use_one_euro = self.config.enable_one_euro
                if use_one_euro:
                    ext.landmarks_225 = self._one_euro.filter(
                        ext.landmarks_225,
                        ext.has_right_hand,
                        ext.has_left_hand,
                        ext.has_pose,
                        timestamp_s=ts_s,
                    )

                if is_file and whole_clip:
                    whole_frames.append(ext.landmarks_225)
                    state_label = "RECORDING"
                    buf_stat_dict = {
                        "mode": "whole_clip",
                        "state": "RECORDING",
                        "buffered_frames": len(whole_frames),
                        "active_hand": ext.has_right_hand or ext.has_left_hand,
                        "in_signing_zone": ext.hands_in_signing_zone or ext.pose_wrist_in_zone,
                        "motion_energy": 0.0,
                        "motion_source": "whole_clip",
                        "min_elbow_deg": round(min(ext.left_elbow_deg, ext.right_elbow_deg), 1),
                        "progress_ratio": min(1.0, len(whole_frames) / 64.0),
                        "last_event": f"Đang đọc trọn video ({len(whole_frames)} khung)",
                    }
                else:
                    with self._lock:
                        seq, buf_stat = self._buffer.push(ext, timestamp_s=ts_s)
                        current_mode = self._buffer.mode

                    event_override: Optional[str] = None
                    if seq is not None:
                        bundle = self._run_live_predictions(seq)
                        if current_mode == "sliding":
                            primary = bundle["single"] or bundle["tri"]
                            accepted_id = None
                            if primary is not None and not (self.config.enable_ood_filter and primary.get("is_ood", False)):
                                ids = [it["id"] for it in primary["top_k"]]
                                probs = [it["prob"] for it in primary["top_k"]]
                                accepted_id = self._stabilizer.update(ids, probs)
                            event_override = self._record_prediction(
                                bundle,
                                mode_label="sliding",
                                seq_len=len(seq),
                                add_history=(accepted_id is not None),
                            )
                        else:
                            event_override = self._record_prediction(
                                bundle,
                                mode_label=current_mode,
                                seq_len=len(seq),
                                add_history=True,
                            )

                    state_label = buf_stat.state
                    buf_stat_dict = {
                        "mode": buf_stat.mode,
                        "state": buf_stat.state,
                        "buffered_frames": buf_stat.buffered_frames,
                        "active_hand": buf_stat.active_hand,
                        "in_signing_zone": buf_stat.in_signing_zone,
                        "motion_energy": round(buf_stat.motion_energy, 4),
                        "motion_source": buf_stat.motion_source,
                        "min_elbow_deg": round(buf_stat.min_elbow_deg, 1),
                        "progress_ratio": round(buf_stat.progress_ratio, 3),
                        "last_event": event_override or buf_stat.last_event,
                    }

                t_draw0 = time.perf_counter()
                vis = draw_overlay(square, ext, mirror_display=mirror, state_name=state_label)
                ok, jpg_buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
                t_draw = (time.perf_counter() - t_draw0) * 1000.0

                elapsed_s = time.perf_counter() - t_loop0
                if is_file and elapsed_s < frame_interval:
                    time.sleep(frame_interval - elapsed_s)
                total_ms = (time.perf_counter() - t_loop0) * 1000.0

                with self._lock:
                    if ok:
                        self._latest_jpeg = jpg_buf.tobytes()
                        self._frame_seq += 1
                    self._buffer_state = buf_stat_dict
                    self._latency["capture_ms"] = round(t_cap, 2)
                    self._latency["mediapipe_ms"] = round(ext.latency_ms, 2)
                    self._latency["draw_ms"] = round(t_draw, 2)
                    self._latency["frame_total_ms"] = round(total_ms, 2)
                    self._latency["fps"] = round(1000.0 / max(1.0, total_ms), 1)
                frame_idx += 1

        except Exception as exc:
            with self._lock:
                self._last_error = f"Lỗi luồng xử lý: {exc}"
        finally:
            if cam_reader is not None:
                cam_reader.close()
            else:
                cap.release()
            if extractor is not None:
                extractor.close()
            with self._lock:
                self._running = False

    def get_latest_jpeg(self) -> tuple[int, bytes]:
        with self._lock:
            return self._frame_seq, self._latest_jpeg

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "running": self._running,
                "source_type": self._source_type,
                "source_label": self._source_label,
                "expected_gloss": self._expected_gloss,
                "mirror_display": self._mirror_display,
                "model_mode": self._model_mode,
                "lock_model_mode": self.config.lock_model_mode,
                "framing_mode": self.config.framing_mode,
                "feature_mode": self.config.feature_mode,
                "feature_dim": self.config.feature_dim,
                "tunable": {
                    "motion_start_thresh": self.config.motion_start_thresh,
                    "motion_stop_ratio": self.config.motion_stop_ratio,
                    "tbl_min_frames": self.config.tbl_min_frames,
                    "tbl_end_patience": self.config.tbl_end_patience,
                    "tbl_elbow_angle_deg": self.config.tbl_elbow_angle_deg,
                    "tbl_wrist_margin_ratio": round(self.config.tbl_wrist_margin_ratio, 2),
                    "tbl_min_duration_sec": round(self.config.tbl_min_duration_sec, 2),
                    "tbl_rest_hold_sec": round(self.config.tbl_rest_hold_sec, 2),
                    "tbl_end_hold_sec": round(self.config.tbl_end_hold_sec, 2),
                    "enable_one_euro": self.config.enable_one_euro,
                    "enable_ood_filter": self.config.enable_ood_filter,
                    "temperature": round(self.config.temperature, 2),
                    "min_confidence": self.config.min_confidence,
                    "min_margin": round(self.config.min_margin, 2),
                    "ood_max_entropy": round(self.config.ood_max_entropy, 2),
                    "min_hand_conf": self.config.min_hand_landmarks_confidence,
                },
                "last_error": self._last_error,
                "buffer": dict(self._buffer_state),
                "latency": dict(self._latency),
                "top_k_single": list(self._top_k_single),
                "top_k_tri": list(self._top_k_tri),
                "pred_meta_single": dict(self._pred_meta_single) if self._pred_meta_single else None,
                "pred_meta_tri": dict(self._pred_meta_tri) if self._pred_meta_tri else None,
                "gate_weights": dict(self._last_gate_weights) if self._last_gate_weights else None,
                "history": list(self._history),
            }


class RealtimeAppContext:
    """Ngữ cảnh dùng chung cho mọi request HTTP đa luồng."""

    def __init__(
        self,
        config: RealtimeConfig,
        preload_single: Optional[bool] = None,
        preload_tri: Optional[bool] = None,
    ) -> None:
        self.config = config
        self.index_html = Path(__file__).resolve().parent / "static" / "index.html"
        should_load_single = (
            (config.live_model_mode in ("both", "single"))
            if preload_single is None
            else preload_single
        )
        should_load_tri = (
            (config.live_model_mode in ("both", "tristream"))
            if preload_tri is None
            else preload_tri
        )
        self.engine = VSLInferenceEngine(config=config, load_single_on_init=should_load_single)
        if should_load_tri:
            self.engine.ensure_tri_loaded()
        self.catalog = TestCatalog(config=config)
        self.live = LiveSession(config=config, engine=self.engine, catalog=self.catalog)
        self.upload_dir = Path(tempfile.gettempdir()) / "vsl400_uploads"
        self.upload_dir.mkdir(parents=True, exist_ok=True)


class ThreadingHTTPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    daemon_threads = True
    allow_reuse_address = True


def create_handler_class(app: RealtimeAppContext) -> type[BaseHTTPRequestHandler]:
    class VSLRealtimeHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            pass

        def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            try:
                return json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                return {}

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            params = parse_qs(parsed.query)

            if path == "/" or path == "/index.html":
                html_bytes = app.index_html.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return

            if path == "/api/health":
                self._send_json(
                    {
                        "ok": True,
                        "feature_mode": app.config.feature_mode,
                        "feature_dim": app.config.feature_dim,
                        "live_model_mode": app.config.live_model_mode,
                        "lock_model_mode": app.config.lock_model_mode,
                        "mediapipe_input_size": app.config.mediapipe_input_size,
                        "device": app.engine.device_summary,
                        "single_loaded": app.engine.single_loaded,
                        "tri_loaded": app.engine.tri_loaded,
                        "test_samples_count": len(app.catalog.samples),
                    }
                )
                return

            if path == "/api/state":
                self._send_json(app.live.get_state())
                return

            if path == "/api/test_samples":
                q = (params.get("q", [""])[0] or "")
                signer = (params.get("signer", [""])[0] or "")
                distinct = (params.get("distinct_gloss", ["0"])[0] or "0") == "1"
                limit = min(500, max(1, int(params.get("limit", ["400"])[0])))
                res_s = app.catalog.search(query=q, limit=limit, signer=signer, distinct_gloss=distinct)
                self._send_json(
                    {
                        "ok": True,
                        "total": len(app.catalog.samples),
                        "matched_total": res_s["matched_total"],
                        "items": res_s["items"],
                    }
                )
                return

            if path == "/api/frame":
                _, jpg = app.live.get_latest_jpeg()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(jpg)
                return

            if path == "/api/stream":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                last_seq = -1
                try:
                    while True:
                        seq, jpg = app.live.get_latest_jpeg()
                        if seq != last_seq and jpg:
                            header = (
                                b"--frame\r\n"
                                b"Content-Type: image/jpeg\r\n"
                                + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                            )
                            self.wfile.write(header + jpg + b"\r\n")
                            self.wfile.flush()
                            last_seq = seq
                        time.sleep(0.025)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

            self._send_json({"ok": False, "error": "Không tìm thấy endpoint"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            params = parse_qs(parsed.query)

            if path == "/api/upload_video":
                length = int(self.headers.get("Content-Length", "0") or 0)
                if length <= 0 or length > MAX_UPLOAD_BYTES:
                    self._send_json(
                        {"ok": False, "error": f"Kích thước video không hợp lệ (tối đa {MAX_UPLOAD_BYTES // (1024*1024)} MB)"},
                        status=HTTPStatus.BAD_REQUEST,
                    )
                    return

                raw_name = unquote(params.get("filename", ["uploaded.mp4"])[0] or "uploaded.mp4")
                safe_name = Path(raw_name).name
                ext = Path(safe_name).suffix.lower() or ".mp4"
                if ext not in ALLOWED_VIDEO_EXTS:
                    self._send_json(
                        {"ok": False, "error": f"Định dạng chưa hỗ trợ: {ext}"},
                        status=HTTPStatus.BAD_REQUEST,
                    )
                    return

                whole_clip = (params.get("whole_clip", ["1"])[0] or "1") != "0"
                video_bytes = self.rfile.read(length)
                dst = app.upload_dir / f"{uuid.uuid4().hex[:10]}{ext}"
                dst.write_bytes(video_bytes)

                res = app.live.start_uploaded_video(dst, display_name=safe_name, whole_clip=whole_clip)
                if not res.get("ok") and dst.exists():
                    try:
                        dst.unlink()
                    except OSError:
                        pass
                self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return

            body = self._read_json_body()

            if path == "/api/camera/start":
                idx = int(body.get("camera_index", 0))
                res = app.live.start_camera(camera_index=idx)
                self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/camera/stop":
                app.live.stop()
                self._send_json({"ok": True, "state": app.live.get_state()})
                return

            if path == "/api/simulate_video":
                vid = str(body.get("video_id", ""))
                res = app.live.start_video_simulation(vid)
                self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/config":
                state = app.live.update_config(
                    mode=body.get("mode"),
                    mirror_display=body.get("mirror_display"),
                    min_confidence=body.get("min_confidence"),
                    framing_mode=body.get("framing_mode"),
                    motion_start_thresh=body.get("motion_start_thresh"),
                    motion_stop_ratio=body.get("motion_stop_ratio"),
                    model_mode=body.get("model_mode"),
                    tbl_min_frames=body.get("tbl_min_frames"),
                    tbl_end_patience=body.get("tbl_end_patience"),
                    tbl_elbow_angle_deg=body.get("tbl_elbow_angle_deg"),
                    tbl_wrist_margin_ratio=body.get("tbl_wrist_margin_ratio"),
                    tbl_min_duration_sec=body.get("tbl_min_duration_sec"),
                    tbl_rest_hold_sec=body.get("tbl_rest_hold_sec"),
                    tbl_end_hold_sec=body.get("tbl_end_hold_sec"),
                    enable_one_euro=body.get("enable_one_euro"),
                    min_hand_conf=body.get("min_hand_conf"),
                    temperature=body.get("temperature"),
                    min_margin=body.get("min_margin"),
                    ood_max_entropy=body.get("ood_max_entropy"),
                    enable_ood_filter=body.get("enable_ood_filter"),
                )
                self._send_json({"ok": True, "state": state})
                return

            if path == "/api/config/reset":
                state = app.live.reset_config_defaults()
                self._send_json({"ok": True, "state": state})
                return

            if path == "/api/manual/toggle":
                self._send_json({"ok": True, **app.live.toggle_manual()})
                return

            if path == "/api/history/undo":
                self._send_json({"ok": True, "state": app.live.undo_history()})
                return

            if path == "/api/history/clear":
                self._send_json({"ok": True, "state": app.live.clear_history()})
                return

            self._send_json({"ok": False, "error": "Không tìm thấy endpoint"}, status=HTTPStatus.NOT_FOUND)

    return VSLRealtimeHandler


def start_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    live_model_mode: str = "single",
    lock_model_mode: bool = False,
    open_browser: bool = True,
    preload_single: Optional[bool] = None,
    preload_tri: Optional[bool] = None,
) -> tuple[ThreadingHTTPServer, RealtimeAppContext]:
    cfg = RealtimeConfig(
        host=host,
        port=port,
        live_model_mode=live_model_mode,  # type: ignore[arg-type]
        lock_model_mode=bool(lock_model_mode),
    )
    app = RealtimeAppContext(cfg, preload_single=preload_single, preload_tri=preload_tri)
    handler_cls = create_handler_class(app)
    httpd = ThreadingHTTPServer((host, port), handler_cls)
    actual_port = httpd.server_address[1]
    url = f"http://{host}:{actual_port}"
    lock_tag = " [Khóa mô hình]" if cfg.lock_model_mode else ""
    print(
        f"[VSL400 Realtime] Đang chạy tại {url} | Đặc trưng: {cfg.feature_mode} ({cfg.feature_dim}D) | "
        f"Mô hình: {cfg.live_model_mode}{lock_tag} | MediaPipe: {cfg.mediapipe_input_size}×{cfg.mediapipe_input_size} | "
        f"Thiết bị: {app.engine.device_summary}"
    )
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    return httpd, app


def main() -> None:
    parser = argparse.ArgumentParser(description="Máy chủ Web cục bộ nhận diện VSL400 thời gian thực (348D).")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--live-model", choices=["both", "single", "tristream"], default="single")
    parser.add_argument("--lock-model", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    httpd, app = start_server(
        host=args.host,
        port=args.port,
        live_model_mode=args.live_model,
        lock_model_mode=args.lock_model,
        open_browser=not args.no_browser,
        preload_single=None,
        preload_tri=None,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[VSL400 Realtime] Đang dừng máy chủ...")
    finally:
        app.live.stop()
        httpd.shutdown()
        httpd.server_close()


if __name__ == "__main__":
    main()

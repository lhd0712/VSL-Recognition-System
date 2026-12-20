"""Bộ trích xuất khung xương MediaPipe Holistic 225D trực tuyến (Tasks Vision API).

Hỗ trợ chống mờ ảnh (ngưỡng bám tay có thể hạ xuống 0.35, báo hiệu cổ tay Pose 15/16
làm dự phòng khi bàn tay bị nhòe chuyển động) và cắt/đệm vuông 1:1 (`letterbox`/`crop`).
"""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import cv2
import mediapipe as mp
import numpy as np

from .config import RealtimeConfig

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)

POSE_UPPER_CONNECTIONS = (
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24), (9, 10),
)


@contextmanager
def _suppress_c_stderr():
    """Ẩn log C++ rườm rà của TFLite/MediaPipe khi khởi tạo và suy luận trên Windows."""
    null_fd = None
    old_stderr_fd = None
    try:
        null_fd = os.open(os.devnull, os.O_RDWR)
        old_stderr_fd = os.dup(2)
        os.dup2(null_fd, 2)
        yield
    except OSError:
        yield
    finally:
        if old_stderr_fd is not None:
            try:
                os.dup2(old_stderr_fd, 2)
                os.close(old_stderr_fd)
            except OSError:
                pass
        if null_fd is not None:
            try:
                os.close(null_fd)
            except OSError:
                pass


def center_crop_square(frame_bgr: np.ndarray) -> np.ndarray:
    """Cắt vùng vuông 1:1 ở tâm ảnh."""
    h, w = frame_bgr.shape[:2]
    if h == w:
        return frame_bgr
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    return frame_bgr[y0 : y0 + side, x0 : x0 + side]


def pad_to_square(frame_bgr: np.ndarray) -> np.ndarray:
    """Đệm viền đen tạo khung vuông 1:1, giữ trọn 100% trường nhìn ngang/dọc gốc."""
    h, w = frame_bgr.shape[:2]
    if h == w:
        return frame_bgr
    side = max(h, w)
    canvas = np.zeros((side, side, 3), dtype=frame_bgr.dtype)
    y0 = (side - h) // 2
    x0 = (side - w) // 2
    canvas[y0 : y0 + h, x0 : x0 + w] = frame_bgr
    return canvas


def prepare_square_frame(
    frame_bgr: np.ndarray,
    framing_mode: Literal["letterbox", "crop"] = "letterbox",
) -> np.ndarray:
    """Chuyển khung hình webcam thành ảnh vuông 1:1 theo chế độ đã chọn."""
    if framing_mode == "crop":
        return center_crop_square(frame_bgr)
    return pad_to_square(frame_bgr)


def _joint_angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Tính góc tại đỉnh `b` tạo bởi hai đoạn `ba` và `bc` (độ, 0..180)."""
    if np.all(a == 0) or np.all(b == 0) or np.all(c == 0):
        return 180.0
    ba = a - b
    bc = c - b
    na = float(np.linalg.norm(ba))
    nc = float(np.linalg.norm(bc))
    if na < 1e-6 or nc < 1e-6:
        return 180.0
    cos_val = float(np.clip(np.dot(ba, bc) / (na * nc), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_val)))


@dataclass
class FrameExtractionResult:
    """Kết quả trích xuất 225D và các đặc trưng vùng ký/nghỉ/chuyển động/dự phòng Pose."""

    landmarks_225: np.ndarray
    has_right_hand: bool
    has_left_hand: bool
    has_pose: bool
    left_elbow_deg: float
    right_elbow_deg: float
    max_wrist_conf: float
    shoulder_width: float
    rest_line_y: float
    hands_in_signing_zone: bool
    pose_wrist_in_zone: bool
    both_hands_resting: bool
    latency_ms: float


class HolisticExtractor:
    """Lớp bọc `mp.tasks.vision.HolisticLandmarker` ở chế độ `RunningMode.VIDEO`."""

    def __init__(
        self,
        config: Optional[RealtimeConfig] = None,
        hand_conf: Optional[float] = None,
    ) -> None:
        self.config = config or RealtimeConfig()
        self._hand_conf = float(
            self.config.min_hand_landmarks_confidence if hand_conf is None else hand_conf
        )
        task_path = Path(self.config.holistic_task_path)
        if not task_path.exists():
            raise FileNotFoundError(f"Không tìm thấy tệp mô hình MediaPipe: {task_path}")

        options = mp.tasks.vision.HolisticLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(task_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            min_face_detection_confidence=self.config.min_face_detection_confidence,
            min_face_landmarks_confidence=self.config.min_face_landmarks_confidence,
            min_pose_detection_confidence=self.config.min_pose_detection_confidence,
            min_pose_landmarks_confidence=self.config.min_pose_landmarks_confidence,
            min_hand_landmarks_confidence=self._hand_conf,
            output_face_blendshapes=False,
            output_segmentation_mask=False,
        )
        with _suppress_c_stderr():
            self._landmarker = mp.tasks.vision.HolisticLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1

    @property
    def hand_conf(self) -> float:
        return self._hand_conf

    def reset_stream(self, hand_conf: Optional[float] = None) -> None:
        """Khởi tạo lại landmarker khi bắt đầu nguồn mới hoặc đổi ngưỡng bám tay."""
        self.close()
        self.__init__(self.config, hand_conf=hand_conf)

    def extract_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: Optional[int] = None,
        assume_square: bool = False,
    ) -> FrameExtractionResult:
        """Trích xuất vector 225D từ một khung hình BGR."""
        t0 = time.perf_counter()
        square_bgr = (
            frame_bgr
            if assume_square
            else prepare_square_frame(frame_bgr, self.config.framing_mode)
        )
        frame_rgb = cv2.cvtColor(square_bgr, cv2.COLOR_BGR2RGB)
        if not frame_rgb.flags["C_CONTIGUOUS"]:
            frame_rgb = np.ascontiguousarray(frame_rgb)

        if timestamp_ms is None:
            timestamp_ms = int(time.perf_counter() * 1000.0)
        timestamp_ms = max(int(timestamp_ms), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        with _suppress_c_stderr():
            res = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        arr = np.zeros(225, dtype=np.float32)
        has_rh = bool(res.right_hand_landmarks)
        has_lh = bool(res.left_hand_landmarks)
        has_pose = bool(res.pose_landmarks)

        if has_rh:
            for i, lm in enumerate(res.right_hand_landmarks[:21]):
                arr[i * 3 : i * 3 + 3] = (lm.x, lm.y, lm.z)

        if has_lh:
            for i, lm in enumerate(res.left_hand_landmarks[:21]):
                arr[63 + i * 3 : 63 + i * 3 + 3] = (lm.x, lm.y, lm.z)

        left_wrist_conf = 0.0
        right_wrist_conf = 0.0
        max_wrist_conf = 0.0
        if has_pose:
            for i, lm in enumerate(res.pose_landmarks[:33]):
                arr[126 + i * 3 : 126 + i * 3 + 3] = (lm.x, lm.y, lm.z)
            if 15 < len(res.pose_landmarks):
                vis = getattr(res.pose_landmarks[15], "visibility", None)
                pres = getattr(res.pose_landmarks[15], "presence", None)
                c = vis if vis is not None else (pres if pres is not None else 0.0)
                if c is not None:
                    left_wrist_conf = float(c)
            if 16 < len(res.pose_landmarks):
                vis = getattr(res.pose_landmarks[16], "visibility", None)
                pres = getattr(res.pose_landmarks[16], "presence", None)
                c = vis if vis is not None else (pres if pres is not None else 0.0)
                if c is not None:
                    right_wrist_conf = float(c)
            max_wrist_conf = max(left_wrist_conf, right_wrist_conf)
        elif has_rh or has_lh:
            left_wrist_conf = 0.75 if has_lh else 0.0
            right_wrist_conf = 0.75 if has_rh else 0.0
            max_wrist_conf = 0.75

        pose = arr[126:225].reshape(33, 3)[:, :2]
        left_elbow_deg = _joint_angle_deg(pose[11], pose[13], pose[15]) if has_pose else 180.0
        right_elbow_deg = _joint_angle_deg(pose[12], pose[14], pose[16]) if has_pose else 180.0
        if left_wrist_conf < 0.35 and (not has_lh):
            left_elbow_deg = 180.0
        if right_wrist_conf < 0.35 and (not has_rh):
            right_elbow_deg = 180.0

        has_shoulders = has_pose and np.any(pose[11] != 0) and np.any(pose[12] != 0)
        if has_shoulders:
            shoulder_width = max(0.08, float(np.linalg.norm(pose[11] - pose[12])))
            shoulder_mid_y = 0.5 * float(pose[11, 1] + pose[12, 1])
            rest_line_y = min(0.90, max(0.35, shoulder_mid_y + self.config.tbl_wrist_margin_ratio * shoulder_width))
        else:
            shoulder_width = 0.25
            rest_line_y = 0.78

        min_elbow = min(left_elbow_deg, right_elbow_deg)
        arms_straight = (min_elbow >= self.config.tbl_elbow_angle_deg) or (
            not has_rh and not has_lh and max_wrist_conf < 0.35
        )
        both_hands_resting = arms_straight
        hands_in_zone = (has_rh or has_lh) and (not arms_straight)
        pose_wrist_in_zone = has_pose and (not arms_straight)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return FrameExtractionResult(
            landmarks_225=arr,
            has_right_hand=has_rh,
            has_left_hand=has_lh,
            has_pose=has_pose,
            left_elbow_deg=left_elbow_deg,
            right_elbow_deg=right_elbow_deg,
            max_wrist_conf=max_wrist_conf,
            shoulder_width=shoulder_width,
            rest_line_y=rest_line_y,
            hands_in_signing_zone=hands_in_zone,
            pose_wrist_in_zone=pose_wrist_in_zone,
            both_hands_resting=both_hands_resting,
            latency_ms=latency_ms,
        )

    def close(self) -> None:
        if getattr(self, "_landmarker", None) is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None

    def __enter__(self) -> "HolisticExtractor":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def draw_overlay(
    square_bgr: np.ndarray,
    extraction: FrameExtractionResult,
    mirror_display: bool = False,
    state_name: str = "IDLE",
) -> np.ndarray:
    """Vẽ 75 khớp xương lên khung hình vuông và đổi màu viền theo trạng thái ký/nghỉ."""
    canvas = square_bgr.copy()
    h, w = canvas.shape[:2]
    arr = extraction.landmarks_225

    def _to_px(xy: np.ndarray) -> tuple[int, int]:
        return int(round(float(xy[0]) * w)), int(round(float(xy[1]) * h))

    if extraction.has_pose:
        pose = arr[126:225].reshape(33, 3)
        for i1, i2 in POSE_UPPER_CONNECTIONS:
            p1, p2 = pose[i1], pose[i2]
            if np.any(p1 != 0) and np.any(p2 != 0):
                cv2.line(canvas, _to_px(p1), _to_px(p2), (148, 163, 184), 2, cv2.LINE_AA)
        for idx in (11, 12, 13, 14, 15, 16):
            if np.any(pose[idx] != 0):
                cv2.circle(canvas, _to_px(pose[idx]), 4, (56, 189, 248), -1, cv2.LINE_AA)

    hand_specs = [
        (extraction.has_right_hand, arr[0:63].reshape(21, 3), (36, 158, 255), (14, 116, 240)),
        (extraction.has_left_hand, arr[63:126].reshape(21, 3), (74, 222, 128), (22, 163, 74)),
    ]
    for present, hand, line_col, dot_col in hand_specs:
        if not present:
            continue
        for i1, i2 in HAND_CONNECTIONS:
            cv2.line(canvas, _to_px(hand[i1]), _to_px(hand[i2]), line_col, 2, cv2.LINE_AA)
        for j in range(21):
            radius = 5 if j == 0 else 3
            cv2.circle(canvas, _to_px(hand[j]), radius, dot_col, -1, cv2.LINE_AA)

    if state_name == "RECORDING":
        border_col, thick = (34, 197, 94), 4
    elif state_name == "COOLDOWN":
        border_col, thick = (11, 158, 245), 3
    else:
        border_col, thick = (246, 130, 59), 2

    margin = int(min(h, w) * 0.03)
    cv2.rectangle(canvas, (margin, margin), (w - margin, h - margin), border_col, thick)

    if mirror_display:
        canvas = cv2.flip(canvas, 1)
    return canvas

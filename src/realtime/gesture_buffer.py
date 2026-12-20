"""Phát hiện ranh giới cử chỉ (TBL kết hợp vùng ký + chuyển động + dự phòng Pose khi mờ tay)."""

from __future__ import annotations

import time
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np

from .config import RealtimeConfig
from .holistic_extractor import FrameExtractionResult

DetectionMode = Literal["tbl", "sliding", "manual"]


class PredictionStabilizer:
    """Bộ lọc hậu xử lý chống nhảy nhãn cho chế độ cửa sổ trượt."""

    def __init__(self, config: RealtimeConfig) -> None:
        self.config = config
        self._recent_ids: deque[int] = deque(maxlen=max(1, config.voting_window))
        self._last_emitted_id: Optional[int] = None
        self._last_emitted_ts: float = 0.0

    def reset(self) -> None:
        self._recent_ids.clear()
        self._last_emitted_id = None
        self._last_emitted_ts = 0.0

    def update(self, top_ids: list[int], top_probs: list[float]) -> Optional[int]:
        if not top_ids or not top_probs:
            return None
        p1 = float(top_probs[0])
        p2 = float(top_probs[1]) if len(top_probs) > 1 else 0.0
        if p1 < self.config.min_confidence or (p1 - p2) < self.config.min_margin:
            return None

        c1 = int(top_ids[0])
        self._recent_ids.append(c1)
        if len(self._recent_ids) < self._recent_ids.maxlen:
            return None

        most_common_id, count = Counter(self._recent_ids).most_common(1)[0]
        needed = (self._recent_ids.maxlen // 2) + 1
        if count < needed:
            return None

        now = time.perf_counter()
        if (
            self._last_emitted_id == most_common_id
            and (now - self._last_emitted_ts) < self.config.cooldown_sec
        ):
            return None

        self._last_emitted_id = most_common_id
        self._last_emitted_ts = now
        self._recent_ids.clear()
        return most_common_id


@dataclass
class BufferStatus:
    """Trạng thái trực quan phục vụ hiển thị lên Web UI."""

    mode: DetectionMode
    state: str
    buffered_frames: int
    active_hand: bool
    in_signing_zone: bool
    motion_energy: float
    motion_source: str
    min_elbow_deg: float
    progress_ratio: float
    last_event: str = ""


@dataclass
class GestureBuffer:
    """Bộ đệm thu thập chuỗi cử chỉ hỗ trợ 3 chế độ: TBL (có dự phòng cổ tay Pose), Sliding, Manual."""

    config: RealtimeConfig
    mode: DetectionMode = "tbl"
    _state: str = "IDLE"
    _frames: list[np.ndarray] = field(default_factory=list)
    _wrist_y_hist: list[float] = field(default_factory=list)
    _preroll: deque[np.ndarray] = field(init=False)
    _preroll_dts: deque[float] = field(init=False)
    _preroll_wrist_y: deque[float] = field(init=False)
    _start_streak: int = 0
    _active_frames: int = 0
    _idle_streak: int = 0
    _out_of_zone_streak: int = 0
    _cooldown_left: int = 0
    _rec_elapsed_s: float = 0.0
    _idle_elapsed_s: float = 0.0
    _rest_elapsed_s: float = 0.0
    _rest_frames: int = 0
    _drop_elapsed_s: float = 0.0
    _cooldown_elapsed_s: float = 0.0
    _prev_ts_s: Optional[float] = None
    _fifo: deque[np.ndarray] = field(init=False)
    _fifo_hands: deque[bool] = field(init=False)
    _stride_counter: int = 0
    _manual_recording: bool = False
    _prev_arr: Optional[np.ndarray] = None
    _prev_has_rh: bool = False
    _prev_has_lh: bool = False
    _prev_has_pose: bool = False
    _ema_motion: float = 0.0
    _last_raw_motion: float = 0.0
    _last_motion_source: str = "none"
    _last_event: str = "Sẵn sàng"

    def __post_init__(self) -> None:
        self._fifo = deque(maxlen=self.config.target_frames)
        self._fifo_hands = deque(maxlen=self.config.target_frames)
        self._preroll = deque(maxlen=4)
        self._preroll_dts = deque(maxlen=4)
        self._preroll_wrist_y = deque(maxlen=4)

    def set_mode(self, mode: DetectionMode) -> None:
        if mode not in ("tbl", "sliding", "manual"):
            raise ValueError(f"Chế độ không hợp lệ: {mode!r}")
        self.mode = mode
        self.reset()

    def reset(self) -> None:
        self._state = "IDLE"
        self._frames.clear()
        self._wrist_y_hist.clear()
        self._preroll.clear()
        self._preroll_dts.clear()
        self._preroll_wrist_y.clear()
        self._start_streak = 0
        self._active_frames = 0
        self._idle_streak = 0
        self._out_of_zone_streak = 0
        self._cooldown_left = 0
        self._rec_elapsed_s = 0.0
        self._idle_elapsed_s = 0.0
        self._rest_elapsed_s = 0.0
        self._rest_frames = 0
        self._drop_elapsed_s = 0.0
        self._cooldown_elapsed_s = 0.0
        self._prev_ts_s = None
        self._fifo.clear()
        self._fifo_hands.clear()
        self._stride_counter = 0
        self._manual_recording = False
        self._prev_arr = None
        self._prev_has_rh = False
        self._prev_has_lh = False
        self._prev_has_pose = False
        self._ema_motion = 0.0
        self._last_raw_motion = 0.0
        self._last_motion_source = "none"
        self._last_event = "Sẵn sàng"

    @staticmethod
    def _mean_wrist_y(ext: FrameExtractionResult) -> float:
        """Lấy tọa độ Y trung bình của cổ tay đang nhận diện (nhỏ = cao, lớn = thấp)."""
        arr = ext.landmarks_225
        ys: list[float] = []
        if ext.has_right_hand:
            ys.append(float(arr[1]))
        if ext.has_left_hand:
            ys.append(float(arr[64]))
        if not ys and ext.has_pose:
            pose = arr[126:225].reshape(33, 3)
            for idx in (15, 16):
                if np.any(pose[idx] != 0):
                    ys.append(float(pose[idx, 1]))
        return float(sum(ys) / len(ys)) if ys else 0.95

    def _compute_motion_energy(self, ext: FrameExtractionResult, dt: float) -> tuple[float, str]:
        """Đo vận tốc 6 điểm bàn tay chuẩn hóa theo `dt` về quy chiếu 25 FPS; dự phòng Pose (15, 16)."""
        arr = ext.landmarks_225
        disps: list[float] = []
        sw = max(0.08, float(ext.shoulder_width))
        track_idx = (0, 4, 8, 12, 16, 20)
        source = "none"

        if self._prev_arr is not None:
            if ext.has_right_hand and self._prev_has_rh:
                cur_rh = arr[0:63].reshape(21, 3)[track_idx, :2]
                prv_rh = self._prev_arr[0:63].reshape(21, 3)[track_idx, :2]
                max_d = float(np.max(np.linalg.norm(cur_rh - prv_rh, axis=-1)))
                disps.append(min(0.4, max_d / sw))

            if ext.has_left_hand and self._prev_has_lh:
                cur_lh = arr[63:126].reshape(21, 3)[track_idx, :2]
                prv_lh = self._prev_arr[63:126].reshape(21, 3)[track_idx, :2]
                max_d = float(np.max(np.linalg.norm(cur_lh - prv_lh, axis=-1)))
                disps.append(min(0.4, max_d / sw))

            if disps:
                source = "hand"
            elif ext.has_pose and self._prev_has_pose:
                # Dự phòng chống mờ: khi tay vung nhanh bị mất dấu 21 khớp, dùng cổ tay Pose (15, 16)
                pose_cur = arr[126:225].reshape(33, 3)
                pose_prv = self._prev_arr[126:225].reshape(33, 3)
                for p_idx in (15, 16):
                    c_xy = pose_cur[p_idx, :2]
                    p_xy = pose_prv[p_idx, :2]
                    if np.any(c_xy != 0) and np.any(p_xy != 0):
                        disps.append(min(0.4, float(np.linalg.norm(c_xy - p_xy)) / sw))
                if disps:
                    source = "pose_fallback"

        raw_disp = max(disps) if disps else 0.0
        # Chuẩn hóa về quy chiếu 25 FPS (0.04s/khung) để ngưỡng ổn định từ 10-30 FPS
        vel_scale = min(2.5, max(0.4, 0.04 / max(float(dt), 1e-4)))
        raw_motion = min(0.5, raw_disp * vel_scale)
        self._last_raw_motion = float(raw_motion)
        alpha = 0.75 if raw_motion > self._ema_motion else 0.50
        self._ema_motion = alpha * raw_motion + (1.0 - alpha) * self._ema_motion
        self._prev_arr = arr.copy()
        self._prev_has_rh = ext.has_right_hand
        self._prev_has_lh = ext.has_left_hand
        self._prev_has_pose = ext.has_pose
        self._last_motion_source = source
        return float(self._ema_motion), source

    def toggle_manual(self) -> tuple[bool, Optional[np.ndarray]]:
        """Bật/tắt ghi thủ công. Khi dừng ghi nếu đủ khung hình sẽ trả về chuỗi (T, 225)."""
        if self.mode != "manual":
            self.set_mode("manual")

        if not self._manual_recording:
            self._frames.clear()
            self._manual_recording = True
            self._state = "RECORDING"
            self._last_event = "Đang ghi thủ công..."
            return True, None

        self._manual_recording = False
        self._state = "IDLE"
        if len(self._frames) >= 6:
            seq = np.asarray(self._frames, dtype=np.float32)
            self._last_event = f"Đã chốt thủ công ({len(seq)} khung)"
            self._frames.clear()
            return False, seq
        self._last_event = f"Bỏ qua: quá ngắn ({len(self._frames)}/6 khung)"
        self._frames.clear()
        return False, None

    def push(
        self,
        ext: FrameExtractionResult,
        timestamp_s: Optional[float] = None,
    ) -> tuple[Optional[np.ndarray], BufferStatus]:
        """Đưa 1 khung hình vào bộ đệm; trả về chuỗi `(T, 225)` khi chốt xong cử chỉ."""
        if timestamp_s is None or self._prev_ts_s is None:
            dt = 1.0 / 25.0
        else:
            dt = min(0.25, max(0.005, float(timestamp_s) - self._prev_ts_s))
        if timestamp_s is not None:
            self._prev_ts_s = float(timestamp_s)

        min_elbow = min(ext.left_elbow_deg, ext.right_elbow_deg)
        has_hand = ext.has_right_hand or ext.has_left_hand
        in_zone_start = ext.hands_in_signing_zone and has_hand
        motion, motion_src = self._compute_motion_energy(ext, dt)
        wrist_y = self._mean_wrist_y(ext)

        if self.mode == "manual":
            if self._manual_recording:
                self._frames.append(ext.landmarks_225)
                if len(self._frames) >= self.config.tbl_max_frames:
                    seq = np.asarray(self._frames, dtype=np.float32)
                    self._frames.clear()
                    self._manual_recording = False
                    self._state = "IDLE"
                    self._last_event = f"Đã chốt thủ công ({len(seq)} khung)"
                    return seq, BufferStatus(
                        mode=self.mode,
                        state=self._state,
                        buffered_frames=0,
                        active_hand=has_hand,
                        in_signing_zone=in_zone_start or ext.pose_wrist_in_zone,
                        motion_energy=motion,
                        motion_source=motion_src,
                        min_elbow_deg=min_elbow,
                        progress_ratio=1.0,
                        last_event=self._last_event,
                    )
            return None, BufferStatus(
                mode=self.mode,
                state=self._state,
                buffered_frames=len(self._frames),
                active_hand=has_hand,
                in_signing_zone=in_zone_start or ext.pose_wrist_in_zone,
                motion_energy=motion,
                motion_source=motion_src,
                min_elbow_deg=min_elbow,
                progress_ratio=min(1.0, len(self._frames) / max(1, self.config.target_frames)),
                last_event=self._last_event,
            )

        if self.mode == "sliding":
            self._fifo.append(ext.landmarks_225)
            self._fifo_hands.append(has_hand)
            self._stride_counter += 1
            in_zone_any = in_zone_start or ext.pose_wrist_in_zone
            self._state = "MONITORING" if (in_zone_any and motion >= self.config.motion_stop_thresh) else "IDLE"

            emitted: Optional[np.ndarray] = None
            if (
                len(self._fifo) == self.config.target_frames
                and self._stride_counter >= self.config.sliding_stride
            ):
                self._stride_counter = 0
                if sum(1 for h in self._fifo_hands if h) >= 8 and motion >= self.config.motion_stop_thresh * 0.7:
                    emitted = np.asarray(self._fifo, dtype=np.float32)
                    self._state = "PREDICTING"
                    self._last_event = "Suy luận cửa sổ trượt 64 khung"

            return emitted, BufferStatus(
                mode=self.mode,
                state=self._state,
                buffered_frames=len(self._fifo),
                active_hand=has_hand,
                in_signing_zone=in_zone_any,
                motion_energy=motion,
                motion_source=motion_src,
                min_elbow_deg=min_elbow,
                progress_ratio=len(self._fifo) / max(1, self.config.target_frames),
                last_event=self._last_event,
            )

        # Chế độ TBL tự động theo thời gian thực (giây) + tự ngắt khi duỗi tay nghỉ không hành động
        emitted = None
        if self._state == "COOLDOWN":
            self._cooldown_elapsed_s += dt
            self._preroll.append(ext.landmarks_225)
            self._preroll_dts.append(dt)
            self._preroll_wrist_y.append(wrist_y)
            if self._cooldown_elapsed_s >= self.config.tbl_cooldown_sec:
                self._state = "IDLE"
                self._start_streak = 0
                self._cooldown_elapsed_s = 0.0

        elif self._state == "IDLE":
            self._preroll.append(ext.landmarks_225)
            self._preroll_dts.append(dt)
            self._preroll_wrist_y.append(wrist_y)
            can_start = (
                (not ext.both_hands_resting and (has_hand or ext.has_pose))
                or (has_hand and motion >= self.config.motion_start_thresh * 1.5)
            )
            if can_start and motion >= self.config.motion_start_thresh:
                self._start_streak += 1
                req_start = 1 if dt >= 0.070 else self.config.tbl_start_frames
                if self._start_streak >= req_start:
                    self._state = "RECORDING"
                    self._frames = list(self._preroll)
                    self._wrist_y_hist = list(self._preroll_wrist_y)
                    self._rec_elapsed_s = float(sum(self._preroll_dts))
                    self._preroll.clear()
                    self._preroll_dts.clear()
                    self._preroll_wrist_y.clear()
                    self._active_frames = self._start_streak
                    self._start_streak = 0
                    self._idle_streak = 0
                    self._idle_elapsed_s = 0.0
                    self._rest_elapsed_s = 0.0
                    self._rest_frames = 0
                    self._out_of_zone_streak = 0
                    self._drop_elapsed_s = 0.0
            else:
                self._start_streak = 0

        elif self._state == "RECORDING":
            self._frames.append(ext.landmarks_225)
            self._wrist_y_hist.append(wrist_y)
            self._rec_elapsed_s += dt

            is_inactive = self._last_raw_motion < self.config.motion_stop_thresh
            is_straight_rest = ext.both_hands_resting

            if is_straight_rest and is_inactive:
                self._rest_elapsed_s += dt
                self._rest_frames += 1
                self._idle_elapsed_s += dt
                self._idle_streak += 1
            elif not is_inactive:
                self._rest_elapsed_s = 0.0
                self._rest_frames = 0
                self._idle_elapsed_s = 0.0
                self._idle_streak = 0
                if not is_straight_rest:
                    self._active_frames += 1
            else:
                self._rest_elapsed_s = 0.0
                self._rest_frames = 0
                self._idle_elapsed_s += dt
                self._idle_streak += 1

            reach_rest = self._rest_elapsed_s >= self.config.tbl_rest_hold_sec
            reach_end = (
                self._idle_elapsed_s >= self.config.tbl_end_hold_sec
                and self._rec_elapsed_s >= self.config.tbl_min_duration_sec
            )
            reach_max = len(self._frames) >= self.config.tbl_max_frames
            if reach_rest or reach_end or reach_max:
                if reach_rest:
                    valid_len = max(0, len(self._frames) - self._rest_frames)
                    trimmed = 0
                    while valid_len > 4 and trimmed < 3:
                        dy = self._wrist_y_hist[valid_len - 1] - self._wrist_y_hist[valid_len - 2]
                        if dy > 0.012:
                            valid_len -= 1
                            trimmed += 1
                        else:
                            break
                elif reach_end:
                    valid_len = max(0, len(self._frames) - max(0, self._idle_streak - 1))
                else:
                    valid_len = len(self._frames)

                has_enough_duration = self._rec_elapsed_s >= self.config.tbl_min_duration_sec
                if valid_len >= 4 and self._active_frames >= 3 and has_enough_duration:
                    emitted = np.asarray(self._frames[:valid_len], dtype=np.float32)
                    reason = (
                        "duỗi tay nghỉ"
                        if reach_rest
                        else ("đứng yên quá lâu" if reach_end else "đạt trần")
                    )
                    self._last_event = f"Đã chốt cử chỉ ({valid_len} khung · {reason})"
                else:
                    self._last_event = (
                        f"Bỏ qua: quá ngắn ({valid_len}f · {self._rec_elapsed_s:.2f}s)"
                    )
                self._frames.clear()
                self._wrist_y_hist.clear()
                self._active_frames = 0
                self._rec_elapsed_s = 0.0
                self._idle_streak = 0
                self._idle_elapsed_s = 0.0
                self._rest_frames = 0
                self._rest_elapsed_s = 0.0
                self._out_of_zone_streak = 0
                self._drop_elapsed_s = 0.0
                self._start_streak = 0
                self._state = "COOLDOWN"
                self._cooldown_elapsed_s = 0.0

        return emitted, BufferStatus(
            mode=self.mode,
            state=self._state,
            buffered_frames=len(self._frames),
            active_hand=has_hand,
            in_signing_zone=in_zone_start or ext.pose_wrist_in_zone,
            motion_energy=motion,
            motion_source=motion_src,
            min_elbow_deg=min_elbow,
            progress_ratio=min(1.0, len(self._frames) / max(1, self.config.target_frames)),
            last_event=self._last_event,
        )

    def flush(self, min_frames: int = 8) -> Optional[np.ndarray]:
        """Xả nốt chuỗi đang ghi dở khi kết thúc tệp video."""
        if self.mode in ("tbl", "manual") and self._state == "RECORDING" and len(self._frames) >= min_frames:
            seq = np.asarray(self._frames, dtype=np.float32)
            self._last_event = f"Đã chốt cử chỉ ({len(seq)} khung)"
            self._frames.clear()
            self._active_frames = 0
            self._state = "IDLE"
            self._manual_recording = False
            return seq
        return None

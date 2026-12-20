"""Bộ lọc One-Euro vector hóa cho chuỗi landmark MediaPipe 225D theo thời gian thực."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


def _smoothing_factor(dt: float, cutoff: float) -> float:
    """Tính hệ số EMA alpha cho bộ lọc thông thấp bậc 1."""
    r = 2.0 * math.pi * max(float(cutoff), 1e-4) * max(float(dt), 1e-4)
    return r / (r + 1.0)


@dataclass
class _BlockFilterState:
    """Trạng thái lọc của một nhóm landmark (Right Hand, Left Hand hoặc Pose)."""

    x_prev: Optional[np.ndarray] = None
    dx_prev: Optional[np.ndarray] = None

    def reset(self) -> None:
        self.x_prev = None
        self.dx_prev = None

    def apply(
        self,
        x: np.ndarray,
        is_present: bool,
        dt: float,
        min_cutoff: float,
        beta: float,
        d_cutoff: float,
    ) -> np.ndarray:
        if not is_present:
            self.reset()
            return np.zeros_like(x, dtype=np.float32)

        x_f = np.asarray(x, dtype=np.float32)
        if self.x_prev is None or self.dx_prev is None:
            self.x_prev = x_f.copy()
            self.dx_prev = np.zeros_like(x_f, dtype=np.float32)
            return x_f.copy()

        safe_dt = max(float(dt), 1e-4)
        alpha_d = _smoothing_factor(safe_dt, d_cutoff)
        dx = (x_f - self.x_prev) / safe_dt
        dx_hat = alpha_d * dx + (1.0 - alpha_d) * self.dx_prev

        cutoff = max(float(min_cutoff), 0.1) + max(float(beta), 0.0) * np.abs(dx_hat)
        r = 2.0 * math.pi * cutoff * safe_dt
        alpha = r / (r + 1.0)

        x_hat = alpha * x_f + (1.0 - alpha) * self.x_prev
        self.x_prev = x_hat.copy()
        self.dx_prev = dx_hat.copy()
        return x_hat.astype(np.float32)


@dataclass
class OneEuroFilter225D:
    """Lọc One-Euro 3 khối độc lập (RH [0:63], LH [63:126], Pose [126:225]).

    Giữ nguyên mảng toàn 0 cho khối landmark bị mất (zero-frame) để không làm
    trộn tọa độ cũ sang khung hình thiếu bàn tay hoặc cơ thể, đồng thời tự động
    reset trạng thái khi khối xuất hiện lại.
    """

    min_cutoff: float = 1.8
    beta: float = 0.08
    d_cutoff: float = 1.0
    _prev_timestamp_s: Optional[float] = field(default=None, init=False)
    _rh_state: _BlockFilterState = field(default_factory=_BlockFilterState, init=False)
    _lh_state: _BlockFilterState = field(default_factory=_BlockFilterState, init=False)
    _pose_state: _BlockFilterState = field(default_factory=_BlockFilterState, init=False)

    def reset(self) -> None:
        """Xóa toàn bộ trạng thái lọc khi đổi nguồn video hoặc reset luồng."""
        self._prev_timestamp_s = None
        self._rh_state.reset()
        self._lh_state.reset()
        self._pose_state.reset()

    def filter(
        self,
        landmarks_225: np.ndarray,
        has_right_hand: bool,
        has_left_hand: bool,
        has_pose: bool,
        timestamp_s: Optional[float] = None,
    ) -> np.ndarray:
        """Lọc vector 225D theo timestamp thực tế `timestamp_s` (giây)."""
        arr = np.asarray(landmarks_225, dtype=np.float32)
        if arr.shape != (225,):
            arr = arr.reshape(225).astype(np.float32)

        if timestamp_s is None or self._prev_timestamp_s is None:
            dt = 1.0 / 25.0
        else:
            dt = min(0.25, max(0.005, float(timestamp_s) - self._prev_timestamp_s))
        if timestamp_s is not None:
            self._prev_timestamp_s = float(timestamp_s)

        out = np.zeros(225, dtype=np.float32)
        out[0:63] = self._rh_state.apply(
            arr[0:63], has_right_hand, dt, self.min_cutoff, self.beta, self.d_cutoff
        )
        out[63:126] = self._lh_state.apply(
            arr[63:126], has_left_hand, dt, self.min_cutoff, self.beta, self.d_cutoff
        )
        out[126:225] = self._pose_state.apply(
            arr[126:225], has_pose, dt, self.min_cutoff, self.beta, self.d_cutoff
        )
        return out

"""Cấu hình trung tâm cho hệ thống nhận diện VSL400 thời gian thực (Giai đoạn 07).

Sử dụng duy nhất đặc trưng `348D` sạch (bỏ đầu mắt/tai/mũi và thân dưới hông, giữ miệng–vai–tay–hông),
kèm hiệu chuẩn nhiệt độ (Temperature Scaling), lọc từ chối OOD và tối ưu chống mờ ảnh
khi vung tay nhanh (MJPG 30 FPS, MediaPipe 416x416, ngưỡng bám tay 0.35, dự phòng cổ tay Pose).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal


def get_project_root() -> Path:
    """Tự động định vị thư mục gốc của dự án VSL-Recognition-System."""
    cur = Path(__file__).resolve()
    for parent in (cur.parent, *cur.parents):
        if (parent / "data" / "processed").exists() and (parent / "experiments").exists():
            return parent
    cwd = Path.cwd().resolve()
    if (cwd / "data" / "processed").exists():
        return cwd
    return cur.parent.parent.parent


@dataclass
class RealtimeConfig:
    """Cấu hình toàn cục cho trích xuất MediaPipe, phát hiện cử chỉ và suy luận."""

    project_root: Path | None = None
    feature_mode: Literal["348D"] = "348D"
    live_model_mode: Literal["both", "single", "tristream"] = "single"
    lock_model_mode: bool = False
    target_frames: int = 64

    # Cấu hình webcam & khung hình góc rộng chống mờ
    camera_width: int = 1280
    camera_height: int = 720
    camera_fps: int = 30
    camera_use_mjpg: bool = True
    mediapipe_input_size: int = 416
    framing_mode: Literal["letterbox", "crop"] = "letterbox"

    # Cấu hình MediaPipe Holistic Landmarker (Tasks Vision API)
    min_face_detection_confidence: float = 0.5
    min_face_landmarks_confidence: float = 0.5
    min_pose_detection_confidence: float = 0.5
    min_pose_landmarks_confidence: float = 0.5
    min_hand_landmarks_confidence: float = 0.35

    # Cấu hình phát hiện ranh giới cử chỉ TBL theo thời gian thực (giây) + duỗi tay nghỉ
    tbl_elbow_angle_deg: float = 150.0
    tbl_wrist_conf: float = 0.60
    tbl_wrist_margin_ratio: float = 0.95
    motion_start_thresh: float = 0.035
    motion_stop_ratio: float = 0.40
    motion_stop_thresh: float = 0.014
    tbl_start_frames: int = 2
    tbl_min_frames: int = 6
    tbl_max_frames: int = 85
    tbl_end_patience: int = 4
    tbl_drop_patience: int = 2
    tbl_cooldown_frames: int = 6
    tbl_min_duration_sec: float = 0.25
    tbl_rest_hold_sec: float = 0.35
    tbl_end_hold_sec: float = 1.00
    tbl_drop_finish_sec: float = 0.06
    tbl_cooldown_sec: float = 0.25

    # Bộ lọc làm mượt landmark cho webcam yếu / nhiễu
    enable_one_euro: bool = True
    one_euro_min_cutoff: float = 1.8
    one_euro_beta: float = 0.08

    # Cấu hình cửa sổ trượt FIFO, hiệu chuẩn xác suất và lọc từ chối OOD
    sliding_stride: int = 10
    enable_ood_filter: bool = True
    temperature: float = 1.0
    min_confidence: float = 0.50
    min_margin: float = 0.15
    ood_max_entropy: float = 0.50
    voting_window: int = 3
    cooldown_sec: float = 1.5

    # Cấu hình Web cục bộ
    host: str = "127.0.0.1"
    port: int = 8765

    def __post_init__(self) -> None:
        if self.project_root is None:
            self.project_root = get_project_root()
        else:
            self.project_root = Path(self.project_root).resolve()
        self.motion_stop_thresh = round(self.motion_start_thresh * self.motion_stop_ratio, 4)

    def reset_tunable_defaults(self) -> None:
        """Khôi phục các trọng số/ngưỡng tinh chỉnh về giá trị mặc định chuẩn."""
        self.framing_mode = "letterbox"
        self.min_hand_landmarks_confidence = 0.35
        self.tbl_elbow_angle_deg = 150.0
        self.tbl_wrist_margin_ratio = 0.95
        self.motion_start_thresh = 0.035
        self.motion_stop_ratio = 0.40
        self.motion_stop_thresh = round(self.motion_start_thresh * self.motion_stop_ratio, 4)
        self.tbl_min_frames = 6
        self.tbl_end_patience = 4
        self.tbl_min_duration_sec = 0.25
        self.tbl_rest_hold_sec = 0.35
        self.tbl_end_hold_sec = 1.00
        self.tbl_drop_finish_sec = 0.06
        self.tbl_cooldown_sec = 0.25
        self.enable_one_euro = True
        self.enable_ood_filter = True
        self.temperature = 1.0
        self.min_confidence = 0.50
        self.min_margin = 0.15
        self.ood_max_entropy = 0.50

    @property
    def feature_dim(self) -> int:
        return 348

    @property
    def holistic_task_path(self) -> Path:
        return self.project_root / "models" / "holistic_landmarker.task"

    @property
    def single_view_checkpoint(self) -> Path:
        return (
            self.project_root
            / "experiments"
            / "exp_348d_clean"
            / "checkpoints"
            / "vsl400_exp2_2_348d_best_seed42.keras"
        )

    @property
    def tri_stream_checkpoint(self) -> Path:
        return (
            self.project_root
            / "experiments"
            / "exp_348d_clean"
            / "checkpoints"
            / "vsl400_exp3_1_348d_best_seed2026.keras"
        )

    @property
    def id_to_gloss_path(self) -> Path:
        return self.project_root / "data" / "processed" / "id_to_gloss.json"

    @property
    def test_front_csv(self) -> Path:
        return self.project_root / "data" / "processed" / "splits" / "test_front.csv"

    @property
    def test_all_csv(self) -> Path:
        return self.project_root / "data" / "processed" / "splits" / "test_all.csv"

    @property
    def raw_root(self) -> Path:
        return self.project_root / "data" / "raw"

    @property
    def reports_dir(self) -> Path:
        return self.project_root / "reports"

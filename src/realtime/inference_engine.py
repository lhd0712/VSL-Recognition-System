"""Động cơ suy luận Keras/TensorFlow tối ưu hóa (@tf.function) cho VSL400 (Đơn góc & Đa góc Tri-Stream)."""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import keras
import numpy as np
import tensorflow as tf
from keras import layers, ops

from .config import RealtimeConfig
from .preprocess import preprocess_sequence

# Bật memory growth để tránh chiếm hết 4GB VRAM trên GTX 1650 ngay khi khởi động
for _gpu in tf.config.list_physical_devices("GPU"):
    try:
        tf.config.experimental.set_memory_growth(_gpu, True)
    except RuntimeError:
        pass


@keras.saving.register_keras_serializable(package="VSLAttention")
class TemporalMLPAttention(layers.Layer):
    """Cơ chế chú ý cộng tính theo trục thời gian (Bahdanau-style)."""

    def __init__(self, units: int = 128, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.units = units

    def build(self, input_shape: Any) -> None:
        hidden_dim = input_shape[-1]
        self.W = self.add_weight(
            name="attention_weight",
            shape=(hidden_dim, self.units),
            initializer="glorot_uniform",
            trainable=True,
        )
        self.b = self.add_weight(
            name="attention_bias",
            shape=(self.units,),
            initializer="zeros",
            trainable=True,
        )
        self.u = self.add_weight(
            name="attention_context_vector",
            shape=(self.units, 1),
            initializer="glorot_uniform",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs: Any, mask: Any = None) -> Any:
        u_t = ops.tanh(ops.matmul(inputs, self.W) + self.b)
        score = ops.matmul(u_t, self.u)
        alpha = ops.softmax(score, axis=1)
        return ops.sum(inputs * alpha, axis=1)

    def get_config(self) -> dict[str, Any]:
        cfg = super().get_config()
        cfg.update({"units": self.units})
        return cfg


@keras.saving.register_keras_serializable(package="VSLFusion")
class GatedViewFusion(layers.Layer):
    """Cơ chế gộp thích nghi có cổng giữa 3 luồng Front, Left, Right."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def build(self, input_shape: Any) -> None:
        self.gate_dense = layers.Dense(1, activation=None, name="gate_scorer")
        super().build(input_shape)

    def call(self, inputs: Any) -> Any:
        c_front, c_left, c_right = inputs
        stacked = ops.stack([c_front, c_left, c_right], axis=1)
        scores = self.gate_dense(stacked)
        weights = ops.softmax(scores, axis=1)
        weighted_ctx = ops.sum(stacked * weights, axis=1)
        concat_ctx = ops.concatenate([c_front, c_left, c_right], axis=-1)
        return ops.concatenate([concat_ctx, weighted_ctx], axis=-1)


def calibrate_and_score_ood(
    raw_probs: np.ndarray,
    temperature: float = 1.0,
    min_confidence: float = 0.50,
    min_margin: float = 0.15,
    ood_max_entropy: float = 0.50,
    enable_ood_filter: bool = True,
) -> dict[str, Any]:
    """Hiệu chuẩn xác suất softmax bằng nhiệt độ (Temperature Scaling) và chấm điểm OOD."""
    p_raw = np.clip(np.asarray(raw_probs, dtype=np.float64), 1e-12, 1.0)
    t = max(0.25, min(5.0, float(temperature)))
    if abs(t - 1.0) > 1e-4:
        log_p = np.log(p_raw) / t
        log_p -= np.max(log_p)
        exp_v = np.exp(log_p)
        probs = exp_v / np.sum(exp_v)
    else:
        probs = p_raw / np.sum(p_raw)

    sorted_desc = np.sort(probs)[::-1]
    top1_prob = float(sorted_desc[0])
    top2_prob = float(sorted_desc[1]) if len(probs) > 1 else 0.0
    margin = float(top1_prob - top2_prob)
    norm_entropy = float(
        -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))) / np.log(max(2, len(probs)))
    )

    reasons: list[str] = []
    if top1_prob < min_confidence:
        reasons.append(f"tin cậy {top1_prob * 100:.1f}% < {min_confidence * 100:.0f}%")
    if margin < min_margin:
        reasons.append(f"chênh Top1-Top2 {margin * 100:.1f}% < {min_margin * 100:.0f}%")
    if norm_entropy > ood_max_entropy:
        reasons.append(f"entropy {norm_entropy:.2f} > {ood_max_entropy:.2f}")

    is_ood = bool(enable_ood_filter and len(reasons) > 0)
    ood_reason = "; ".join(reasons) if is_ood else ""
    return {
        "probs": probs.astype(np.float32),
        "margin": margin,
        "norm_entropy": norm_entropy,
        "temperature": t,
        "is_ood": is_ood,
        "ood_reason": ood_reason,
    }


@dataclass
class PredictionResult:
    """Kết quả suy luận chuẩn hóa để trả về cho Web UI và benchmark."""

    top_ids: list[int]
    top_glosses: list[str]
    top_probs: list[float]
    preprocess_ms: float
    infer_ms: float
    gate_weights: Optional[dict[str, float]] = None
    margin: float = 0.0
    norm_entropy: float = 0.0
    temperature: float = 1.0
    is_ood: bool = False
    ood_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "top_k": [
                {"id": i, "gloss": g, "prob": round(float(p), 4)}
                for i, g, p in zip(self.top_ids, self.top_glosses, self.top_probs)
            ],
            "top1_id": self.top_ids[0] if self.top_ids else -1,
            "top1_gloss": self.top_glosses[0] if self.top_glosses else "",
            "top1_prob": round(float(self.top_probs[0]), 4) if self.top_probs else 0.0,
            "preprocess_ms": round(self.preprocess_ms, 2),
            "infer_ms": round(self.infer_ms, 2),
            "gate_weights": self.gate_weights,
            "margin": round(float(self.margin), 4),
            "norm_entropy": round(float(self.norm_entropy), 4),
            "temperature": round(float(self.temperature), 2),
            "is_ood": bool(self.is_ood),
            "ood_reason": self.ood_reason,
        }


class VSLInferenceEngine:
    """Nạp mô hình Keras đơn góc / đa góc, biên dịch `@tf.function` và dự đoán tốc độ cao."""

    def __init__(self, config: Optional[RealtimeConfig] = None, load_single_on_init: bool = True) -> None:
        self.config = config or RealtimeConfig()
        self._lock = threading.RLock()
        with self.config.id_to_gloss_path.open("r", encoding="utf-8") as f:
            raw_map = json.load(f)
        self.id_to_gloss: dict[int, str] = {int(k): str(v) for k, v in raw_map.items()}

        self._single_model: Optional[keras.Model] = None
        self._single_fn: Any = None
        self._tri_model: Optional[keras.Model] = None
        self._tri_gamma_model: Optional[keras.Model] = None
        self._tri_fn: Any = None

        if load_single_on_init:
            self.ensure_single_loaded()

    @property
    def device_summary(self) -> str:
        gpus = tf.config.list_physical_devices("GPU")
        return f"GPU ({len(gpus)}: {gpus[0].name})" if gpus else "CPU"

    @property
    def single_loaded(self) -> bool:
        return self._single_model is not None

    @property
    def tri_loaded(self) -> bool:
        return self._tri_model is not None

    def ensure_single_loaded(self) -> None:
        with self._lock:
            if self._single_model is not None:
                return
            ckpt = self.config.single_view_checkpoint
            if not ckpt.exists():
                raise FileNotFoundError(f"Không tìm thấy checkpoint đơn góc: {ckpt}")
            custom = {"TemporalMLPAttention": TemporalMLPAttention}
            model = keras.models.load_model(ckpt, custom_objects=custom, compile=False)

            @tf.function(
                input_signature=[
                    tf.TensorSpec(
                        shape=(1, self.config.target_frames, self.config.feature_dim),
                        dtype=tf.float32,
                    )
                ]
            )
            def _run_single(x: tf.Tensor) -> tf.Tensor:
                return model(x, training=False)

            # Làm ấm đồ thị TF để loại bỏ độ trễ biên dịch ở lần suy luận đầu tiên
            dummy = tf.zeros((1, self.config.target_frames, self.config.feature_dim), dtype=tf.float32)
            for _ in range(3):
                _ = _run_single(dummy)

            self._single_model = model
            self._single_fn = _run_single

    def ensure_tri_loaded(self) -> None:
        with self._lock:
            if self._tri_model is not None:
                return
            ckpt = self.config.tri_stream_checkpoint
            if not ckpt.exists():
                raise FileNotFoundError(f"Không tìm thấy checkpoint đa góc: {ckpt}")
            custom = {
                "TemporalMLPAttention": TemporalMLPAttention,
                "GatedViewFusion": GatedViewFusion,
            }
            model = keras.models.load_model(ckpt, custom_objects=custom, compile=False)

            gated_layer = model.get_layer("gated_view_fusion")
            c_front, c_left, c_right = gated_layer.input
            stacked = ops.stack([c_front, c_left, c_right], axis=1)
            gamma_tensor = ops.squeeze(ops.softmax(gated_layer.gate_dense(stacked), axis=1), axis=-1)
            tri_with_gamma = keras.Model(
                inputs=model.inputs,
                outputs=[model.output, gamma_tensor],
                name="VSL400_TriStream_WithGamma",
            )

            spec = tf.TensorSpec(
                shape=(1, self.config.target_frames, self.config.feature_dim),
                dtype=tf.float32,
            )

            @tf.function(input_signature=[spec, spec, spec])
            def _run_tri(xf: tf.Tensor, xl: tf.Tensor, xr: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
                return tri_with_gamma([xf, xl, xr], training=False)

            dummy = tf.zeros((1, self.config.target_frames, self.config.feature_dim), dtype=tf.float32)
            for _ in range(2):
                _ = _run_tri(dummy, dummy, dummy)

            self._tri_model = model
            self._tri_gamma_model = tri_with_gamma
            self._tri_fn = _run_tri

    def _decode_probs(
        self,
        probs: np.ndarray,
        top_k: int,
        preprocess_ms: float,
        infer_ms: float,
        gate_weights: Optional[dict[str, float]] = None,
    ) -> PredictionResult:
        cal = calibrate_and_score_ood(
            probs,
            temperature=self.config.temperature,
            min_confidence=self.config.min_confidence,
            min_margin=self.config.min_margin,
            ood_max_entropy=self.config.ood_max_entropy,
            enable_ood_filter=self.config.enable_ood_filter,
        )
        cal_probs = cal["probs"]
        idx = np.argsort(cal_probs)[::-1][:top_k]
        top_ids = [int(i) for i in idx]
        top_glosses = [self.id_to_gloss.get(i, f"#{i}") for i in top_ids]
        top_probs = [float(cal_probs[i]) for i in top_ids]
        return PredictionResult(
            top_ids=top_ids,
            top_glosses=top_glosses,
            top_probs=top_probs,
            preprocess_ms=preprocess_ms,
            infer_ms=infer_ms,
            gate_weights=gate_weights,
            margin=cal["margin"],
            norm_entropy=cal["norm_entropy"],
            temperature=cal["temperature"],
            is_ood=cal["is_ood"],
            ood_reason=cal["ood_reason"],
        )

    def predict_single_from_tensor(self, feat_tensor: np.ndarray, top_k: int = 5) -> PredictionResult:
        """Suy luận trực tiếp từ tensor đã chuẩn hóa `(64, D)`."""
        batch = np.expand_dims(feat_tensor.astype(np.float32, copy=False), axis=0)
        with self._lock:
            self.ensure_single_loaded()
            t0 = time.perf_counter()
            probs_tf = self._single_fn(tf.convert_to_tensor(batch))
            probs = probs_tf.numpy()[0]
            infer_ms = (time.perf_counter() - t0) * 1000.0
            return self._decode_probs(probs, top_k=top_k, preprocess_ms=0.0, infer_ms=infer_ms)

    def predict_single(self, raw_seq_225: np.ndarray, top_k: int = 5) -> PredictionResult:
        """Tiền xử lý chuỗi `(T, 225)` rồi suy luận bằng mô hình đơn góc chính diện."""
        with self._lock:
            self.ensure_single_loaded()
            t_pre0 = time.perf_counter()
            feat = preprocess_sequence(
                raw_seq_225,
                target_frames=self.config.target_frames,
                feature_mode="348D",
            )
            preprocess_ms = (time.perf_counter() - t_pre0) * 1000.0

            batch = np.expand_dims(feat, axis=0)
            t_inf0 = time.perf_counter()
            probs_tf = self._single_fn(tf.convert_to_tensor(batch))
            probs = probs_tf.numpy()[0]
            infer_ms = (time.perf_counter() - t_inf0) * 1000.0
            return self._decode_probs(probs, top_k=top_k, preprocess_ms=preprocess_ms, infer_ms=infer_ms)

    def predict_tristream(
        self,
        raw_front_225: np.ndarray,
        raw_left_225: np.ndarray,
        raw_right_225: np.ndarray,
        top_k: int = 5,
    ) -> PredictionResult:
        """Tiền xử lý bộ ba chuỗi 225D và suy luận bằng Tri-Stream Gated View Fusion."""
        with self._lock:
            self.ensure_tri_loaded()
            t_pre0 = time.perf_counter()
            ff = preprocess_sequence(raw_front_225, self.config.target_frames, "348D")
            fl = preprocess_sequence(raw_left_225, self.config.target_frames, "348D")
            fr = preprocess_sequence(raw_right_225, self.config.target_frames, "348D")
            preprocess_ms = (time.perf_counter() - t_pre0) * 1000.0

            bf = np.expand_dims(ff, axis=0)
            bl = np.expand_dims(fl, axis=0)
            br = np.expand_dims(fr, axis=0)
            t_inf0 = time.perf_counter()
            probs_tf, gamma_tf = self._tri_fn(
                tf.convert_to_tensor(bf),
                tf.convert_to_tensor(bl),
                tf.convert_to_tensor(br),
            )
            probs = probs_tf.numpy()[0]
            gamma = gamma_tf.numpy()[0]
            infer_ms = (time.perf_counter() - t_inf0) * 1000.0
            gate_dict = {
                "front": round(float(gamma[0]), 4),
                "left": round(float(gamma[1]), 4),
                "right": round(float(gamma[2]), 4),
            }
            return self._decode_probs(
                probs,
                top_k=top_k,
                preprocess_ms=preprocess_ms,
                infer_ms=infer_ms,
                gate_weights=gate_dict,
            )

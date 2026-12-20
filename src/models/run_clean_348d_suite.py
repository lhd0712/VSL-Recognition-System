"""Huấn luyện tuần tự và đánh giá sạch toàn bộ 8 thực nghiệm VSL400 trên đặc trưng 348D.

Đặc điểm chuẩn hóa phương pháp luận:
1. Đặc trưng 348D: giữ 21 tay phải + 21 tay trái + 16 khớp Pose[9..24] (miệng, vai-khuỷu-cổ tay,
   tam giác tay Pose, hông) -> 174D tĩnh + 174D sai phân vận tốc = 348D.
2. Chạy tuần tự từ đầu đủ 8 mô hình: Exp 1.1 -> 1.2 -> 1.3 -> 2.1 -> lọc 25 từ khó trên Validation ->
   Exp 2.2 (3 seeds: 42, 123, 2026) -> Exp 3.0 -> Exp 3.1 (3 seeds: 42, 123, 2026) -> Exp 3.2.
3. Không rò rỉ gián tiếp từ tập Test: 25 lớp khó (Class Weight 1.8x) lọc hoàn toàn trên 3.520 mẫu Validation.
4. Bổ sung Macro-F1 400 lớp, phân rã theo người ký Test (008, 016, 024), và tổng hợp Mean +/- Std qua 3 seeds.
5. Mọi đầu ra lưu tách biệt vào `experiments/exp_348d_clean/` (không ghi đè bản 450D).
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Optional

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras
import numpy as np
import pandas as pd
import tensorflow as tf
from keras import layers, ops

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / "data" / "processed" / "cache_348d"
SPLITS_DIR = PROJECT_ROOT / "data" / "processed" / "splits"
ID_TO_GLOSS_PATH = PROJECT_ROOT / "data" / "processed" / "id_to_gloss.json"

EXP_DIR = PROJECT_ROOT / "experiments" / "exp_348d_clean"
CKPT_DIR = EXP_DIR / "checkpoints"
LOG_DIR = EXP_DIR / "logs"
RES_DIR = EXP_DIR / "results"

TARGET_FRAMES = 64
STATIC_DIM = 174
NUM_JOINTS = 58
FEATURE_DIM = 348
NUM_CLASSES = 400
BATCH_SIZE = 64
SEEDS_MULTI = (42, 123, 2026)


def set_all_seeds(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    keras.utils.set_random_seed(seed)


# ---------------------------------------------------------------------------
# Custom Layers (giữ nguyên chữ ký & package như các notebook gốc)
# ---------------------------------------------------------------------------
@keras.saving.register_keras_serializable(package="VSLAttention")
class TemporalMLPAttention(layers.Layer):
    def __init__(self, units: int = 128, **kwargs):
        super().__init__(**kwargs)
        self.units = units

    def build(self, input_shape):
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

    def call(self, inputs, mask=None):
        u_t = ops.tanh(ops.matmul(inputs, self.W) + self.b)
        score = ops.matmul(u_t, self.u)
        alpha = ops.softmax(score, axis=1)
        return ops.sum(inputs * alpha, axis=1)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"units": self.units})
        return cfg


@keras.saving.register_keras_serializable(package="VSLFusion")
class GatedViewFusion(layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def build(self, input_shape):
        self.gate_dense = layers.Dense(1, activation=None, name="gate_scorer")
        super().build(input_shape)

    def call(self, inputs):
        c_front, c_left, c_right = inputs
        stacked = ops.stack([c_front, c_left, c_right], axis=1)
        scores = self.gate_dense(stacked)
        weights = ops.softmax(scores, axis=1)
        weighted_ctx = ops.sum(stacked * weights, axis=1)
        concat_ctx = ops.concatenate([c_front, c_left, c_right], axis=-1)
        return ops.concatenate([concat_ctx, weighted_ctx], axis=-1)


# ---------------------------------------------------------------------------
# Callbacks & Tăng cường dữ liệu 348D
# ---------------------------------------------------------------------------
class MemoryCleanupCallback(keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        gc.collect()


class CosineDecayWithWarmupCallback(keras.callbacks.Callback):
    def __init__(self, base_lr=1e-3, min_lr=1e-6, warmup_epochs=5, total_epochs=100, verbose=1):
        super().__init__()
        self.base_lr = base_lr
        self.min_lr = min_lr
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.verbose = verbose

    def on_epoch_begin(self, epoch, logs=None):
        if epoch < self.warmup_epochs:
            lr = self.base_lr * float(epoch + 1) / float(max(1, self.warmup_epochs))
        else:
            progress = float(epoch - self.warmup_epochs) / float(max(1, self.total_epochs - self.warmup_epochs))
            cosine_factor = 0.5 * (1.0 + np.cos(np.pi * progress))
            lr = self.min_lr + (self.base_lr - self.min_lr) * cosine_factor
        self.model.optimizer.learning_rate.assign(lr)
        if self.verbose and (epoch < self.warmup_epochs or (epoch + 1) % 10 == 0 or epoch >= self.total_epochs - 15):
            print(f"  [CosineWarmup] Epoch {epoch+1:3d}/{self.total_epochs}: Learning Rate = {lr:.6f}", flush=True)


class SWACallback(keras.callbacks.Callback):
    def __init__(self, start_epoch: int, swa_checkpoint_path: Path):
        super().__init__()
        self.start_epoch = start_epoch
        self.swa_weights: Optional[list[np.ndarray]] = None
        self.swa_count = 0
        self.swa_checkpoint_path = swa_checkpoint_path

    def on_epoch_end(self, epoch, logs=None):
        if epoch >= self.start_epoch:
            cur = self.model.get_weights()
            if self.swa_weights is None:
                self.swa_weights = [w.copy() for w in cur]
                self.swa_count = 1
            else:
                for i in range(len(self.swa_weights)):
                    self.swa_weights[i] = (self.swa_weights[i] * self.swa_count + cur[i]) / (self.swa_count + 1)
                self.swa_count += 1
            print(f"  [SWA] Đã tích lũy {self.swa_count} checkpoints (Epoch {epoch+1})", flush=True)

    def on_train_end(self, logs=None):
        if self.swa_weights is not None:
            swa_model = keras.models.clone_model(self.model)
            swa_model.set_weights(self.swa_weights)
            swa_model.compile(
                optimizer=keras.optimizers.AdamW(learning_rate=1e-4, weight_decay=1e-4),
                loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.08),
                metrics=[
                    keras.metrics.CategoricalAccuracy(name="top_1_acc"),
                    keras.metrics.TopKCategoricalAccuracy(k=5, name="top_5_acc"),
                ],
            )
            swa_model.save(self.swa_checkpoint_path)


class SWAWeightCollector(keras.callbacks.Callback):
    def __init__(self, start_epoch: int):
        super().__init__()
        self.start_epoch = start_epoch
        self.snapshots: list[list[np.ndarray]] = []

    def on_epoch_end(self, epoch, logs=None):
        if epoch >= self.start_epoch:
            self.snapshots.append([w.copy() for w in self.model.get_weights()])


@tf.function
def augment_batch_tf_348d(x_batch, y_batch):
    """Tăng cường dữ liệu đơn góc cho 348D (58 khớp): Scaling [0.95, 1.05], Rotation +/-6 deg, Jitter 0.003."""
    B = tf.shape(x_batch)[0]
    coords = tf.reshape(x_batch[:, :, :STATIC_DIM], (B, TARGET_FRAMES, NUM_JOINTS, 3))

    scales = tf.random.uniform((B, 1, 1, 1), 0.95, 1.05, dtype=tf.float32)
    coords = coords * scales

    angles = tf.random.uniform((B,), -3.14159265 / 30.0, 3.14159265 / 30.0, dtype=tf.float32)
    cos_a = tf.reshape(tf.cos(angles), (B, 1, 1))
    sin_a = tf.reshape(tf.sin(angles), (B, 1, 1))
    x, y, z = coords[:, :, :, 0], coords[:, :, :, 1], coords[:, :, :, 2]
    x_rot = x * cos_a - y * sin_a
    y_rot = x * sin_a + y * cos_a
    coords_rot = tf.stack([x_rot, y_rot, z], axis=-1)

    noise = tf.random.normal(tf.shape(coords_rot), mean=0.0, stddev=0.003, dtype=tf.float32)
    coords_rot = coords_rot + noise
    coords_flat = tf.reshape(coords_rot, (B, TARGET_FRAMES, STATIC_DIM))

    v0 = tf.zeros_like(coords_flat[:, :1, :])
    v_rest = coords_flat[:, 1:, :] - coords_flat[:, :-1, :]
    vel = tf.concat([v0, v_rest], axis=1)
    return tf.concat([coords_flat, vel], axis=-1), y_batch


def augment_view_batch_np_348d(batch_x: np.ndarray, scales, cos_a, sin_a, rng: np.random.Generator, jitter_std=0.003):
    B = batch_x.shape[0]
    coords = batch_x[:, :, :STATIC_DIM].reshape(B, TARGET_FRAMES, NUM_JOINTS, 3)
    coords = coords * scales
    x = coords[:, :, :, 0]
    y = coords[:, :, :, 1]
    z = coords[:, :, :, 2]
    x_rot = x * cos_a - y * sin_a
    y_rot = x * sin_a + y * cos_a
    coords_rot = np.stack([x_rot, y_rot, z], axis=-1)
    coords_rot += rng.normal(0.0, jitter_std, coords_rot.shape).astype(np.float32)
    coords_flat = coords_rot.reshape(B, TARGET_FRAMES, STATIC_DIM)
    vel = np.zeros_like(coords_flat, dtype=np.float32)
    vel[:, 1:, :] = coords_flat[:, 1:, :] - coords_flat[:, :-1, :]
    return np.concatenate([coords_flat, vel], axis=-1)


class TriStreamDataset(keras.utils.PyDataset):
    def __init__(
        self,
        X_f,
        X_l,
        X_r,
        y,
        batch_size: int = 64,
        shuffle: bool = True,
        augment_mode: str = "none",  # none | noise_003 | noise_005 | cross_geom
        seed: int = 42,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.X_f, self.X_l, self.X_r, self.y = X_f, X_l, X_r, y
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.augment_mode = augment_mode
        self.rng = np.random.default_rng(seed)
        self.num_samples = len(self.y)
        self.indices = np.arange(self.num_samples)
        if self.shuffle:
            self.rng.shuffle(self.indices)

    def __len__(self):
        return int(np.ceil(self.num_samples / self.batch_size))

    def on_epoch_end(self):
        if self.shuffle:
            self.rng.shuffle(self.indices)

    def __getitem__(self, idx):
        batch_idx = self.indices[idx * self.batch_size : (idx + 1) * self.batch_size]
        bf = np.array(self.X_f[batch_idx], dtype=np.float32)
        bl = np.array(self.X_l[batch_idx], dtype=np.float32)
        br = np.array(self.X_r[batch_idx], dtype=np.float32)
        by = np.array(self.y[batch_idx], dtype=np.int32)

        if self.augment_mode in ("noise_003", "noise_005"):
            std = 0.005 if self.augment_mode == "noise_005" else 0.003
            bf += self.rng.normal(0.0, std, bf.shape).astype(np.float32)
            bl += self.rng.normal(0.0, std, bl.shape).astype(np.float32)
            br += self.rng.normal(0.0, std, br.shape).astype(np.float32)
        elif self.augment_mode == "cross_geom":
            B = bf.shape[0]
            scales = self.rng.uniform(0.95, 1.05, size=(B, 1, 1, 1)).astype(np.float32)
            angles = self.rng.uniform(-np.pi / 36.0, np.pi / 36.0, size=(B, 1, 1)).astype(np.float32)
            cos_a, sin_a = np.cos(angles), np.sin(angles)
            bf = augment_view_batch_np_348d(bf, scales, cos_a, sin_a, self.rng)
            bl = augment_view_batch_np_348d(bl, scales, cos_a, sin_a, self.rng)
            br = augment_view_batch_np_348d(br, scales, cos_a, sin_a, self.rng)

        y_cat = keras.utils.to_categorical(by, num_classes=NUM_CLASSES).astype(np.float32)
        return (bf, bl, br), y_cat


# ---------------------------------------------------------------------------
# Kiến trúc 5 mô hình đơn góc (input_shape=(64, 348))
# ---------------------------------------------------------------------------
def build_exp1_1_baseline() -> keras.Model:
    inputs = layers.Input(shape=(TARGET_FRAMES, FEATURE_DIM), name="input_landmarks_velocity")
    x = layers.Conv1D(64, kernel_size=3, padding="same", activation="gelu", name="baseline_conv1d")(inputs)
    x = layers.LayerNormalization(name="baseline_ln")(x)
    x = layers.Dropout(0.2, name="baseline_dropout1")(x)
    x = layers.Bidirectional(layers.GRU(128, return_sequences=False, dropout=0.2), name="baseline_bigru")(x)
    x = layers.LayerNormalization(name="gru_ln")(x)
    x = layers.Dropout(0.2, name="baseline_dropout2")(x)
    x = layers.Dense(256, activation="gelu", name="baseline_dense")(x)
    x = layers.Dropout(0.2, name="dense_dropout")(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="gloss_predictions")(x)
    return keras.Model(inputs=inputs, outputs=outputs, name="vsl400_exp1_1_baseline_348d")


def _inception_backbone_prefix(inputs):
    x = layers.Dense(256, activation="gelu", name="proj_dense")(inputs)
    x = layers.LayerNormalization(name="proj_ln")(x)
    x = layers.Dropout(0.2, name="proj_dropout")(x)

    b1 = layers.Conv1D(96, kernel_size=1, padding="same", activation="gelu", name="inc_b1")(x)
    b2 = layers.Conv1D(96, kernel_size=3, padding="same", activation="gelu", name="inc_b2")(x)
    b3 = layers.Conv1D(64, kernel_size=5, padding="same", activation="gelu", name="inc_b3")(x)
    concat = layers.Concatenate(name="inc_concat")([b1, b2, b3])
    concat = layers.LayerNormalization(name="inc_ln")(concat)
    x = layers.Add(name="inc_residual_add")([x, concat])
    x = layers.Dropout(0.2, name="inc_dropout")(x)
    return x


def build_exp1_2_inception() -> keras.Model:
    inputs = layers.Input(shape=(TARGET_FRAMES, FEATURE_DIM), name="input_landmarks_velocity")
    x = _inception_backbone_prefix(inputs)
    x = layers.Bidirectional(layers.GRU(128, return_sequences=False, dropout=0.2), name="inception_bigru")(x)
    x = layers.LayerNormalization(name="gru_ln")(x)
    x = layers.Dropout(0.2, name="gru_dropout")(x)
    x = layers.Dense(256, activation="gelu", name="dense1")(x)
    x = layers.Dropout(0.2, name="dense1_dropout")(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="gloss_predictions")(x)
    return keras.Model(inputs=inputs, outputs=outputs, name="vsl400_exp1_2_inception_348d")


def build_exp1_3_bilstm() -> keras.Model:
    inputs = layers.Input(shape=(TARGET_FRAMES, FEATURE_DIM), name="input_landmarks_velocity")
    x = _inception_backbone_prefix(inputs)
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True, dropout=0.2), name="inception_bilstm")(x)
    x = layers.GlobalAveragePooling1D(name="lstm_gap")(x)
    x = layers.LayerNormalization(name="lstm_ln")(x)
    x = layers.Dropout(0.2, name="lstm_dropout")(x)
    x = layers.Dense(256, activation="gelu", name="dense1")(x)
    x = layers.Dropout(0.2, name="dense1_dropout")(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="gloss_predictions")(x)
    return keras.Model(inputs=inputs, outputs=outputs, name="vsl400_exp1_3_bilstm_348d")


def build_attention_model(name: str = "vsl400_exp2_1_attention_348d") -> keras.Model:
    inputs = layers.Input(shape=(TARGET_FRAMES, FEATURE_DIM), name="input_landmarks_velocity")
    x = _inception_backbone_prefix(inputs)
    x = layers.Bidirectional(layers.GRU(128, return_sequences=True, dropout=0.2), name="inception_bigru")(x)
    x = layers.LayerNormalization(name="gru_ln")(x)
    x = TemporalMLPAttention(units=128, name="temporal_mlp_attention")(x)
    x = layers.Dropout(0.2, name="attn_dropout")(x)
    x = layers.Dense(256, activation="gelu", name="dense1")(x)
    x = layers.Dropout(0.2, name="dense1_dropout")(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="gloss_predictions")(x)
    return keras.Model(inputs=inputs, outputs=outputs, name=name)


# ---------------------------------------------------------------------------
# Thước đo Macro-F1 & Đánh giá toàn diện Validation + Test + Signer breakdown
# ---------------------------------------------------------------------------
def compute_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = NUM_CLASSES, only_present: bool = False) -> float:
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    f1s = np.zeros(num_classes, dtype=np.float64)
    present_mask = np.zeros(num_classes, dtype=bool)
    for c in range(num_classes):
        t_c = y_t == c
        p_c = y_p == c
        if np.any(t_c) or np.any(p_c):
            present_mask[c] = bool(np.any(t_c))
            tp = float(np.sum(t_c & p_c))
            fp = float(np.sum((~t_c) & p_c))
            fn = float(np.sum(t_c & (~p_c)))
            denom = 2.0 * tp + fp + fn
            f1s[c] = (2.0 * tp / denom) if denom > 0 else 0.0
    if only_present and np.any(present_mask):
        return float(np.mean(f1s[present_mask]) * 100.0)
    return float(np.mean(f1s) * 100.0)


def compute_metrics_from_probs(probs: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    y_true_int = np.asarray(y_true, dtype=np.int64)
    preds_top1 = np.argmax(probs, axis=1)
    top1 = float(np.mean(preds_top1 == y_true_int) * 100.0)
    top5_idx = np.argpartition(probs, -5, axis=1)[:, -5:]
    top5 = float(np.mean(np.any(top5_idx == y_true_int[:, None], axis=1)) * 100.0)
    macro_f1 = compute_macro_f1(y_true_int, preds_top1, NUM_CLASSES, only_present=False)
    macro_f1_present = compute_macro_f1(y_true_int, preds_top1, NUM_CLASSES, only_present=True)
    return {
        "top_1_acc": round(top1, 4),
        "top_5_acc": round(top5, 4),
        "macro_f1": round(macro_f1, 4),
        "macro_f1_present": round(macro_f1_present, 4),
    }


def evaluate_model_full(
    model: keras.Model,
    val_eval_input,
    y_val: np.ndarray,
    test_eval_input,
    y_test: np.ndarray,
    test_signers: list[str],
) -> dict[str, Any]:
    val_eval = model.evaluate(val_eval_input, verbose=0)
    test_eval = model.evaluate(test_eval_input, verbose=0)
    val_probs = model.predict(val_eval_input, verbose=0)
    test_probs = model.predict(test_eval_input, verbose=0)

    val_m = compute_metrics_from_probs(val_probs, y_val)
    test_m = compute_metrics_from_probs(test_probs, y_test)
    val_m["loss"] = round(float(val_eval[0]), 4)
    test_m["loss"] = round(float(test_eval[0]), 4)

    signers_arr = np.asarray(test_signers)
    per_signer: dict[str, Any] = {}
    for sid in sorted(set(test_signers)):
        mask = signers_arr == sid
        sm = compute_metrics_from_probs(test_probs[mask], y_test[mask])
        per_signer[sid] = {
            "samples": int(np.sum(mask)),
            "top_1_acc": sm["top_1_acc"],
            "top_5_acc": sm["top_5_acc"],
            "macro_f1_present": sm["macro_f1_present"],
        }

    return {
        "val": val_m,
        "test": test_m,
        "test_per_signer": per_signer,
        "total_params": int(model.count_params()),
    }


def analyze_gate_weights(tri_model: keras.Model, test_gen) -> Optional[dict[str, float]]:
    try:
        fusion_layer = tri_model.get_layer("gated_view_fusion")
        c_f, c_l, c_r = fusion_layer.input
        stacked = ops.stack([c_f, c_l, c_r], axis=1)
        scores = fusion_layer.gate_dense(stacked)
        weights = ops.softmax(scores, axis=1)
        weight_model = keras.Model(inputs=tri_model.inputs, outputs=weights)
        all_w = np.squeeze(weight_model.predict(test_gen, verbose=0), axis=-1)
        mean_w = np.mean(all_w, axis=0) * 100.0
        non_front = float(np.mean(np.argmax(all_w, axis=1) != 0) * 100.0)
        return {
            "front_mean_pct": round(float(mean_w[0]), 2),
            "left_mean_pct": round(float(mean_w[1]), 2),
            "right_mean_pct": round(float(mean_w[2]), 2),
            "side_view_prioritized_pct": round(non_front, 2),
            "side_view_prioritized_count": int(np.sum(np.argmax(all_w, axis=1) != 0)),
        }
    except Exception as exc:
        print(f"  [Warn] Không trích được trọng số cổng: {exc}", flush=True)
        return None


def make_single_datasets(X_train, y_train, X_val, y_val, X_test, y_test, seed: int):
    y_train_oh = keras.utils.to_categorical(y_train, num_classes=NUM_CLASSES).astype(np.float32)
    y_val_oh = keras.utils.to_categorical(y_val, num_classes=NUM_CLASSES).astype(np.float32)
    y_test_oh = keras.utils.to_categorical(y_test, num_classes=NUM_CLASSES).astype(np.float32)

    train_ds = (
        tf.data.Dataset.from_tensor_slices((X_train, y_train_oh))
        .shuffle(buffer_size=1000, seed=seed, reshuffle_each_iteration=True)
        .batch(BATCH_SIZE)
        .map(augment_batch_tf_348d, num_parallel_calls=tf.data.AUTOTUNE)
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val_oh)).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    test_ds = tf.data.Dataset.from_tensor_slices((X_test, y_test_oh)).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return train_ds, val_ds, test_ds


# ---------------------------------------------------------------------------
# Trình thực thi từng giai đoạn
# ---------------------------------------------------------------------------
def run_single_stage(
    exp_id: str,
    model: keras.Model,
    train_ds,
    val_ds,
    test_ds,
    y_val: np.ndarray,
    y_test: np.ndarray,
    test_signers: list[str],
    epochs: int,
    patience: int,
    clipnorm: Optional[float],
    resume: bool,
) -> dict[str, Any]:
    ckpt_path = CKPT_DIR / f"{exp_id}.keras"
    log_path = LOG_DIR / f"training_{exp_id}.csv"
    res_path = RES_DIR / f"metrics_{exp_id}.json"

    if resume and res_path.exists() and ckpt_path.exists():
        print(f"[RESUME SKIP] Đã có kết quả {exp_id}: {res_path.name}", flush=True)
        return json.loads(res_path.read_text(encoding="utf-8"))

    print(f"\n{'='*76}\n[START] {exp_id} | params={model.count_params():,d} | epochs={epochs}\n{'='*76}", flush=True)
    opt_kwargs: dict[str, Any] = {"learning_rate": 1e-3, "weight_decay": 1e-4}
    if clipnorm is not None:
        opt_kwargs["clipnorm"] = clipnorm
    model.compile(
        optimizer=keras.optimizers.AdamW(**opt_kwargs),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.08),
        metrics=[
            keras.metrics.CategoricalAccuracy(name="top_1_acc"),
            keras.metrics.TopKCategoricalAccuracy(k=5, name="top_5_acc"),
        ],
    )
    callbacks = [
        MemoryCleanupCallback(),
        keras.callbacks.ModelCheckpoint(str(ckpt_path), monitor="val_top_1_acc", mode="max", save_best_only=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_top_1_acc", mode="max", factor=0.5, patience=5, min_lr=1e-6, verbose=1),
        keras.callbacks.EarlyStopping(monitor="val_top_1_acc", mode="max", patience=patience, restore_best_weights=True, verbose=1),
        keras.callbacks.CSVLogger(str(log_path), append=False),
    ]

    t0 = time.time()
    hist = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks, verbose=2)
    elapsed_min = round((time.time() - t0) / 60.0, 2)

    best_model = keras.models.load_model(ckpt_path)
    metrics = evaluate_model_full(best_model, val_ds, y_val, test_ds, y_test, test_signers)
    metrics.update(
        {
            "experiment_id": exp_id,
            "feature_dim": FEATURE_DIM,
            "seed": 42,
            "epochs_trained": len(hist.history.get("loss", [])),
            "best_epoch": int(np.argmax(hist.history["val_top_1_acc"]) + 1),
            "elapsed_min": elapsed_min,
            "checkpoint": str(ckpt_path.relative_to(PROJECT_ROOT)),
        }
    )
    res_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[DONE] {exp_id}: Val Top-1={metrics['val']['top_1_acc']:.2f}% (F1={metrics['val']['macro_f1']:.2f}%) | "
        f"Test Top-1={metrics['test']['top_1_acc']:.2f}% (Top-5={metrics['test']['top_5_acc']:.2f}%, "
        f"Macro-F1={metrics['test']['macro_f1']:.2f}%) | {elapsed_min:.2f}m",
        flush=True,
    )
    del model, best_model
    keras.backend.clear_session()
    gc.collect()
    return metrics


def mine_hard_25_val_clean(
    exp2_1_ckpt: Path,
    X_val: np.ndarray,
    y_val: np.ndarray,
    id_to_gloss: dict[str, str],
    resume: bool,
) -> dict[str, Any]:
    out_path = RES_DIR / "hard_25_classes_val_clean.json"
    if resume and out_path.exists():
        print(f"[RESUME SKIP] Đã có danh sách 25 từ khó Validation: {out_path.name}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    print("\n[CLEAN VAL MINING] Lọc Top 25 từ khó HOÀN TOÀN trên tập Validation (không đụng tập Test)...", flush=True)
    model = keras.models.load_model(exp2_1_ckpt)
    val_probs = model.predict(X_val, batch_size=BATCH_SIZE, verbose=0)
    val_preds = np.argmax(val_probs, axis=1)

    per_class = []
    for cid in range(NUM_CLASSES):
        mask = y_val == cid
        cnt = int(np.sum(mask))
        correct = int(np.sum(val_preds[mask] == cid)) if cnt > 0 else 0
        acc = (correct / cnt * 100.0) if cnt > 0 else 100.0
        per_class.append(
            {
                "class_id": cid,
                "gloss": id_to_gloss.get(str(cid), f"gloss_{cid}"),
                "val_samples": cnt,
                "val_correct": correct,
                "val_top1_acc": round(acc, 2),
            }
        )

    # Sắp xếp ưu tiên các lớp xuất hiện trong Val (val_samples > 0) có độ chính xác thấp nhất
    present_classes = [r for r in per_class if r["val_samples"] > 0]
    present_classes.sort(key=lambda r: (r["val_top1_acc"], -r["val_samples"], r["class_id"]))
    hard_25 = present_classes[:25]
    hard_ids = [r["class_id"] for r in hard_25]

    payload = {
        "source_model": exp2_1_ckpt.name,
        "split_used": "val_front_348d",
        "val_samples_total": int(len(y_val)),
        "class_weight_factor": 1.8,
        "hard_class_ids": hard_ids,
        "hard_classes_detail": hard_25,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Top 10 lớp khó nhất lọc trên Validation:", flush=True)
    for row in hard_25[:10]:
        print(f"  - ID={row['class_id']:3d} ({row['gloss']}): {row['val_correct']}/{row['val_samples']} = {row['val_top1_acc']:.2f}%", flush=True)

    del model
    keras.backend.clear_session()
    gc.collect()
    return payload


def run_exp2_2_seed(
    seed: int,
    hard_ids: list[int],
    train_ds,
    val_ds,
    test_ds,
    y_val: np.ndarray,
    y_test: np.ndarray,
    test_signers: list[str],
    epochs: int,
    swa_start_epoch: int,
    resume: bool,
) -> dict[str, Any]:
    exp_id = f"exp2_2_cosine_swa_seed{seed}"
    ckpt_best = CKPT_DIR / f"vsl400_exp2_2_348d_best_seed{seed}.keras"
    ckpt_swa = CKPT_DIR / f"vsl400_exp2_2_348d_swa_seed{seed}.keras"
    log_path = LOG_DIR / f"training_{exp_id}.csv"
    res_path = RES_DIR / f"metrics_{exp_id}.json"

    if resume and res_path.exists() and ckpt_best.exists():
        print(f"[RESUME SKIP] Đã có {exp_id}: {res_path.name}", flush=True)
        return json.loads(res_path.read_text(encoding="utf-8"))

    print(f"\n{'='*76}\n[START] {exp_id} | seed={seed} | epochs={epochs} | SWA start={swa_start_epoch}\n{'='*76}", flush=True)
    set_all_seeds(seed)
    model = build_attention_model(name=f"vsl400_exp2_2_348d_seed{seed}")
    class_weights_dict = {i: (1.8 if i in hard_ids else 1.0) for i in range(NUM_CLASSES)}

    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=1e-3, weight_decay=1e-4),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.08),
        metrics=[
            keras.metrics.CategoricalAccuracy(name="top_1_acc"),
            keras.metrics.TopKCategoricalAccuracy(k=5, name="top_5_acc"),
        ],
    )
    callbacks = [
        MemoryCleanupCallback(),
        CosineDecayWithWarmupCallback(base_lr=1e-3, min_lr=1e-6, warmup_epochs=min(5, epochs), total_epochs=epochs, verbose=1),
        SWACallback(start_epoch=swa_start_epoch, swa_checkpoint_path=ckpt_swa),
        keras.callbacks.ModelCheckpoint(str(ckpt_best), monitor="val_top_1_acc", mode="max", save_best_only=True, verbose=1),
        keras.callbacks.CSVLogger(str(log_path), append=False),
    ]

    t0 = time.time()
    hist = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        class_weight=class_weights_dict,
        verbose=2,
    )
    elapsed_min = round((time.time() - t0) / 60.0, 2)

    best_model = keras.models.load_model(ckpt_best)
    metrics_best = evaluate_model_full(best_model, val_ds, y_val, test_ds, y_test, test_signers)

    metrics_swa: Optional[dict[str, Any]] = None
    if ckpt_swa.exists():
        swa_model = keras.models.load_model(ckpt_swa)
        metrics_swa = evaluate_model_full(swa_model, val_ds, y_val, test_ds, y_test, test_signers)
        del swa_model

    payload = {
        **metrics_best,
        "experiment_id": exp_id,
        "feature_dim": FEATURE_DIM,
        "seed": seed,
        "epochs_trained": len(hist.history.get("loss", [])),
        "best_epoch": int(np.argmax(hist.history["val_top_1_acc"]) + 1),
        "elapsed_min": elapsed_min,
        "checkpoint_best": str(ckpt_best.relative_to(PROJECT_ROOT)),
        "checkpoint_swa": str(ckpt_swa.relative_to(PROJECT_ROOT)) if ckpt_swa.exists() else None,
        "swa_eval": metrics_swa,
    }
    res_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[DONE] {exp_id}: Best Test Top-1={payload['test']['top_1_acc']:.2f}% "
        f"(Top-5={payload['test']['top_5_acc']:.2f}%, Macro-F1={payload['test']['macro_f1']:.2f}%)"
        + (f" | SWA Test Top-1={metrics_swa['test']['top_1_acc']:.2f}%" if metrics_swa else ""),
        flush=True,
    )
    del model, best_model
    keras.backend.clear_session()
    gc.collect()
    return payload


def run_exp3_0_simple_concat(
    front_ckpt: Path,
    train_gen,
    val_gen,
    test_gen,
    y_val: np.ndarray,
    y_test: np.ndarray,
    test_signers: list[str],
    s1_epochs: int,
    s2_epochs: int,
    resume: bool,
) -> dict[str, Any]:
    exp_id = "exp3_0_simple_concat"
    ckpt_best = CKPT_DIR / f"vsl400_{exp_id}_348d_best.keras"
    log_path = LOG_DIR / f"training_{exp_id}.csv"
    res_path = RES_DIR / f"metrics_{exp_id}.json"

    if resume and res_path.exists() and ckpt_best.exists():
        print(f"[RESUME SKIP] Đã có {exp_id}: {res_path.name}", flush=True)
        return json.loads(res_path.read_text(encoding="utf-8"))

    print(f"\n{'='*76}\n[START] {exp_id} | s1={s1_epochs}ep + s2={s2_epochs}ep\n{'='*76}", flush=True)
    set_all_seeds(42)
    front_best = keras.models.load_model(front_ckpt)
    att_layer = next(l for l in front_best.layers if isinstance(l, TemporalMLPAttention) or "temporal_mlp_attention" in l.name)
    shared_extractor = keras.Model(inputs=front_best.input, outputs=att_layer.output, name="shared_backbone_extractor")
    shared_extractor.trainable = False

    in_f = layers.Input(shape=(TARGET_FRAMES, FEATURE_DIM), name="stream_front_input")
    in_l = layers.Input(shape=(TARGET_FRAMES, FEATURE_DIM), name="stream_left_input")
    in_r = layers.Input(shape=(TARGET_FRAMES, FEATURE_DIM), name="stream_right_input")

    fused_concat = layers.Concatenate(axis=-1, name="direct_concat_fusion")(
        [shared_extractor(in_f), shared_extractor(in_l), shared_extractor(in_r)]
    )
    x = layers.Dense(512, activation="relu", name="fusion_dense_proj")(fused_concat)
    x = layers.LayerNormalization(name="fusion_layernorm")(x)
    x = layers.Dropout(0.35, name="fusion_dropout")(x)
    out = layers.Dense(NUM_CLASSES, activation="softmax", name="multiview_classifier")(x)
    model_concat = keras.Model(inputs=[in_f, in_l, in_r], outputs=out, name="VSL400_TriStream_SimpleConcat_348D")

    t0 = time.time()
    model_concat.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=1e-3, weight_decay=1e-4),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.08),
        metrics=[keras.metrics.CategoricalAccuracy(name="top_1_acc"), keras.metrics.TopKCategoricalAccuracy(k=5, name="top_5_acc")],
    )
    h1 = model_concat.fit(
        train_gen,
        validation_data=val_gen,
        epochs=s1_epochs,
        callbacks=[
            MemoryCleanupCallback(),
            keras.callbacks.ModelCheckpoint(str(ckpt_best), monitor="val_top_1_acc", mode="max", save_best_only=True, verbose=1),
            keras.callbacks.EarlyStopping(monitor="val_top_1_acc", mode="max", patience=4, restore_best_weights=True, verbose=1),
            keras.callbacks.CSVLogger(str(log_path)),
        ],
        verbose=2,
    )

    shared_extractor.trainable = True
    for layer in shared_extractor.layers[:-10]:
        layer.trainable = False
    for layer in shared_extractor.layers[-10:]:
        layer.trainable = True

    lr_sched = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=8e-5,
        decay_steps=max(1, s2_epochs * len(train_gen)),
        alpha=0.02,
    )
    model_concat.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=lr_sched, weight_decay=1e-4),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.08),
        metrics=[keras.metrics.CategoricalAccuracy(name="top_1_acc"), keras.metrics.TopKCategoricalAccuracy(k=5, name="top_5_acc")],
    )
    start_ep2 = len(h1.epoch)
    model_concat.fit(
        train_gen,
        validation_data=val_gen,
        epochs=start_ep2 + s2_epochs,
        initial_epoch=start_ep2,
        callbacks=[
            MemoryCleanupCallback(),
            keras.callbacks.ModelCheckpoint(str(ckpt_best), monitor="val_top_1_acc", mode="max", save_best_only=True, verbose=1),
            keras.callbacks.EarlyStopping(monitor="val_top_1_acc", mode="max", patience=4, restore_best_weights=True, verbose=1),
            keras.callbacks.CSVLogger(str(log_path), append=True),
        ],
        verbose=2,
    )
    elapsed_min = round((time.time() - t0) / 60.0, 2)

    best_model = keras.models.load_model(ckpt_best)
    metrics = evaluate_model_full(best_model, val_gen, y_val, test_gen, y_test, test_signers)
    metrics.update(
        {
            "experiment_id": exp_id,
            "feature_dim": FEATURE_DIM,
            "seed": 42,
            "elapsed_min": elapsed_min,
            "checkpoint": str(ckpt_best.relative_to(PROJECT_ROOT)),
        }
    )
    res_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[DONE] {exp_id}: Test Top-1={metrics['test']['top_1_acc']:.2f}% "
        f"(Top-5={metrics['test']['top_5_acc']:.2f}%, Macro-F1={metrics['test']['macro_f1']:.2f}%) | {elapsed_min:.2f}m",
        flush=True,
    )
    del front_best, shared_extractor, model_concat, best_model
    keras.backend.clear_session()
    gc.collect()
    return metrics


def run_exp3_1_seed(
    seed: int,
    front_ckpt: Path,
    train_gen,
    val_gen,
    test_gen,
    y_val: np.ndarray,
    y_test: np.ndarray,
    test_signers: list[str],
    s1_epochs: int,
    s2_epochs: int,
    resume: bool,
) -> dict[str, Any]:
    exp_id = f"exp3_1_gated_fusion_seed{seed}"
    ckpt_best = CKPT_DIR / f"vsl400_exp3_1_348d_best_seed{seed}.keras"
    log_path = LOG_DIR / f"training_{exp_id}.csv"
    res_path = RES_DIR / f"metrics_{exp_id}.json"

    if resume and res_path.exists() and ckpt_best.exists():
        print(f"[RESUME SKIP] Đã có {exp_id}: {res_path.name}", flush=True)
        return json.loads(res_path.read_text(encoding="utf-8"))

    print(f"\n{'='*76}\n[START] {exp_id} | seed={seed} | s1={s1_epochs}ep + s2={s2_epochs}ep\n{'='*76}", flush=True)
    set_all_seeds(seed)
    front_best = keras.models.load_model(front_ckpt)
    att_layer = next(l for l in front_best.layers if isinstance(l, TemporalMLPAttention) or "temporal_mlp_attention" in l.name)
    shared_extractor = keras.Model(inputs=front_best.input, outputs=att_layer.output, name="shared_backbone_extractor")
    shared_extractor.trainable = False

    in_f = layers.Input(shape=(TARGET_FRAMES, FEATURE_DIM), name="stream_front_input")
    in_l = layers.Input(shape=(TARGET_FRAMES, FEATURE_DIM), name="stream_left_input")
    in_r = layers.Input(shape=(TARGET_FRAMES, FEATURE_DIM), name="stream_right_input")

    fused_ctx = GatedViewFusion(name="gated_view_fusion")(
        [shared_extractor(in_f), shared_extractor(in_l), shared_extractor(in_r)]
    )
    x = layers.Dense(512, activation="relu", name="fusion_dense_proj")(fused_ctx)
    x = layers.LayerNormalization(name="fusion_layernorm")(x)
    x = layers.Dropout(0.35, name="fusion_dropout")(x)
    out = layers.Dense(NUM_CLASSES, activation="softmax", name="multiview_classifier")(x)
    model = keras.Model(inputs=[in_f, in_l, in_r], outputs=out, name=f"VSL400_TriStream_GatedFusion_348D_seed{seed}")

    t0 = time.time()
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=1e-3, weight_decay=1e-4),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.08),
        metrics=[keras.metrics.CategoricalAccuracy(name="top_1_acc"), keras.metrics.TopKCategoricalAccuracy(k=5, name="top_5_acc")],
    )
    h1 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=s1_epochs,
        callbacks=[
            MemoryCleanupCallback(),
            keras.callbacks.ModelCheckpoint(str(ckpt_best), monitor="val_top_1_acc", mode="max", save_best_only=True, verbose=1),
            keras.callbacks.EarlyStopping(monitor="val_top_1_acc", mode="max", patience=5, restore_best_weights=True, verbose=1),
            keras.callbacks.CSVLogger(str(log_path)),
        ],
        verbose=2,
    )

    shared_extractor.trainable = True
    cosine_decay = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=8e-5,
        decay_steps=max(1, s2_epochs * len(train_gen)),
        alpha=1e-6 / 8e-5,
    )
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=cosine_decay, weight_decay=1e-4),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.08),
        metrics=[keras.metrics.CategoricalAccuracy(name="top_1_acc"), keras.metrics.TopKCategoricalAccuracy(k=5, name="top_5_acc")],
    )
    start_ep2 = len(h1.epoch)
    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=start_ep2 + s2_epochs,
        initial_epoch=start_ep2,
        callbacks=[
            MemoryCleanupCallback(),
            keras.callbacks.ModelCheckpoint(str(ckpt_best), monitor="val_top_1_acc", mode="max", save_best_only=True, verbose=1),
            keras.callbacks.EarlyStopping(monitor="val_top_1_acc", mode="max", patience=5, restore_best_weights=True, verbose=1),
            keras.callbacks.CSVLogger(str(log_path), append=True),
        ],
        verbose=2,
    )
    elapsed_min = round((time.time() - t0) / 60.0, 2)

    best_model = keras.models.load_model(ckpt_best)
    metrics = evaluate_model_full(best_model, val_gen, y_val, test_gen, y_test, test_signers)
    metrics["gate_weights"] = analyze_gate_weights(best_model, test_gen)
    metrics.update(
        {
            "experiment_id": exp_id,
            "feature_dim": FEATURE_DIM,
            "seed": seed,
            "elapsed_min": elapsed_min,
            "checkpoint": str(ckpt_best.relative_to(PROJECT_ROOT)),
        }
    )
    res_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[DONE] {exp_id}: Test Top-1={metrics['test']['top_1_acc']:.2f}% "
        f"(Top-5={metrics['test']['top_5_acc']:.2f}%, Macro-F1={metrics['test']['macro_f1']:.2f}%) | {elapsed_min:.2f}m",
        flush=True,
    )
    del front_best, shared_extractor, model, best_model
    keras.backend.clear_session()
    gc.collect()
    return metrics


def run_exp3_2_cross_attention(
    front_ckpt: Path,
    train_gen,
    val_gen,
    test_gen,
    y_val: np.ndarray,
    y_test: np.ndarray,
    test_signers: list[str],
    s1_epochs: int,
    s2_epochs: int,
    resume: bool,
) -> dict[str, Any]:
    exp_id = "exp3_2_cross_attention"
    ckpt_best = CKPT_DIR / f"vsl400_{exp_id}_348d_best.keras"
    log_path = LOG_DIR / f"training_{exp_id}.csv"
    res_path = RES_DIR / f"metrics_{exp_id}.json"

    if resume and res_path.exists() and ckpt_best.exists():
        print(f"[RESUME SKIP] Đã có {exp_id}: {res_path.name}", flush=True)
        return json.loads(res_path.read_text(encoding="utf-8"))

    print(f"\n{'='*76}\n[START] {exp_id} | s1={s1_epochs}ep + s2={s2_epochs}ep\n{'='*76}", flush=True)
    set_all_seeds(42)
    front_best = keras.models.load_model(front_ckpt)
    seq_layer = front_best.get_layer("gru_ln")
    shared_seq_backbone = keras.Model(inputs=front_best.input, outputs=seq_layer.output, name="shared_seq_backbone")
    shared_seq_backbone.trainable = False

    att_src = front_best.get_layer("temporal_mlp_attention")
    temporal_attn = TemporalMLPAttention(units=att_src.units, name="shared_cross_temporal_attn")

    in_f = layers.Input(shape=(TARGET_FRAMES, FEATURE_DIM), name="stream_front_input")
    in_l = layers.Input(shape=(TARGET_FRAMES, FEATURE_DIM), name="stream_left_input")
    in_r = layers.Input(shape=(TARGET_FRAMES, FEATURE_DIM), name="stream_right_input")

    h_f = shared_seq_backbone(in_f)
    h_l = shared_seq_backbone(in_l)
    h_r = shared_seq_backbone(in_r)

    kv_flr = layers.Concatenate(axis=1, name="kv_left_right")([h_l, h_r])
    kv_lfr = layers.Concatenate(axis=1, name="kv_front_right")([h_f, h_r])
    kv_rfl = layers.Concatenate(axis=1, name="kv_front_left")([h_f, h_l])

    mha_f = layers.MultiHeadAttention(num_heads=4, key_dim=64, dropout=0.15, name="cross_attn_front")(query=h_f, value=kv_flr, key=kv_flr)
    mha_l = layers.MultiHeadAttention(num_heads=4, key_dim=64, dropout=0.15, name="cross_attn_left")(query=h_l, value=kv_lfr, key=kv_lfr)
    mha_r = layers.MultiHeadAttention(num_heads=4, key_dim=64, dropout=0.15, name="cross_attn_right")(query=h_r, value=kv_rfl, key=kv_rfl)

    h_f_cross = layers.LayerNormalization(name="cross_ln_front")(layers.Add()([h_f, layers.Dropout(0.15)(mha_f)]))
    h_l_cross = layers.LayerNormalization(name="cross_ln_left")(layers.Add()([h_l, layers.Dropout(0.15)(mha_l)]))
    h_r_cross = layers.LayerNormalization(name="cross_ln_right")(layers.Add()([h_r, layers.Dropout(0.15)(mha_r)]))

    c_f = temporal_attn(h_f_cross)
    c_l = temporal_attn(h_l_cross)
    c_r = temporal_attn(h_r_cross)

    fused = GatedViewFusion(name="gated_view_fusion")([c_f, c_l, c_r])
    x = layers.Dense(512, activation="relu", name="fusion_dense_proj")(fused)
    x = layers.LayerNormalization(name="fusion_layernorm")(x)
    x = layers.Dropout(0.40, name="fusion_dropout")(x)
    out = layers.Dense(NUM_CLASSES, activation="softmax", name="multiview_classifier")(x)

    cross_model = keras.Model(inputs=[in_f, in_l, in_r], outputs=out, name="VSL400_TriStream_CrossAttention_348D")
    _ = cross_model([np.zeros((2, TARGET_FRAMES, FEATURE_DIM), dtype=np.float32) for _ in range(3)], training=False)
    temporal_attn.set_weights(att_src.get_weights())

    t0 = time.time()
    cross_model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=8e-4, weight_decay=2e-4),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.10),
        metrics=[keras.metrics.CategoricalAccuracy(name="top_1_acc"), keras.metrics.TopKCategoricalAccuracy(k=5, name="top_5_acc")],
    )
    h1 = cross_model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=s1_epochs,
        callbacks=[
            MemoryCleanupCallback(),
            keras.callbacks.ModelCheckpoint(str(ckpt_best), monitor="val_top_1_acc", mode="max", save_best_only=True, verbose=1),
            keras.callbacks.EarlyStopping(monitor="val_top_1_acc", mode="max", patience=4, restore_best_weights=True, verbose=1),
            keras.callbacks.CSVLogger(str(log_path)),
        ],
        verbose=2,
    )

    shared_seq_backbone.trainable = True
    lr_sched = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=6e-5,
        decay_steps=max(1, s2_epochs * len(train_gen)),
        alpha=1e-6 / 6e-5,
    )
    swa_start = max(len(h1.epoch), len(h1.epoch) + s2_epochs - 4)
    swa_collector = SWAWeightCollector(start_epoch=swa_start)
    cross_model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=lr_sched, weight_decay=2e-4),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.10),
        metrics=[keras.metrics.CategoricalAccuracy(name="top_1_acc"), keras.metrics.TopKCategoricalAccuracy(k=5, name="top_5_acc")],
    )
    start_ep2 = len(h1.epoch)
    cross_model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=start_ep2 + s2_epochs,
        initial_epoch=start_ep2,
        callbacks=[
            MemoryCleanupCallback(),
            keras.callbacks.ModelCheckpoint(str(ckpt_best), monitor="val_top_1_acc", mode="max", save_best_only=True, verbose=1),
            keras.callbacks.EarlyStopping(monitor="val_top_1_acc", mode="max", patience=5, restore_best_weights=True, verbose=1),
            keras.callbacks.CSVLogger(str(log_path), append=True),
            swa_collector,
        ],
        verbose=2,
    )
    elapsed_min = round((time.time() - t0) / 60.0, 2)

    best_single = keras.models.load_model(ckpt_best)
    val_single = best_single.evaluate(val_gen, verbose=0)
    used_swa = False
    if len(swa_collector.snapshots) >= 2:
        avg_weights = [np.mean([snap[i] for snap in swa_collector.snapshots], axis=0) for i in range(len(swa_collector.snapshots[0]))]
        cross_model.set_weights(avg_weights)
        val_swa = cross_model.evaluate(val_gen, verbose=0)
        if float(val_swa[1]) >= float(val_single[1]):
            cross_model.save(ckpt_best)
            used_swa = True

    best_model = keras.models.load_model(ckpt_best)
    metrics = evaluate_model_full(best_model, val_gen, y_val, test_gen, y_test, test_signers)
    metrics.update(
        {
            "experiment_id": exp_id,
            "feature_dim": FEATURE_DIM,
            "seed": 42,
            "used_swa": used_swa,
            "elapsed_min": elapsed_min,
            "checkpoint": str(ckpt_best.relative_to(PROJECT_ROOT)),
        }
    )
    res_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[DONE] {exp_id}: Test Top-1={metrics['test']['top_1_acc']:.2f}% "
        f"(Top-5={metrics['test']['top_5_acc']:.2f}%, Macro-F1={metrics['test']['macro_f1']:.2f}%) | {elapsed_min:.2f}m",
        flush=True,
    )
    del front_best, shared_seq_backbone, cross_model, best_single, best_model
    keras.backend.clear_session()
    gc.collect()
    return metrics


def summarize_multi_seed(runs: list[dict[str, Any]], out_path: Path, name: str) -> dict[str, Any]:
    def _ms(vals: list[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean": round(float(np.mean(arr)), 4),
            "std": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 4),
            "min": round(float(np.min(arr)), 4),
            "max": round(float(np.max(arr)), 4),
        }

    signers_all = sorted({sid for r in runs for sid in r.get("test_per_signer", {}).keys()})
    per_signer_stats = {}
    for sid in signers_all:
        per_signer_stats[sid] = {
            "top_1_acc": _ms([r["test_per_signer"][sid]["top_1_acc"] for r in runs]),
            "top_5_acc": _ms([r["test_per_signer"][sid]["top_5_acc"] for r in runs]),
        }

    summary = {
        "model_group": name,
        "feature_dim": FEATURE_DIM,
        "seeds": [r["seed"] for r in runs],
        "val_top_1_acc": _ms([r["val"]["top_1_acc"] for r in runs]),
        "val_macro_f1": _ms([r["val"]["macro_f1"] for r in runs]),
        "test_loss": _ms([r["test"]["loss"] for r in runs]),
        "test_top_1_acc": _ms([r["test"]["top_1_acc"] for r in runs]),
        "test_top_5_acc": _ms([r["test"]["top_5_acc"] for r in runs]),
        "test_macro_f1": _ms([r["test"]["macro_f1"] for r in runs]),
        "test_per_signer": per_signer_stats,
        "per_seed": [
            {
                "seed": r["seed"],
                "val_top_1": r["val"]["top_1_acc"],
                "test_top_1": r["test"]["top_1_acc"],
                "test_top_5": r["test"]["top_5_acc"],
                "test_macro_f1": r["test"]["macro_f1"],
                "test_loss": r["test"]["loss"],
                "elapsed_min": r["elapsed_min"],
            }
            for r in runs
        ],
    }
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def write_final_summary(
    all_runs: list[dict[str, Any]],
    exp2_2_summary: dict[str, Any],
    exp3_1_summary: dict[str, Any],
    hard_payload: dict[str, Any],
    total_min: float,
) -> None:
    json_out = RES_DIR / "summary_348d_clean.json"
    md_out = RES_DIR / "summary_348d_clean.md"

    payload = {
        "feature_dim": FEATURE_DIM,
        "kept_joints": "RH(21) + LH(21) + Pose[9..24](16) = 58 joints (174D static + 174D velocity)",
        "total_elapsed_min": round(total_min, 2),
        "hard_25_val_clean": hard_payload,
        "exp2_2_3seed_summary": exp2_2_summary,
        "exp3_1_3seed_summary": exp3_1_summary,
        "all_runs": all_runs,
    }
    json_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# TỔNG HỢP KẾT QUẢ HUẤN LUYỆN SẠCH 348D (KHÔNG RÒ RỈ + 3 SEEDS + MACRO-F1)",
        "",
        f"- **Đặc trưng:** `348D` (`RH 21 + LH 21 + Pose[9..24] 16 = 58 khớp`, cắt mũi/mắt/tai `Pose 0..8` và dưới hông `Pose 25..32`).",
        f"- **Lọc Top 25 từ khó:** hoàn toàn trên Validation (`3.520` mẫu, `Exp 2.1 348D`).",
        f"- **Tổng thời gian chạy:** `{total_min:.2f}` phút.",
        "",
        "## 1. Bảng kết quả từng thực nghiệm (348D)",
        "",
        "| Thực nghiệm | Seed | Tham số | Val Top-1 | Val F1 | Test Loss | Test Top-1 | Test Top-5 | Test Macro-F1 | S008 | S016 | S024 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in all_runs:
        ps = r.get("test_per_signer", {})
        s008 = ps.get("008", {}).get("top_1_acc", 0.0)
        s016 = ps.get("016", {}).get("top_1_acc", 0.0)
        s024 = ps.get("024", {}).get("top_1_acc", 0.0)
        lines.append(
            f"| {r['experiment_id']} | {r['seed']} | {r['total_params']:,d} | "
            f"{r['val']['top_1_acc']:.2f}% | {r['val']['macro_f1']:.2f}% | {r['test']['loss']:.4f} | "
            f"{r['test']['top_1_acc']:.2f}% | {r['test']['top_5_acc']:.2f}% | {r['test']['macro_f1']:.2f}% | "
            f"{s008:.2f}% | {s016:.2f}% | {s024:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 2. Tổng hợp 3 seed độc lập (Mean ± Std)",
            "",
            f"- **Exp 2.2 (348D, 3 seeds {exp2_2_summary['seeds']}):** "
            f"Test Top-1 = **{exp2_2_summary['test_top_1_acc']['mean']:.2f}% ± {exp2_2_summary['test_top_1_acc']['std']:.2f}%**, "
            f"Test Top-5 = **{exp2_2_summary['test_top_5_acc']['mean']:.2f}% ± {exp2_2_summary['test_top_5_acc']['std']:.2f}%**, "
            f"Macro-F1 = **{exp2_2_summary['test_macro_f1']['mean']:.2f}% ± {exp2_2_summary['test_macro_f1']['std']:.2f}%**, "
            f"Test Loss = `{exp2_2_summary['test_loss']['mean']:.4f} ± {exp2_2_summary['test_loss']['std']:.4f}`.",
            f"- **Exp 3.1 Gated View Fusion (348D, 3 seeds {exp3_1_summary['seeds']}):** "
            f"Test Top-1 = **{exp3_1_summary['test_top_1_acc']['mean']:.2f}% ± {exp3_1_summary['test_top_1_acc']['std']:.2f}%**, "
            f"Test Top-5 = **{exp3_1_summary['test_top_5_acc']['mean']:.2f}% ± {exp3_1_summary['test_top_5_acc']['std']:.2f}%**, "
            f"Macro-F1 = **{exp3_1_summary['test_macro_f1']['mean']:.2f}% ± {exp3_1_summary['test_macro_f1']['std']:.2f}%**, "
            f"Test Loss = `{exp3_1_summary['test_loss']['mean']:.4f} ± {exp3_1_summary['test_loss']['std']:.4f}`.",
        ]
    )
    md_out.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy tuần tự 8 thực nghiệm VSL400 348D sạch + 3 seeds + Macro-F1")
    parser.add_argument("--dry-run", action="store_true", help="Chạy kiểm thử khô 1 epoch trên tập con nhỏ cho đủ 8 mô hình")
    parser.add_argument("--no-resume", action="store_true", help="Chạy lại từ đầu kể cả giai đoạn đã có kết quả")
    args = parser.parse_args()

    resume = False if args.dry_run else (not args.no_resume)

    for d in (EXP_DIR, CKPT_DIR, LOG_DIR, RES_DIR):
        d.mkdir(parents=True, exist_ok=True)

    id_to_gloss = json.loads(ID_TO_GLOSS_PATH.read_text(encoding="utf-8"))
    with (SPLITS_DIR / "test_front.csv").open("r", encoding="utf-8") as f:
        test_signers_all = [row["signer_id"] for row in csv.DictReader(f)]

    # Nạp bộ đệm 348D
    X_train_f = np.load(CACHE_DIR / "X_train_front_348D.npy", mmap_mode="r")
    X_train_l = np.load(CACHE_DIR / "X_train_left_348D.npy", mmap_mode="r")
    X_train_r = np.load(CACHE_DIR / "X_train_right_348D.npy", mmap_mode="r")
    y_train = np.load(CACHE_DIR / "y_train_front.npy")

    X_val_f = np.load(CACHE_DIR / "X_val_front_348D.npy", mmap_mode="r")
    X_val_l = np.load(CACHE_DIR / "X_val_left_348D.npy", mmap_mode="r")
    X_val_r = np.load(CACHE_DIR / "X_val_right_348D.npy", mmap_mode="r")
    y_val = np.load(CACHE_DIR / "y_val_front.npy")

    X_test_f = np.load(CACHE_DIR / "X_test_front_348D.npy", mmap_mode="r")
    X_test_l = np.load(CACHE_DIR / "X_test_left_348D.npy", mmap_mode="r")
    X_test_r = np.load(CACHE_DIR / "X_test_right_348D.npy", mmap_mode="r")
    y_test = np.load(CACHE_DIR / "y_test_front.npy")

    if args.dry_run:
        n_tr, n_va, n_te = 128, 64, 64
        X_train_f, X_train_l, X_train_r, y_train = np.array(X_train_f[:n_tr]), np.array(X_train_l[:n_tr]), np.array(X_train_r[:n_tr]), y_train[:n_tr]
        X_val_f, X_val_l, X_val_r, y_val = np.array(X_val_f[:n_va]), np.array(X_val_l[:n_va]), np.array(X_val_r[:n_va]), y_val[:n_va]
        X_test_f, X_test_l, X_test_r, y_test = np.array(X_test_f[:n_te]), np.array(X_test_l[:n_te]), np.array(X_test_r[:n_te]), y_test[:n_te]
        test_signers = test_signers_all[:n_te]
        ep_single, ep_exp2_2, swa_ep = 1, 1, 0
        s1_c, s2_c, s1_g, s2_g, s1_x, s2_x = 1, 1, 1, 1, 1, 1
        pat_std, pat_bilstm = 1, 1
    else:
        X_tr_sv = np.array(X_train_f, dtype=np.float32)
        X_va_sv = np.array(X_val_f, dtype=np.float32)
        X_te_sv = np.array(X_test_f, dtype=np.float32)
        test_signers = test_signers_all
        ep_single, ep_exp2_2, swa_ep = 100, 100, 70
        s1_c, s2_c, s1_g, s2_g, s1_x, s2_x = 8, 8, 12, 12, 8, 14
        pat_std, pat_bilstm = 10, 15

    if args.dry_run:
        X_tr_sv, X_va_sv, X_te_sv = X_train_f, X_val_f, X_test_f

    print(
        f"[INIT 348D SUITE] dry_run={args.dry_run} | resume={resume} | "
        f"Train={len(y_train)}, Val={len(y_val)}, Test={len(y_test)} | Devices={tf.config.list_physical_devices()}",
        flush=True,
    )
    t_suite0 = time.time()
    all_runs: list[dict[str, Any]] = []

    train_ds_42, val_ds, test_ds = make_single_datasets(X_tr_sv, y_train, X_va_sv, y_val, X_te_sv, y_test, seed=42)

    # 1..4: Exp 1.1 -> Exp 2.1 (đơn góc, seed=42)
    set_all_seeds(42)
    all_runs.append(run_single_stage("exp1_1_baseline", build_exp1_1_baseline(), train_ds_42, val_ds, test_ds, y_val, y_test, test_signers, ep_single, pat_std, None, resume))

    set_all_seeds(42)
    all_runs.append(run_single_stage("exp1_2_inception", build_exp1_2_inception(), train_ds_42, val_ds, test_ds, y_val, y_test, test_signers, ep_single, pat_std, None, resume))

    set_all_seeds(42)
    all_runs.append(run_single_stage("exp1_3_bilstm", build_exp1_3_bilstm(), train_ds_42, val_ds, test_ds, y_val, y_test, test_signers, ep_single, pat_bilstm, 1.0, resume))

    set_all_seeds(42)
    all_runs.append(run_single_stage("exp2_1_attention", build_attention_model(), train_ds_42, val_ds, test_ds, y_val, y_test, test_signers, ep_single, pat_std, None, resume))

    # 5. Lọc Top 25 từ khó hoàn toàn trên Validation (dựa trên Exp 2.1 348D)
    hard_payload = mine_hard_25_val_clean(CKPT_DIR / "exp2_1_attention.keras", X_va_sv, y_val, id_to_gloss, resume)
    hard_ids = hard_payload["hard_class_ids"]

    # 6. Exp 2.2 trên 3 seeds độc lập (42, 123, 2026)
    exp2_2_runs: list[dict[str, Any]] = []
    for seed in SEEDS_MULTI:
        tr_ds_s, va_ds_s, te_ds_s = make_single_datasets(X_tr_sv, y_train, X_va_sv, y_val, X_te_sv, y_test, seed=seed)
        r = run_exp2_2_seed(seed, hard_ids, tr_ds_s, va_ds_s, te_ds_s, y_val, y_test, test_signers, ep_exp2_2, swa_ep, resume)
        exp2_2_runs.append(r)
        all_runs.append(r)
    exp2_2_summary = summarize_multi_seed(exp2_2_runs, RES_DIR / "exp2_2_3seed_summary.json", "exp2_2_cosine_swa_348d")

    # Giải phóng mảng đơn góc RAM trước khi chạy Tri-Stream mmap
    if not args.dry_run:
        del X_tr_sv, X_va_sv, X_te_sv, train_ds_42, val_ds, test_ds
        gc.collect()

    # 7. Exp 3.0 Simple Concat (chuyển giao từ Exp 2.2 seed=42)
    val_gen_tri = TriStreamDataset(X_val_f, X_val_l, X_val_r, y_val, batch_size=BATCH_SIZE, shuffle=False, augment_mode="none", seed=42)
    test_gen_tri = TriStreamDataset(X_test_f, X_test_l, X_test_r, y_test, batch_size=BATCH_SIZE, shuffle=False, augment_mode="none", seed=42)
    tr_gen_30 = TriStreamDataset(X_train_f, X_train_l, X_train_r, y_train, batch_size=BATCH_SIZE, shuffle=True, augment_mode="noise_003", seed=42)

    all_runs.append(
        run_exp3_0_simple_concat(
            CKPT_DIR / "vsl400_exp2_2_348d_best_seed42.keras",
            tr_gen_30,
            val_gen_tri,
            test_gen_tri,
            y_val,
            y_test,
            test_signers,
            s1_c,
            s2_c,
            resume,
        )
    )

    # 8. Exp 3.1 Gated View Fusion trên 3 seeds (mỗi seed chuyển giao từ đúng Exp 2.2 seed tương ứng)
    exp3_1_runs: list[dict[str, Any]] = []
    for seed in SEEDS_MULTI:
        tr_gen_s = TriStreamDataset(X_train_f, X_train_l, X_train_r, y_train, batch_size=BATCH_SIZE, shuffle=True, augment_mode="noise_005", seed=seed)
        r = run_exp3_1_seed(
            seed,
            CKPT_DIR / f"vsl400_exp2_2_348d_best_seed{seed}.keras",
            tr_gen_s,
            val_gen_tri,
            test_gen_tri,
            y_val,
            y_test,
            test_signers,
            s1_g,
            s2_g,
            resume,
        )
        exp3_1_runs.append(r)
        all_runs.append(r)
    exp3_1_summary = summarize_multi_seed(exp3_1_runs, RES_DIR / "exp3_1_3seed_summary.json", "exp3_1_gated_fusion_348d")

    # 9. Exp 3.2 Cross-Attention Tri-Stream (chuyển giao từ Exp 2.2 seed=42)
    tr_gen_32 = TriStreamDataset(X_train_f, X_train_l, X_train_r, y_train, batch_size=BATCH_SIZE, shuffle=True, augment_mode="cross_geom", seed=42)
    all_runs.append(
        run_exp3_2_cross_attention(
            CKPT_DIR / "vsl400_exp2_2_348d_best_seed42.keras",
            tr_gen_32,
            val_gen_tri,
            test_gen_tri,
            y_val,
            y_test,
            test_signers,
            s1_x,
            s2_x,
            resume,
        )
    )

    total_min = (time.time() - t_suite0) / 60.0
    write_final_summary(all_runs, exp2_2_summary, exp3_1_summary, hard_payload, total_min)
    print(f"\n[SUITE HOÀN TẤT] Tổng thời gian: {total_min:.2f} phút | Báo cáo: {RES_DIR / 'summary_348d_clean.md'}", flush=True)


if __name__ == "__main__":
    main()

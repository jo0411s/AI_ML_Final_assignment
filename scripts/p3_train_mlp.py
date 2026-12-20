# scripts/p3_train_mlp.py
# PyTorch 1D-CNN + BiGRU + Attention (v5)
# 반영: Savitzky-Golay 필터(win=6, poly=2) + 발 지면 정렬(y=0) + 4핵심 액션(Reject->idle)
#      + 도메인 가중치(106차원) + 좌우 거울 반전 증강 + 경량화

from pathlib import Path
import copy
import json
import random

import numpy as np
import torch
import torch.nn as nn
from scipy.signal import savgol_filter
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
CHECKPOINT_DIR = ROOT / "checkpoints"

MODEL_PATH = CHECKPOINT_DIR / "cnn_bigru_attn_v5.pt"

# ---------------------------------------------------------
# 핵심 설정
# ---------------------------------------------------------
IDLE_LABEL = "idle"
CORE_ACTIONS = ["punch", "defense", "dodge", "kick"]

# Savitzky-Golay 노이즈 제거 필터 설정
USE_SAVGOL = True
SAVGOL_WINDOW = 6
SAVGOL_POLY = 2

ALIGN_YAW = True
CLIP_NORM_VAL = 10.0
CHECKPOINT_METRIC = "val_loss"  # "val_loss" / "val_acc" / "val_bal"

# 데이터 증강
USE_MIRROR_AUG = True
USE_NOISE_AUG = False
NOISE_STD = 0.02

# 모델 하이퍼파라미터 (경량화)
CONV_CHANNELS = (32, 32)
KERNEL_SIZE = 3
CONV_DROPOUT = 0.30

GRU_HIDDEN = 32
NUM_GRU_LAYERS = 1
GRU_DROPOUT = 0.25

ATTN_HIDDEN = 32
FC_HIDDEN = 32
HEAD_DROPOUT = 0.45

# 학습 하이퍼파라미터
EPOCHS = 120
BATCH_SIZE = 32
LR = 1e-3
WEIGHT_DECAY = 5e-2
EARLY_STOP_PATIENCE = 25

USE_CLASS_WEIGHTS = True
CLASS_WEIGHT_POWER = 0.5
LABEL_SMOOTHING = 0.05
SEED = 42

# MediaPipe Pose 관절 인덱스
KEY_JOINTS = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 31, 32]
FOOT_JOINTS = [27, 28, 29, 30, 31, 32]
ANGLE_TRIPLETS = [
    (11, 13, 15),  # left elbow
    (12, 14, 16),  # right elbow
    (23, 11, 13),  # left shoulder
    (24, 12, 14),  # right shoulder
    (11, 23, 25),  # left hip
    (12, 24, 26),  # right hip
    (23, 25, 27),  # left knee
    (24, 26, 28),  # right knee
]
FLIP_PAIRS = [
    (1, 4), (2, 5), (3, 6), (7, 8), (9, 10),
    (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22),
    (23, 24), (25, 26), (27, 28), (29, 30), (31, 32),
]

JOINT_WEIGHTS = {
    0: 1.4,   # nose (head)
    11: 1.0,  # left shoulder
    12: 1.0,  # right shoulder
    13: 1.5,  # left elbow
    14: 1.5,  # right elbow
    15: 1.7,  # left wrist
    16: 1.7,  # right wrist
    23: 1.6,  # left hip
    24: 1.6,  # right hip
    25: 1.2,  # left knee
    26: 1.2,  # right knee
    27: 1.6,  # left ankle
    28: 1.6,  # right ankle
    31: 1.5,  # left foot index
    32: 1.5,  # right foot index
}

DOMAIN_FEAT_WEIGHTS = np.array([
    2.2,  # hip_height (dodge)
    2.0,  # l_wrist_head_dist (defense/punch)
    2.0,  # r_wrist_head_dist (defense/punch)
    1.8,  # l_elbow_head_dist (defense)
    1.8,  # r_elbow_head_dist (defense)
    2.0,  # max_foot_height (kick)
    2.3,  # l_wrist_sh_z_dist (정면 punch)
    2.3,  # r_wrist_sh_z_dist (정면 punch)
], dtype=np.float32)


def build_feature_weight_vector() -> np.ndarray:
    pos_w, vel_w = [], []
    for j in KEY_JOINTS:
        jw = JOINT_WEIGHTS.get(j, 1.0)
        pos_w.extend([jw, jw, jw])
        vel_w.extend([jw, jw, jw])
    ang_w = [1.3, 1.3, 1.1, 1.1, 1.3, 1.3, 1.3, 1.3]
    return np.concatenate([
        np.asarray(pos_w, dtype=np.float32),
        np.asarray(vel_w, dtype=np.float32),
        np.asarray(ang_w, dtype=np.float32),
        DOMAIN_FEAT_WEIGHTS,
    ], axis=0)


FEATURE_WEIGHTS = build_feature_weight_vector()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def apply_savgol_filter(pts: np.ndarray, window_length: int = SAVGOL_WINDOW, polyorder: int = SAVGOL_POLY) -> np.ndarray:
    """(T, 33, 3) 시퀀스의 시간축(axis=0)에 Savitzky-Golay 필터 적용."""
    if not USE_SAVGOL or pts.shape[0] <= polyorder:
        return pts.astype(np.float32, copy=True)
    win = min(int(window_length), int(pts.shape[0]))
    if win <= polyorder:
        return pts.astype(np.float32, copy=True)
    return savgol_filter(pts.astype(np.float32), window_length=win, polyorder=int(polyorder), axis=0).astype(np.float32)


def align_to_ground(pts: np.ndarray) -> np.ndarray:
    """(T, 33, 3) 시퀀스의 수평(X, Z)은 골반 중앙, 수직(Y)은 발 최저점이 지면(y=0)에 오도록 정렬."""
    pts = pts.astype(np.float32, copy=True)
    hip_center = 0.5 * (pts[:, 23:24, :] + pts[:, 24:25, :])
    pts[..., 0] -= hip_center[..., 0]
    pts[..., 2] -= hip_center[..., 2]

    foot_y = pts[:, FOOT_JOINTS, 1]
    ground_y = np.percentile(foot_y, 5, axis=1, keepdims=True)
    pts[..., 1] -= ground_y
    return pts


def normalize_and_align_pose(seq_99: np.ndarray, align_yaw: bool = True) -> np.ndarray:
    """(T, 99) -> Savitzky-Golay 필터 -> 발 지면 정렬 -> 몸통 길이(1.0) 스케일 -> Yaw 정렬된 (T, 33, 3)."""
    T = seq_99.shape[0]
    pts = seq_99.reshape(T, 33, 3).astype(np.float32, copy=True)
    pts = apply_savgol_filter(pts)
    pts = align_to_ground(pts)

    hip_center = 0.5 * (pts[:, 23, :] + pts[:, 24, :])
    shoulder_center = 0.5 * (pts[:, 11, :] + pts[:, 12, :])
    torso_len = np.linalg.norm(shoulder_center - hip_center, axis=-1)
    scale = float(np.median(torso_len))
    if scale < 1e-4 or not np.isfinite(scale):
        scale = 1.0
    pts /= scale

    if align_yaw:
        hip_vec = np.mean(pts[:, 23, :] - pts[:, 24, :], axis=0)
        vx, vz = float(hip_vec[0]), float(hip_vec[2])
        norm = float(np.hypot(vx, vz))
        if norm >= 1e-5 and np.isfinite(norm):
            cos_a = vx / norm
            sin_a = -vz / norm
            x = pts[..., 0].copy()
            z = pts[..., 2].copy()
            pts[..., 0] = x * cos_a - z * sin_a
            pts[..., 2] = x * sin_a + z * cos_a

    return pts


def compute_shoulder_wrist_z_dist(pts: np.ndarray) -> tuple:
    shoulder_center_z = 0.5 * (pts[:, 11, 2] + pts[:, 12, 2])
    l_z_dist = np.abs(pts[:, 15, 2] - shoulder_center_z)
    r_z_dist = np.abs(pts[:, 16, 2] - shoulder_center_z)
    return l_z_dist, r_z_dist


def compute_wrist_head_dist(pts: np.ndarray) -> tuple:
    head = pts[:, 0, :]
    l_wh = np.linalg.norm(pts[:, 15, :] - head, axis=-1)
    r_wh = np.linalg.norm(pts[:, 16, :] - head, axis=-1)
    return l_wh, r_wh


def mirror_flip_sequence(seq_99: np.ndarray) -> np.ndarray:
    T = seq_99.shape[0]
    pts = seq_99.reshape(T, 33, 3).copy()
    pts[..., 0] *= -1.0
    for a, b in FLIP_PAIRS:
        tmp = pts[:, a, :].copy()
        pts[:, a, :] = pts[:, b, :]
        pts[:, b, :] = tmp
    return pts.reshape(T, 99)


def extract_single_sequence_features(seq_99: np.ndarray, align_yaw: bool = True) -> np.ndarray:
    pts = normalize_and_align_pose(seq_99, align_yaw=align_yaw)
    T = pts.shape[0]

    key_pts = pts[:, KEY_JOINTS, :]
    pos_feat = key_pts.reshape(T, -1)

    vel = np.zeros_like(key_pts, dtype=np.float32)
    if T >= 2:
        vel[1:] = key_pts[1:] - key_pts[:-1]
    vel_feat = vel.reshape(T, -1)

    angles = np.empty((T, len(ANGLE_TRIPLETS)), dtype=np.float32)
    for idx, (a, b, c) in enumerate(ANGLE_TRIPLETS):
        v1 = pts[:, a, :] - pts[:, b, :]
        v2 = pts[:, c, :] - pts[:, b, :]
        denom = np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1)
        cos_ang = np.sum(v1 * v2, axis=-1) / np.maximum(denom, 1e-8)
        angles[:, idx] = np.arccos(np.clip(cos_ang, -1.0, 1.0))

    hip_height = 0.5 * (pts[:, 23, 1] + pts[:, 24, 1])
    head = pts[:, 0, :]
    l_wrist_head_dist, r_wrist_head_dist = compute_wrist_head_dist(pts)
    l_elbow_head_dist = np.linalg.norm(pts[:, 13, :] - head, axis=-1)
    r_elbow_head_dist = np.linalg.norm(pts[:, 14, :] - head, axis=-1)
    max_foot_height = np.max(pts[:, [27, 28, 31, 32], 1], axis=-1)
    l_wrist_sh_z_dist, r_wrist_sh_z_dist = compute_shoulder_wrist_z_dist(pts)

    domain_feat = np.stack([
        hip_height,
        l_wrist_head_dist,
        r_wrist_head_dist,
        l_elbow_head_dist,
        r_elbow_head_dist,
        max_foot_height,
        l_wrist_sh_z_dist,
        r_wrist_sh_z_dist,
    ], axis=-1).astype(np.float32)

    return np.concatenate([pos_feat, vel_feat, angles, domain_feat], axis=-1).astype(np.float32)


def extract_sequence_features(sequences: np.ndarray, align_yaw: bool = True) -> np.ndarray:
    if len(sequences) == 0:
        return np.empty((0, sequences.shape[1], len(FEATURE_WEIGHTS)), dtype=np.float32)
    return np.asarray(
        [extract_single_sequence_features(seq, align_yaw=align_yaw) for seq in sequences],
        dtype=np.float32,
    )


class SequenceDataset(Dataset):
    def __init__(
        self,
        raw_sequences: np.ndarray,
        labels: np.ndarray,
        mean: np.ndarray,
        std: np.ndarray,
        weights: np.ndarray,
        align_yaw: bool,
        clip_val: float,
        augment: bool = False,
        use_mirror: bool = False,
        use_noise: bool = False,
        noise_std: float = 0.02,
    ):
        self.raw_sequences = raw_sequences.astype(np.float32)
        self.labels = torch.from_numpy(labels.astype(np.int64))
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)
        self.weights = weights.astype(np.float32)
        self.align_yaw = align_yaw
        self.clip_val = clip_val
        self.augment = augment and (use_mirror or use_noise)
        self.use_mirror = use_mirror
        self.use_noise = use_noise
        self.noise_std = noise_std

        if not self.augment:
            feats = extract_sequence_features(self.raw_sequences, align_yaw=align_yaw)
            norm_feats = np.clip((feats - self.mean) / self.std, -clip_val, clip_val) * self.weights
            self.cached_feats = torch.from_numpy(norm_feats.astype(np.float32))
        else:
            self.cached_feats = None

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        if self.cached_feats is not None:
            return self.cached_feats[idx], self.labels[idx]

        seq = self.raw_sequences[idx].copy()
        if self.use_mirror and random.random() < 0.5:
            seq = mirror_flip_sequence(seq)
        if self.use_noise:
            seq = seq + np.random.normal(0.0, self.noise_std, size=seq.shape).astype(np.float32)

        feat = extract_single_sequence_features(seq, align_yaw=self.align_yaw)
        norm_feat = np.clip((feat - self.mean) / self.std, -self.clip_val, self.clip_val) * self.weights
        return torch.from_numpy(norm_feat.astype(np.float32)), self.labels[idx]


class CNNBiGRUAttention(nn.Module):
    def __init__(
        self,
        in_dim: int,
        n_classes: int,
        conv_channels=(32, 32),
        kernel_size: int = 3,
        conv_dropout: float = 0.30,
        gru_hidden: int = 32,
        num_gru_layers: int = 1,
        gru_dropout: float = 0.25,
        attn_hidden: int = 32,
        fc_hidden: int = 32,
        head_dropout: float = 0.45,
    ):
        super().__init__()
        self.feat_gate = nn.Parameter(torch.ones(in_dim))

        c1, c2 = int(conv_channels[0]), int(conv_channels[1])
        pad = kernel_size // 2
        self.conv = nn.Sequential(
            nn.Conv1d(in_dim, c1, kernel_size=kernel_size, padding=pad, bias=False),
            nn.BatchNorm1d(c1),
            nn.GELU(),
            nn.Dropout(conv_dropout),
            nn.Conv1d(c1, c2, kernel_size=kernel_size, padding=pad, bias=False),
            nn.BatchNorm1d(c2),
            nn.GELU(),
            nn.Dropout(conv_dropout),
        )
        self.gru = nn.GRU(
            input_size=c2,
            hidden_size=gru_hidden,
            num_layers=num_gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=gru_dropout if num_gru_layers > 1 else 0.0,
        )
        gru_out_dim = gru_hidden * 2
        self.attn = nn.Sequential(
            nn.Linear(gru_out_dim, attn_hidden),
            nn.Tanh(),
            nn.Linear(attn_hidden, 1),
        )
        self.norm = nn.LayerNorm(gru_out_dim)
        self.classifier = nn.Sequential(
            nn.Dropout(head_dropout),
            nn.Linear(gru_out_dim, fc_hidden),
            nn.GELU(),
            nn.Dropout(head_dropout * 0.7),
            nn.Linear(fc_hidden, n_classes),
        )

    def forward(self, x: torch.Tensor):
        x = x * torch.clamp(self.feat_gate, min=0.2, max=3.0)
        h = x.transpose(1, 2)
        h = self.conv(h)
        h = h.transpose(1, 2)
        gru_out, _ = self.gru(h)
        scores = self.attn(gru_out).squeeze(-1)
        attn_weights = torch.softmax(scores, dim=1)
        context = torch.sum(gru_out * attn_weights.unsqueeze(-1), dim=1)
        logits = self.classifier(self.norm(context))
        return logits, attn_weights


def compute_balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    recalls = [float((y_pred[y_true == c] == c).mean()) for c in np.unique(y_true)]
    return float(np.mean(recalls)) if recalls else 0.0


def compute_checkpoint_score(metric: str, val_loss: float, val_acc: float, val_bal_acc: float):
    if metric == "val_loss":
        return (-val_loss, round(val_acc, 6), round(val_bal_acc, 6))
    elif metric == "val_acc":
        return (round(val_acc, 6), -val_loss, round(val_bal_acc, 6))
    return (round(val_bal_acc, 6), round(val_acc, 6), -val_loss)


def evaluate_loader(model, loader, criterion, device):
    model.eval()
    total_loss, total_n = 0.0, 0
    all_preds, all_targets, all_max_probs = [], [], []

    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits, _ = model(xb)
            loss = criterion(logits, yb)
            probs = torch.softmax(logits, dim=-1)
            max_p, preds = torch.max(probs, dim=-1)

            bs = xb.size(0)
            total_loss += float(loss.item()) * bs
            total_n += bs
            all_preds.append(preds.cpu().numpy())
            all_targets.append(yb.cpu().numpy())
            all_max_probs.append(max_p.cpu().numpy())

    y_true = np.concatenate(all_targets) if all_targets else np.array([], dtype=np.int64)
    y_pred = np.concatenate(all_preds) if all_preds else np.array([], dtype=np.int64)
    max_probs = np.concatenate(all_max_probs) if all_max_probs else np.array([], dtype=np.float32)
    avg_loss = total_loss / max(total_n, 1)
    acc = float((y_true == y_pred).mean()) if len(y_true) > 0 else 0.0
    bal_acc = compute_balanced_accuracy(y_true, y_pred) if len(y_true) > 0 else 0.0
    return avg_loss, acc, bal_acc, y_true, y_pred, max_probs


def filter_core_actions(X_raw, y_raw, orig_id_to_name, core_name_to_new_id):
    X_out, y_out = [], []
    for x, y in zip(X_raw, y_raw):
        name = orig_id_to_name[int(y)]
        if name in core_name_to_new_id:
            X_out.append(x)
            y_out.append(core_name_to_new_id[name])
    if not X_out:
        return np.empty((0, X_raw.shape[1], X_raw.shape[2]), dtype=np.float32), np.empty((0,), dtype=np.int64)
    return np.asarray(X_out, dtype=np.float32), np.asarray(y_out, dtype=np.int64)


def print_confusion_table(title, y_true, y_pred, class_names):
    n_classes = len(class_names)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    acc = float((y_true == y_pred).mean())
    bal_acc = compute_balanced_accuracy(y_true, y_pred)
    print(f"\n=== {title} ===")
    print(f"Accuracy: {int((y_true == y_pred).sum())}/{len(y_true)} ({acc * 100:.1f}%) | "
          f"Balanced Accuracy: {bal_acc * 100:.1f}%")
    header = "true\\pred | " + " ".join(f"{name[:7]:>7s}" for name in class_names) + " | recall"
    print(header)
    print("-" * len(header))
    for i, name in enumerate(class_names):
        sup = int(cm[i].sum())
        row_str = " ".join(f"{cm[i, j]:7d}" for j in range(n_classes))
        rec_str = f"{cm[i, i] / sup * 100:5.1f}%" if sup > 0 else "  N/A "
        print(f"{name[:9]:>9s} | {row_str} | {rec_str} (n={sup})")
    return cm


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_train_all = np.load(DATA_DIR / "X_train.npy")
    y_train_all = np.load(DATA_DIR / "y_train.npy")
    X_val_all = np.load(DATA_DIR / "X_val.npy")
    y_val_all = np.load(DATA_DIR / "y_val.npy")

    with open(DATA_DIR / "labels.json", "r", encoding="utf-8") as f:
        orig_labels = json.load(f)
    orig_id_to_name = {int(v): k for k, v in orig_labels.items()}

    core_classes = [c for c in CORE_ACTIONS if c in orig_labels]
    core_name_to_id = {name: i for i, name in enumerate(core_classes)}
    n_classes = len(core_classes)

    X_train_raw, y_train = filter_core_actions(X_train_all, y_train_all, orig_id_to_name, core_name_to_id)
    X_val_raw, y_val = filter_core_actions(X_val_all, y_val_all, orig_id_to_name, core_name_to_id)

    seq_length = int(X_train_raw.shape[1])
    stride = 15
    cfg_path = DATA_DIR / "dataset_config.json"
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as f:
            ds_cfg = json.load(f)
        seq_length = int(ds_cfg.get("seq_length", seq_length))
        stride = int(ds_cfg.get("stride", stride))

    train_feats_clean = extract_sequence_features(X_train_raw, align_yaw=ALIGN_YAW)
    in_dim = int(train_feats_clean.shape[-1])
    flat_train = train_feats_clean.reshape(-1, in_dim)
    scaler_mean = flat_train.mean(axis=0).astype(np.float32)
    scaler_std = np.maximum(flat_train.std(axis=0), 1e-6).astype(np.float32)

    train_counts = np.bincount(y_train, minlength=n_classes)
    val_counts = np.bincount(y_val, minlength=n_classes) if len(y_val) > 0 else np.zeros(n_classes, dtype=np.int64)

    print(
        f"Device: {device} | Savgol: {USE_SAVGOL} (win={SAVGOL_WINDOW}, poly={SAVGOL_POLY}) | "
        f"Ground: FEET (y=0) | Aug: mirror={USE_MIRROR_AUG}\n"
        f"Input shape: (N, {seq_length}, {in_dim}) | Core classes: {core_classes}\n"
        f"Train seqs: {len(X_train_raw)} | Val seqs (core only): {len(X_val_raw)}"
    )

    train_ds = SequenceDataset(
        X_train_raw, y_train, scaler_mean, scaler_std, FEATURE_WEIGHTS,
        align_yaw=ALIGN_YAW, clip_val=CLIP_NORM_VAL,
        augment=True, use_mirror=USE_MIRROR_AUG, use_noise=USE_NOISE_AUG, noise_std=NOISE_STD,
    )
    drop_last = len(train_ds) >= BATCH_SIZE and (len(train_ds) % BATCH_SIZE == 1)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=drop_last)

    val_ds = SequenceDataset(
        X_val_raw, y_val, scaler_mean, scaler_std, FEATURE_WEIGHTS,
        align_yaw=ALIGN_YAW, clip_val=CLIP_NORM_VAL, augment=False,
    )
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    class_weights_np = np.ones(n_classes, dtype=np.float32)
    if USE_CLASS_WEIGHTS:
        nonzero = train_counts > 0
        raw_w = np.zeros(n_classes, dtype=np.float32)
        raw_w[nonzero] = (train_counts.sum() / (nonzero.sum() * train_counts[nonzero])) ** CLASS_WEIGHT_POWER
        class_weights_np[nonzero] = raw_w[nonzero] / raw_w[nonzero].mean()

    criterion = nn.CrossEntropyLoss(
        weight=torch.from_numpy(class_weights_np).to(device),
        label_smoothing=LABEL_SMOOTHING,
    )
    val_criterion = nn.CrossEntropyLoss()

    model_config = {
        "in_dim": in_dim,
        "n_classes": n_classes,
        "conv_channels": list(CONV_CHANNELS),
        "kernel_size": KERNEL_SIZE,
        "conv_dropout": CONV_DROPOUT,
        "gru_hidden": GRU_HIDDEN,
        "num_gru_layers": NUM_GRU_LAYERS,
        "gru_dropout": GRU_DROPOUT,
        "attn_hidden": ATTN_HIDDEN,
        "fc_hidden": FC_HIDDEN,
        "head_dropout": HEAD_DROPOUT,
    }
    model = CNNBiGRUAttention(**model_config).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: CNNBiGRUAttention (light) | Trainable params: {n_params:,}\n")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)

    best_score, best_epoch = None, 0
    best_state = copy.deepcopy(model.state_dict())
    best_val_acc = best_val_bal_acc = None
    patience_cnt = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        tr_loss_sum, tr_n = 0.0, 0
        tr_preds, tr_targets = [], []

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits, _ = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            tr_loss_sum += float(loss.item()) * xb.size(0)
            tr_n += xb.size(0)
            tr_preds.append(torch.argmax(logits, dim=-1).detach().cpu().numpy())
            tr_targets.append(yb.cpu().numpy())

        scheduler.step()
        tr_loss = tr_loss_sum / max(tr_n, 1)
        tr_acc = float((np.concatenate(tr_targets) == np.concatenate(tr_preds)).mean())

        val_loss, val_acc, val_bal_acc, _, _, _ = evaluate_loader(
            model, val_loader, val_criterion, device
        )
        score = compute_checkpoint_score(CHECKPOINT_METRIC, val_loss, val_acc, val_bal_acc)
        improved = best_score is None or score > best_score
        if improved:
            best_score, best_epoch = score, epoch
            best_state = copy.deepcopy(model.state_dict())
            best_val_acc, best_val_bal_acc = val_acc, val_bal_acc
            patience_cnt = 0
        else:
            patience_cnt += 1

        if epoch == 1 or epoch % 10 == 0 or improved:
            mark = " *" if improved else ""
            print(
                f"Epoch {epoch:03d}/{EPOCHS} | "
                f"tr_loss={tr_loss:.4f} tr_acc={tr_acc*100:5.1f}% | "
                f"val_loss={val_loss:.4f} val_acc={val_acc*100:5.1f}% "
                f"val_bal={val_bal_acc*100:5.1f}%{mark}"
            )

        if patience_cnt >= EARLY_STOP_PATIENCE:
            print(f"\n[Early Stop] {EARLY_STOP_PATIENCE} 에폭 동안 개선 없음 (best epoch={best_epoch})")
            break

    model.load_state_dict(best_state)
    suggested_idle_thr = 0.50
    _, _, _, yv_true, yv_pred, yv_max_p = evaluate_loader(model, val_loader, val_criterion, device)
    print_confusion_table(f"Best Val 4-Action Result (ep={best_epoch})", yv_true, yv_pred, core_classes)
    correct_probs = yv_max_p[yv_true == yv_pred]
    if len(correct_probs) > 0:
        suggested_idle_thr = float(np.clip(np.percentile(correct_probs, 10), 0.45, 0.85))
        print(f"\n[Reject Threshold] 정답 샘플 10퍼센타일 권장 idle 임계값: {suggested_idle_thr:.3f}")

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "model_config": model_config,
        "core_classes": core_classes,
        "idle_label": IDLE_LABEL,
        "suggested_idle_threshold": suggested_idle_thr,
        "feature_weights": FEATURE_WEIGHTS.tolist(),
        "align_yaw": ALIGN_YAW,
        "clip_norm_val": CLIP_NORM_VAL,
        "seq_length": seq_length,
        "stride": stride,
        "scaler_mean": scaler_mean.tolist(),
        "scaler_std": scaler_std.tolist(),
        "best_epoch": int(best_epoch),
        "best_val_acc": round(float(best_val_acc), 6),
        "best_val_bal_acc": round(float(best_val_bal_acc), 6),
        "num_params": int(n_params),
    }, MODEL_PATH)
    print(f"\nModel checkpoint saved: {MODEL_PATH}")


if __name__ == "__main__":
    main()
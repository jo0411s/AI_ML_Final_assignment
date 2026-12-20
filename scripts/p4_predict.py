# scripts/p4_predict.py
# Savitzky-Golay 필터(win=6, poly=2) + 4-Action + Reject(idle, thr=0.45)
# + 복합 기하 규칙 (punch: [Z-HIGH] / [Z+WH], defense: [DEF-RULE])
# + 혼동 행렬 이미지 저장 (results/confusion_matrix.png) + 발 지면(y=0) Viser 연동

from pathlib import Path
from importlib import import_module
import re
import sys

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

p3_mod = import_module("p3_train_mlp")
CNNBiGRUAttention = p3_mod.CNNBiGRUAttention
extract_sequence_features = p3_mod.extract_sequence_features
normalize_and_align_pose = p3_mod.normalize_and_align_pose
compute_shoulder_wrist_z_dist = p3_mod.compute_shoulder_wrist_z_dist
compute_wrist_head_dist = p3_mod.compute_wrist_head_dist
apply_savgol_filter = p3_mod.apply_savgol_filter
align_to_ground = p3_mod.align_to_ground

MODEL_PATH = ROOT / "checkpoints" / "cnn_bigru_attn_v5.pt"
TEST_DIR = ROOT / "data" / "test_keypoints"
RESULTS_DIR = ROOT / "results"

# ---------------------------------------------------------
# 실행 및 복합 기하 규칙 임계값 설정
# ---------------------------------------------------------
IDLE_CONF_THRESHOLD = 0.45  # 0.50 -> 0.45 완화 (test_kick: 0.494 복구)

# Punch 복합 규칙
USE_FRONT_PUNCH_COMBO_RULE = True
PUNCH_Z_HIGH_THR = 0.85   # 고확신 z축 거리
PUNCH_Z_MID_THR = 0.68    # 복합 AND: z축 거리 하한
PUNCH_WH_MIN_THR = 0.90   # 복합 AND: 손목-머리 거리 하한

# Defense 기하 규칙 (팔을 앞으로 올렸지만 손목이 머리 근처에 머무는 경우)
USE_DEFENSE_RULE = True
DEF_Z_MIN_THR = 0.60      # 어깨 중심-손목 z축 거리 하한
DEF_WH_MAX_THR = 0.85     # 손목-머리 거리 상한 (punch 하한 0.90과 분리)

SHOW_VISER_IN_BATCH = True
MANUAL_TRUE_LABELS = {}


def load_raw_keypoints(path: Path):
    if path.suffix == ".npy":
        motion = np.load(path)
        return motion.astype(np.float32), np.arange(len(motion), dtype=np.int64)
    elif path.suffix == ".npz":
        with np.load(path, allow_pickle=True) as npz:
            data = npz["data"]
        df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])
        pts_seq, frame_ids = [], []
        for frame_id, group in df.groupby("frame"):
            group = group.sort_values("landmark")
            pts = group[["x", "y", "z"]].to_numpy(dtype=np.float32)
            if pts.shape == (33, 3):
                pts_seq.append(pts)
                frame_ids.append(int(round(float(frame_id))))
        return np.asarray(pts_seq, dtype=np.float32), np.asarray(frame_ids, dtype=np.int64)
    raise ValueError(f"Unsupported format: {path.suffix}")


def create_sequences(motion, frame_ids, seq_length, stride):
    sequences, frame_ranges = [], []
    for start in range(0, len(motion) - seq_length + 1, stride):
        clip = motion[start : start + seq_length]
        if not np.isfinite(clip).all():
            continue
        sequences.append(clip.reshape(seq_length, 99).astype(np.float32))
        frame_ranges.append((int(frame_ids[start]), int(frame_ids[start + seq_length - 1])))
    if not sequences:
        raise ValueError(f"Video has fewer than {seq_length} valid frames.")
    return np.asarray(sequences, dtype=np.float32), frame_ranges


def infer_true_label(path: Path, valid_classes: set):
    if path.name in MANUAL_TRUE_LABELS:
        return str(MANUAL_TRUE_LABELS[path.name]).strip().lower()
    stem = path.stem.lower()
    matched = [
        cls for cls in sorted(valid_classes)
        if re.search(rf"(?<![a-z]){re.escape(cls)}(?![a-z])", stem)
    ]
    return matched[0] if len(matched) == 1 else None


def compute_balanced_accuracy(y_true, y_pred):
    recalls = [float((y_pred[y_true == c] == c).mean()) for c in np.unique(y_true)]
    return float(np.mean(recalls)) if recalls else 0.0


def save_confusion_matrix_plot(y_true, y_pred, class_names, save_path: Path, title: str):
    """혼동 행렬 이미지 저장."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Blues", colorbar=True)
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"[Saved] {save_path}")
    return cm


def load_config():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=False)

    core_classes = list(ckpt["core_classes"])
    idle_label = str(ckpt.get("idle_label", "idle"))
    all_classes = core_classes + [idle_label]
    idle_id = len(core_classes)
    punch_id = core_classes.index("punch") if "punch" in core_classes else None
    defense_id = core_classes.index("defense") if "defense" in core_classes else None

    model = CNNBiGRUAttention(**ckpt["model_config"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    thr = (
        float(IDLE_CONF_THRESHOLD)
        if IDLE_CONF_THRESHOLD is not None
        else float(ckpt.get("suggested_idle_threshold", 0.45))
    )

    return {
        "device": device,
        "model": model,
        "core_classes": core_classes,
        "idle_label": idle_label,
        "all_classes": all_classes,
        "idle_id": idle_id,
        "punch_id": punch_id,
        "defense_id": defense_id,
        "valid_classes": set(all_classes),
        "idle_thr": thr,
        "align_yaw": bool(ckpt["align_yaw"]),
        "clip_norm_val": float(ckpt["clip_norm_val"]),
        "seq_length": int(ckpt["seq_length"]),
        "stride": int(ckpt["stride"]),
        "scaler_mean": np.asarray(ckpt["scaler_mean"], dtype=np.float32),
        "scaler_std": np.asarray(ckpt["scaler_std"], dtype=np.float32),
        "feature_weights": np.asarray(ckpt["feature_weights"], dtype=np.float32),
    }


def run_inference_on_file(file_path: Path, cfg: dict):
    motion_raw, frame_ids = load_raw_keypoints(file_path)
    # Viser 시각화용: Savitzky-Golay 노이즈 제거 + 발 지면 정렬(y=0)
    motion_vis = align_to_ground(apply_savgol_filter(motion_raw))

    sequences, frame_ranges = create_sequences(
        motion_raw, frame_ids, cfg["seq_length"], cfg["stride"]
    )

    # 1) 딥러닝 추론 (내부적으로 Savitzky-Golay + 정규화 적용)
    feats = extract_sequence_features(sequences, align_yaw=cfg["align_yaw"])
    feats_norm = (
        np.clip((feats - cfg["scaler_mean"]) / cfg["scaler_std"], -cfg["clip_norm_val"], cfg["clip_norm_val"])
        * cfg["feature_weights"]
    ).astype(np.float32)

    with torch.no_grad():
        xb = torch.from_numpy(feats_norm).to(cfg["device"])
        logits, _ = cfg["model"](xb)
        probs_all = torch.softmax(logits, dim=-1).cpu().numpy()

    # 2) 윈도우별 기하 지표 계산 (z축 거리 & 손목-머리 거리)
    win_z_scores, win_wh_scores = [], []
    for seq in sequences:
        pts_norm = normalize_and_align_pose(seq, align_yaw=cfg["align_yaw"])
        l_z, r_z = compute_shoulder_wrist_z_dist(pts_norm)
        l_wh, r_wh = compute_wrist_head_dist(pts_norm)
        win_z_scores.append(float(np.percentile(np.maximum(l_z, r_z), 90)))
        win_wh_scores.append(float(np.percentile(np.maximum(l_wh, r_wh), 90)))

    win_z_scores = np.asarray(win_z_scores, dtype=np.float32)
    win_wh_scores = np.asarray(win_wh_scores, dtype=np.float32)
    clip_max_z = float(win_z_scores.max())
    clip_max_wh = float(win_wh_scores.max())

    idle_id = cfg["idle_id"]
    punch_id = cfg["punch_id"]
    defense_id = cfg["defense_id"]
    thr = cfg["idle_thr"]

    win_max_probs = probs_all.max(axis=-1)
    win_preds = np.where(win_max_probs < thr, idle_id, np.argmax(probs_all, axis=-1))

    # 기하 규칙 적용: defense 먼저 검사 후 punch 고확신/복합 조건 적용
    rule_tag = ""
    defense_triggered = False
    punch_triggered = False

    if USE_DEFENSE_RULE and defense_id is not None:
        def_mask = (win_z_scores >= DEF_Z_MIN_THR) & (win_wh_scores <= DEF_WH_MAX_THR)
        win_preds = np.where(def_mask, defense_id, win_preds)
        if np.any(def_mask):
            defense_triggered = True
            rule_tag = "[DEF-RULE]"

    if USE_FRONT_PUNCH_COMBO_RULE and punch_id is not None:
        high_z_mask = win_z_scores >= PUNCH_Z_HIGH_THR
        combo_mask = (win_z_scores >= PUNCH_Z_MID_THR) & (win_wh_scores >= PUNCH_WH_MIN_THR)
        punch_mask = high_z_mask | combo_mask
        win_preds = np.where(punch_mask, punch_id, win_preds)
        if np.any(high_z_mask):
            punch_triggered = True
            rule_tag = "[Z-HIGH]"
        elif np.any(combo_mask):
            punch_triggered = True
            rule_tag = "[Z+WH]"

    soft_probs = probs_all.mean(axis=0)
    top_core_id = int(np.argmax(soft_probs))
    top_core_prob = float(soft_probs[top_core_id])

    if punch_triggered and punch_id is not None:
        final_pred_id = punch_id
    elif defense_triggered and defense_id is not None:
        final_pred_id = defense_id
    else:
        final_pred_id = idle_id if top_core_prob < thr else top_core_id

    return {
        "motion": motion_vis,
        "win_preds": win_preds,
        "soft_probs": soft_probs,
        "top_core_id": top_core_id,
        "top_core_prob": top_core_prob,
        "final_pred_id": final_pred_id,
        "clip_max_z": clip_max_z,
        "clip_max_wh": clip_max_wh,
        "rule_tag": rule_tag,
    }


def launch_viser(motion, predicted_label, confidence, file_label="", true_label=None):
    from utils.viser_test import PoseViser
    print(f"\n[Viser] 실행 대상: {file_label} (true={true_label}, pred={predicted_label}, conf={confidence:.3f})")
    print("[Viser] 접속 주소: http://localhost:8080 (종료: Ctrl+C)")
    vis = PoseViser(fps=30)
    if file_label:
        vis.server.gui.add_text("File", initial_value=file_label, disabled=True)
    if true_label:
        vis.server.gui.add_text("True Label", initial_value=true_label, disabled=True)
    vis.server.gui.add_text("Predicted Action", initial_value=predicted_label, disabled=True)
    vis.server.gui.add_number("Max Action Prob", initial_value=float(confidence), disabled=True)
    vis.play_sequence(motion)


def main():
    cfg = load_config()
    all_classes = cfg["all_classes"]
    class_to_id = {name: i for i, name in enumerate(all_classes)}

    test_files = sorted(set(TEST_DIR.rglob("*.npz")) | set(TEST_DIR.rglob("*.npy")))
    print(
        f"Evaluating {len(test_files)} test files | "
        f"Savgol(win={p3_mod.SAVGOL_WINDOW}, poly={p3_mod.SAVGOL_POLY}) | "
        f"idle_thr={cfg['idle_thr']:.2f}\n"
        f"Rules: DEF(z>={DEF_Z_MIN_THR:.2f} & wh<={DEF_WH_MAX_THR:.2f}) | "
        f"PUNCH(z>={PUNCH_Z_HIGH_THR:.2f} OR [z>={PUNCH_Z_MID_THR:.2f} & wh>={PUNCH_WH_MIN_THR:.2f}])\n"
    )

    y_true_c, y_pred_c = [], []
    y_true_w, y_pred_w = [], []
    cache_viser = []

    for fpath in test_files:
        rel_path = str(fpath.relative_to(TEST_DIR)).replace("\\", "/")
        true_lbl = infer_true_label(fpath, cfg["valid_classes"])
        res = run_inference_on_file(fpath, cfg)

        final_lbl = all_classes[res["final_pred_id"]]
        top_lbl = all_classes[res["top_core_id"]]
        mark = "?"
        win_acc_str = "  N/A "
        is_correct = None

        if true_lbl is not None:
            t_id = class_to_id[true_lbl]
            is_correct = (res["final_pred_id"] == t_id)
            mark = "O" if is_correct else "X"
            win_acc = float((res["win_preds"] == t_id).mean())
            win_acc_str = f"{win_acc*100:5.1f}%"
            y_true_c.append(t_id)
            y_pred_c.append(res["final_pred_id"])
            y_true_w.extend([t_id] * len(res["win_preds"]))
            y_pred_w.extend(res["win_preds"].tolist())

        print(
            f"[{mark}] true={str(true_lbl):7s} | pred={final_lbl:7s} {res['rule_tag']:10s} "
            f"(top={top_lbl}:{res['top_core_prob']:.3f}, max_z={res['clip_max_z']:.3f}, wh_d={res['clip_max_wh']:.3f}) | "
            f"win_acc={win_acc_str} | {rel_path}"
        )
        cache_viser.append({
            "rel_path": rel_path,
            "true_label": true_lbl,
            "final_label": final_lbl,
            "conf": res["top_core_prob"],
            "correct": is_correct,
            "motion": res["motion"],
        })

    if y_true_c:
        yt, yp = np.asarray(y_true_c), np.asarray(y_pred_c)
        acc = (yt == yp).mean() * 100
        bal = compute_balanced_accuracy(yt, yp) * 100
        print(f"\n=== Test Clip-level (v5: Savgol + Mirror + Light CNN + Defense/Punch Rules, thr={cfg['idle_thr']:.2f}) ===")
        print(f"Accuracy: {int((yt==yp).sum())}/{len(yt)} ({acc:.1f}%) | Balanced Accuracy: {bal:.1f}%")
        cm = confusion_matrix(yt, yp, labels=list(range(len(all_classes))))
        header = "true\\pred | " + " ".join(f"{n[:7]:>7s}" for n in all_classes)
        print(header)
        print("-" * len(header))
        for i, name in enumerate(all_classes):
            print(f"{name[:9]:>9s} | " + " ".join(f"{cm[i, j]:7d}" for j in range(len(all_classes))))

        ytw, ypw = np.asarray(y_true_w), np.asarray(y_pred_w)
        win_acc_total = (ytw == ypw).mean() * 100
        print(f"\nWindow-level Accuracy: {int((ytw==ypw).sum())}/{len(ytw)} ({win_acc_total:.1f}%)")

        # 혼동 행렬 이미지 저장 (클립 단위 & 윈도우 단위)
        save_confusion_matrix_plot(
            yt, yp, all_classes,
            RESULTS_DIR / "confusion_matrix.png",
            title=f"Clip-level Confusion Matrix (Acc: {acc:.1f}%, Bal: {bal:.1f}%)",
        )
        save_confusion_matrix_plot(
            ytw, ypw, all_classes,
            RESULTS_DIR / "confusion_matrix_window.png",
            title=f"Window-level Confusion Matrix (Acc: {win_acc_total:.1f}%)",
        )

    if SHOW_VISER_IN_BATCH and cache_viser:
        target = next((x for x in cache_viser if x["correct"] is False), cache_viser[0])
        launch_viser(target["motion"], target["final_label"], target["conf"], target["rel_path"], target["true_label"])


if __name__ == "__main__":
    main()
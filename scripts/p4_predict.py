from pathlib import Path
import sys
import json
from importlib import import_module

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent


sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from utils.viser_test import PoseViser

ActionMLP = import_module("p3_train_mlp").ActionMLP
extract_custom_features = import_module("p2_create_dataset").extract_custom_features
create_height_corrected_target = import_module("p1_2_post_processing").create_height_corrected_target

MODEL_PATH = ROOT / "checkpoints" / "best_mlp.pth"
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"


INPUT_PATH = ROOT / "data" / "raw_keypoints" / "illusion.npz"

SEQ_LENGTH = 30
STRIDE = 15


def load_raw_keypoints(path):
    if path.suffix == ".npy":

        motion = np.load(path)

        if motion.ndim == 3 and motion.shape[1:] == (33, 3):
            return motion

        raise ValueError(f"Invalid processed data shape: {motion.shape}")

    elif path.suffix == ".npz":

        data = np.load(path, allow_pickle=True)["data"]

        df = pd.DataFrame(
            data,
            columns=["frame", "landmark", "x", "y", "z", "visibility"]
        )

        pts_seq = []

        for _, group in df.groupby("frame"):
            group = group.sort_values("landmark")
            pts = group[["x", "y", "z"]].values
            pts_seq.append(pts)

        return np.array(pts_seq)

    raise ValueError(f"Unsupported file format: {path.suffix}")


def create_sequences(features):

    if features.ndim != 2:
        raise ValueError(f"Invalid feature shape: {features.shape}")

    D = features.shape[1]
    sequences = []

    for start in range(0, len(features) - SEQ_LENGTH + 1, STRIDE):
        clip = features[start:start + SEQ_LENGTH]
        sequences.append(clip.reshape(SEQ_LENGTH, D))

    if not sequences:
        raise ValueError("Video is shorter than 30 detected frames.")

    return np.asarray(sequences, dtype=np.float32)


def export_unity_csv(motion, output_path):

    rows = []
    T, n_bones, _ = motion.shape

    for t in range(T):
        for b in range(n_bones):
            x, y, z = motion[t, b]
            rows.append([t, b, float(x), float(y), float(z), 1.0])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame", "landmark",
            "x", "y", "z", "visibility"
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Unity CSV saved: {output_path}")


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Load class labels
    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)

    id_to_label = {v: k for k, v in labels.items()}

  
    motion = load_raw_keypoints(INPUT_PATH)

  
    features = extract_custom_features(motion)
    sequences = create_sequences(features)

    input_size = int(np.prod(sequences.shape[1:]))
    model = ActionMLP(input_size=input_size, num_classes=len(labels)).to(device)
    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=device, weights_only=True)
    )
    model.eval()

    X = torch.from_numpy(sequences).to(device)


    with torch.no_grad():
        logits = model(X)
        probabilities = torch.softmax(logits, dim=1)


    avg_probabilities = probabilities.mean(dim=0)

    predicted_id = avg_probabilities.argmax().item()
    predicted_label = id_to_label[predicted_id]

    print(f"\nInput: {INPUT_PATH.name}")
    print(f"Frames: {len(motion)}")
    print(f"Sequences: {len(sequences)}")

    print("\nPrediction probabilities:")
    for i, probability in enumerate(avg_probabilities):
        print(f"  {id_to_label[i]}: {probability.item():.4f}")

    print(f"\nPredicted action: {predicted_label}")


    OUTPUT_PATH = (
        ROOT / "data" / "output" /
        f"{INPUT_PATH.stem}_{predicted_label}.csv"
    )


    corrected_motion = create_height_corrected_target(motion)


    export_unity_csv(corrected_motion, OUTPUT_PATH)

  
    vis = PoseViser(fps=30)

    vis.server.gui.add_text(
        "Predicted Action",
        initial_value=predicted_label,
        disabled=True
    )

    vis.server.gui.add_number(
        "Confidence",
        initial_value=float(avg_probabilities[predicted_id].item()),
        disabled=True
    )

    vis.play_sequence(corrected_motion)


if __name__ == "__main__":
    main()
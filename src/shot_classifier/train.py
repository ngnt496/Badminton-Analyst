"""Train the structured shot classifier on the official ShuttleSet CSV files."""

import argparse
import csv
from pathlib import Path
import random
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.shot_classifier.shot_classifier import (
    CHECKPOINT_FORMAT_VERSION,
    FEATURE_SIZE,
    SHOT_CLASSES,
    ShotClassifierNetwork,
    ShotFeatures,
    encode_features,
)

ENGLISH_LABELS = {
    "short service": "service",
    "long service": "service",
    "smash": "smash",
    "wrist smash": "smash",
    "rush": "smash",
    "clear": "clear",
    "drop": "drop",
    "passive drop": "drop",
    "drive": "drive",
    "driven flight": "drive",
    "back-court drive": "drive",
    "defensive return drive": "drive",
    "net shot": "net shot",
    "return net": "net shot",
    "cross-court net shot": "net shot",
    "push": "net shot",
    "lob": "lob",
    "defensive return lob": "lob",
}

CHINESE_LABELS = {
    "發短球": "service",
    "發長球": "service",
    "殺球": "smash",
    "點扣": "smash",
    "撲球": "smash",
    "長球": "clear",
    "切球": "drop",
    "過度切球": "drop",
    "平球": "drive",
    "小平球": "drive",
    "後場抽平球": "drive",
    "防守回抽": "drive",
    "放小球": "net shot",
    "擋小球": "net shot",
    "勾球": "net shot",
    "推球": "net shot",
    "挑球": "lob",
    "防守回挑": "lob",
}

AREA_COLUMNS = (
    "player_location_area",
    "opponent_location_area",
    "landing_area",
)


def normalize_shot_label(label: str) -> Optional[str]:
    cleaned = label.strip()
    return ENGLISH_LABELS.get(cleaned.casefold(), CHINESE_LABELS.get(cleaned))


def _parse_optional_integer(
    raw_value: Optional[str],
    allowed: Tuple[int, ...],
    column: str,
    file_path: Path,
    row_number: int,
) -> Optional[int]:
    if raw_value is None or not raw_value.strip():
        return None
    try:
        numeric_value = float(raw_value)
    except ValueError as exc:
        raise ValueError(
            f"{file_path}:{row_number}: {column} không phải số: {raw_value!r}"
        ) from exc
    if not np.isfinite(numeric_value) or not numeric_value.is_integer():
        raise ValueError(
            f"{file_path}:{row_number}: {column} phải là số nguyên: {raw_value!r}"
        )
    value = int(numeric_value)
    if value not in allowed:
        raise ValueError(
            f"{file_path}:{row_number}: {column} ngoài miền {allowed}: {value}"
        )
    return value


def _features_from_row(
    row: Dict[str, str],
    file_path: Path,
    row_number: int,
) -> ShotFeatures:
    ball_round_raw = (row.get("ball_round") or "").strip()
    is_serve: Optional[int] = None
    if ball_round_raw:
        try:
            round_num = float(ball_round_raw)
            if np.isfinite(round_num) and round_num.is_integer():
                is_serve = 1 if int(round_num) == 1 else 0
        except ValueError:
            is_serve = None
    return ShotFeatures(
        player_area=_parse_optional_integer(
            row.get(AREA_COLUMNS[0]), tuple(range(1, 17)),
            AREA_COLUMNS[0], file_path, row_number
        ),
        opponent_area=_parse_optional_integer(
            row.get(AREA_COLUMNS[1]), tuple(range(1, 17)),
            AREA_COLUMNS[1], file_path, row_number
        ),
        landing_area=_parse_optional_integer(
            row.get(AREA_COLUMNS[2]), tuple(range(1, 17)),
            AREA_COLUMNS[2], file_path, row_number
        ),
        landing_height=_parse_optional_integer(
            row.get("landing_height"), (1, 2),
            "landing_height", file_path, row_number
        ),
        backhand=_parse_optional_integer(
            row.get("backhand"), (0, 1),
            "backhand", file_path, row_number
        ),
        aroundhead=_parse_optional_integer(
            row.get("aroundhead"), (0, 1),
            "aroundhead", file_path, row_number
        ),
        hit_height=_parse_optional_integer(
            row.get("hit_height"), (1, 2),
            "hit_height", file_path, row_number
        ),
        is_serve=is_serve,
    )


def load_shuttleset(
    dataset_root: Path,
) -> List[Tuple[np.ndarray, int, str]]:
    """Read recognized stroke rows; group IDs are match-folder names."""
    csv_paths = sorted(dataset_root.rglob("set*.csv"))
    if not csv_paths:
        raise FileNotFoundError(
            f"Không tìm thấy set*.csv trong ShuttleSet: {dataset_root}"
        )

    class_to_index = {name: index for index, name in enumerate(SHOT_CLASSES)}
    samples: List[Tuple[np.ndarray, int, str]] = []
    for csv_path in csv_paths:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
            reader = csv.DictReader(csv_file)
            required_columns = {
                "type",
                *AREA_COLUMNS,
                "landing_height",
                "backhand",
                "aroundhead",
            }
            if not reader.fieldnames or not required_columns.issubset(reader.fieldnames):
                continue
            for row_number, row in enumerate(reader, start=2):
                label = normalize_shot_label(row.get("type", ""))
                if label is None:
                    continue
                features = _features_from_row(row, csv_path, row_number)
                samples.append(
                    (
                        encode_features(features),
                        class_to_index[label],
                        csv_path.parent.name,
                    )
                )

    if not samples:
        raise ValueError(
            f"Không có stroke thuộc sáu lớp mục tiêu trong {dataset_root}"
        )
    return samples


def _split_by_match(
    samples: List[Tuple[np.ndarray, int, str]],
    validation_fraction: float,
    seed: int,
) -> Tuple[List[Tuple[np.ndarray, int, str]], List[Tuple[np.ndarray, int, str]]]:
    groups = sorted({sample[2] for sample in samples})
    if len(groups) < 2:
        raise ValueError("Cần ít nhất hai thư mục trận để chia train/validation")
    rng = np.random.default_rng(seed)
    shuffled_groups = list(np.asarray(groups)[rng.permutation(len(groups))])
    validation_count = min(
        len(groups) - 1,
        max(1, int(round(len(groups) * validation_fraction))),
    )
    validation_groups = set(shuffled_groups[:validation_count])
    training = [sample for sample in samples if sample[2] not in validation_groups]
    validation = [sample for sample in samples if sample[2] in validation_groups]
    return training, validation


def _evaluate(
    model: ShotClassifierNetwork,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[float, float, List[int]]:
    confusion = np.zeros((len(SHOT_CLASSES), len(SHOT_CLASSES)), dtype=np.int64)
    model.eval()
    with torch.inference_mode():
        for features, labels in loader:
            predictions = model(features.to(device)).argmax(dim=1).cpu().numpy()
            targets = labels.numpy()
            for target, prediction in zip(targets, predictions):
                confusion[int(target), int(prediction)] += 1

    support = confusion.sum(axis=1)
    recalls = [
        confusion[index, index] / support[index]
        for index in range(len(SHOT_CLASSES))
        if support[index] > 0
    ]
    accuracy = float(np.trace(confusion) / max(1, confusion.sum()))
    balanced_accuracy = float(np.mean(recalls)) if recalls else 0.0
    return accuracy, balanced_accuracy, support.tolist()


def train(
    dataset_root: Path,
    output_path: Path,
    epochs: int = 40,
    batch_size: int = 512,
    learning_rate: float = 0.002,
    validation_fraction: float = 0.2,
    seed: int = 42,
    device_name: str = "auto",
    class_weight_mode: str = "sqrt",
    select_metric: str = "accuracy",
) -> Dict[str, object]:
    if epochs < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("epochs, batch_size và learning_rate phải dương")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction phải nằm giữa 0 và 1")
    if class_weight_mode not in ("none", "sqrt", "inv"):
        raise ValueError("class_weight_mode phải là 'none', 'sqrt' hoặc 'inv'")
    if select_metric not in ("accuracy", "balanced_accuracy"):
        raise ValueError("select_metric phải là 'accuracy' hoặc 'balanced_accuracy'")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Đã chọn CUDA nhưng PyTorch không có CUDA khả dụng")

    samples = load_shuttleset(dataset_root)
    training, validation = _split_by_match(samples, validation_fraction, seed)
    training_labels = np.asarray([sample[1] for sample in training], dtype=np.int64)
    validation_labels = np.asarray(
        [sample[1] for sample in validation],
        dtype=np.int64,
    )
    class_counts = np.bincount(training_labels, minlength=len(SHOT_CLASSES))
    if np.any(class_counts == 0):
        missing_classes = [
            SHOT_CLASSES[index]
            for index, count in enumerate(class_counts)
            if count == 0
        ]
        raise ValueError(
            "Tập train thiếu lớp: " + ", ".join(missing_classes)
            + "; hãy đổi seed/validation_fraction hoặc bổ sung trận."
        )

    train_features = torch.from_numpy(
        np.stack([sample[0] for sample in training]).astype(np.float32)
    )
    train_targets = torch.from_numpy(training_labels)
    validation_features = torch.from_numpy(
        np.stack([sample[0] for sample in validation]).astype(np.float32)
    )
    validation_targets = torch.from_numpy(validation_labels)
    train_loader = DataLoader(
        TensorDataset(train_features, train_targets),
        batch_size=batch_size,
        shuffle=True,
    )
    validation_loader = DataLoader(
        TensorDataset(validation_features, validation_targets),
        batch_size=batch_size,
        shuffle=False,
    )

    model = ShotClassifierNetwork().to(device)
    if class_weight_mode == "none":
        loss_weight = None
    else:
        raw_weights = len(training_labels) / (
            len(SHOT_CLASSES) * class_counts.astype(np.float32)
        )
        if class_weight_mode == "sqrt":
            raw_weights = np.sqrt(raw_weights)
        loss_weight = torch.tensor(raw_weights, dtype=torch.float32, device=device)

    criterion = nn.CrossEntropyLoss(weight=loss_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_selection_score = -1.0
    best_balanced_accuracy = -1.0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_accuracy = 0.0
    best_support: List[int] = []
    for _ in range(epochs):
        model.train()
        for features, labels in train_loader:
            features = features.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(features), labels)
            loss.backward()
            optimizer.step()
        scheduler.step()

        accuracy, balanced_accuracy, support = _evaluate(
            model,
            validation_loader,
            device,
        )
        selection_score = accuracy if select_metric == "accuracy" else balanced_accuracy
        if selection_score > best_selection_score:
            best_selection_score = selection_score
            best_balanced_accuracy = balanced_accuracy
            best_accuracy = accuracy
            best_support = support
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }

    if best_state is None:
        raise RuntimeError("Huấn luyện không tạo được checkpoint")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": CHECKPOINT_FORMAT_VERSION,
            "feature_size": FEATURE_SIZE,
            "classes": list(SHOT_CLASSES),
            "model_state": best_state,
            "validation_accuracy": best_accuracy,
            "validation_balanced_accuracy": best_balanced_accuracy,
            "validation_class_support": best_support,
            "seed": seed,
        },
        output_path,
    )
    return {
        "samples": len(samples),
        "training_samples": len(training),
        "validation_samples": len(validation),
        "validation_accuracy": best_accuracy,
        "validation_balanced_accuracy": best_balanced_accuracy,
        "validation_class_support": best_support,
        "checkpoint": str(output_path),
        "device": str(device),
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train six-class badminton shot classifier from ShuttleSet"
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("weights/shot_classifier.pt"),
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=0.002)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--class-weight", choices=("none", "sqrt", "inv"), default="sqrt")
    parser.add_argument("--select-metric", choices=("accuracy", "balanced_accuracy"), default="accuracy")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    metrics = train(
        dataset_root=args.dataset_root,
        output_path=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
        device_name=args.device,
        class_weight_mode=args.class_weight,
        select_metric=args.select_metric,
    )
    for name, value in metrics.items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()

"""Local photo labels and metrics for the open-source evaluation (ML-07)."""

import csv
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from inspecto_ml.class_mapping import NO_DEFECT
from inspecto_ml.export import Preprocessing, preprocess
from inspecto_ml.metrics import TOP_K, evaluate
from inspecto_ml.taxonomy import SYSTEM_CATEGORY_CODES

LABEL_COLUMNS = {"file", "category", "group", "doubtful", "comment"}
KNOWN_CATEGORIES = SYSTEM_CATEGORY_CODES | {NO_DEFECT}
BOOTSTRAP_REPEATS = 2000


@dataclass(frozen=True)
class PhotoLabel:
    """One photo and its category, object group and review status."""

    file: str
    category: str
    group: str
    doubtful: bool


def _label(row: dict[str, str], line: int) -> PhotoLabel:
    file = row.get("file", "") or ""
    path = PurePosixPath(file)
    category = row.get("category") or ""
    group = (row.get("group") or "").strip()
    doubtful = row.get("doubtful")
    valid_path = (
        bool(path.parts)
        and not path.is_absolute()
        and ".." not in path.parts
        and "\\" not in file
        and ":" not in file
        and path.as_posix() == file
    )
    if (
        None in row
        or not valid_path
        or category not in KNOWN_CATEGORIES
        or not group
        or doubtful not in {"yes", "no"}
    ):
        msg = f"Invalid photo label on line {line}"
        raise ValueError(msg)
    return PhotoLabel(file, category, group, doubtful == "yes")


def read_labels(path: Path) -> list[PhotoLabel]:
    """Read a complete §3.6 label table and reject ambiguous paths and duplicate entries."""
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if set(reader.fieldnames or []) != LABEL_COLUMNS or len(reader.fieldnames or []) != len(
            LABEL_COLUMNS
        ):
            msg = f"Unexpected label columns: {path}"
            raise ValueError(msg)
        labels = [_label(row, line) for line, row in enumerate(reader, 2)]
    if not labels or len({label.file for label in labels}) != len(labels):
        msg = f"Empty label table or duplicate files: {path}"
        raise ValueError(msg)
    return labels


def load_labels(dataset: Path) -> list[PhotoLabel]:
    """Verify that all labels have a real photo and that every photo has a label."""
    labels = read_labels(dataset / "labels.csv")
    root = (dataset / "photos").resolve()
    files = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}
    expected = {label.file for label in labels}
    if files != expected or any(not (root / file).resolve().is_relative_to(root) for file in files):
        msg = f"Photo inventory differs from labels or contains external paths: {dataset}"
        raise ValueError(msg)
    return labels


def photo_batch(dataset: Path, labels: Sequence[PhotoLabel], spec: Preprocessing) -> np.ndarray:
    """Apply EXIF orientation, discard metadata in memory, and return model inputs only."""
    batch = []
    for label in labels:
        with Image.open(dataset / "photos" / label.file) as source:
            image = ImageOps.exif_transpose(source)
            image.info.clear()
            batch.append(preprocess(image, spec))
    return np.stack(batch)


def displayed(probability: np.ndarray, classes: Sequence[str], threshold: float) -> list[str]:
    """Mirror the ml-service ranking, threshold and suppression of the no-defect class."""
    order = np.argsort(-probability)
    best = int(order[0])
    if classes[best] == NO_DEFECT or probability[best] < threshold:
        return []
    return [classes[index] for index in order if classes[index] != NO_DEFECT][:TOP_K]


def prediction_counts(truth: str, predictions: Sequence[list[str]]) -> dict[str, Any]:
    """Count visible suggestions for clean surfaces and defects outside the trained classes."""
    first = Counter(row[0] for row in predictions if row)
    visible = Counter(code for row in predictions for code in row)
    return {
        "category": truth,
        "images": len(predictions),
        "without_suggestions": len(predictions) - first.total(),
        "first_suggestion_counts": dict(first),
        "any_suggestion_counts": dict(visible),
    }


def _macro_f1_interval(
    labels: Sequence[PhotoLabel], predicted: np.ndarray, classes: Sequence[str]
) -> list[float]:
    """Resample object groups within each defect class for a descriptive 95% interval."""
    count = len(classes)
    index = {code: position for position, code in enumerate(classes)}
    groups: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
    for label, estimate in zip(labels, predicted, strict=True):
        stratum = groups[label.category]
        if label.group not in stratum:
            stratum[label.group] = np.zeros((count, count), dtype=np.int64)
        stratum[label.group][index[label.category], estimate] += 1
    rng = np.random.default_rng(2026)
    totals = np.zeros((BOOTSTRAP_REPEATS, count, count), dtype=np.int64)
    for stratum in groups.values():
        matrices = np.stack(list(stratum.values()))
        sampled = rng.integers(len(matrices), size=(BOOTSTRAP_REPEATS, len(matrices)))
        totals += matrices[sampled].sum(axis=1)
    true_positive = np.diagonal(totals, axis1=1, axis2=2)
    denominators = totals.sum(axis=1) + totals.sum(axis=2)
    f1 = np.divide(
        2 * true_positive,
        denominators,
        where=denominators > 0,
        out=np.zeros_like(denominators, dtype=float),
    )
    defect_columns = [position for position, code in enumerate(classes) if code != NO_DEFECT]
    lower, upper = np.quantile(f1[:, defect_columns].mean(axis=1), [0.025, 0.975])
    return [float(lower), float(upper)]


def defect_metrics(
    labels: Sequence[PhotoLabel],
    probabilities: np.ndarray,
    classes: Sequence[str],
    threshold: float,
) -> dict[str, Any]:
    """Raw metrics for the five defects and top-3 coverage as actually shown in Inspecto."""
    defects = [category for category in classes if category != NO_DEFECT]
    indices = [index for index, label in enumerate(labels) if label.category in defects]
    defect_labels = [labels[index] for index in indices]
    truth = [label.category for label in defect_labels]
    scores = probabilities[indices]
    metrics = evaluate(truth, scores, classes, defects)
    shown = [displayed(score, classes, threshold) for score in scores]
    return {
        **metrics,
        "macro_f1_interval_95": _macro_f1_interval(defect_labels, scores.argmax(axis=1), classes),
        "groups_per_class": {
            code: len({label.group for label in labels if label.category == code})
            for code in defects
        },
        "shown_top3_accuracy": float(
            np.mean([code in row for code, row in zip(truth, shown, strict=True)])
        ),
        "without_suggestions": sum(not row for row in shown),
    }

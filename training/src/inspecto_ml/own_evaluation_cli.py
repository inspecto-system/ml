"""Compare the deployed reference and two fine-tuned classifiers on local ML-07 photos."""

import argparse
import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import onnxruntime
import timm
import torch
from torch import nn

from inspecto_ml.class_mapping import NO_DEFECT, load_mapping, predicted_categories
from inspecto_ml.export import Preprocessing, choose_threshold
from inspecto_ml.finetune import RECIPES, Normalisation, predict
from inspecto_ml.finetune_cli import EVAL_SIDE
from inspecto_ml.manifest import load_manifest
from inspecto_ml.own_evaluation import (
    PhotoLabel,
    defect_metrics,
    displayed,
    load_labels,
    photo_batch,
    prediction_counts,
    read_labels,
)
from inspecto_ml.split import Part

log = logging.getLogger("inspecto_ml.own_evaluation")
BATCH_SIZE = 16
CANDIDATES = ("convnext_tiny", "deit_small")


@dataclass(frozen=True)
class Validation:
    """The original validation split and its verified, memory-mapped image cache."""

    images: np.ndarray
    truth: list[str]
    classes: list[str]
    version: str


def load_validation(data: Path) -> Validation:
    """Read only the validation part and verify the cache row order and shape."""
    manifest = load_manifest(data / "splits/split.json")
    entries = manifest.part(Part.VAL)
    name = f"{manifest.version[:12]}-val-{len(entries)}-{EVAL_SIDE}"
    cache = data / "cache/images" / name
    order = json.loads(cache.with_suffix(".json").read_text(encoding="utf-8"))
    images = np.load(cache.with_suffix(".npy"), mmap_mode="r", allow_pickle=False)
    expected_shape = (len(entries), EVAL_SIDE, EVAL_SIDE, 3)
    if (
        order != [entry.uid for entry in entries]
        or images.shape != expected_shape
        or images.dtype != np.uint8
    ):
        msg = "Validation cache does not match the split manifest"
        raise ValueError(msg)
    classes = sorted([*predicted_categories(load_mapping()), NO_DEFECT])
    return Validation(images, [entry.target for entry in entries], classes, manifest.version)


@dataclass(frozen=True)
class EvaluatedModel:
    """A model with the input format and threshold fixed before running ML-07 inference."""

    name: str
    spec: Preprocessing
    validation: dict[str, float]
    threshold: float
    run: Callable[[np.ndarray], np.ndarray]

    def probabilities(self, inputs: np.ndarray) -> np.ndarray:
        """Evaluate bounded batches to keep ONNX and Torch memory use predictable."""
        return np.concatenate(
            [
                self.run(inputs[start : start + BATCH_SIZE])
                for start in range(0, len(inputs), BATCH_SIZE)
            ]
        )


def load_reference(directory: Path, validation: Validation, threads: int) -> EvaluatedModel:
    """Use the ONNX graph and model metadata currently supplied to ml-service."""
    metadata = json.loads((directory / "model.json").read_text(encoding="utf-8"))
    if metadata["classes"] != validation.classes or metadata["splitVersion"] != validation.version:
        msg = "The reference model does not match the validation split or class order"
        raise ValueError(msg)
    prep = metadata["preprocessing"]
    spec = Preprocessing(prep["resize"], prep["crop"], tuple(prep["mean"]), tuple(prep["std"]))
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    session = onnxruntime.InferenceSession(
        str(directory / "model.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name
    return EvaluatedModel(
        metadata["modelVersion"],
        spec,
        metadata["thresholdSearchValMacroF1"],
        metadata["threshold"],
        lambda batch: np.asarray(session.run(None, {input_name: batch})[0]),
    )


def load_weights(name: str, data: Path, validation: Validation) -> tuple[nn.Module, Preprocessing]:
    """Load exactly the trained class order and weights without fetching any pretrained files."""
    recipe = RECIPES[name]
    report_path = data / "runs" / f"finetune-{name}.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if (
        report["classes"] != validation.classes
        or report["split_version"] != validation.version
        or report["timm_name"] != recipe.timm_name
    ):
        msg = f"Training report does not match the validation split: {name}"
        raise ValueError(msg)
    model = timm.create_model(
        recipe.timm_name, pretrained=False, num_classes=len(validation.classes)
    )
    path = data / "models/finetuned" / f"{name}.pt"
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    cfg = cast("dict[str, Any]", model.pretrained_cfg)
    spec = Preprocessing(EVAL_SIDE, recipe.crop, tuple(cfg["mean"]), tuple(cfg["std"]))
    return model.eval(), spec


def load_candidate(name: str, data: Path, validation: Validation) -> EvaluatedModel:
    """Calibrate the same validation metric used for the deployed model."""
    model, spec = load_weights(name, data, validation)
    log.info("%s: evaluating %d original validation photos", name, len(validation.truth))
    val = predict(
        model, validation.images, Normalisation(spec.mean, spec.std), batch_size=BATCH_SIZE
    )
    threshold, search = choose_threshold(val, validation.truth, validation.classes, NO_DEFECT)
    log.info("%s: validation threshold %.2f", name, threshold)
    return candidate_with_threshold(name, model, spec, threshold, search)


def candidate_with_threshold(
    name: str, model: nn.Module, spec: Preprocessing, threshold: float, search: dict[str, float]
) -> EvaluatedModel:
    """Use a fine-tuned model with a threshold already fixed on validation."""

    @torch.inference_mode()
    def run(batch: np.ndarray) -> np.ndarray:
        return torch.softmax(model(torch.from_numpy(batch)), dim=1).numpy()

    return EvaluatedModel(name, spec, search, threshold, run)


@dataclass(frozen=True)
class LocalPhotos:
    """Preliminary rows are present only in the current label table."""

    dataset: Path
    pilot: Path
    labels: list[PhotoLabel]
    confirmed: frozenset[PhotoLabel]
    wallpaper: list[PhotoLabel]


def load_photos(dataset: Path, pilot: Path, confirmed: Path) -> LocalPhotos:
    """Check both datasets and prove that the earlier confirmed labels are preserved."""
    labels = load_labels(dataset)
    prior = frozenset(read_labels(confirmed))
    wallpaper = [label for label in load_labels(pilot) if label.category == "WALLPAPER"]
    if not prior.issubset(labels) or not wallpaper:
        msg = "Earlier labels are missing or changed, or the pilot has no wallpaper photos"
        raise ValueError(msg)
    return LocalPhotos(dataset, pilot, labels, prior, wallpaper)


def _responses(
    model: EvaluatedModel, classes: Sequence[str], labels: list[PhotoLabel], scores: np.ndarray
) -> dict[str, Any]:
    return {
        category: prediction_counts(
            category,
            [
                displayed(score, classes, model.threshold)
                for label, score in zip(labels, scores, strict=True)
                if label.category == category and not label.doubtful
            ],
        )
        for category in (NO_DEFECT, "WALLPAPER")
    }


def report(model: EvaluatedModel, photos: LocalPhotos, classes: Sequence[str]) -> dict[str, Any]:
    """Score visible prompts and check how the five preliminary labels change the result."""
    inputs = photo_batch(photos.dataset, photos.labels, model.spec)
    probabilities = model.probabilities(inputs)
    wallpaper = model.probabilities(photo_batch(photos.pilot, photos.wallpaper, model.spec))
    clear = [index for index, label in enumerate(photos.labels) if not label.doubtful]
    confirmed = [index for index in clear if photos.labels[index] in photos.confirmed]
    return {
        "threshold": model.threshold,
        "validation_macro_f1": model.validation["0.0"],
        "validation_macro_f1_at_threshold": model.validation[str(model.threshold)],
        "confirmed": defect_metrics(
            [photos.labels[i] for i in confirmed],
            probabilities[confirmed],
            classes,
            model.threshold,
        ),
        "including_preliminary": defect_metrics(
            [photos.labels[i] for i in clear], probabilities[clear], classes, model.threshold
        ),
        "responses": _responses(
            model,
            classes,
            photos.labels + photos.wallpaper,
            np.concatenate([probabilities, wallpaper]),
        ),
    }


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    """Evaluate one model at a time using local files and report aggregate metrics only."""
    photos = load_photos(args.dataset, args.pilot, args.confirmed_labels)
    validation = load_validation(args.data)
    reference = load_reference(args.reference, validation, args.threads)
    results = {reference.name: report(reference, photos, validation.classes)}
    log.info("%s: local photos evaluated", reference.name)
    for name in CANDIDATES:
        model = load_candidate(name, args.data, validation)
        results[model.name] = report(model, photos, validation.classes)
        log.info("%s: local photos evaluated", model.name)
    return {
        "split_version": validation.version,
        "dataset": photos.dataset.name,
        "photos": len(photos.labels),
        "doubtful": sum(label.doubtful for label in photos.labels),
        "preliminary": len(photos.labels) - len(photos.confirmed),
        "models": results,
    }


def main(argv: list[str] | None = None) -> None:
    """Evaluate local photos and write the JSON report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--confirmed-labels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(args.threads)
    result = build_report(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    log.info("Wrote %s", args.out)


if __name__ == "__main__":
    main()

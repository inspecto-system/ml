"""Export the model selected in ML-07 and verify it before publishing the local artifact."""

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn

from inspecto_ml.class_mapping import NO_DEFECT
from inspecto_ml.export import Preprocessing, check_equivalence, export_onnx
from inspecto_ml.export_cli import MAX_DIFFERENCE, EquivalenceError
from inspecto_ml.finetune import Normalisation, as_input
from inspecto_ml.imagecache import square
from inspecto_ml.own_evaluation import PhotoLabel, load_labels, photo_batch
from inspecto_ml.own_evaluation_cli import CANDIDATES, load_validation, load_weights

CHECK_PER_CLASS = 8
log = logging.getLogger("inspecto_ml.export_finetuned")


class ProbabilityModel(nn.Module):
    """Expose the same probabilities as the fine-tuned model's Python inference."""

    def __init__(self, network: nn.Module) -> None:
        super().__init__()
        self.network = network

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return six class probabilities for each normalized image."""
        return torch.softmax(self.network(images), dim=1)


def _training_batch(dataset: Path, labels: list[PhotoLabel], spec: Preprocessing) -> np.ndarray:
    samples = []
    for label in labels:
        with Image.open(dataset / "photos" / label.file) as source:
            samples.append(square(ImageOps.exif_transpose(source), spec.resize))
    inputs = as_input(np.stack(samples), spec.crop)
    return Normalisation(spec.mean, spec.std).apply(inputs).numpy()


def _check_labels(dataset: Path, classes: list[str]) -> list[PhotoLabel]:
    labels = load_labels(dataset)
    by_class = {
        code: [row for row in labels if row.category == code and not row.doubtful][:CHECK_PER_CLASS]
        for code in classes
    }
    if not all(by_class.values()):
        msg = "Equivalence checks need at least one clear photo per model class"
        raise ValueError(msg)
    return [label for rows in by_class.values() for label in rows]


def export_selected(args: argparse.Namespace) -> None:
    """Export and verify in a staging directory. Publish only a complete model bundle."""
    validation = load_validation(args.data)
    result = json.loads(args.evaluation.read_text(encoding="utf-8"))
    threshold = float(result["models"][args.model]["threshold"])
    if (
        result["split_version"] != validation.version
        or result["dataset"] != args.dataset.name
        or not 0 <= threshold <= 1
    ):
        msg = "Evaluation report has a different split, dataset or an invalid threshold"
        raise ValueError(msg)
    if args.out_dir.exists():
        msg = f"Model directory already exists: {args.out_dir}"
        raise FileExistsError(msg)
    checks = _check_labels(args.dataset, validation.classes)
    network, spec = load_weights(args.model, args.data, validation)
    model = ProbabilityModel(network).eval()
    args.out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out_dir.parent) as temp:
        staging = Path(temp) / "model"
        staging.mkdir()
        path = staging / "model.onnx"
        # ml-service sends one image at a time. This also keeps ConvNeXt's traced shape fixed.
        export_onnx(model, path, spec.crop, dynamic_batch=False)
        equivalence = check_equivalence(
            model,
            path,
            _training_batch(args.dataset, checks, spec),
            photo_batch(args.dataset, checks, spec),
            batch_size=1,
        )
        if equivalence.max_abs_difference >= MAX_DIFFERENCE or equivalence.top1_agreement < 1:
            msg = f"ONNX export is not equivalent: {equivalence}"
            raise EquivalenceError(msg)
        metadata = {
            "modelVersion": f"{args.model.replace('_', '-')}-{validation.version[:8]}",
            "classes": validation.classes,
            "noDefectClass": NO_DEFECT,
            "inputSize": spec.crop,
            "preprocessing": asdict(spec),
            "threshold": threshold,
            "splitVersion": validation.version,
            "equivalence": asdict(equivalence),
        }
        (staging / "model.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        staging.rename(args.out_dir)
    log.info("Exported %s: %s", args.out_dir, equivalence)


def main(argv: list[str] | None = None) -> None:
    """Export one selected fine-tuned model using the validated report threshold."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--model", choices=CANDIDATES, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(args.threads)
    export_selected(args)


if __name__ == "__main__":
    main()

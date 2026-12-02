import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from torch import nn

from inspecto_ml import export_finetuned_cli as export_cli
from inspecto_ml import own_evaluation_cli as cli
from inspecto_ml.export import Preprocessing, preprocess
from inspecto_ml.own_evaluation import displayed, load_labels, photo_batch, read_labels

HEADER = "file,category,group,doubtful,comment\n"
CLASSES = ["CRACK", "MOLD", "NO_DEFECT", "PEELING", "SPALLING", "STAIN"]


def _dataset(root: Path, rows: list[tuple[str, str, str]]) -> Path:
    photos = root / "photos"
    photos.mkdir(parents=True)
    for file, _, _ in rows:
        Image.new("RGB", (40, 30)).save(photos / file)
    table = HEADER + "".join(
        f"{file},{category},{file},{doubtful},\n" for file, category, doubtful in rows
    )
    (root / "labels.csv").write_text(table, encoding="utf-8")
    return root


@pytest.mark.parametrize(
    "rows",
    [
        "../bad.jpg,CRACK,wall,no,\n",
        "bad.jpg,UNKNOWN,wall,no,\n",
        "bad.jpg,CRACK,,no,\n",
        "bad.jpg,CRACK,wall,maybe,\n",
        "bad.jpg,CRACK,wall,no,,unexpected\n",
        "bad.jpg,CRACK,wall,no,\nbad.jpg,STAIN,other,yes,\n",
    ],
)
def test_invalid_labels_are_rejected(tmp_path: Path, rows: str) -> None:
    labels = tmp_path / "labels.csv"
    labels.write_text(HEADER + rows, encoding="utf-8")
    with pytest.raises(ValueError, match=r"label|duplicate"):
        read_labels(labels)


def test_photo_without_label_is_rejected(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path, [("labelled.jpg", "CRACK", "no")])
    Image.new("RGB", (20, 20)).save(dataset / "photos/unlabelled.jpg")
    with pytest.raises(ValueError, match="inventory"):
        load_labels(dataset)


def test_inputs_apply_exif_orientation(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path, [("crack.png", "CRACK", "no")])
    source = Image.new("RGB", (8, 8), "blue")
    source.paste("red", (0, 0, 4, 8))
    exif = source.getexif()
    exif[274] = 6
    source.save(dataset / "photos/crack.png", exif=exif)
    spec = Preprocessing(8, 8)
    expected = preprocess(source.transpose(Image.Transpose.ROTATE_270), spec)
    np.testing.assert_array_equal(photo_batch(dataset, load_labels(dataset), spec)[0], expected)


def test_displayed_matches_service_threshold_and_filters_clean_class() -> None:
    assert displayed(np.array([0.3, 0.1, 0.4, 0.1, 0.1, 0]), CLASSES, 0.3) == []
    assert displayed(np.array([0.4, 0.1, 0.2, 0.19, 0.1, 0.01]), CLASSES, 0.5) == []
    assert displayed(np.array([0.5, 0.1, 0.2, 0.19, 0.01, 0]), CLASSES, 0.5) == [
        "CRACK",
        "PEELING",
        "MOLD",
    ]


def test_cli_separates_preliminary_doubtful_and_unmodelled_photos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    previous = [(f"{code}.jpg", code, "no") for code in CLASSES]
    old = _dataset(tmp_path / "old", previous)
    latest = _dataset(
        tmp_path / "latest",
        [*previous, ("new.jpg", "STAIN", "no"), ("doubtful.jpg", "CRACK", "yes")],
    )
    pilot = _dataset(
        tmp_path / "pilot", [("wall.jpg", "WALLPAPER", "no"), ("maybe.jpg", "WALLPAPER", "yes")]
    )
    monkeypatch.setattr(
        cli, "load_validation", lambda _: cli.Validation(np.empty(0), [], CLASSES, "v")
    )

    def run(batch: np.ndarray) -> np.ndarray:
        return np.tile([0.4, 0.1, 0.2, 0.1, 0.1, 0.1], (len(batch), 1))

    def model(name: str) -> cli.EvaluatedModel:
        return cli.EvaluatedModel(name, Preprocessing(16, 16), {"0.0": 0.5, "0.55": 0.6}, 0.55, run)

    monkeypatch.setattr(cli, "load_reference", lambda *_: model("reference"))
    monkeypatch.setattr(cli, "load_candidate", lambda name, *_: model(name))
    output = tmp_path / "report.json"
    cli.main(
        [
            "--data",
            str(tmp_path),
            "--reference",
            str(tmp_path),
            "--dataset",
            str(latest),
            "--pilot",
            str(pilot),
            "--confirmed-labels",
            str(old / "labels.csv"),
            "--out",
            str(output),
            "--threads",
            "1",
        ]
    )
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["photos"] == 8
    assert result["doubtful"] == 1
    assert result["preliminary"] == 2
    assert set(result["models"]) == {"reference", "convnext_tiny", "deit_small"}
    for scores in result["models"].values():
        assert scores["confirmed"]["images"] == 5
        assert scores["including_preliminary"]["images"] == 6
        interval = scores["confirmed"]["macro_f1_interval_95"]
        assert interval == pytest.approx([scores["confirmed"]["macro_f1"]] * 2)
        assert scores["confirmed"]["top3_accuracy"] > 0
        assert scores["confirmed"]["shown_top3_accuracy"] == 0
        assert scores["responses"]["NO_DEFECT"]["without_suggestions"] == 1
        assert scores["responses"]["WALLPAPER"]["without_suggestions"] == 1


def test_export_publishes_the_validation_threshold_and_verified_probabilities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _dataset(tmp_path / "set", [(f"{code}.jpg", code, "no") for code in CLASSES])
    report = tmp_path / "scores.json"
    report.write_text(
        json.dumps(
            {
                "split_version": "test",
                "dataset": "set",
                "models": {"convnext_tiny": {"threshold": 0.4}},
            }
        ),
        encoding="utf-8",
    )
    validation = cli.Validation(np.empty(0), [], CLASSES, "test")
    network = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, len(CLASSES)))
    monkeypatch.setattr(export_cli, "load_validation", lambda _: validation)
    monkeypatch.setattr(export_cli, "load_weights", lambda *_: (network, Preprocessing(18, 16)))
    model = tmp_path / "exported"
    command = [
        "--data",
        str(tmp_path),
        "--dataset",
        str(dataset),
        "--evaluation",
        str(report),
        "--model",
        "convnext_tiny",
        "--out-dir",
        str(model),
        "--threads",
        "1",
    ]
    export_cli.main(command)
    assert (model / "model.onnx").stat().st_size > 0
    metadata = json.loads((model / "model.json").read_text(encoding="utf-8"))
    assert metadata["threshold"] == pytest.approx(0.4)
    assert metadata["equivalence"]["images"] == len(CLASSES)
    assert metadata["equivalence"]["top1_agreement"] == pytest.approx(1.0)
    assert metadata["equivalence"]["max_abs_difference"] < 1e-3
    with pytest.raises(FileExistsError, match="already exists"):
        export_cli.main(command)

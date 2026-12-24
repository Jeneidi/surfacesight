from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from scripts import train
from src.pipeline import binary_f1, list_samples, split_samples


ROOT = Path(__file__).resolve().parents[1]
RESULTS = json.loads((ROOT / "site/data/results.json").read_text())
METRICS = RESULTS["metrics"]


def test_metric_math() -> None:
    assert binary_f1([0, 1, 1, 0], [0, 1, 0, 0]) == 2 / 3


def test_split_has_no_filename_overlap() -> None:
    manifest = RESULTS["split"]
    paths = manifest["train_paths"] + manifest["holdout_paths"]
    paths.sort(key=lambda p: ("/test/" in p, p))
    samples = [{"path": p, "label": int("/good/" not in p)} for p in paths]
    training, holdout = split_samples(samples, manifest["seed"])
    assert [s["path"] for s in training] == manifest["train_paths"]
    assert [s["path"] for s in holdout] == manifest["holdout_paths"]


def test_recorded_manifest_has_no_leakage() -> None:
    manifest = RESULTS["split"]
    training, holdout = manifest["train_paths"], manifest["holdout_paths"]
    assert len(training) == RESULTS["dataset"]["train_images"] == 233
    assert len(holdout) == RESULTS["dataset"]["holdout_images"] == 59
    assert len(set(training + holdout)) == RESULTS["dataset"]["images"] == 292


def test_partial_dataset(monkeypatch) -> None:
    monkeypatch.setattr(Path, "glob", lambda path, pattern: [path / "000.png"])
    monkeypatch.setattr(Path, "iterdir", lambda path: iter([]))
    with pytest.raises(ValueError, match="incomplete"):
        list_samples(ROOT)


def test_int8_onnx_agrees_with_pytorch_on_fixed_sample() -> None:
    logits = RESULTS["logits"]
    a, b = np.array([logits[name][0] for name in ("pytorch", "onnx_int8")], dtype=np.float32)
    assert np.max(np.abs(a - b)) == METRICS["onnx_max_abs_diff"] <= METRICS["onnx_logit_tolerance"]
    assert a.argmax() == b.argmax()
    assert METRICS["onnx_fixed_sample_prediction_agrees"] is True
    assert RESULTS["benchmark"]["input_shape"] == [1, 3, 128, 128]


def test_published_scores() -> None:
    paths = RESULTS["split"]["holdout_paths"]
    labels = np.array(["/good/" not in p for p in paths])
    assert labels.sum() == 13
    assert [m["path"].split("/test/")[1] for m in RESULTS["misclassified"]] == ["broken_small/005.png"]
    assert set(RESULTS["logits"]) == {"pytorch", "onnx_fp32", "onnx_int8"}
    baseline = train.baseline_predictions(np.array(RESULTS["baseline_scores"]))
    assert binary_f1(labels, baseline) == METRICS["baseline_f1"]
    assert sum(baseline & labels) == 10
    assert not baseline[~labels].any()
    for name, logits in RESULTS["logits"].items():
        assert np.shape(logits) == (59, 2)
        assert np.isfinite(logits).all()
        predictions = np.argmax(logits, axis=1)
        metric = {"pytorch": "finetuned", "onnx_fp32": "fp32", "onnx_int8": "int8"}[name]
        assert binary_f1(labels, predictions) == METRICS[metric + "_f1"]
        assert [paths[i] for i in np.flatnonzero(labels != predictions)] == [m["path"] for m in RESULTS["misclassified"]]
    for item in RESULTS["demo"]:
        i = item["id"]
        assert (ROOT / "site" / item["image"]).is_file()
        assert (item["actual"] == "defective") == labels[i]
        probs = torch.softmax(torch.tensor(RESULTS["logits"]["pytorch"][i]), dim=0)
        assert (item["predicted"] == "defective") == probs.argmax().item()
        assert item["confidence"] == pytest.approx(probs.max().item())


def test_published_labels() -> None:
    html = (ROOT / "site/index.html").read_text().lower()
    js = (ROOT / "site/app.js").read_text()
    assert "accuracy score" not in html
    assert "<th>defect f1</th>" in html
    assert "model not trained on bottles" not in js
    assert "MiB" in js
    readme = (ROOT / "README.md").read_text()
    for key in ("baseline_f1", "finetuned_f1", "fp32_f1", "int8_f1"):
        assert f'{METRICS[key]:.3f}' in readme
        assert f'{METRICS[key]:.3f}' in html
    for key in ("pytorch_model_bytes", "onnx_fp32_bytes", "onnx_int8_bytes"):
        assert f'{METRICS[key]:,}' in readme


def test_paired_timings() -> None:
    readme = (ROOT / "README.md").read_text()
    runs = RESULTS["benchmark"]
    assert runs["threads"] == 2
    assert set(runs["times_ns"]) == {"pytorch", "onnx_fp32", "onnx_int8"}
    for name, values in runs["times_ns"].items():
        times = np.array(values)
        assert times.shape == (6, 59)
        assert (times > 0).all()
        median = np.median(times) / 1e6
        assert median == METRICS[name + "_latency_ms_median"]
        passes = np.median(times, axis=1) / 1e6
        assert f"{median:.2f} ms | {passes.min():.2f} to {passes.max():.2f} ms" in readme
    assert np.all(np.median(runs["times_ns"]["onnx_int8"], axis=1) <
                  np.median(runs["times_ns"]["onnx_fp32"], axis=1))


def test_equal_threads(monkeypatch) -> None:
    session = Mock()
    monkeypatch.setattr(train.ort, "InferenceSession", session)
    train.cpu_session(Path("model.onnx"))
    assert session.call_args.kwargs["sess_options"].intra_op_num_threads == train.THREADS == 2


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_invalid_logits(bad) -> None:
    with pytest.raises(ValueError, match="logits"):
        train.check_logits(np.array([[bad, 0.0]]))
    with pytest.raises(ValueError, match="baseline"):
        train.baseline_predictions(np.array([0.5, bad]))


def test_incomplete_download(monkeypatch) -> None:
    from scripts import download_data

    monkeypatch.setattr(download_data, "fetch", lambda url: b"[]")
    with pytest.raises(ValueError, match="292"):
        download_data.main()


def test_same_inputs() -> None:
    model, fp32, int8 = Mock(), Mock(), Mock()
    int8.get_inputs.return_value = [Mock(shape=[1, 3, 128, 128])]
    model.return_value = torch.tensor([[1., 2.]])
    fp32.run.return_value = int8.run.return_value = [np.array([[1., 2.]])]
    images = [torch.tensor([i]) for i in range(7)]
    _, timings = train.benchmark(model, fp32, int8, images)
    expected = list(range(5)) + list(range(7)) * 6
    assert [call.args[0].item() for call in model.call_args_list] == expected
    for session in (fp32, int8):
        assert [call.args[1]["input"].item() for call in session.run.call_args_list] == expected
    assert all(np.shape(rows) == (6, 7) for rows in timings["times_ns"].values())

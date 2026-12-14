"""Shared scoring, immutable report bytes, and evidence verification."""
from __future__ import annotations

from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RULES_FILE = HERE / "rules.json"
REPORT_SCHEMA = "flood_site_model_selection_v1"


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False,
                       allow_nan=False) + "\n").encode("utf-8")


def read_json(path):
    return json.loads(path.read_bytes())


def hash_bytes(value):
    return sha256(value).hexdigest()


def hash_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def file_record(path):
    return {"path": str(path.relative_to(ROOT)), "sha256": hash_file(path)}


def source_snapshot():
    files = sorted(HERE.glob("*.py")) + sorted((HERE / "contracts").glob("*.sol"))
    return [file_record(path) for path in [RULES_FILE, HERE / "foundry.toml", *files]]


def write_atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        try:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(stream.name, path)
        finally:
            Path(stream.name).unlink(missing_ok=True)


def save_json(path, value):
    write_atomic(path, lambda stream: stream.write(json_bytes(value)))


def evaluate_arrays(arrays, models, rules, phase):
    leads = np.asarray(rules["lead_minutes"])
    expected = {"issue_index", "target_index", "observed_mm", "valid"}
    expected.update(f"forecast_{model}_mm" for model in models)
    if set(arrays) != expected:
        raise ValueError("Evidence fields do not match the registered model roster")
    issue, target = arrays["issue_index"], arrays["target_index"]
    actual, mask = arrays["observed_mm"], arrays["valid"]
    shape = (len(issue), len(leads))
    period = rules[f"{phase}_period"]
    origin = np.datetime64(rules["timeline_origin"], "m")
    left, right = ((np.datetime64(day, "m") - origin) // np.timedelta64(5, "m")
                   for day in period)
    starts = issue - (rules["context_steps"] - 1)
    if (issue.ndim != 1 or issue.dtype.kind not in "iu" or np.any(np.diff(issue) <= 0)
            or target.shape != shape or target.dtype.kind not in "iu"
            or not np.array_equal(target, issue[:, None] + leads // 5)
            or (len(issue) and (starts[0] < left or target[-1, -1] >= right))
            or np.any((starts - left) % rules["stride"] != 0)
            or actual.shape != shape or mask.shape != shape or mask.dtype != np.bool_
            or not np.all(np.isfinite(actual[mask]))):
        raise ValueError("Invalid evidence timestamps, mask, or observed levels")

    counts = mask.sum(axis=0)
    scored = {}
    for model in models:
        forecast = arrays[f"forecast_{model}_mm"]
        if forecast.shape != shape or forecast.dtype.kind != "f":
            raise ValueError(f"Invalid forecast array for {model}")
        provided = np.isfinite(forecast) & mask
        per_lead = []
        for column, lead in enumerate(leads):
            valid_count = int(counts[column])
            provided_count = int(provided[:, column].sum())
            rmse = None
            if valid_count and provided_count == valid_count:
                good = mask[:, column]
                error = forecast[good, column].astype(np.float64) - actual[good, column]
                rmse = float(np.sqrt(np.mean(error ** 2)))
            per_lead.append({"minutes": int(lead), "valid_count": valid_count,
                             "provided_count": provided_count,
                             "coverage": provided_count / valid_count if valid_count else None,
                             "rmse_mm": rmse})
        values = [row["rmse_mm"] for row in per_lead]
        average = float(np.mean(values)) if all(value is not None for value in values) else None
        scored[model] = {"leads": per_lead, "mean_rmse_mm": average}
    status = ("insufficient_observations" if not counts.all()
              else "complete" if all(row["mean_rmse_mm"] is not None for row in scored.values())
              else "incomplete_predictions")
    return {"window_count": len(issue), "status": status, "models": scored}


def choice(scores, order):
    if scores["status"] != "complete":
        raise ValueError(f"Cannot choose a model with status {scores['status']}")
    values = scores["models"]
    winner = min(order, key=lambda model: values[model]["mean_rmse_mm"])
    best = values[winner]["mean_rmse_mm"]
    return {"model": winner, "tied_models": [model for model in order
                                            if values[model]["mean_rmse_mm"] == best]}


def save_report(directory, phase, report, arrays):
    report_file = directory / f"{phase}.json"
    if report_file.exists():
        raise FileExistsError(report_file)
    evidence_file = directory / f"{phase}_windows.npz"
    write_atomic(evidence_file, lambda stream: np.savez_compressed(stream, **arrays))
    report["evidence_sha256"] = hash_file(evidence_file)
    save_json(report_file, report)
    return report


def check_report(directory, phase, experiment, sensor, rules, rules_hash, expected_hash=None):
    path = directory / f"{phase}.json"
    raw = path.read_bytes()
    digest = hash_bytes(raw)
    if expected_hash is not None and digest != expected_hash:
        raise ValueError(f"On-chain {phase} report hash does not match {path.name}")
    report = json.loads(raw)
    if (report["schema"], report["phase"], report["experiment"], report["sensor"],
            report["rule_sha256"]) != (REPORT_SCHEMA, phase, experiment, sensor, rules_hash):
        raise ValueError("Report does not match the requested experiment, sensor, phase, and rules")
    models = rules["candidate_order"] if phase == "validation" else [report["selection"]["model"]]
    if set(report["candidates"]) != set(models):
        raise ValueError("Candidate roster changed")
    for model, candidate in report["candidates"].items():
        if candidate["model"] != model:
            raise ValueError("Model version payload has a different name")
        payload = {key: value for key, value in candidate.items() if key != "version_sha256"}
        if hash_bytes(json_bytes(payload)) != candidate["version_sha256"]:
            raise ValueError(f"Changed model version metadata for {model}")
    evidence = directory / f"{phase}_windows.npz"
    if hash_file(evidence) != report["evidence_sha256"]:
        raise ValueError(f"{evidence.name} differs from the registered evidence")
    with np.load(evidence, allow_pickle=False) as saved:
        scores = evaluate_arrays(saved, models, rules, phase)
    if scores != report["scores"] or scores["status"] != "complete":
        raise ValueError(f"Cannot reproduce the submitted {phase} scores")
    if phase == "validation":
        selected = choice(scores, models)
        selected["model_version"] = report["candidates"][selected["model"]]["version_sha256"]
        if report["selection"] != selected:
            raise ValueError("Independent model selection differs from the reported selection")
    return report, digest

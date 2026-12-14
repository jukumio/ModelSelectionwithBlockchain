"""Read one phase of one site and infer with the existing trained models."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

from .evidence import ROOT, file_record, hash_bytes, hash_file, json_bytes, read_json, resolve_source


@dataclass
class Candidate:
    version: dict
    config: dict | None = None
    manifest: dict | None = None
    checkpoint: Path | None = None


def version_record(value):
    return {**value, "version_sha256": hash_bytes(json_bytes(value))}


def get_candidate(model, rules):
    if model == "persistence":
        return Candidate(version_record({
            "model": model, "rule": "repeat the last observed water level in mm for all six leads",
            "implementation": file_record(Path(__file__).resolve()),
        }))
    item = rules["checkpoints"][model]
    folder = resolve_source(Path(rules["checkpoint_root"]) / item["directory"])
    manifest_path = folder / "run_manifest.json"
    manifest = read_json(manifest_path)
    completion_path = folder / "completion.json"
    completion = read_json(completion_path)
    config = manifest["config"]
    # The run's completion record pins the checkpoint bytes; its own hash enters the model version.
    if (not completion["complete"]
            or manifest["compatibility_sha256"] != completion["compatibility_sha256"]
            or config["family"] != model or config["cohort"] != "unique155"
            or config["static_slot_order"] != "source_selected_order"
            or config["training_period"] != rules["training_period"]):
        raise ValueError(f"{model}: completed run receipt differs from the registered checkpoint")
    source_paths = {
        "cnn_lstm": ("scripts/cnn-lstm/conv1d_lstm_baseline/model.py",),
        "chronos2": ("TSFM/models/Chronos2/chronos_static_cohorts/model.py",
                     "TSFM/core/new_graph/models.py", "TSFM/core/static_controls/models.py"),
    }
    implementation = []
    for source in source_paths[model]:
        receipt = {"path": source, "sha256": manifest["code_sha256"][source]}
        checked_source(receipt)
        implementation.append(receipt)
    version = version_record({
        "model": model, "checkpoint_path": str((folder / "best.pt").relative_to(ROOT)),
        "checkpoint_sha256": completion["best_checkpoint_sha256"],
        "training_manifest": file_record(manifest_path),
        "training_completion": file_record(completion_path),
        "training_checkpoint": completion.get("best_epoch", completion.get("best_step")),
        "checkpoint_unit": "epoch" if model == "cnn_lstm" else "update",
        "precision": rules["precision"],
        "implementation": implementation,
    })
    return Candidate(version, config, manifest, folder / "best.pt")


def input_contract(candidate, sensor):
    config, manifest = candidate.config, candidate.manifest
    normalization = manifest["normalization_record"]
    try:
        index = normalization["sensor_ids"].index(sensor)
    except ValueError as exc:
        raise ValueError(f"{sensor} is outside the trained unique155 cohort") from exc
    data = manifest["data_contract"]
    parent = data["parent_full188_data"]
    return {
        "cache": config["dynamic_cache_dir"], "starts_root": config["stride1_root"],
        "static_table": {key: parent["static_input_receipts"]["static_features"][key]
                         for key in ("path", "sha256")},
        "static_columns": data["static_feature_columns"],
        "dynamic_metadata_sha256": parent["metadata"]["sha256"],
        "aws_station": data["aws_station_by_sensor"][sensor],
        "normalization": {key: normalization[key][index] for key in (
            "delta_mean", "delta_std", "water_train_min_mm", "water_ratio_scale_mm"
        )},
    }


def checked_source(record):
    path = resolve_source(record["path"])
    if hash_file(path) != record["sha256"]:
        raise ValueError(f"Source differs from the training manifest: {path.name}")
    return path


def take_phase(path, first, last, column=None):
    values = np.load(path, mmap_mode="r", allow_pickle=False)
    selected = values[first:last] if column is None else values[first:last, column]
    if selected.shape != (last - first,) or selected.dtype != np.float32:
        raise ValueError(f"Expected FP32 timeline in {path.name}")
    return selected


def array_record(path, values, first):
    return {
        "path": str(path.relative_to(ROOT)), "first_timeline_index": first,
        "count": len(values), "dtype": values.dtype.str,
        "slice_sha256": hash_bytes(values.tobytes(order="C")),
    }


class SiteWindows:
    def __init__(self, contract, sensor, phase, rules):
        self.context = rules["context_steps"]
        self.leads = np.asarray(rules["lead_minutes"], dtype=np.int64) // 5
        origin = np.datetime64(rules["timeline_origin"], "m")
        first, last = (int((np.datetime64(day, "m") - origin) // np.timedelta64(5, "m"))
                       for day in rules[f"{phase}_period"])
        self.offset = first - 1  # The first input difference needs the preceding observation.
        cache = resolve_source(contract["cache"])
        metadata = checked_source({"path": str(cache / "metadata.json"),
                                   "sha256": contract["dynamic_metadata_sha256"]})
        starts_root = resolve_source(contract["starts_root"])
        split = "valid" if phase == "validation" else "test"
        starts_path = starts_root / split / f"{sensor}_{split}_starts.npy"
        starts = np.load(starts_path, allow_pickle=False)
        if (starts.ndim != 1 or starts.dtype.kind not in "iu" or np.any(np.diff(starts) <= 0)
                or (len(starts) and (starts[0] < first or starts[-1] + self.context + self.leads[-1] > last))):
            raise ValueError("Saved starts do not belong to the requested year in chronological order")
        self.calendar_starts = starts[(starts - first) % rules["stride"] == 0]

        dynamic_path = cache / f"{sensor}.npy"
        rain_sidecar = cache / f"{sensor}_rn15_scaled.npy"
        rain_path = rain_sidecar if rain_sidecar.is_file() else dynamic_path
        self.ratios = take_phase(dynamic_path, self.offset, last, column=0)
        self.rain = take_phase(rain_path, self.offset, last,
                               column=1 if rain_path == dynamic_path else None)
        quality_path = cache / f"{sensor}_quality.npz"
        with np.load(quality_path, allow_pickle=False) as quality:
            observed = quality["observed"][self.offset:last]
        if observed.shape != self.ratios.shape or observed.dtype != np.bool_:
            raise ValueError("Observed water-level quality flags disagree with the cached timeline")

        positions = self.calendar_starts - self.offset
        water_ok = observed & np.isfinite(self.ratios)
        rain_ok = np.isfinite(self.rain)
        water_invalid = np.r_[0, np.cumsum(~water_ok)]
        rain_invalid = np.r_[0, np.cumsum(~rain_ok)]
        usable = ((water_invalid[positions + self.context] == water_invalid[positions - 1])
                  & (rain_invalid[positions + self.context] == rain_invalid[positions]))
        starts = self.calendar_starts[usable]
        issue = starts + self.context - 1
        targets = issue[:, None] + self.leads
        valid = water_ok[targets - self.offset]
        has_target = valid.any(axis=1)
        self.starts = starts[has_target]
        self.issue = issue[has_target]
        self.target = targets[has_target]
        self.valid = valid[has_target]
        scalars = contract["normalization"]
        self.mean, self.std, self.minimum, self.scale = (np.float32(scalars[key]) for key in (
            "delta_mean", "delta_std", "water_train_min_mm", "water_ratio_scale_mm"))
        if not np.isfinite([self.mean, self.std, self.minimum, self.scale]).all() or min(self.std, self.scale) <= 0:
            raise ValueError("Invalid retained delta/window normalizers")

        static_path = checked_source(contract["static_table"])
        with static_path.open(encoding="utf-8-sig", newline="") as stream:
            rows = [row for row in csv.DictReader(stream) if row["sensor_id"] == sensor]
        if len(rows) != 1:
            raise ValueError("Expected one Static23 row for the selected sensor")
        self.static = np.array([rows[0][name] for name in contract["static_columns"]], dtype=np.float32)
        if self.static.shape != (23,) or not np.isfinite(self.static).all():
            raise ValueError("Invalid distance-ordered Static23 values")
        self.record = {
            "calendar_start_count": len(self.calendar_starts),
            "observed_history_count": int(usable.sum()),
            "evaluation_start_count": len(self.starts),
            "first_issue_index": int(self.issue[0]) if len(self.issue) else None,
            "last_issue_index": int(self.issue[-1]) if len(self.issue) else None,
            "saved_starts": file_record(starts_path),
            "cache_metadata": file_record(metadata),
            "static_table": file_record(static_path),
            "water_ratio": array_record(dynamic_path, self.ratios, self.offset),
            "rainfall": array_record(rain_path, self.rain, self.offset),
            "observed_flag": array_record(quality_path, observed, self.offset),
            "normalization": scalars,
            "static_values": dict(zip(contract["static_columns"], map(float, self.static))),
            "aws_station": contract["aws_station"],
        }

    def evidence(self):
        observed = self.ratios[self.target - self.offset] * self.scale + self.minimum
        return {"issue_index": self.issue, "target_index": self.target,
                "observed_mm": np.where(self.valid, observed, np.float32(np.nan)),
                "valid": self.valid}

    def dynamic(self, start):
        history = (start - self.offset)[:, None] + np.arange(-1, self.context)
        delta = (np.diff(self.ratios[history], axis=1) - self.mean) / self.std
        return np.stack((delta, self.rain[history[:, 1:]]), axis=-1)


def load_model(candidate, device):
    if hash_file(candidate.checkpoint) != candidate.version["checkpoint_sha256"]:
        raise ValueError("Saved best checkpoint bytes differ from the frozen candidate")
    tsfm = ROOT / "TSFM"
    for folder in ("core", "models/CNN_LSTM", "models/Chronos2"):
        path = str(tsfm / folder)
        if path not in sys.path:
            sys.path.insert(0, path)
    import torch

    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("Use a visible CUDA device with native BF16 to reproduce the candidate path")
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError("Selected CUDA device does not support native BF16")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    manifest = candidate.manifest
    saved = torch.load(candidate.checkpoint, map_location="cpu", weights_only=True)
    for key in ("compatibility_sha256", "config", "model_config", "normalization_record"):
        if saved[key] != manifest[key]:
            raise ValueError(f"Checkpoint {key} does not match its training manifest")
    if candidate.config["family"] == "cnn_lstm":
        from cnn_lstm_diameter_groups.trainer import _build_model as build
    else:
        from chronos_static_cohorts.model import build_model as build
    model, model_config = build(candidate.config)
    if json_bytes(model_config) != json_bytes(saved["model_config"]):
        raise ValueError("Current model implementation does not match the trained architecture record")
    model.load_state_dict(saved["model_state_dict"], strict=True)
    return model.to(device).eval()


def forecasts(candidate, windows, device_name, batch_size):
    anchors = windows.ratios[windows.issue - windows.offset]
    if candidate.version["model"] == "persistence":
        return np.repeat((anchors * windows.scale + windows.minimum)[:, None], len(windows.leads), axis=1)
    result = np.empty(windows.valid.shape, dtype=np.float32)
    if not len(anchors):
        return result
    import torch

    device = torch.device(device_name)
    model = load_model(candidate, device)
    static = torch.as_tensor(windows.static, device=device)
    with torch.inference_mode():
        for left in range(0, len(anchors), batch_size):
            right = min(left + batch_size, len(anchors))
            dynamic = torch.as_tensor(windows.dynamic(windows.starts[left:right]), device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = model(dynamic, static.expand(right - left, -1))
            if z.shape != (right - left, len(windows.leads)):
                raise ValueError("Candidate must return all six standardized delta predictions")
            delta = z.float() * float(windows.std) + float(windows.mean)
            anchor = torch.as_tensor(anchors[left:right], device=device)
            ratio = anchor[:, None] + delta.cumsum(dim=1)
            result[left:right] = (ratio * float(windows.scale) + float(windows.minimum)).cpu().numpy()
    return result

"""Deploy, select, test, and review an existing-model site replay."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import re
import sys

from .evidence import (
    REPORT_SCHEMA, ROOT, RULES_FILE, check_report, choice, evaluate_arrays, hash_bytes, read_json,
    json_bytes, save_json, save_report, source_snapshot,
)


class InsufficientObservations(ValueError):
    """A lead had no observations under the frozen evaluation mask."""

    def __init__(self, phase):
        self.phase = phase
        super().__init__(f"Insufficient observations during {phase}. See {phase}_failure.json.")


@contextmanager
def site_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def new_report(args, phase, sensor, rules_hash, contract):
    return {"schema": REPORT_SCHEMA, "experiment": args.experiment, "phase": phase,
            "sensor": sensor, "rule_sha256": rules_hash, "input_contract": contract,
            "code": source_snapshot(),
            "runtime": {"device": args.device, "inference_batch_size": args.batch_size}}


def infer_phase(args, phase, rules, dataset, candidates, directory):
    from .forecasts import forecasts

    terminal = args.command == "showcase"
    if terminal:
        from .showcase import MODEL_LABELS

    arrays = dataset.evidence()
    for name, candidate in candidates.items():
        if terminal:
            print(f"  Running {phase} inference: {MODEL_LABELS[name]}", flush=True)
        try:
            arrays[f"forecast_{name}_mm"] = forecasts(candidate, dataset, args.device, args.batch_size)
        except (ValueError, OSError, RuntimeError) as exc:
            save_json(directory / f"{phase}_failure.json", {
                "status": "prediction_error", "candidate": name, "message": str(exc),
                "data": dataset.record,
            })
            raise
    scores = evaluate_arrays(arrays, list(candidates), rules, phase)
    if scores["status"] != "complete":
        save_json(directory / f"{phase}_failure.json", {"data": dataset.record, "scores": scores})
        if scores["status"] == "insufficient_observations":
            raise InsufficientObservations(phase)
        raise ValueError(f"{scores['status']} — inspect {phase}_failure.json before retrying on the same cohort")
    if any(candidate.config is not None for candidate in candidates.values()):
        import torch

        device = torch.device(args.device)
        runtime = {"torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(device)}
    else:
        runtime = {}
    return arrays, scores, runtime


def checked_selection(args, ledger, key, directory, sensor, rules, rules_hash):
    on_chain = ledger.read_selection(key)
    if on_chain is None:
        raise ValueError("Select and register a model before running the 2025 test")
    report, digest = check_report(directory, "validation", args.experiment, sensor, rules,
                                  rules_hash, on_chain["report_sha256"])
    if (on_chain["experiment"], on_chain["sensor"], on_chain["rule_sha256"],
            on_chain["model_version"]) != (args.experiment, sensor, rules_hash,
                                           report["selection"]["model_version"]):
        raise ValueError("On-chain selection differs from the reproduced winner")
    return report, digest, on_chain


def select(args, ledger, key, directory, sensor, rules, rules_hash):
    on_chain = ledger.read_selection(key)
    if on_chain is not None:
        report, _, registered = checked_selection(args, ledger, key, directory, sensor, rules, rules_hash)
        return {"selection": report["selection"], "validation_scores": report["scores"], "chain": registered}

    if not (directory / "validation.json").exists():
        from .forecasts import SiteWindows, get_candidate, input_contract

        candidates = {model: get_candidate(model, rules) for model in rules["candidate_order"]}
        contract = input_contract(candidates["cnn_lstm"], sensor)
        if contract != input_contract(candidates["chronos2"], sensor):
            raise ValueError("Trained candidates require different preprocessing or scoring inputs")
        report = new_report(args, "validation", sensor, rules_hash, contract)
        site = SiteWindows(contract, sensor, "validation", rules)
        arrays, scores, runtime = infer_phase(args, "validation", rules, site, candidates, directory)
        selected = choice(scores, rules["candidate_order"])
        selected["model_version"] = candidates[selected["model"]].version["version_sha256"]
        report["runtime"].update(runtime)
        report.update({"data": site.record, "scores": scores, "selection": selected,
                       "candidates": {model: item.version for model, item in candidates.items()}})
        save_report(directory, "validation", report, arrays)

    report, digest = check_report(directory, "validation", args.experiment, sensor, rules, rules_hash)
    if report["code"] != source_snapshot():
        raise ValueError("Validation was prepared with different evaluation code. Use its original source or a new experiment.")
    ledger.write_selection(args.experiment, sensor, rules_hash, report["selection"]["model_version"], digest)
    report, _, registered = checked_selection(args, ledger, key, directory, sensor, rules, rules_hash)
    return {"selection": report["selection"], "validation_scores": report["scores"], "chain": registered}


def check_test_against_selection(test_report, validation, selection_record, validation_hash, key):
    selected = validation["selection"]
    expected = {
        "selection": selected,
        "validation_report_sha256": validation_hash,
        "selection_transaction": selection_record["receipt"]["transaction"],
        "selection_id": "0x" + key.hex(),
        "input_contract": validation["input_contract"],
        "code": validation["code"],
        "candidates": {selected["model"]: validation["candidates"][selected["model"]]},
    }
    if any(test_report[field] != value for field, value in expected.items()):
        raise ValueError("2025 report differs from the frozen selection, candidate or execution settings")


def test(args, ledger, key, directory, sensor, rules, rules_hash):
    # The successful chain lookup and independent validation check precede any test input access.
    validation, validation_hash, registration = checked_selection(
        args, ledger, key, directory, sensor, rules, rules_hash)
    if ledger.read_test(key) is not None:
        return review(args, ledger, key, directory, sensor, rules, rules_hash)
    if not (directory / "test.json").exists():
        from .forecasts import SiteWindows, get_candidate, input_contract

        if (source_snapshot() != validation["code"]
                or args.batch_size != validation["runtime"]["inference_batch_size"]):
            raise ValueError("Use the same evaluation code and inference batch size as validation")
        selected = validation["selection"]
        model = selected["model"]
        candidate = get_candidate(model, rules)
        if candidate.version != validation["candidates"][model]:
            raise ValueError("Selected model version no longer resolves to the frozen candidate")
        contract = validation["input_contract"]
        if candidate.config is not None and input_contract(candidate, sensor) != contract:
            raise ValueError("Selected model no longer resolves to the frozen preprocessing contract")
        site = SiteWindows(contract, sensor, "test", rules)
        arrays, scores, runtime = infer_phase(args, "test", rules, site, {model: candidate}, directory)
        report = new_report(args, "test", sensor, rules_hash, contract)
        report["runtime"].update(runtime)
        report.update({"data": site.record, "scores": scores, "selection": selected,
                       "candidates": {model: candidate.version},
                       "selection_id": "0x" + key.hex(), "validation_report_sha256": validation_hash,
                       "selection_transaction": registration["receipt"]["transaction"]})
        save_report(directory, "test", report, arrays)

    report, digest = check_report(directory, "test", args.experiment, sensor, rules, rules_hash)
    check_test_against_selection(report, validation, registration, validation_hash, key)
    ledger.write_test(key, registration["model_version"], digest)
    return review(args, ledger, key, directory, sensor, rules, rules_hash)


def review(args, ledger, key, directory, sensor, rules, rules_hash):
    final = ledger.read_test(key)
    if final is None:
        raise ValueError("No on-chain 2025 report exists for this experiment/site")
    validation, validation_hash, registration = checked_selection(
        args, ledger, key, directory, sensor, rules, rules_hash)
    report, _ = check_report(directory, "test", args.experiment, sensor, rules, rules_hash,
                             final["report_sha256"])
    check_test_against_selection(report, validation, registration, validation_hash, key)
    if final["model_version"] != registration["model_version"]:
        raise ValueError("Registered 2025 model version differs from the selected version")
    before, after = registration["receipt"], final["receipt"]
    if (before["block"], before["transaction_index"]) >= (after["block"], after["transaction_index"]):
        raise ValueError("Registered test did not follow the selection")
    return {"experiment": args.experiment, "sensor": sensor, "selection_id": "0x" + key.hex(),
            "reviewer": ledger.reviewer, "audit": "verified", "selection": validation["selection"],
            "validation_scores": validation["scores"], "test_scores": report["scores"],
            "selection_record": registration, "test_record": final}


def demo(args, ledger, key, directory, sensor, rules, rules_hash):
    sentinel = ledger.key(args.experiment, "__no_selection__")
    missing = ledger.check_rejection(sentinel, bytes([1]) * 32, "SelectionRequired")
    validation = select(args, ledger, key, directory, sensor, rules, rules_hash)
    selected = validation["chain"]
    version = bytes.fromhex(selected["model_version"])
    wrong = ledger.check_rejection(key, bytes([version[0] ^ 1]) + version[1:], "VersionMismatch")
    if args.command == "showcase":
        from .showcase import print_validation

        print_validation(validation, rules["candidate_order"])
    result = test(args, ledger, key, directory, sensor, rules, rules_hash)
    winner = result["selection"]["model"]
    modified = json.loads((directory / "validation.json").read_bytes())
    modified["scores"]["models"][winner]["mean_rmse_mm"] += 1
    modified_bytes = json_bytes(modified)
    if hash_bytes(modified_bytes) == selected["report_sha256"]:
        raise ValueError("Modified report unexpectedly matches the registered hash")
    save_json(directory / "validation_tampered.json", modified)
    result["demonstration"] = {
        "test_before_selection": missing, "wrong_model_version": wrong,
        "original_sha256": selected["report_sha256"], "modified_sha256": hash_bytes(modified_bytes),
        "modified_report_rejected": True,
    }
    save_json(directory / "review.json", result)
    return result


def run_showcase(args, ledger, output, rules, rules_hash):
    from .showcase import (
        cohort_plan, print_case_start, print_roster, print_summary, print_verified,
    )

    experiment_dir = output / args.experiment
    plan_path = experiment_dir / "showcase_cohort.json"
    with site_lock(experiment_dir):
        if not plan_path.is_file():
            print("Drawing sensors using the 2024 observation mask...", flush=True)
        plan = cohort_plan(plan_path, args, rules, rules_hash)
    print_roster(plan)

    rows = []
    for index, case in enumerate(plan["cases"], 1):
        sensor = case["sensor"]
        print_case_start(index, len(plan["cases"]), case)
        directory = experiment_dir / sensor
        key = ledger.key(args.experiment, sensor)
        with site_lock(directory):
            try:
                result = demo(args, ledger, key, directory, sensor, rules, rules_hash)
            except InsufficientObservations as exc:
                print(f"INSUFFICIENT OBSERVATIONS  |  {exc.phase.upper()}", flush=True)
                model, score = None, None
                if exc.phase == "test":
                    validation = read_json(directory / "validation.json")
                    model = validation["selection"]["model"]
                    score = validation["scores"]["models"][model]["mean_rmse_mm"]
                rows.append((sensor, model, score, None, f"Insufficient {exc.phase}"))
            else:
                print_verified(result)
                model = result["selection"]["model"]
                validation_rmse = result["validation_scores"]["models"][model]["mean_rmse_mm"]
                test_rmse = result["test_scores"]["models"][model]["mean_rmse_mm"]
                rows.append((sensor, model, validation_rmse, test_rmse, result["audit"]))
        if args.step:
            input("Press Enter for the next screen... ")
    print_summary(rows, experiment_dir)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("deploy", "select", "test", "review", "demo", "showcase"))
    parser.add_argument("--sensor", action="append", help="Repeat for multiple sites in demo mode.")
    parser.add_argument("--experiment")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/evaluation/site_model_selection")
    parser.add_argument("--rpc", default="http://127.0.0.1:8545")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--count", type=int, default=5, help="Number of sensors for showcase.")
    parser.add_argument("--seed", type=int, default=42, help="Reproducible sensor draw for showcase.")
    parser.add_argument("--min-valid-per-lead", type=int, default=10,
                        help="Minimum 2024 observations per lead for showcase eligibility.")
    parser.add_argument("--step", action="store_true", help="Pause after each showcase case for a screenshot.")
    args = parser.parse_args()
    if args.command == "showcase":
        if (not 1 <= args.count <= 155 or not 0 <= args.seed < 2**32
                or args.min_valid_per_lead < 1):
            parser.error("Showcase requires 1–155 sensors, a nonnegative 32-bit seed and a positive observation minimum")
        if args.sensor:
            parser.error("Showcase draws sensors automatically. Use demo for explicit sensor IDs.")
    if args.step and (args.command != "showcase" or not sys.stdin.isatty()):
        parser.error("--step requires showcase and an interactive terminal")
    if args.experiment is None:
        args.experiment = (f"showcase-s{args.seed}-n{args.count}" if args.command == "showcase"
                           else "site-model-selection-v1")
    if not re.fullmatch(r"[A-Za-z0-9][-A-Za-z0-9_.]{0,31}", args.experiment):
        parser.error("Use an experiment name of 1–32 ASCII letters, digits, dots, hyphens or underscores")
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    if args.command in ("select", "test", "review") and len(args.sensor or []) != 1:
        parser.error("Provide one --sensor for select, test or review")
    if args.command == "demo" and not args.sensor:
        parser.error("Provide at least one --sensor for demo")
    if any(not re.fullmatch(r"[0-9]{2}-[0-9]{4}", sensor) for sensor in args.sensor or []):
        parser.error("Use a sensor identifier of the form NN-NNNN")
    return args


def main():
    args = parse_args()
    from .chain import Ledger

    raw = RULES_FILE.read_bytes()
    rules, rules_hash = json.loads(raw), hash_bytes(raw)
    output = args.output_dir.resolve()
    ledger = Ledger(args.rpc)
    deployment = output / "ledger.json"
    if args.command == "deploy":
        with site_lock(output):
            print(json_bytes(ledger.deploy(deployment)).decode("utf-8"), end="")
        return
    ledger.connect(deployment)
    if args.command == "showcase":
        run_showcase(args, ledger, output, rules, rules_hash)
        return
    actions = {"select": select, "test": test, "review": review, "demo": demo}
    for sensor in args.sensor:
        directory = output / args.experiment / sensor
        key = ledger.key(args.experiment, sensor)
        if args.command == "review":
            result = review(args, ledger, key, directory, sensor, rules, rules_hash)
        else:
            with site_lock(directory):
                result = actions[args.command](args, ledger, key, directory, sensor, rules, rules_hash)
        print(json_bytes({"report_directory": str(directory), **result}).decode("utf-8"), end="", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError) as exc:
        sys.exit(str(exc))

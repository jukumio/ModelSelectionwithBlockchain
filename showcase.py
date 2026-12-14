"""Freeze a reproducible sensor draw and display audited cases in the terminal."""
from __future__ import annotations

import random
import re

from .evidence import read_json, save_json


MODEL_LABELS = {
    "cnn_lstm": "CNN-LSTM",
    "chronos2": "Chronos-2",
    "persistence": "Persistence",
}


def cohort_plan(path, args, rules, rules_hash):
    request = {"experiment": args.experiment, "seed": args.seed, "count": args.count,
               "min_valid_per_lead": args.min_valid_per_lead, "rule_sha256": rules_hash}
    if path.is_file():
        saved = read_json(path)
        cases = saved["cases"]
        sensors = [case["sensor"] for case in cases]
        if (saved["request"] != request or len(cases) != args.count
                or len(set(sensors)) != args.count
                or any(not re.fullmatch(r"[0-9]{2}-[0-9]{4}", sensor) for sensor in sensors)):
            raise ValueError("This experiment has a different frozen sensor draw. Use its original options or another --experiment.")
        return saved

    from .forecasts import SiteWindows, get_candidate, input_contract

    candidates = [get_candidate(model, rules) for model in ("cnn_lstm", "chronos2")]
    memberships = [set(item.manifest["normalization_record"]["sensor_ids"])
                   for item in candidates]
    ordered_sensors = sorted(memberships[0] & memberships[1])
    random.Random(args.seed).shuffle(ordered_sensors)

    cases = []
    for checked, sensor in enumerate(ordered_sensors, 1):
        contract = input_contract(candidates[0], sensor)
        if contract != input_contract(candidates[1], sensor):
            raise ValueError(f"{sensor}: trained candidates require different evaluation inputs")
        windows = SiteWindows(contract, sensor, "validation", rules)
        per_lead = windows.valid.sum(axis=0).tolist()
        if min(per_lead) < args.min_valid_per_lead:
            continue
        cases.append({"sensor": sensor, "validation_windows": len(windows.starts),
                      "validation_valid_per_lead": per_lead})
        if len(cases) == args.count:
            plan = {"request": request, "membership_count": len(ordered_sensors),
                    "checked_count": checked, "cases": cases,
                    "eligibility": "2024 observation counts only"}
            save_json(path, plan)
            return plan
    raise ValueError(f"Only {len(cases)} of {len(ordered_sensors)} sensors met the 2024 minimum "
                     f"of {args.min_valid_per_lead} observations per lead. "
                     "Use a smaller --count or --min-valid-per-lead.")


def print_roster(plan):
    request = plan["request"]
    roster = ", ".join(case["sensor"] for case in plan["cases"])
    print(f"MODEL SELECTION DEMO  |  {request['experiment']}\n"
          f"Seed {request['seed']}  |  {plan['membership_count']} shared sensors  |  "
          f"2024 minimum {request['min_valid_per_lead']} observations per lead\n"
          f"Frozen roster: {roster}", flush=True)


def print_case_start(index, total, case):
    print("\n" + "=" * 78, flush=True)
    print(f"[{index}/{total}] SENSOR {case['sensor']}", flush=True)
    print(f"2024 precheck: {case['validation_windows']:,} eligible windows\n"
          "Starting 2024 validation and selection...", flush=True)


def print_validation(result, order):
    scores = result["validation_scores"]
    chosen = result["selection"]
    winner = MODEL_LABELS[chosen["model"]]
    before = result["chain"]["receipt"]
    leads = scores["models"][order[0]]["leads"]
    print(f"2024 VALIDATION  |  {scores['window_count']:,} windows  |  RMSE (mm)")
    print(f"{'Model':<15}" + "".join(f"{row['minutes']:>7}m" for row in leads) + f"{'Mean':>9}")
    for model in order:
        row = scores["models"][model]
        lead_values = "".join(f"{point['rmse_mm']:>8.2f}" for point in row["leads"])
        marker = " *" if model == chosen["model"] else ""
        print(f"{MODEL_LABELS[model]:<15}{lead_values}{row['mean_rmse_mm']:>9.2f}{marker}")
    if len(chosen["tied_models"]) > 1:
        print("Exact tie resolved by the fixed candidate order.")
    print(f"Selected: {winner}  |  block {before['block']}  |  {before['gas_used']:,} gas\n"
          f"Model version: {chosen['model_version']}\n"
          "Selection confirmed. Starting 2025 test...", flush=True)


def print_verified(result):
    model = result["selection"]["model"]
    scores = result["test_scores"]
    test = scores["models"][model]
    after = result["test_record"]["receipt"]
    checks = result["demonstration"]
    points = "  ".join(f"{row['minutes']}m {row['rmse_mm']:.2f}" for row in test["leads"])
    print(f"2025 TEST  |  {MODEL_LABELS[model]}  |  {scores['window_count']:,} windows\n"
          f"RMSE (mm)  {points}\n"
          f"Mean: {test['mean_rmse_mm']:.2f} mm  |  block {after['block']}  |  {after['gas_used']:,} gas\n"
          f"AUDIT: {result['audit'].upper()}  |  Scores, hashes, version, transaction order\n"
          f"Contract checks: {checks['test_before_selection']['expected_revert']}  /  "
          f"{checks['wrong_model_version']['expected_revert']}\n"
          "Modified report: SHA-256 mismatch", flush=True)


def print_summary(rows, directory):
    print("\n" + "=" * 78)
    print("DEMO SUMMARY  |  Mean RMSE across six lead times (mm)")
    print(f"{'Sensor':<12}{'Selected model':<17}{'2024 RMSE':>10}{'2025 RMSE':>11}  Audit")
    for sensor, model, valid, test, audit in rows:
        validation_rmse = f"{valid:.2f}" if valid is not None else "-"
        test_rmse = f"{test:.2f}" if test is not None else "-"
        label = MODEL_LABELS.get(model, "-")
        print(f"{sensor:<12}{label:<17}{validation_rmse:>10}{test_rmse:>11}  {audit}")
    print(f"Reports: {directory}", flush=True)

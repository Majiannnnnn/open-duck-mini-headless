"""Validate a completed run, export all verified actors, and compare with the fixed gait."""

import argparse
import csv
import json
from pathlib import Path

from miniduck.contract import read_json
from miniduck.inference.export import export_actor
from miniduck.inference.step_study import ROOT, save_csv, study
from miniduck.stepping import review_task, step_robot


def comparison(sources, location, *, baseline, video=False, extended=False):
    location.mkdir(parents=True, exist_ok=False)
    entries = []
    reference_flags = None
    for step, stem in sources:
        dest = location / (f"{step:012d}" if step else "reference")
        report = study(dest, stem, video=video and not extended, extended=extended, baseline=baseline)
        if step and report["checkpoint"] != step:
            raise ValueError("Actor metadata does not match its checkpoint")
        stats = report["summary"]
        with (dest / "cases.csv").open(encoding="utf-8-sig") as stream:
            flags = {int(r["case"]) for r in csv.DictReader(stream) if r["passed"] == "True"}
        if reference_flags is None:
            reference_flags = flags
        entries.append(dict(step=step, source=report["source"], smoke=report["smoke"],
                            cases=stats["cases"], falls=stats["falls"], repeated=stats["repeated"],
                            passed=stats["passed"], gained=len(flags-reference_flags), lost=len(reference_flags-flags),
                            **stats["medians"]))
    save_csv(location / "comparison.csv", entries)
    (location / "comparison.json").write_text(json.dumps(entries, indent=2, allow_nan=False)+"\n")


def review(run, output, video=False, extended=False):
    cfg = read_json(run / "run_config.json")
    progress = read_json(run / "progress.json")
    plan = cfg["expected_checkpoint_steps"]
    checkpoints = progress["checkpoints"]
    if (not progress["complete"] or not progress["budget_complete"] or
            progress["actual_new_actor_samples"] != cfg["ppo"]["num_timesteps"] or
            [item["step"] for item in checkpoints] != plan or not plan or plan[-1] != cfg["ppo"]["num_timesteps"]):
        raise ValueError("The run is incomplete or its saved checkpoints do not match the plan")
    task = review_task(ROOT, cfg["baseline"])
    task["step_control"]["variant"] = cfg["task"]["step_control"]["variant"]
    task["servo_profile"] = read_json(ROOT / "configs/servo_team7.json")
    if cfg["smoke"]:
        task["episode_length"] = 110
    robot = step_robot(read_json(ROOT / "configs/robot.json"), task["step_control"])
    contract = read_json(run / "policy_contract.json")
    if task != cfg["task"] or any(contract.get(k) != v for k,v in robot.items()):
        raise ValueError("Use the matching step task and servo profile")
    output.mkdir(parents=True, exist_ok=False)
    sources = [(0, None)]
    for item in checkpoints:
        step = item["step"]
        checkpoint = run / "checkpoints" / f"{step:012d}"
        if (run / item["path"]).resolve() != checkpoint.resolve():
            raise ValueError(f"Unexpected checkpoint path for step {step}")
        dest = output / "export" / checkpoint.name
        stem = dest / "actor"
        info = export_actor(checkpoint, stem.with_suffix(".onnx"))
        if info["checkpoint_step"] != step:
            raise ValueError("Exported an unexpected training step")
        sources.append((step, stem))
        print(f"Verified {step:,} samples, ONNX max error {info['parity_max_abs_error']:.3g}", flush=True)
    comparison(sources, output / "6s", baseline=cfg["baseline"], video=video)
    if extended:
        comparison(sources, output / "12s", baseline=cfg["baseline"], extended=True)
    print("Smoke check only." if cfg["smoke"] else "Pilot review complete.", output / "6s/comparison.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--video", action="store_true", help="Render a nominal replay per checkpoint")
    parser.add_argument("--extended", action="store_true", help="Also check 12 s on different starts")
    args = parser.parse_args()
    review(args.run, args.output, args.video, args.extended)

"""Paired deterministic startup experiments with one frozen ONNX policy."""

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import mujoco
import numpy as np

from miniduck.contract import read_json
from miniduck.env.model import load_model
from miniduck.env.scene import load_scene
from miniduck.env.servo import ServoProfile
from miniduck.inference.policy import load_policy_bundle
from miniduck.inference.runtime import Runtime
from miniduck.inference.simulate import _rollout, _sole_height

ROOT = Path(__file__).resolve().parents[2]
FRICTIONS = (0.6, 0.5, 0.8, 1.1)
TILTS = ((0, 0), (-2, 0), (2, 0), (0, -4), (0, 4))
DURATION = 6.0
SPEED = 0.04
YAW_LIMIT = 15.0
MIN_CM = 0.5 * SPEED * DURATION * 100


def summarize(rows):
    completed = [r for r in rows if not r["fell"]]
    def median(key, cases):
        return float(np.median([r[key] for r in cases])) if cases else None
    return dict(
        n=len(rows), falls=len(rows)-len(completed),
        over_yaw=sum(r["yaw_cross_s"] is not None for r in rows),
        reached_without_fall=sum(r["forward_cm"] >= MIN_CM for r in completed),
        passed=sum(r["passed"] for r in rows),
        median_forward_cm_no_fall=median("forward_cm", completed),
        median_peak_yaw_deg_no_fall=median("peak_yaw_deg", completed),
        median_peak_lateral_cm_no_fall=median("peak_lateral_cm", completed),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-stem", type=Path, default=Path("fixtures/directional_v4/directional_v4_000524288000"))
    parser.add_argument("--profile", type=Path, default=Path("configs/servo_team7.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    robot = read_json(ROOT / "configs/robot.json")
    task = read_json(ROOT / "configs/task.json")
    profile = read_json(ROOT / args.profile)
    servo = ServoProfile(**profile)
    policy = load_policy_bundle(ROOT / args.policy_stem, robot)
    model, ix = load_model(ROOT / robot["model"], robot)
    scene = load_scene(model, ix)
    clock = Runtime(robot).contract.clock
    phases = task["command"]["start_phases"]
    out = ROOT / args.output
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    with (out / "trace.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case", "mode", "seconds", "forward_cm", "left_cm", "yaw_deg", "phase"])
        for case, (mu, phase, tilt) in enumerate(itertools.product(FRICTIONS, phases, TILTS)):
            model.geom_friction[scene.floor_geom_id, 0] = mu
            for name, response in (("direct", None), ("profile", servo)):
                d = mujoco.MjData(model)
                mujoco.mj_resetDataKeyframe(model, d, ix.home_key_id)
                mujoco.mj_kinematics(model, d)
                d.qpos[2] += task["reset"]["sole_clearance_m"] - _sole_height(d, scene)
                mujoco.mj_forward(model, d)
                rt = Runtime(robot, start_phase=phase)
                traces = []
                result = _rollout(
                    model, d, ix, scene, rt, policy.infer_onnx, np.array([SPEED, 0, 0], np.float32),
                    round(DURATION/clock.control_dt_s), None, servo=response, tilt_deg=tilt,
                    trace=traces, stop_on_fall=True,
                )
                if result["termination_reason"] == "invalid_physics" or not traces or traces[0][-1] != phase:
                    raise RuntimeError(f"Invalid startup {case}, {name}")
                writer.writerows((case, name, round(t, 3), round(x, 6), round(y, 6), round(yaw, 6), p)
                                 for t, x, y, yaw, p in traces)
                cross = next((t for t, _, _, yaw, _ in traces if abs(yaw) > YAW_LIMIT), None)
                t, x, y, _, _ = traces[-1]
                ok = not result["fell"] and cross is None and x >= MIN_CM
                rows.append(dict(
                    case=case, mode=name, friction=mu, phase=phase, roll_deg=tilt[0], pitch_deg=tilt[1],
                    seconds=t, fell=result["fell"], forward_cm=float(x), left_cm=float(y),
                    peak_lateral_cm=float(max(abs(a[2]) for a in traces)), peak_yaw_deg=result["peak_abs_yaw_deg"],
                    yaw_cross_s=cross, passed=bool(ok),
                ))
            if case == 0 or case % 10 == 9:
                print("Pair", case + 1, [(r["mode"], round(r["forward_cm"], 3), round(r["peak_yaw_deg"], 3))
                                         for r in rows[-2:]], flush=True)
    with (out / "cases.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for mode in ("direct", "profile"):
        subset = [r for r in rows if r["mode"] == mode]
        summary[mode] = {
            "all": summarize(subset),
            "no_tilt": summarize([r for r in subset if not (r["pitch_deg"] or r["roll_deg"])]),
            "phase": {p: summarize([r for r in subset if r["phase"] == p]) for p in phases},
            "friction": {mu: summarize([r for r in subset if r["friction"] == mu]) for mu in FRICTIONS},
        }
        print(mode, summary[mode]["all"])
    pairs = list(zip(rows[::2], rows[1::2], strict=True))
    paired = dict(
        both_pass=sum(a["passed"] and b["passed"] for a, b in pairs),
        only_direct=sum(a["passed"] and not b["passed"] for a, b in pairs),
        only_profile=sum(b["passed"] and not a["passed"] for a, b in pairs),
        both_fail=sum(not (a["passed"] or b["passed"]) for a, b in pairs),
    )
    print("Paired", paired)
    paths = ["configs/robot.json", "configs/task.json", robot["model"], "miniduck/inference/servo_study.py",
             "miniduck/inference/simulate.py", "miniduck/inference/runtime.py", "miniduck/env/servo.py"]
    report = dict(
        policy_sha256=policy.onnx_sha256, mujoco_version=mujoco.__version__, numpy_version=np.__version__,
        hashes={path: hashlib.sha256((ROOT/path).read_bytes()).hexdigest() for path in paths},
        profile=profile, duration_s=DURATION, forward_m_s=SPEED, minimum_cm=MIN_CM, yaw_limit_deg=YAW_LIMIT,
        warmup_s=result["warmup_seconds"], tilts_roll_pitch_deg=TILTS, frictions=FRICTIONS, phases=phases,
        summary=summary, paired=paired, cases=rows,
    )
    (out / "study.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()

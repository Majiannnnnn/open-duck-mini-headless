"""Evaluate a fixed reference or an exported step actor on identical starts."""

import argparse
import csv
from itertools import product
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
from miniduck.inference.servo_study import FRICTIONS, TILTS
from miniduck.inference.simulate import _foot_contacts, _recording, _rollout, _sole_height, _sole_heights
from miniduck.stepping import (
    MAX_MIDFOOT_M, MAX_ROOT_M, MAX_YAW_DEG, MIN_FRAMES, MIN_HEIGHT, MIN_SUPPORT,
    BALANCE, FORWARD, SCHEMA, STEADY, review_task, step_command, step_robot, swing_windows, travel_xy,
)

ROOT = Path(__file__).resolve().parents[2]
TICKS = 300
SKIP = 10  # Discard the artificial starting tilt for event counting only.
GATE = dict(max_yaw_deg=MAX_YAW_DEG, max_root_cm=100*MAX_ROOT_M, max_midfoot_cm=100*MAX_MIDFOOT_M, events_per_side=3,
            alternations=5, last_event_s=5., min_height_mm=3., max_knee_limit_fraction=.1)
LONG_GATE = {**GATE, "events_per_side": 7, "alternations": 12, "last_event_s": 11.}
LONG_FRICTIONS = (.55, .68, .9, 1.)
LONG_TILTS = ((0, 0), (-1.5, -3), (-1.5, 3), (1.5, -3), (1.5, 3))


def save_csv(path, records):
    with path.open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def events(lift, dt):
    """Count a continuous span once. Multiple lifts on one side never alternate."""
    run = np.zeros(2, dtype=int)
    longest = run.copy()
    counts = run.copy()
    previous = None
    alternating = 0
    last = 0.
    for tick, valid in enumerate(lift):
        run = np.where(valid, run + 1, 0)
        longest = np.maximum(longest, run)
        for foot in np.flatnonzero(run == MIN_FRAMES):
            counts[foot] += 1
            alternating += int(previous is not None and previous != foot)
            previous = foot
            last = (tick + 1) * dt
    return counts, longest * dt, alternating, last


class Trace:
    def __init__(self, model, scene, ix, speed=0.):
        self.model, self.scene, self.ix = model, scene, ix
        self.speed = speed
        self.weight = np.linalg.norm(model.opt.gravity) * model.body_mass.sum()
        self.records = []

    def start(self, data):
        self.origin = data.geom_xpos[self.scene.foot_geom_ids, :2].mean(0)

    def sample(self, data, runtime, displacement, yaw, fallen):
        feet = self.scene.foot_geom_ids
        floor = self.scene.floor_geom_id
        contact = _foot_contacts(data, self.scene)
        height = _sole_heights(data, self.scene)
        loads = np.zeros(2)
        wrench = np.empty(6)
        for k, (a, b) in enumerate(data.contact.geom):
            foot = b if a == floor else a if b == floor else -1
            if foot in feet and data.contact.dist[k] <= 0:
                mujoco.mj_contactForce(self.model, data, k, wrench)
                loads[int(foot == feet[1])] += max(0., wrench[0]) / self.weight
        tick = len(self.records) + 1
        dt = runtime.contract.clock.control_dt_s
        phase = runtime.phase  # after Runtime.commit, as in the MJX reward
        _, swing = swing_windows(np, phase, runtime.contract.clock.phase_period_steps)
        mid = data.geom_xpos[feet, :2].mean(0)
        row = dict(t_s=tick * dt, phase=phase, root_cm=100*np.linalg.norm(displacement),
                   midfoot_cm=100*np.linalg.norm(mid - self.origin), yaw_deg=np.rad2deg(yaw))
        if self.speed:
            heading = runtime.reference_heading
            target = travel_xy(np, self.speed, heading, tick * dt)
            c, s = np.cos(heading), np.sin(heading)
            axes = np.array([[c, s], [-s, c]])
            forward, lateral = 100 * (axes @ (mid - self.origin))
            row.update(root_cm=100*np.linalg.norm(displacement - target),
                       midfoot_cm=100*np.linalg.norm(mid - self.origin - target),
                       forward_cm=forward, lateral_cm=lateral, root_forward_cm=100*(axes @ displacement)[0])
        for i, side in enumerate(("L", "R")):
            knee = 3 + i * 5
            eligible = tick > SKIP and not fallen and loads[1-i] >= MIN_SUPPORT
            share = loads[i] / max(loads.sum(), 1e-6)
            row.update({
                side + "_height_mm": 1000 * height[i],
                side + "_share": share,
                side + "_stance_bw": loads[1-i],
                side + "_swing": int(swing[i] > 0),
                side + "_unloaded": int(eligible and share <= .1),
                side + "_lift": int(eligible and not contact[i] and height[i] > MIN_HEIGHT),
                side + "_knee_limit": int(runtime.last_sent[knee] >= runtime.joint_limits[knee,1] - 1e-5),
                side + "_knee_deg": np.rad2deg(data.qpos[self.ix.qpos_indices[knee]]),
                side + "_target_deg": np.rad2deg(runtime.last_sent[knee]),
            })
        self.records.append(row)

    def summary(self, dt, result, ticks, gate):
        def pair(key):
            return np.array([[row[s + key] for s in ("L", "R")] for row in self.records])
        lift = pair("_lift").astype(bool)
        on_phase = pair("_swing").astype(bool)
        counts, longest, alt, last = events(lift, dt)
        peak = np.max(np.where(lift, pair("_height_mm"), 0.), axis=0)
        knees = pair("_knee_limit").mean(0)
        angles = pair("_knee_deg")
        yaw = result["peak_abs_yaw_deg"]
        mid = max(r["midfoot_cm"] for r in self.records)
        root = max(r["root_cm"] for r in self.records)
        complete = not result["fell"] and len(self.records) == ticks
        repeated = (complete and counts.min() >= gate["events_per_side"] and alt >= gate["alternations"]
                    and last >= gate["last_event_s"] and peak.min() >= gate["min_height_mm"])
        passed = (repeated and yaw <= gate["max_yaw_deg"] and mid <= gate["max_midfoot_cm"]
                  and root <= gate["max_root_cm"] and knees.max() <= gate["max_knee_limit_fraction"])
        row = dict(fell=result["fell"], ticks=len(lift), repeated=bool(repeated), passed=bool(passed),
                   alternations=alt, last_event_s=last, peak_yaw_deg=yaw, peak_root_cm=root, peak_midfoot_cm=mid,
                   on_phase_unloaded=int((on_phase & pair("_unloaded")).sum()),
                   on_phase_lift=int((on_phase & lift).sum()))
        if self.speed:
            goal = 100 * self.speed * dt * ticks
            end = self.records[-1]
            progress = end["forward_cm"]
            second = progress - self.records[ticks//2 - 1]["forward_cm"] if complete else 0.
            tracking = (complete and abs(progress - goal) <= goal * gate["distance_tolerance"]
                        and second >= .5 * goal * gate["min_second_half_ratio"])
            row.update(passed=bool(passed and tracking), target_cm=goal, forward_cm=progress,
                       second_half_cm=second, root_forward_cm=end["root_forward_cm"],
                       peak_lateral_cm=max(abs(r["lateral_cm"]) for r in self.records))
        for i, side in enumerate(("L", "R")):
            row.update({
                side + "_events": int(counts[i]), side + "_longest_s": longest[i],
                side + "_peak_mm": peak[i], side + "_lift_ticks": int(lift[:, i].sum()),
                side + "_knee_limit_fraction": knees[i], side + "_knee_range_deg": np.ptp(angles[:, i]),
            })
        return row


def summarize(rows):
    travel_keys = ("target_cm", "forward_cm", "root_forward_cm", "second_half_cm", "peak_lateral_cm")
    return dict(cases=len(rows), falls=sum(r["fell"] for r in rows),
                repeated=sum(r["repeated"] for r in rows), passed=sum(r["passed"] for r in rows),
                medians={k: float(np.median([r[k] for r in rows])) for k in (
                    "L_events", "R_events", "alternations", "L_peak_mm", "R_peak_mm",
                    "L_longest_s", "R_longest_s", "peak_yaw_deg", "peak_root_cm", "peak_midfoot_cm",
                    "L_knee_limit_fraction", "R_knee_limit_fraction", "L_knee_range_deg", "R_knee_range_deg",
                    *(travel_keys if "forward_cm" in rows[0] else ()),
                )})


def study(output, stem=None, *, video=False, extended=False, baseline=None):
    frictions, tilts, ticks, gate = ((LONG_FRICTIONS, LONG_TILTS, 2*TICKS, LONG_GATE)
                                     if extended else (FRICTIONS, TILTS, TICKS, GATE))
    meta = read_json(stem.with_name(stem.name + ".json")) if stem is not None else {}
    if stem is not None and baseline and meta.get("training_variant") != baseline:
        raise ValueError("Policy and requested reference belong to different tasks")
    task = review_task(ROOT, baseline or meta.get("training_variant", SCHEMA))
    profile = read_json(ROOT / "configs/servo_team7.json")
    control = task["step_control"]
    command = np.asarray(step_command(control), np.float32)
    speed = control.get("forward_m_s", 0.)
    if speed:
        gate = dict(gate, distance_tolerance=.25, min_second_half_ratio=.5)
    if stem is not None:
        if meta.get("training_servo_profile") != profile or not meta.get("step_control"):
            raise ValueError("Expected a Team7 step policy with the training servo profile")
        control["variant"] = meta["step_control"]["variant"]
    robot = step_robot(read_json(ROOT / "configs/robot.json"), control)
    bundle = load_policy_bundle(stem, robot) if stem is not None else None
    infer = bundle.infer_onnx if bundle else lambda obs: np.zeros(10, np.float32)
    model, ix = load_model(ROOT / robot["model"], robot)
    scene = load_scene(model, ix)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    cases = product(frictions, task["command"]["start_phases"], tilts)
    for i, (mu, phase, tilt) in enumerate(cases):
        model.geom_friction[scene.floor_geom_id, 0] = mu
        d = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, d, ix.home_key_id)
        mujoco.mj_forward(model, d)
        d.qpos[2] += task["reset"]["sole_clearance_m"] - _sole_height(d, scene)
        mujoco.mj_forward(model, d)
        runtime = Runtime(robot, start_phase=phase)
        trace = Trace(model, scene, ix, speed)
        result = _rollout(
            model, d, ix, scene, runtime, infer, command, ticks, None,
            servo=ServoProfile(**profile), tilt_deg=tilt, stop_on_fall=True, observer=trace,
            tilt_limit=np.cos(np.deg2rad(task["reset"]["home_gravity_tilt_limit_deg"])),
        )
        if not trace.records or result["termination_reason"] == "invalid_physics":
            raise RuntimeError(f"Invalid physics in case {i}")
        row = dict(case=i, friction=mu, phase=phase, roll=tilt[0], pitch=tilt[1],
                   **trace.summary(runtime.contract.clock.control_dt_s, result, ticks, gate))
        rows.append(row)
        if i == 0:
            save_csv(output / "nominal.csv", trace.records)
    save_csv(output / "cases.csv", rows)
    report = dict(source="fixed_reference" if bundle is None else "actor", step_control=control,
                  baseline=task["baseline"], position_reference="moving" if speed else "stationary",
                  checkpoint=meta.get("checkpoint_step"), smoke=meta.get("training_smoke_test", False),
                  policy_sha256=bundle.onnx_sha256 if bundle else None, servo_profile=profile,
                  mujoco=mujoco.__version__, ticks=ticks, gate=gate, skip_ticks=SKIP, min_frames=MIN_FRAMES,
                  min_height_m=MIN_HEIGHT, min_support=MIN_SUPPORT, summary=summarize(rows),
                  by_phase={p: summarize([r for r in rows if r["phase"] == p]) for p in task["command"]["start_phases"]})
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(output, report["summary"], flush=True)
    if video:
        model.geom_friction[scene.floor_geom_id, 0] = frictions[0]
        mujoco.mj_resetDataKeyframe(model, d, ix.home_key_id)
        mujoco.mj_forward(model, d)
        d.qpos[2] += task["reset"]["sole_clearance_m"] - _sole_height(d, scene)
        mujoco.mj_forward(model, d)
        with _recording(model, output / "nominal.mp4") as capture:
            _rollout(model, d, ix, scene, Runtime(robot), infer, command,
                     ticks, capture, servo=ServoProfile(**profile),
                     tilt_limit=np.cos(np.deg2rad(task["reset"]["home_gravity_tilt_limit_deg"])))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--reference", action="store_true")
    source.add_argument("--policy-stem", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", choices=(SCHEMA, BALANCE, STEADY, FORWARD),
                        help="Select a reference, or require the actor to match this task")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--extended", action="store_true", help="12 s with unseen friction and combined tilts")
    args = parser.parse_args()
    study(args.output, args.policy_stem, video=args.video, extended=args.extended, baseline=args.baseline)

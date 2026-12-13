"""Independent 12 s replay on 24 new starts, including loaded contact-point motion."""

import argparse
from itertools import product
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

sys.path.insert(0, str(Path.cwd()))
from miniduck.contract import read_json
from miniduck.env.model import load_model
from miniduck.env.scene import load_scene
from miniduck.env.servo import ServoProfile
from miniduck.inference.policy import load_policy_bundle
from miniduck.inference.runtime import Runtime
from miniduck.inference.simulate import _rollout, _sole_height
from miniduck.inference.step_study import ROOT, LONG_GATE, Trace, save_csv, summarize
from miniduck.stepping import BALANCE, FORWARD, STEADY, review_task, step_command, step_robot


class ContactTrace(Trace):
    def start(self, data):
        super().start(data)
        self.jac = np.empty((3, self.model.nv))
        self.wrench = np.empty(6)
        self.weighted_speed = self.weighted_forward = self.total_load = 0.

    def sample(self, data, runtime, displacement, yaw, fallen):
        super().sample(data, runtime, displacement, yaw, fallen)
        # Compute world velocity at the actual sole contact, not the velocity
        # of the foot's center while it rolls. The ground plane is stationary.
        floor = self.scene.floor_geom_id
        c, s = np.cos(runtime.reference_heading), np.sin(runtime.reference_heading)
        for i, (a, b) in enumerate(data.contact.geom):
            foot = b if a == floor else a if b == floor else -1
            if foot not in self.scene.foot_geom_ids or data.contact.dist[i] > 0:
                continue
            mujoco.mj_contactForce(self.model, data, i, self.wrench)
            normal_force = max(0., self.wrench[0])
            mujoco.mj_jac(self.model, data, self.jac, None, data.contact.pos[i], self.model.geom_bodyid[foot])
            velocity = self.jac @ data.qvel
            local = data.contact.frame[i].reshape(3, 3) @ velocity
            self.weighted_speed += normal_force * np.linalg.norm(local[1:])
            self.weighted_forward += normal_force * (c*velocity[0] + s*velocity[1])
            self.total_load += normal_force


def verify(output, baseline, stem=None):
    cfg = review_task(ROOT, baseline)
    control = cfg["step_control"]
    robot = step_robot(read_json(ROOT / "configs/robot.json"), control)
    model, ix = load_model(ROOT / robot["model"], robot)
    scene = load_scene(model, ix)
    profile = read_json(ROOT / "configs/servo_team7.json")
    bundle = load_policy_bundle(stem, robot) if stem else None
    if stem:
        meta = read_json(stem.with_suffix(".json"))
        if meta["training_variant"] != baseline or meta["training_servo_profile"] != profile:
            raise ValueError("Mismatched actor or servo profile")
    infer = bundle.infer_onnx if stem else lambda obs: np.zeros(10, np.float32)
    speed = control.get("forward_m_s", 0.)
    gate = dict(LONG_GATE, distance_tolerance=.25, min_second_half_ratio=.5) if speed else LONG_GATE
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for case, (mu, phase, roll, pitch) in enumerate(product((.56, .78, 1.04), (0, 30), (-1., 1.), (-2., 2.))):
        model.geom_friction[scene.floor_geom_id, 0] = mu
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, ix.home_key_id)
        mujoco.mj_forward(model, data)
        data.qpos[2] += cfg["reset"]["sole_clearance_m"] - _sole_height(data, scene)
        mujoco.mj_forward(model, data)
        rt = Runtime(robot, start_phase=phase)
        trace = ContactTrace(model, scene, ix, speed)
        result = _rollout(
            model, data, ix, scene, rt, infer, np.array(step_command(control), np.float32), 600, None,
            servo=ServoProfile(**profile), tilt_deg=(roll, pitch), stop_on_fall=True, observer=trace,
            tilt_limit=np.cos(np.deg2rad(cfg["reset"]["home_gravity_tilt_limit_deg"])),
        )
        if result["termination_reason"] == "invalid_physics" or not trace.total_load:
            raise RuntimeError(f"Invalid physics or missing contact loads in case {case}")
        rows.append(dict(case=case, friction=mu, phase=phase, roll=roll, pitch=pitch,
                         load_weighted_slip_mm_s=1000 * trace.weighted_speed / trace.total_load,
                         signed_forward_slip_mm_s=1000 * trace.weighted_forward / trace.total_load,
                         **trace.summary(rt.contract.clock.control_dt_s, result, 600, gate)))
    save_csv(output / "cases.csv", rows)
    report = summarize(rows)
    for metric in ("load_weighted_slip_mm_s", "signed_forward_slip_mm_s"):
        report["medians"][metric] = float(np.median([r[metric] for r in rows]))
    report.update(baseline=baseline, gate=gate, actor_sha256=bundle.onnx_sha256 if stem else None,
                  sample_rate_hz=50, duration_s=12)
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(output, report["passed"], report["falls"], report["medians"]["load_weighted_slip_mm_s"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", required=True, choices=(BALANCE, STEADY, FORWARD))
    parser.add_argument("--policy-stem", type=Path)
    args = parser.parse_args()
    verify(args.output, args.baseline, args.policy_stem)

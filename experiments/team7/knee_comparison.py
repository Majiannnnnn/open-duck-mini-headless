"""Controlled replay of the old checkpoint. Only the positive knee mapping varies."""
import argparse
from itertools import product
import json
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from miniduck.contract import read_json
from miniduck.env.model import load_model
from miniduck.env.scene import load_scene
from miniduck.env.servo import ServoProfile
from miniduck.inference.policy import load_policy_bundle
from miniduck.inference.runtime import Runtime
from miniduck.inference.servo_study import FRICTIONS, TILTS
from miniduck.inference.simulate import _rollout, _sole_height
from miniduck.inference.step_study import Trace, save_csv
from miniduck.stepping import step_robot, step_targets, step_offset


class MappedRuntime(Runtime):
    def __init__(self, robot, start_phase, table):
        super().__init__(robot, start_phase=start_phase)
        self.mapped = table

    def _offset(self, prepared, bounded):
        return step_offset(np, self.mapped, prepared.phase, bounded, prepared.mode != 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    robot = read_json(ROOT / "configs/robot.json")
    task = read_json(ROOT / "configs/task.json")
    control = read_json(ROOT / "configs/step.json")["step_control"]
    control["variant"] = "mapped"
    table = step_targets(step_robot(robot, control))
    with TemporaryDirectory() as directory, tarfile.open(args.archive) as archive:
        for suffix in ("npz", "onnx", "json"):
            name, = [p for p in archive.getnames() if p.endswith("/export/000524288000/actor." + suffix)]
            (Path(directory) / ("actor." + suffix)).write_bytes(archive.extractfile(name).read())
        actor = load_policy_bundle(Path(directory) / "actor", robot)
    servo = ServoProfile(**read_json(ROOT / "configs/servo_team7.json"))
    model, ix = load_model(ROOT / robot["model"], robot)
    scene = load_scene(model, ix)
    rows = []
    args.output.mkdir(parents=True, exist_ok=False)
    for mu, phase, tilt in product(FRICTIONS, task["command"]["start_phases"], TILTS):
        model.geom_friction[scene.floor_geom_id, 0] = mu
        for mode in ("original", "mapped"):
            d = mujoco.MjData(model)
            mujoco.mj_resetDataKeyframe(model,d,ix.home_key_id)
            mujoco.mj_forward(model,d)
            d.qpos[2] += task["reset"]["sole_clearance_m"] - _sole_height(d,scene)
            mujoco.mj_forward(model,d)
            rt = Runtime(robot,start_phase=phase) if mode == "original" else MappedRuntime(robot,phase,table)
            trace = Trace(model, scene, ix)
            result = _rollout(model,d,ix,scene,rt,actor.infer_onnx,np.array([.04,0,0],np.float32),
                              300,None,servo=servo,tilt_deg=tilt,stop_on_fall=True,observer=trace)
            if result["termination_reason"] == "invalid_physics":
                raise RuntimeError("Invalid replay")
            row = dict(mode=mode, friction=mu, phase=phase, roll=tilt[0], pitch=tilt[1], fell=result["fell"],
                       forward_cm=100*result["displacement_forward_left_m"][0])
            for side in ("L", "R"):
                after = trace.records[50:]
                row[side+"_limit_fraction"] = np.mean([r[side+"_knee_limit"] for r in after]) if after else None
                row[side+"_range_deg"] = np.ptp([r[side+"_knee_deg"] for r in after]) if after else None
                row[side+"_lift_ticks"] = sum(r[side+"_lift"] for r in trace.records)
            rows.append(row)
    save_csv(args.output / "cases.csv", rows)
    report = {"step":524288000, "actor_sha256":actor.onnx_sha256}
    for mode in ("original","mapped"):
        group = [r for r in rows if r["mode"] == mode]
        report[mode] = dict(cases=len(group), falls=sum(r["fell"] for r in group),
            both_lift=sum(min(r["L_lift_ticks"],r["R_lift_ticks"])>0 for r in group),
            right_limit_all=int(sum(r["R_limit_fraction"] == 1 for r in group)),
            median_right_range_deg=float(np.median([r["R_range_deg"] for r in group if not r["fell"]])),
            median_forward_cm=float(np.median([r["forward_cm"] for r in group if not r["fell"]])))
    print(report)
    (args.output / "summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()

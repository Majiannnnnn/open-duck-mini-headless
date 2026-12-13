"""Render case zero with a fixed camera. Verify every tick against the saved CSV."""

import argparse
import csv
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import os

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path.cwd()))
from miniduck.contract import read_json
from miniduck.env.model import load_model
from miniduck.env.scene import load_scene
from miniduck.env.servo import ServoProfile
from miniduck.inference.policy import load_policy_bundle
from miniduck.inference.runtime import Runtime
from miniduck.inference.simulate import _ffmpeg, _rollout, _sole_height
from miniduck.inference.step_study import ROOT, Trace
from miniduck.stepping import review_task, step_command, step_robot


def rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


class VideoTrace(Trace):
    def configure(self, renderer, encoder, report, font):
        self.renderer, self.encoder = renderer, encoder
        self.font = lru_cache(maxsize=16)(lambda size: ImageFont.truetype(str(font), size))
        self.camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(self.camera)
        self.camera.distance = .61 if self.speed else .55
        self.camera.elevation = -14
        self.camera.azimuth = 115 if self.speed else 145
        self.ticks = report["ticks"]
        self.camera.lookat[:] = (self.speed * self.ticks * .01, 0, .13)
        step = report["checkpoint"]
        self.name = f"PPO   /   {step:,} 步" if step else "固定参考动作"
        self.peak = 0.

    def sample(self, data, runtime, displacement, yaw, fallen):
        super().sample(data, runtime, displacement, yaw, fallen)
        row = self.records[-1]
        self.peak = max(self.peak, abs(row["yaw_deg"]))
        if len(self.records) % 2:
            return
        self.renderer.update_scene(data, camera=self.camera)
        canvas = Image.new("RGB", (1120, 720), "#112537")
        canvas.paste(Image.fromarray(self.renderer.render()), (0, 0))
        draw = ImageDraw.Draw(canvas)
        def label(x, y, text, size=20, color="#ffffff"):
            draw.text((x, y), text, font=self.font(size), fill=color, anchor="lt")
        mint, gold, pale = "#5DE2CB", "#FFBF68", "#AAC5D5"
        label(28, 24, "Team7   /   MiniDuck     ·     MuJoCo", 18, "#244054")
        label(28, 55, self.name, 23, "#132D43")
        label(834, 35, "低速前进" if self.speed else "原地踏步", 34)
        time = row["t_s"]
        label(834, 96, f"{time:.2f}  /  {self.ticks*.02:.0f} 秒", 23, pale)
        label(834, 168, "双脚中点前进距离" if self.speed else "双脚中点漂移", 21, pale)
        measured = row["forward_cm"] if self.speed else row["midfoot_cm"]
        label(834, 210, f"{measured:.1f} cm", 42, mint)
        target = f"当前目标  {self.speed*100*time:.1f} cm" if self.speed else "全程上限  5 cm"
        label(834, 275, target, 20, pale)
        label(834, 345, "峰值偏航", 21, pale)
        label(834, 388, f"{self.peak:.1f}°", 42, gold if self.peak > 15 else mint)
        label(834, 450, "全程上限  15°", 20, pale)
        label(834, 523, "仿真回放   /   起点 00", 17, pale)
        draw.line((0, 564, 1120, 564), "#405769", 1)
        label(28, 592, "足底间隙", 23)
        label(28, 637, "左脚", 19, mint)
        label(99, 637, "右脚", 19, gold)
        for mm in (0, 5, 10, 15):
            y = 683 - mm*6
            draw.line((243, y, 1087, y), "#324B5E", 1)
            label(176, y - 8, f"{mm} mm", 14, pale)
        for key, color in (("L_height_mm", mint), ("R_height_mm", gold)):
            points = [(243 + 844*(k+1)/self.ticks, 683 - max(0., rec[key])*6)
                      for k, rec in enumerate(self.records)]
            draw.line(points, color, 3)
        self.encoder.stdin.write(canvas.tobytes())


def render(case_dir, output, stem, font):
    report = read_json(case_dir / "summary.json")
    case = rows(case_dir / "cases.csv")[0]
    assert case["case"] == "0" and case["fell"] == "False"
    task = review_task(ROOT, report["baseline"])
    control = report["step_control"]
    robot = step_robot(read_json(ROOT / "configs/robot.json"), control)
    bundle = load_policy_bundle(stem, robot) if stem else None
    if (bundle.onnx_sha256 if bundle else None) != report["policy_sha256"]:
        raise ValueError("Policy fingerprint does not match this replay")
    infer = bundle.infer_onnx if bundle else lambda obs: np.zeros(10, np.float32)
    model, ix = load_model(ROOT / robot["model"], robot)
    scene = load_scene(model, ix)
    model.geom_friction[scene.floor_geom_id, 0] = float(case["friction"])
    d = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, d, ix.home_key_id)
    mujoco.mj_forward(model, d)
    d.qpos[2] += task["reset"]["sole_clearance_m"] - _sole_height(d, scene)
    mujoco.mj_forward(model, d)
    trace = VideoTrace(model, scene, ix, control.get("forward_m_s", 0.))
    model.vis.global_.offwidth, model.vis.global_.offheight = 800, 564
    output.parent.mkdir(exist_ok=True, parents=True)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as tmp:
        movie = Path(tmp) / "video.mp4"
        command = [_ffmpeg(), "-v", "error", "-nostdin", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-video_size", "1120x720", "-framerate", "25", "-i", "pipe:0", "-an",
                   "-c:v", "libx264", "-threads", "2", "-crf", "17", "-pix_fmt", "yuv420p",
                   "-movflags", "+faststart", str(movie)]
        with mujoco.Renderer(model, height=564, width=800) as renderer:
            with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
                trace.configure(renderer, encoder, report, font)
                result = _rollout(
                    model, d, ix, scene, Runtime(robot, start_phase=int(case["phase"])), infer,
                    np.array(step_command(control), np.float32), report["ticks"], None,
                    servo=ServoProfile(**report["servo_profile"]), observer=trace, stop_on_fall=True,
                    tilt_deg=(float(case["roll"]), float(case["pitch"])),
                    tilt_limit=np.cos(np.deg2rad(task["reset"]["home_gravity_tilt_limit_deg"])),
                )
                encoder.stdin.close()
                if encoder.wait():
                    raise RuntimeError("Video encoding failed")
        assert not result["fell"] and len(trace.records) == report["ticks"]
        for sample, saved in zip(trace.records, rows(case_dir / "nominal.csv"), strict=True):
            assert {k: str(v) for k, v in sample.items()} == saved
        subprocess.run([_ffmpeg(), "-v", "error", "-xerror", "-i", str(movie), "-f", "null", "-"], check=True)
        os.link(movie, output)
    print(output, len(trace.records), "verified control ticks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--font", type=Path, required=True, help="Font supporting Chinese text")
    parser.add_argument("--policy-stem", type=Path)
    args = parser.parse_args()
    render(args.case_dir, args.output, args.policy_stem, args.font)

"""Fixed-cadence protocols. Share target mappings between MJX and native replay."""

from copy import deepcopy

import numpy as np

from miniduck.contract import read_json


STEP_COMMAND = (1., 0., 0.)  # Binary mode flag, never interpreted as a velocity.
VARIANTS = ("reward", "mapped", "residual")
SCHEMA = "team7_in_place_v1"
BALANCE = "team7_balance_v1"
FORWARD = "team7_slow_forward_v1"
STEADY = "team7_steady_v1"
FORWARD_SPEED = .02
MAX_YAW_DEG = 15.
MAX_ROOT_M = .08
MAX_MIDFOOT_M = .05
MIN_SUPPORT = .35
MIN_HEIGHT = .001
MIN_FRAMES = 3


def review_task(root, baseline):
    """Resolve only known tasks. Never use a file path supplied by an actor."""
    names = {SCHEMA: "step.json", BALANCE: "step_balance.json", FORWARD: "step_forward.json",
             STEADY: "step_steady.json"}
    if baseline not in names:
        raise ValueError(f"Unknown step task: {baseline!r}")
    task = read_json(root / "configs" / names[baseline])
    if task["baseline"] != baseline:
        raise ValueError("Step task ID does not match the expected configuration")
    return task


def step_command(control):
    if "forward_m_s" in control:
        return (control["forward_m_s"], 0., 0.)
    return STEP_COMMAND


def validate_step_task(task):
    control = task["step_control"]
    forward = "forward_m_s" in control
    if forward != (task["baseline"] == FORWARD):
        raise ValueError("Mismatched stepping task and command type")
    command = task["command"]
    expected = [[v, v] for v in step_command(control)]
    units = ["m/s", "m/s", "rad/s"] if forward else ["1"] * 3
    if command["magnitude_range"] != expected or command["unit"] != units:
        raise ValueError("Unexpected command magnitude or unit for fixed-cadence policy")


def travel_xy(xp, speed, heading, elapsed_s):
    """World displacement of the target at the initial heading, after warmup."""
    return speed * elapsed_s * xp.stack((xp.cos(heading), xp.sin(heading)))


def step_robot(robot, control):
    """Derive an incompatible policy contract without altering the plant."""
    robot = deepcopy(robot)
    validate_control(control)
    period = control["period_steps"]
    robot["clock"].update(phase_period_steps=period, phase_period_s=period * .02)
    forward = "forward_m_s" in control
    robot["policy"]["source_schema"] = FORWARD if forward else SCHEMA
    robot["policy"]["action"]["step_control"] = deepcopy(control)
    for field in robot["policy"]["actor_fields"]:
        if field["name"] == "command_xyz_yaw" and not forward:
            field.update(unit="1", meaning="In-place enable, zero, zero. All zeros while standing.")
    for field in robot["policy"]["critic_extra_fields"]:
        if field["name"] == "reference_frame":
            field["meaning"] = (
                "Critic only. Root and midfoot XY tracking errors in heading coordinates (m), then 36 zeros."
                if forward else "In-place critic only. Root and midfoot XY drift in heading coordinates (m), then 36 zeros."
            )
    return robot


def validate_control(control):
    if "forward_m_s" in control and (control["forward_m_s"] != FORWARD_SPEED or control["variant"] != "residual"):
        raise ValueError("The forward pilot supports only residual control at 0.02 m/s")
    if control["period_steps"] != 60 or control["variant"] not in VARIANTS:
        raise ValueError("Expected a 60-tick Team7 step variant")
    params = np.asarray(control["coefficients"], dtype=float)
    if params.shape != (15,) or not np.isfinite(params).all():
        raise ValueError("Expected 15 finite mirrored joint coefficients")
    if not (0 < control["knee_margin_rad"] <= .02 and 0 < control["residual_rad"] <= .1):
        raise ValueError("Invalid knee margin or residual range")


def step_targets(robot):
    """Build phase-indexed offsets and signed ranges in rad. Pure NumPy at setup."""
    control = robot["policy"]["action"]["step_control"]
    size = control["period_steps"]
    base = np.zeros((size, 10), np.float32)
    scale = robot["policy"]["action"]["scale_rad"]
    low, high = np.full(10, -scale), np.full(10, scale)
    if control["variant"] != "reward":
        home = np.array(robot["default_joint_positions_rad"])
        limits = np.array(robot["joint_limits_rad"])
        high = np.minimum(high, limits[:, 1] - home - control["knee_margin_rad"])
        low = np.maximum(low, limits[:, 0] - home + control["knee_margin_rad"])
    if control["variant"] == "residual":
        theta = np.arange(size) * (2 * np.pi / size)
        weights = np.asarray(control["coefficients"]).reshape(3, 5)
        left = np.column_stack((np.ones(size), np.cos(theta), np.sin(theta))) @ weights
        right = np.roll(left, size // 2, axis=0) * [-1, -1, -1, 1, 1]
        base[:] = np.clip(np.hstack((left, right)), -.222, [.222, .222, .222, .047, .222] * 2)
        radius = control["residual_rad"]
        low, high = np.maximum(low - base, -radius), np.minimum(high - base, radius)
    if np.any(low >= 0) or np.any(high <= 0):
        raise ValueError("Reference must leave correction room in both directions")
    return np.stack((base, np.broadcast_to(-low, base.shape), np.broadcast_to(high, base.shape))).astype(np.float32)


def step_offset(xp, table, phase, action, active):
    base, negative, positive = table[:, phase]
    return xp.where(active, base + action * xp.where(action > 0, positive, negative), 0.)


def swing_windows(xp, phase, period):
    """Shift toward the next stance early, allow a slightly delayed swing."""
    angle = (phase / period) * (2 * xp.pi)
    sides = xp.asarray([1., -1.])
    def envelope(shift):
        return xp.clip(xp.sin(angle + shift) * sides / .55, 0., 1.)
    return envelope(.08 * xp.pi), envelope(-.08 * xp.pi)

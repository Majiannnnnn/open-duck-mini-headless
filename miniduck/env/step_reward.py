"""Team7 in-place feedback. Loads alone never count as a step."""

import jax.numpy as jnp

from miniduck.env.rewards import _roll_cost, _wrapped
from miniduck.stepping import (
    MAX_MIDFOOT_M, MAX_ROOT_M, MAX_YAW_DEG, MIN_FRAMES, MIN_HEIGHT, MIN_SUPPORT, swing_windows,
)


def stability_margin(root_sq, midfoot_sq, heading):
    """Per-axis cost starts at 80% of the limit and reaches one at the limit."""
    ratios_sq = jnp.stack((root_sq / MAX_ROOT_M**2, midfoot_sq / MAX_MIDFOOT_M**2,
                           (heading / jnp.deg2rad(MAX_YAW_DEG))**2))
    return jnp.sum(jnp.clip((ratios_sq - .8**2) / (1 - .8**2), 0., 1.))


def support_scores(contact, loads, weight, height, target_height):
    ground = jnp.where(contact, jnp.maximum(0., loads) / weight, 0.)
    total = jnp.sum(ground)
    share = ground / jnp.maximum(total, 1e-6)
    opposite = ground[::-1]
    supported = opposite >= MIN_SUPPORT
    # Reward the full transition from 50:50 through 90:10 to 100:0. Penalize
    # loading the wrong side even if the intended support foot has lifted.
    shift = (1 - 2 * share) * jnp.clip(total / .5, 0., 1.)
    unload = jnp.square(jnp.maximum(0., 1 - 2 * share)) * jnp.clip(opposite / .5, 0., 1.)
    free = supported & ~contact
    lift = free & (height > MIN_HEIGHT)
    clearance = free * jnp.clip(height / target_height, 0., 1.)
    return shift, unload, clearance, lift, supported & (share <= .1), ground


def update_events(run, previous_side, valid):
    run = jnp.where(valid, run + 1, 0)
    event = run == MIN_FRAMES
    side = jnp.where(event[0], 1, jnp.where(event[1], 2, 0))
    alternate = (previous_side != 0) & (side != 0) & (side != previous_side)
    return run, jnp.where(side != 0, side, previous_side), alternate


def step_feedback(task, active, phase, period, contact, loads, weight, height, target_height,
                  xy, midfoot, yaw, gravity, home_gravity, gyro, foot_speed, action, sent, upper, fallen,
                  *, use_margin=False):
    transfer, swing = swing_windows(jnp, phase, period)
    shift, unload, clearance, lift, light, ground = support_scores(
        contact, loads, weight, height, target_height,
    )
    valid = active & ~fallen
    run, side, alternate = update_events(task.lift_run, task.last_lift_side, lift & valid)
    stable = ground * task.contact
    slip = jnp.dot(stable, foot_speed) / jnp.maximum(stable.sum(), .05)
    change = action - task.action_history[0]
    accel = change - task.action_history[0] + task.action_history[1]
    midfoot_sq = jnp.sum((midfoot - task.midfoot_origin)**2)
    root_sq = jnp.sum((xy - task.command_origin_xy)**2)
    heading = _wrapped(yaw - task.reference_heading)
    terms = {
        "alive": jnp.float32(1.),
        "weight_transfer": jnp.dot(transfer, shift),
        "unloading": jnp.dot(transfer, unload),
        "swing_clearance": jnp.dot(swing, clearance),
        "alternation": alternate.astype(jnp.float32),
        "wrong_side": jnp.dot(1 - swing, clearance),
        "stance_slip": jnp.minimum(slip / .05, 2.),
        "drift": jnp.minimum(root_sq / .05**2, 4.),
        "midfoot_drift": jnp.minimum(midfoot_sq / MAX_MIDFOOT_M**2, 4.),
        "heading_error": jnp.minimum((heading / jnp.deg2rad(MAX_YAW_DEG))**2, 4.),
        "action_rate": jnp.mean(change**2),
        "action_acceleration": jnp.mean(accel**2),
        "roll_stability": _roll_cost(gravity, home_gravity, gyro),
    }
    if use_margin:
        terms["stability_margin"] = stability_margin(root_sq, midfoot_sq, heading)
    terms = {name: jnp.where(valid, value, 0.) for name, value in terms.items()}
    terms["fall"] = fallen.astype(jnp.float32)
    values = {
        "active_steps": active,
        "single_support_steps": jnp.sum(contact) == 1,
        "double_support_steps": jnp.all(contact),
        "alternations": alternate,
        "midfoot_over_5cm_steps": midfoot_sq > MAX_MIDFOOT_M**2,
        "expected_swing_steps": jnp.any(swing > 0),
        "on_phase_lift_steps": jnp.any(lift & (swing > 0)),
        "on_phase_unload_steps": jnp.any(light & (swing > 0)),
    }
    for i, name in enumerate(("left", "right")):
        knee = 3 + 5*i
        values.update({
            name + "_lift_steps": lift[i],
            name + "_lift_events": run[i] == MIN_FRAMES,
            name + "_height_sum_m": jnp.where(lift[i], height[i], 0.),
            name + "_knee_limit_steps": sent[knee] >= upper[knee] - 1e-5,
        })
    metrics = {"motion/" + k: jnp.where(valid, jnp.float32(v), 0.) for k, v in values.items()}
    return terms, metrics, run, side


STEP_METRICS = (
    "active_steps", "single_support_steps", "double_support_steps", "alternations", "midfoot_over_5cm_steps",
    "expected_swing_steps", "on_phase_lift_steps", "on_phase_unload_steps",
    *(s + suffix for s in ("left", "right") for suffix in
      ("_lift_steps", "_lift_events", "_height_sum_m", "_knee_limit_steps")),
)

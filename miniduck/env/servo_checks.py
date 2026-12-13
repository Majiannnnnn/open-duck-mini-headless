"""Exercise the full MJX transition with queued targets and compare to native servo dynamics."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from miniduck.contract import read_json
from miniduck.env.env import DuckEnv
from miniduck.env.servo import ServoProfile
from miniduck.inference.alignment import _actor_field

ROOT = Path(__file__).resolve().parents[2]


def main():
    task = read_json(ROOT / "configs/task.json")
    task["servo_profile"] = read_json(ROOT / "configs/servo_team7.json")
    task["command"]["warmup_steps"] = 0
    task["randomization"]["action_delay_steps"] = 1
    env = DuckEnv(ROOT, task_config=task)
    reset = jax.jit(lambda key: env.reset(
        key, command=jnp.asarray([0.04, 0., 0.]), start_phase=20, floor_friction=0.6, randomize_pose=False,
    ))
    step = jax.jit(env.step)
    state = reset(jax.random.key(5))
    home = np.asarray(env.home_joints, dtype=float)
    ids = env.indices.actuator_ids
    expected = home.copy()
    previous = home.copy()
    speed = np.zeros_like(home)
    profile = env.servo
    h = env.clock.physics_dt_s
    pattern = np.linspace(-1., 1., home.size, dtype=np.float32)
    max_error = 0.
    max_speed_error = 0.
    for tick, gain in enumerate((1, 1, 1, -1, -1, -1, -1, 1, 1, 0, 0, 0)):
        state = step(state, pattern * gain)
        assert not bool(state.done)
        sent = np.asarray(state.task.sent_target)
        np.testing.assert_array_equal(state.task.target_queue[1], previous)
        np.testing.assert_array_equal(_actor_field(
            env.contract, "last_motor_targets", state.obs[env.contract.actor_key]), sent)
        for _ in range(env.clock.substeps):
            old = speed
            expected, speed = profile.advance(np, expected, speed, previous, h)
            assert np.all(np.abs(speed - old) <= profile.max_acceleration_rad_s2*h + 1e-12)
            assert np.all(np.abs(speed) <= profile.max_velocity_rad_s + 1e-12)
        if tick == 0:
            assert np.max(np.abs(home - sent)) > 0.09
            np.testing.assert_array_equal(state.task.applied_target, home)
        if tick == 1:
            first_change = 55 * profile.max_acceleration_rad_s2 * h*h
            np.testing.assert_allclose(float(state.task.applied_target[-1]) - home[-1], first_change, atol=1e-6)
        np.testing.assert_array_equal(state.data.ctrl[ids], state.task.applied_target)
        error = np.max(np.abs(expected - np.asarray(state.task.applied_target)))
        speed_error = np.max(np.abs(speed - np.asarray(state.task.servo_velocity)))
        max_error, max_speed_error = max(max_error, error), max(max_speed_error, speed_error)
        previous = sent.astype(float)
    assert max_error < 3e-6 and max_speed_error < 1e-4, (max_error, max_speed_error)
    assert np.any(state.task.servo_velocity != 0)
    fresh = reset(jax.random.key(6))
    np.testing.assert_array_equal(fresh.task.servo_velocity, np.zeros_like(home))
    np.testing.assert_array_equal(fresh.data.ctrl[ids], home)
    for bad in (0, -1, True, float("nan"), float("inf")):
        try:
            ServoProfile(1.0, bad)
        except ValueError:
            continue
        raise AssertionError("Invalid servo profile accepted")
    print(f"PASS 12 full MJX steps, 10 joints, 1 tick delay, direction changes and reset. "
          f"Max setpoint error {max_error:.4g} rad, velocity error {max_speed_error:.4g} rad/s.")


if __name__ == "__main__":
    main()

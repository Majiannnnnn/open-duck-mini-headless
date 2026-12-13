"""Regression checks for fixed-cadence training and native replay. Run as a module."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from miniduck.contract import read_json
from miniduck.env.env import DuckEnv
from miniduck.env.step_reward import stability_margin, support_scores, update_events
from miniduck.inference.runtime import Runtime
from miniduck.inference.step_study import events
from miniduck.learning.train import add_training_arguments, resolve_plan
from miniduck.learning.networks import make_network_factory, zero_residual_mean
from miniduck.stepping import (
    BALANCE, FORWARD, SCHEMA, STEP_COMMAND, VARIANTS, review_task, step_command, step_offset, step_robot,
    step_targets, swing_windows, travel_xy,
)

ROOT = Path(__file__).resolve().parents[2]


def check_scores():
    values = []
    for portion in (.5, .4, .2, .1, .05, 0):
        shift, unload, clearance, lift, _, _ = support_scores(
            jnp.array([True, True]), jnp.array([portion, 1.-portion]), 1., jnp.zeros(2), .008,
        )
        values.append([float(shift[0]), float(unload[0])])
        assert not lift.any() and clearance.sum() == 0
    assert (np.diff(values,axis=0)>0).all()
    for loads, expected in (([0.,0.],False),([0.,.34],False),([0.,.36],True)):
        scores = support_scores(jnp.array([False,True]), jnp.array(loads), 1., jnp.array([.004,0]), .008)
        assert bool(scores[3][0]) == expected
        assert float(scores[2][0]) == (.5 if expected else 0.)
    a = np.asarray([swing_windows(np, t, 60) for t in range(60)])
    np.testing.assert_allclose(a[:30], a[30:,:,::-1], atol=1e-6)
    assert a[0,0,0] > 0 and a[0,1,1] > 0
    sequence = np.array([[x=="L", x=="R"] for x in "LL.LLLLL.LLL.RR.RRRR.LLL"])
    counts, duration, alt, _ = events(sequence, .02)
    assert counts.tolist() == [3,1] and alt == 2
    np.testing.assert_allclose(duration,[.1,.08])
    run, side, changes = jnp.zeros(2, jnp.int32), jnp.int32(0), 0
    for sample in sequence:
        run, side, changed = update_events(run, side, jnp.asarray(sample))
        changes += int(changed)
    assert changes == alt
    print("PASS continuous load transfer, support gating, delayed swing and debounced alternation")


def check_plans():
    parser = argparse.ArgumentParser()
    add_training_arguments(parser)
    for variant in VARIANTS:
        args = parser.parse_args(["--step-variant",variant,"--output","runs/plan"])
        plan, robot = resolve_plan(ROOT, args)
        assert plan["task"]["servo_profile"] == read_json(ROOT/"configs/servo_team7.json")
        assert plan["zero_initial_residual_mean"] == (variant == "residual")
        assert plan["expected_checkpoint_steps"] == [3194880,6389760,9584640,12779520]
        assert plan["transitions_per_batch"] // plan["ppo"]["num_envs"] == 120
        assert plan["ppo"]["unroll_length"] == robot["clock"]["phase_period_steps"] == 60
        table = step_targets(robot)
        joints = np.array(robot["default_joint_positions_rad"])
        high = np.array(robot["joint_limits_rad"])[:,1]
        samples = np.linspace(-1,1,101,dtype=np.float32)[:,None]
        for phase in range(60):
            delta = step_offset(np, table, phase, samples, True)
            assert np.all(np.diff(delta,axis=0)>0)
            if variant != "reward":
                assert (joints + delta <= high - .009999).all()
            if variant == "mapped":
                np.testing.assert_allclose(delta[:,[0,1,2,4,5,6,7,9]], np.tile(.25*samples,(1,8)))
                np.testing.assert_allclose(delta[0,3],-.25)
                np.testing.assert_allclose(delta[-1,3],high[3] - joints[3] - .01,atol=1e-6)
        np.testing.assert_array_equal(step_offset(np,table,15,np.ones(10),False),np.zeros(10))
    print("PASS all plans and target ranges. Monotonic knee mapping and unchanged non-knee scales.")


def check_balance():
    parser = argparse.ArgumentParser()
    add_training_arguments(parser)
    plan, robot = resolve_plan(ROOT, parser.parse_args([
        "--config", "configs/ppo_step_balance.json", "--output", "runs/plan",
    ]))
    assert plan["expected_checkpoint_steps"] == [1597440, 3194880]
    assert plan["task"]["step_control"] == review_task(ROOT, BALANCE)["step_control"]
    assert plan["task"]["reward"]["weights"]["stability_margin"] < 0
    original = step_robot(read_json(ROOT/"configs/robot.json"), review_task(ROOT, SCHEMA)["step_control"])
    table = step_targets(robot)
    np.testing.assert_array_equal(table[0], step_targets(original)[0])
    assert np.all((table[1:] > 0) & (table[1:] <= .005))
    for ratio, expected in [(0., 0.), (.8, 0.), (.9, .17 / .36), (1., 1.), (2., 1.)]:
        for axis in np.eye(3):
            r, m, angle = axis * ratio * [.08, .05, np.deg2rad(15)]
            for sign in (-1, 1):
                np.testing.assert_allclose(stability_margin(r*r, m*m, angle*sign), expected, atol=1e-6)
    print("PASS balance plan, unchanged reference and symmetric stability costs")


def check_initial_policy():
    settings = read_json(ROOT/"configs/ppo_step.json")["network"]
    factory = make_network_factory(settings)
    initial = zero_residual_mean(factory, len(settings["policy_hidden_layer_sizes"]), 10)
    networks = initial(observation_size={"state": (75,), "privileged_state": (175,)}, action_size=10)
    actor = networks.policy_network
    params = actor.init(jax.random.key(12))
    observations = jax.random.normal(jax.random.key(13), (64, 75))
    logits = actor.apply(None, params, observations)
    dist = networks.parametric_action_distribution
    np.testing.assert_array_equal(dist.mode(logits), np.zeros((64,10)))
    assert np.any(np.asarray(dist.sample(logits, jax.random.key(14))) != 0)
    print("PASS zero initial deterministic corrections, stochastic exploration enabled")


def check_forward():
    parser = argparse.ArgumentParser()
    add_training_arguments(parser)
    plan, robot = resolve_plan(ROOT, parser.parse_args([
        "--config", "configs/ppo_step_forward.json", "--output", "runs/plan",
    ]))
    assert plan["expected_checkpoint_steps"] == [737280, 1474560]
    assert plan["baseline"] == robot["policy"]["source_schema"] == FORWARD
    assert plan["task"]["step_control"] == review_task(ROOT, FORWARD)["step_control"]
    np.testing.assert_allclose(travel_xy(np, .02, np.pi / 2, 6.), [0., .12], atol=1e-8)
    speed = np.array([.02, 0, 0], np.float32)
    inputs = (np.zeros(3), np.zeros(3), np.zeros(10), np.zeros(10), [1, 1], 0.)
    original = step_robot(read_json(ROOT/"configs/robot.json"), review_task(ROOT, SCHEMA)["step_control"])
    for rt, expected, wrong in ((Runtime(robot), speed, STEP_COMMAND), (Runtime(original), STEP_COMMAND, speed)):
        assert rt.prepare(expected, *inputs).mode == 1
        assert rt.prepare(np.zeros(3), *inputs).mode == 0
        for invalid in (wrong, -speed, [0, .02, 0], [.04, 0, 0]):
            with np.testing.assert_raises(ValueError):
                rt.prepare(invalid, *inputs)
    print("PASS fixed 0.02 m/s heading target and mutually exclusive command schemas")


def check_rollout(baseline=SCHEMA):
    cfg = review_task(ROOT, baseline)
    robot = step_robot(read_json(ROOT/"configs/robot.json"), cfg["step_control"])
    env = DuckEnv(ROOT, task_config=cfg)
    rt = Runtime(robot, start_phase=30)
    step = jax.jit(env.step)
    reset = jax.jit(lambda key: env.reset(key, start_phase=30, floor_friction=.6, randomize_pose=False))
    state = reset(jax.random.key(7))
    metrics = []
    steps = 350
    max_error = 0.
    for tick in range(steps):
        assert not bool(state.done)
        data = state.data
        yaw = np.asarray(data.site_xmat[env.scene.imu_site_id])
        cmd = step_command(cfg["step_control"]) if tick >= 50 else (0,0,0)
        obs = rt.prepare(cmd, data.sensordata[env.scene.gyro_indices],
                         data.sensordata[env.scene.accelerometer_indices], data.qpos[env.indices.qpos_indices],
                         data.qvel[env.indices.qvel_indices], state.task.contact, np.arctan2(yaw[1,0],yaw[0,0]))
        np.testing.assert_allclose(obs.observation, state.obs["state"], atol=3e-6, rtol=1e-6)
        action = np.zeros(10, np.float32)
        sent = rt.propose(obs, action)
        rt.commit(sent)
        state = step(state, action)
        err = float(np.max(np.abs(sent.sent - np.asarray(state.task.sent_target))))
        max_error = max(max_error, err)
        assert err <= 2e-6 and np.isfinite(float(state.reward))
        if tick < 50:
            assert float(state.reward)==0 and np.array_equal(sent.sent, rt.home)
        if tick >= 50:
            obs_mid = np.asarray(state.obs["privileged_state"][133:135])
            if baseline == FORWARD:
                heading = float(state.task.reference_heading)
                mid = np.asarray(state.data.geom_xpos[env.scene.foot_geom_ids, :2]).mean(0)
                delta = mid - np.asarray(state.task.midfoot_origin)
                expected = np.dot(delta, [np.cos(heading), np.sin(heading)]) - .02 * .02 * (tick - 49)
                np.testing.assert_allclose(obs_mid[0], expected, atol=1e-6)
            cost = float(state.metrics["reward_raw/midfoot_drift"])
            np.testing.assert_allclose(cost, min(float(obs_mid @ obs_mid)/.05**2, 4.), atol=1e-6)
        metrics.append([float(state.metrics["motion/"+name]) for name in
                        ("left_lift_events","right_lift_events","alternations","left_knee_limit_steps",
                         "right_knee_limit_steps","on_phase_lift_steps")])
    counts = np.sum(metrics,axis=0).astype(int)
    print("MJX 6 s, left/right events, alternations, left/right knee limit, on-phase lift frames", counts)
    assert not bool(state.done) and counts[0] >= 3 and counts[1] >= 3 and counts[2] >= 5
    assert not counts[3:5].any() and counts[-1] > 0
    print(f"PASS {steps} MJX / Runtime ticks with warmup and phase wrap, max target error {max_error:.2g} rad")


if __name__ == "__main__":
    check_scores()
    check_plans()
    check_balance()
    check_forward()
    check_initial_policy()
    check_rollout()
    check_rollout(FORWARD)

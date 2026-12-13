"""Find a slow forward reference offline. Always validate with the native runtime."""

import argparse
import json
from pathlib import Path

import numpy as np

from refine import N, PERIOD, trial, pattern
import search


SPEED = .02


def score(y, half):
    ticks = np.arange(1, N + 1)
    phase = ticks * (2 * np.pi / PERIOD) + half * np.pi
    swing = np.sin(phase[:, None] - .08 * np.pi) * [1, -1] > 0
    support = y[:, :, 2:4][:, :, ::-1]
    height = np.clip((y[:, :, :2] - .001) / .004, 0, 1)
    quality = (height * np.clip((support - .3) / .1, 0, 1) * swing).sum(2)
    halves = quality.reshape(len(y), -1, PERIOD // 2).sum(2)[:, 1:]
    lift = np.minimum(1., halves / 7).mean(1) + .6 * np.minimum(1., halves.min(1) / 4)
    mid = y[:, :, 10:14].reshape(len(y), N, 2, 2).mean(2)
    target = ticks * .02 * SPEED
    dx = np.abs(mid[:, :, 0] - target)
    dy = np.abs(mid[:, :, 1])
    yaw = np.abs(y[:, :, 6])
    tilt = y[:, :, 7].min(1)
    loss = (9 * dx.mean(1) + 8 * dx[:, -1] + 8 * dy.max(1) + 4 * dy.mean(1)
            + 1.5 * yaw.max(1) + yaw.mean(1) + 3 * np.maximum(0, yaw.max(1) - .2)
            + 4 * np.maximum(0, .8 - tilt) + 4 * (tilt < .65))
    return lift - loss


def long_trial(samples, mu, half, speed):
    size = 10 * PERIOD
    phases = (np.arange(size) + half * PERIOD // 2) % PERIOD
    commands = search.home + pattern(samples)[:, phases]
    last = search.home
    for t in range(size):
        last = commands[:, t] = np.clip(commands[:, t], last - .1048, last + .1048)
    search.d = search.init(mu)
    y = search.sim(commands)
    swing = np.sin((phases + 1)[:, None] * (2 * np.pi / PERIOD) - .08 * np.pi) * [1, -1] > 0
    lift = np.clip((y[:, :, :2] - .001) / .003, 0, 1) * (y[:, :, 2:4][:, :, ::-1] >= .35)
    events = (swing * lift).sum(2).reshape(len(y), -1, PERIOD // 2).sum(2)[:, 1:]
    quality = np.minimum(events / 7, 1).mean(1) + .7 * np.minimum(events.min(1) / 4, 1)
    target = np.zeros((size, 2))
    target[:, 0] = np.arange(1, size + 1) * .02 * speed
    feet = y[:, :, 10:14].reshape(len(y), size, 2, 2).mean(2)
    drift = np.linalg.norm(feet - target, axis=2)
    body = np.linalg.norm(y[:, :, 4:6] - target, axis=2)
    yaw = np.abs(y[:, :, 6])
    cost = (9 * drift.max(1) + 5 * drift.mean(1) + 4 * body.max(1) + 1.7 * yaw.max(1) + yaw.mean(1)
            + 3 * np.maximum(0, yaw.max(1) - .2) + 10 * np.maximum(0, drift.max(1) - .035)
            + 5 * (y[:, :, 7].min(1) < .7))
    return quality - cost


def optimize(output, refine, seed_candidate):
    center = np.array(json.loads(Path("configs/step.json").read_text())["step_control"]["coefficients"])
    rng = np.random.default_rng(1213)
    scale = np.array([.018, .011, .016, .016, .017] * 3)
    if refine:
        if seed_candidate:
            center = np.array(json.loads(seed_candidate.read_text()))
        scale *= .48
    cov = np.eye(len(center))
    winner = center.copy()
    output.mkdir(parents=True, exist_ok=False)
    for g in range(32):
        samples = center + rng.multivariate_normal(np.zeros(15), cov, 24) * scale
        samples[:2] = center, winner
        if refine:
            scores = np.stack([long_trial(samples, mu, half, SPEED if seed_candidate else 0.)
                               for mu in (.58, .97) for half in (0, 1)])
        else:
            scores = np.stack([score(trial(samples, mu, half), half)
                               for mu, half in [(.58, g % 2), (.97, 1 - g % 2)]])
        combined = .5 * scores.mean(0) + .5 * scores.min(0)
        top = np.argsort(-combined)[:6]
        winner = samples[top[0]].copy()
        w = np.log(7 / np.arange(1, 7))
        w /= w.sum()
        z = (samples[top] - center) / scale
        move = w @ z
        center += move * scale
        cov = .72 * cov + .22 * (z.T * w) @ z + .13 * np.outer(move, move) + .002 * np.eye(15)
        (output / f"candidate-{g:02d}.json").write_text(json.dumps(winner.tolist()) + "\n")
        print(g, round(combined[top[0]], 3), scores[:, top[0]].round(3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--refine", action="store_true", help="Optimize 12 s instead of 6 s")
    parser.add_argument("--seed-candidate", type=Path, help="Forward seed for 12 s. Omit to refine in place.")
    args = parser.parse_args()
    if args.seed_candidate and not args.refine:
        parser.error("--seed-candidate requires --refine")
    optimize(args.output, args.refine, args.seed_candidate)

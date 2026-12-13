"""Search for a limited, mirrored 60-tick reference offline with native MuJoCo."""
import json
from pathlib import Path

import numpy as np

import search

PERIOD = 60
N = 5 * PERIOD
LOW = np.full(10, -.222)
HIGH = np.tile([.222, .222, .222, .047, .222], 2)


def pattern(x):
    return np.clip(search.wave(x, PERIOD, period=PERIOD), LOW, HIGH).astype(np.float32)


def trial(x, mu, half):
    base = np.roll(pattern(x), -half * PERIOD // 2, axis=1)
    dest = search.home + np.tile(base, (1, N // PERIOD, 1))
    last = search.home
    for t in range(N):
        last = dest[:, t] = np.clip(dest[:, t], last - .1048, last + .1048)
    search.d = search.init(mu)
    return search.sim(dest)


def evaluate(y, half):
    h = y[:, :, :2]
    load = y[:, :, 2:4]
    stance = np.clip(load[:, :, ::-1] / .45, 0, 1)
    phase = ((np.arange(N) + 1) / PERIOD + half / 2) * 2 * np.pi
    window = np.clip(np.sin(phase[:, None]) * np.array([1,-1]) * 2, 0, 1)
    lift = np.clip((h - .001) / .007, 0, 1) * stance
    cycle = (lift * window).sum(2).reshape(len(y), -1, PERIOD // 2).sum(2)
    points = 2.0 * np.minimum(1, cycle / 10).mean(1) + np.minimum(1, cycle[:, 1:].min(1) / 7)
    yaw = np.abs(y[:, :, 6])
    feet = y[:, :, 10:14].reshape(len(y), N, 2, 2)
    drift = np.linalg.norm(feet.mean(2), axis=2)
    body = np.linalg.norm(y[:, :, 4:6], axis=2)
    penalty = (1.8*yaw + 10*drift + 2*body + 2*(lift*(1-window)).sum(2)
               + 7*np.maximum(0, .81-y[:,:,7]) + 10*(y[:,:,7]<.55))
    return points - penalty.mean(1) - 6*drift.max(1) - .8*yaw.max(1) - 3*body.max(1)


def optimize():
    rng = np.random.default_rng(172)
    center = np.array(json.loads(Path("runs/wave60.json").read_text()))
    scale = np.array([.022,.025,.02,.03,.02] * 3)
    cov = np.eye(len(center))
    best = -np.inf
    for g in range(70):
        size = 42
        noise = rng.multivariate_normal(np.zeros(len(center)), cov, size)
        samples = center + noise * scale
        samples[0] = center
        if g:
            samples[1] = winner
        scores = []
        for mu in (.6, 1.1):
            for half in (0,1):
                y = trial(samples, mu, half)
                scores.append(evaluate(y, half))
        results = np.array(scores)
        combined = .55 * results.mean(0) + .45 * results.min(0)
        top = np.argsort(-combined)[:9]
        if combined[top[0]] > best:
            best = combined[top[0]]
            winner = samples[top[0]].copy()
            Path('runs/refined.json').write_text(json.dumps(winner.tolist()))
        w = np.log(10 / np.arange(1,10))
        w /= w.sum()
        z = (samples[top] - center) / scale
        move = w @ z
        center += move * scale
        cov = .73*cov + .22*(z.T*w)@z + .09*np.outer(move,move) + .002*np.eye(len(center))
        if g % 5 == 0 or g == 69:
            print('round', g, 'best', round(best, 3), results[:,top[0]].round(2))
            search.desc(y[top[0]])


if __name__ == "__main__":
    optimize()

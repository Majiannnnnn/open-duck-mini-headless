"""Reduce yaw and translation over five cycles, keeping bilateral swing."""
import json
from pathlib import Path

import numpy as np

from refine import trial, N, PERIOD


def score(y, half):
    b = len(y)
    h = y[:, :, :2]
    stance = y[:, :, 2:4][:, :, ::-1]
    phase = (np.arange(N) + 1) * (2*np.pi/PERIOD) + half * np.pi
    swing = (np.sin(phase[:,None] - .08*np.pi) * [1,-1]) > 0.
    lift = np.clip((h - .001) / .004, 0, 1) * np.clip((stance - .3) / .1, 0, 1)
    cycle = (lift * swing).sum(2).reshape(b, -1, PERIOD // 2).sum(2)[:,1:]
    quality = np.minimum(1., cycle/8).mean(1) + .45*np.minimum(1.,cycle.min(1)/5)
    mid = np.linalg.norm(y[:,:,10:14].reshape(b, N, 2, 2).mean(2), axis=2)
    yaw = np.abs(y[:,:,6])
    root = np.linalg.norm(y[:,:,4:6],axis=2)
    loss = (1.7*yaw.max(1) + 1.5*yaw.mean(1) + 8*mid.max(1) + 3*root.max(1)
            + 3*np.maximum(0, yaw.max(1) - .18) + 10*np.maximum(0,mid.max(1)-.032)
            + 2*np.maximum(0, .78-y[:,:,7].min(1)) + 3*(y[:,:,7].min(1) < .6))
    return quality - loss


def optimize():
    center = np.array(json.loads(Path("runs/refined.json").read_text()))
    rng = np.random.default_rng(215)
    scales = np.array([.026,.013,.009,.016,.012]*3)
    cov = np.eye(len(center))
    best = -np.inf
    for g in range(85):
        samples = center + rng.multivariate_normal(np.zeros(15),cov,38)*scales
        samples[0] = center
        if g:
            samples[1] = winner
        results = np.stack([score(trial(samples,mu,half),half)
                            for mu in (.5,.8,1.1) for half in (0,1)])
        combined = .6*results.mean(0) + .4*results.min(0)
        top = np.argsort(-combined)[:8]
        if combined[top[0]] > best:
            best = combined[top[0]]
            winner = samples[top[0]].copy()
            Path("runs/stable.json").write_text(json.dumps(winner.tolist()))
        w = np.log(9/np.arange(1,9))
        w /= w.sum()
        z = (samples[top]-center)/scales
        move = w@z
        center += move * scales
        cov = .72*cov + .22*(z.T*w)@z + .13*np.outer(move,move) + .002*np.eye(15)
        if g % 5 == 0 or g == 84:
            print(g, round(best,3), results[:,top[0]].round(3))


if __name__ == "__main__":
    optimize()

"""One-sided competition on sparse pools. The cap bounds total probability per product."""

import numpy as np

from .fusion import capped_sinkhorn, claims, softmax_rows, zrows


def bethe(idx, scores, extra=None, beta=1.0, seen=(), ratio=1.0, steps=35):
    """Approximate assignment beliefs with row and column cavity messages.

    All rows have the same shortlist depth. A product can remain unmatched.
    Adapted from the message equations in Williams & Lau (2014), arXiv:1209.6299.
    """
    assert beta > 0 and ratio > 0 and steps > 0
    ids, z = idx, zrows(scores)
    if extra is not None:
        ids = np.vstack([ids, extra[0]])
        z = np.vstack([z, zrows(extra[1])])
    assert z.shape == ids.shape and ids.shape[1] > 1 and np.isfinite(z).all()
    w = np.exp(np.clip(beta * (z - z.max(1, keepdims=True)), -60, 0))
    gamma = np.full(50000, ratio, np.float64)
    gamma[list(seen)] = 1
    mu, nu = np.ones_like(w), np.ones_like(w)
    for _ in range(steps):
        joint = w * nu
        excluded = np.maximum(joint.sum(1, keepdims=True) - joint, 1e-12)
        # Geometric averaging is damping by 0.5 in log-message space.
        mu = np.sqrt(mu * w / excluded)
        supply = claims(ids, mu) + gamma
        nu = np.sqrt(nu / np.maximum(supply[ids] - mu, 1e-12))
    odds = mu * nu
    b = odds / (1 + odds)
    mass = claims(ids, b)
    diagnostics = dict(
        row_error=float(abs(b.sum(1) - 1).max()),
        max_mass=float(mass.max()),
        column_error=float(abs(mass - (1 - gamma / supply)).max()),
    )
    assert np.isfinite(odds).all() and (odds > 0).all()
    take = slice(len(idx))
    return b[take], np.log(odds[take]), mass[idx] - b[take], diagnostics


def floored(idx, scores, extra=None, temperature=1.0, beta=0.75, floor=0.1):
    p = softmax_rows(scores, temperature)
    mass = claims(idx, p)
    if extra is not None:
        mass += claims(extra[0], softmax_rows(extra[1], temperature))
    return np.log(p) - beta * np.log(np.maximum(floor, mass[idx]))


def constrained(idx, scores, extra=None, temperature=1.0, cap=1.0, iterations=20):
    ids, p = idx, softmax_rows(scores, temperature)
    if extra is not None:
        ids = np.vstack([ids, extra[0]])
        p = np.vstack([p, softmax_rows(extra[1], temperature)])
    prob, largest = project(ids, p, cap, iterations)
    return prob[: len(idx)], largest


def project(ids, p, cap, iterations):
    """Constrain positive row distributions, retaining the supplied confidence scale."""
    assert ids.shape == p.shape and (p > 0).all()
    assert np.max(abs(p.sum(1) - 1)) <= 1e-10
    prob = capped_sinkhorn(ids, p, cap=cap, steps=iterations)
    # Row normalization can overfill columns. Move only the excess into remaining capacity.
    for _ in range(60):
        used = claims(ids, prob)
        if used.max() <= cap + 1e-9:
            break
        prob /= np.maximum(1, used / cap)[ids]
        room = cap - claims(ids, prob)
        room[room < 1e-12] = 0
        available = p * room[ids]
        # A saturated row must pass its deficit on to neighbors that have other choices.
        blocked = available.sum(1) == 0
        available[blocked] = 1
        deficit = np.maximum(0, 1 - prob.sum(1, keepdims=True))
        prob += available * (deficit / available.sum(1, keepdims=True))
    error = abs(prob.sum(1) - 1).max()
    assert np.isfinite(prob).all() and error <= 1e-10, error
    largest = float(claims(ids, prob).max())
    assert largest <= cap + 1e-9, largest
    return prob, largest


def mix(first, second, weight):
    return (1 - weight) * zrows(first) + weight * zrows(second)

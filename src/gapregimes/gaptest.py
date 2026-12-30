import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize
from scipy.special import gammaln

from gapregimes.metrics import stretch, volatility

HOLD = 5
DELAY = 1
BELIEF = 0.04
POINTS = 21
STILL_LIMIT = 0.2
MINIMUM_DAYS = 2500
SPLIT = pd.Timestamp("2008-01-01")


def observations(gap):
    distance = gap - gap.rolling(250).mean()
    usual = volatility(gap) * np.sqrt(HOLD)
    move = gap.shift(-DELAY - HOLD) - gap.shift(-DELAY)
    return pd.DataFrame({
        "pull": -np.sign(distance) * stretch(gap),
        "move": move / usual.where(usual > 1e-6),
        "distance": distance,
        "usual": usual,
    }).dropna()


def log_belief(strength, log_scale, log_tail, squares):
    tail = 2 + np.exp(log_tail)
    fit = np.log1p(squares * np.exp(-2 * log_scale) / tail).sum(axis = -1)
    height = gammaln((tail + 1) / 2) - gammaln(tail / 2) - np.log(tail) / 2 - log_scale
    prior = log_tail - tail / 10 - (strength / BELIEF) ** 2 / 2
    return squares.shape[-1] * height - (tail + 1) / 2 * fit + prior


def widths(function, centre, steps):
    curve = np.empty((3, 3))
    for i, a in enumerate(np.diag(steps)):
        for j, b in enumerate(np.diag(steps)):
            corners = function(centre + a + b) + function(centre - a - b)
            corners -= function(centre + a - b) + function(centre - a + b)
            curve[i, j] = corners / (4 * steps[i] * steps[j])
    return np.sqrt(np.diag(np.linalg.inv(curve)))


def snap_back(pull, move):
    size = np.std(move)
    unit = 1 / np.sqrt(np.sum(pull ** 2) / size ** 2 + 1 / BELIEF ** 2)

    def cost(point):
        strength = unit * point[0]
        return -log_belief(strength, *point[1:], (move - strength * pull) ** 2)

    root = np.sqrt(len(move))
    start = [0.1, np.log(size) - 0.3, 1]
    centre = minimize(cost, start, method = "Nelder-Mead", options = {"xatol": 1e-4}).x
    reach = widths(cost, centre, [0.2, 0.5 / root, 2 / root])
    grid = centre[:, None] + reach[:, None] * np.linspace(-6, 6, POINTS)
    strengths = unit * grid[0]
    squares = (move - np.multiply.outer(strengths, pull)) ** 2
    logs = np.array([
        log_belief(strengths, scale, tail, squares) for scale in grid[1] for tail in grid[2]
    ])
    belief = np.exp(logs - logs.max()).sum(axis = 0)
    curve = CubicSpline(strengths, belief)
    low, high = strengths[0], strengths[-1]
    chance = curve.integrate(np.clip(0, low, high), high) / curve.integrate(low, high)
    return chance, belief @ strengths / belief.sum()


def average_chance(table):
    if len(table) < 50 * HOLD:
        raise ValueError(f"Too few usable days: {len(table)}")
    pull, move = table["pull"].to_numpy(), table["move"].to_numpy()
    if np.mean(move == 0) > STILL_LIMIT:
        raise ValueError("The gap stood still too often to test")
    results = [snap_back(pull[day::HOLD], move[day::HOLD]) for day in range(HOLD)]
    return np.mean(results, axis = 0)


def split_day(days):
    if days[0] + pd.DateOffset(years = 5) <= SPLIT < days[-1]:
        return SPLIT
    return days[len(days) // 2]


def half_life(strength, table):
    reach = (table["usual"] * table["pull"] * -table["distance"]).sum()
    closed = strength * reach / (table["distance"] ** 2).sum()
    if closed <= 0:
        return np.inf
    return -HOLD * np.log(2) / np.log1p(-min(closed, 0.99))


def gap_test(gap, tested = 1):
    if not (gap.index.is_monotonic_increasing and gap.index.is_unique):
        raise ValueError("Dates must be in order and appear once")
    if not np.isfinite(gap).all():
        raise ValueError("The gap has missing or infinite values")
    if len(gap) < MINIMUM_DAYS:
        raise ValueError(f"Need {MINIMUM_DAYS} trading days, found {len(gap)}")
    if tested < 1:
        raise ValueError("Tested must be at least 1")
    table = observations(gap)
    split = split_day(table.index)
    chance, strength = average_chance(table)
    late_chance, _ = average_chance(table[split:])
    needed = 1 - 0.025 / tested
    return {
        "chance": float(chance),
        "needed": needed,
        "real": bool(chance > needed),
        "split": split,
        "late_chance": float(late_chance),
        "alive": bool(late_chance > 0.8),
        "half_life": float(half_life(strength, table)),
    }

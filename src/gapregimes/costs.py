from dataclasses import astuple, dataclass

import numpy as np


def check(name, value):
    value = np.asarray(value, dtype = float)
    if not np.all(np.isfinite(value) & (value >= 0)):
        raise ValueError(f"{name} must be finite and not negative")


@dataclass(frozen = True)
class Costs:
    rate: float = 0.003
    fee: float = 0.0
    financing: float = 0.0
    impact: float = 0.0
    legs: int = 2

    def __post_init__(self):
        check("Every cost", astuple(self))
        if self.legs not in (1, 2):
            raise ValueError("Legs must be 1 or 2")

    def times(self, factor):
        check("Factor", factor)
        charges = [factor * charge for charge in astuple(self)[:4]]
        return Costs(*charges, legs = self.legs)


def round_trip_rate(spreads, commission = 0.0):
    check("Spreads", spreads)
    check("Commission", commission)
    return np.sum(spreads) + 2 * np.size(spreads) * commission


def impact_rate(daily_moves, daily_volumes, strength = 1.0):
    check("Daily moves", daily_moves)
    check("Strength", strength)
    check("Daily volumes", daily_volumes)
    if np.min(daily_volumes) == 0:
        raise ValueError("Daily volumes must be above zero")
    return 2 * strength * np.sum(np.asarray(daily_moves) / np.sqrt(daily_volumes))


def change_cost(change, costs):
    size = np.abs(change)
    check("Change", size)
    fees = costs.legs * costs.fee * (size > 0)
    return size * costs.rate / 2 + fees + costs.impact * size ** 1.5 / 2


def total_cost(money, costs, days = 0, switches = 0):
    check("Money", money)
    check("Days", days)
    check("Switches", switches)
    trading = 2 * (1 + switches) * change_cost(money, costs)
    return trading + np.abs(money) * costs.financing * days / 365


def net_gain(money, gain, costs, days = 0, switches = 0):
    return np.abs(money) * gain - total_cost(money, costs, days, switches)


def cost_share(money, gain, costs, days = 0, switches = 0):
    if not (np.min(money) > 0 and gain > 0):
        raise ValueError("Money and gain must be above zero")
    return total_cost(money, costs, days, switches) / (np.abs(money) * gain)


def money_range(gain, costs, days = 0, switches = 0, share = 1.0, minimum = 0.0):
    for name, value in [("Gain", gain), ("Days", days), ("Switches", switches)]:
        check(name, value)
    check("Share and minimum", [share, minimum])
    trips = 1 + switches
    margin = share * gain - trips * costs.rate - costs.financing * days / 365
    if margin <= 0:
        return np.inf, 0.0
    fixed = 2 * trips * costs.legs * costs.fee
    impact = trips * costs.impact
    angle = -1.5 * impact / margin * np.sqrt(3 * fixed / margin)
    if angle < -1:
        return np.inf, 0.0
    low = np.sqrt(3 * fixed / margin) / (2 * np.cos(np.arccos(angle) / 3))
    if impact == 0:
        return max(low ** 2, minimum), np.inf
    rest = margin - impact * low
    high = (rest + np.sqrt(rest ** 2 + 4 * impact * rest * low)) / (2 * impact)
    return max(low ** 2, minimum), high ** 2

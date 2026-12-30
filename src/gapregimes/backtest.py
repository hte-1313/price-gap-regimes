import numpy as np
import pandas as pd

from gapregimes.costs import Costs, change_cost
from gapregimes.gaptest import gap_test
from gapregimes.metrics import stretch

BAND = 0.5
YEAR = 252


def target(gap):
    distance = gap - gap.rolling(250).mean()
    return (-np.sign(distance) * stretch(gap) / 2).clip(-1, 1)


def hold(targets):
    if (targets.abs() > 1).any():
        raise ValueError("Targets must be between -1 and 1")
    position = 0.0
    positions = []
    for wanted in targets.tolist():
        if abs(wanted - position) > BAND:
            position = wanted
        positions.append(position)
    return pd.Series(positions, index = targets.index)


def replay(targets, moves, costs = Costs(), delay = 1, contract = None, money = 1.0):
    if delay < 1:
        raise ValueError("Delay must be at least 1 day")
    if not targets.index.equals(moves.index):
        raise ValueError("Targets and moves must cover the same days")
    if not np.isfinite(moves.iloc[1:]).all():
        raise ValueError("Moves must be finite")
    after = hold(targets).shift(delay, fill_value = 0.0)
    after.iloc[-1] = 0.0
    before = after.shift(1, fill_value = 0.0)
    cost = change_cost(money * (after - before), costs)
    if contract is not None:
        switched = contract.ne(contract.shift(-1))
        both = change_cost(money * before, costs) + change_cost(money * after, costs)
        cost = cost.where(~switched, both)
    nights = moves.index.to_series().diff().dt.days.fillna(0)
    cost = cost / money + before.abs() * costs.financing * nights / 365
    return pd.DataFrame({
        "position": before,
        "cost": cost,
        "profit": before * moves.fillna(0) - cost,
    })[targets.first_valid_index():]


def yearly(profit):
    return float(profit.mean() * YEAR)


def likely_range(profit, block = 60, draws = 5000, seed = 0):
    values = profit.to_numpy()
    block = min(block, len(values))
    total = np.concatenate([[0.0], np.cumsum(np.concatenate([values, values]))])
    size = (draws, len(values) // block)
    starts = np.random.default_rng(seed).integers(0, len(values), size)
    results = (total[starts + block] - total[starts]).mean(axis = 1) / block * YEAR
    low, high = np.quantile(results, [0.05, 0.95])
    return float(low), float(high)


def money_marks(targets, moves, split, costs = Costs(), contract = None):
    normal = replay(targets, moves, costs, contract = contract)
    tough = replay(targets, moves, costs.times(2), delay = 2, contract = contract)
    profit = normal["profit"]
    early, late = profit[profit.index < split], profit[profit.index >= split]
    total = profit.cumsum()
    spread = profit.std()
    return {
        "yearly": yearly(profit),
        "range": likely_range(profit),
        "sharpe": float(profit.mean() / spread * np.sqrt(YEAR)) if spread > 0 else 0.0,
        "worst_fall": float((total - total.cummax()).min()),
        "early": yearly(early),
        "late": yearly(late),
        "lasting": yearly(early) > 0 and yearly(late) > 0,
        "tough": yearly(tough["profit"]) > 0,
        "tough_yearly": yearly(tough["profit"]),
    }


def verdict(gap, tested = 1, costs = Costs(), contract = None):
    result = gap_test(gap, tested)
    result |= money_marks(target(gap), gap.diff(), result["split"], costs, contract)
    marks = ["real", "lasting", "tough", "alive"]
    return result | {"passed": all(result[mark] for mark in marks)}

from dataclasses import FrozenInstanceError, astuple

import numpy as np
import pandas as pd
import pytest

from gapregimes.costs import (
    Costs,
    change_cost,
    cost_share,
    impact_rate,
    money_range,
    net_gain,
    round_trip_rate,
    total_cost,
)
from gapregimes.metrics import peak_money

pytestmark = pytest.mark.filterwarnings("error")

EXAMPLE = Costs(rate = 0.001, fee = 3, financing = 0.06)
FULL = Costs(rate = 0.001, fee = 3, financing = 0.06, impact = 2e-6)
BAD = [-1, np.nan, np.inf, -np.inf]


def pay_every_order(money, spreads, commission, fee, moves, volumes, financing, days, switches):
    paid = 0.0
    for _ in range(1 + switches):
        for _ in ["open", "close"]:
            for spread, move, volume in zip(spreads, moves, volumes):
                paid += money * spread / 2
                paid += money * commission
                paid += money * move * (money / volume) ** 0.5
                paid += fee
    for _ in range(days):
        paid += money * financing / 365
    return paid


def test_worked_example():
    assert total_cost(10000, EXAMPLE, days = 26) == pytest.approx(10 + 12 + 42.739726)
    assert net_gain(10000, 0.01, EXAMPLE, days = 26) == pytest.approx(35.260274)
    assert cost_share(10000, 0.01, EXAMPLE, days = 26) == pytest.approx(0.64739726)
    assert total_cost(1000, EXAMPLE, days = 26) == pytest.approx(1 + 12 + 4.2739726)
    assert net_gain(1000, 0.01, EXAMPLE, days = 26) == pytest.approx(-7.2739726)
    assert cost_share(1000, 0.01, EXAMPLE, days = 26) == pytest.approx(1.72739726)


@pytest.mark.parametrize("seed", range(40))
def test_total_matches_paying_every_order(seed):
    random = np.random.default_rng(seed)
    legs = int(random.integers(1, 3))
    money = 10 ** random.uniform(2, 7)
    spreads = random.uniform(0, 0.005, legs)
    moves = random.uniform(0, 0.05, legs)
    volumes = 10 ** random.uniform(6, 10, legs)
    commission, fee, financing = random.uniform(0, [0.002, 20, 0.15])
    days, switches = int(random.integers(0, 400)), int(random.integers(0, 5))
    costs = Costs(
        rate = round_trip_rate(spreads, commission),
        fee = fee,
        financing = financing,
        impact = impact_rate(moves, volumes),
        legs = legs,
    )
    paid = pay_every_order(
        money, spreads, commission, fee, moves, volumes, financing, days, switches
    )
    assert total_cost(money, costs, days, switches) == pytest.approx(paid, rel = 1e-10)


def test_holding_days_and_switches_default_to_none():
    cost = total_cost(10000, FULL, days = 0, switches = 0)
    assert total_cost(10000, FULL) == cost
    assert net_gain(10000, 0.01, FULL) == pytest.approx(100 - cost)
    assert cost_share(10000, 0.01, FULL) == pytest.approx(cost / 100)
    assert cost_share(0.5, 0.01, Costs()) == pytest.approx(0.3)
    assert money_range(0.01, FULL) == money_range(0.01, FULL, days = 0, switches = 0)


def test_defaults_match_pass_marks():
    assert astuple(Costs()) == (0.003, 0, 0, 0, 2)
    assert total_cost(1000, Costs()) == pytest.approx(3)
    assert total_cost(1000, Costs().times(2)) == pytest.approx(6)


@pytest.mark.parametrize("costs, expected", [
    (Costs(rate = 0.004), 40),
    (Costs(rate = 0, fee = 5), 20),
    (Costs(rate = 0, fee = 5, legs = 1), 10),
    (Costs(rate = 0, financing = 0.0365), 100),
    (Costs(rate = 0, impact = 1e-5), 10),
    (Costs(rate = 0), 0),
])
def test_each_cost_alone(costs, expected):
    assert total_cost(10000, costs, days = 100) == pytest.approx(expected)


def test_each_switch_is_another_round_trip():
    once = total_cost(10000, FULL)
    assert total_cost(10000, FULL, switches = 1) == pytest.approx(2 * once)
    assert total_cost(10000, FULL, switches = 4) == pytest.approx(5 * once)
    held = total_cost(10000, FULL, days = 30, switches = 1)
    assert held == pytest.approx(2 * once + 10000 * 0.06 * 30 / 365)


def test_opening_and_closing_make_a_round_trip():
    both = change_cost(10000, FULL) + change_cost(-10000, FULL)
    assert both == pytest.approx(total_cost(10000, FULL))
    assert change_cost(0, FULL) == 0
    assert total_cost(0, FULL, days = 30, switches = 2) == 0


def test_impact_follows_the_square_root_rule():
    assert impact_rate(0.02, 1e8) == pytest.approx(4e-6)
    assert impact_rate([0.02, 0.01], [1e8, 4e8]) == pytest.approx(5e-6)
    assert impact_rate(0.02, 1e8, strength = 0.5) == pytest.approx(2e-6)
    costs = Costs(rate = 0, impact = 1e-6)
    assert total_cost(40000, costs) == pytest.approx(8 * total_cost(10000, costs))


def test_round_trip_rate_has_exact_answers():
    assert round_trip_rate(0.002) == pytest.approx(0.002)
    assert round_trip_rate([0.002, 0.001]) == pytest.approx(0.003)
    assert round_trip_rate([0.002, 0.001], commission = 0.0005) == pytest.approx(0.005)
    assert round_trip_rate(0.002, commission = 0.0005) == pytest.approx(0.003)


@pytest.mark.parametrize("factor", [0, 0.5, 2, 3])
def test_times_scales_every_charge(factor):
    scaled = FULL.times(factor)
    expected = factor * total_cost(10000, FULL, days = 50, switches = 1)
    assert total_cost(10000, scaled, days = 50, switches = 1) == pytest.approx(expected)
    assert scaled.legs == 2
    assert Costs(legs = 1).times(factor).legs == 1


def test_paying_for_more_never_costs_less():
    money = np.geomspace(1, 1e9, 200)
    assert (np.diff(total_cost(money, FULL, days = 10)) > 0).all()
    assert (np.diff(total_cost(10000, FULL, days = np.arange(100))) > 0).all()
    assert (np.diff(total_cost(10000, FULL, switches = np.arange(10))) > 0).all()


def test_single_values_lists_and_tables_agree():
    money = [0.0, 500.0, 10000.0]
    single = [total_cost(amount, FULL, days = 26) for amount in money]
    table = pd.Series(money, index = pd.bdate_range("2026-01-01", periods = 3))
    before = table.copy()
    assert total_cost(money, FULL, days = 26) == pytest.approx(single)
    assert total_cost(table, FULL, days = 26).to_numpy() == pytest.approx(single)
    assert total_cost(table, FULL, days = 26).index.equals(table.index)
    assert net_gain(table, 0.01, FULL).index.equals(table.index)
    assert change_cost(-table, FULL).to_numpy() == pytest.approx(change_cost(money, FULL))
    assert cost_share(money[1:], 0.01, FULL) == pytest.approx(
        [cost_share(amount, 0.01, FULL) for amount in money[1:]]
    )
    pd.testing.assert_series_equal(table, before)


def test_extreme_amounts_stay_exact():
    for money in [1e-6, 1e15]:
        expected = money * 0.001 + 12 + 2e-6 * money * money ** 0.5
        assert total_cost(money, FULL) == pytest.approx(expected, rel = 1e-12)


def test_break_even_without_impact_is_exact():
    low, high = money_range(0.01, EXAMPLE, days = 26)
    assert low == pytest.approx(12 / (0.01 - 0.001 - 0.06 * 26 / 365))
    assert high == np.inf


def test_break_even_without_fees_is_exact():
    low, high = money_range(0.01, Costs(rate = 0.001, impact = 1e-5))
    assert low == 0
    assert high == pytest.approx((0.009 / 1e-5) ** 2)


def test_free_trading_has_no_limits():
    assert money_range(0.01, Costs(rate = 0)) == (0, np.inf)


@pytest.mark.parametrize("seed", range(40))
def test_range_marks_where_profit_starts_and_ends(seed):
    random = np.random.default_rng(seed)
    gain = random.uniform(0.005, 0.05)
    costs = Costs(
        rate = gain * random.uniform(0, 0.2),
        fee = 10 ** random.uniform(-1, 1),
        financing = random.uniform(0, 0.1 * gain),
        impact = 10 ** random.uniform(-7, -5),
        legs = int(random.integers(1, 3)),
    )
    days, switches = int(random.integers(0, 200)), int(random.integers(0, 3))
    low, high = money_range(gain, costs, days, switches)
    assert 0 < low < high < np.inf

    def profit(money):
        return net_gain(money, gain, costs, days, switches)

    for edge in [low, high]:
        assert profit(edge) == pytest.approx(0, abs = 1e-9 * edge * gain)
        assert cost_share(edge, gain, costs, days, switches) == pytest.approx(1)
    assert (profit(np.geomspace(low, high, 500)[1:-1]) > 0).all()
    assert (profit(np.geomspace(low / 1000, low, 100)[:-1]) < 0).all()
    assert (profit(np.geomspace(high, high * 1000, 100)[1:]) < 0).all()


@pytest.mark.parametrize("gain, costs, days", [
    (0.003, Costs(), 0),
    (0.002, Costs(), 0),
    (0, Costs(rate = 0), 0),
    (0.01, Costs(rate = 0.001, financing = 0.1), 365),
    (0.01, Costs(rate = 0.001, fee = 100, impact = 1e-3), 0),
])
def test_no_amount_works_when_costs_are_too_high(gain, costs, days):
    low, high = money_range(gain, costs, days = days)
    assert (low, high) == (np.inf, 0)
    assert (net_gain(np.geomspace(1e-3, 1e12, 300), gain, costs, days = days) <= 0).all()


def test_range_closes_at_the_peak():
    margin, impact = 0.009, 1e-5
    limit = 4 * margin ** 3 / (27 * impact ** 2) / 4
    peak = peak_money(margin, impact)
    low, high = money_range(0.01, Costs(rate = 0.001, fee = 0.9999 * limit, impact = impact))
    assert low < peak < high
    assert high / low < 1.1
    closed = Costs(rate = 0.001, fee = 1.0001 * limit, impact = impact)
    assert money_range(0.01, closed) == (np.inf, 0)


def test_profit_is_highest_at_peak_money():
    costs = Costs(rate = 0.001, impact = 1e-5)
    peak = peak_money(0.01 - costs.rate, costs.impact)
    grid = np.linspace(0, 3 * peak, 30001)
    assert grid[np.argmax(net_gain(grid, 0.01, costs))] == pytest.approx(peak, rel = 1e-3)
    assert money_range(0.01, costs)[1] == pytest.approx(2.25 * peak)


def test_share_and_minimum_narrow_the_range():
    low, high = money_range(0.01, FULL, share = 0.5)
    assert cost_share(low, 0.01, FULL) == pytest.approx(0.5)
    assert cost_share(high, 0.01, FULL) == pytest.approx(0.5)
    assert money_range(0.01, FULL, share = 0.5, minimum = 5000) == (5000, high)
    assert money_range(0.01, FULL, share = 0.5, minimum = low / 2) == (low, high)
    assert money_range(0.01, EXAMPLE, minimum = 93000) == (93000, np.inf)
    small = money_range(0.01, FULL, share = 0.5, minimum = 2 * high)
    assert small[0] > small[1]


@pytest.mark.parametrize("value", BAD)
@pytest.mark.parametrize("name", ["rate", "fee", "financing", "impact"])
def test_costs_reject_bad_charges(name, value):
    with pytest.raises(ValueError, match = "^Every cost must"):
        Costs(**{name: value})


@pytest.mark.parametrize("legs", [0, 3, 1.5])
def test_costs_reject_bad_legs(legs):
    with pytest.raises(ValueError, match = "^Legs must"):
        Costs(legs = legs)


def test_costs_cannot_be_changed_by_accident():
    with pytest.raises(FrozenInstanceError):
        FULL.rate = 0


@pytest.mark.parametrize("value", BAD)
def test_functions_reject_bad_inputs(value):
    calls = [
        ("Factor", lambda: FULL.times(value)),
        ("Spreads", lambda: round_trip_rate([0.001, value])),
        ("Commission", lambda: round_trip_rate(0.001, commission = value)),
        ("Daily moves", lambda: impact_rate([0.01, value], 1e6)),
        ("Daily volumes", lambda: impact_rate(0.01, [1e6, value])),
        ("Strength", lambda: impact_rate(0.01, 1e6, strength = value)),
        ("Money", lambda: total_cost([1.0, value], FULL)),
        ("Days", lambda: total_cost(1, FULL, days = value)),
        ("Switches", lambda: total_cost(1, FULL, switches = value)),
        ("Money", lambda: net_gain(value, 0.01, FULL)),
        ("Gain", lambda: money_range(value, FULL)),
        ("Days", lambda: money_range(0.01, FULL, days = value)),
        ("Switches", lambda: money_range(0.01, FULL, switches = value)),
        ("Share and minimum", lambda: money_range(0.01, FULL, share = value)),
        ("Share and minimum", lambda: money_range(0.01, FULL, minimum = value)),
    ]
    for name, call in calls:
        with pytest.raises(ValueError, match = f"^{name} must be finite and not negative$"):
            call()


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_change_must_be_finite(value):
    with pytest.raises(ValueError, match = "^Change must"):
        change_cost(value, FULL)


def test_zero_is_rejected_where_it_makes_no_sense():
    with pytest.raises(ValueError, match = "volumes must be above zero"):
        impact_rate(0.01, [1e6, 0])
    for money, gain in [(0, 0.01), ([0, 100], 0.01), (-1, 0.01), (100, 0), (100, np.nan)]:
        with pytest.raises(ValueError, match = "above zero"):
            cost_share(money, gain, FULL)

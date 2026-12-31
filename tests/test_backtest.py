from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gapregimes import backtest
from gapregimes.backtest import hold, likely_range, money_marks, replay, target, verdict, yearly
from gapregimes.costs import Costs
from gapregimes.gaptest import gap_test

pytestmark = pytest.mark.filterwarnings("error")

RULES = Path(__file__).parents[1] / "PASS_MARKS.md"
FREE = Costs(rate = 0)


def series(values, start = "2015-01-05"):
    return pd.Series(values, index = pd.bdate_range(start, periods = len(values)), dtype = float)


def make_gap(seed, pull = 0.0, days = 3000):
    random = np.random.default_rng(seed)
    noise = 0.01 * random.standard_t(5, days)
    gap = np.zeros(days)
    average = 0.0
    for day in range(1, days):
        average += (gap[day - 1] - average) / 125
        gap[day] = gap[day - 1] - pull * (gap[day - 1] - average) + noise[day]
    return series(gap, start = "2010-01-01")


def keep_accounts(targets, moves, costs, delay, contract, money):
    wanted = []
    position = 0.0
    for goal in targets:
        if not np.isnan(goal) and abs(goal - position) > 0.5:
            position = goal
        wanted.append(position)

    def order(size):
        amount = abs(size) * money
        fees = costs.legs * costs.fee if amount > 0 else 0
        return amount * costs.rate / 2 + fees + costs.impact * amount ** 1.5 / 2

    last = len(targets) - 1
    position = 0.0
    cash = [0.0]
    for day in range(last + 1):
        change = 0.0
        if day > 0:
            nights = (targets.index[day] - targets.index[day - 1]).days
            change += money * position * moves.iloc[day]
            change -= money * abs(position) * costs.financing * nights / 365
        new = wanted[day - delay] if delay <= day < last else 0.0
        if contract is not None and day < last and contract.iloc[day] != contract.iloc[day + 1]:
            change -= order(position) + order(new)
        else:
            change -= order(new - position)
        cash.append(cash[-1] + change)
        position = new
    return np.diff(cash) / money


@pytest.mark.parametrize("seed", range(40))
def test_replay_matches_accounts_kept_by_hand(seed):
    random = np.random.default_rng(seed)
    days = 300
    dates = pd.bdate_range("2015-01-01", periods = days + 20)
    dates = dates.delete(random.choice(np.arange(1, days + 19), 20, replace = False))
    targets = pd.Series(random.uniform(-1, 1, days), index = dates)
    targets[random.random(days) < 0.1] = np.nan
    targets.iloc[0] = 0.0
    moves = pd.Series(random.normal(0, 0.01, days), index = dates)
    contract = pd.Series(np.arange(days) // 21, index = dates) if seed % 2 else None
    costs = Costs(*random.uniform(0, [0.01, 5, 0.1, 1e-5]), legs = int(random.integers(1, 3)))
    delay = int(random.integers(1, 4))
    money = 10 ** random.uniform(2, 6)
    result = replay(targets, moves, costs, delay, contract, money)
    expected = keep_accounts(targets, moves, costs, delay, contract, money)
    assert result["profit"].to_numpy() == pytest.approx(expected, abs = 1e-12)


def test_worked_example():
    targets = series([1, 1, 1, -1, -1, -1, -1])
    moves = series([np.nan, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
    result = replay(targets, moves, Costs(rate = 0.002))
    assert list(result["position"]) == [0, 0, 1, 1, 1, -1, -1]
    assert result["cost"].to_numpy() == pytest.approx([0, 0.001, 0, 0, 0.002, 0, 0.001])
    expected = [0, -0.001, 0.02, 0.03, 0.038, -0.05, -0.061]
    assert result["profit"].to_numpy() == pytest.approx(expected)


def test_each_extra_day_of_delay_shifts_the_position():
    targets = series(np.random.default_rng(0).uniform(-1, 1, 50))
    moves = series(np.zeros(50))
    first = replay(targets, moves, delay = 1)["position"]
    later = replay(targets, moves, delay = 3)["position"]
    assert list(later.iloc[4:-1]) == list(first.iloc[2:-3])


def test_switching_contracts_costs_a_round_trip():
    targets = series(np.full(8, 0.8))
    moves = series(np.zeros(8))
    contract = series([1, 1, 1, 1, 2, 2, 2, 2])
    plain = replay(targets, moves)["cost"]
    switched = replay(targets, moves, contract = contract)["cost"]
    assert (switched - plain).to_numpy() == pytest.approx([0, 0, 0, 0.8 * 0.003, 0, 0, 0, 0])
    unchanged = replay(targets, moves, contract = series(np.ones(8)))["cost"]
    pd.testing.assert_series_equal(unchanged, plain)


def test_financing_counts_every_night():
    targets = series(np.ones(12))
    costs = Costs(rate = 0, financing = 0.365)
    result = replay(targets, series(np.zeros(12)), costs)
    friday_to_monday = result["cost"][result.index.day_of_week == 0].iloc[-1]
    overnight = result["cost"][result.index.day_of_week == 3].iloc[-1]
    assert overnight == pytest.approx(0.001)
    assert friday_to_monday == pytest.approx(0.003)


def test_hold_changes_only_outside_the_band():
    goals = series([np.nan, 0.5, 0.51, 0.02, 0.01, np.nan, -0.49, -0.5, 1])
    assert list(hold(goals)) == [0, 0, 0.51, 0.51, 0.51, 0.51, -0.49, -0.49, 1]
    assert list(hold(series([-0.5, -0.6, 0.6]))) == [0, -0.6, 0.6]


def test_target_is_minus_half_the_stretch():
    noise = series(np.random.default_rng(1).normal(size = 3000))
    for gap in [make_gap(1, days = 700), noise]:
        values = gap.to_numpy()
        averages = np.lib.stride_tricks.sliding_window_view(values, 250).mean(axis = 1)
        distances = values[249:] - averages
        usual = np.lib.stride_tricks.sliding_window_view(distances, 250).std(axis = 1, ddof = 1)
        goals = target(gap)
        assert goals.iloc[:498].isna().all()
        expected = np.clip(-distances[249:] / usual / 2, -1, 1)
        assert goals.iloc[498:].to_numpy() == pytest.approx(expected, abs = 1e-9)


def test_past_results_never_depend_on_later_prices():
    gap = make_gap(2, days = 900)
    changed = gap.copy()
    changed.iloc[700:] += np.linspace(0, 2, 200)
    before = replay(target(gap), gap.diff()).loc[:gap.index[699]]
    after = replay(target(changed), changed.diff()).loc[:gap.index[699]]
    pd.testing.assert_frame_equal(before, after)


def test_profit_starts_with_the_first_signal():
    gap = make_gap(3, days = 700)
    result = replay(target(gap), gap.diff())
    assert result.index[0] == gap.index[498]
    assert result["position"].iloc[:2].eq(0).all()
    assert list(result.columns) == ["position", "cost", "profit"]


def test_money_does_not_matter_without_fees_or_impact():
    gap = make_gap(4, days = 900)
    small = replay(target(gap), gap.diff(), money = 10)["profit"]
    large = replay(target(gap), gap.diff(), money = 1e7)["profit"]
    assert small.to_numpy() == pytest.approx(large.to_numpy())
    costs = Costs(fee = 0.001)
    pd.testing.assert_frame_equal(
        replay(target(gap), gap.diff(), costs), replay(target(gap), gap.diff(), costs, money = 1)
    )
    costs = Costs(fee = 1, impact = 1e-6)
    tiny = yearly(replay(target(gap), gap.diff(), costs, money = 100)["profit"])
    middle = yearly(replay(target(gap), gap.diff(), costs, money = 1e5)["profit"])
    huge = yearly(replay(target(gap), gap.diff(), costs, money = 1e9)["profit"])
    assert tiny < middle and huge < middle


def test_yearly_is_the_daily_average_times_trading_days():
    assert yearly(series([0.001, -0.002, 0.004])) == pytest.approx(0.252)


def test_likely_range_has_known_answers():
    assert likely_range(series(np.full(300, 0.001))) == pytest.approx((0.252, 0.252))
    profit = series(np.random.default_rng(5).normal(0.0004, 0.01, 5040))
    low, high = likely_range(profit)
    spread = 1.645 * profit.std() * 252 / np.sqrt(5040)
    assert (low + high) / 2 == pytest.approx(yearly(profit), abs = 0.01)
    assert (high - low) / 2 == pytest.approx(spread, rel = 0.15)
    assert likely_range(profit, block = 60, draws = 5000, seed = 0) == (low, high)
    assert likely_range(series(np.full(20, 0.001))) == pytest.approx((0.252, 0.252))


def test_likely_range_uses_whole_blocks():
    waves = series(np.tile(np.repeat([0.01, -0.01], 60), 20))
    low, high = likely_range(waves)
    mixed = series(np.random.default_rng(6).permutation(waves.to_numpy()))
    assert high - low > 3 * np.subtract(*likely_range(mixed)[::-1])


def test_money_marks_match_the_replay():
    gap = make_gap(7, pull = 0.03)
    split = gap.index[1700]
    marks = money_marks(target(gap), gap.diff(), split)
    profit = replay(target(gap), gap.diff())["profit"]
    tough = replay(target(gap), gap.diff(), Costs(rate = 0.006), delay = 2)["profit"]
    total = np.cumsum(profit.to_numpy())
    peak = np.maximum.accumulate(np.maximum(total, 0))
    assert marks["yearly"] == pytest.approx(yearly(profit))
    assert marks["early"] == pytest.approx(yearly(profit.iloc[:1700 - 498]))
    assert marks["late"] == pytest.approx(yearly(profit.iloc[1700 - 498:]))
    assert marks["tough_yearly"] == pytest.approx(yearly(tough))
    assert marks["worst_fall"] == pytest.approx((total - peak).min())
    assert marks["sharpe"] == pytest.approx(profit.mean() / profit.std() * 252 ** 0.5)
    assert marks["range"] == likely_range(profit)
    assert marks["lasting"] and marks["tough"]


def test_a_loss_from_the_start_counts_as_a_fall():
    targets = series(np.ones(100))
    marks = money_marks(targets, series(np.full(100, -0.01)), targets.index[50], FREE)
    assert marks["worst_fall"] == pytest.approx(-0.98)


@pytest.mark.parametrize("first, second, lasting", [
    (0.001, 0.001, True),
    (0.001, -0.001, False),
    (-0.001, 0.001, False),
    (0, 0.001, False),
    (0.001, 0, False),
    (0, 0, False),
])
def test_both_periods_must_make_money(first, second, lasting):
    moves = series(np.repeat([first, second], 200))
    targets = series(np.ones(400))
    marks = money_marks(targets, moves, moves.index[200], FREE)
    assert marks["lasting"] is lasting
    assert (marks["sharpe"] == 0) is (first == second == 0)
    if first == second == 0:
        assert not marks["tough"]


def test_tough_mark_catches_thin_profits():
    targets = series(np.tile(np.repeat([1, -1], 10), 30))
    position = replay(targets, series(np.zeros(600)))["position"]
    for daily, tough in [(0.0005, False), (0.002, True)]:
        marks = money_marks(targets, daily * np.sign(position), targets.index[300])
        assert marks["lasting"]
        assert marks["tough"] is tough


def test_marks_use_the_costs_and_contracts_given():
    gap = make_gap(8, pull = 0.03)
    split = gap.index[1700]
    contract = pd.Series(gap.index.to_period("M").astype(str), index = gap.index)
    plain = money_marks(target(gap), gap.diff(), split)
    dear = money_marks(target(gap), gap.diff(), split, costs = Costs(rate = 0.01))
    switched = money_marks(target(gap), gap.diff(), split, contract = contract)
    for name in ["yearly", "tough_yearly"]:
        assert dear[name] < plain[name]
        assert switched[name] < plain[name]


def test_real_gap_passes_and_random_walk_fails():
    real = make_gap(0, pull = 0.03)
    result = verdict(real)
    assert result["passed"]
    assert result | gap_test(real) == result
    assert result["early"] > 0 and result["late"] > 0
    for seed in range(5):
        assert not verdict(make_gap(seed))["passed"]


@pytest.mark.parametrize("failed", ["real", "lasting", "tough", "alive", None])
def test_one_failed_mark_fails_the_gap(monkeypatch, failed):
    gap = make_gap(9, days = 600)
    split = gap.index[550]
    first = {"real": True, "alive": True, "split": split}
    second = {"lasting": True, "tough": True}
    for part in [first, second]:
        if failed in part:
            part[failed] = False
    monkeypatch.setattr(backtest, "gap_test", lambda gap, tested: dict(first))
    monkeypatch.setattr(backtest, "money_marks", lambda *options: dict(second))
    assert verdict(gap)["passed"] is (failed is None)


def test_verdict_passes_every_choice_on():
    gap = make_gap(0, pull = 0.03)
    contract = pd.Series(gap.index.to_period("M").astype(str), index = gap.index)
    base = verdict(gap)
    assert verdict(gap, tested = 5)["needed"] == pytest.approx(0.995)
    assert verdict(gap, costs = Costs(rate = 0.01))["yearly"] < base["yearly"]
    assert verdict(gap, contract = contract)["yearly"] < base["yearly"]


def test_level_and_direction_do_not_matter():
    gap = make_gap(10, pull = 0.02, days = 1200)
    base = replay(target(gap), gap.diff())["profit"].to_numpy()
    for changed in [gap + 4, -gap]:
        result = replay(target(changed), changed.diff())["profit"].to_numpy()
        assert result == pytest.approx(base, abs = 1e-9)


def test_settings_match_pass_marks_file():
    rules = RULES.read_text(encoding = "utf-8")
    assert "| Position | Minus half the stretch, limited to between -1 and 1 |" in rules
    assert "only if it is more than 0.5 from target" in rules
    assert "| Delay | One day after the signal |" in rules
    assert "| Cost | 0.3% for a round trip |" in rules
    assert "costs doubled and trades one extra day late" in rules
    assert "costs a full round trip on the position held" in rules
    assert backtest.BAND == 0.5
    assert Costs().rate == 0.003


def test_inputs_are_not_changed():
    gap = make_gap(11, days = 700)
    targets, moves = target(gap), gap.diff()
    copies = targets.copy(), moves.copy()
    money_marks(targets, moves, gap.index[600])
    pd.testing.assert_series_equal(targets, copies[0])
    pd.testing.assert_series_equal(moves, copies[1])


def test_bad_inputs_are_rejected():
    targets, moves = series([0, 1, 1, 0]), series([np.nan, 0.01, 0.01, 0.01])
    broken = moves.copy()
    broken.iloc[1] = np.nan
    cases = [
        ("Delay must be at least 1", lambda: replay(targets, moves, delay = 0)),
        ("same days", lambda: replay(targets, moves.iloc[1:])),
        ("Moves must be finite", lambda: replay(targets, broken)),
        ("Moves must be finite", lambda: replay(targets, moves.replace(0.01, np.inf))),
        ("between -1 and 1", lambda: replay(targets * 1.01, moves)),
        ("between -1 and 1", lambda: hold(series([0, -1.5]))),
    ]
    for message, call in cases:
        with pytest.raises(ValueError, match = message):
            call()

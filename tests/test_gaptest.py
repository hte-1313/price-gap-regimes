from math import lgamma
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gapregimes import gaptest
from gapregimes.gaptest import (
    average_chance,
    gap_test,
    half_life,
    log_belief,
    observations,
    snap_back,
    split_day,
)

pytestmark = pytest.mark.filterwarnings("error")

RULES = Path(__file__).parents[1] / "PASS_MARKS.md"


def make_gap(seed, pull = 0.0, days = 3000, stop = None, start = "2010-01-01"):
    random = np.random.default_rng(seed)
    noise = 0.01 * random.standard_t(5, days)
    gap = np.zeros(days)
    average = 0.0
    for day in range(1, days):
        average += (gap[day - 1] - average) / 125
        working = pull if stop is None or day < stop else 0.0
        gap[day] = gap[day - 1] - working * (gap[day - 1] - average) + noise[day]
    return pd.Series(gap, index = pd.bdate_range(start, periods = days))


def make_moves(seed, days, tail, strength):
    random = np.random.default_rng(seed)
    pull = random.normal(size = days)
    return pull, strength * pull + random.standard_t(tail, days)


def run_mcmc(pull, move, seed, draws = 12000, warmup = 1000):
    random = np.random.default_rng(seed)
    tails = 2 + np.geomspace(0.02, 150, 60)
    heights = [lgamma((tail + 1) / 2) - lgamma(tail / 2) - np.log(tail) / 2 for tail in tails]
    prior = np.log(tails - 2) - tails / 10
    strength, scale, tail = 0.0, np.var(move), 6.0
    kept = []
    for draw in range(draws):
        error = move - strength * pull
        weight = random.gamma((tail + 1) / 2, size = len(move)) * 2 / (tail + error ** 2 / scale)
        precision = weight @ pull ** 2 / scale + 1 / 0.04 ** 2
        centre = (weight * pull) @ move / scale / precision
        strength = random.normal(centre, precision ** -0.5)
        error = move - strength * pull
        scale = weight @ error ** 2 / 2 / random.gamma(len(move) / 2)
        if draw % 5 == 0:
            fit = np.log1p(np.outer(1 / tails, error ** 2 / scale)).sum(axis = 1)
            belief = len(move) * np.array(heights) - (tails + 1) / 2 * fit + prior
            belief = np.exp(belief - belief.max())
            tail = random.choice(tails, p = belief / belief.sum())
        if draw >= warmup:
            kept.append(strength)
    return np.mean(np.array(kept) > 0), np.mean(kept)


def add_up_everything(pull, move):
    size = np.std(move)
    reach = min(0.3, 14 * size / np.sqrt(len(move)))
    strengths = np.linspace(-reach, reach, 121)
    squares = (move - np.outer(strengths, pull)) ** 2
    total = np.zeros(121)
    for tail in 2 + np.geomspace(1e-3, 200, 90):
        height = lgamma((tail + 1) / 2) - lgamma(tail / 2) - np.log(tail) / 2
        for scale in size * np.geomspace(0.1, 2, 90):
            fit = np.log1p(squares / scale ** 2 / tail).sum(axis = 1)
            logs = len(move) * (height - np.log(scale)) - (tail + 1) / 2 * fit
            logs += np.log(tail - 2) - tail / 10 - strengths ** 2 / 0.0032
            total += np.exp(logs + len(move) * (np.log(size) + 1.2))
    above = total[61:].sum() + total[60] / 2
    return above / total.sum(), strengths @ total / total.sum()


@pytest.mark.parametrize("scale", [1e-3, 1, 1e3])
@pytest.mark.parametrize("seed, tail", [(31, 2.3), (32, 4), (33, 1000)])
def test_chance_agrees_with_adding_up_everything(seed, tail, scale):
    pull, move = make_moves(seed, 150, tail, 0.05)
    chance, mean = snap_back(pull, scale * move)
    exact_chance, exact_mean = add_up_everything(pull, scale * move)
    assert chance == pytest.approx(exact_chance, abs = 1e-3)
    assert mean == pytest.approx(exact_mean, abs = 2e-4 * min(1, scale))


@pytest.mark.parametrize("seed, days, tail, strength", [
    (1, 300, 3, 0.0),
    (2, 300, 30, 0.05),
    (3, 900, 2.3, 0.03),
    (4, 900, 5, -0.02),
    (5, 1500, 4, 0.02),
    (6, 1500, 100, 0.0),
])
def test_chance_agrees_with_mcmc(seed, days, tail, strength):
    pull, move = make_moves(seed, days, tail, strength)
    chance, mean = snap_back(pull, move)
    sampled_chance, sampled_mean = run_mcmc(pull, move, seed)
    assert chance == pytest.approx(sampled_chance, abs = 0.02)
    assert mean == pytest.approx(sampled_mean, abs = 0.002)


@pytest.mark.parametrize("scale", [1e-4, 1, 1e4])
@pytest.mark.parametrize("tail", [2.1, 5, 1000])
def test_finer_grid_gives_the_same_answer(monkeypatch, scale, tail):
    pull, move = make_moves(7, 250, tail, 0.1)
    chance, mean = snap_back(pull, scale * move)
    monkeypatch.setattr(gaptest, "POINTS", 61)
    exact_chance, exact_mean = snap_back(pull, scale * move)
    assert chance == pytest.approx(exact_chance, abs = 5e-4)
    assert mean == pytest.approx(exact_mean, abs = 1e-4 * min(1, scale))


def test_opposite_moves_give_the_opposite_answer():
    pull, move = make_moves(8, 500, 4, 0.05)
    chance, mean = snap_back(pull, move)
    opposite_chance, opposite_mean = snap_back(pull, -move)
    assert chance + opposite_chance == pytest.approx(1, abs = 1e-3)
    assert mean == pytest.approx(-opposite_mean, abs = 1e-4)
    assert snap_back(-pull, -move) == pytest.approx((chance, mean), abs = 1e-6)


def test_no_information_leaves_belief_at_even():
    _, move = make_moves(9, 500, 4, 0)
    chance, mean = snap_back(np.full(500, 1e-9), move)
    assert chance == pytest.approx(0.5, abs = 1e-3)
    assert mean == pytest.approx(0, abs = 1e-4)


def test_overwhelming_evidence_is_certain_but_still_cautious():
    pull, move = make_moves(10, 2000, 5, 0.5)
    chance, mean = snap_back(pull, move)
    assert chance == pytest.approx(1, abs = 1e-9)
    assert 0 < mean < 0.5
    chance, mean = snap_back(pull, move - pull)
    assert chance == pytest.approx(0, abs = 1e-9)
    assert -0.5 < mean < 0


def test_log_belief_matches_the_formula():
    pull, move = make_moves(11, 50, 4, 0.1)

    def slow(strength, scale, tail):
        total = -(strength ** 2) / (2 * 0.04 ** 2) + np.log(tail - 2) - 0.1 * tail
        for x, y in zip(pull, move):
            error = (y - strength * x) / scale
            total += lgamma((tail + 1) / 2) - lgamma(tail / 2) - 0.5 * np.log(tail)
            total -= np.log(scale) + (tail + 1) / 2 * np.log(1 + error ** 2 / tail)
        return total

    for strength, scale, tail in [(0, 1, 5), (0.03, 0.7, 2.5), (-0.1, 2, 40)]:
        squares = (move - strength * pull) ** 2
        fast = log_belief(strength, np.log(scale), np.log(tail - 2), squares)
        assert fast == pytest.approx(slow(strength, scale, tail))


def test_observations_match_a_trade_made_a_day_late():
    gap = make_gap(12, days = 700)
    table = observations(gap)
    values = gap.to_numpy()
    assert table.index[0] == gap.index[498]
    assert table.index[-1] == gap.index[-7]
    for day in [498, 600, 693]:
        row = table.loc[gap.index[day]]
        distances = [values[i] - values[i - 249:i + 1].mean() for i in range(day - 249, day + 1)]
        moves = np.diff(values[:day + 1]) ** 2
        weights = 0.5 ** (np.arange(day)[::-1] / 20)
        usual = (5 * weights @ moves / weights.sum()) ** 0.5
        stretched = distances[-1] / np.std(distances, ddof = 1)
        assert row["pull"] == pytest.approx(-np.clip(stretched, -4, 4))
        assert row["move"] == pytest.approx((values[day + 6] - values[day + 1]) / usual)
        assert row["distance"] == pytest.approx(distances[-1])
        assert row["usual"] == pytest.approx(usual)


def test_signal_never_uses_later_prices():
    gap = make_gap(13, days = 800)
    changed = gap.copy()
    changed.iloc[700:] += np.linspace(0, 3, 100)
    before, after = observations(gap), observations(changed)
    known = ["pull", "distance", "usual"]
    pd.testing.assert_frame_equal(
        before.loc[:gap.index[699], known], after.loc[:gap.index[699], known]
    )
    same_moves = before["move"].loc[:gap.index[693]]
    pd.testing.assert_series_equal(same_moves, after["move"].loc[:gap.index[693]])


def test_very_quiet_days_are_left_out():
    gap = 1e-3 * make_gap(24, days = 1500)
    gap.iloc[800:1100] = gap.iloc[800]
    table = observations(gap)
    assert table["usual"].min() > 1e-6
    assert np.isfinite(table).all(axis = None)
    assert not table.index.isin(gap.index[1050:1100]).any()
    assert gap.index[1110:1490].isin(table.index).all()


def test_half_life_has_exact_answers():
    distance = np.array([-2.0, 1.0, 3.0])
    table = pd.DataFrame({"pull": -distance, "distance": distance, "usual": 1.0})
    assert half_life(0.5, table) == pytest.approx(5)
    assert half_life(1 - 0.5 ** 0.1, table) == pytest.approx(50)
    assert half_life(0.25, table.assign(usual = 2.0)) == pytest.approx(5)
    assert half_life(0, table) == np.inf
    assert half_life(-0.1, table) == np.inf
    assert 0 < half_life(5, table) < 1


@pytest.mark.parametrize("start, end, expected", [
    ("2003-01-01", "2020-01-01", "2008-01-01"),
    ("1990-01-01", "2008-01-02", "2008-01-01"),
    ("2003-01-02", "2015-01-01", None),
    ("2010-01-01", "2010-01-07", "2010-01-05"),
    ("2002-12-26", "2008-01-01", None),
])
def test_split_day_follows_the_rule(start, end, expected):
    days = pd.bdate_range(start, end)
    expected = days[len(days) // 2] if expected is None else pd.Timestamp(expected)
    assert split_day(days) == expected


def test_every_starting_day_counts_equally():
    table = observations(make_gap(14, days = 1200))
    chances = []
    for day in range(5):
        part = table.iloc[day::5]
        chances.append(snap_back(part["pull"].to_numpy(), part["move"].to_numpy()))
    assert average_chance(table) == pytest.approx(np.mean(chances, axis = 0))
    assert np.ptp([chance for chance, _ in chances]) > 0.01


@pytest.mark.parametrize("seed", range(6))
def test_random_walks_are_not_called_real(seed):
    result = gap_test(make_gap(seed))
    assert not (result["real"] and result["alive"])
    assert result["half_life"] > 100


@pytest.mark.parametrize("seed", range(4))
def test_real_gaps_are_found(seed):
    result = gap_test(make_gap(seed, pull = 0.03))
    assert result["real"] and result["alive"]
    assert result["chance"] > 0.99
    assert result["half_life"] < 100


@pytest.mark.parametrize("seed", [2, 4])
def test_gap_that_stopped_working_is_caught(seed):
    result = gap_test(make_gap(seed, pull = 0.12, days = 4000, stop = 2500))
    assert result["real"]
    assert not result["alive"]
    assert result["late_chance"] < 0.8 < result["chance"]


def test_later_period_uses_only_later_days():
    gap = make_gap(15)
    result = gap_test(gap)
    table = observations(gap)
    assert result["split"] == table.index[len(table) // 2]
    later = table[table.index >= result["split"]]
    assert result["late_chance"] == pytest.approx(average_chance(later)[0])
    assert result["chance"] == pytest.approx(average_chance(table)[0])


def test_units_level_and_direction_do_not_matter():
    gap = make_gap(16, pull = 0.01)
    result = gap_test(gap)
    for changed in [gap + 5, 40 * gap, -gap]:
        other = gap_test(changed)
        for name in ["chance", "late_chance", "half_life"]:
            assert other[name] == pytest.approx(result[name], rel = 1e-3, abs = 1e-3)


def test_more_gaps_tested_raises_the_bar():
    gap = make_gap(17)
    assert gap_test(gap)["needed"] == pytest.approx(0.975)
    assert gap_test(gap, tested = 2)["needed"] == pytest.approx(0.9875)
    assert gap_test(gap, tested = 9)["needed"] == pytest.approx(1 - 0.025 / 9)


@pytest.mark.parametrize("chance, late, real, alive", [
    (0.975, 0.8, False, False),
    (0.9751, 0.8001, True, True),
])
def test_marks_must_be_beaten_not_met(monkeypatch, chance, late, real, alive):
    answers = iter([np.array([chance, 0.1]), np.array([late, 0.1])])
    monkeypatch.setattr(gaptest, "average_chance", lambda table: next(answers))
    result = gap_test(make_gap(18))
    assert (result["real"], result["alive"]) == (real, alive)


def test_settings_match_pass_marks_file():
    rules = RULES.read_text(encoding = "utf-8")
    assert "above 97.5%" in rules and "above 80%" in rules
    assert "1 - 0.025 / number of gaps tested" in rules
    assert "| Starting belief | Normal, mean = 0, standard deviation = 0.04 |" in rules
    assert "next 5-day move" in rules and "starting one day late" in rules
    assert "Every fifth day, averaged over all five" in rules
    assert "1 January 2008 if there are at least 5 years before it" in rules
    assert "| Minimum history | 2,500 trading days |" in rules
    assert "stood still for more than 20% of weeks is rejected" in rules
    assert gaptest.STILL_LIMIT == 0.2
    assert (gaptest.HOLD, gaptest.DELAY, gaptest.BELIEF) == (5, 1, 0.04)
    assert gaptest.MINIMUM_DAYS == 2500
    assert gaptest.SPLIT == pd.Timestamp("2008-01-01")


def test_result_is_simple_and_input_is_untouched():
    gap = make_gap(19, days = 2500)
    before = gap.copy()
    result = gap_test(gap)
    pd.testing.assert_series_equal(gap, before)
    assert list(result) == [
        "chance", "needed", "real", "split", "late_chance", "alive", "half_life"
    ]
    assert [type(result[name]) for name in ["chance", "late_chance", "half_life"]] == [float] * 3
    assert type(result["real"]) is bool and type(result["alive"]) is bool
    assert gap_test(gap) == result


def test_bad_gaps_are_rejected():
    gap = make_gap(20, days = 2500)
    broken = {
        "in order": gap.iloc[::-1],
        "appear once": pd.concat([gap, gap.iloc[-1:]]),
        "missing or infinite": gap.where(gap.index != gap.index[9]),
        "infinite values": gap.replace(gap.iloc[9], np.inf),
        "Need 2500 trading days, found 2499": gap.iloc[1:],
    }
    for message, bad in broken.items():
        with pytest.raises(ValueError, match = message):
            gap_test(bad)
    with pytest.raises(ValueError, match = "at least 1"):
        gap_test(gap, tested = 0)


def test_frozen_prices_are_rejected():
    gap = make_gap(21, days = 2500)
    gap.iloc[600:] = gap.iloc[600]
    with pytest.raises(ValueError, match = "stood still too often"):
        gap_test(gap)


@pytest.mark.parametrize("still, allowed", [(100, True), (101, False)])
def test_standing_still_has_a_clear_limit(still, allowed):
    table = observations(make_gap(23, days = 1100)).iloc[:500].copy()
    table.iloc[:still, table.columns.get_loc("move")] = 0.0
    if allowed:
        assert 0 < average_chance(table)[0] < 1
    else:
        with pytest.raises(ValueError, match = "stood still too often"):
            average_chance(table)


def test_too_few_usable_days_are_rejected():
    table = observations(make_gap(22, days = 900))
    assert len(average_chance(table.iloc[:250])) == 2
    with pytest.raises(ValueError, match = "Too few usable days: 249"):
        average_chance(table.iloc[:249])

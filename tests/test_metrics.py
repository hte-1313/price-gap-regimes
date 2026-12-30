import numpy as np
import pandas as pd
import pytest

from gapregimes.metrics import (
    capital_load,
    jumpiness,
    market_metrics,
    peak_money,
    price_gap,
    stretch,
    surprise,
    top_share,
    volatility,
)

pytestmark = pytest.mark.filterwarnings("error")

METRICS = [volatility, jumpiness, surprise, stretch]
SCALE_FREE = [jumpiness, surprise, stretch]
FIRST_VALUE = [(volatility, 1), (jumpiness, 60), (stretch, 498), (surprise, 501)]


def series(values):
    return pd.Series(values, index = pd.bdate_range("2015-01-01", periods = len(values)))


def make_prices(seed, start = 80.0, days = 1500):
    moves = 0.01 * np.random.default_rng(seed).standard_t(4, days)
    return series(start * np.exp(moves.cumsum()))


def gap_from_moves(moves):
    return series(np.concatenate([[0.0], np.cumsum(moves)]))


def same(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol = 1e-8, atol = 1e-11)


def windows(values, size):
    return np.lib.stride_tricks.sliding_window_view(values, size)


def pad(values, length):
    return np.concatenate([np.full(length - len(values), np.nan), values])


def expected_volatility(gap, half_life = 20):
    decay = 0.5 ** (1 / half_life)
    result = [np.nan]
    total = 0.0
    weight = 0.0
    for move in np.diff(gap.to_numpy()):
        total = decay * total + move ** 2
        weight = decay * weight + 1
        result.append((total / weight) ** 0.5)
    return np.array(result)


def expected_jumpiness(gap, window = 60, largest = 3):
    squared = np.sort(windows(np.diff(gap.to_numpy()) ** 2, window), axis = 1)
    return pad(squared[:, -largest:].sum(axis = 1) / squared.sum(axis = 1), len(gap))


def expected_surprise(gap, short = 20, long = 500):
    freedom = 5
    usual = expected_volatility(gap)[1:-1]
    scaled = np.clip(np.diff(gap.to_numpy())[1:] / usual, -8, 8)
    score = (freedom + 1) / 2 * np.log(1 + scaled ** 2 / (freedom - 2))
    recent = windows(score, short).mean(axis = 1)[long - short:]
    normal = windows(score, long).mean(axis = 1)
    return pad(recent - normal, len(gap))


def expected_stretch(gap, window = 250):
    values = gap.to_numpy()
    distance = values[window - 1:] - windows(values, window).mean(axis = 1)
    usual = windows(distance, window).std(axis = 1, ddof = 1)
    return pad(np.minimum(np.abs(distance[window - 1:]) / usual, 4), len(gap))


@pytest.fixture(params = [0, 1, 2])
def pair(request):
    return make_prices(request.param), make_prices(request.param + 100, start = 75.0)


@pytest.fixture
def gap(pair):
    return price_gap(*pair)


def test_price_gap_is_log_ratio():
    result = price_gap(series([100.0, 110.0, 50.0]), series([100.0, 100.0, 100.0]))
    same(result, [0.0, np.log(1.1), -np.log(2)])


def test_price_gap_accepts_prices_below_one():
    result = price_gap(series([0.5, 0.25]), series([0.5, 0.001]))
    same(result, [0.0, np.log(250)])


def test_price_gap_keeps_only_shared_days():
    a = make_prices(0)
    b = make_prices(1)
    missing = a.copy()
    missing.iloc[5] = np.nan
    result = price_gap(missing, b.drop(b.index[9]))
    kept = a.index.delete([5, 9])
    assert result.index.equals(kept)
    same(result, np.log(a[kept] / b[kept]))


def test_price_gap_sorts_dates(pair):
    a, b = pair
    result = price_gap(a.iloc[::-1], b.sample(frac = 1, random_state = 0))
    assert result.index.is_monotonic_increasing
    same(result, price_gap(a, b))


@pytest.mark.parametrize("bad", [0.0, -37.63, np.inf])
@pytest.mark.parametrize("side", [0, 1])
def test_price_gap_rejects_bad_prices(bad, side):
    prices = [make_prices(0), make_prices(1)]
    prices[side].iloc[3] = bad
    with pytest.raises(ValueError, match = "above zero"):
        price_gap(*prices)


@pytest.mark.parametrize("side", [0, 1])
def test_price_gap_rejects_repeated_dates(side):
    prices = [make_prices(0), make_prices(1)]
    prices[side] = pd.concat([prices[side], prices[side].iloc[:1]])
    with pytest.raises(ValueError, match = "appear once"):
        price_gap(*prices)


def test_price_gap_rejects_no_shared_dates():
    prices = make_prices(0)
    with pytest.raises(ValueError, match = "share no dates"):
        price_gap(prices.iloc[:100], prices.iloc[200:])


@pytest.mark.parametrize("half_life", [1, 5, 20, 120])
def test_volatility_matches_formula(gap, half_life):
    same(volatility(gap, half_life = half_life), expected_volatility(gap, half_life))


@pytest.mark.parametrize("window, largest", [(60, 3), (20, 1), (100, 10)])
def test_jumpiness_matches_formula(gap, window, largest):
    result = jumpiness(gap, window = window, largest = largest)
    same(result, expected_jumpiness(gap, window, largest))


@pytest.mark.parametrize("short, long", [(20, 500), (5, 60)])
def test_surprise_matches_formula(gap, short, long):
    result = surprise(gap, short = short, long = long)
    same(result, expected_surprise(gap, short, long))


@pytest.mark.parametrize("window", [250, 40])
def test_stretch_matches_formula(gap, window):
    same(stretch(gap, window = window), expected_stretch(gap, window))


def test_defaults_match_pass_marks(gap):
    same(volatility(gap), expected_volatility(gap))
    same(jumpiness(gap), expected_jumpiness(gap))
    same(surprise(gap), expected_surprise(gap))
    same(stretch(gap), expected_stretch(gap))


def test_equal_moves_have_exact_answers():
    signs = np.random.default_rng(0).choice([-1, 1], 1000)
    gap = gap_from_moves(0.02 * signs)
    same(volatility(gap).iloc[1:], np.full(1000, 0.02))
    same(jumpiness(gap).iloc[60:], np.full(941, 3 / 60))
    same(surprise(gap).iloc[501:], np.zeros(500))


def test_volatility_halves_variance_after_one_half_life():
    moves = np.zeros(3000)
    moves[2000] = 1.0
    variance = volatility(gap_from_moves(moves)) ** 2
    assert variance.iloc[2021] / variance.iloc[2001] == pytest.approx(0.5)


def test_top_share_has_exact_answers():
    assert top_share(np.array([1.0, 5.0, 2.0, 2.0]), 1) == pytest.approx(0.5)
    assert top_share(np.array([1.0, 5.0, 2.0, 2.0]), 2) == pytest.approx(0.7)
    assert top_share(np.array([1.0, 5.0, 2.0, 2.0]), 4) == pytest.approx(1.0)
    assert np.isnan(top_share(np.zeros(4), 2))


def test_one_jump_is_noticed(gap):
    jumped = gap.copy()
    jumped.iloc[1000:] += 1.0
    assert jumpiness(jumped).iloc[1000] > 0.9
    assert surprise(jumped).iloc[1000] > surprise(gap).iloc[1000]
    assert stretch(jumped).iloc[1000] > 2


def test_one_huge_day_has_limited_effect(gap):
    results = []
    for size in [10.0, 1000.0]:
        jumped = gap.copy()
        jumped.iloc[1000:] += size
        results.append((surprise(jumped).iloc[1000], stretch(jumped).iloc[1000]))
    assert results[0][0] == pytest.approx(results[1][0])
    assert results[0][1] == results[1][1] == 4


@pytest.mark.parametrize("metric", METRICS)
def test_metrics_never_use_the_future(gap, metric):
    full = metric(gap)
    for end in [2, 61, 499, 502, 900, 1499]:
        same(metric(gap.iloc[:end]), full.iloc[:end])
    changed = gap.copy()
    changed.iloc[1000:] += 5.0
    same(metric(changed).iloc[:1000], full.iloc[:1000])


@pytest.mark.parametrize("metric", METRICS)
def test_metrics_ignore_level_and_direction(gap, metric):
    same(metric(gap + 3), metric(gap))
    same(metric(-gap), metric(gap))


@pytest.mark.parametrize("metric", SCALE_FREE)
@pytest.mark.parametrize("scale", [0.1, 100])
def test_scale_free_metrics_ignore_scale(gap, metric, scale):
    same(metric(scale * gap), metric(gap))


def test_volatility_grows_with_scale(gap):
    same(volatility(3 * gap), 3 * volatility(gap))


@pytest.mark.parametrize("metric, first", FIRST_VALUE)
def test_first_value_arrives_on_time(gap, metric, first):
    result = metric(gap)
    assert result.iloc[:first].isna().all()
    assert np.isfinite(result.iloc[first:]).all()


def test_metrics_stay_in_range(gap):
    assert volatility(gap).dropna().gt(0).all()
    assert jumpiness(gap).dropna().between(3 / 60, 1).all()
    assert stretch(gap).dropna().between(0, 4).all()
    assert surprise(gap).dropna().abs().le(3 * np.log(1 + 64 / 3)).all()


def test_flat_prices_give_blanks():
    gap = gap_from_moves(np.zeros(1000))
    assert volatility(gap).iloc[1:].eq(0).all()
    for metric in SCALE_FREE:
        assert metric(gap).isna().all()


def test_frozen_prices_raise_no_alarm(gap):
    frozen = gap.copy()
    frozen.iloc[600:] = frozen.iloc[600]
    assert np.isnan(jumpiness(frozen).iloc[-1])
    assert np.isnan(stretch(frozen).iloc[-1])
    assert np.isnan(surprise(frozen).iloc[-1])


@pytest.mark.parametrize("size, visible", [(2e-6, True), (4e-7, False)])
def test_noise_floor(size, visible):
    gap = series(size * (-1.0) ** np.arange(1000))
    assert np.isfinite(stretch(gap).iloc[-1]) == visible
    assert np.isfinite(surprise(gap).iloc[-1]) == visible
    if visible:
        assert stretch(gap).iloc[-1] == pytest.approx(np.sqrt(249 / 250))


def test_metrics_do_not_change_their_input(gap):
    before = gap.copy()
    for metric in METRICS:
        metric(gap)
    pd.testing.assert_series_equal(gap, before)


@pytest.mark.parametrize("edge, impact", [(0.109, 1.54e-4), (0.02, 1e-3), (0.5, 0.01)])
def test_peak_money_is_the_best_amount(edge, impact):
    def profit(money):
        return money * (edge - impact * np.sqrt(money))

    peak = peak_money(edge, impact)
    assert profit(peak) > profit(0.999 * peak)
    assert profit(peak) > profit(1.001 * peak)
    assert profit(peak) >= profit(np.linspace(0, 4 * peak, 100001)).max()
    assert profit(2.25 * peak) == pytest.approx(0, abs = 1e-9 * profit(peak))


@pytest.mark.parametrize("load, share", [(0.25, 1 / 3), (1, 2 / 3), (2.25, 1)])
def test_capital_regime_edges(load, share):
    money = load * peak_money(0.1, 0.001)
    assert 0.001 * np.sqrt(money) / 0.1 == pytest.approx(share)


@pytest.mark.parametrize("edge", [0, -0.1])
def test_no_edge_means_no_money(edge):
    assert peak_money(edge, 0.01) == 0


@pytest.mark.parametrize(
    "edge, impact",
    [(0.1, 0), (0.1, -0.01), (0.1, np.nan), (np.nan, 0.01), (np.inf, 0.01)],
)
def test_peak_money_rejects_bad_inputs(edge, impact):
    with pytest.raises(ValueError, match = "Edge must be finite"):
        peak_money(edge, impact)


def test_capital_load_has_exact_answers():
    assert capital_load(50, 200) == 0.25
    assert capital_load(450, 200) == 2.25
    assert capital_load(1, 0.5) == 2
    assert capital_load(0, 200) == 0
    assert capital_load(0, 0) == 0
    assert capital_load(1, 0) == np.inf


@pytest.mark.parametrize(
    "money, peak",
    [(-0.5, 5), (1, -0.5), (np.nan, 5), (5, np.nan), (np.inf, 5), (5, np.inf)],
)
def test_capital_load_rejects_bad_amounts(money, peak):
    with pytest.raises(ValueError, match = "not negative"):
        capital_load(money, peak)


def test_market_metrics_combines_every_metric(pair):
    gap = price_gap(*pair)
    result = market_metrics(*pair)
    assert list(result.columns) == ["gap", "volatility", "jumpiness", "surprise", "stretch"]
    assert result.index.equals(gap.index)
    same(result["gap"], gap)
    for metric in METRICS:
        same(result[metric.__name__], metric(gap))


def test_market_metrics_ignores_units_and_order(pair):
    a, b = pair
    result = market_metrics(a, b).drop(columns = "gap")
    same(market_metrics(7 * a, 0.3 * b).drop(columns = "gap"), result)
    same(market_metrics(b, a).drop(columns = "gap"), result)

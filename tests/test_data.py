import numpy as np
import pandas as pd
import polars as pl
import pytest

from gapregimes.data import join_months, match_months, read_futures, read_spot, report
from gapregimes.metrics import market_metrics, price_gap, volatility

pytestmark = pytest.mark.filterwarnings("error")

START = "2019-01-01"
END = "2021-03-31"


def expiry_day(month, side):
    if side == "brent":
        return pd.bdate_range(end = (month - 2).end_time.normalize(), periods = 1)[0]
    day = (month - 1).start_time + pd.Timedelta(days = 24)
    return pd.bdate_range(end = day, periods = 4)[0]


def make_contracts(seed = 0, spread = 0.03, end = END):
    random = np.random.default_rng(seed)
    days = pd.bdate_range(START, END)
    oil = 60 * np.exp(0.02 * random.normal(size = len(days)).cumsum())
    truth = pd.Series(0.05 + 0.004 * random.normal(size = len(days)).cumsum(), index = days)
    sides = {"brent": [], "wti": []}
    for month in pd.period_range("2019-02", "2021-12", freq = "M"):
        own = random.normal(0, spread) + random.normal(0, spread / 30, len(days)).cumsum()
        for side, extra in [("brent", truth.to_numpy() + own), ("wti", np.zeros(len(days)))]:
            expiry = expiry_day(month, side)
            open_days = (days <= expiry) & (days > expiry - pd.DateOffset(months = 8))
            open_days &= days <= end
            sides[side].append(pd.DataFrame({
                "date": days[open_days],
                "contract": str(month),
                "settlement": (oil * np.exp(extra))[open_days],
                "expiry": expiry,
            }))
    return pd.concat(sides["brent"]), pd.concat(sides["wti"]), truth


def save(folder, name, table, **options):
    path = folder / name
    table.to_csv(path, index = False, **options)
    return path


def write(folder, text):
    path = folder / "prices.csv"
    path.write_text(text, encoding = "utf-8")
    return path


def load_pair(folder, brent, wti):
    return match_months(
        read_futures(save(folder, "brent.csv", brent)),
        read_futures(save(folder, "wti.csv", wti)),
    )


def expected_join(brent, wti, days_before = 10):
    pairs = brent.merge(wti, on = ["date", "contract"])
    expiry = pairs.groupby("contract")[["expiry_x", "expiry_y"]].first().min(axis = 1)
    days = sorted(pairs["date"].unique())
    calendar = days + list(pd.bdate_range(days[-1], expiry.max())[1:])
    gaps = {month: {} for month in expiry.index}
    for row in pairs.itertuples():
        gaps[row.contract][row.date] = np.log(row.settlement_x) - np.log(row.settlement_y)
    result = {}
    level = None
    start = None
    for month in sorted(expiry.index):
        place = max(i for i, day in enumerate(calendar) if day <= expiry[month]) - days_before
        if place <= 0:
            continue
        previous = None
        for day in sorted(gaps[month]):
            if day > calendar[place] or (start is not None and day < start):
                continue
            if level is None:
                level = gaps[month][day]
                result[day] = (month, level)
            elif previous is not None:
                level += gaps[month][day] - previous
                result[day] = (month, level)
            previous = gaps[month][day]
        start = calendar[place]
    return pd.DataFrame.from_dict(result, orient = "index", columns = ["contract", "gap"])


@pytest.fixture(scope = "module")
def contracts():
    return make_contracts()


@pytest.fixture
def matched(tmp_path, contracts):
    return load_pair(tmp_path, contracts[0], contracts[1])


def test_spot_reads_dates_and_prices(tmp_path):
    path = write(tmp_path, "date,price\n2026-12-22,86.64\n2026-12-21,86.1\n")
    result = read_spot(path)
    expected = pd.Series([86.1, 86.64], pd.to_datetime(["2026-12-21", "2026-12-22"]))
    pd.testing.assert_series_equal(result, expected, check_names = False, check_index_type = False)
    assert result.index.name == "date"
    assert result.index.dtype == "datetime64[ns]"
    assert result.dtype == float


def test_spot_accepts_other_names_and_dates(tmp_path):
    path = write(tmp_path, "Day,Close,Note\n22/12/2026, 86.64 ,x\n")
    names = {"date": "Day", "price": "Close"}
    result = read_spot(path, columns = names, date_format = "%d/%m/%Y")
    assert result.index[0] == pd.Timestamp("2026-12-22")
    assert result.iloc[0] == 86.64


def test_files_from_excel_and_windows_work(tmp_path):
    path = tmp_path / "prices.csv"
    path.write_bytes("\ufeffdate,price\r\n2026-12-22,\"86.64\"\r\n".encode("utf-8"))
    assert read_spot(path).iloc[0] == 86.64


def test_blank_prices_become_missing_days(tmp_path):
    path = write(tmp_path, "date,price\n2026-12-21,1\n2026-12-22,\n2026-12-23,  \n2026-12-24,2\n")
    result = read_spot(path)
    assert list(result) == [1, 2]
    assert report(result)["missing_weekdays"] == 2


def test_negative_price_stops_until_skipped_on_purpose(tmp_path):
    path = write(tmp_path, "date,price\n2020-04-17,18.31\n2020-04-20,-36.98\n2020-04-21,8.91\n")
    with pytest.raises(ValueError, match = "date 2020-04-20, price -36.98"):
        read_spot(path)
    assert list(read_spot(path, skip = ["2020-04-20"])) == [18.31, 8.91]


@pytest.mark.parametrize("text, message", [
    ("date,price\n", "no prices"),
    ("date,price\n2026-12-22,\n", "no prices"),
    ("date,value\n2026-12-22,1\n", "no column"),
    ("date;price\n2026-12-22;1\n", "no column"),
    ("date,price\n22/12/2026,1\n", "bad date"),
    ("date,price\n26-12-22,1\n", "bad date"),
    ("date,price\n2026-02-30,1\n", "bad date"),
    ("date,price\n,1\n", "bad date"),
    ("date,price\n2026-12-22,abc\n", "bad price"),
    ("date,price\n2026-12-22,\"1,234.5\"\n", "bad price"),
    ("date,price\n2026-12-22,inf\n", "bad price"),
    ("date,price\n2026-12-22,nan\n", "bad price"),
    ("date,price\n2026-12-22,0\n", "not above zero"),
    ("date,price\n2026-12-22,1\n2026-12-22,1\n", "repeats a date"),
])
def test_spot_rejects_bad_files(tmp_path, text, message):
    with pytest.raises(ValueError, match = message):
        read_spot(write(tmp_path, text))


@pytest.mark.parametrize("rows, message", [
    ("2026-12-22,2027-13,1,2027-01-29", "bad contract"),
    ("2026-12-22,2027-00,1,2027-01-29", "bad contract"),
    ("2026-12-22,2027-3,1,2027-01-29", "bad contract"),
    ("2026-12-22,H27,1,2027-01-29", "bad contract"),
    ("2026-12-22,,1,2027-01-29", "bad contract"),
    ("2026-12-22,2027-03,1,", "bad expiry"),
    ("2026-12-22,2027-03,1,soon", "bad expiry"),
    ("2026-12-22,2027-03,1,2026-12-21", "after expiry"),
    ("2026-12-22,2027-03,1,2027-01-29\n2026-12-22,2027-03,1,2027-01-29", "repeats"),
    ("2026-12-22,2027-03,1,2027-01-29\n2026-12-22,202703,1,2027-01-29", "repeats"),
    ("2026-12-21,2027-03,1,2027-01-29\n2026-12-22,2027-03,1,2027-01-28", "two expiry"),
])
def test_futures_reject_bad_files(tmp_path, rows, message):
    path = write(tmp_path, f"date,contract,settlement,expiry\n{rows}\n")
    with pytest.raises(ValueError, match = message):
        read_futures(path)


def test_unknown_column_names_are_rejected(tmp_path):
    path = write(tmp_path, "date,price\n2026-12-22,1\n")
    with pytest.raises(ValueError, match = "Unknown column names .'settle'."):
        read_spot(path, columns = {"settle": "price"})


def test_error_counts_every_bad_row(tmp_path):
    path = write(tmp_path, "date,price\n2026-12-21,x\n2026-12-22,1\n2026-12-23,y\n")
    with pytest.raises(ValueError, match = "Rows affected: 2. First: date 2026-12-21, price x"):
        read_spot(path)


def test_futures_have_one_fixed_format(tmp_path):
    text = "Px,Month,Day\n-37.63,202005,2020-04-20\n61,2020-03,2020-01-02\n"
    names = {"date": "Day", "contract": "Month", "settlement": "Px"}
    result = read_futures(write(tmp_path, text), columns = names)
    assert result.columns == ["date", "contract", "settlement", "expiry"]
    assert result.dtypes == [pl.Date, pl.String, pl.Float64, pl.Date]
    assert result["contract"].to_list() == ["2020-03", "2020-05"]
    assert result["settlement"].to_list() == [61, -37.63]
    assert result["expiry"].null_count() == 2


def test_reading_never_changes_the_file(tmp_path, contracts):
    path = save(tmp_path, "brent.csv", contracts[0])
    before = path.read_bytes()
    read_futures(path)
    assert path.read_bytes() == before


def test_row_order_does_not_matter(tmp_path, contracts, matched):
    brent, wti, _ = contracts
    mixed = load_pair(tmp_path, brent.sample(frac = 1, random_state = 0), wti.iloc[::-1])
    assert mixed.equals(matched)


def test_match_keeps_only_shared_dates_and_months(contracts, matched):
    brent, wti, _ = contracts
    both = brent.merge(wti, on = ["date", "contract"]).sort_values(["contract", "date"])
    assert matched["contract"].to_list() == both["contract"].to_list()
    assert matched["price_a"].to_numpy() == pytest.approx(both["settlement_x"].to_numpy())
    assert matched["price_b"].to_numpy() == pytest.approx(both["settlement_y"].to_numpy())
    earliest = both[["expiry_x", "expiry_y"]].min(axis = 1).dt.date
    assert matched["expiry"].to_list() == list(earliest)


def test_match_rejects_files_with_nothing_in_common(tmp_path, contracts):
    brent, wti, _ = contracts
    with pytest.raises(ValueError, match = "share no dates"):
        load_pair(tmp_path, brent[brent["contract"] < "2020"], wti[wti["contract"] > "2020"])


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("days_before", [10, 5, 0])
def test_join_matches_separate_version(tmp_path, seed, days_before):
    brent, wti, _ = make_contracts(seed)
    result = join_months(load_pair(tmp_path, brent, wti), days_before = days_before)
    expected = expected_join(brent, wti, days_before)
    assert list(result.index) == list(expected.index)
    assert list(result["contract"]) == list(expected["contract"])
    assert result["gap"].to_numpy() == pytest.approx(expected["gap"].to_numpy(), abs = 1e-12)


def test_market_holidays_are_not_trading_days(tmp_path, contracts):
    closed = pd.to_datetime(["2019-12-25", "2020-01-01", "2020-05-25", "2020-06-19"])
    brent, wti = [side[~side["date"].isin(closed)] for side in contracts[:2]]
    result = join_months(load_pair(tmp_path, brent, wti))
    expected = expected_join(brent, wti)
    assert list(result.index) == list(expected.index)
    assert list(result["contract"]) == list(expected["contract"])
    assert result["gap"].to_numpy() == pytest.approx(expected["gap"].to_numpy(), abs = 1e-12)


@pytest.mark.parametrize("start, contract", [
    ("2019-01-16", "2019-03"),
    ("2019-01-17", "2019-04"),
    ("2019-01-25", "2019-04"),
    ("2019-02-01", "2019-04"),
])
def test_history_can_start_near_an_expiry(tmp_path, contracts, start, contract):
    brent, wti = [side[side["date"] >= start] for side in contracts[:2]]
    result = join_months(load_pair(tmp_path, brent, wti))
    expected = expected_join(brent, wti)
    assert result["contract"].iloc[0] == contract
    assert list(result["contract"]) == list(expected["contract"])
    assert result["gap"].to_numpy() == pytest.approx(expected["gap"].to_numpy(), abs = 1e-12)


def test_price_units_do_not_matter(tmp_path, contracts, matched):
    brent, wti = [side.assign(settlement = side["settlement"] / 1000) for side in contracts[:2]]
    small = join_months(load_pair(tmp_path, brent, wti))
    assert small["gap"].to_numpy() == pytest.approx(join_months(matched)["gap"].to_numpy())


def test_default_switch_is_ten_days_before_first_expiry(contracts, matched):
    result = join_months(matched)
    assert result.equals(join_months(matched, days_before = 10))
    last_used = result.index[result["contract"] == "2020-06"][-1]
    assert last_used == expiry_day(pd.Period("2020-06"), "brent") - pd.offsets.BDay(10)


def test_switching_never_creates_a_profit(tmp_path):
    brent, wti, truth = make_contracts(spread = 0)
    brent["settlement"] *= 1 + brent["contract"].str[-2:].astype(int) / 10
    result = join_months(load_pair(tmp_path, brent, wti))
    moves = truth[result.index].diff().iloc[1:]
    assert len(result) == len(truth)
    assert result["move"].iloc[1:].to_numpy() == pytest.approx(moves.to_numpy(), abs = 1e-12)


def test_join_output_is_consistent(matched):
    result = join_months(matched)
    assert list(result.columns) == ["contract", "price_a", "price_b", "move", "gap"]
    assert result.index.is_monotonic_increasing and result.index.is_unique
    assert result["contract"].is_monotonic_increasing
    assert np.isnan(result["move"].iloc[0]) and result["move"].iloc[1:].notna().all()
    first = np.log(result["price_a"].iloc[0] / result["price_b"].iloc[0])
    assert result["gap"].iloc[0] == pytest.approx(first)
    assert result["gap"].diff().iloc[1:].to_numpy() == pytest.approx(result["move"].iloc[1:])


@pytest.mark.parametrize("end", ["2019-12-31", "2020-06-16", "2020-09-17"])
def test_new_prices_never_change_the_past(tmp_path, contracts, matched, end):
    brent, wti, _ = contracts
    short = join_months(load_pair(tmp_path, brent[brent["date"] <= end], wti[wti["date"] <= end]))
    pd.testing.assert_frame_equal(short, join_months(matched).loc[:end])
    assert short.index[-1] == pd.Timestamp(end)


@pytest.mark.parametrize("known", [[], ["brent"], ["wti"]])
@pytest.mark.parametrize("ends", [(END, END), ("2020-06-25", END), (END, "2020-06-25")])
def test_missing_expiry_dates_only_shorten_the_history(tmp_path, contracts, matched, known, ends):
    sides = []
    for name, table, end in zip(["brent", "wti"], contracts[:2], ends):
        table = table[table["date"] <= end]
        sides.append(table if name in known else table.drop(columns = "expiry"))
    result = join_months(load_pair(tmp_path, *sides))
    full = join_months(matched).loc[:result.index[-1]]
    pd.testing.assert_frame_equal(result, full)
    assert result.index[-1] > pd.Timestamp(min(ends)) - pd.Timedelta(days = 60)


@pytest.mark.parametrize("last, known", [("2026-12-11", True), ("2026-12-12", False)])
def test_contract_counts_as_expired_after_ten_quiet_days(tmp_path, last, known):
    rows = f"{last},2027-02,86\n2026-12-22,2027-03,87\n"
    side = read_futures(write(tmp_path, "date,contract,settlement\n" + rows))
    result = match_months(side, side)
    assert result["expiry"].is_not_null().to_list() == [known, False]


def test_join_needs_a_known_expiry(tmp_path):
    text = "date,contract,settlement\n2026-12-21,2027-03,86\n2026-12-22,2027-03,87\n"
    side = read_futures(write(tmp_path, text))
    with pytest.raises(ValueError, match = "No contract has a known expiry"):
        join_months(match_months(side, side))


@pytest.mark.parametrize("wrong", ["2020-05-29", "2020-07-31"])
def test_expiry_dates_must_rise(tmp_path, contracts, wrong):
    brent, wti, _ = contracts
    brent = brent.copy()
    brent.loc[brent["contract"] == "2020-06", "expiry"] = pd.Timestamp(wrong)
    wti = wti.assign(expiry = brent["expiry"].max())
    with pytest.raises(ValueError, match = "must rise"):
        join_months(load_pair(tmp_path, brent, wti))


@pytest.mark.parametrize("price", [-37.63, 0])
def test_impossible_price_matters_only_while_in_use(tmp_path, contracts, matched, price):
    brent, wti, _ = contracts
    result = join_months(matched)
    for day, allowed in [("2020-04-20", True), ("2020-03-10", False)]:
        changed = wti.copy()
        chosen = (changed["contract"] == "2020-05") & (changed["date"] == day)
        assert chosen.sum() == 1
        changed.loc[chosen, "settlement"] = price
        pair = load_pair(tmp_path, brent, changed)
        if allowed:
            pd.testing.assert_frame_equal(join_months(pair), result)
        else:
            with pytest.raises(ValueError, match = "not above zero"):
                join_months(pair)


def test_missing_day_is_spanned_and_reported(tmp_path, contracts, matched):
    brent, wti, _ = contracts
    day = pd.Timestamp("2020-07-08")
    result = join_months(load_pair(tmp_path, brent[brent["date"] != day], wti))
    full = join_months(matched)
    assert day not in result.index
    assert report(result)["missing_weekdays"] == report(full)["missing_weekdays"] + 1
    after = full.index[full.index > day]
    assert result.loc[after[0], "move"] == pytest.approx(full.loc[day:after[0], "move"].sum())


@pytest.mark.parametrize("month", ["2020-06", "2020-07"])
def test_missing_switch_day_stops(tmp_path, contracts, matched, month):
    brent, wti, _ = contracts
    result = join_months(matched)
    switch = result.index[result["contract"] == "2020-06"][-1]
    dropped = (brent["contract"] == month) & (brent["date"] == switch)
    with pytest.raises(ValueError, match = "day it must be switched"):
        join_months(load_pair(tmp_path, brent[~dropped], wti))


def test_contract_absent_for_its_whole_turn_stops(tmp_path, contracts):
    brent, wti, _ = contracts
    dropped = (brent["contract"] == "2020-07") & (brent["date"] > "2020-04-10")
    with pytest.raises(ValueError, match = "contract 2020-07"):
        join_months(load_pair(tmp_path, brent[~dropped], wti))


def test_missing_latest_day_only_ends_the_history_early(tmp_path, contracts, matched):
    brent, wti, _ = contracts
    result = join_months(matched)
    dropped = (brent["contract"] == result["contract"].iloc[-1]) & (brent["date"] == END)
    short = join_months(load_pair(tmp_path, brent[~dropped], wti))
    pd.testing.assert_frame_equal(short, result.iloc[:-1])


@pytest.mark.parametrize("month", ["2020-08", "2020-09"])
def test_missing_price_on_a_final_switch_day_is_allowed(tmp_path, contracts, matched, month):
    end = expiry_day(pd.Period("2020-08"), "brent") - pd.offsets.BDay(10)
    brent, wti = [side[side["date"] <= end] for side in contracts[:2]]
    dropped = (brent["contract"] == month) & (brent["date"] == end)
    assert dropped.sum() == 1
    short = join_months(load_pair(tmp_path, brent[~dropped], wti))
    full = join_months(matched).loc[:end]
    assert full["contract"].iloc[-1] == "2020-08"
    pd.testing.assert_frame_equal(short, full.iloc[:-1] if month == "2020-08" else full)


def test_report_accepts_a_single_day():
    result = report(pd.Series([1.0], index = pd.to_datetime(["2026-12-22"])))
    assert result["days"] == 1
    assert result["longest_break_days"] == 0
    assert result["missing_weekdays"] == 0


def test_report_has_exact_answers():
    days = pd.to_datetime(["2026-12-18", "2026-12-19", "2026-12-20", "2026-12-28"])
    assert report(pd.Series(1.0, index = days)) == {
        "first": pd.Timestamp("2026-12-18"),
        "last": pd.Timestamp("2026-12-28"),
        "days": 4,
        "weekend_days": 2,
        "missing_weekdays": 5,
        "longest_break_days": 8,
        "longest_break_ends": pd.Timestamp("2026-12-28"),
    }


def test_output_feeds_the_metrics(tmp_path, matched):
    joined = join_months(matched)
    assert volatility(joined["gap"]).iloc[1:].notna().all()
    text = "date,price\n" + "\n".join(f"{day.date()},{80 + day.day}" for day in joined.index)
    spot = read_spot(write(tmp_path, text))
    assert len(market_metrics(spot, spot * 2)) == len(joined)
    assert price_gap(joined["price_a"], spot).index.equals(joined.index)

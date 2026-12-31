from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from gapregimes.data import read_futures

pytestmark = pytest.mark.filterwarnings("error")

PATH = Path(__file__).parents[1] / "scripts" / "download_futures.py"
SPEC = spec_from_file_location("download_futures", PATH)
script = module_from_spec(SPEC)
SPEC.loader.exec_module(script)


def moment(text):
    return pd.Timestamp(text, tz = "UTC")


def definition(when, number, symbol, expiry, kind = "F"):
    return {
        "ts_recv": moment(when),
        "instrument_id": number,
        "raw_symbol": symbol,
        "instrument_class": kind,
        "expiration": moment(expiry),
    }


def settlement(when, number, day, price, kind = 3, action = 1):
    return {
        "ts_recv": moment(when),
        "instrument_id": number,
        "ts_ref": moment(day) if day else pd.NaT,
        "price": price,
        "stat_type": kind,
        "update_action": action,
    }


def build(definitions, statistics):
    return script.build(pd.DataFrame(definitions), pd.DataFrame(statistics))


class FakeStore:
    opened = []

    def __init__(self, table):
        self.table = table

    def to_file(self, path):
        self.table.to_pickle(path, compression = None)

    def to_df(self):
        return self.table.set_index("ts_recv")

    @classmethod
    def from_file(cls, path):
        cls.opened.append(path.name)
        return cls(pd.read_pickle(path, compression = None))


class FakeClient:
    price = 0.01
    downloads = []
    keys = []

    def __init__(self, key):
        self.keys.append(key)
        self.metadata = SimpleNamespace(
            get_dataset_range = lambda dataset: {"end": "2012-02-11T00:00:00.000000000Z"},
            get_cost = lambda **request: self.price,
        )
        self.timeseries = SimpleNamespace(get_range = self.get_range)

    def get_range(self, dataset, schema, symbols, stype_in, start, end):
        assert (dataset, stype_in) == ("GLBX.MDP3", "raw_symbol")
        self.downloads.append((symbols[0][:2], schema, start, end))
        root, brent = symbols[0][:2], symbols[0].startswith("BZ")
        rows = [settlement("2010-01-01", 0, None, 0.0)] if schema == "statistics" else []
        rows += [definition("2010-01-01", 0, "X", "2010-01-01", "S")] if not rows else []
        for month in pd.period_range("2010-08", "2012-08", freq = "M"):
            expiry = pd.bdate_range(end = (month - (2 if brent else 1)).end_time, periods = 8)
            expiry = expiry[-1 if brent else 0].normalize()
            symbol = f"{root}{script.MONTHS[month.month - 1]}{month.year % 10}"
            for day in pd.bdate_range(max(start, "2010-06-07"), end, inclusive = "left"):
                if expiry - pd.DateOffset(months = 7) < day <= expiry:
                    text, number = f"{day.date()}", month.ordinal % 30
                    price = 80 + month.month + day.day / 100 + 3 * brent
                    if schema == "definition":
                        row = definition(f"{text} 01:00", number, symbol, f"{expiry.date()} 19:30")
                    else:
                        row = settlement(f"{text} 20:00", number, text, price)
                    rows.append(row)
        return FakeStore(pd.DataFrame(rows))


@pytest.fixture
def library():
    FakeClient.price = 0.01
    FakeClient.downloads = []
    FakeClient.keys = []
    FakeStore.opened = []
    return SimpleNamespace(Historical = FakeClient, DBNStore = FakeStore)


@pytest.mark.parametrize("last_day", ["2026-12-30", "2026-01-01", "2026-01-02", "2011-03-01"])
def test_pieces_cover_every_day_once(last_day):
    parts = script.pieces(last_day)
    assert parts[0][0] == "2010-06-06"
    assert parts[-1][1] == last_day
    assert all(start < end for start, end in parts)
    assert [end for _, end in parts[:-1]] == [start for start, _ in parts[1:]]


def test_finished_periods_keep_the_same_name():
    before = set(script.pieces("2026-11-20"))
    after = set(script.pieces("2026-12-30"))
    assert before - after == {("2026-11-01", "2026-11-20")}
    assert after - before == {("2026-11-01", "2026-12-01"), ("2026-12-01", "2026-12-30")}


def test_plan_asks_only_for_single_contracts(tmp_path):
    files = script.plan(tmp_path, "2026-12-30")
    assert {request["schema"] for request in files.values()} == {"definition", "statistics"}
    assert len(files) == 2 * 2 * len(script.pieces("2026-12-30"))
    for path, request in files.items():
        oil, schema = path.name.split("-")[:2]
        root = {"brent": "BZ", "wti": "CL"}[oil]
        assert path.parent == tmp_path / "raw"
        assert request["schema"] == schema
        assert len(set(request["symbols"])) == 120
        assert all(len(symbol) == 4 and symbol.startswith(root) for symbol in request["symbols"])
        assert f"{request['start']}-{request['end']}" in path.name


@pytest.mark.parametrize("symbol, expiry, expected", [
    ("BZF1", "2010-11-30", "2011-01"),
    ("CLF1", "2010-12-20", "2011-01"),
    ("CLZ5", "2015-11-20", "2015-12"),
    ("BZG0", "2019-12-31", "2020-02"),
    ("CLK0", "2020-04-21", "2020-05"),
])
def test_contract_month_is_read_from_symbol_and_expiry(symbol, expiry, expected):
    assert script.contract_month(symbol, pd.Timestamp(expiry)) == expected


def test_contract_month_rejects_a_mismatch():
    with pytest.raises(ValueError, match = "CLZ7 does not fit its expiry date 2015-11-20"):
        script.contract_month("CLZ7", pd.Timestamp("2015-11-20"))


def test_last_published_settlement_wins():
    contracts = [definition("2020-04-01", 7, "CLK0", "2020-04-21 18:30")]
    result = build(contracts, [
        settlement("2020-04-20 22:00", 7, "2020-04-20", -37.63),
        settlement("2020-04-20 19:00", 7, "2020-04-20", -30.0),
        settlement("2020-04-20 23:00", 7, "2020-04-20", 999.0, kind = 9),
        settlement("2020-04-21 19:00", 7, "2020-04-21", 10.01),
    ])
    assert list(result.columns) == ["date", "contract", "settlement", "expiry"]
    assert list(result["settlement"]) == [-37.63, 10.01]
    assert list(result["contract"]) == ["2020-05", "2020-05"]
    assert set(result["expiry"].astype(str)) == {"2020-04-21"}


def test_unusable_rows_are_left_out():
    contracts = [
        definition("2020-04-01", 7, "CLK0", "2020-04-21"),
        definition("2020-04-01", 8, "CLK0-CLM0", "2020-04-21", kind = "S"),
    ]
    good = settlement("2020-04-02 20:00", 7, "2020-04-02", 20.0)
    result = build(contracts, [
        good,
        settlement("2020-04-02 20:00", 8, "2020-04-02", 1.0),
        settlement("2020-04-03 20:00", 7, "2020-04-03", 21.0),
        settlement("2020-04-03 21:00", 7, "2020-04-03", 21.0, action = 2),
        settlement("2020-04-06 20:00", 7, "2020-04-06", None),
        settlement("2020-04-07 20:00", 7, None, 22.0),
        settlement("2020-03-31 20:00", 7, "2020-03-31", 23.0),
        settlement("2020-04-22 20:00", 7, "2020-04-22", 24.0),
    ])
    assert list(result["settlement"]) == [20.0]


def test_reused_numbers_belong_to_the_contract_of_that_time():
    contracts = [
        definition("2021-01-04", 7, "CLK1", "2021-04-20"),
        definition("2011-01-03", 7, "CLK1", "2011-04-19"),
    ]
    result = build(contracts, [
        settlement("2021-01-05", 7, "2021-01-05", 50.0),
        settlement("2011-01-04", 7, "2011-01-04", 90.0),
    ])
    assert list(result["contract"]) == ["2011-05", "2021-05"]
    assert list(result["settlement"]) == [90.0, 50.0]


def test_changed_expiry_uses_the_latest():
    contracts = [
        definition("2020-01-02", 7, "CLK0", "2020-04-22"),
        definition("2020-02-03", 7, "CLK0", "2020-04-21"),
    ]
    result = build(contracts, [
        settlement("2020-02-04", 7, "2020-02-04", 50.0),
        settlement("2020-01-03", 7, "2020-01-03", 60.0),
    ])
    assert list(result["expiry"].astype(str)) == ["2020-04-21", "2020-04-21"]


def test_nothing_matched_stops():
    with pytest.raises(ValueError, match = "No settlement prices"):
        build(
            [definition("2020-04-01", 7, "CLK0", "2020-04-21")],
            [settlement("2020-04-02", 9, "2020-04-02", 20.0)],
        )


def test_files_go_to_the_ignored_data_folder():
    root = Path(__file__).resolve().parents[1]
    assert script.FOLDER == root / "data"
    assert "data/" in (root / ".gitignore").read_text().split()


def test_download_builds_files_the_project_can_read(tmp_path, library, capsys):
    script.main(library, "private-key", lambda question: " Yes ", tmp_path)
    assert len(library.Historical.downloads) == len(script.plan(tmp_path, "2012-02-11")) == 16
    for name, extra in [("brent", 3), ("wti", 0)]:
        table = read_futures(tmp_path / f"{name}_futures.csv")
        first = table.row(0, named = True)
        expected = 80 + int(first["contract"][5:]) + first["date"].day / 100 + extra
        assert first["settlement"] == pytest.approx(expected)
        assert table["contract"].n_unique() > 20
    printed = capsys.readouterr().out
    assert "Total price: $0.16" in printed and "missing_weekdays: 0" in printed
    assert "\n1 of 16: brent-definition-2010-06-06-2011-01-01" in printed
    header = (tmp_path / "wti_futures.csv").read_text().splitlines()[0]
    assert header == "date,contract,settlement,expiry"
    assert "private-key" not in printed
    assert library.Historical.keys == ["private-key"]
    assert not list(tmp_path.rglob("*.part"))


def test_second_run_downloads_nothing(tmp_path, library):
    script.main(library, "key", lambda question: "yes", tmp_path)
    saved = (tmp_path / "wti_futures.csv").read_bytes()
    count = len(library.Historical.downloads)
    script.main(library, "key", lambda question: pytest.fail("asked again"), tmp_path)
    assert len(library.Historical.downloads) == count
    assert (tmp_path / "wti_futures.csv").read_bytes() == saved


def test_interrupted_download_continues_where_it_stopped(tmp_path, library):
    script.main(library, "key", lambda question: "yes", tmp_path)
    lost = sorted((tmp_path / "raw").iterdir())[3]
    lost.rename(lost.with_name(lost.name + ".part"))
    library.Historical.downloads.clear()
    script.main(library, "key", lambda question: "yes", tmp_path)
    assert len(library.Historical.downloads) == 1
    assert lost.exists() and not list(tmp_path.rglob("*.part"))


@pytest.mark.parametrize("answer", ["no", "", "y", "yes please"])
def test_anything_but_yes_downloads_nothing(tmp_path, library, capsys, answer):
    script.main(library, "key", lambda question: answer, tmp_path)
    assert library.Historical.downloads == []
    assert "Nothing was downloaded" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("price, allowed", [(50 / 16, True), (50.01 / 16, False)])
def test_spending_limit_is_never_passed(tmp_path, library, capsys, price, allowed):
    library.Historical.price = price
    asked = []
    script.main(library, "key", lambda question: asked.append(question) or "no", tmp_path)
    assert bool(asked) is allowed
    assert library.Historical.downloads == []
    assert ("above the $50 limit" in capsys.readouterr().out) is not allowed


def test_only_files_in_the_plan_are_read(tmp_path, library):
    script.main(library, "key", lambda question: "yes", tmp_path)
    old = tmp_path / "raw" / "wti-statistics-2012-02-01-2012-02-05.dbn.zst"
    old.write_text("old")
    library.DBNStore.opened.clear()
    script.main(library, "key", lambda question: "no", tmp_path)
    assert old.name not in library.DBNStore.opened
    assert len(library.DBNStore.opened) == 16

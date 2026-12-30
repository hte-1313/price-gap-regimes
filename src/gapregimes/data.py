from datetime import timedelta

import pandas as pd
import polars as pl


def stop_if(frame, condition, message):
    bad = frame.filter(condition)
    if bad.height > 0:
        first = ", ".join(f"{name} {value}" for name, value in bad.row(0, named = True).items())
        raise ValueError(f"{message}. Rows affected: {bad.height}. First: {first}")


def as_date(name, date_format):
    parsed = pl.col(name).str.to_date(date_format, strict = False)
    return pl.when(parsed.dt.year() >= 1900).then(parsed)


def load(path, columns, needed, optional, price, date_format):
    names = {name: name for name in needed + optional}
    unknown = set(columns or {}) - set(names)
    if unknown:
        raise ValueError(f"Unknown column names {sorted(unknown)}. Use: {list(names)}")
    names.update(columns or {})
    raw = pl.read_csv(path, infer_schema = False)
    absent = [names[name] for name in needed if names[name] not in raw.columns]
    if absent:
        raise ValueError(f"{path} has no column {absent}. Found: {raw.columns}")
    names = {name: source for name, source in names.items() if source in raw.columns}
    text = raw.select(pl.col(source).str.strip_chars().alias(name) for name, source in names.items())
    text = text.filter(pl.col(price) != "")
    if text.is_empty():
        raise ValueError(f"{path} has no prices")
    dates = {name: as_date(name, date_format) for name in ["date", "expiry"] if name in names}
    for name, date in dates.items():
        stop_if(text, date.is_null(), f"{path} has a bad {name}")
    number = pl.col(price).cast(pl.Float64, strict = False)
    stop_if(text, ~number.is_finite().fill_null(False), f"{path} has a bad {price}")
    return text.with_columns(number, **dates)


def read_spot(path, columns = None, skip = (), date_format = "%Y-%m-%d"):
    frame = load(path, columns, ["date", "price"], [], "price", date_format)
    skipped = [pd.Timestamp(day).date() for day in skip]
    frame = frame.filter(~pl.col("date").is_in(skipped)).sort("date")
    stop_if(frame, pl.col("date").is_duplicated(), f"{path} repeats a date")
    stop_if(frame, pl.col("price") <= 0, f"{path} has a price that is not above zero")
    return to_pandas(frame)["price"]


def read_futures(path, columns = None, date_format = "%Y-%m-%d"):
    needed = ["date", "contract", "settlement"]
    frame = load(path, columns, needed, ["expiry"], "settlement", date_format)
    month = pl.col("contract").str.replace("-", "").fill_null("")
    stop_if(frame, ~month.str.contains(r"^\d{4}(0[1-9]|1[0-2])$"), f"{path} has a bad contract")
    frame = frame.with_columns(contract = month.str.head(4) + "-" + month.str.tail(2))
    repeated = pl.struct("date", "contract").is_duplicated()
    stop_if(frame, repeated, f"{path} repeats a date and contract")
    if "expiry" not in frame.columns:
        frame = frame.with_columns(expiry = pl.lit(None, dtype = pl.Date))
    changing = pl.col("expiry").n_unique().over("contract") > 1
    stop_if(frame, changing, f"{path} gives one contract two expiry dates")
    stop_if(frame, pl.col("date") > pl.col("expiry"), f"{path} has a price after expiry")
    return frame.select(*needed, "expiry").sort("contract", "date")


def fill_expiry(frame, final):
    last = pl.col("date").max().over("contract")
    ended = pl.when(last < final).then(last)
    return frame.with_columns(expiry = pl.coalesce("expiry", ended))


def match_months(first, second):
    settled = min(first["date"].max(), second["date"].max()) - timedelta(days = 10)
    first, second = fill_expiry(first, settled), fill_expiry(second, settled)
    matched = first.join(second, on = ["date", "contract"], suffix = "_b")
    if matched.is_empty():
        raise ValueError("The two files share no dates and delivery months")
    earliest = pl.min_horizontal("expiry", "expiry_b")
    both = pl.col("expiry").is_not_null() & pl.col("expiry_b").is_not_null()
    return matched.select(
        "date",
        "contract",
        price_a = "settlement",
        price_b = "settlement_b",
        expiry = pl.when(both | (earliest < settled)).then(earliest),
    ).sort("contract", "date")


def switch_days(matched, days_before):
    days = matched["date"].unique().sort()
    contracts = matched.select("contract", "expiry").unique().drop_nulls().sort("contract")
    if contracts.is_empty():
        raise ValueError("No contract has a known expiry date")
    future = pd.bdate_range(days[-1], contracts["expiry"].max(), inclusive = "right")
    calendar = pl.concat([days, pl.Series("date", list(future.date), dtype = pl.Date)])
    position = calendar.search_sorted(contracts["expiry"], side = "right").cast(pl.Int64)
    contracts = contracts.with_columns(position = position - 1 - days_before)
    contracts = contracts.filter(pl.col("position") > 0)
    contracts = contracts.with_columns(switch = calendar.gather(contracts["position"]))
    contracts = contracts.with_columns(start = pl.col("switch").shift(1))
    late = pl.col("switch") <= pl.col("start")
    stop_if(contracts, late, "Expiry dates must rise with the delivery month")
    return contracts.select("contract", "start", "switch")


def join_months(matched, days_before = 10):
    contracts = switch_days(matched, days_before)
    opening = pl.col("start").is_null()
    used = matched.join(contracts, on = "contract").sort("contract", "date")
    used = used.filter(opening | (pl.col("date") >= pl.col("start")))
    used = used.filter(pl.col("date") <= pl.col("switch"))
    low = pl.min_horizontal("price_a", "price_b") <= 0
    stop_if(used, low, "A contract in use has a price that is not above zero")
    check_switches(used, contracts, matched["date"].max())
    gap = (pl.col("price_a") / pl.col("price_b")).log()
    used = used.with_columns(gap = gap, move = gap.diff().over("contract"))
    used = used.filter(opening | pl.col("move").is_not_null())
    level = pl.col("gap").first() + pl.col("move").fill_null(0).cum_sum()
    return to_pandas(used.select("date", "contract", "price_a", "price_b", "move", gap = level))


def check_switches(used, contracts, final):
    days = used.group_by("contract").agg(first = pl.col("date").min(), last = pl.col("date").max())
    needed = contracts.filter(pl.col("start").is_null() | (pl.col("start") < final))
    needed = needed.join(days, on = "contract", how = "left")
    late = pl.col("first").is_null() | (pl.col("first") > pl.col("start"))
    early = (pl.col("switch") < final) & (pl.col("last") < pl.col("switch"))
    stop_if(needed, late | early, "A contract has no price on a day it must be switched")


def to_pandas(frame):
    table = pd.DataFrame(frame.to_dict(as_series = False))
    table["date"] = pd.to_datetime(table["date"]).astype("datetime64[ns]")
    return table.set_index("date")


def report(prices):
    dates = prices.index
    breaks = dates.to_series().diff().dt.days.fillna(0)
    return {
        "first": dates[0],
        "last": dates[-1],
        "days": len(dates),
        "weekend_days": int((dates.day_of_week > 4).sum()),
        "missing_weekdays": len(pd.bdate_range(dates[0], dates[-1]).difference(dates)),
        "longest_break_days": int(breaks.max()),
        "longest_break_ends": breaks.idxmax(),
    }

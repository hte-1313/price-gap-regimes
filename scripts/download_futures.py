import os
from getpass import getpass
from pathlib import Path

import pandas as pd

from gapregimes.data import join_months, match_months, read_futures, report

DATASET = "GLBX.MDP3"
FIRST_DAY = "2010-06-06"
SPENDING_LIMIT = 50.0
SETTLEMENT = 3
DELETED = 2
MONTHS = "FGHJKMNQUVXZ"
OILS = {"brent": "BZ", "wti": "CL"}
FIELDS = {
    "definition": ["ts_recv", "instrument_id", "raw_symbol", "instrument_class", "expiration"],
    "statistics": ["ts_recv", "instrument_id", "ts_ref", "price", "stat_type", "update_action"],
}
FOLDER = Path(__file__).resolve().parents[1] / "data"


def pieces(last_day):
    last = pd.Timestamp(last_day)
    years = pd.date_range(FIRST_DAY, last, freq = "YS")
    months = pd.date_range(f"{last.year}-01-01", last, freq = "MS")
    edges = sorted({pd.Timestamp(FIRST_DAY), *years, *months, last})
    days = [edge.strftime("%Y-%m-%d") for edge in edges]
    return list(zip(days[:-1], days[1:]))


def plan(folder, last_day):
    files = {}
    for oil, root in OILS.items():
        symbols = [f"{root}{month}{digit}" for month in MONTHS for digit in range(10)]
        for schema in FIELDS:
            for start, end in pieces(last_day):
                path = folder / "raw" / f"{oil}-{schema}-{start}-{end}.dbn.zst"
                files[path] = {
                    "dataset": DATASET,
                    "schema": schema,
                    "symbols": symbols,
                    "stype_in": "raw_symbol",
                    "start": start,
                    "end": end,
                }
    return files


def quote(client, requests):
    return sum(client.metadata.get_cost(**request) for request in requests)


def fetch(client, path, request):
    path.parent.mkdir(parents = True, exist_ok = True)
    partial = path.with_name(path.name + ".part")
    partial.unlink(missing_ok = True)
    client.timeseries.get_range(**request).to_file(partial)
    partial.replace(path)


def contract_month(symbol, expiry):
    month = MONTHS.index(symbol[-2]) + 1
    year = expiry.year if expiry.year % 10 == int(symbol[-1]) else expiry.year + 1
    if year % 10 != int(symbol[-1]):
        raise ValueError(f"{symbol} does not fit its expiry date {expiry.date()}")
    return f"{year}-{month:02d}"


def build(definitions, statistics):
    contracts = definitions[definitions["instrument_class"].astype(str) == "F"]
    prices = statistics[statistics["stat_type"] == SETTLEMENT].sort_values("ts_recv")
    prices = prices.dropna(subset = ["ts_ref"])
    prices = prices.drop_duplicates(["instrument_id", "ts_ref"], keep = "last")
    prices = prices[prices["price"].notna() & (prices["update_action"] != DELETED)]
    table = pd.merge_asof(
        prices[["ts_recv", "instrument_id", "ts_ref", "price"]],
        contracts[["ts_recv", "instrument_id", "raw_symbol", "expiration"]].sort_values("ts_recv"),
        on = "ts_recv",
        by = "instrument_id",
    ).dropna(subset = ["raw_symbol", "expiration"])
    if table.empty:
        raise ValueError("No settlement prices could be matched to a contract")
    table["contract"] = [
        contract_month(symbol, expiry)
        for symbol, expiry in zip(table["raw_symbol"], table["expiration"])
    ]
    table["expiry"] = table.groupby("contract")["expiration"].transform("last").dt.date
    table["date"] = table["ts_ref"].dt.date
    table = table[table["date"] <= table["expiry"]]
    table = table.rename(columns = {"price": "settlement"})
    columns = ["date", "contract", "settlement", "expiry"]
    return table[columns].sort_values(["contract", "date"], ignore_index = True)


def load(store, files, oil, schema):
    parts = [
        store.from_file(path).to_df().reset_index()[FIELDS[schema]]
        for path in files
        if path.name.startswith(f"{oil}-{schema}-")
    ]
    return pd.concat([part for part in parts if len(part) > 0], ignore_index = True)


def main(library, key, ask = input, folder = FOLDER):
    client = library.Historical(key)
    last_day = client.metadata.get_dataset_range(DATASET)["end"][:10]
    files = plan(folder, last_day)
    needed = {path: request for path, request in files.items() if not path.exists()}
    if needed:
        print(f"Checking the price of {len(needed)} downloads up to {last_day}")
        cost = quote(client, needed.values())
        print(f"Total price: ${cost:.2f}. Free credit is used first.")
        if cost > SPENDING_LIMIT:
            print(f"Stopped. This is above the ${SPENDING_LIMIT:.0f} limit in this script.")
            return
        if ask("Type yes to download: ").strip().lower() != "yes":
            print("Stopped. Nothing was downloaded.")
            return
    for number, (path, request) in enumerate(needed.items(), 1):
        print(f"{number} of {len(needed)}: {path.name}")
        fetch(client, path, request)
    saved = []
    for oil in OILS:
        parts = [load(library.DBNStore, files, oil, schema) for schema in FIELDS]
        path = folder / f"{oil}_futures.csv"
        build(*parts).to_csv(path, index = False)
        saved.append(read_futures(path))
        print(f"Saved {path}")
    for name, value in report(join_months(match_months(*saved))).items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    import databento

    main(databento, os.environ.get("DATABENTO_API_KEY") or getpass("Databento API key: "))

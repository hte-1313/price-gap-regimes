import numpy as np
import pandas as pd


def price_gap(price_a, price_b):
    if price_a.index.has_duplicates or price_b.index.has_duplicates:
        raise ValueError("Each date must appear once")
    prices = pd.concat([price_a, price_b], axis = 1, join = "inner").dropna().sort_index()
    if prices.empty:
        raise ValueError("The two price series share no dates")
    if not ((prices > 0) & (prices < np.inf)).all(axis = None):
        raise ValueError("Prices must be above zero and finite")
    return np.log(prices.iloc[:, 0] / prices.iloc[:, 1])


def volatility(gap, half_life = 20):
    squared = gap.diff() ** 2
    return np.sqrt(squared.ewm(halflife = half_life).mean())


def top_share(values, largest):
    total = values.sum()
    if total == 0:
        return np.nan
    return np.sort(values)[-largest:].sum() / total


def jumpiness(gap, window = 60, largest = 3):
    squared = gap.diff() ** 2
    return squared.rolling(window).apply(top_share, raw = True, args = (largest,))


def surprise(gap, short = 20, long = 500):
    usual = volatility(gap).shift(1)
    scaled = (gap.diff() / usual.where(usual > 1e-6)).clip(-8, 8)
    score = 3 * np.log(1 + scaled ** 2 / 3)
    return score.rolling(short).mean() - score.rolling(long).mean()


def stretch(gap, window = 250):
    distance = gap - gap.rolling(window).mean()
    usual = distance.rolling(window).std()
    return (distance / usual.where(usual > 1e-6)).abs().clip(upper = 4)


def peak_money(edge, impact):
    if not (np.isfinite(edge) and impact > 0):
        raise ValueError("Edge must be finite and impact above zero")
    return (2 * max(edge, 0) / (3 * impact)) ** 2


def capital_load(money, peak):
    if not (0 <= money < np.inf and 0 <= peak < np.inf):
        raise ValueError("Money and peak must be finite and not negative")
    if money == 0:
        return 0.0
    return money / peak if peak > 0 else np.inf


def market_metrics(price_a, price_b):
    gap = price_gap(price_a, price_b)
    return pd.DataFrame({
        "gap": gap,
        "volatility": volatility(gap),
        "jumpiness": jumpiness(gap),
        "surprise": surprise(gap),
        "stretch": stretch(gap),
    })

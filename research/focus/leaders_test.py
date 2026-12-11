"""早上"关注清单"该怎么选：强势板块里挑哪种票，历史上之后表现怎样。

A 部分用现在的观察池和它的细分板块（名单是 2026 年底的，有事后挑选偏差，结果偏乐观）。
B 部分用无幸存者偏差的全市场面板（data/cache/panel.npz，2021-10 到 2026-10，没有板块标签），只看个股层面。

用法：uv run python research/focus/leaders_test.py [--refresh]
口径同 research/theme_rs/backtest.py：信号用 t 日收盘及以前的数据，之后收益从 t 日收盘起算，区间用 63 日块自助法。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "research" / "theme_rs"))
from backtest import boot_ci, fmt  # noqa: E402
from market_lab import data  # noqa: E402

CACHE = data.CACHE_DIR / "focus_prices.pkl"
TOP_SECTORS = 5
PICKS = 2
MIN_SECTORS = 25


def fetch(tickers: list[str], refresh: bool) -> dict[str, pd.DataFrame]:
    if CACHE.exists() and not refresh:
        return pd.read_pickle(CACHE)
    close, adj = {}, {}
    for t in tickers:
        try:
            j = data._yahoo_get(t, {"period1": 0, "period2": int(time.time()), "interval": "1d", "events": "div,split"})
        except Exception as e:
            print("取不到", t, e)
            continue
        idx = pd.to_datetime(j["timestamp"], unit="s").normalize()
        c = pd.Series(j["indicators"]["quote"][0]["close"], index=idx, dtype=float)
        a = pd.Series(j["indicators"]["adjclose"][0]["adjclose"], index=idx, dtype=float)
        keep = c.notna() & a.notna() & ~idx.duplicated(keep="last")
        close[t], adj[t] = c[keep], a[keep]
        time.sleep(0.2)
    out = {"close": pd.DataFrame(close).sort_index(), "adj": pd.DataFrame(adj).sort_index()}
    today = pd.Timestamp(data._now_ct().date())
    if data._session_tag() == "am":
        out = {k: v[v.index < today] for k, v in out.items()}
    pd.to_pickle(out, CACHE)
    return out


def line(name: str, x: pd.Series) -> str:
    x = x.dropna()
    by = x.groupby(x.index.year).mean()
    return f"{name}：{fmt(*boot_ci(x.to_numpy()))}（{(by > 0).sum()}/{len(by)} 年为正；2024 年及以前 {fmt(*boot_ci(x[x.index.year <= 2024].to_numpy()))}）"


def part_a(refresh: bool) -> None:
    wl = yaml.safe_load((ROOT / "watchlist.yaml").read_text(encoding="utf-8"))["tickers"]
    sector_of = {i["symbol"]: i["sector"] for i in wl}
    px = fetch(["SPY"] + list(sector_of), refresh)
    close, adj = px["close"], px["adj"]
    stocks = [t for t in sector_of if t in close.columns]
    sec = pd.Series({t: sector_of[t] for t in stocks})
    c, a = close[stocks], adj[stocks]
    ret20, ret5 = c.pct_change(20, fill_method=None) * 100, c.pct_change(5, fill_method=None) * 100
    off_high = c / c.rolling(252, min_periods=120).max()
    in_rank = ret20.T.groupby(sec).rank(ascending=False, method="first").T          # 板块内 20 天涨幅名次
    n_in = ret20.notna().T.groupby(sec).sum().T                                       # 每天每个板块有几只可用
    sec_sig = ret20.T.groupby(sec).mean().T.where(n_in >= 3)
    n_sec = sec_sig.notna().sum(axis=1)
    top_sec = (sec_sig.rank(axis=1, ascending=False, method="first") <= TOP_SECTORS) & (n_sec >= MIN_SECTORS).to_numpy()[:, None]
    bot_sec = (sec_sig.rank(axis=1, ascending=True, method="first") <= TOP_SECTORS) & (n_sec >= MIN_SECTORS).to_numpy()[:, None]
    in_top = top_sec.reindex(columns=sec.values).set_axis(stocks, axis=1)             # 这只票的板块当天是不是前 5
    print(f"A. 观察池 {len(stocks)} 只、{sec.nunique()} 个细分；{(n_sec >= MIN_SECTORS).idxmax().date()} 起每天有 {MIN_SECTORS} 个以上板块可排，到 {close.index[-1].date()}")

    def pick(score: pd.DataFrame, ascending: bool) -> pd.DataFrame:
        r = score.where(ret20.notna()).T.groupby(sec).rank(ascending=ascending, method="first").T
        return in_top & (r <= PICKS)

    picks = {"领涨（板块内 20 天涨幅前 2）": pick(ret20, False), "接近一年新高的 2 只": pick(off_high, False),
             "最近 5 天涨最多的 2 只": pick(ret5, False), "补涨（板块内 20 天涨幅最后 2 只）": pick(ret20, True)}
    for h in (5, 20):
        f = (a.shift(-h) / a - 1) * 100
        f = f.where(ret20.notna())
        spy = (adj["SPY"].shift(-h) / adj["SPY"] - 1) * 100
        uni = f.mean(axis=1)
        sec_f = f.T.groupby(sec).mean().T.where(sec_sig.notna())
        ok = (n_sec >= MIN_SECTORS) & f.notna().any(axis=1)
        print(f"\n之后 {h} 天")
        print("  " + line("强势板块（前 5）− 全部板块平均", (sec_f.where(top_sec).mean(axis=1) - sec_f.mean(axis=1))[ok]))
        print("  " + line("强势板块（前 5）− SPY", (sec_f.where(top_sec).mean(axis=1) - spy)[ok]))
        print("  " + line("最弱板块（后 5）− 全部板块平均", (sec_f.where(bot_sec).mean(axis=1) - sec_f.mean(axis=1))[ok]))
        own = sec_f.reindex(columns=sec.values).set_axis(stocks, axis=1)
        for name, m in picks.items():
            print("  " + line(f"强势板块里{name} − 所在板块平均", (f - own).where(m).mean(axis=1)[ok]))
        print("  " + line("强势板块里领涨 2 只 − SPY", (f.where(picks["领涨（板块内 20 天涨幅前 2）"]).mean(axis=1) - spy)[ok]))
        top10 = ret20.rank(axis=1, ascending=False, method="first") <= 10
        print("  " + line("不看板块，全池 20 天涨幅前 10 只 − 全池平均", (f.where(top10).mean(axis=1) - uni)[ok]))
    k = top_sec.astype(int)
    stay = (k & k.shift(5).fillna(0).astype(int)).sum(axis=1)[n_sec >= MIN_SECTORS]
    print(f"\n5 天后强势板块前 5 里还留着 {stay.mean() / TOP_SECTORS * 100:.0f}%")


def part_b() -> None:
    z = np.load(ROOT / "data" / "cache" / "panel.npz", allow_pickle=True)
    dates = pd.to_datetime(z["dates"])
    C = pd.DataFrame(z["C"].T.astype(float), index=dates, columns=z["tickers"])
    V = pd.DataFrame(z["V"].T.astype(float), index=dates, columns=z["tickers"])
    liquid = ((C * V).rolling(20).mean() >= 50e6) & (C >= 5)
    ret20 = (C.pct_change(20, fill_method=None) * 100).where(liquid)
    pct = ret20.rank(axis=1, pct=True)
    wl = {i["symbol"] for i in yaml.safe_load((ROOT / "watchlist.yaml").read_text(encoding="utf-8"))["tickers"]}
    in_wl = [t for t in C.columns if t in wl]
    print(f"\nB. 全市场面板（含已退市），{dates[0].date()} 到 {dates[-1].date()}，每天约 {int(liquid.sum(axis=1).median())} 只流动性够的股票")
    for h in (5, 20):
        last = C.ffill(limit=h)                       # 期间退市的按最后成交价算
        f = ((last.shift(-h) / C - 1) * 100).clip(-95, 300).where(ret20.notna())
        uni = f.mean(axis=1)
        top = f.where(pct >= 0.95).mean(axis=1) - uni
        bot = f.where(pct <= 0.05).mean(axis=1) - uni
        w = ret20[in_wl]
        wtop = f[in_wl].where(w.rank(axis=1, ascending=False, method="first") <= 10).mean(axis=1) - f[in_wl].where(w.notna()).mean(axis=1)
        print(f"  之后 {h} 天：20 天涨幅最高的 5% − 全体 {fmt(*boot_ci(top.dropna().to_numpy()))}；最低的 5% − 全体 {fmt(*boot_ci(bot.dropna().to_numpy()))}；"
              f"同一段时间只看现在观察池里的票，前 10 − 池平均 {fmt(*boot_ci(wtop.dropna().to_numpy()))}")


def part_c() -> None:
    """公平对照：每天按当时的成交额取最大的 250 只（不用后来的名单），看其中 20 天涨幅前 10 只。"""
    z = np.load(ROOT / "data" / "cache" / "panel.npz", allow_pickle=True)
    dates = pd.to_datetime(z["dates"])
    C = pd.DataFrame(z["C"].T.astype(float), index=dates, columns=z["tickers"])
    V = pd.DataFrame(z["V"].T.astype(float), index=dates, columns=z["tickers"])
    dv = (C * V).rolling(20).mean().where(C >= 5)
    big = dv.rank(axis=1, ascending=False, method="first") <= 250
    ret20 = (C.pct_change(20, fill_method=None) * 100).where(big)
    print("\nC. 全市场面板里每天成交额最大的 250 只（按当时的成交额选，没有事后偏差）")
    for h in (5, 20):
        f = ((C.ffill(limit=h).shift(-h) / C - 1) * 100).clip(-95, 300).where(ret20.notna())
        uni = f.mean(axis=1)
        r = ret20.rank(axis=1, ascending=False, method="first")
        top = (f.where(r <= 10).mean(axis=1) - uni).dropna()
        nxt = (f.where((r > 10) & (r <= 50)).mean(axis=1) - uni).dropna()
        bot = (f.where(ret20.rank(axis=1, ascending=True, method="first") <= 10).mean(axis=1) - uni).dropna()
        rng = np.random.default_rng(1)
        vals = ret20.to_numpy().copy()
        for i in range(len(vals)):
            m = ~np.isnan(vals[i]); vals[i, m] = rng.permutation(vals[i, m])
        rs = pd.DataFrame(vals, index=ret20.index, columns=ret20.columns).rank(axis=1, ascending=False, method="first")
        print(f"  之后 {h} 天：20 天涨幅前 10 只 − 这 250 只平均 {fmt(*boot_ci(top.to_numpy()))}；第 11~50 名 {fmt(*boot_ci(nxt.to_numpy()))}；"
              f"跌幅前 10 只 {fmt(*boot_ci(bot.to_numpy()))}；打乱排名（应接近 0）{(f.where(rs <= 10).mean(axis=1) - uni).mean():+.2f}")


if __name__ == "__main__":
    if "--only-c" not in sys.argv:
        part_a("--refresh" in sys.argv)
        part_b()
    part_c()

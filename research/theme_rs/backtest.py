"""主题 ETF 相对强度排名（TradingView 指标 "Theme ETF RS Ranking"）的事后检验。

指标做的事：每个主题用一只 ETF，按"最近 20 天涨幅 − SPY 同期涨幅"排名。
这里问的是：排在前面的主题，之后 5 天、20 天是不是继续跑赢别的主题、跑赢 SPY。

用法：uv run python research/theme_rs/backtest.py [--refresh]
价格取自 Yahoo（全部历史），缓存在 data/cache/theme_rs_prices.pkl。结果打印出来，并写 research/theme_rs/report.md。

口径：
- 信号用不含分红的收盘价（和 TradingView 默认一致），t 日收盘后算出。
- 之后的收益用含分红的复权价，从 t 日收盘到 t+h 日收盘。另算一遍从 t+1 日收盘起算的，看晚一天进场差多少。
- 每天只在当天已经有 20 天涨幅的 ETF 里排名，不到 MIN_NAMES 只的日子不算。
- 置信区间：按天的序列做循环块自助法（块长 63 个交易日），因为相邻日子的持有期重叠。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from market_lab import data  # noqa: E402

THEMES = ("SMH DRAM QTUM AIQ DTCR SKYY IGV BUG FDN BOTZ KOID ARKQ IBIT ETHA WGMI BLOK URA NLR GRID TAN ICLN LIT UFO ITA "
          "XBI ARKG ARKF ARKK MAGS ESPO KWEB REMX GDX SIL COPX").split()
SECTORS = "XLK XLF XLE XLV XLI XLY XLP XLU XLB XLRE XLC".split()      # 对照组 1：标普 11 个行业，不是事后挑的名单
# 对照组 2：SPDR 标普细分行业 ETF 全家（2005~2011 年上市）。比大行业窄，名单由基金公司的产品线决定，不是按现在什么热挑的
INDUSTRIES = "XAR KBE XBI KCE XHE XHS XHB KIE XME XES XOP XPH KRE XRT XSD XSW XTL XTN".split()
BENCH = "SPY"
CACHE = data.CACHE_DIR / "theme_rs_prices.pkl"
MIN_NAMES = 15
BLOCK = 63
N_BOOT = 5000
SEED = 20261210


def fetch(refresh: bool = False) -> dict[str, pd.DataFrame]:
    """{"close": 不含分红的收盘价, "adj": 含分红的复权价}，列是代码。"""
    if CACHE.exists() and not refresh:
        return pd.read_pickle(CACHE)
    close, adj = {}, {}
    for t in [BENCH] + THEMES + SECTORS + [x for x in INDUSTRIES if x not in THEMES]:
        j = data._yahoo_get(t, {"period1": 0, "period2": int(time.time()), "interval": "1d", "events": "div,split"})
        idx = pd.to_datetime(j["timestamp"], unit="s").normalize()
        c = pd.Series(j["indicators"]["quote"][0]["close"], index=idx, dtype=float)
        a = pd.Series(j["indicators"]["adjclose"][0]["adjclose"], index=idx, dtype=float)
        keep = c.notna() & a.notna() & ~idx.duplicated(keep="last")
        close[t], adj[t] = c[keep], a[keep]
        time.sleep(0.3)
    out = {"close": pd.DataFrame(close).sort_index(), "adj": pd.DataFrame(adj).sort_index()}
    today = pd.Timestamp(data._now_ct().date())
    if data._session_tag() == "am":           # 收盘前今天那根还没走完，不要
        out = {k: v[v.index < today] for k, v in out.items()}
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(out, CACHE)
    return out


def boot_ci(x: np.ndarray) -> tuple[float, float, float]:
    """均值和 95% 区间（循环块自助法）。"""
    x = x[~np.isnan(x)]
    n = len(x)
    if n < BLOCK * 2:
        return float("nan"), float("nan"), float("nan")
    nb = int(np.ceil(n / BLOCK))
    starts = np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, nb))      # 每次调用同一个种子：结果不随调用顺序变
    idx = ((starts[:, :, None] + np.arange(BLOCK)[None, None, :]) % n).reshape(N_BOOT, -1)[:, :n]
    means = x[idx].mean(axis=1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def signal(close: pd.DataFrame, names: list[str], lookback: int) -> pd.DataFrame:
    """指标的排名依据：lookback 天涨幅 − 基准同期涨幅（%）。只用到 t 日及以前的收盘价。"""
    ret = close[names + [BENCH]].pct_change(lookback, fill_method=None) * 100
    return ret[names].sub(ret[BENCH], axis=0)


def forward(adj: pd.DataFrame, names: list[str], h: int, delay: int = 0) -> pd.DataFrame:
    """t+delay 日收盘到 t+delay+h 日收盘的收益（%），放在 t 这一行。"""
    a = adj[names + [BENCH]]
    return (a.shift(-(h + delay)) / a.shift(-delay) - 1) * 100


def daily_stats(sig: pd.DataFrame, fwd: pd.DataFrame, names: list[str], k: int, min_names: int) -> pd.DataFrame:
    """每天一行：前 k、后 k 的之后收益（相对全体平均、相对 SPY），全体平均相对 SPY，秩相关。"""
    f = fwd[names].where(sig.notna())                # 只算当天有信号的
    s = sig[names]                                   # 排名只看信号本身，不看之后有没有收益（那样会用到未来）
    n = s.notna().sum(axis=1)
    ok = n >= min_names
    rank_desc = s.rank(axis=1, ascending=False, method="first")      # 并列时也恰好取 k 只
    rank_asc = s.rank(axis=1, ascending=True, method="first")
    uni = f.mean(axis=1)
    top = f.where(rank_desc <= k).mean(axis=1)
    bot = f.where(rank_asc <= k).mean(axis=1)
    ic = s.rank(axis=1).corrwith(f.rank(axis=1), axis=1)
    out = pd.DataFrame({"n": n, "top_vs_uni": top - uni, "bot_vs_uni": bot - uni, "top_minus_bot": top - bot,
                        "top_vs_spy": top - fwd[BENCH], "uni_vs_spy": uni - fwd[BENCH], "ic": ic})
    return out[ok].dropna(subset=["top_vs_uni"])


def fmt(m: float, lo: float, hi: float, unit: str = "") -> str:
    if np.isnan(m):
        return "样本不够"
    star = "" if lo <= 0 <= hi else " *"
    return f"{m:+.2f}{unit} [{lo:+.2f}, {hi:+.2f}]{star}"


def summarize(d: pd.DataFrame, cols=("top_vs_uni", "top_vs_spy", "bot_vs_uni", "top_minus_bot", "uni_vs_spy", "ic")) -> dict[str, str]:
    return {c: fmt(*boot_ci(d[c].to_numpy())) for c in cols}


def turnover(sig: pd.DataFrame, k: int, h: int, min_names: int) -> float:
    """h 天后前 k 名里换掉了多少（比例）。"""
    top = (sig.rank(axis=1, ascending=False) <= k) & (sig.notna().sum(axis=1) >= min_names).to_numpy()[:, None]
    a, b = top.iloc[:-h].to_numpy(), top.iloc[h:].to_numpy()
    valid = a.sum(axis=1) == k
    return float(1 - ((a & b).sum(axis=1)[valid] / k).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    px = fetch(args.refresh)
    close, adj = px["close"], px["adj"]
    lines: list[str] = []

    def say(text: str = "") -> None:
        print(text)
        lines.append(text)

    first = close[THEMES].apply(pd.Series.first_valid_index)
    say(f"数据到 {close.index[-1].date()}。35 只主题 ETF 里最早的 {first.min().date()}，最晚上市的 {first.idxmax()} {first.max().date()}。")
    r = adj.pct_change(fill_method=None)
    odd = [(t, d.date(), round(float(v) * 100, 1)) for t in THEMES + SECTORS for d, v in r[t][r[t].abs() > 0.35].items()]
    say(f"单日涨跌超过 35% 的记录（可能是坏数据）：{odd or '没有'}")

    # ---------- 主检验：和指标一样按 20 天超额排名 ----------
    sig20 = signal(close, THEMES, 20)
    say("\n## 主检验：按 20 天超额排名，看之后 5 天和 20 天")
    say("数字是之后收益的差（百分点），方括号是 95% 区间，带 * 表示区间不含 0。")
    main_rows = {}
    for h in (5, 20):
        d = daily_stats(sig20, forward(adj, THEMES, h), THEMES, 5, MIN_NAMES)
        main_rows[h] = d
        s = summarize(d)
        say(f"\n之后 {h} 天（{d.index[0].date()} 到 {d.index[-1].date()}，{len(d)} 天，每天 {int(d['n'].min())}~{int(d['n'].max())} 只可排）")
        say(f"  前 5 名 − 全体主题平均：{s['top_vs_uni']}")
        say(f"  前 5 名 − SPY：        {s['top_vs_spy']}")
        say(f"  后 5 名 − 全体主题平均：{s['bot_vs_uni']}")
        say(f"  前 5 名 − 后 5 名：    {s['top_minus_bot']}")
        say(f"  全体主题平均 − SPY：   {s['uni_vs_spy']}")
        say(f"  排名和之后收益的秩相关：{s['ic']}")
        say(f"  前 5 名跑赢全体平均的天数占 {(d['top_vs_uni'] > 0).mean() * 100:.0f}%，跑赢 SPY 的占 {(d['top_vs_spy'] > 0).mean() * 100:.0f}%；"
            f"前 5 名相对 SPY 最差的 5% 日子低于 {d['top_vs_spy'].quantile(0.05):+.1f}")
        say(f"  {h} 天后前 5 名换掉 {turnover(sig20, 5, h, MIN_NAMES) * 100:.0f}%")

    # ---------- 分段 ----------
    say("\n## 分时间段（前 5 名 − 全体主题平均）")
    spy = close[BENCH]
    above = (spy > spy.rolling(200).mean())
    for h in (5, 20):
        d = main_rows[h]
        cuts = [("2019 年及以前", d[d.index.year <= 2019]), ("2020~2022", d[(d.index.year >= 2020) & (d.index.year <= 2022)]),
                ("2023 年起", d[d.index.year >= 2023]), ("SPY 在 200 日线上方", d[above.reindex(d.index).fillna(False)]),
                ("SPY 在 200 日线下方", d[~above.reindex(d.index).fillna(True)])]
        say(f"之后 {h} 天：" + "；".join(f"{name} {fmt(*boot_ci(x['top_vs_uni'].to_numpy()))}（{len(x)} 天）" for name, x in cuts))

    say("\n## 逐年和去掉 2025~2026 年（前 5 名 − 全体主题平均）")
    for h in (5, 20):
        d = main_rows[h]
        by = d["top_vs_uni"].groupby(d.index.year).mean()
        say(f"之后 {h} 天逐年：" + " ".join(f"{y % 100:02d}:{v:+.2f}" for y, v in by.items()) + f"（{(by > 0).sum()}/{len(by)} 年为正）")
        ex = d[d.index.year <= 2024]
        say(f"之后 {h} 天，只看 2024 年及以前：前 5 − 全体 {fmt(*boot_ci(ex['top_vs_uni'].to_numpy()))}；前 5 − SPY {fmt(*boot_ci(ex['top_vs_spy'].to_numpy()))}；"
            f"2025~2026：{fmt(*boot_ci(d[d.index.year >= 2025]['top_vs_uni'].to_numpy()))}；前 5 − SPY {fmt(*boot_ci(d[d.index.year >= 2025]['top_vs_spy'].to_numpy()))}")
    yr = main_rows[5]["top_vs_spy"].groupby(main_rows[5].index.year).mean()
    say(f"前 5 名按 5 天口径跑赢 SPY 的年份：{(yr > 0).sum()}/{len(yr)}；2011~2022 年里 {(yr.loc[2011:2022] > 0).sum()}/12")
    d20 = main_rows[20]["top_vs_uni"]
    ts = [(lambda x: x.mean() / (x.std(ddof=1) / np.sqrt(len(x))))(d20.iloc[o::20]) for o in range(20)]
    say(f"之后 20 天改成每 20 天换一次仓（20 种起点）：t 值平均 {np.mean(ts):+.2f}，超过 2 的有 {sum(t > 2 for t in ts)}/20 种")
    say("优势是哪几天挣到的（前 5 − 全体，累计）：" + "；".join(
        f"{h} 天 {daily_stats(sig20, forward(adj, THEMES, h), THEMES, 5, MIN_NAMES)['top_vs_uni'].mean():+.2f}" for h in (1, 3, 5, 10, 15, 20, 40)))
    crypto = ["IBIT", "ETHA", "WGMI", "BLOK"]
    top5m = sig20.rank(axis=1, ascending=False, method="first") <= 5
    for h in (5, 20):
        f = forward(adj, THEMES, h)[THEMES].where(sig20.notna())
        exc = f.sub(f.mean(axis=1), axis=0)
        d = main_rows[h]
        part = (exc[crypto].where(top5m[crypto]).sum(axis=1) / 5).reindex(d.index)
        for name, m in (("全部年份", d.index.year >= 0), ("2023 年起", d.index.year >= 2023)):
            say(f"之后 {h} 天，{name}：加密相关 4 只占了前 5 名位置的 {top5m[crypto].reindex(d.index)[m].sum(axis=1).mean() / 5 * 100:.0f}%，"
                f"贡献了优势的 {part[m].mean() / d['top_vs_uni'][m].mean() * 100:.0f}%")

    say("\n## 相对 SPY（前 5 名 − SPY；括号里是全体主题平均 − SPY）")
    for h in (5, 20):
        d = main_rows[h]
        cuts = [("2019 年及以前", d[d.index.year <= 2019]), ("2020~2022", d[(d.index.year >= 2020) & (d.index.year <= 2022)]), ("2023 年起", d[d.index.year >= 2023])]
        say(f"之后 {h} 天：" + "；".join(f"{name} {fmt(*boot_ci(x['top_vs_spy'].to_numpy()))}（{fmt(*boot_ci(x['uni_vs_spy'].to_numpy()))}）" for name, x in cuts))

    # ---------- 名单是 2026 年底挑的：结果是不是靠后来才火的那几只 ----------
    say("\n## 换名单（前 5 名 − 该名单全体平均；分 2022 年及以前 / 2023 年起）")
    subsets = {"只用 2015 年以前上市的": [t for t in THEMES if first[t] < pd.Timestamp("2015-01-01")],
               "去掉 2023 年以后上市的": [t for t in THEMES if first[t] < pd.Timestamp("2023-01-01")],
               "去掉加密相关 4 只": [t for t in THEMES if t not in ("IBIT", "ETHA", "WGMI", "BLOK")],
               "去掉 ARK 4 只": [t for t in THEMES if not t.startswith("ARK")],
               "去掉金属矿 5 只": [t for t in THEMES if t not in ("GDX", "SIL", "COPX", "REMX", "LIT")],
               "去掉半导体和 AI 6 只": [t for t in THEMES if t not in ("SMH", "DRAM", "AIQ", "QTUM", "DTCR", "MAGS")]}
    for name, names in subsets.items():
        sg = signal(close, names, 20)
        parts = []
        for h in (5, 20):
            d = daily_stats(sg, forward(adj, names, h), names, 5, MIN_NAMES)
            parts.append(f"之后 {h} 天 {fmt(*boot_ci(d[d.index.year <= 2022]['top_vs_uni'].to_numpy()))} / {fmt(*boot_ci(d[d.index.year >= 2023]['top_vs_uni'].to_numpy()))}")
        dall = {h: daily_stats(sg, forward(adj, names, h), names, 5, MIN_NAMES) for h in (5, 20)}
        say(f"{name}（{len(names)} 只）：" + "；".join(parts) + "。全部年份：" + "；".join(f"之后 {h} 天 {summarize(dall[h])['top_vs_uni']}" for h in (5, 20)))

    # ---------- 自检 ----------
    say("\n## 自检")
    d1 = daily_stats(sig20, forward(adj, THEMES, 20, delay=1), THEMES, 5, MIN_NAMES)
    say(f"晚一天进场（t+1 收盘起算 20 天）：前 5 − 全体 {summarize(d1)['top_vs_uni']}")
    rng = np.random.default_rng(SEED)
    f20 = forward(adj, THEMES, 20)
    means = []
    for _ in range(40):
        vals = sig20.to_numpy().copy()
        for i in range(len(vals)):
            m = ~np.isnan(vals[i])
            vals[i, m] = rng.permutation(vals[i, m])
        means.append(daily_stats(pd.DataFrame(vals, index=sig20.index, columns=sig20.columns), f20, THEMES, 5, MIN_NAMES)["top_vs_uni"].mean())
    say(f"把每天的排名打乱 40 次（应该接近 0）：前 5 − 全体 平均 {np.mean(means):+.3f}，范围 {min(means):+.2f} ~ {max(means):+.2f}")
    cheat = forward(adj, THEMES, 20)[THEMES].sub(forward(adj, THEMES, 20)[BENCH], axis=0)
    dc = daily_stats(cheat, forward(adj, THEMES, 20), THEMES, 5, MIN_NAMES)
    say(f"偷看未来（用之后 20 天收益当信号，应该很大）：前 5 − 全体 {dc['top_vs_uni'].mean():+.2f}")
    last = sig20.iloc[-1].dropna().sort_values(ascending=False)
    say(f"最新一天的前 3 名：{', '.join(f'{t} {v:+.1f}' for t, v in last.head(3).items())}；后 3 名：{', '.join(f'{t} {v:+.1f}' for t, v in last.tail(3).items())}")

    # ---------- 探索性的变体（看了很多个，单看某一个显著不算数） ----------
    say("\n## 变体（探索性，前 5 名 − 全体主题平均）")
    for lb in (5, 10, 20, 60, 120, 250):
        s = signal(close, THEMES, lb)
        say(f"回看 {lb:>3} 天：" + "；".join(f"之后 {h} 天 {summarize(daily_stats(s, forward(adj, THEMES, h), THEMES, 5, MIN_NAMES))['top_vs_uni']}" for h in (5, 20)))
    say("只取前 3 名：" + "；".join(f"之后 {h} 天 {summarize(daily_stats(sig20, forward(adj, THEMES, h), THEMES, 3, MIN_NAMES))['top_vs_uni']}" for h in (5, 20)))
    dex = r[THEMES].sub(r[BENCH], axis=0) * 100
    vol = dex.rolling(60, min_periods=40).std() * np.sqrt(20)
    sig_va = sig20 / vol
    say("按波动率调整后排名：" + "；".join(f"之后 {h} 天 {summarize(daily_stats(sig_va, forward(adj, THEMES, h), THEMES, 5, MIN_NAMES))['top_vs_uni']}" for h in (5, 20)))
    say("只按波动大小排名（对照）：" + "；".join(f"之后 {h} 天 {summarize(daily_stats(vol.where(sig20.notna()), forward(adj, THEMES, h), THEMES, 5, MIN_NAMES))['top_vs_uni']}" for h in (5, 20)))

    # 20 天排名 × 5 天强弱 的四种组合（各取 20 天排名的前 1/3 和后 1/3）
    say("\n## 20 天排名和 5 天强弱的四种组合（之后收益 − 全体主题平均）")
    sig5 = signal(close, THEMES, 5)
    pct = sig20.rank(axis=1, pct=True)
    for h in (5, 20):
        f = forward(adj, THEMES, h)
        fx = f[THEMES].where(sig20.notna())
        uni = fx.mean(axis=1)
        ok = sig20.notna().sum(axis=1) >= MIN_NAMES
        cells = {"20 天强 + 5 天强": (pct > 2 / 3) & (sig5 > 0), "20 天强 + 5 天弱": (pct > 2 / 3) & (sig5 <= 0),
                 "20 天弱 + 5 天强": (pct <= 1 / 3) & (sig5 > 0), "20 天弱 + 5 天弱": (pct <= 1 / 3) & (sig5 <= 0)}
        parts = []
        for name, mask in cells.items():
            x = (fx.where(mask).mean(axis=1) - uni)[ok].dropna()
            parts.append(f"{name} {fmt(*boot_ci(x.to_numpy()))}")
        say(f"之后 {h} 天：" + "；".join(parts))
    top5 = sig20.rank(axis=1, ascending=False) <= 5
    for h in (5, 20):
        f = forward(adj, THEMES, h)
        fx = f[THEMES].where(sig20.notna())
        uni = fx.mean(axis=1)
        ok = sig20.notna().sum(axis=1) >= MIN_NAMES
        raw20 = close[THEMES].pct_change(20, fill_method=None)
        up = (fx.where(top5 & (raw20 > 0)).mean(axis=1) - uni)[ok].dropna()
        dn = (fx.where(top5 & (raw20 <= 0)).mean(axis=1) - uni)[ok].dropna()
        say(f"之后 {h} 天：前 5 名里自己在涨的 {fmt(*boot_ci(up.to_numpy()))}（{len(up)} 天有）；前 5 名里自己在跌的 {fmt(*boot_ci(dn.to_numpy()))}（{len(dn)} 天有）")

    # ---------- 对照组：11 只标普行业 ETF ----------
    say("\n## 对照组：标普行业 ETF（9~11 只，名单不是事后挑的），前 3 名 − 全体平均")
    for lb in (20, 120):
        s = signal(close, SECTORS, lb)
        say(f"回看 {lb} 天：" + "；".join(
            f"之后 {h} 天 {summarize(daily_stats(s, forward(adj, SECTORS, h), SECTORS, 3, 9))['top_vs_uni']}（{len(daily_stats(s, forward(adj, SECTORS, h), SECTORS, 3, 9))} 天）"
            for h in (5, 20)))

    say("\n## 对照组 2：SPDR 细分行业 ETF（12~18 只），前 5 名 − 全体平均；分 2022 年及以前 / 2023 年起")
    for lb in (20, 120, 250):
        sg = signal(close, INDUSTRIES, lb)
        parts = []
        for h in (5, 20):
            d = daily_stats(sg, forward(adj, INDUSTRIES, h), INDUSTRIES, 5, 12)
            parts.append(f"之后 {h} 天 {summarize(d)['top_vs_uni']}（{len(d)} 天；{fmt(*boot_ci(d[d.index.year <= 2022]['top_vs_uni'].to_numpy()))} / {fmt(*boot_ci(d[d.index.year >= 2023]['top_vs_uni'].to_numpy()))}）")
        say(f"回看 {lb} 天：" + "；".join(parts))
    start = main_rows[5].index[0]
    for label, names, k, mn in (("标普行业", SECTORS, 3, 9), ("细分行业", INDUSTRIES, 5, 12)):
        sg = signal(close, names, 20)
        parts = []
        for h in (5, 20):
            d = daily_stats(sg, forward(adj, names, h), names, k, mn)
            d = d[d.index >= start]
            parts.append(f"之后 {h} 天 {summarize(d)['top_vs_uni']}，秩相关 {summarize(d)['ic']}")
        say(f"和主题名单同一段日期（{start.date()} 起），{label}：" + "；".join(parts))
    sg = signal(close, SECTORS, 20)
    d = daily_stats(sg, forward(adj, SECTORS, 20), SECTORS, 3, 9)
    say(f"标普行业 ETF 回看 20 天、之后 20 天，分段：2022 年及以前 {fmt(*boot_ci(d[d.index.year <= 2022]['top_vs_uni'].to_numpy()))} / 2023 年起 {fmt(*boot_ci(d[d.index.year >= 2023]['top_vs_uni'].to_numpy()))}")

    (Path(__file__).parent / "report.md").write_text(
        "# 主题 ETF 相对强度排名的事后检验\n\n由 `backtest.py` 生成，口径见脚本开头。\n\n```\n" + "\n".join(lines) + "\n```\n", encoding="utf-8")


if __name__ == "__main__":
    main()

"""早间关注清单：现在最强的几个细分板块，和板块里涨得最多的票。给看动量、看轮动的人当观察名单。

只描述"现在谁最强"，不代表之后还会涨。2026-12-10 的检验（research/focus/leaders_test.py、research/theme_rs/）：
- 观察池的细分板块按 20 天涨幅排名，前 5 名之后 5 天只比其他板块多 0.04 个百分点 [-0.09, +0.18]，和 0 分不开；
- 强势板块里的领涨股、接近一年新高的、最近 5 天最强的、补涨的，都没有比同板块平均更好；
- 没有事后挑选偏差的全市场数据里，20 天涨幅最高的 5% 之后 5 天落后 0.53 个百分点；
  每天成交额最大的 250 只里涨幅前 10 只是 -0.10 [-0.62, +0.42]。
所以推送和简报里都不写"值得买""会继续涨"。
"""
from __future__ import annotations

import pandas as pd

from . import data
from .brief import PUSH_MAX
from .sectors import MIN_NAMES, THIN_OK
from .stock import SPLIT_GAP, SPLIT_LOOKBACK

LOOKBACK = 20           # 和用户在 TradingView 上用的板块相对强度指标同一个口径
TOP_N = 5
BOTTOM_N = 3
LEADERS = 2
NEW_DAYS = 5            # 这么多个交易日前还不在前 TOP_N 名的，算本周新进
WARN_FAILED = 20


def _ret(close: pd.Series, back: int = 0) -> float | None:
    """到倒数第 back+1 根收盘为止的 LOOKBACK 天涨幅（%）。历史不够返回 None。"""
    if len(close) < LOOKBACK + back + 1:
        return None
    return float(close.iloc[-1 - back] / close.iloc[-1 - back - LOOKBACK] - 1) * 100


def _closes(symbol: str) -> pd.Series:
    close = data.get_daily(symbol, "2y")["Close"]
    gap = (close / close.shift(1)).tail(SPLIT_LOOKBACK)
    if (gap < SPLIT_GAP).any():         # 和 stock.analyze 同一条保护：拆股没调整时涨跌幅是假的
        raise ValueError("收盘不到前一天的一半，多半是拆股还没调整")
    return close


def _rank(stocks: dict[str, dict], spy: float, key: str) -> list[dict]:
    """各细分板块按 key（成员的 LOOKBACK 天涨幅）的平均减 SPY 排名，强的在前。"""
    by: dict[str, list[dict]] = {}
    for s in stocks.values():
        if s.get(key) is not None:
            by.setdefault(s["sector"], []).append(s)
    out = []
    for sector, rows in by.items():
        if len(rows) < MIN_NAMES and not (sector in THIN_OK and len(rows) >= 2):
            continue
        avg = sum(r[key] for r in rows) / len(rows)
        out.append({"sector": sector, "ret": avg, "ex": avg - spy, "n": len(rows),
                    "members": sorted(rows, key=lambda r: -r[key])})
    return sorted(out, key=lambda x: -x["ex"])


def build(watchlist: list[dict], holdings: set[str]) -> dict:
    """{"as_of", "spy", "top": [...], "bottom": [...], "ranked": 全部板块, "n_ok", "failed"}。SPY 取不到直接报错。"""
    spy_close = data.get_daily("SPY", "2y")["Close"]
    as_of = spy_close.index[-1]
    items = [i for i in watchlist if i.get("sector")]

    def one(item):
        try:
            close = _closes(item["symbol"])
            if close.index[-1] != as_of:
                raise ValueError(f"日线只到 {close.index[-1].date()}")
            return item, close, None
        except Exception as e:
            return item, None, str(e)

    stocks, failed = {}, []
    for item, close, err in data.pmap(one, items):
        if err:
            failed.append(item["symbol"])
            continue
        stocks[item["symbol"]] = {"ticker": item["symbol"], "sector": item["sector"], "held": item["symbol"] in holdings,
                                  "now": _ret(close), "before": _ret(close, NEW_DAYS)}
    ranked = _rank(stocks, _ret(spy_close), "now")
    earlier = [x["sector"] for x in _rank(stocks, _ret(spy_close, NEW_DAYS), "before")]
    was_top = set(earlier[:TOP_N])
    for i, x in enumerate(ranked, 1):
        x["rank"] = i
        x["rank_before"] = earlier.index(x["sector"]) + 1 if x["sector"] in earlier else None
        x["new"] = i <= TOP_N and x["sector"] not in was_top
        x["leaders"] = [{"ticker": m["ticker"], "ret": m["now"], "ex": m["now"] - _ret(spy_close), "held": m["held"]}
                        for m in x.pop("members")[:LEADERS]]
    return {"as_of": as_of.date().isoformat(), "spy": _ret(spy_close), "top": ranked[:TOP_N],
            "bottom": ranked[TOP_N:][-BOTTOM_N:][::-1], "ranked": ranked,
            "n_ok": len(stocks), "failed": failed}


def _n(x: float) -> str:
    return f"{x:+.0f}"


def push_text(res: dict) -> str:
    """推送原文，不超过 PUSH_MAX 字。数字是近 20 天的实际涨幅（%）：排名和"减 SPY"之后一样，但一眼能看出是真在涨还是只是跌得少。"""
    total = res["n_ok"] + len(res["failed"])
    if not res["top"]:
        return f"⚠关注清单失败：观察池 {total} 只里 {len(res['failed'])} 只取数失败，排不出板块"
    lines = []
    if len(res["failed"]) > WARN_FAILED:
        lines.append(f"⚠{len(res['failed'])}/{total}只取数失败，板块排名不全")
    lines.append(f"🔥最强板块和领涨股(20日涨幅%,SPY{_n(res['spy'])})")
    for x in res["top"]:
        names = " ".join(f"{m['ticker']}{'★' if m['held'] else ''}{_n(m['ret'])}" for m in x["leaders"])
        lines.append(f"{'🆕' if x['new'] else ''}{x['sector']}{_n(x['ret'])}: {names}")
    weak = "最弱: " + " ".join(f"{x['sector']}{_n(x['ret'])}" for x in res["bottom"])
    while len("\n".join(lines)) > PUSH_MAX and len(lines) > 2:      # 放不下就从最后一个板块开始去掉
        lines.pop()
    if res["bottom"] and len("\n".join(lines + [weak])) <= PUSH_MAX:
        lines.append(weak)
    return "\n".join(lines)


def brief_md(res: dict) -> str:
    """给最终回复用的完整版：前 10 个板块、最弱 5 个，带绝对涨幅和一周前的名次。"""
    if not res["top"]:
        return push_text(res)
    out = [f"数据日期：{res['as_of']} 收盘。SPY 近 20 日 {res['spy']:+.1f}%。共 {len(res['ranked'])} 个细分板块参加排名（{res['n_ok']} 只票）。"]
    if res["failed"]:
        out.append(f"⚠ {len(res['failed'])} 只取数失败，没算进去：{' '.join(res['failed'][:30])}")
    out.append("【最强板块】按板块成员近 20 日涨幅的平均减 SPY 排名；🆕 = 一周前还不在前 5")

    def row(x: dict) -> str:
        before = f"一周前第 {x['rank_before']} 名" if x["rank_before"] else "一周前没有排名"
        names = "、".join(f"{m['ticker']}{'★' if m['held'] else ''} {m['ret']:+.1f}%" for m in x["leaders"])
        return (f"{x['rank']}. {'🆕' if x['new'] else ''}{x['sector']}：比 SPY 多 {x['ex']:+.1f}（板块自己 {x['ret']:+.1f}%，{x['n']} 只，{before}）"
                f"｜板块内最强：{names}")

    out.extend(row(x) for x in res["ranked"][:10])
    out.append("【最弱板块】")
    out.extend(row(x) for x in res["ranked"][-5:][::-1] if x["rank"] > 10)
    out.append("说明：这份清单只说明现在谁最强、谁最弱。历史检验里，最强的板块之后并没有稳定跑赢其他板块，板块里涨得最多的票也没有比同板块其他票更好；"
               "全市场数据里近 20 日涨得最猛的股票之后一周反而略落后。★ 是持仓。")
    return "\n".join(out) + "\n"

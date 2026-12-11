"""早间关注清单（focus.py）：板块排名、领涨股、新进标记、取数失败、推送长度。"""
import numpy as np
import pandas as pd
import pytest

from market_lab import data, focus

DAYS = pd.bdate_range(end="2026-12-10", periods=60)


def _close(total_pct, last5_pct=0.0, days=DAYS):
    """60 根收盘价：最近 20 天一共涨 total_pct，其中最后 5 天涨 last5_pct，更早的是平的。"""
    c = np.full(len(days), 100.0)
    c[-20:-5] = np.linspace(100, 100 * (1 + (total_pct - last5_pct) / 100), 16)[1:]
    c[-5:] = np.linspace(c[-6], 100 * (1 + total_pct / 100), 6)[1:]
    return pd.DataFrame({"Close": c}, index=days)


def _setup(monkeypatch, moves, spy=0.0):
    frames = {t: _close(*m) if isinstance(m, tuple) else m for t, m in moves.items()}
    frames["SPY"] = _close(spy)

    def get_daily(t, period="2y"):
        if frames.get(t) is None:
            raise RuntimeError("Yahoo 429")
        return frames[t]

    monkeypatch.setattr(data, "get_daily", get_daily)


WL = [{"symbol": f"{s}{i}", "sector": s} for s in ("甲", "乙", "丙", "丁", "戊", "己", "庚") for i in (1, 2, 3)]


def _moves(**over):
    base = {"甲": 30, "乙": 20, "丙": 10, "丁": 5, "戊": 0, "己": -10, "庚": -20}
    m = {f"{s}{i}": (base[s] + i, 0.0) for s in base for i in (1, 2, 3)}
    m.update(over)
    return m


def test_ranks_sectors_by_20_day_return_and_names_the_leaders(monkeypatch):
    _setup(monkeypatch, _moves(), spy=-7)
    res = focus.build(WL, holdings={"甲3"})
    assert [x["sector"] for x in res["top"]] == ["甲", "乙", "丙", "丁", "戊"] and [x["sector"] for x in res["bottom"]] == ["庚", "己"]
    assert [m["ticker"] for m in res["top"][0]["leaders"]] == ["甲3", "甲2"] and res["top"][0]["ret"] == pytest.approx(32.0)
    assert res["top"][0]["ex"] == pytest.approx(39.0) and res["n_ok"] == 21 and res["failed"] == []
    text = focus.push_text(res)
    assert text.splitlines()[0] == "🔥最强板块和领涨股(20日涨幅%,SPY-7)" and text.splitlines()[1] == "甲+32: 甲3★+33 甲2+32"
    assert text.splitlines()[-1] == "最弱: 庚-18 己-8" and len(text) <= focus.PUSH_MAX and "🆕" not in text


def test_sector_that_climbed_this_week_is_marked_new(monkeypatch):
    late = {f"己{i}": (40.0 + i, 45.0) for i in (1, 2, 3)}       # 一周前还在跌，最近 5 天涨上来
    _setup(monkeypatch, _moves(**late))
    res = focus.build(WL, holdings=set())
    top = {x["sector"]: x for x in res["top"]}
    assert res["top"][0]["sector"] == "己" and top["己"]["new"] and top["己"]["rank_before"] > 5 and not top["甲"]["new"]
    assert focus.push_text(res).splitlines()[1].startswith("🆕己+42")


def test_failed_stale_and_unadjusted_split_stocks_are_left_out(monkeypatch):
    stale = _close(50.0, days=DAYS[:-1])                         # 日线缺最后一根
    split = _close(50.0)
    split.iloc[-1] = split.iloc[-1] / 8                          # 拆股没调整：看起来一天跌了 87%
    _setup(monkeypatch, _moves(**{"甲1": None, "甲2": stale, "乙1": split, "乙4": (24.0, 0.0)}))
    res = focus.build(WL + [{"symbol": "乙4", "sector": "乙"}], holdings=set())
    assert sorted(res["failed"]) == ["乙1", "甲1", "甲2"] and res["n_ok"] == 19
    assert "甲" not in [x["sector"] for x in res["ranked"]]      # 只剩 1 只，不够 3 只，不排
    assert [m["ticker"] for m in next(x for x in res["ranked"] if x["sector"] == "乙")["leaders"]] == ["乙4", "乙3"]


def test_thin_sector_is_not_ranked_except_eda(monkeypatch):
    wl = WL + [{"symbol": "薄1", "sector": "薄"}, {"symbol": "薄2", "sector": "薄"}, {"symbol": "SNPS", "sector": "EDA"}, {"symbol": "CDNS", "sector": "EDA"}]
    _setup(monkeypatch, _moves(**{"薄1": (90, 0), "薄2": (90, 0), "SNPS": (80, 0), "CDNS": (80, 0)}))
    ranked = [x["sector"] for x in focus.build(wl, set())["ranked"]]
    assert ranked[0] == "EDA" and "薄" not in ranked


def test_push_fits_the_limit_and_says_so_when_data_is_missing(monkeypatch):
    wl = [{"symbol": f"TICK{n}{i}", "sector": f"很长的板块名字{n}"} for n in "一二三四五六七八" for i in (1, 2, 3)]
    _setup(monkeypatch, {i["symbol"]: (-25.0 - k, 0.0) for k, i in enumerate(wl)}, spy=-12)
    res = focus.build(wl, {i["symbol"] for i in wl})
    text = focus.push_text(res)
    assert len(text) <= focus.PUSH_MAX and text.startswith("🔥") and len(text.splitlines()) >= 3
    _setup(monkeypatch, {i["symbol"]: None for i in WL})
    res = focus.build(WL, set())
    assert focus.push_text(res).startswith("⚠关注清单失败") and focus.brief_md(res).startswith("⚠关注清单失败")
    many = {i["symbol"]: None for i in WL[:3]}                   # 少量失败：推送照常，不加警告
    _setup(monkeypatch, _moves(**many))
    assert focus.push_text(focus.build(WL, set())).startswith("🔥")
    monkeypatch.setattr(focus, "WARN_FAILED", 2)
    assert focus.push_text(focus.build(WL, set())).startswith("⚠3/21只取数失败")


def test_spy_failure_is_an_error_not_an_empty_list(monkeypatch):
    _setup(monkeypatch, _moves())
    real = data.get_daily
    monkeypatch.setattr(data, "get_daily", lambda t, period="2y": (_ for _ in ()).throw(RuntimeError("429")) if t == "SPY" else real(t, period))
    with pytest.raises(RuntimeError):
        focus.build(WL, set())

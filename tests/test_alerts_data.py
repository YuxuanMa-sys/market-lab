"""盘中提醒和数据层的回归测试（2026-11-04：Polygon 掉到免费档后暴露的问题）。"""
import numpy as np
import pandas as pd
import pytest

from market_lab import alerts, data


def _df(n=300, last=100.0, end="2026-11-03"):
    idx = pd.bdate_range(end=end, periods=n)
    c = np.full(n, last, dtype=float) + np.sin(np.arange(n)) * 0.5
    return pd.DataFrame({"Open": c, "High": c + 1, "Low": c - 1, "Close": c, "Volume": np.full(n, 1e6)}, index=idx)


def test_price_minutes_ago():
    bars = [(1000, 10.0), (1300, 11.0), (1600, 12.0)]
    assert alerts._price_minutes_ago(bars, minutes=5, now_ts=1600) == 11.0     # 5 分钟前
    assert alerts._price_minutes_ago(bars, minutes=60, now_ts=1600) is None    # 那时还没开盘
    assert alerts._price_minutes_ago([], minutes=60, now_ts=1600) is None


def test_partial_bar_is_dropped_only_before_close(monkeypatch):
    df = _df(end="2026-11-04")
    monkeypatch.setattr(data, "_now_ct", lambda: pd.Timestamp("2026-11-04 11:00").to_pydatetime())
    assert data._drop_partial_bar(df).index[-1] == pd.Timestamp("2026-11-03")
    monkeypatch.setattr(data, "_now_ct", lambda: pd.Timestamp("2026-11-04 16:30").to_pydatetime())
    assert data._drop_partial_bar(df).index[-1] == pd.Timestamp("2026-11-04")
    # 盘前或休市日：最后一根本来就是之前的，不动
    monkeypatch.setattr(data, "_now_ct", lambda: pd.Timestamp("2026-11-05 07:00").to_pydatetime())
    assert data._drop_partial_bar(df).index[-1] == pd.Timestamp("2026-11-04")


def test_crash_today_is_flagged_against_yesterdays_close(monkeypatch):
    """回归：今天暴跌的票必须判定为新进入低位。原先日线带今天的半根，和"昨收"比其实是和今天比，判不出来。"""
    df = _df()
    monkeypatch.setattr(data, "get_daily", lambda t, period="2y": df)
    monkeypatch.setattr(data, "get_intraday", lambda t: {"last": 70.0, "prev_close": 100.0, "chg_pct": -30.0, "bars": []})
    a = alerts._check_one({"symbol": "VST", "sector": "发电", "note": ""}, held=set())
    assert a is not None and a["sector"] == "发电"
    assert a["tier"] in ("低位", "深度低位") and a["chg_pct"] == -30.0 and a["held"] is False


def _crash(monkeypatch, df, bars):
    now = 2_000_000_000
    monkeypatch.setattr(alerts.time, "time", lambda: now)
    monkeypatch.setattr(data, "get_daily", lambda t, period="2y": df)
    monkeypatch.setattr(data, "get_intraday", lambda t: {"last": 70.0, "prev_close": 100.0, "chg_pct": -30.0,
                                                         "bars": [(now + dt, c) for dt, c in bars]})


def test_already_pushed_today_is_not_repeated(monkeypatch):
    _crash(monkeypatch, _df(), [(-3700, 99.0), (-100, 70.0)])
    a = alerts._check_one({"symbol": "VST"}, held=set(), sent={})
    assert a is not None
    assert alerts._check_one({"symbol": "VST"}, held=set(), sent={"VST": a["tier"]}) is None    # 这一档今天推过了
    assert alerts._check_one({"symbol": "VST"}, held=set(), sent={"VST": "深度低位"}) is None


def test_tier_upgrade_is_pushed_again(monkeypatch):
    _crash(monkeypatch, _df(), [(-3700, 99.0), (-100, 70.0)])
    monkeypatch.setattr(alerts, "_tier", lambda v: "深度低位" if v >= 55 else None)
    monkeypatch.setattr(alerts, "_live_dip_estimate", lambda *a, **k: 75)
    monkeypatch.setattr(alerts, "dip_score", lambda *a, **k: {"score": 10})
    assert alerts._check_one({"symbol": "VST"}, held=set(), sent={"VST": "低位"})["tier"] == "深度低位"


def test_earlier_dip_that_was_never_pushed_still_alerts(monkeypatch):
    """回归：上一小时分钟线已经跌到过这个价，但当时没推，这次必须推（2026-11-04 FIS、IREN 就这样全天没提醒）。"""
    _crash(monkeypatch, _df(), [(-7400, 70.0), (-3700, 72.0), (-100, 70.0)])
    assert alerts._check_one({"symbol": "FIS"}, held=set(), sent={}) is not None


def test_same_tier_at_yesterdays_close_is_not_new(monkeypatch):
    _crash(monkeypatch, _df(), [(-3700, 99.0), (-100, 70.0)])
    monkeypatch.setattr(alerts, "_tier", lambda v: "低位")
    monkeypatch.setattr(alerts, "_live_dip_estimate", lambda *a, **k: 60)
    monkeypatch.setattr(alerts, "dip_score", lambda *a, **k: {"score": 60})
    assert alerts._check_one({"symbol": "VST"}, held=set(), sent={}) is None


def test_todays_bar_is_cut_after_close(monkeypatch):
    """回归：美东 16:20 之后日线带上今天，"昨收"会变成今天的收盘，今天被算两遍。"""
    df = _df(end="2026-11-04")
    today = pd.Timestamp("2026-11-04 15:30").to_pydatetime()
    monkeypatch.setattr(data, "_now_ct", lambda: today)
    seen = []
    def fake(d, last, sup, tol, hi=None, lo=None):
        seen.append(d.index[-1])
        return 0.0
    monkeypatch.setattr(alerts, "_live_dip_estimate", fake)
    monkeypatch.setattr(data, "get_daily", lambda t, period="2y": df)
    monkeypatch.setattr(data, "get_intraday", lambda t: {"last": 100.0, "prev_close": 100.0, "chg_pct": 0.0, "bars": []})
    assert alerts._check_one({"symbol": "KO"}, held=set()) is None
    assert seen == [pd.Timestamp("2026-11-03")]


def test_synthetic_bar_uses_todays_high_low(monkeypatch):
    """回归：合成K线的高低点曾经取昨天的，ATR 算错，估分能差 10 分、跨过 55 线（CIEN 11/02 估 53，收盘 60）。"""
    df = _df()
    seen = {}
    def fake(d, sup, tol):
        seen.update(high=float(d["High"].iloc[-1]), low=float(d["Low"].iloc[-1]), close=float(d["Close"].iloc[-1]))
        return {"score": 1}
    monkeypatch.setattr(alerts, "dip_score", fake)
    alerts._live_dip_estimate(df, 90.0, [], 0, 95.0, 88.0)
    assert seen == {"high": 95.0, "low": 88.0, "close": 90.0}
    alerts._live_dip_estimate(df, 90.0, [], 0)                  # 取不到今天的高低点：用现价，不用昨天的
    assert seen == {"high": 90.0, "low": 90.0, "close": 90.0}


def test_rising_price_is_not_a_new_entry(monkeypatch):
    """"贴近强支撑"的加分会让价格上涨时分数反而变高；涨上去的不算"跌进低位"。"""
    df = _df()
    now = 2_000_000_000
    monkeypatch.setattr(alerts.time, "time", lambda: now)
    monkeypatch.setattr(data, "get_daily", lambda t, period="2y": df)
    monkeypatch.setattr(data, "get_intraday", lambda t: {"last": 70.0, "prev_close": 100.0, "chg_pct": -30.0,
                                                         "bars": [(now - 3700, 69.0), (now - 100, 70.0)]})
    monkeypatch.setattr(alerts, "_tier", lambda v: "低位" if v == 99 else None)     # 一小时前不在低位，现在在
    monkeypatch.setattr(alerts, "_live_dip_estimate", lambda d, p, sup, tol, hi=None, lo=None: 99 if p == 70.0 else 10)
    monkeypatch.setattr(alerts, "dip_score", lambda *a, **k: {"score": 10})
    assert alerts._check_one({"symbol": "GOOG"}, held=set()) is None


def test_unpushed_low_stock_that_bounced_a_little_still_alerts(monkeypatch):
    """回归：一小时前已经在这一档只是还没推过（上次放不下或没跑成），反弹一点也要推。2026-10-30 QBTS 跌 10.9% 全天没写出名字。"""
    _crash(monkeypatch, _df(), [(-3700, 69.5), (-100, 70.0)])
    a = alerts._check_one({"symbol": "QBTS"}, held=set(), sent={})
    assert a is not None and a["tier"] in ("低位", "深度低位")
    assert alerts._check_one({"symbol": "QBTS"}, held=set(), sent={"QBTS": "深度低位"}) is None


def test_up_on_the_day_is_not_a_new_entry(monkeypatch):
    """当天还在涨的票，从高点回落也不算跌进低位（回放 10/26：FN +5.8%、CRWV +4.6% 都曾被推成新进入低位）。"""
    df = _df()
    now = 2_000_000_000
    monkeypatch.setattr(alerts.time, "time", lambda: now)
    monkeypatch.setattr(data, "get_daily", lambda t, period="2y": df)
    monkeypatch.setattr(data, "get_intraday", lambda t: {"last": 105.0, "prev_close": 100.0, "chg_pct": 5.0,
                                                         "bars": [(now - 3700, 108.0), (now - 100, 105.0)]})
    monkeypatch.setattr(alerts, "_tier", lambda v: "低位" if v == 99 else None)
    monkeypatch.setattr(alerts, "_live_dip_estimate", lambda *a, **k: 99)
    monkeypatch.setattr(alerts, "dip_score", lambda *a, **k: {"score": 10})
    assert alerts._check_one({"symbol": "FN"}, held=set()) is None


def test_quiet_stock_skips_zone_work(monkeypatch):
    df = _df()
    monkeypatch.setattr(data, "get_daily", lambda t, period="2y": df)
    monkeypatch.setattr(data, "get_intraday", lambda t: {"last": 100.0, "prev_close": 100.0, "chg_pct": 0.0, "bars": []})
    def boom(*a, **k):
        raise AssertionError("不该算支撑区")
    monkeypatch.setattr(alerts, "build_zones", boom)
    assert alerts._check_one({"symbol": "KO"}, held=set()) is None


def _no_state(monkeypatch, sent=None):
    monkeypatch.setattr(alerts, "_market_open_today", lambda: True)
    monkeypatch.setattr(alerts.alertstate, "load_sent", lambda day: {} if sent is None else sent)


def test_scan_reports_failures_instead_of_hiding_them(monkeypatch):
    _no_state(monkeypatch)
    monkeypatch.setattr(data, "get_daily", lambda t, period="2y": (_ for _ in ()).throw(ValueError("x")))
    monkeypatch.setattr("market_lab.report.load_holdings", lambda: ["AAA"])
    res = alerts.scan([{"symbol": "BBB"}])
    assert res["alerts"] == [] and res["n_ok"] == 0 and sorted(res["failed"]) == ["AAA", "BBB"]
    assert res["sent_ok"] is True and res["market_closed"] is False


def test_scan_passes_sent_and_flags_unreadable_state(monkeypatch):
    _crash(monkeypatch, _df(), [(-3700, 99.0), (-100, 70.0)])
    monkeypatch.setattr(alerts, "_market_open_today", lambda: True)
    monkeypatch.setattr("market_lab.report.load_holdings", lambda: [])
    monkeypatch.setattr(alerts.alertstate, "load_sent", lambda day: {"VST": "深度低位"})
    assert alerts.scan([{"symbol": "VST"}])["alerts"] == []
    # 读不到记录：宁可重复也不漏，并且标出来
    monkeypatch.setattr(alerts.alertstate, "load_sent", lambda day: None)
    res = alerts.scan([{"symbol": "VST"}])
    assert [a["ticker"] for a in res["alerts"]] == ["VST"] and res["sent_ok"] is False


def test_market_closed_day_is_skipped(monkeypatch):
    now = pd.Timestamp("2026-11-26 11:00", tz="America/Chicago").to_pydatetime()
    monkeypatch.setattr(data, "_now_ct", lambda: now)
    wed = int(pd.Timestamp("2026-11-25 14:55", tz="America/Chicago").timestamp())
    monkeypatch.setattr(data, "get_intraday", lambda t: {"last": 1.0, "bars": [(wed, 1.0)]})
    res = alerts.scan([{"symbol": "VST"}])
    assert res["market_closed"] is True and res["alerts"] == [] and res["failed"] == []
    today = int(pd.Timestamp("2026-11-26 10:55", tz="America/Chicago").timestamp())
    monkeypatch.setattr(data, "get_intraday", lambda t: {"last": 1.0, "bars": [(today, 1.0)]})
    assert alerts._market_open_today() is True
    monkeypatch.setattr(data, "get_intraday", lambda t: {})         # 取不到不算休市：照常检查，失败会报出来
    assert alerts._market_open_today() is True


def _alerts(n, sector="存储", ticker="T"):
    return [{"ticker": f"{ticker}{i}", "held": i == 0, "sector": sector, "tier": "低位", "dip_est": 60.0 - i % 5,
             "chg_pct": -5.25, "last": 12.5} for i in range(n)]


def test_push_text_format():
    assert alerts.push_text([]) == ("", [])
    text, shown = alerts.push_text(_alerts(40))
    lines = text.split("\n")
    assert lines[0].startswith("📉今天新进入低位") and lines[1] == "T0★[存储] 低位60 -5.2% 现价12.5"
    assert lines[5].startswith("另有 T4[存储]") and lines[5].endswith("只") and len(text) <= 200
    # 只有写出名字的票才算推过；+N只 下一小时接着推
    assert shown[:5] == ["T0", "T1", "T2", "T3", "T4"] and all(t in text for t in shown)
    assert lines[5].endswith(f"+{40 - len(shown)}只")


def test_push_text_never_exceeds_budget():
    long_row = {"ticker": "BRK-B", "held": True, "sector": "计算芯片", "tier": "深度低位", "dip_est": 100.0,
                "chg_pct": -29.75, "last": 1739.88}
    for n in (1, 2, 3, 4, 5, 6, 8, 12, 40, 400):
        for warn in ((0, 231, True), (30, 231, True), (30, 231, False), (0, 231, False)):
            text, shown = alerts.push_text([dict(long_row) for _ in range(n)], *warn)
            assert len(text) <= alerts.PUSH_MAX, (n, warn, len(text))
            assert shown
            assert (n == len(shown)) == ("只" not in text.split("\n")[-1])


def test_mass_failure_is_pushed_even_without_alerts():
    """回归：Yahoo 全部失败时输出是空的，模型回复"无新进入低位"，用户分不清是没票还是没查成。"""
    text, shown = alerts.push_text([], 231, 231)
    assert "231/231" in text and "⚠" in text and shown == []
    assert alerts.push_text([], 20, 231) == ("", [])            # 个别失败只写 stderr
    text, _ = alerts.push_text(_alerts(3), 21, 231)
    assert text.startswith("⚠盘中检查21/231") and "T0" in text


def test_state_warning_is_shown_only_with_alerts():
    assert alerts.push_text([], 0, 231, sent_ok=False) == ("", [])
    assert alerts.push_text(_alerts(1), 0, 231, sent_ok=False)[0].startswith("⚠读不到")


def test_polygon_free_tier_is_not_used(monkeypatch):
    class R:
        status_code = 403
    monkeypatch.setenv("POLYGON_API_KEY", "x")
    monkeypatch.setattr(data, "_poly_state", None)
    monkeypatch.setattr(data.requests, "get", lambda *a, **k: R())
    assert data.polygon_status() == "free" and data.has_polygon() is False
    monkeypatch.setattr(data, "_poly_state", None)
    monkeypatch.delenv("POLYGON_API_KEY")
    assert data.polygon_status() == "no_key"


def test_intraday_prev_close_is_yesterday(monkeypatch):
    payload = {"meta": {"regularMarketPrice": 120.0, "chartPreviousClose": 140.0, "instrumentType": "EQUITY",
                        "regularMarketDayHigh": 128.0, "regularMarketDayLow": 117.0},
               "timestamp": [1, 2, 3], "indicators": {"quote": [{"close": [121.0, None, 120.0]}]}}
    monkeypatch.setattr(data, "_yahoo_get", lambda t, p: payload)
    q = data.get_intraday("VST")
    assert round(q["chg_pct"], 2) == -14.29 and q["bars"] == [(1, 121.0), (3, 120.0)]
    assert q["day_high"] == 128.0 and q["day_low"] == 117.0


def test_instrument_type_mapping(monkeypatch):
    monkeypatch.setattr(data, "has_polygon", lambda: False)
    monkeypatch.setattr(data, "get_intraday", lambda t: {"type": "ETF"})
    assert data.get_instrument_type("SOXX") == "ETF"
    monkeypatch.setattr(data, "get_intraday", lambda t: {"type": "EQUITY"})
    assert data.get_instrument_type("NVDA") == "CS"
    monkeypatch.setattr(data, "get_intraday", lambda t: {})
    assert data.get_instrument_type("XXXX") is None


def test_daily_missing_latest_bar_counts_as_failed(monkeypatch):
    """回归：日线缺最近一根时拿旧收盘算：涨 5% 的票被推成新进入低位，真跌的票反而漏掉。和盘后报告同一口径，算取数失败。"""
    full = _df()
    _crash(monkeypatch, full.iloc[:-1], [(-100, 70.0)])
    with pytest.raises(ValueError, match="日线只到"):
        alerts._check_one({"symbol": "VST"}, held=set(), sent={}, as_of=full.index[-1])
    assert alerts._check_one({"symbol": "VST"}, held=set(), sent={}, as_of=full.index[-2]) is not None    # 不缺就照常


def _quote(monkeypatch, df, last, prev):
    monkeypatch.setattr(data, "get_daily", lambda t, period="2y": df)
    monkeypatch.setattr(data, "get_intraday", lambda t: {"last": last, "prev_close": prev, "chg_pct": (last / prev - 1) * 100, "bars": []})


def test_split_day_with_unadjusted_data_counts_as_failed(monkeypatch):
    """回归：拆股当天日线和报价没调到同一口径，持仓票被推成深度低位，还带着 -86.8%。"""
    df = _df()
    close = float(df["Close"].iloc[-1])
    for last, prev in ((close / 8, close / 8), (close / 8, close), (close * 8, close / 8)):
        _quote(monkeypatch, df, last, prev)
        with pytest.raises(ValueError, match="拆股"):
            alerts._check_one({"symbol": "SNDK"}, held=set())
    adjusted = df.copy()
    adjusted[["Open", "High", "Low", "Close"]] /= 8
    _quote(monkeypatch, adjusted, close / 8 * 0.7, close / 8)                  # 都调好了：照常
    assert alerts._check_one({"symbol": "SNDK"}, held=set()) is not None


def test_ex_dividend_prev_close_is_not_a_failure(monkeypatch):
    """除息日 Yahoo 的 chartPreviousClose 减掉了分红（EQT 54.25→54.08），不能算日线对不上。"""
    df = _df()
    close = float(df["Close"].iloc[-1])
    _quote(monkeypatch, df, close * 0.70, close * (1 - 0.0597))                # 观察池一年内最大一次分红 PGR 5.97%
    assert alerts._check_one({"symbol": "PGR"}, held=set()) is not None


def test_real_crash_is_not_mistaken_for_a_split(monkeypatch):
    df = _df()
    close = float(df["Close"].iloc[-1])
    _quote(monkeypatch, df, close * 0.546, close)                              # 两年内观察池单日最大跌幅 RGTI -45.4%
    assert alerts._check_one({"symbol": "RGTI"}, held=set()) is not None


def test_ticker_with_no_bar_today_is_not_an_alert(monkeypatch):
    """回归：休市日 SPY 取不到时照常检查，日线收盘是 float32（76.9000015），报价是 76.9，比昨收"低"，上一交易日的跌幅被推成新进入低位。"""
    _crash(monkeypatch, _df(), [(-100, 70.0)])
    assert alerts._check_one({"symbol": "IBKR"}, held=set()) is not None
    _crash(monkeypatch, _df(), [(-90_000, 70.0)])
    assert alerts._check_one({"symbol": "IBKR"}, held=set()) is None


def test_lower_tier_unnamed_an_hour_ago_is_not_hidden_by_a_higher_score_now(monkeypatch):
    """回归：一小时前估分 62（低位）没写出名字，现在 75 反而被挡；现在要是还是 62 就会推。2026-10-30 COIN 跌 10.6%，全天没写出名字。"""
    monkeypatch.setattr(alerts, "dip_score", lambda d, sup, tol: {"score": 30.0})
    now = 2_000_000_000
    monkeypatch.setattr(alerts.time, "time", lambda: now)
    monkeypatch.setattr(data, "get_daily", lambda t, period="2y": _df())
    monkeypatch.setattr(data, "get_intraday", lambda t: {"last": 91.0, "prev_close": 100.0, "chg_pct": -9.0, "bars": [(now - 3700, 85.0), (now - 100, 90.5)]})
    monkeypatch.setattr(alerts, "_live_dip_estimate", lambda d, p, sup, tol, hi=None, lo=None: 75.0 if p >= 90 else 62.0)
    assert alerts._check_one({"symbol": "COIN"}, held=set(), sent={})["tier"] == "深度低位"
    assert alerts._check_one({"symbol": "COIN"}, held=set(), sent={"COIN": "低位"}) is None       # 低位推过了，深度是涨上来才有的
    monkeypatch.setattr(alerts, "_live_dip_estimate", lambda d, p, sup, tol, hi=None, lo=None: 63.0 if p >= 90 else 43.0)
    assert alerts._check_one({"symbol": "GOOG"}, held=set(), sent={}) is None                      # 一小时前够不上：还是拦


def _et(text):
    return int(pd.Timestamp(text, tz="America/New_York").timestamp())


_DAILY = [("2026-11-17", 101.23, 102.68, 93.67, 99.65, 125916424), ("2026-11-18", 100.73, 101.65, 94.23, 97.03, 103506816),
          ("2026-11-19", 101.43, 105.85, 94.16, 94.39, 119852712), ("2026-11-20", 89.91, 90.67, 78.25, None, 127147042)]
_MINUTES = [("2026-11-18 09:30", 100.70, 101.65, 99.0, 100.0, 4e6), ("2026-11-18 15:55", 97.2, 97.3, 94.23, 97.01, 3e6),
            ("2026-11-19 09:30", 99.76, 105.85, 99.0, 104.0, 6e6), ("2026-11-19 15:55", 95.0, 95.2, 94.16, 94.37, 4e6),
            ("2026-11-19 16:00", None, None, None, None, None),                # 空行：真实返回里常有，要先去掉
            ("2026-11-20 09:00", 95.0, 95.0, 95.0, 95.0, 1e3),                   # 盘前
            ("2026-11-20 09:30", 89.0, 90.0, 86.0, 86.82, 5e6), ("2026-11-20 10:00", 86.8, 90.5, 85.0, 88.0, 4e6),
            ("2026-11-20 12:00", None, None, None, None, None),                # 真实返回里中午常有空行
            ("2026-11-20 13:00", 81.0, 82.0, 78.5, 80.0, 3e6), ("2026-11-20 15:55", 79.5, 79.6, 79.1, 79.30, 2e6),
            ("2026-11-20 17:30", 70.0, 70.0, 70.0, 70.0, 1e5)]                   # 盘后


def _yahoo_server(monkeypatch, daily=_DAILY, minutes=_MINUTES, now="2026-11-21 19:00", live=("2026-11-20 16:00", 79.24, 127147042),
                  split=None, fail_5m=False):
    """假的 Yahoo，行为照真实返回做：5 分钟线只给请求窗口里的；末尾总是多一根最新交易日的现价（量 0），不管窗口到哪天；
    窗口里没有K线时没有 timestamp；split=(生效日, 倍数) 时，窗口没覆盖到生效日就给拆股前的价格。返回记下的请求。"""
    calls = []

    def fake(ticker, params):
        calls.append(dict(params))
        if params["interval"] == "1d":
            cols = list(zip(*[r[1:] for r in daily]))
            return {"timestamp": [_et(f"{r[0]} 09:30") for r in daily],
                    "indicators": {"quote": [dict(zip(("open", "high", "low", "close", "volume"), map(list, cols)))]}}
        if fail_5m:
            raise RuntimeError("Yahoo 429")
        rows = [r for r in minutes if params["period1"] <= _et(r[0]) < params["period2"]]
        if not rows:
            return {"meta": {}, "indicators": {"quote": [{}]}}
        k = split[1] if split and params["period2"] <= int(pd.Timestamp(split[0], tz="UTC").timestamp()) else 1
        rows = [(t, *[None if x is None else x * k for x in r[:4]], r[4]) for t, *r in rows] + [(live[0], *[live[1]] * 4, 0)]
        cols = list(zip(*[r[1:] for r in rows]))
        return {"meta": {"regularMarketTime": _et(live[0]) + 1, "regularMarketPrice": live[1], "regularMarketVolume": live[2]},
                "timestamp": [_et(r[0]) for r in rows],
                "indicators": {"quote": [dict(zip(("open", "high", "low", "close", "volume"), map(list, cols)))]}}

    monkeypatch.setattr(data, "_yahoo_get", fake)
    monkeypatch.setattr(data, "_now_ct", lambda: pd.Timestamp(now, tz="America/Chicago").to_pydatetime())
    return calls


def test_null_close_is_rebuilt_from_minute_bars(monkeypatch):
    """回归：2026-11-20 SNDK 一拆八当天，Yahoo 日线的收盘价变成空值（开高低和成交量还在）。不补的话最新一根没了，
    整只票算取数失败，一周后被周度维护按"缺 5 天"剔出观察池。"""
    calls = _yahoo_server(monkeypatch)
    df = data._yahoo_direct_daily("SNDK")
    assert df.iloc[-1].tolist() == [89.91, 90.67, 78.25, 79.24, 127147042]      # 只补收盘价：最新交易日取末尾那根（官方收盘）
    assert df.index[-1] == pd.Timestamp("2026-11-20") and [c["interval"] for c in calls] == ["1d", "5m"]
    # 周一盘前和盘中也要补（这正是出问题的时候）。盘中 Yahoo 末尾那根已经是周一的价格，不能当成周五的收盘
    _yahoo_server(monkeypatch, now="2026-11-23 07:45")
    assert data._yahoo_direct_daily("SNDK").iloc[-1].tolist() == [89.91, 90.67, 78.25, 79.24, 127147042]
    _yahoo_server(monkeypatch, now="2026-11-23 14:00", live=("2026-11-23 15:00", 85.0, 5e7))
    assert data._yahoo_direct_daily("SNDK").iloc[-1].tolist() == [89.91, 90.67, 78.25, 79.30, 127147042]


def test_row_with_nothing_at_all_is_rebuilt_from_regular_session_only(monkeypatch):
    daily = _DAILY[:2] + [("2026-11-19", None, None, None, None, None), ("2026-11-20", None, None, None, None, 0)]
    _yahoo_server(monkeypatch, daily=daily)
    df = data._yahoo_direct_daily("SNDK")
    assert df.loc["2026-11-19"].tolist() == [99.76, 105.85, 94.16, 94.37, 1e7]            # 更早的日子：成交量只能用 5 分钟线加总
    assert df.loc["2026-11-20"].tolist() == [89.0, 90.5, 78.5, 79.24, 127147042]          # 最新交易日：成交量用 Yahoo 给的当日总量；盘前盘后和空行不算


def test_every_hole_is_rebuilt_from_its_own_day_with_one_request(monkeypatch):
    daily = [_DAILY[0], ("2026-11-18", 100.73, 101.65, 94.23, None, 103506816), _DAILY[2], _DAILY[3]]
    calls = _yahoo_server(monkeypatch, daily=daily)
    df = data._yahoo_direct_daily("SNDK")
    assert df["Close"].tolist() == [99.65, 97.01, 94.39, 79.24] and len(calls) == 2
    assert calls[1]["period1"] == _et("2026-11-18 00:00") and calls[1]["period2"] == _et("2026-11-22 00:00")


def test_hole_before_a_split_is_not_rebuilt_in_pre_split_prices(monkeypatch):
    """Yahoo 只在窗口覆盖到拆股日时才给复权后的 5 分钟价：窗口只取缺的那天的话，11-18 会补成 776，是日线口径的 8 倍。"""
    daily = [_DAILY[0], ("2026-11-18", 100.73, 101.65, 94.23, None, 103506816), _DAILY[2], ("2026-11-20", 89.91, 90.67, 78.25, 79.24, 127147042)]
    _yahoo_server(monkeypatch, daily=daily, split=("2026-11-20", 8))
    assert data._yahoo_direct_daily("SNDK")["Close"].tolist() == [99.65, 97.01, 94.39, 79.24]
    # 真拿到口径不对的价格：不补，照旧缺着。日线有高低点时看收盘在不在里面（差 1.3 倍也拦），没有时看是不是和前一根差一倍以上
    blank = [_DAILY[0], ("2026-11-18", None, None, None, None, None), _DAILY[2], daily[3]]
    for d, k in ((daily, 8), (daily, 1.3), (blank, 8)):
        _yahoo_server(monkeypatch, daily=d, minutes=[(t, *[None if x is None else x * k for x in r[:4]], r[4]) for t, *r in _MINUTES])
        assert data._yahoo_direct_daily("SNDK")["Close"].tolist() == [99.65, 94.39, 79.24]


def test_hole_on_a_daylight_saving_day(monkeypatch):
    daily = [("2026-10-29", 150.0, 152.0, 149.0, 151.0, 1e8), ("2026-10-30", 151.89, 153.0, 143.0, None, 1e8), ("2026-11-02", 144.0, 146.0, 133.0, 134.38, 1e8)]
    minutes = [("2026-10-30 09:30", 151.89, 153.0, 150.0, 152.0, 1e6), ("2026-10-30 15:55", 144.0, 144.5, 143.0, 143.86, 1e6),
               ("2026-10-30 16:30", 143.5, 143.5, 143.5, 143.5, 1e5)]        # 夏令时的盘后：按冬令时算会被当成 15:30
    _yahoo_server(monkeypatch, daily=daily, minutes=minutes)
    assert data._yahoo_direct_daily("SNDK").loc["2026-10-30", "Close"] == 143.86


def test_hole_stays_when_it_cannot_be_rebuilt(monkeypatch):
    cases = ({"minutes": []},                                                       # 那天没有成交：真实返回里连 timestamp 都没有
             {"fail_5m": True},                                                     # 请求失败
             {"daily": _DAILY + [("2026-11-20", 89.91, 90.67, 78.25, 79.24, 127147042)]})     # 同一天两行：不碰，留下有价格的那行
    for kw in cases:
        calls = _yahoo_server(monkeypatch, **kw)
        df = data._yahoo_direct_daily("SNDK")
        assert df.index.is_unique and df["Close"].notna().all()
        assert df.index[-1] == pd.Timestamp("2026-11-20" if "daily" in kw else "2026-11-19")
        assert len(calls) == (1 if "daily" in kw else 2)


def test_no_extra_request_when_nothing_can_or_should_be_filled(monkeypatch):
    full = _DAILY[:3] + [("2026-11-20", 89.91, 90.67, 78.25, 79.24, 127147042)]
    calls = _yahoo_server(monkeypatch, daily=full)
    assert len(data._yahoo_direct_daily("SNDK")) == 4 and len(calls) == 1
    # 收盘前今天那根没有收盘价很正常（本来就要丢），不去补；收盘后才补
    calls = _yahoo_server(monkeypatch, now="2026-11-20 11:00")
    assert data._yahoo_direct_daily("SNDK").index[-1] == pd.Timestamp("2026-11-19") and len(calls) == 1
    calls = _yahoo_server(monkeypatch, now="2026-11-20 16:30")
    assert data._yahoo_direct_daily("SNDK").index[-1] == pd.Timestamp("2026-11-20") and len(calls) == 2
    # 5 分钟线只留约 60 天：55 天内的才请求
    calls = _yahoo_server(monkeypatch, now="2027-01-14 19:00")
    assert data._yahoo_direct_daily("SNDK").index[-1] == pd.Timestamp("2026-11-20") and calls[1]["period1"] == _et("2026-11-20 00:00")
    calls = _yahoo_server(monkeypatch, now="2027-01-15 19:00")
    assert data._yahoo_direct_daily("SNDK").index[-1] == pd.Timestamp("2026-11-19") and len(calls) == 1
    # 指数和期货不补：交易时段不一样
    calls = _yahoo_server(monkeypatch)
    assert data._yahoo_direct_daily("^VIX").index[-1] == pd.Timestamp("2026-11-19") and len(calls) == 1

"""把观察池导出成 TradingView 能导入的清单文件。

用法（在 market-lab 目录下）：uv run python research/tv_export.py
写两个文件到 reports/（这个目录不进 git）：
  tradingview-watchlist.txt       带分组：每个细分板块前面有一个 ###大板块·细分 的分节
  tradingview-watchlist-flat.txt  不带分组（分节导入不成功时用这个）

格式（TradingView 帮助页）：一个 .txt，代码带交易所前缀，逗号分隔，写成一行。
导入：右侧观察列表面板点列表名，选 "Upload list…"（有的界面写 "Import list…"）。
交易所前缀取自 Yahoo 行情里的 exchangeName；写完后用 TradingView 的公开筛选接口核对每个代码是否认得。
"""
from __future__ import annotations

import sys
from pathlib import Path

import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from market_lab import data  # noqa: E402

EXCH = {"NYQ": "NYSE", "NMS": "NASDAQ", "NGM": "NASDAQ", "NCM": "NASDAQ", "ASE": "AMEX", "PCX": "AMEX", "BTS": "CBOE"}


def tv_symbol(t: str) -> str:
    meta = data._yahoo_get(t, {"range": "5d", "interval": "1d"})["meta"]
    ex = EXCH.get(meta.get("exchangeName"))
    if not ex:
        raise ValueError(f"{t}: 不认识的交易所 {meta.get('exchangeName')}")
    return f"{ex}:{t.replace('-', '.')}"


def check(symbols: list[str]) -> list[str]:
    """返回 TradingView 不认识的代码。"""
    r = requests.post("https://scanner.tradingview.com/america/scan", timeout=20,
                      json={"symbols": {"tickers": symbols}, "columns": ["name", "exchange", "type"]})
    r.raise_for_status()
    known = {row["s"] for row in r.json().get("data", [])}
    return [s for s in symbols if s not in known]


def main() -> None:
    wl = yaml.safe_load((ROOT / "watchlist.yaml").read_text(encoding="utf-8"))["tickers"]
    tax = yaml.safe_load((ROOT / "sectors.yaml").read_text(encoding="utf-8"))
    sym = dict(data.pmap(lambda x: (x["symbol"], tv_symbol(str(x["symbol"]))), wl, workers=4))
    parts, flat = [], []
    for group, v in tax.items():
        for sub in v["subs"]:
            members = [sym[x["symbol"]] for x in wl if x.get("sector") == sub]
            if members:
                parts.append(f"###{group}·{sub}")
                parts.extend(members)
                flat.extend(members)
    missing = [x["symbol"] for x in wl if sym[x["symbol"]] not in flat]
    unknown = check(flat)
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    (out / "tradingview-watchlist.txt").write_text(",".join(parts), encoding="utf-8")
    (out / "tradingview-watchlist-flat.txt").write_text(",".join(flat), encoding="utf-8")
    print(f"写了 {len(flat)} 只、{sum(p.startswith('###') for p in parts)} 个分组。"
          f"没分到组的：{missing or '没有'}；TradingView 不认识的：{unknown or '没有'}")


if __name__ == "__main__":
    main()

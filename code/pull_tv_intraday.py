"""Pull intraday bars for the US universe from TradingView's anonymous chart websocket.

Why this source: TradingView is one of the two allowed market-data sources, the anonymous
socket is flat-rate (not usage-billed), and it serves ~5-7k bars per symbol per resolution:
  60-min regular  -> 2023-01 onward     (main training set, decision 10:30 ET)
  30-min regular  -> 2025-01 onward     (decision 10:00 ET)
  60-min extended -> 2025-01 onward     (pre-market volume / range features)
  5-min regular   -> last ~65 sessions  (5-minute opening-range check + live features)
Delisted symbols are not served (survivorship limit, documented in SPEC §2).

Checkpointing: one parquet per (spec, symbol) under data/intraday/<spec>/; an existing file is
skipped, so a re-run resumes. Progress -> state/pull_progress.log; done markers -> state/PULL_<spec>_DONE.

Usage:
  python3 code/pull_tv_intraday.py --specs 60r,30r,60x,5r [--limit N] [--concurrency 6]
  python3 code/pull_tv_intraday.py --consolidate          # per-symbol files -> one parquet per spec
"""
import argparse
import asyncio
import datetime as dt
import json
import random
import re
import ssl
import string
import sys
import time
from pathlib import Path

import certifi
import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COCKPIT = ROOT.parent / "sp500-dashboard"
OHLCV = COCKPIT / "data" / "ohlcv.parquet"
SYMMAP = COCKPIT / "data" / "tv_symbol_map.json"
OUT = ROOT / "data" / "intraday"
STATE = ROOT / "state"
LOG = STATE / "pull_progress.log"

CTX = ssl.create_default_context(cafile=certifi.where())
WS = "wss://data.tradingview.com/socket.io/websocket?from=chart%2F&type=chart"
UPDATE = 0          # >0 = nightly update mode: pull this many recent bars per symbol and merge into the store
SPECS = {"60r": ("60", "regular"), "30r": ("30", "regular"), "60x": ("60", "extended"), "5r": ("5", "regular"),
         "1d": ("1D", "regular")}   # 1d = official consolidated daily OHLC, split-only (intraday bars are Cboe-venue only)

# Market / sector context instruments (always pulled, all specs).
CONTEXT = {
    "SPY": "AMEX:SPY", "QQQ": "NASDAQ:QQQ", "IWM": "AMEX:IWM", "DIA": "AMEX:DIA", "SMH": "NASDAQ:SMH",
    "XLK": "AMEX:XLK", "XLF": "AMEX:XLF", "XLE": "AMEX:XLE", "XLV": "AMEX:XLV", "XLI": "AMEX:XLI",
    "XLY": "AMEX:XLY", "XLP": "AMEX:XLP", "XLU": "AMEX:XLU", "XLB": "AMEX:XLB", "XLRE": "AMEX:XLRE",
    "XLC": "AMEX:XLC", "VIX": "CBOE:VIX",
}


def log(msg):
    line = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def universe():
    """US names that were liquid at some point since 2023 (any quarter: median $vol >= 5M, px >= 3).
    The point-in-time trading universe is applied later, per day, in the dataset builder."""
    m = json.load(open(SYMMAP))["map"]
    us = {k: v for k, v in m.items() if v.split(":")[0] in ("NASDAQ", "NYSE", "AMEX", "NYSE ARCA", "CBOE", "BATS")}
    con = duckdb.connect()
    q = f"""
      with b as (select symbol, date_trunc('quarter', date) q, median(close*volume) dv, median(close) px
                 from read_parquet('{OHLCV}') where date >= '2023-01-01' group by 1, 2)
      select symbol, max(dv) mx from b where dv >= 5e6 and px >= 3 group by 1 order by mx desc"""
    df = con.execute(q).df()
    syms = [s for s in df["symbol"] if s in us and "/" not in s]   # '/' = preferreds/units (and breaks paths)
    out = {s: us[s] for s in syms}
    out.update(CONTEXT)
    return out


def fname(sym):
    """Filesystem-safe file stem for a symbol."""
    return sym.replace("/", "_")


def _enc(f, p):
    m = json.dumps({"m": f, "p": p}, separators=(",", ":"))
    return f"~m~{len(m)}~m~{m}"


def _rid(p):
    return p + "".join(random.choices(string.ascii_lowercase + string.digits, k=12))


async def ws_pull(tv, res, session, n_bars=20000):
    import websockets
    out = {}
    async with websockets.connect(WS, ssl=CTX, origin="https://www.tradingview.com", max_size=2**25) as ws:
        cs = _rid("cs_")
        await ws.send(_enc("set_auth_token", ["unauthorized_user_token"]))
        await ws.send(_enc("chart_create_session", [cs, ""]))
        sym = json.dumps({"adjustment": "splits", "session": session, "symbol": tv})
        await ws.send(_enc("resolve_symbol", [cs, "sds_sym_1", "=" + sym]))
        await ws.send(_enc("create_series", [cs, "sds_1", "s1", "sds_sym_1", res, n_bars, ""]))
        buf = ""
        while True:
            msg = await asyncio.wait_for(ws.recv(), timeout=20)
            buf += msg if isinstance(msg, str) else msg.decode()
            for h in re.findall(r"~m~\d+~m~(~h~\d+)", buf):
                await ws.send(f"~m~{len(h)}~m~{h}")
            for mm in re.findall(r"~m~\d+~m~(\{.*?\})(?=~m~|$)", buf):
                try:
                    d = json.loads(mm)
                except Exception:
                    continue
                kind = d.get("m")
                if kind in ("timescale_update", "du"):
                    for bar in d["p"][1].get("sds_1", {}).get("s", []):
                        out[bar["v"][0]] = bar["v"]
                elif kind in ("symbol_error", "critical_error", "protocol_error"):
                    raise LookupError(f"{kind}: {str(d.get('p'))[:160]}")
                elif kind == "series_completed":
                    return out
            buf = buf[-20000:]


class Throttle:
    def __init__(self, gap):
        self.gap, self.lock, self.nxt = gap, asyncio.Lock(), 0.0

    async def wait(self):
        async with self.lock:
            now = asyncio.get_event_loop().time()
            start = max(now, self.nxt)
            self.nxt = start + self.gap
        await asyncio.sleep(max(0.0, start - now))


async def run_spec(spec, symmap, concurrency, gap, retries):
    res, session = SPECS[spec]
    d = OUT / spec
    d.mkdir(parents=True, exist_ok=True)
    if UPDATE:                                  # nightly mode: re-pull recent bars for every symbol and merge
        todo = [(s, tv) for s, tv in symmap.items() if not (d / f"{fname(s)}.missing").exists()]
    else:
        todo = [(s, tv) for s, tv in symmap.items() if not (d / f"{fname(s)}.parquet").exists()
                and not (d / f"{fname(s)}.missing").exists()]
    log(f"spec {spec}: {len(todo)} to pull ({len(symmap) - len(todo)} already done)")
    sem, thr = asyncio.Semaphore(concurrency), Throttle(gap)
    stats = {"ok": 0, "miss": 0, "bars": 0}
    t0 = time.time()

    async def worker(i, s, tv):
        async with sem:
            err = None
            for attempt in range(retries + 1):
                await thr.wait()
                try:
                    bars = await asyncio.wait_for(ws_pull(tv, res, session, n_bars=UPDATE or 20000), timeout=75)
                    if bars:
                        rows = [(s, int(v[0]), float(v[1]), float(v[2]), float(v[3]), float(v[4]),
                                 float(v[5]) if len(v) > 5 else 0.0) for v in bars.values()]
                        df = pd.DataFrame(rows, columns=["symbol", "ts", "open", "high", "low", "close", "volume"])
                        fp = d / f"{fname(s)}.parquet"
                        if UPDATE and fp.exists():   # merge: keep history, newest pull wins on overlapping bars
                            old = pd.read_parquet(fp)
                            df = pd.concat([old[~old.ts.isin(df.ts)], df], ignore_index=True)
                        df.sort_values("ts").to_parquet(fp, index=False)
                        stats["ok"] += 1
                        stats["bars"] += len(df)
                        break
                    err = "empty"
                except LookupError as e:          # symbol not served (delisted / renamed): no retry
                    err = str(e)
                    if "banned" in err:               # IP ban: stop the whole run, never mark symbols missing
                        (STATE / "PULL_BANNED").write_text(f"{dt.datetime.now().isoformat()} {err}\n")
                        log(f"IP BANNED by TradingView — aborting run: {err}")
                        import os
                        os._exit(3)
                    break
                except Exception as e:
                    err = f"{type(e).__name__}: {e}"
                    if "429" in err:                     # rate limited: back off hard, never mark as missing
                        stats["r429"] = stats.get("r429", 0) + 1
                        await asyncio.sleep(30 + 30 * attempt)
                    else:
                        await asyncio.sleep(2 + 3 * attempt)
            if not (d / f"{fname(s)}.parquet").exists():
                if err and "429" in err:
                    stats["deferred"] = stats.get("deferred", 0) + 1     # retried on the next run
                else:
                    (d / f"{fname(s)}.missing").write_text(f"{tv}\t{err}\n")
                    stats["miss"] += 1
            if (i + 1) % 100 == 0:
                rate = (i + 1) / max(1e-9, time.time() - t0)
                log(f"spec {spec}: {i + 1}/{len(todo)} ok={stats['ok']} miss={stats['miss']} bars={stats['bars']:,} {rate:.2f}/s")

    await asyncio.gather(*(worker(i, s, tv) for i, (s, tv) in enumerate(todo)))
    log(f"spec {spec}: DONE ok={stats['ok']} miss={stats['miss']} bars={stats['bars']:,} in {time.time() - t0:.0f}s")
    (STATE / f"PULL_{spec}_DONE").write_text(f"{dt.datetime.now().isoformat()} ok={stats['ok']} miss={stats['miss']}\n")


def consolidate():
    for spec in SPECS:
        d = OUT / spec
        files = sorted(d.glob("*.parquet")) if d.exists() else []
        if not files:
            continue
        df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        out = OUT / f"bars_{spec}.parquet"
        df.to_parquet(out, index=False)
        log(f"consolidate {spec}: {len(files)} symbols, {len(df):,} bars -> {out.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", default="60r,30r,60x,5r")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--gap", type=float, default=0.15)
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--consolidate", action="store_true")
    ap.add_argument("--top", type=int, default=0)
    ap.add_argument("--update", type=int, default=0, help="nightly: pull N recent bars per symbol and merge")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--recent-universe", action="store_true")
    a = ap.parse_args()
    STATE.mkdir(parents=True, exist_ok=True)
    global UPDATE
    UPDATE = a.update
    if a.consolidate:
        consolidate()
        return
    symmap = universe()
    if a.recent_universe:                           # nightly: names in the D1h universe over the last ~30 days + context
        ds = ROOT / "data" / "d1h_dataset.parquet"
        dd = pd.read_parquet(ds, columns=["symbol", "date"])
        keep = set(dd[dd.date >= dd.date.max() - pd.Timedelta(days=30)].symbol) | set(CONTEXT)
        symmap = {k: v for k, v in symmap.items() if k in keep}
    ban = STATE / "PULL_BANNED"
    if ban.exists() and not a.force:
        # TradingView IP bans lift within hours; a sentinel that never expires stranded the feed (2026-12-04).
        age_h = (time.time() - ban.stat().st_mtime) / 3600
        if age_h < 18:
            raise SystemExit(f"PULL_BANNED present ({ban.read_text().strip()}, {age_h:.1f} h old) — cools off at 18 h, or pass --force")
        log(f"PULL_BANNED is {age_h:.1f} h old (>= 18 h cool-off) — retiring it and pulling")
        ban.replace(STATE / "PULL_BANNED.prev")
    if a.limit:
        symmap = dict(list(symmap.items())[: a.limit])
    if a.top:                                       # most liquid N stocks + all context instruments
        stocks = [k for k in symmap if k not in CONTEXT][: a.top]
        symmap = {k: symmap[k] for k in stocks + list(CONTEXT)}
    log(f"universe: {len(symmap)} symbols (incl. {len(CONTEXT)} context ETFs/indices)")
    for spec in a.specs.split(","):
        asyncio.run(run_spec(spec, symmap, a.concurrency, a.gap, a.retries))
    consolidate()
    (STATE / "PULL_ALL_DONE").write_text(dt.datetime.now().isoformat() + "\n")


if __name__ == "__main__":
    main()

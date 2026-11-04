import asyncio, sys, json, datetime as dt
sys.path.insert(0, "code")
import pandas as pd, numpy as np, duckdb
import pull_tv_intraday as pt
async def daily(tv, adj):
    import websockets, re
    out = {}
    async with websockets.connect(pt.WS, ssl=pt.CTX, origin="https://www.tradingview.com", max_size=2**25) as ws:
        cs = pt._rid("cs_")
        await ws.send(pt._enc("set_auth_token", ["unauthorized_user_token"]))
        await ws.send(pt._enc("chart_create_session", [cs, ""]))
        await ws.send(pt._enc("resolve_symbol", [cs, "s1", "=" + json.dumps({"adjustment": adj, "session": "regular", "symbol": tv})]))
        await ws.send(pt._enc("create_series", [cs, "sds_1", "s1", "s1", "1D", 1200, ""]))
        buf = ""
        while True:
            msg = await asyncio.wait_for(ws.recv(), timeout=20); buf += msg
            for h in re.findall(r"~m~\d+~m~(~h~\d+)", buf): await ws.send(f"~m~{len(h)}~m~{h}")
            for mm in re.findall(r"~m~\d+~m~(\{.*?\})(?=~m~|$)", buf):
                try: d = json.loads(mm)
                except Exception: continue
                if d.get("m") in ("timescale_update", "du"):
                    for b in d["p"][1].get("sds_1", {}).get("s", []): out[b["v"][0]] = b["v"]
                if d.get("m") == "series_completed": return out
            buf = buf[-20000:]
cases = [("GBCI","NYSE:GBCI","2024-10-04"),("MTB","NYSE:MTB","2024-02-27"),("JBHT","NASDAQ:JBHT","2025-05-16")]
m = json.load(open("../sp500-dashboard/data/tv_symbol_map.json"))["map"]
d1 = pd.read_parquet("data/d1h_dataset.parquet", columns=["symbol","date","o","o_t","c_close","c_t"])
con = duckdb.connect()
# pick 3 more small names with big open mismatch but matching close
x = d1[((d1.o/d1.o_t-1).abs()>0.01)&((d1.c_close/d1.c_t-1).abs()<1e-4)].sample(3, random_state=7)
for _, r in x.iterrows(): cases.append((r.symbol, m.get(r.symbol), str(r.date.date())))
async def main():
    for sym, tv, day in cases:
        rows = {}
        for adj in ("splits", "dividends"):
            b = await daily(tv, adj)
            for ts, v in b.items():
                if dt.datetime.utcfromtimestamp(ts).date().isoformat() == day: rows[adj] = v[1:5]
        r = d1[(d1.symbol==sym)&(d1.date==day)].iloc[0]
        print(f"{sym:6} {day}  intraday O/C {r.o:.3f}/{r.c_close:.3f} | panel O/C {r.o_t:.3f}/{r.c_t:.3f} | TV1D splits {rows.get('splits')} | TV1D div {rows.get('dividends')}")
asyncio.run(main())

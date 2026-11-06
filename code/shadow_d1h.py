"""Nightly SHADOW record for M-030 D1h (decision 10:30 ET). Runs after the US close and the cockpit close refresh
(the daily panel must hold session t for the official gap). It rebuilds the dataset with the training code path (no
train/serve skew), scores every session not yet recorded with the frozen production models, and stores the picks the
model WOULD have made at 10:30 ET together with their outcomes. A research record — not a trade signal.

  python3 code/shadow_d1h.py              # pull (gentle, merge) -> rebuild -> score -> ledger
  python3 code/shadow_d1h.py --skip-pull  # rebuild + score from the bars already on disk
Outputs: results/shadow/picks_<date>.csv, results/shadow/ledger.csv, results/shadow/latest.json, state/shadow.log
"""
import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evalkit as ek  # noqa: E402
import wf_d1 as w  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SH = ROOT / "results" / "shadow"
LOG = ROOT / "state" / "shadow.log"
GO_LIVE = pd.Timestamp("2026-11-02")      # first session after the hold-out window
K = 10


def log(m):
    line = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} {m}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def latest_panel_date():
    return duckdb.connect().execute(
        f"select max(date) from read_parquet('{w.fd.OHLCV}') where symbol in ('AAPL','MSFT','NVDA')").fetchone()[0]


def run(cmd):
    log("run: " + " ".join(cmd[1:]))
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    tail = (r.stdout + r.stderr).strip().splitlines()[-3:]
    for t in tail:
        log("  " + t[:200])
    if r.returncode != 0:
        raise SystemExit(f"step failed rc={r.returncode}: {' '.join(cmd[1:3])}")


def load_models(meta):
    import pickle
    import xgboost as xgb
    kind = meta["champion"]["kind"]
    ms = []
    for sd in (1, 2, 3):
        p = ROOT / "models" / f"D1h_champion_all_s{sd}"
        if kind == "xgb":
            b = xgb.Booster()
            b.load_model(str(p) + ".json")
            ms.append(b)
        else:
            ms.append(pickle.load(open(str(p) + ".pkl", "rb")))
    rng = xgb.Booster()
    rng.load_model(str(ROOT / "models" / "D1h_range_all.json"))
    return kind, ms, rng


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-pull", action="store_true")
    a = ap.parse_args()
    SH.mkdir(parents=True, exist_ok=True)
    if (ROOT / "state" / "SHADOW_OFF").exists():
        log("SHADOW_OFF present — kill switch engaged, nothing done")
        return
    end = pd.Timestamp(latest_panel_date()).normalize()
    log(f"daily panel latest session {end.date()}")
    if not a.skip_pull:
        run([sys.executable, "-W", "ignore", "code/pull_tv_intraday.py", "--specs", "60r", "--update", "200",
             "--concurrency", "3", "--gap", "0.5", "--recent-universe"])
    run([sys.executable, "-W", "ignore", "code/build_d1.py", "--spec", "60r", "--end", str(end.date())])
    run([sys.executable, "-W", "ignore", "code/build_flags.py", "d1h_dataset"])
    meta = json.load(open(ROOT / "models" / "D1h_production.json"))
    feats = meta["feats"]
    ledger_p = SH / "ledger.csv"
    led = pd.read_csv(ledger_p) if ledger_p.exists() else pd.DataFrame(columns=["date"])
    if len(led):
        led["date"] = pd.to_datetime(led["date"], format="mixed").dt.normalize()
    done = set(led.date) if len(led) else set()
    df = pd.read_parquet(ROOT / "data" / "d1h_dataset.parquet")
    df = df[(df.date >= GO_LIVE) & (df.qa_bad == 0)]
    new_days = sorted(d for d in df.date.unique() if pd.Timestamp(d) not in done)
    if not new_days:
        log("no new sessions to score")
        return
    kind, ms, rng = load_models(meta)
    import xgboost as xgb
    flags = pd.read_parquet(ROOT / "data" / "d1h_dataset_flags.parquet")
    rows = []
    for d in new_days:
        day = df[df.date == d].reset_index(drop=True)
        X = w.design(day, feats, kind)
        day["score"] = np.mean([w.predict(kind, m, X) for m in ms], 0)
        day["exp_range_pct"] = np.exp(rng.predict(xgb.DMatrix(day[feats].to_numpy(np.float32)))) * 100
        day = day.merge(flags, on=["symbol", "date"], how="left").fillna({"ssr": 0})
        day = day.sort_values("score")
        lo, hi = day.head(K).copy(), day.tail(K).iloc[::-1].copy()
        hi["side"], lo["side"] = "long", "short"
        picks = pd.concat([hi, lo])
        picks["net"] = np.where(picks.side == "long", picks.y_rest, -picks.y_rest) - 2 * picks.cost_bp / 1e4
        cols = ["date", "side", "symbol", "sector", "score", "p_dec", "or_l", "or_h", "lod_atr", "hod_atr",
                "exp_range_pct", "or_rvol", "gap", "e_rxn", "ssr", "y_rest", "net", "cost_bp"]
        picks[cols].to_csv(SH / f"picks_{pd.Timestamp(d).date()}.csv", index=False)
        ln = picks[picks.side == "long"].net.mean()
        sn = picks[picks.side == "short"].net.mean()
        ic = day.score.rank().corr(day.y.rank())
        rows.append(dict(date=pd.Timestamp(d).date(), ls10_net=0.5 * (ln + sn), long10_net=ln, short10_net=sn, ic=ic,
                         n_universe=len(day)))
        log(f"{pd.Timestamp(d).date()}: LS10 net {0.5*(ln+sn)*1e4:+.1f} bp, IC {ic:+.3f}, universe {len(day)}")
    new = pd.DataFrame(rows)
    new["date"] = pd.to_datetime(new["date"])
    led = pd.concat([led, new], ignore_index=True) if len(led) else new
    led = led.drop_duplicates("date", keep="last").sort_values("date")
    led.assign(date=led.date.dt.strftime("%Y-%m-%d")).to_csv(ledger_p, index=False)   # ISO dates only
    last = pd.read_csv(SH / f"picks_{rows[-1]['date']}.csv")
    hub = last.assign(net_bp=(last.net * 1e4).round(1))
    hub.insert(0, "rank", hub.groupby("side").cumcount() + 1)
    hub.to_csv(SH / "picks_latest.csv", index=False)               # Model Hub outputs panel (MODEL_CARD outputs.source)
    st = ek.book_stats(pd.Series(led.ls10_net.to_numpy(), index=pd.to_datetime(led.date)))
    out = dict(as_of=str(rows[-1]["date"]), decision="10:30 ET", kind="shadow", trained_through=meta["trained_through"],
               sessions=int(len(led)), ledger_ls10=st, mean_ic=float(led.ic.mean()),
               long=last[last.side == "long"].to_dict("records"), short=last[last.side == "short"].to_dict("records"))
    json.dump(out, open(SH / "latest.json", "w"), indent=1, default=str)
    log(f"shadow ledger: {len(led)} sessions, LS10 mean {st['mean_bp']} bp/day")


if __name__ == "__main__":
    main()

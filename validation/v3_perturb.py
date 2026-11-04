"""V3 — leakage perturbation test (black-box test OF the developer's D1h feature builder).

The developer's builder (code/build_d1.py: build) is run UNCHANGED twice on the same subset of symbols:
  (a) original Cboe 60-min bars, (b) bars in which every bar that starts at/after 10:30 ET on 25 random hold-out
  sessions is scrambled (prices x U(0.9, 1.1) per bar, volume x U(0.2, 5)).
Every model feature must be identical on the scrambled sessions; labels must change. Module globals are redirected by
monkeypatching (bars directory, output path, daily-panel symbol filter) — no developer file is edited, no bytecode is
written into code/. This is a test of their implementation, not part of the independent replication.

  python3 -B validation/v3_perturb.py   (detached; ~5 min) -> validation/out/v3_perturb.json
"""
import json
import shutil
import sys

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import vlib as V  # noqa: E402

sys.path.insert(0, str(V.ROOT / "code"))
import build_d1 as b1  # noqa: E402
import features_daily as fd  # noqa: E402

SEED = 7031
WORK = V.OUT / "perturb"


def main():
    rng = np.random.default_rng(SEED)
    D = pd.read_parquet(V.ROOT / "data" / "d1h_dataset.parquet", columns=["symbol", "date"])
    D["symbol"] = D.symbol.astype(str)
    hold_syms = np.sort(D[D.date >= "2026-01-02"].symbol.unique())
    syms = sorted(set(rng.choice(hold_syms, 150, replace=False)) | set(b1.CTX))
    hold_days = np.sort(D[(D.date >= "2026-01-02") & (D.date <= "2026-10-30")].date.unique())
    scr_days = pd.DatetimeIndex(np.sort(rng.choice(hold_days, 25, replace=False)))
    t_from = int(pd.Timestamp("2025-06-01").timestamp())
    for tag in ("orig", "pert"):
        (WORK / tag / "60r").mkdir(parents=True, exist_ok=True)
    n_scr = 0
    for s in syms:
        f = V.ROOT / "data" / "intraday" / "60r" / f"{s}.parquet"
        if not f.exists():
            continue
        b = pd.read_parquet(f)
        b = b[b.ts >= t_from].reset_index(drop=True)
        b.to_parquet(WORK / "orig" / "60r" / f"{s}.parquet", index=False)
        et = pd.to_datetime(b.ts, unit="s", utc=True).dt.tz_convert("America/New_York")
        m = (et.dt.tz_localize(None).dt.normalize().isin(scr_days) & ((et.dt.hour * 60 + et.dt.minute) >= 630)).to_numpy()
        k = int(m.sum())
        n_scr += k
        if k:
            fac = rng.uniform(0.9, 1.1, size=(k, 4))
            for j, c in enumerate(("open", "high", "low", "close")):
                b.loc[m, c] = b.loc[m, c].to_numpy() * fac[:, j]
            b.loc[m, "volume"] = b.loc[m, "volume"].to_numpy() * rng.uniform(0.2, 5.0, size=k)
        b.to_parquet(WORK / "pert" / "60r" / f"{s}.parquet", index=False)
    V.log(f"{len(syms)} symbols, {len(scr_days)} scrambled sessions, {n_scr:,} bars scrambled")

    orig_loader = fd.load_us_daily
    keep = set(syms)

    def load_subset(start="2015-06-01", end=None):
        x = orig_loader(start=start, end=end)
        return x[x.symbol.isin(keep)].reset_index(drop=True)

    fd.load_us_daily = load_subset
    for tag in ("orig", "pert"):
        b1.BARS = WORK / tag
        b1.SPECS["60r"]["out"] = str(WORK / f"d1h_{tag}.parquet")
        b1.build("60r", "2026-10-30", False)
    A = pd.read_parquet(WORK / "d1h_orig.parquet")
    B = pd.read_parquet(WORK / "d1h_pert.parquet")
    feats = json.load(open(V.ROOT / "results" / "D1h_dev.json"))["feats"]
    key = ["symbol", "date"]
    A, B = A.set_index(key).sort_index(), B.set_index(key).sort_index()
    on_scr = A.index.get_level_values("date").isin(scr_days)
    a_s = A[on_scr]
    b_s = B.reindex(a_s.index)
    rows_lost = int(b_s.isna().all(axis=1).sum())
    changed = {}
    for c in A.columns:
        if A[c].dtype.kind not in "fiu":
            continue
        x, y = a_s[c].to_numpy(np.float64), b_s[c].to_numpy(np.float64)
        same = (x == y) | (np.isnan(x) & np.isnan(y))
        if (~same).any():
            changed[c] = int((~same).sum())
    feat_changed = {c: n for c, n in changed.items() if c in feats}
    out = dict(symbols=len(syms), scrambled_sessions=[str(d.date()) for d in scr_days], bars_scrambled=n_scr,
               rows_on_scrambled_sessions=int(on_scr.sum()), rows_lost_in_perturbed_build=rows_lost,
               model_features_checked=len(feats), model_features_changed=feat_changed,
               non_feature_columns_changed=dict(sorted({c: n for c, n in changed.items() if c not in feats}.items())),
               rowset_equal=bool(A.index.equals(B.index)),
               verdict="PASS" if not feat_changed else "FAIL")
    V.dump(out, "v3_perturb.json")
    print(json.dumps(out, indent=1))
    shutil.rmtree(WORK / "orig")
    shutil.rmtree(WORK / "pert")


if __name__ == "__main__":
    main()

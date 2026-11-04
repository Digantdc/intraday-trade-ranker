import sys, time; sys.path.insert(0, "code")
import numpy as np, wf_d1 as w, evalkit as ek
df, feats = w.load("D1h"); dev, fl = w.folds(df, "D1h")
name, trd, ted = fl[-1]
y = ek.rank_gauss_by_date(dev.y.to_numpy(), dev.date.to_numpy())
tr = dev.date.isin(trd).to_numpy(); te = dev.date.isin(ted).to_numpy()
print("folds", [f[0] for f in fl], "feats", len(feats), "train rows (last fold)", tr.sum())
for kind, p in [("ridge", dict(alpha=10)), ("xgb", dict(max_depth=5, eta=0.1, min_child_weight=200)), ("hgb", dict(max_depth=3)), ("mlp", dict(alpha=1e-4))]:
    t = time.time(); X = w.design(dev, feats, kind); td = time.time() - t
    t = time.time(); pr = w.fit_predict(kind, p, X[tr], y[tr], X[te]); tf = time.time() - t
    ic = ek.daily_ic(pr, dev.y.to_numpy()[te], dev.date.to_numpy()[te])
    print(f"{kind}: design {td:.0f}s X{X.shape} fit {tf:.0f}s IC {ic.mean():+.4f}")

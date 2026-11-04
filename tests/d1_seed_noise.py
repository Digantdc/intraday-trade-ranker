"""Seed-noise floor for the D1 (10:00 ET) knock-out study: same champion, all features, seed 2 vs seed 1, same folds."""
import json, sys
sys.path.insert(0, "code")
import numpy as np
import wf_d1 as w, evalkit as ek
w.THREADS = 3
df, feats = w.load("D1"); dev, fl = w.folds(df, "D1")
champ = json.load(open("results/D1_dev.json"))["champion"]
y = ek.rank_gauss_by_date(dev.y.to_numpy(), dev.date.to_numpy())
X = w.design(dev, feats, champ["kind"])
out = {}
for sd in (1, 2, 3):
    ics = []
    for name, trd, ted in fl[::3]:
        tr = dev.date.isin(trd).to_numpy(); te = dev.date.isin(ted).to_numpy()
        m = w.fit_model(champ["kind"], champ["params"], X[tr], y[tr], seed=sd)
        ics.append(ek.daily_ic(w.predict(champ["kind"], m, X[te]), dev.y.to_numpy()[te], dev.date.to_numpy()[te]).mean())
    out[sd] = float(np.mean(ics))
spread = max(out.values()) - min(out.values())
json.dump({"ic_by_seed": out, "seed_spread": spread}, open("results/D1_seed_noise.json", "w"), indent=1)
print(out, "spread", round(spread, 4))

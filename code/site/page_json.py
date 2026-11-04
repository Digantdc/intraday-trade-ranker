#!/usr/bin/env python3
"""page_json.py — check and publish the M-030 page feed (web/data/intraday_model.json on the Trading Cockpit).

    python3 code/site/page_json.py check   <file.json>            # contract check: exit 1 on any error
    python3 code/site/page_json.py publish <file.json> [--allow-mock] [--dry-run]

`publish` is the whole "pipeline side" of the page: it checks the file against the contract
(docs/PAGE_CONTRACT.md) and copies it ATOMICALLY (temp file + os.replace) to
<dashboard>/web/data/intraday_model.json, where web/intraday.js reads it. The dashboard folder is
$DASHBOARD_ROOT, else the `sp500-dashboard` folder beside this repo. A file with `"mock": true` is
refused unless --allow-mock is given, so sample data can never replace real results by accident.
Nothing here deploys: build_public.sh copies web/data/*.json into the public build and content-hashes
it (pipeline/stamp_public.py) on the next publish.

Stdlib only. Errors break the page (missing keys, wrong types, misaligned series); warnings are
shape choices the page tolerates (an unknown status word, an empty list).
"""
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
FEED_NAME = "intraday_model.json"
SCHEMA = 1

STATUSES = ("FIT", "FIT WITH CONDITIONS", "NOT FIT · SHADOW", "IN DEVELOPMENT")
VERDICTS = ("Helps", "Weak", "No edge", "Not measurable")
EARN = (None, "reaction", "tonight")
TOP_KEYS = ("model_id", "name", "mock", "as_of", "status", "verdict", "verdict_points", "decision", "next_update",
            "shortlist", "feature_verdicts", "backtest", "methods", "gates", "range_model", "research", "links")
ROW_KEYS = ("rank", "sym", "name", "sector", "score", "px", "stop", "stop_atr", "exp_range_pct", "or_rvol",
            "gap_pct", "earn")
FEATURE_KEYS = ("family", "owner_asked", "lit", "ic", "ic_t", "ko_dic", "verdict", "note")
BOOK_KEYS = ("id", "mean_bp", "t", "sharpe", "hit", "months_pos", "n_days")
YEAR_KEYS = ("label", "kind", "scope", "mean_bp", "t", "n_days")
METHOD_KEYS = ("name", "ic", "t", "chosen")
GATE_KEYS = ("id", "label", "value", "threshold", "pass")
RESEARCH_KEYS = ("claim", "source", "url")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
HHMM_RE = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")
ISO_DT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2})?(\.\d+)?(Z|[+-]\d{2}:\d{2})$")


def is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def is_num_or_null(v):
    return v is None or is_num(v)


def is_str(v):
    return isinstance(v, str) and v.strip() != ""


class Report:
    def __init__(self):
        self.errors, self.warnings = [], []

    def err(self, path, msg):
        self.errors.append(f"{path}: {msg}")

    def warn(self, path, msg):
        self.warnings.append(f"{path}: {msg}")


def _keys(rep, obj, keys, path):
    if not isinstance(obj, dict):
        rep.err(path, "must be an object")
        return False
    for k in keys:
        if k not in obj:
            rep.err(f"{path}.{k}", "missing")
    return True


def _rows(rep, rows, path, side):
    if not isinstance(rows, list):
        rep.err(path, "must be a list")
        return
    if len(rows) > 50:
        rep.err(path, f"{len(rows)} rows — the page lists at most 50")
    ranks = []
    for i, r in enumerate(rows):
        p = f"{path}[{i}]"
        if not _keys(rep, r, ROW_KEYS, p):
            continue
        if not (isinstance(r["rank"], int) and not isinstance(r["rank"], bool) and r["rank"] >= 1):
            rep.err(f"{p}.rank", "must be an integer ≥ 1")
        else:
            ranks.append(r["rank"])
        if not is_str(r["sym"]):
            rep.err(f"{p}.sym", "must be a non-empty string (the cockpit symbol, e.g. NVDA)")
        for k in ("name", "sector"):
            if r[k] is not None and not isinstance(r[k], str):
                rep.err(f"{p}.{k}", "must be a string or null")
        if not is_num(r["score"]):
            rep.err(f"{p}.score", "must be a number")
        if not (is_num(r["px"]) and r["px"] > 0):
            rep.err(f"{p}.px", "must be a positive number (USD at the decision time)")
        for k in ("stop", "stop_atr", "exp_range_pct", "or_rvol", "gap_pct"):
            if not is_num_or_null(r[k]):
                rep.err(f"{p}.{k}", "must be a number or null")
        if is_num(r["px"]) and is_num(r["stop"]):
            if side == "long" and r["stop"] > r["px"]:
                rep.warn(f"{p}.stop", "a long's stop (low of day) sits above the decision price")
            if side == "short" and r["stop"] < r["px"]:
                rep.warn(f"{p}.stop", "a short's stop (high of day) sits below the decision price")
        if r["earn"] not in EARN:
            rep.err(f"{p}.earn", f"must be one of {EARN}")
    if ranks and ranks != sorted(ranks):
        rep.warn(path, "rows are not in rank order (the page sorts them, the file should too)")
    if len(set(ranks)) != len(ranks):
        rep.err(path, "duplicate ranks")


def check(d):
    """-> Report for one decoded feed."""
    rep = Report()
    if not _keys(rep, d, TOP_KEYS, "$"):
        return rep
    if d.get("schema", SCHEMA) != SCHEMA:
        rep.err("$.schema", f"is {d.get('schema')!r}; this checker knows schema {SCHEMA}")
    if d["model_id"] != "M-030":
        rep.err("$.model_id", "must be 'M-030'")
    if not is_str(d["name"]):
        rep.err("$.name", "must be a non-empty string")
    if not isinstance(d["mock"], bool):
        rep.err("$.mock", "must be true or false")
    if not (isinstance(d["as_of"], str) and DATE_RE.match(d["as_of"])):
        rep.err("$.as_of", "must be YYYY-MM-DD")
    if not is_str(d["status"]):
        rep.err("$.status", "must be a non-empty string")
    elif d["status"] not in STATUSES:
        rep.warn("$.status", f"{d['status']!r} is not one of {STATUSES}; the page shows it with a grey chip")
    if not is_str(d["verdict"]):
        rep.err("$.verdict", "must be a non-empty string")
    elif len(d["verdict"]) > 240:
        rep.warn("$.verdict", f"{len(d['verdict'])} chars — keep the one-line verdict ≤ 240")
    vp = d["verdict_points"]
    if not (isinstance(vp, list) and all(is_str(x) for x in vp)):
        rep.err("$.verdict_points", "must be a list of strings")
    elif len(vp) > 5:
        rep.warn("$.verdict_points", "more than 5 points — the strip shows 5")

    dec = d["decision"]
    if _keys(rep, dec, ("et", "sgt", "bars"), "$.decision"):
        for k in ("et", "sgt"):
            if not (isinstance(dec[k], str) and HHMM_RE.match(dec[k])):
                rep.err(f"$.decision.{k}", "must be HH:MM (24-hour)")
        if not is_str(dec["bars"]):
            rep.err("$.decision.bars", "must be a non-empty string")
    nu = d["next_update"]
    if nu is not None and not (isinstance(nu, str) and ISO_DT_RE.match(nu)):
        rep.err("$.next_update", "must be an ISO 8601 date-time with an offset (2026-11-03T10:30:00-05:00) or null")

    sl = d["shortlist"]
    if _keys(rep, sl, ("session", "decision", "kind", "long", "short"), "$.shortlist"):
        if not (isinstance(sl["session"], str) and DATE_RE.match(sl["session"])):
            rep.err("$.shortlist.session", "must be YYYY-MM-DD")
        if sl["kind"] not in ("shadow", "live"):
            rep.err("$.shortlist.kind", "must be 'shadow' or 'live'")
        if sl["kind"] == "live" and d["status"] != "FIT":
            rep.err("$.shortlist.kind", "'live' needs status 'FIT' — every other status publishes a shadow list")
        _rows(rep, sl["long"], "$.shortlist.long", "long")
        _rows(rep, sl["short"], "$.shortlist.short", "short")
        if isinstance(sl["long"], list) and isinstance(sl["short"], list) and not sl["long"] and not sl["short"]:
            rep.warn("$.shortlist", "both lists are empty — the page says 'no list yet'")

    fv = d["feature_verdicts"]
    if not isinstance(fv, list):
        rep.err("$.feature_verdicts", "must be a list")
    else:
        seen_platform = False
        for i, r in enumerate(fv):
            p = f"$.feature_verdicts[{i}]"
            if not _keys(rep, r, FEATURE_KEYS, p):
                continue
            if not is_str(r["family"]):
                rep.err(f"{p}.family", "must be a non-empty string")
            if not isinstance(r["owner_asked"], bool):
                rep.err(f"{p}.owner_asked", "must be true or false")
            elif r["owner_asked"] and seen_platform:
                rep.warn(f"{p}.owner_asked", "the owner's six come first — this one follows a platform family")
            elif not r["owner_asked"]:
                seen_platform = True
            for k in ("ic", "ic_t", "ko_dic"):
                if not is_num_or_null(r[k]):
                    rep.err(f"{p}.{k}", "must be a number or null")
            if r["verdict"] not in VERDICTS:
                rep.err(f"{p}.verdict", f"must be one of {VERDICTS}")
            for k in ("lit", "note"):
                if not isinstance(r[k], str):
                    rep.err(f"{p}.{k}", "must be a string ('' when there is nothing to say)")

    bt = d["backtest"]
    if _keys(rep, bt, ("period", "books", "equity", "by_year"), "$.backtest"):
        if not is_str(bt["period"]):
            rep.err("$.backtest.period", "must be a non-empty string")
        books = bt["books"]
        if not isinstance(books, list):
            rep.err("$.backtest.books", "must be a list")
        else:
            for i, b in enumerate(books):
                p = f"$.backtest.books[{i}]"
                if not _keys(rep, b, BOOK_KEYS, p):
                    continue
                if not is_str(b["id"]):
                    rep.err(f"{p}.id", "must be a non-empty string")
                for k in ("mean_bp", "t", "sharpe", "hit", "months_pos"):
                    if not is_num_or_null(b[k]):
                        rep.err(f"{p}.{k}", "must be a number or null")
                for k in ("hit", "months_pos"):
                    if is_num(b[k]) and not 0 <= b[k] <= 100:
                        rep.err(f"{p}.{k}", "is a percentage: 0–100")
                if not (isinstance(b["n_days"], int) and not isinstance(b["n_days"], bool) and b["n_days"] >= 0):
                    rep.err(f"{p}.n_days", "must be a whole number")
                if b.get("kind") not in (None, "champion", "variant", "baseline"):
                    rep.err(f"{p}.kind", "must be champion, variant, baseline or absent")
        eq = bt["equity"]
        if _keys(rep, eq, ("dates", "series"), "$.backtest.equity"):
            dates = eq["dates"]
            if not (isinstance(dates, list) and all(isinstance(x, str) and DATE_RE.match(x) for x in dates)):
                rep.err("$.backtest.equity.dates", "must be a list of YYYY-MM-DD")
                dates = None
            elif dates != sorted(dates) or len(set(dates)) != len(dates):
                rep.err("$.backtest.equity.dates", "must be strictly ascending")
            series = eq["series"]
            if not isinstance(series, dict) or not series:
                rep.err("$.backtest.equity.series", "must be a non-empty object {name: [cumulative %]}")
            else:
                for name, pts in series.items():
                    p = f"$.backtest.equity.series[{name!r}]"
                    if not (isinstance(pts, list) and all(is_num_or_null(x) for x in pts)):
                        rep.err(p, "must be a list of numbers (null for a missing day)")
                    elif dates is not None and len(pts) != len(dates):
                        rep.err(p, f"has {len(pts)} points for {len(dates)} dates")
                champ = eq.get("champion")
                if champ is not None and champ not in series:
                    rep.err("$.backtest.equity.champion", f"{champ!r} is not a series name")
            if eq.get("unit", "cum_pct") != "cum_pct":
                rep.err("$.backtest.equity.unit", "only 'cum_pct' (cumulative sum of daily net returns, %) is drawn")
        by = bt["by_year"]
        if not isinstance(by, list):
            rep.err("$.backtest.by_year", "must be a list")
        else:
            for i, r in enumerate(by):
                p = f"$.backtest.by_year[{i}]"
                if not _keys(rep, r, YEAR_KEYS, p):
                    continue
                if r["kind"] not in ("year", "regime"):
                    rep.err(f"{p}.kind", "must be 'year' or 'regime'")
                if r["scope"] not in ("dev", "holdout"):
                    rep.err(f"{p}.scope", "must be 'dev' or 'holdout'")
                for k in ("mean_bp", "t"):
                    if not is_num_or_null(r[k]):
                        rep.err(f"{p}.{k}", "must be a number or null")

    ms = d["methods"]
    if not isinstance(ms, list):
        rep.err("$.methods", "must be a list")
    else:
        for i, r in enumerate(ms):
            p = f"$.methods[{i}]"
            if not _keys(rep, r, METHOD_KEYS, p):
                continue
            for k in ("ic", "t"):
                if not is_num_or_null(r[k]):
                    rep.err(f"{p}.{k}", "must be a number or null")
            if not isinstance(r["chosen"], bool):
                rep.err(f"{p}.chosen", "must be true or false")
        if ms and sum(1 for r in ms if isinstance(r, dict) and r.get("chosen") is True) != 1:
            rep.warn("$.methods", "exactly one method should be chosen (the champion)")

    gs = d["gates"]
    if not isinstance(gs, list):
        rep.err("$.gates", "must be a list")
    else:
        for i, r in enumerate(gs):
            p = f"$.gates[{i}]"
            if not _keys(rep, r, GATE_KEYS, p):
                continue
            if r["pass"] not in (True, False, None):
                rep.err(f"{p}.pass", "must be true, false or null (not measured yet)")
            for k in ("id", "label"):
                if not is_str(r[k]):
                    rep.err(f"{p}.{k}", "must be a non-empty string")

    rm = d["range_model"]
    if _keys(rep, rm, ("r2", "base_r2", "verdict"), "$.range_model"):
        for k in ("r2", "base_r2"):
            if not is_num_or_null(rm[k]):
                rep.err(f"$.range_model.{k}", "must be a number or null")

    rs = d["research"]
    if not isinstance(rs, list):
        rep.err("$.research", "must be a list")
    else:
        for i, r in enumerate(rs):
            p = f"$.research[{i}]"
            if not _keys(rep, r, RESEARCH_KEYS, p):
                continue
            if r["url"] is not None and not (isinstance(r["url"], str) and re.match(r"^https?://\S+$", r["url"])):
                rep.err(f"{p}.url", "must be an http(s) URL or null")

    lk = d["links"]
    if _keys(rep, lk, ("model_hub", "github"), "$.links"):
        if lk["github"] is not None and not (isinstance(lk["github"], str) and lk["github"].startswith("https://")):
            rep.err("$.links.github", "must be an https URL or null")
        if not (isinstance(lk["model_hub"], str) and lk["model_hub"].startswith("#mrm/")):
            rep.err("$.links.model_hub", "must be a hub route such as '#mrm/M-030'")
    return rep


def dashboard_root():
    env = os.environ.get("DASHBOARD_ROOT")
    return Path(env) if env else REPO.parent / "sp500-dashboard"


def atomic_write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="." + path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def load(path):
    with open(path, encoding="utf8") as f:
        return json.load(f)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) < 2 or argv[0] not in ("check", "publish"):
        print(__doc__)
        return 2
    cmd, src = argv[0], argv[1]
    try:
        d = load(src)
    except (OSError, ValueError) as e:
        print(f"page_json: cannot read {src}: {e}")
        return 1
    rep = check(d)
    for w in rep.warnings:
        print("warn  " + w)
    for e in rep.errors:
        print("ERROR " + e)
    if rep.errors:
        print(f"page_json: {len(rep.errors)} error(s) — nothing published")
        return 1
    if cmd == "check":
        print(f"page_json: OK ({len(rep.warnings)} warning(s)) — {src}")
        return 0
    if d.get("mock") is True and "--allow-mock" not in argv:
        print("page_json: refusing to publish a file with \"mock\": true (pass --allow-mock for sample data)")
        return 1
    out = dashboard_root() / "web" / "data" / FEED_NAME
    text = json.dumps(d, ensure_ascii=False, separators=(",", ":")) + "\n"
    if "--dry-run" in argv:
        print(f"page_json: would write {len(text):,} bytes to {out}")
        return 0
    atomic_write(out, text)
    print(f"page_json: published {len(text):,} bytes -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

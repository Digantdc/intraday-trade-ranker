#!/bin/bash
# M-030 SHADOW run — launchd com.digant.m030.shadow (10:30 SGT Tue-Sat = after the US Mon-Fri session and after the cockpit
# close refresh). SHADOW — NOT FIT — no orders. Gentle TradingView pull (3 sockets, abort on 429/ban) -> rebuild the
# D1h dataset with the training code -> score new sessions with the frozen production models -> refresh the page data.
# Kill switch: touch state/SHADOW_OFF   ·   remove: launchctl bootout gui/$(id -u)/com.digant.m030.shadow
set -u
P="$(cd "$(dirname "$0")/.." && pwd)"
export PATH="/Library/Frameworks/Python.framework/Versions/3.13/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
export OMP_NUM_THREADS=3 PYTHONUNBUFFERED=1
cd "$P" || exit 1
LOG="$P/state/shadow.log"
ts() { date '+%Y-%m-%d %H:%M:%S %Z'; }
echo "[$(ts)] run_shadow start (pid $$)" >> "$LOG"
python3 -W ignore -u code/shadow_d1h.py "$@" >> "$P/state/shadow_stdout.log" 2>&1
rc=$?
if [ $rc -eq 0 ] && [ -f code/site_page_data.py ]; then
  python3 -W ignore -u code/site_page_data.py >> "$LOG" 2>&1 || echo "[$(ts)] page data refresh failed (non-fatal)" >> "$LOG"
fi
echo "[$(ts)] run_shadow exit $rc" >> "$LOG"
exit $rc

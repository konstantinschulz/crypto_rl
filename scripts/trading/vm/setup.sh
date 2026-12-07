#!/usr/bin/env bash
# Set up the daily perp paper-trading step (scripts/trading/perp_paper_trade.py)
# on a small VM (tested for 1 GB RAM; Ubuntu 24.04, whose Python 3.12 matches
# the research environment).
#
# The step needs the frozen model, which lives under the git-ignored data/.
# Fit it on the research machine (perp_paper_trade.py fit), then either copy
# it to the VM's data/perp_paper/model.npz, or pack it and put the file where
# the VM can download it:
#
#   tar -czf perp_bundle.tar.gz data/perp_paper/model.npz
#
# Optionally add data/live (~65 MB) for a warm start; without it the first
# step fills the cache from Binance itself (~1 h). Then, on the VM:
#
#   sudo apt install -y python3-venv git
#   git clone https://github.com/konstantinschulz/crypto_rl.git && cd crypto_rl
#   scripts/trading/vm/setup.sh https://.../perp_bundle.tar.gz 100
#
# Arguments: the bundle's URL or local path (optional when the model is
# already in place) and the paper capital in EUR (default 100). After a
# `git pull`, run it without arguments to update the environment and the
# systemd units; the data and the paper account stay.
#
# It also retires the old spot paper trader (paper-trade.*, removed
# 2026-12-07): its timer is stopped and its units deleted. Its data in
# data/paper/ stays.
#
# Telegram (scripts/trading/notify.py): put API_KEY=<bot token> into
# ~/.config/crypto_rl/telegram.env, message the bot once, then run
# `.venv/bin/python scripts/trading/notify.py test`.
# Managing the timer, logs and status: scripts/trading/vm/README.md
set -euo pipefail

bundle=${1:-}
capital=${2:-100}
repo=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$repo"

python3 -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r requirements-paper.txt

if [[ -z "$bundle" ]]; then
    : # update: keep the data
elif [[ -f "$bundle" ]]; then
    tar -xzf "$bundle"
else
    curl -fL "$bundle" | tar -xz
fi
if [[ ! -f data/perp_paper/model.npz ]]; then
    echo "data/perp_paper/model.npz missing: copy it from the research machine" >&2
    exit 1
fi
if [[ ! -f data/perp_paper/state.json ]]; then
    .venv/bin/python scripts/trading/perp_paper_trade.py init --capital-eur "$capital"
fi

units=~/.config/systemd/user
mkdir -p "$units"
# Retire the spot paper trader
if [[ -f "$units/paper-trade.timer" ]]; then
    systemctl --user disable --now paper-trade.timer || true
    rm -f "$units"/paper-trade.{service,timer} "$units/paper-trade-failure.service"
    echo "Retired the spot paper trader (its data in data/paper/ stays)"
fi
# The units point at the research machine's checkout and conda env; rewrite
# them for this checkout and its venv
for unit in perp-paper-trade.service perp-paper-trade-failure.service \
    perp-paper-trade.timer; do
    sed -e "s|%h/dev/crypto_rl/.conda/bin/python|$repo/.venv/bin/python|g" \
        -e "s|%h/dev/crypto_rl|$repo|g" \
        "scripts/trading/systemd/$unit" >"$units/$unit"
done
# Run user units without a login session
sudo loginctl enable-linger "$USER"
systemctl --user daemon-reload
systemctl --user reset-failed 2>/dev/null || true
systemctl --user enable --now perp-paper-trade.timer
systemctl --user list-timers --all

# Running the perp paper trader on the VM

The VM (Oracle free tier, 1 GB RAM) runs one daily job: the perp paper
trader's step at 01:35 UTC, then a Telegram summary. It runs as **systemd
user units**, so every command below uses `systemctl --user` (no `sudo`).
Run them as the VM's user (`ubuntu`), from the checkout (`~/crypto_rl`).

| Unit | What it is |
| --- | --- |
| `perp-paper-trade.timer` | Starts the service daily at 01:35 UTC (± 2 min); catches up after downtime |
| `perp-paper-trade.service` | The step (`perp_paper_trade.py step`), then `notify.py daily` |
| `perp-paper-trade-failure.service` | Telegram alert with the log tail when the step fails |

The unit files live in `~/.config/systemd/user/`. They are written there by
`setup.sh` from `scripts/trading/systemd/`, with paths rewritten to this
checkout and its `.venv`. Edit the files in the repo, not the installed
copies, then rerun `setup.sh`.

## Install and update

```bash
# First install (model copied to data/perp_paper/model.npz beforehand)
scripts/trading/vm/setup.sh "" 100

# After every `git pull`: updates the venv and reinstalls the units.
# Data and the paper account stay
git pull && scripts/trading/vm/setup.sh
```

`setup.sh` also removes the retired spot trader's units (`paper-trade.*`)
if they are still installed.

## See what's scheduled

```bash
# Enabled timers, with their next and last run
systemctl --user list-timers
# Also inactive ones
systemctl --user list-timers --all

# Every installed unit file and whether it's enabled
systemctl --user list-unit-files 'perp-paper-trade*' 'paper-trade*'

# Status of one unit: active?, last result, recent log lines
systemctl --user status perp-paper-trade.timer
systemctl --user status perp-paper-trade.service

# Units that ended in a failure
systemctl --user --failed
```

A `oneshot` service shows `inactive (dead)` between runs; that is normal.
Look at the result in `status` (or the log) to see whether the last run
succeeded.

## Stop, pause and resume

```bash
# Pause: no more daily runs, survives reboots. The account stays as it is
systemctl --user disable --now perp-paper-trade.timer

# Resume (a missed run is caught up once, at the next start)
systemctl --user enable --now perp-paper-trade.timer

# Stop a step that is running right now (e.g. hung)
systemctl --user stop perp-paper-trade.service
```

`disable --now` both stops the timer and removes it from the boot-time
start. `stop` alone pauses it only until the next reboot. Disabling the
timer doesn't touch the service: a step that's running keeps running.

**All of this project's timers** (their names all contain `paper-trade`):

```bash
systemctl --user list-unit-files --no-legend '*paper-trade*.timer' \
    | awk '{print $1}' | xargs -r systemctl --user disable --now
```

**Every timer of this user**, Ubuntu's own included (snap,
ubuntu-insights, …; usually not what you want):

```bash
systemctl --user list-timers --all --plain --no-legend \
    | awk '{for (i = 1; i <= NF; i++) if ($i ~ /\.timer$/) print $i}' \
    | sort -u | xargs -r systemctl --user disable --now
```

## Run, inspect and debug

```bash
# Run the step now, as the timer would (step + Telegram), and follow it
systemctl --user start perp-paper-trade.service &
journalctl --user -u perp-paper-trade -f

# The same by hand, without systemd
.venv/bin/python scripts/trading/perp_paper_trade.py step
.venv/bin/python scripts/trading/notify.py daily --print   # show, don't send

# Logs: the last run, today, or everything
journalctl --user -u perp-paper-trade -n 50 --no-pager
journalctl --user -u perp-paper-trade --since today
journalctl --user -u perp-paper-trade-failure

# Performance since the start
.venv/bin/python scripts/trading/perp_paper_trade.py report
```

The step skips a day it has already done ("Already stepped"), so starting
it by hand after the timer ran does nothing. `step --force-rebalance`
rebalances outside the weekly schedule; it breaks the frozen rules, so use
it only to recover from a failed rebalance.

After `systemctl --user --failed` lists a unit, clear the mark with
`systemctl --user reset-failed`.

## Remove completely

```bash
systemctl --user disable --now perp-paper-trade.timer
rm ~/.config/systemd/user/perp-paper-trade*
systemctl --user daemon-reload
```

The account (`data/perp_paper/`) stays until you delete it. Copy it to the
desktop first with `scripts/trading/copy_from_vm.sh`.

## Why `--user` and linger

The units are user units, so they need no root and run under the VM user.
`setup.sh` enables *linger* (`loginctl enable-linger ubuntu`), which keeps
the user's systemd running without an SSH login. Without it, the timer
would only fire while someone is logged in. Check with
`loginctl show-user ubuntu --property=Linger`.

"""Telegram messages about paper trading: a daily summary and failure alerts.

The bot's token sits in ~/.config/crypto_rl/telegram.env as API_KEY=...
(created with @BotFather). The chat to write to is found once from the
bot's incoming messages (send the bot any message first) and saved to the
same file as CHAT_ID=..., because Telegram keeps those messages only a day.

Standard library only, so the failure alert still works when the trading
environment is broken.

Usage (the systemd units run the first two):
    python scripts/trading/notify.py daily               # after each step
    python scripts/trading/notify.py failure UNIT        # OnFailure: log tail of UNIT
    python scripts/trading/notify.py test
    python scripts/trading/notify.py daily --print       # show, don't send
"""

import argparse
import csv
import html
import json
import math
import subprocess
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

repo_root = Path(__file__).resolve().parents[2]
PERP_DIR = repo_root / "data" / "perp_paper"
CONFIG_PATH = Path.home() / ".config" / "crypto_rl" / "telegram.env"
API_URL = "https://api.telegram.org/bot{token}/{method}"
MAX_MESSAGE = 4096  # Telegram's limit, in characters


# --- Telegram --------------------------------------------------------------


def read_config() -> dict:
    """KEY=VALUE lines (comments, `export` and quotes allowed)."""
    if not CONFIG_PATH.exists():
        raise SystemExit(f"{CONFIG_PATH} missing; put API_KEY=<bot token> there")
    config = {}
    for line in CONFIG_PATH.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix("export ").split("=", 1)
        config[key.strip()] = value.strip().strip("'\"")
    if not config.get("API_KEY"):
        raise SystemExit(f"no API_KEY in {CONFIG_PATH}")
    return config


def call(token: str, method: str, **params) -> dict:
    """One Bot API call, retried on network errors and server errors."""
    url = API_URL.format(token=token, method=method)
    data = urllib.parse.urlencode(params).encode()
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, data=data, timeout=30) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code < 500 or attempt == 2:
                # The body says why (bad token, chat not found, ...)
                detail = error.read().decode(errors="replace")
                raise SystemExit(f"Telegram {method}: HTTP {error.code} {detail}")
        except urllib.error.URLError:
            if attempt == 2:
                raise
        time.sleep(10 * (attempt + 1))
    raise AssertionError("unreachable")


def chat_id(config: dict) -> str:
    """The saved chat, or the latest private chat that wrote to the bot."""
    if config.get("CHAT_ID"):
        return config["CHAT_ID"]
    updates = call(config["API_KEY"], "getUpdates")["result"]
    chats = [
        u["message"]["chat"]
        for u in updates
        if "message" in u and u["message"]["chat"]["type"] == "private"
    ]
    if not chats:
        raise SystemExit(
            "No chat found: send your bot any message in Telegram, then retry "
            "(the bot sees messages of the last 24 hours)"
        )
    found = str(chats[-1]["id"])
    with open(CONFIG_PATH, "a") as f:
        f.write(f"\nCHAT_ID={found}\n")
    print(f"Saved CHAT_ID={found} ({chats[-1].get('first_name', '')}) to {CONFIG_PATH}")
    return found


def send(text: str) -> None:
    """Send an HTML-formatted message (cut to Telegram's limit)."""
    config = read_config()
    if len(text) > MAX_MESSAGE:
        text = text[: MAX_MESSAGE - 20].rsplit("\n", 1)[0] + "\n…"
    call(
        config["API_KEY"],
        "sendMessage",
        chat_id=chat_id(config),
        text=text,
        parse_mode="HTML",
        disable_web_page_preview="true",
    )


# --- messages --------------------------------------------------------------


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def pct(value: float) -> str:
    return f"{value:+.2%}".replace("-", "−")


def coin(symbol: str) -> str:
    return symbol.removesuffix("USDT")


def table(header: list[str], rows: list[list[str]]) -> str:
    """A monospaced table: the first column left-aligned, the rest right."""
    widths = [max(len(r[k]) for r in [header, *rows]) for k in range(len(header))]
    lines = [
        "  ".join(
            cell.ljust(widths[k]) if k == 0 else cell.rjust(widths[k])
            for k, cell in enumerate(row)
        )
        for row in [header, *rows]
    ]
    return f"<pre>{html.escape(chr(10).join(lines))}</pre>"


def daily_message() -> str:
    """Status of the long-short perp paper book (perp_paper_trade.py)."""
    state = json.loads((PERP_DIR / "state.json").read_text())
    equity = read_csv(PERP_DIR / "equity.csv")
    if not equity:
        return "<b>Perp paper trading</b>\nNo step has run yet."
    last = equity[-1]
    now = datetime.fromisoformat(last["time"])
    decision = datetime.fromisoformat(last["decision_time"])
    value = float(last["equity_usd"])
    capital = float(state["capital_usd"])
    usd_per_eur = float(last["usd_per_eur"])

    lines = [
        f"<b>Perps long-short · {decision:%a %Y-%m-%d %H:%M} UTC</b>",
        (
            f"Equity <b>${value:,.2f}</b> (€{value / usd_per_eur:,.2f}; liquidation "
            f"${float(last['liquidation_usd']):,.2f})"
        ),
        (
            f"Long ${float(last['long_usd']):,.2f} ({last['n_long']}), short "
            f"${float(last['short_usd']):,.2f} ({last['n_short']})"
        ),
        "",
        (
            f"Since start ({(now - datetime.fromisoformat(state['created'])).days} d): "
            f"<b>{pct(value / capital - 1)}</b> in USD; fees ${state['fees_usd']:,.2f}, "
            f"funding paid ${state['funding_usd']:+,.2f}"
        ),
    ]
    week_ago = [
        r
        for r in equity
        if datetime.fromisoformat(r["time"]) <= now - timedelta(days=6, hours=12)
    ]
    if week_ago:
        lines.append(f"Last 7 d: {pct(value / float(week_ago[-1]['equity_usd']) - 1)}")
    ics = [float(r["rank_ic"]) for r in equity if r["rank_ic"] not in ("", "nan")]
    if ics:
        lines.append(
            f"Weekly rank IC: last {ics[-1]:+.3f}, mean {sum(ics) / len(ics):+.3f} "
            f"({len(ics)} weeks)"
        )

    trades = [t for t in read_csv(PERP_DIR / "trades.csv") if t["time"] == last["time"]]
    lines.append("")
    if trades:
        traded = sum(float(t["value_usd"]) for t in trades)
        fees = sum(float(t["fee_usd"]) for t in trades)
        slippage = sum(float(t["slippage_usd"]) for t in trades)
        lines.append(
            f"<b>Rebalanced:</b> {len(trades)} trades, ${traded:,.2f} traded, "
            f"fees ${fees:,.2f}, slippage ${slippage:,.2f}"
        )
    elif state.get("last_rebalance"):
        due = datetime.fromisoformat(state["last_rebalance"]) + timedelta(
            days=7, hours=-1
        )
        next_rebalance = decision + timedelta(
            days=max(1, math.ceil((due - decision) / timedelta(days=1)))
        )
        lines.append(f"No rebalance; next on {next_rebalance:%a %Y-%m-%d}")

    positions = [p.rsplit(":", 1) for p in last["positions"].split(";") if p]
    body = [
        [coin(s), "long" if float(w) > 0 else "short", f"{abs(float(w)):.1%}"]
        for s, w in positions
    ]
    lines.append(f"<b>Positions ({len(body)})</b>, share of equity:")
    lines.append(table(["coin", "side", "weight"], body))

    if last["stale"]:
        stale = ", ".join(coin(s) for s in last["stale"].split(";"))
        lines.append(f"\n⚠️ Stale data, excluded today: {html.escape(stale)}")
    if decision.date() < datetime.now(decision.tzinfo).date() - timedelta(days=1):
        lines.append(
            f"\n⚠️ The latest step is from {decision:%Y-%m-%d}: is the timer running?"
        )
    return "\n".join(lines)


def failure_message(unit: str) -> str:
    """The unit failed: say so, with the tail of its log."""
    try:
        log = subprocess.run(
            ["journalctl", "--user", "-u", unit, "-n", "30", "--no-pager", "-o", "cat"],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout
    except (OSError, subprocess.SubprocessError) as error:
        log = f"(no log: {error})"
    log = log.strip()[-3000:] or "(empty log)"
    return (
        f"🚨 <b>{html.escape(unit)} failed</b> "
        f"({datetime.now().astimezone():%Y-%m-%d %H:%M %Z})\n"
        f"<pre>{html.escape(log)}</pre>"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    daily = commands.add_parser("daily", help="Summary after the latest step")
    daily.add_argument("--print", action="store_true", help="Print, don't send")
    failure = commands.add_parser("failure", help="Alert that a unit failed")
    failure.add_argument("unit")
    commands.add_parser("test", help="Send a test message")
    args = parser.parse_args()

    if args.command == "daily":
        message = daily_message()
        if args.print:
            print(message)
            return
    elif args.command == "failure":
        message = failure_message(args.unit)
    else:
        message = "✅ Paper-trading notifications work."
    send(message)


if __name__ == "__main__":
    main()

"""Trade log for the options scanner. Keep it in the same folder as scanner_v10.py.

    python trade_log.py buy        log a trade you just bought (fills itself in from the scanner's latest report)
    python trade_log.py sell       log a trade you just sold
    python trade_log.py open       list what you still own
    python trade_log.py summary    weekend summary: this week and all time

Everything is kept in validation_ledger.csv, which the scanner also reads. It never places or changes an order.
"""
import csv, json, os, re, shutil, sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

LEDGER = Path("validation_ledger.csv")
FEE = 0.65                   # dollars per contract, each way
COLS = ["date_in", "ticker", "contract", "type", "paper_or_real", "price_paid", "contracts", "planned_exit", "stop", "date_out", "price_sold", "fees", "profit", "result", "why"]
FMT = "%m/%d/%Y %I:%M %p"
ET = ZoneInfo("America/New_York")


def now():
    return datetime.now(ET).replace(tzinfo=None)


def number(x):
    try:
        v = float(str(x).replace("$", "").replace(",", "").strip())
        return v if v == v else None
    except ValueError:
        return None


def date(x):
    x = re.sub(r"\s*(EST|EDT|ET)\b.*$", "", str(x or "").strip())
    for f in (FMT, "%m/%d/%Y %H:%M", "%m/%d/%y %H:%M", "%m/%d/%y %I:%M %p", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%m/%d/%Y", "%m/%d/%y", "%Y-%m-%d"):
        try:
            return datetime.strptime(x, f)
        except ValueError:
            pass
    return None


def load():
    if not LEDGER.exists():
        return list(COLS), []
    with open(LEDGER, newline="", encoding="utf-8-sig") as fh:
        r = csv.DictReader(fh)
        rows = [{k: (v or "") for k, v in row.items() if k is not None} for row in r]
        have = [c for c in (r.fieldnames or []) if c]
    return have + [c for c in COLS if c not in have], rows          # columns you already had are kept


def save(cols, rows):
    if LEDGER.exists():
        shutil.copy2(LEDGER, "validation_ledger_backup.csv")
    tmp = Path(str(LEDGER) + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, cols, restval="")
        w.writeheader()
        w.writerows(rows)
    try:
        os.replace(tmp, LEDGER)
    except PermissionError:
        raise SystemExit(f"Could not save: {LEDGER} is open in Excel. Close it and run the same command again.")


def ask(text, default="", check=None, help_=""):
    while True:
        a = input(f"{text}" + (f" [{default}]" if default != "" else "") + ": ").strip() or str(default)
        if check is None:
            return a
        v = check(a)
        if v is not None:
            return v
        print("  " + (help_ or "Please try again."))


def price(low):
    return lambda a: v if (v := number(a)) is not None and low <= v < 10000 else None


def whole(top=None):
    return lambda a: int(a) if a.isdigit() and int(a) >= 1 and (top is None or int(a) <= top) else None


def when(text):
    return ask(text, now().strftime(FMT), lambda a: d if (d := date(a)) and d <= now() + timedelta(minutes=5) else None, "Write it like 12/28/2026 10:20 AM. It cannot be in the future.")


def latest_report():
    """Contracts from the scanner's newest CSV, by their number in the report."""
    files = sorted(Path(".").glob("fast_live*tickets*.csv"), key=lambda p: p.stat().st_mtime)
    if not files:
        return None, {}
    with open(files[-1], newline="", encoding="utf-8-sig") as fh:
        return files[-1], {str(int(float(r["rank"]))): r for r in csv.DictReader(fh) if number(r.get("rank")) is not None}


def is_open(r):
    return bool(number(r.get("price_paid"))) and not r.get("result", "").strip() and not r.get("price_sold", "").strip()


def count(r):
    return int(number(r.get("contracts")) or 1)


def buy():
    f, report = latest_report()
    c = {}
    if report:
        old = (now() - datetime.fromtimestamp(f.stat().st_mtime, ET).replace(tzinfo=None)).total_seconds() / 3600
        print(f"Newest report: {f.name}" + (f"  (note: it is {old:.0f} hours old)" if old > 12 else ""))
        n = ask("Number of the contract in that report, or Enter to type it yourself", "", lambda a: a if a == "" or a in report else None, f"Use a number from 1 to {len(report)}, or just press Enter.")
        c = report.get(n, {})
    if c:
        print(f"  {c['ticker']} {c['type']} ${number(c['strike']):.2f}, expires {c['expiration']}, {c['contract_symbol']}")
        sym, occ, side = c["ticker"], c["contract_symbol"], c["type"]
    else:
        sym = ask("Ticker", "", lambda a: a.upper() if re.fullmatch(r"[A-Za-z.]{1,6}", a) else None, "For example NVDA")
        side = ask("CALL or PUT", "", lambda a: {"C": "CALL", "P": "PUT"}.get(a[:1].upper()), "Type CALL or PUT")
        occ = ask("Contract (strike and expiration, or the full symbol)", "", lambda a: a or None, "For example 200 strike, 01/15/2027")
    kind = ask("Paper or real money", "PAPER", lambda a: {"P": "PAPER", "R": "REAL"}.get(a[:1].upper()), "Type PAPER or REAL")
    paid = ask("Price you really paid per share", c.get("ask", "") if c else "", price(0.01), "For example 1.20")
    n = ask("How many contracts", 1, whole(), "A whole number, 1 or more")
    t = when("When you bought (New York time)")
    out = ask("When you plan to sell", re.sub(r"\s*EST.*$", "", c.get("exit_est", "")) if c else "", lambda a: a if a == "" or date(a) else None, "Write it like 01/06/2027 2:00 PM, or press Enter to skip")
    stop = ask("Stop price, or 0 for no stop", c.get("stop_px", 0) if c else 0, price(0), "For example 0.60")
    why = ask("Why this trade (a few words)", "")
    cols, rows = load()
    rows.append(dict(date_in=t.strftime(FMT), ticker=sym, contract=occ, type=side, paper_or_real=kind, price_paid=f"{paid:.2f}", contracts=n, planned_exit=out, stop=f"{stop:.2f}" if stop else "", why=why))
    save(cols, rows)
    print(f"\nLogged. You paid ${paid * 100 * n:,.2f} plus about ${FEE * n:.2f} in fees. That is also the most you can lose.")
    if not 600 <= t.hour * 60 + t.minute <= 690:
        print("Note: this was outside 10:00 to 11:30 AM, the only buying time ML 10 tested.")


def show_open(rows):
    mine = [r for r in rows if is_open(r)]
    if not mine:
        print("You have no open trades in the log.")
    for i, r in enumerate(mine, 1):
        d = date(r.get("planned_exit"))
        due = "" if not d else "  ** SELL DATE HAS PASSED **" if d.date() < now().date() else "  ** SELL TODAY **" if d.date() == now().date() else ""
        print(f"  {i}. {r.get('ticker')} {r.get('type')} {r.get('contract')} | {r.get('paper_or_real') or '?'} | {count(r)} at ${number(r['price_paid']):.2f} | sell by {r.get('planned_exit') or 'not set'}" + (f" | stop ${number(r['stop']):.2f}" if number(r.get("stop")) else "") + due)
    return mine


def sell():
    cols, rows = load()
    mine = show_open(rows)
    if not mine:
        return
    r = mine[ask("Which one did you sell", 1 if len(mine) == 1 else "", whole(len(mine)), f"A number from 1 to {len(mine)}") - 1]
    have = count(r)
    n = ask("How many contracts did you sell", have, whole(have), f"A number from 1 to {have}") if have > 1 else 1
    sold = ask("Price you really got per share (0 if it expired worthless)", "", price(0), "For example 1.65")
    t = when("When you sold (New York time)")
    began = date(r.get("date_in"))
    if began and t < began:
        raise SystemExit("That is before you bought it. Nothing was saved. Run the command again.")
    fees = ask("Total fees, buying and selling", f"{FEE * n * (2 if sold else 1):.2f}", price(0), "For example 1.30")
    note = ask("Anything to remember (did you follow the plan?)", "")
    if n < have:                                                     # sold a part: the rest stays open on its own line
        rest = dict(r, contracts=have - n)
        rows.insert(next(i for i, x in enumerate(rows) if x is r) + 1, rest)
    profit = (sold - number(r["price_paid"])) * 100 * n - fees
    r.update(contracts=n, date_out=t.strftime(FMT), price_sold=f"{sold:.2f}", fees=f"{fees:.2f}", profit=f"{profit:.2f}", result="WIN" if round(profit, 2) > 0 else "LOSS",
             why="; ".join(x for x in (r.get("why"), note) if x))
    save(cols, rows)
    print(f"\n{r['result']}: {'+' if profit >= 0 else '-'}${abs(profit):,.2f} after fees." + (f" {have - n} still open." if n < have else ""))


def report(name, rows):
    p = [number(r["profit"]) for r in rows]
    if not p:
        print(f"\n{name}: no closed trades")
        return
    win, loss = [x for x in p if x > 0], [x for x in p if x <= 0]
    cost = sum((number(r.get("price_paid")) or 0) * 100 * count(r) for r in rows)
    m = lambda v: f"{'+' if v >= 0 else '-'}${abs(v):,.2f}"
    print(f"\n{name}: {len(p)} closed trade{'s' * (len(p) != 1)}")
    print(f"  Total after fees   {m(sum(p))}" + (f"   ({sum(p) / cost:+.1%} of the money spent)" if cost else ""))
    print(f"  Won                {len(win)} of {len(p)} ({len(win) / len(p):.0%})")
    if win:
        print(f"  Average win        {m(sum(win) / len(win))}")
    if loss:
        print(f"  Average loss       {m(sum(loss) / len(loss))}   worst {m(min(loss))}")
    if win and loss:
        a, b = sum(win) / len(win), -sum(loss) / len(loss)
        print(f"  Win rate you need  {b / (a + b):.0%} to break even with wins and losses this size")
    timed = [d for d in (date(r.get("date_in")) for r in rows) if d and (d.hour or d.minute)]
    off = sum(not 600 <= d.hour * 60 + d.minute <= 690 for d in timed)
    late = sum(bool((x := date(r.get("planned_exit"))) and (y := date(r.get("date_out"))) and y.date() > x.date()) for r in rows)
    print(f"  Off plan           {off} bought outside 10:00-11:30 AM, {late} sold after the planned day")


def summary():
    _, rows = load()
    done = [r for r in rows if number(r.get("profit")) is not None and r.get("result", "").strip()]
    other = sum(bool(r.get("result", "").strip()) for r in rows) - len(done)
    week = now() - timedelta(days=7)
    print(f"=== TRADE SUMMARY, {now():%m/%d/%Y} ===")
    for kind in ("PAPER", "REAL"):
        mine = [r for r in done if (r.get("paper_or_real", "").strip().upper() or "PAPER") == kind]
        if mine or kind == "PAPER":
            report(f"{kind}, last 7 days", [r for r in mine if (d := date(r.get("date_out"))) and d >= week])
            report(f"{kind}, all time", mine)
            if 0 < len(mine) < 30:
                print(f"  Only {len(mine)} closed so far. Under 30, good or bad results can easily be luck.")
    if other:
        print(f"\n{other} older rows have a result but no profit, so they are not counted here.")
    try:
        t = json.loads(Path("ml_v10_result.json").read_text())
        x = t.get("final") or {}
        print(f"\nML 10's own test: {str(t.get('verdict', '?')).upper()}" + (f", rule: {t['dte']}, {t['plan']}; won {x['win']:.0%}, {x['roi']:+.1%} per trade" if x else ""))
    except (OSError, ValueError, KeyError):
        print("\nML 10's own test: no result yet (run  python ml_v10.py)")
    print("\nStill open:")
    show_open(rows)


def main():
    jobs = {"buy": buy, "sell": sell, "open": lambda: show_open(load()[1]), "summary": summary}
    a = sys.argv[1].lower().lstrip("-") if len(sys.argv) > 1 else ""
    if a not in jobs:
        print(__doc__)
        a = ask("What do you want to do: buy, sell, open or summary", "summary", lambda v: v.lower() if v.lower() in jobs else None, "Type buy, sell, open or summary")
    jobs[a]()


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Nothing was saved.")

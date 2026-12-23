"""ML 10: the most accurate version. Same data as ML 9, better forecasts.   python ml_v10.py

One self-contained file. Needs only your Alpaca keys (environment or .env in this folder).
    python ml_v10.py             train, test and save forecasts for the scanner (first run downloads a lot, then it is saved)
    python ml_v10.py --stock     stock part only (faster; enough for the daily refresh)
    python ml_v10.py --retest    repeat the weekly accuracy test now
    python ml_v10.py --download        download every day since START for every ticker, repair gaps and list the days per ticker (stop any time, it continues)
    python ml_v10.py --compare-bars    test 5-minute against 15-minute history on the same days and say which is better (changes nothing)
    python ml_v10.py --check-dates     ask every data source for a past date and show what really comes back (about a minute)
    python ml_v10.py --news-history    download past Google News headlines by date, newest first (hours; stop any time, it continues)
    python ml_v10.py --history         show how many days of your own saved scanner data you have, metric by metric
    python ml_v10.py --record    save today's live-only metrics (open interest, depth, real spreads, Greeks) for future training

PART A, stock model, 2019 to today, MAX_TICKERS tickers. New in ML 10: more volatility inputs, the real VIX, and a blend of
        three views: all inputs together, the stock on its own, and the stock versus the whole market.
PART B, contract model, 2024 to today. New in ML 10: it learns how much to trust the ML and how much to trust the option
        market's own forecast (implied volatility), and prices each option with the combination.
Tickers with under 300 trading days of history are UNTRACKED: not trained on and not forecast.
Every accuracy figure comes from later dates the model had not seen.
"""
import hashlib, html, json, math, os, pickle, random, re, sys, threading, time, warnings
import xml.etree.ElementTree as ET_XML
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ================================ SETTINGS ================================
START = "2019-01-01"         # first training date
MIN_DAYS = 300               # under this many trading days a ticker is UNTRACKED; from there on ALL its days are used
MAX_TICKERS = 300            # most-traded stocks and ETFs with options that are followed. 0 = every one Alpaca has (needs a lot of memory and time)
HISTORY_BARS = 15            # past intraday bars in minutes: 15 or 5. 5 is up to 3 times more to download. Each size is saved separately
OPTION_DAYS = "all"          # "all" = learn from option prices of every trading day; "weekly" = one day a week (5 times less to download)
budget_cap = 280.00
min_contract_price = 0.70
min_stock_price = 15.00
option_filter = "ALL"        # "ALL", "CALL" or "PUT"
min_dte = 7
max_dte = 45
USE_NEWS = True              # Alpaca (Benzinga) headlines scored with VADER, plus earnings dates found in them
USE_QUOTES = True            # stock bid/ask spread and size at midday, every day since START, for the option tickers
USE_OPTION_TRADES = True     # unusual option activity (sweeps, blocks) from past option trades: the largest download
# ================================ TEST RULES (do not tune after seeing results) ======================
WARMUP = "2018-06-01"        # extra history so 50- and 63-day signals are ready on the first training date
HORIZON = 5
HOLDS = (1, 2, 5, 10, 20)
FIRST_TEST = 500
TEST_BLOCK = 252
RETEST_DAYS = 7
MIN_SAVED_DAYS = 120         # these metrics are tested only after this many trading days
GOOGLE_DAYS = 14             # one Google News request covers this many days (Google returns at most about 100 items)
GOOGLE_WAIT = 3.0            # seconds between Google requests (Google publishes no limit, so the right speed is found by trying); it slows down further by itself when Google says "too many"
GOOGLE_PAUSES = (10, 20, 40, 60, 60, 60)      # minutes to wait after a 429 before trying again; after the last one it stops for the day
SPREAD = 0.06
FEES = 1.30
CHEAPEST = 0.20
MIN_VOLUME = 50
FIRST = "2024-02-05"         # start of Alpaca's option history
RANGES = {"7-15 days": (7, 15), "16-30 days": (16, 30), "31-45 days": (31, 45)}
PLANS = {
    "half time": (0.5, None, None),
    "half time, 50% stop": (0.5, None, 0.5),
    "half time, +50% target": (0.5, 1.5, None),
    "half time, +100% target, 50% stop": (0.5, 2.0, 0.5),
    "until day before expiration": (1.0, None, None),
}
FIRST_TRAIN_WEEKS, BLOCK_WEEKS, TOP, SEEDS = 45, 13, 0.20, 3
RATE = 0.042
ET = ZoneInfo("America/New_York")
CACHE = Path("cache")
STORE, STORE9, LOG = CACHE / "bt8", CACHE / "ml9", CACHE / "live_log"
MODEL_FILE, OOF_FILE, WANTED = CACHE / "ml_v10.pkl", CACHE / "ml_v10_past_forecasts.pkl", CACHE / "ml_v7_wanted.json"
CORE = ("SPY QQQ IWM DIA GLD SLV TLT HYG XLF XLE XLK XLV SMH SOXX SOXL TQQQ SQQQ KRE EEM FXI "
        "AAPL MSFT NVDA AMZN META GOOGL GOOG TSLA AVGO AMD INTC MU ORCL CRM ADBE NFLX QCOM TXN AMAT LRCX MRVL TSM ASML ARM SMCI "
        "PLTR COIN MSTR HOOD SOFI UBER ABNB SHOP SNOW CRWD PANW NET DDOG RBLX DKNG ROKU PYPL XYZ AFRM "
        "JPM BAC WFC C GS MS SCHW V MA AXP BRK.B KO PEP PG WMT COST TGT HD LOW NKE SBUX MCD CMG DIS "
        "PFE MRK LLY ABBV JNJ UNH BMY GILD CVS XOM CVX OXY SLB COP F GM BA CAT GE DE LMT RTX DAL UAL AAL CCL "
        "T VZ CSCO IBM BABA JD PDD NIO RIVN FCX NEM CLF X AA").split()
# tickers used for the option test
TICKERS = ("SPY QQQ IWM AAPL MSFT NVDA AMZN META GOOGL TSLA AMD INTC MU PLTR COIN MSTR HOOD SOFI UBER NFLX "
           "BAC JPM XLF GLD TLT SMH TQQQ DIS BA F PFE KO XOM CMG ORCL AVGO").split()


# ================================================================ data access
class Unavailable(RuntimeError):
    """This account or endpoint cannot supply this data."""


def load_env():
    for p in (Path(".env"), Path(globals().get("__file__", ".")).resolve().parent / ".env"):
        if p.is_file():
            for ln in p.read_text(encoding="utf-8").splitlines():
                if "=" in ln and not ln.strip().startswith("#"):
                    k, v = ln.replace("export ", "", 1).split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


class Pace:
    """Spreads requests from all threads under the per-minute limit. Alpaca's own headers correct the limit; after a 429 everyone waits for the reset."""

    def __init__(self, per_minute, at_once, reserve):
        self.limit, self.reserve, self.next, self.lock, self.slots = per_minute, reserve, 0.0, threading.Lock(), threading.Semaphore(at_once)

    def wait(self):
        with self.lock:
            at = max(time.time(), self.next)
            self.next = at + 60 / (self.limit * 0.9)                  # stay 10% under the limit
        time.sleep(max(0.0, at - time.time()))

    def learn(self, r):
        try:
            self.limit = max(10, int(r.headers.get("X-RateLimit-Limit") or self.limit))
            left, reset = int(r.headers.get("X-RateLimit-Remaining") or 99), float(r.headers.get("X-RateLimit-Reset") or 0)
        except (TypeError, ValueError, AttributeError):
            return
        if r.status_code == 429 or left <= min(self.reserve, self.limit // 10):
            pause = min(max(reset - time.time(), 5.0 if r.status_code == 429 else 0.0), 65) + 0.25 + random.random() / 4
            with self.lock:
                self.next = max(self.next, time.time() + pause)


# the same limits as the scanner: requests per minute, how many at once, and how many to keep in reserve
PACE = {"https://data.alpaca.markets": Pace(10000, 8, 250), "https://api.alpaca.markets": Pace(200, 3, 15)}


def get(path, params, base="https://data.alpaca.markets"):
    hdr = {"APCA-API-KEY-ID": os.environ.get("ALPACA_API_KEY", ""), "APCA-API-SECRET-KEY": os.environ.get("ALPACA_SECRET_KEY", "")}
    bad = busy = 0
    while bad < 7 and busy < 60:                                      # a rate limit is not a failure: wait for the reset and go on
        PACE[base].wait()
        try:
            with PACE[base].slots:
                r = requests.get(base + path, params=params, headers=hdr, timeout=60)
        except requests.RequestException:
            time.sleep(2 ** bad)
            bad += 1
            continue
        PACE[base].learn(r)
        if r.status_code == 200:
            return r.json()
        if r.status_code == 401:
            raise SystemExit("Alpaca rejected your keys (401). Set ALPACA_API_KEY and ALPACA_SECRET_KEY in this terminal, or in a .env file in this folder, then run again.")
        if r.status_code == 429:
            busy += 1
            continue
        if r.status_code not in (500, 502, 503, 504):
            raise Unavailable(f"HTTP {r.status_code} for {path}: {r.text[:160]}")
        time.sleep(2 ** bad)
        bad += 1
    raise SystemExit("Alpaca stopped answering. Run the same command again: it continues where it stopped.")


def pages(path, params):
    out, tok = {}, None
    while True:
        j = get(path, dict(params, page_token=tok) if tok else params)
        for s, b in (j.get("bars") or {}).items():
            out.setdefault(s, []).extend(b)
        tok = j.get("next_page_token")
        if not tok:
            return out


def save(obj, f):
    tmp = Path(str(f) + f".{os.getpid()}.tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(obj, fh)
    os.replace(tmp, f)


def load(f, default=None):
    try:
        with open(f, "rb") as fh:
            return pickle.load(fh)
    except (FileNotFoundError, EOFError, pickle.UnpicklingError):
        return default


def parallel(name, fn, items, workers=8):
    """Runs fn(item) for all items with a progress line. A source the account cannot use is reported once and skipped."""
    t0, out, last, bad = time.time(), {}, time.time(), None

    def safe(x):
        try:
            return fn(x)
        except Unavailable as e:
            return e
    with ThreadPoolExecutor(workers) as ex:
        for k, (x, r) in enumerate(zip(items, ex.map(safe, items)), 1):
            if isinstance(r, Unavailable):
                bad = bad or r
            elif r is not None:
                out[x] = r
            if time.time() - last > 20:
                last = time.time()
                print(f"  {name}: {k:,} of {len(items):,} ({last - t0:.0f}s)", flush=True)
    print(f"  {name}: {len(out):,} of {len(items):,} ready ({time.time() - t0:.0f}s)" + (f" | some skipped: {bad}" if bad else ""), flush=True)
    return out


# ================================================================ PART A: stock data, 2018-06 to today
def daily_panel(symbols):
    """Completed daily bars as {field: dates x tickers}. SIP = every US exchange."""
    def one(chunk):
        raw = pages("/v2/stocks/bars", {"symbols": ",".join(chunk), "timeframe": "1Day", "start": WARMUP, "limit": 10000, "feed": "sip", "adjustment": "all"})
        return [(b["t"][:10], s, b["o"], b["h"], b["l"], b["c"], b["v"], b.get("n"), b.get("vw")) for s, bars in raw.items() for b in bars]
    syms = sorted(set(symbols))
    with ThreadPoolExecutor(6) as ex:
        rows = [r for part in ex.map(one, [syms[i:i + 10] for i in range(0, len(syms), 10)]) for r in part]
    d = pd.DataFrame(rows, columns=["date", "sym", "open", "high", "low", "close", "volume", "trades", "vwap"])
    now = datetime.now(ET)
    if now.hour * 60 + now.minute < 975:
        d = d[d.date < now.strftime("%Y-%m-%d")]
    d["date"] = pd.to_datetime(d.date)
    d = d.drop_duplicates(["date", "sym"])
    return {k: d.pivot(index="date", columns="sym", values=k).astype(float).sort_index() for k in ("open", "high", "low", "close", "volume", "trades", "vwap")}


INTRA = ["o", "c", "orb_h", "orb_l", "vwap", "rv", "open_share", "last_hr", "pm_h", "pm_l", "pm_last", "pm_share", "ah_h", "ah_l", "ah_last", "px10", "vwap10", "vol10"]


def summarise_day(bars, size=15):
    """One day of 15- or 5-minute bars (4 AM to 8 PM) -> the scanner's pre-market, opening-range, VWAP and after-hours numbers."""
    pm = [b for b in bars if b[0] < "09:30"]
    rth = [b for b in bars if "09:30" <= b[0] < "16:00"]
    ah = [b for b in bars if b[0] >= "16:00"]
    if len(rth) < 120 // size or rth[0][0] != "09:30":
        return None
    orb = [b for b in rth if b[0] < "09:45"]
    nan = float("nan")
    vol = sum(b[5] for b in rth) or 1
    o, c = rth[0][1], rth[-1][4]
    steps = [math.log(rth[0][4] / o)] + [math.log(b[4] / a[4]) for a, b in zip(rth, rth[1:])]
    first = [b for b in rth if b[0] < "10:00"]
    v10 = sum(b[5] for b in first) or 1
    vw = lambda x, v: sum(b[6] * b[5] for b in x) / v
    return (o, c, max(b[2] for b in orb), min(b[3] for b in orb), vw(rth, vol), math.sqrt(sum(s * s for s in steps)), v10 / vol, math.log(c / rth[-60 // size][1]),
            max(b[2] for b in pm) if pm else nan, min(b[3] for b in pm) if pm else nan, pm[-1][4] if pm else nan, sum(b[5] for b in pm) / vol,
            max(b[2] for b in ah) if ah else nan, min(b[3] for b in ah) if ah else nan, ah[-1][4] if ah else nan,
            first[-1][4], vw(first, v10), v10)


_ET = {}


def et(ts):
    if ts not in _ET:
        x = pd.Timestamp(ts).tz_convert("America/New_York")
        _ET[ts] = (x.strftime("%Y-%m-%d"), x.strftime("%H:%M"))
    return _ET[ts]


def fetch_days(sym, start, end=None, size=15):
    """{day: summary} from intraday bars. Days without a normal opening are left out."""
    today, by, out = datetime.now(ET).strftime("%Y-%m-%d"), {}, {}
    p = {"symbols": sym, "timeframe": f"{size}Min", "start": start, "limit": 10000, "feed": "sip", "adjustment": "split"}
    for b in pages("/v2/stocks/bars", dict(p, end=end) if end else p).get(sym, []):
        d, hm = et(b["t"])
        by.setdefault(d, []).append((hm, b["o"], b["h"], b["l"], b["c"], b["v"], b.get("vw") or b["c"]))
    for d, bars in by.items():
        r = summarise_day(sorted(bars), size)
        if r and (d < today or datetime.now(ET).hour >= 16):
            out[d] = r
    return out


def intraday(job):
    """Intraday bars including pre-market and after-hours, reduced to one row per day and saved. Fetches new days, then any
    older day that has a daily bar but no intraday summary (each such day is asked for once more, not on every run)."""
    sym, traded, size = job
    name = "intra" if size == 15 else f"intra{size}"
    f, g = STORE9 / f"{name}_{sym}.pkl", STORE9 / f"{name}_{sym}.gaps.pkl"
    rows, asked = load(f, {}), load(g, set())
    before, now = bool(rows), pd.Timestamp(datetime.now(ET).strftime("%Y-%m-%d"))
    start = pd.Timestamp(max(rows) if rows else WARMUP)
    while True:                                                      # a year at a time, so 5-minute bars fit in memory and progress is kept
        end = start + timedelta(days=365)
        last = end > now
        rows.update(fetch_days(sym, f"{start:%Y-%m-%d}", None if last else f"{end:%Y-%m-%d}", size))
        save(rows, f)
        if last:
            break
        start = end - timedelta(days=6)                              # the cut-off day is fetched again in full
    if before:
        gaps = [d for d in traded if d not in rows and d not in asked]
        while gaps:
            run = [gaps.pop(0)]
            while gaps and (pd.Timestamp(gaps[0]) - pd.Timestamp(run[-1])).days <= 7:
                run.append(gaps.pop(0))
            for d, r in fetch_days(sym, run[0], (pd.Timestamp(run[-1]) + timedelta(days=2)).strftime("%Y-%m-%d"), size).items():
                rows.setdefault(d, r)
            asked |= {d for d in run if d not in rows}
            save(rows, f)
            save(asked, g)
    return rows


def intraday_frames(C, size):
    """{number: days x tickers} for every intraday number."""
    jobs = [(s, tuple(C.index[C[s].notna()].strftime("%Y-%m-%d")), size) for s in C.columns]
    raw = parallel(f"{size}-minute bars, pre-market to after-hours", intraday, jobs)
    frames, out = {j[0]: pd.DataFrame.from_dict(r, orient="index", columns=INTRA) for j, r in raw.items() if r}, {}
    for k in INTRA:
        out[k] = pd.DataFrame({s: f[k] for s, f in frames.items()}, dtype=float)
        out[k].index = pd.to_datetime(out[k].index)
        out[k] = out[k].reindex(index=C.index, columns=C.columns)
    return out


def auctions(syms):
    """Shares traded in the official opening and closing auctions, saved per ticker; later runs fetch only new days."""
    def one(sym):
        f = STORE9 / f"auction_{sym}.pkl"
        out, tok = load(f, {}), None
        p = {"symbols": sym, "start": max(out) if out else WARMUP, "limit": 10000, "feed": "sip"}
        while True:
            j = get("/v2/stocks/auctions", dict(p, page_token=tok) if tok else p)
            for x in (j.get("auctions") or {}).get(sym) or []:      # the official print is repeated by several venues: keep the largest
                a, b = (max([q.get("s", 0) for q in x.get(k) or []], default=0) for k in ("o", "c"))
                e = out.get(x["d"], (0, 0))
                out[x["d"]] = (max(e[0], a), max(e[1], b))
            tok = j.get("next_page_token")
            if not tok:
                break
        save(out, f)
        return out
    res = parallel("opening/closing auctions", one, syms)
    rows = [(d, s, *v) for s, part in res.items() for d, v in part.items()]
    return pd.DataFrame(rows, columns=["date", "sym", "a_open", "a_close"]) if rows else None


# ---------------------------------------------------------------- news and earnings
FINANCE_VADER_LEXICON = {
    "beat": 2.4, "beats": 2.4, "beating": 2.2, "blowout": 2.8, "crushed": 2.2,
    "outperform": 2.6, "outperforms": 2.6, "outperforming": 2.4, "overweight": 1.9,
    "upgrade": 2.7, "upgraded": 2.7, "upgrades": 2.5, "buy": 1.6, "strongbuy": 2.8,
    "raised": 2.1, "raises": 2.1, "raising": 1.9, "hike": 1.4, "hiked": 1.4,
    "record": 1.8, "records": 1.8, "accelerate": 2.0, "accelerating": 2.1,
    "acceleration": 2.0, "expansion": 1.8, "growing": 1.7, "growth": 1.8,
    "profitable": 2.1, "profitability": 2.0, "margin": 0.8, "accretive": 2.2,
    "buyback": 2.1, "buybacks": 2.1, "repurchase": 1.8, "dividend": 1.4,
    "backlog": 1.5, "oversubscribed": 2.3, "contract": 1.2, "awarded": 1.9,
    "partnership": 1.8, "approved": 2.3, "approval": 2.3, "clearance": 1.9,
    "breakthrough": 2.6, "catalyst": 1.6, "tailwind": 1.9, "tailwinds": 1.9,
    "upside": 2.2, "undervalued": 2.2, "discount": 1.2, "turnaround": 1.8,
    "rebound": 2.0, "rebounding": 2.0, "recovery": 1.9, "recovering": 1.9,
    "resilient": 1.8, "dominance": 2.1, "dominant": 2.0, "leader": 1.6,
    "miss": -2.5, "misses": -2.5, "missed": -2.5, "missing": -2.2,
    "underperform": -2.6, "underperforms": -2.6, "underweight": -1.9,
    "downgrade": -2.8, "downgraded": -2.8, "downgrades": -2.6, "sell": -1.6,
    "slashed": -2.7, "slash": -2.6, "cut": -1.9, "cuts": -1.9, "cutting": -1.8,
    "lowered": -2.1, "lowers": -2.1, "lowering": -2.0, "trimmed": -1.6,
    "weak": -2.1, "weakness": -2.2, "soft": -1.5, "softness": -1.6, "slowdown": -2.2,
    "slowing": -1.9, "deceleration": -2.2, "decelerating": -2.2, "contraction": -2.3,
    "dilution": -2.8, "dilutive": -2.6, "offering": -2.0, "shelf": -1.4,
    "layoffs": -2.2, "layoff": -2.2, "restructuring": -1.5, "writedown": -2.4,
    "impairment": -2.3, "restatement": -2.8, "accounting": -1.0, "fraud": -3.5,
    "probe": -2.3, "investigation": -2.4, "subpoena": -2.9, "lawsuit": -2.2,
    "litigation": -2.0, "antitrust": -2.1, "fine": -1.8, "fined": -2.0,
    "penalty": -2.0, "recall": -2.3, "recalls": -2.3, "halt": -2.2, "halted": -2.4,
    "delisting": -3.2, "delisted": -3.4, "bankruptcy": -3.6, "bankrupt": -3.6,
    "default": -3.2, "insolvency": -3.4, "insolvent": -3.4, "debt": -1.3,
    "headwind": -2.0, "headwinds": -2.0, "downside": -2.3, "overvalued": -2.2,
    "bubble": -2.3, "recession": -2.6, "stagflation": -2.4, "inflation": -1.4,
    "tariff": -1.5, "tariffs": -1.6, "sanctions": -2.1, "ban": -2.3, "banned": -2.4,
    "bull": 2.3, "bulls": 2.3, "bullish": 2.8, "calls": 1.3, "call": 0.9,
    "leaps": 1.5, "long": 1.4, "longs": 1.4, "breakout": 2.5, "breaking": 1.3,
    "surge": 2.6, "surges": 2.6, "surging": 2.5, "soar": 2.7, "soars": 2.7,
    "soaring": 2.6, "rally": 2.4, "rallies": 2.4, "rallying": 2.3, "rip": 2.3,
    "ripping": 2.5, "rips": 2.4, "skyrocket": 3.0, "skyrocketing": 3.0,
    "parabolic": 2.6, "vertical": 2.1, "ath": 2.4, "squeeze": 2.2, "squeezing": 2.3,
    "gamma": 1.2, "sweep": 1.5, "sweeps": 1.6, "accumulation": 1.9, "accumulating": 1.9,
    "reclaim": 1.8, "reclaimed": 1.9, "bounce": 1.7, "bouncing": 1.8, "support": 1.2,
    "green": 1.7, "printing": 2.4, "printed": 2.4, "prints": 2.2, "itm": 1.4,
    "bear": -2.3, "bears": -2.3, "bearish": -2.8, "puts": -1.3, "put": -0.9,
    "short": -1.6, "shorts": -1.6, "shorting": -1.8, "shorted": -1.7,
    "breakdown": -2.5, "plunge": -2.8, "plunges": -2.8, "plunging": -2.7,
    "plummet": -2.9, "plummets": -2.9, "plummeting": -2.8, "crash": -3.1,
    "crashing": -3.0, "crashed": -3.0, "selloff": -2.6, "dump": -2.5, "dumping": -2.6,
    "dumped": -2.5, "tank": -2.6, "tanks": -2.6, "tanking": -2.6, "tanked": -2.6,
    "drill": -2.2, "drilling": -2.4, "drilled": -2.4, "bleed": -2.3, "bleeding": -2.4,
    "nosedive": -2.9, "freefall": -3.0, "bloodbath": -3.2, "red": -1.6,
    "rejected": -2.0, "rejection": -2.0, "resistance": -1.0, "overbought": -1.5,
    "capitulation": -2.7, "liquidation": -2.8, "liquidated": -2.9, "margin": -1.0,
    "ivcrush": -2.4, "theta": -0.8, "worthless": -3.0, "expired": -1.4,
    "moon": 2.4, "mooning": 2.7, "moonshot": 2.6, "rocket": 2.5, "rockets": 2.6,
    "tendies": 2.7, "lambo": 2.4, "yolo": 1.8, "btfd": 2.2, "hodl": 2.0,
    "diamond": 2.0, "apes": 1.6, "ape": 1.5, "stonk": 1.5, "stonks": 1.7,
    "send": 1.4, "sending": 1.6, "loaded": 1.8, "loading": 1.8, "allin": 2.1,
    "multibagger": 2.8, "tenbagger": 3.0, "bagger": 2.2, "gem": 2.1,
    "juicy": 1.9, "free": 1.2, "chad": 1.6, "king": 1.8, "goat": 2.2,
    "lfg": 2.6, "wagmi": 2.3, "dip": 0.6, "bought": 1.3, "buying": 1.5,
    "🚀": 2.8, "💎": 2.2, "🙌": 1.9, "📈": 2.4, "🐂": 2.5, "🔥": 2.1,
    "💰": 2.2, "🤑": 2.4, "🟢": 1.8, "🌙": 2.3,
    "guh": -3.0, "rekt": -2.9, "cooked": -2.5, "toast": -2.3, "dead": -2.5,
    "bagholder": -2.7, "bagholding": -2.7, "bags": -1.8, "paperhands": -2.2,
    "rug": -2.6, "rugged": -2.9, "rugpull": -3.1, "scam": -3.2, "ponzi": -3.3,
    "trash": -2.6, "garbage": -2.6, "dumpster": -2.7, "clown": -2.1,
    "fud": -1.8, "trap": -2.2, "bulltrap": -2.5, "deadcat": -2.3, "cope": -1.7,
    "copium": -1.9, "hopium": -1.4, "wendys": -2.1, "rope": -3.0, "wiped": -2.9,
    "blown": -2.5, "blew": -2.3, "fucked": -2.8, "screwed": -2.6, "doomed": -2.9,
    "📉": -2.5, "🐻": -2.5, "🩸": -2.6, "💀": -2.5, "🤡": -2.1, "🗑️": -2.5,
    "🔴": -1.8, "💩": -2.6, "🧻": -1.9,
    "etf": 0.4, "etfs": 0.4, "index": 0.3, "fund": 0.3, "funds": 0.3, "dividend": 1.3,
    "distributions": 0.8, "distribution": 0.7, "yield": 0.9, "yields": 0.8, "income": 1.0,
    "inflow": 1.8, "inflows": 1.9, "outflow": -1.8, "outflows": -1.9, "capex": 0.7,
    "hyperscaler": 0.9, "hyperscalers": 0.9, "supercomputer": 1.2, "ai": 0.8,
    "chip": 0.5, "chips": 0.5, "semiconductor": 0.6, "memory": 0.6, "nand": 0.5,
    "beat": 2.4, "beats": 2.4, "climbs": 2.1, "climb": 1.9, "edges": 1.2, "higher": 1.5,
    "lower": -1.5, "falls": -2.0, "fall": -1.8, "drop": -1.9, "drops": -2.0, "dropped": -2.0,
    "slide": -1.9, "slides": -1.9, "slump": -2.1, "tumbled": -2.4, "tumbles": -2.3,
    "forecast": 0.6, "forecasts": 0.6, "prediction": 0.5, "predictions": 0.5,
    "outlook": 0.7, "valuation": 0.5, "valuations": 0.5, "bargain": 1.8, "bargains": 1.8,
    "cheap": 1.4, "cheapest": 1.6, "expensive": -1.3, "overdone": 1.1, "panic": -2.3,
    "fears": -2.0, "fear": -2.0, "risk": -1.4, "risks": -1.5, "warning": -1.9, "warn": -1.8,
    "warns": -1.8, "selloff": -2.5, "rebound": 2.0, "bottom": 0.9, "bottomed": 1.4,
    "boost": 2.1, "jump": 2.0, "jumps": 2.1, "jumping": 2.0, "soars": 2.6, "surge": 2.5,
    "merger": 1.1, "deal": 1.3, "talks": 0.5, "approval": 2.2, "wins": 2.2, "win": 2.0,
    "expansion": 1.8, "investing": 0.8, "investment": 0.9, "portfolio": 0.5, "diversification": 0.8,
    "hedging": 0.4, "hedge": 0.4, "strategies": 0.5, "strategy": 0.5, "options": 0.4,
    "rate": -0.3, "rates": -0.3, "hike": -1.4, "hikes": -1.5, "cut": -1.2, "cuts": -1.2,
    "inflation": -1.3, "deflation": -1.5, "fed": -0.2, "treasury": 0.3, "bond": 0.4, "bonds": 0.4,
    "unlock": -1.6, "removal": -2.1, "kicked": -2.3, "forced": -1.9, "selling": -1.7,
    "buying": 1.5, "buy": 1.6, "hold": 0.8, "overweight": 1.9, "outperform": 2.5,
    "maintains": 1.1, "initiates": 1.2, "coverage": 0.6, "adjusts": 0.4, "target": 0.7,
    "record": 1.7, "milestone": 1.8, "breakout": 2.4, "support": 1.2, "resistance": -0.9,
}
EARN = re.compile(r"\bQ[1-4]\b.{0,45}\b(?:adj\.? ?)?EPS\b.{0,80}\b(?:beats?|miss(?:es)?|in-?line|estimate|consensus|vs|up from|down from)\b|\b(?:reports|posts|announces)\b.{0,30}\b(?:Q[1-4]|(?:first|second|third|fourth)[- ]quarter)\b.{0,40}\b(?:results|earnings|profit|loss|revenue)", re.I)
NOT_EARN = re.compile(r"preview|expects?|sees |guidance|outlook|ahead of|what to|before|estimates? for|to report|will report", re.I)


def make_scorer():
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    except ImportError:
        return None
    a = SentimentIntensityAnalyzer()
    a.lexicon.update(FINANCE_VADER_LEXICON)
    return lambda t: a.polarity_scores(t)["compound"]


def news(sym, score):
    """[(time, VADER score, number of tickers tagged, is-an-earnings-report)] since 2018, saved; later runs fetch only what is new."""
    f = STORE9 / f"news_{sym}.pkl"
    rows, tok = load(f, []), None
    seen = {r[0] for r in rows[-200:]}
    p = {"symbols": sym, "start": rows[-1][0] if rows else WARMUP, "limit": 50, "sort": "asc"}
    while True:
        j = get("/v1beta1/news", dict(p, page_token=tok) if tok else p)
        for a in j.get("news") or []:
            if a["created_at"] in seen:
                continue
            h = a.get("headline") or ""
            n = len(a.get("symbols") or [1])
            rows.append((a["created_at"], round(score(h), 3), n, bool(n <= 2 and EARN.search(h) and not NOT_EARN.search(h))))
        tok = j.get("next_page_token")
        if not tok:
            break
    save(rows, f)
    return rows


def news_panels(raw, idx, cols):
    """Articles after 4 PM count for the next trading day, so nothing is known early."""
    days = idx.to_numpy()
    n = {k: pd.DataFrame(0.0, index=idx, columns=cols) for k in ("n", "s", "night_n", "night_s")}
    last_earn = pd.DataFrame(np.nan, index=idx, columns=cols)
    for sym, rows in raw.items():
        if sym not in cols or not rows:
            continue
        d = pd.DataFrame(rows, columns=["t", "s", "k", "e"])
        t = pd.to_datetime(d.t, utc=True, format="ISO8601").dt.tz_convert("America/New_York").dt.tz_localize(None)
        mins = t.dt.hour * 60 + t.dt.minute
        day = t.dt.normalize() + pd.to_timedelta((mins >= 960).astype(int), unit="D")
        pos = np.searchsorted(days, day.to_numpy().astype(days.dtype))
        ok = pos < len(days)
        w = 1 / np.sqrt(d.k.clip(lower=1))                         # an article tagging many tickers says less about each
        night = ok & ((mins >= 960) | (mins < 600) | (day.to_numpy() != days[np.minimum(pos, len(days) - 1)]))
        for key, m, v in (("n", ok, w), ("s", ok, w * d.s), ("night_n", night, w), ("night_s", night, w * d.s)):
            n[key][sym] = np.bincount(pos[m], weights=v[m], minlength=len(days))
        e = np.sort(pos[ok & d.e.to_numpy()])
        keep = []
        for i in e:                                                # follow-up stories belong to the same report
            if not keep or (days[i] - days[keep[-1]]) / np.timedelta64(1, "D") > 45:
                keep.append(i)
        if len(keep) >= 3:
            s = pd.Series(np.nan, index=range(len(days)))
            s.iloc[keep] = keep
            s = s.ffill().to_numpy()
            has = ~np.isnan(s)
            since = np.full(len(days), np.nan)
            since[has] = (days[has] - days[s[has].astype(int)]) / np.timedelta64(1, "D")
            last_earn[sym] = since
    n["since_earn"] = last_earn
    return n


def dividends(syms):
    """{ticker: sorted ex-dividend dates}, {ticker: sorted split dates}"""
    def one(chunk):
        out, tok = [], None
        while True:
            p = {"symbols": ",".join(chunk), "types": "cash_dividend,forward_split,reverse_split", "start": WARMUP, "end": (datetime.now(ET) + timedelta(days=60)).strftime("%Y-%m-%d"), "limit": 1000}
            j = get("/v1/corporate-actions", dict(p, page_token=tok) if tok else p)
            ca = j.get("corporate_actions") or {}
            out += [(k == "cash_dividends", x["symbol"], x["ex_date"]) for k in ("cash_dividends", "forward_splits", "reverse_splits") for x in ca.get(k) or [] if x.get("ex_date") and x.get("symbol")]
            tok = j.get("next_page_token")
            if not tok:
                return out
    res = parallel("dividends and splits", one, [tuple(syms[i:i + 40]) for i in range(0, len(syms), 40)])
    div, split = {}, {}
    for part in res.values():
        for paid, s, d in part:
            (div if paid else split).setdefault(s, set()).add(d)
    return {s: sorted(v) for s, v in div.items()}, {s: sorted(v) for s, v in split.items()}


def daily_quotes(C):
    """The stock's best bid, ask and sizes at 12:30 PM on every day since START, one request per ticker and day; saved, so only new days are fetched."""
    def one(sym):
        f = STORE9 / f"quotes_{sym}.pkl"
        have = load(f, {})
        todo = [d for d in C.index[C[sym].notna() & (C.index >= START)].strftime("%Y-%m-%d") if d not in have]
        try:
            for k, d in enumerate(todo, 1):
                t = pd.Timestamp(f"{d} 12:30", tz="America/New_York").tz_convert("UTC")
                j = get("/v2/stocks/quotes", {"symbols": sym, "start": t.strftime("%Y-%m-%dT%H:%M:%SZ"), "end": (t + timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%SZ"), "limit": 1, "feed": "sip"})
                q = ((j.get("quotes") or {}).get(sym) or [{}])[0]
                have[d] = q.get("bp", 0), q.get("ap", 0), q.get("bs", 0), q.get("as", 0)
                if k % 200 == 0:
                    save(have, f)
        finally:
            save(have, f)
        return have
    print(f"  stock bid/ask for {C.shape[1]} tickers and every day: the first time this can take an hour or more", flush=True)
    got = parallel("stock bid/ask, every day", one, list(C.columns))
    if not got:
        return None, None
    wide = lambda fn: pd.DataFrame({s: pd.Series({pd.Timestamp(d): fn(*q) for d, q in v.items()}, dtype=float) for s, v in got.items()})
    nan = float("nan")
    return wide(lambda b, a, bs, as_: math.log((a - b) / (a + b) * 2) if a > b > 0 else nan), wide(lambda b, a, bs, as_: bs / (bs + as_) - 0.5 if bs + as_ > 0 else nan)


def bitcoin(coin="BTC/USD"):
    try:
        raw = pages("/v1beta3/crypto/us/bars", {"symbols": coin, "timeframe": "1Day", "start": "2020-06-01", "limit": 10000})
    except Unavailable as e:
        print(f"  {coin} skipped: {e}")
        return None
    b = raw.get(coin) or []
    return pd.Series({pd.Timestamp(x["t"][:10]): x["c"] for x in b}, dtype=float).sort_index() if b else None


def vix_history():
    """Daily VIX close since 1990 from Cboe's public file, or a public copy of it. Optional."""
    f, new = STORE9 / "vix.pkl", None
    for url in ("https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv", "https://raw.githubusercontent.com/datasets/finance-vix/main/data/vix-daily.csv"):
        try:
            r = requests.get(url, timeout=30)
            if r.status_code == 200 and r.text.startswith("DATE"):
                rows = [q.split(",") for q in r.text.strip().splitlines()[1:]]
                new = pd.Series([float(q[4]) for q in rows], index=pd.to_datetime([q[0] for q in rows])).sort_index()
                break
        except (requests.RequestException, ValueError, IndexError):
            continue
    if new is None or len(new) < 1000:
        new = load(f)
        print("  VIX: " + ("using the saved copy" if new is not None else "skipped, no source answered"))
    else:
        save(new, f)
    return new


def gather():
    """Everything Part A learns from."""
    print("PART A: downloading stock history...", flush=True)
    syms = list(dict.fromkeys(TICKERS + CORE + wanted_tickers() + active_tickers() + optionable()))
    P = daily_panel(syms)
    C = P["close"]
    n, first = C.notna().sum(), C.apply(pd.Series.first_valid_index)
    old = first <= C.index[0] + pd.Timedelta(days=15)              # already listed when the history starts
    young = {s: int(n[s]) for s in C.columns if n[s] < MIN_DAYS and not old[s]}
    move = day_vol(P).median()
    drop = set(young) | set(move[~(move >= 0.0015)].index)         # T-bill funds barely move; they would flatter the results
    if young:
        print(f"  UNTRACKED (under {MIN_DAYS} days): " + ", ".join(f"{s} ({d}d)" for s, d in sorted(young.items())))
    P = {k: v.drop(columns=[c for c in v.columns if c in drop]) for k, v in P.items()}
    cols, idx = list(P["close"].columns), P["close"].index
    x = {"untracked": young, "established": {s: bool(old[s]) for s in cols}}
    x.update(intraday_frames(P["close"], HISTORY_BARS))
    a = auctions(cols)
    for k in ("a_open", "a_close"):
        x[k] = None if a is None else a.assign(date=pd.to_datetime(a.date)).groupby(["date", "sym"])[k].max().unstack().reindex(index=idx, columns=cols).astype(float)
    x["news"] = None
    if USE_NEWS:
        score = make_scorer()
        if score is None:
            print("  news skipped: run  pip install vaderSentiment")
        else:
            got = parallel("news headlines", lambda s: news(s, score), cols)
            x["news"] = news_panels(got, idx, cols) if got else None
    x["div"], x["split"] = dividends(cols)
    x["btc"], x["eth"] = bitcoin("BTC/USD"), bitcoin("ETH/USD")
    x["q_spread"], x["q_tilt"] = daily_quotes(C[[s for s in cols if s in TICKERS]]) if USE_QUOTES else (None, None)
    x["vix"] = vix_history()
    day_report(P, x)
    return P, x


def optionable():
    """The most-traded US stocks and ETFs that have options, at or above min_stock_price: the list is made once a week."""
    f = STORE9 / "optionable.pkl"
    old = load(f)
    if old and time.time() - old[0] < 7 * 86400 and old[1] == (MAX_TICKERS, min_stock_price):
        return old[2]
    try:
        every = get("/v2/assets", {"status": "active", "asset_class": "us_equity", "attributes": "options_enabled"}, base="https://api.alpaca.markets")
    except Unavailable as e:
        print(f"  list of tickers with options skipped: {e}")
        return old[2] if old else []
    names = sorted({a["symbol"] for a in every if isinstance(a, dict) and re.fullmatch(r"[A-Z]{1,5}(\.[A-Z])?", a.get("symbol") or "")})
    start = (datetime.now(ET) - timedelta(days=60)).strftime("%Y-%m-%d")

    def one(chunk):
        raw = pages("/v2/stocks/bars", {"symbols": ",".join(chunk), "timeframe": "1Day", "start": start, "limit": 10000, "feed": "sip"})
        return {s: float(np.median([b["c"] * b["v"] for b in bars])) for s, bars in raw.items() if len(bars) >= 20 and bars[-1]["c"] >= min_stock_price}
    size = {}
    for part in parallel("size of every ticker with options", one, [tuple(names[i:i + 100]) for i in range(0, len(names), 100)]).values():
        size.update(part)
    out = sorted(size, key=size.get, reverse=True)[:MAX_TICKERS or None]
    if out:
        print(f"  {len(names):,} tickers have options; following the {len(out):,} most traded at ${min_stock_price:.0f} or more")
        save((time.time(), (MAX_TICKERS, min_stock_price), out), f)
    return out


def day_report(P, x):
    """How many days each ticker has, against the days the market was open. Full list in ml_v10_days.csv."""
    C, op = P["close"], x["o"].reindex(index=P["close"].index, columns=P["close"].columns)
    C, op = C[C.index >= START], op[op.index >= START]
    first = C.apply(pd.Series.first_valid_index)
    last = C.apply(pd.Series.last_valid_index)
    open_days = pd.Series({s: int(((C.index >= first[s]) & (C.index <= last[s])).sum()) for s in C.columns})
    au = x["a_close"]
    d = pd.DataFrame(dict(first_day=first.dt.strftime("%Y-%m-%d"), last_day=last.dt.strftime("%Y-%m-%d"), market_days=open_days, daily_bars=C.notna().sum(),
                          intraday_days=(op.notna() & C.notna()).sum(), auction_days=0 if au is None else au.reindex(index=C.index).notna().sum()))
    d["missing_daily"], d["missing_intraday"] = d.market_days - d.daily_bars, d.daily_bars - d.intraday_days
    d.rename_axis("ticker").sort_values(["missing_daily", "missing_intraday"], ascending=False).to_csv("ml_v10_days.csv")
    whole = first <= C.index[0] + pd.Timedelta(days=7)
    print(f"\n=== DAYS DOWNLOADED since {START} ===")
    print(f"  The market was open {len(C):,} days, {C.index[0]:%Y-%m-%d} to {C.index[-1]:%Y-%m-%d}")
    print(f"  {len(d)} tickers: {int(whole.sum())} go back to the start, {int((~whole).sum())} began trading later and are complete from their first day")
    print(f"  Daily bars     {d.daily_bars.sum() / d.market_days.sum():7.2%} of all possible days ({int(d.missing_daily.sum()):,} missing)")
    print(f"  Intraday bars  {d.intraday_days.sum() / d.daily_bars.sum():7.2%} ({int(d.missing_intraday.sum()):,} missing: Alpaca has no normal opening trade that day)")
    if au is not None:
        print(f"  Auctions       {(d.auction_days / d.daily_bars).clip(upper=1).mean():7.2%}")
    print("  Every ticker, with its first day and any missing days: ml_v10_days.csv", flush=True)


def wanted_tickers():
    """Tickers the scanner looked at, so they have a forecast next time."""
    p = WANTED
    try:
        return [s for s in json.loads(p.read_text()) if isinstance(s, str) and s.isalpha()] if p.exists() else []
    except ValueError:
        return []


def active_tickers():
    out = []
    for by in ("volume", "trades"):
        try:
            out += [x["symbol"] for x in get("/v1beta1/screener/stocks/most-actives", {"by": by, "top": 100}).get("most_actives", [])]
        except Unavailable as e:
            print(f"  screener skipped: {e}")
    return [s for s in out if s.isalpha() and len(s) <= 5]


# ================================================================ PART A: signals and labels
def day_vol(P):
    """One-day volatility from open/high/low/close plus the overnight gap."""
    O, H, L, C = P["open"], P["high"], P["low"], P["close"]
    gk = (0.5 * np.log(H / L) ** 2 - 0.386 * np.log(C / O) ** 2).clip(lower=1e-8)
    return np.sqrt(gk + np.log(O / C.shift()) ** 2)


BASE = []            # filled by signals(): price-only inputs, the comparison model
SIGNED = set()       # inputs whose meaning flips between calls and puts


def signals(P, x):
    """All inputs for each ticker and day, using only what was known by that evening."""
    O, H, L, C, V = (P[k] for k in ("open", "high", "low", "close", "volume"))
    idx, cols = C.index, C.columns
    lr = np.log(C).diff()
    mkt = lr.mean(axis=1)
    sd = lr.rolling(63).std()
    dv = day_vol(P)
    wide = lambda s: pd.DataFrame(np.repeat(np.asarray(s, float)[:, None], len(cols), 1), index=idx, columns=cols)
    log = lambda a: np.log(a.where(a > 0))
    rel = lambda a, n=20: log(a) - np.log(a.where(a > 0).rolling(n, min_periods=n // 2).mean())
    F = {}
    # --- price-only set (what ML 7 uses)
    for k in (1, 3, 5, 10, 21, 63):
        F[f"r{k}"] = lr.rolling(k).sum() / (sd * np.sqrt(k))
    for k in (1, 5, 21):
        F[f"rs{k}"] = F[f"r{k}"].sub(F[f"r{k}"].median(axis=1), axis=0)
        F[f"mk{k}"] = wide(mkt.rolling(k).sum() / (mkt.rolling(63).std() * np.sqrt(k)))
    for k in (1, 5, 10, 21, 63):
        F[f"v{k}"] = np.log(np.sqrt((dv ** 2).rolling(k).mean()))
    for k in (5, 21):
        F[f"mv{k}"] = wide(np.log(np.sqrt((mkt ** 2).rolling(k).mean()) + 1e-5))
    up, dn = lr.clip(lower=0).rolling(14).mean(), (-lr.clip(upper=0)).rolling(14).mean()
    F["rsi"] = up / (up + dn) - 0.5
    F["ibs"] = (C - L) / (H - L).replace(0, np.nan) - 0.5
    F["gap"] = np.log(O / C.shift()) / sd
    F["volz"] = rel(V)
    F["volz5"] = np.log(V.rolling(5).mean() / V.rolling(63).mean())
    F["hi"] = (C / H.rolling(63).max() - 1) / sd
    F["s50"] = np.log(C / C.rolling(50).mean()) / sd
    F["q63"] = (lr.abs() > 4 * sd.shift()).astype(float).shift(57).rolling(12).sum()
    F["dow"] = wide(idx.dayofweek)
    BASE[:] = list(F)
    # --- the scanner's other daily indicators
    atr = np.maximum(H - L, np.maximum((H - C.shift()).abs(), (L - C.shift()).abs()))
    F["atr_pct"] = np.log(atr.rolling(14).mean() / C)
    F["hl_range"] = np.log(H / L) / sd
    F["sma10"] = np.log(C / C.rolling(10).mean()) / sd
    macd = C.ewm(span=12, adjust=False).mean() - C.ewm(span=26, adjust=False).mean()
    F["macd"] = (macd - macd.ewm(span=9, adjust=False).mean()) / C / sd
    F["ema9_21"] = np.log(C.ewm(span=9, adjust=False).mean() / C.ewm(span=21, adjust=False).mean()) / sd
    F["bb_width"] = np.log(C.rolling(20).std() / C.rolling(20).mean())
    F["hi20"] = (C / H.rolling(20).max() - 1) / sd
    F["lo20"] = (C / L.rolling(20).min() - 1) / sd
    F["vol_chg"] = np.log(V.where(V > 0)).diff().clip(-4, 4)
    F["vol_z20"] = ((V - V.rolling(20).mean()) / V.rolling(20).std().replace(0, np.nan)).clip(-4, 4)
    F["trend_eff"] = (C - C.shift(14)).abs() / atr.rolling(14).sum()
    o_, c_, u_, d_ = np.log(O / C.shift()), np.log(C / O), np.log(H / O), np.log(L / O)
    k = 0.34 / (1.34 + 21 / 19)
    F["yz"] = 0.5 * np.log((o_.rolling(20).var() + k * c_.rolling(20).var() + (1 - k) * (u_ * (u_ - c_) + d_ * (d_ - c_)).rolling(20).mean()).clip(lower=1e-7) * 252)
    F["vs_pdh"] = np.log(C / H.shift()) / sd
    F["vs_pdl"] = np.log(C / L.shift()) / sd
    for m in ("SPY", "QQQ"):
        if m in cols:
            r5 = lr[m].rolling(5).sum()
            F[f"rs_{m.lower()}5"] = lr.rolling(5).sum().sub(r5, axis=0) / (sd * 5 ** 0.5)
            F[f"{m.lower()}_sma20"] = wide(np.log(C[m] / C[m].rolling(20).mean()))
            F[f"{m.lower()}_vs_vwap"] = wide(np.log(C[m] / P["vwap"][m]) / sd[m])
    if "SPY" in cols:
        vix = lr["SPY"].rolling(20).std() * 252 ** 0.5
        F["vix"], F["vix_chg"] = wide(np.log(vix)), wide(np.log(vix / vix.shift(5)))
    F["day_vwap"] = np.log(C / P["vwap"].where(P["vwap"] > 0)) / sd
    F["trade_surge"], F["trade_size"] = rel(P["trades"]), rel(V / P["trades"].where(P["trades"] > 0))
    F["mover_rank"] = lr.rank(axis=1, pct=True) - 0.5
    F["active_rank"] = (C * V).rank(axis=1, pct=True)
    # --- intraday: pre-market, opening range, VWAP, after-hours
    F["rv1"] = log(x["rv"])
    F["rv5"], F["rv21"] = 0.5 * np.log((x["rv"] ** 2).rolling(5, min_periods=3).mean()), 0.5 * np.log((x["rv"] ** 2).rolling(21, min_periods=10).mean())
    F["orb_range"] = np.log(x["orb_h"] / x["orb_l"]) / sd
    F["orb_break"] = (x["c"] > x["orb_h"]).astype(float) - (x["c"] < x["orb_l"]).astype(float)
    F["vwap_close"] = np.log(x["c"] / x["vwap"]) / sd
    F["open_share"], F["last_hr"] = rel(x["open_share"]), x["last_hr"] / sd
    F["pm_range"], F["pm_volume"] = np.log(x["pm_h"] / x["pm_l"]) / sd, rel(x["pm_share"])
    F["pm_fade"] = np.log(x["o"] / x["pm_last"]) / sd
    F["ah_range"], F["ah_move"] = np.log(x["ah_h"] / x["ah_l"]) / sd, np.log(x["ah_last"] / x["c"]) / sd
    # --- auctions, news, earnings, dividends, bitcoin
    for a in ("a_open", "a_close"):
        if x[a] is not None:
            F["moc" if a == "a_close" else "open_auction"] = rel(x[a] / V.where(V > 0))
    if x["news"] is not None:
        N = x["news"]
        F["news_n"] = np.log1p(N["n"]) - np.log1p(N["n"].rolling(63, min_periods=20).mean())
        F["news_n5"] = np.log1p(N["n"].rolling(5).sum())
        F["vader1"], F["vader5"] = N["s"] / (N["n"] + 1), N["s"].rolling(5).sum() / (N["n"].rolling(5).sum() + 2)
        F["vader_mkt"] = wide(N["s"].sum(axis=1) / (N["n"].sum(axis=1) + 1))
        F["since_earn"] = N["since_earn"].clip(upper=120)
        F["to_earn"] = (91 - N["since_earn"]).clip(-15, 91)       # companies report about every 91 days
    if x["div"]:
        to = pd.DataFrame(60.0, index=idx, columns=cols)
        days = idx.to_numpy()
        for s, ds in x["div"].items():
            if s in cols:
                ex = np.array(ds, dtype="datetime64[ns]")
                i = np.searchsorted(ex, days, side="right")
                has = i < len(ex)
                v = np.full(len(days), 60.0)
                v[has] = np.minimum(60, (ex[i[has]] - days[has]) / np.timedelta64(1, "D"))
                to[s] = v
        F["to_exdiv"] = to
    if x["btc"] is not None:
        b = np.log(x["btc"]).shift().reindex(idx, method="ffill")  # yesterday's close: today's bitcoin bar is not finished yet
        F["btc1"], F["btc5"] = wide(b.diff()), wide(b.diff(5))
        F["btc_vol"] = wide(np.log(b.diff().rolling(10).std() + 1e-4))
    if x.get("eth") is not None:
        F["eth5"] = wide(np.log(x["eth"]).shift().reindex(idx, method="ffill").diff(5))
    if x.get("split"):
        F["since_split"] = pd.DataFrame(120.0, index=idx, columns=cols)
        for s, ds in x["split"].items():
            if s in cols:
                past_ = pd.Series(pd.to_datetime(ds), index=pd.to_datetime(ds)).reindex(idx, method="ffill")          # splits that already happened, never coming ones
                F["since_split"][s] = (idx.to_series() - past_).dt.days.clip(upper=120).fillna(120)
    if x.get("q_spread") is not None:
        qs = x["q_spread"].reindex(index=idx, columns=cols)
        F["q_spread"], F["q_spread_chg"] = qs, qs - qs.rolling(20, min_periods=10).mean()
        F["q_tilt"] = x["q_tilt"].reindex(index=idx, columns=cols)
    # --- ML 10: more ways to see volatility (tested on real prices: 5-day forecasts improved from 48% to 54% explained)
    n = lambda k, mp=None: 0.5 * np.log((dv ** 2).rolling(k, min_periods=mp or k).mean())
    calm = n(63)
    jump = np.log(dv) - calm
    F["n_v2"], F["n_v126"], F["n_v252"] = n(2), n(126, 63), n(252, 63)
    F["n_ewm8"], F["n_ewm40"] = 0.5 * np.log((dv ** 2).ewm(halflife=8).mean()), 0.5 * np.log((dv ** 2).ewm(halflife=40).mean())
    F["n_max"], F["n_median"], F["n_volvol"] = np.log(dv.rolling(21).max()), np.log(dv.rolling(21).median()), np.log(dv).rolling(21).std()
    F["n_down"], F["n_up"] = 0.5 * np.log((lr.clip(upper=0) ** 2).rolling(10).mean() + 1e-7), 0.5 * np.log((lr.clip(lower=0) ** 2).rolling(10).mean() + 1e-7)
    F["n_gaps"] = 0.5 * np.log((np.log(O / C.shift()) ** 2).rolling(21).mean() + 1e-8)
    F["n_jump"], F["n_mjump1"], F["n_mjump5"] = jump, wide(jump.median(axis=1)), wide((n(5) - calm).median(axis=1))
    F["n_spreadout"] = wide(np.log(lr.std(axis=1)).rolling(5).mean())
    F["n_beta"] = lr.rolling(126, min_periods=63).cov(mkt).div(mkt.rolling(126, min_periods=63).var(), axis=0)
    F["n_dollars"], F["n_month"] = np.log((C * V).rolling(63).median()), wide(idx.month)
    event = jump.clip(lower=0) + np.log(V / V.rolling(63).median()).clip(lower=0)       # big move on big volume: usually earnings
    past = lambda a, b: event.shift(a).rolling(b - a, min_periods=1).max()
    F["n_event_next"], F["n_event_q"], F["n_event_2q"] = past(58, 63), past(56, 64), past(118, 130)
    t = np.arange(len(idx), dtype=float)
    hit = event > event.rolling(126, min_periods=63).quantile(0.985)
    F["n_since_event"] = hit.astype(float).where(hit).mul(t, axis=0).ffill().rsub(t, axis=0)
    if x.get("vix") is not None:
        w = x["vix"].reindex(idx, method="ffill", limit=5)
        F["w_vix"], F["w_vix1"], F["w_vix5"] = wide(np.log(w)), wide(np.log(w).diff()), wide(np.log(w / w.shift(5)))
        F["w_vix_rv"] = wide(np.log(w / 100 / 252 ** 0.5) - n(21).median(axis=1))
    SIGNED.clear()
    SIGNED.update(f for f in F if f in ("rsi", "ibs", "gap", "hi", "s50", "sma10", "macd", "ema9_21", "hi20", "lo20", "vs_pdh", "vs_pdl", "day_vwap", "mover_rank", "orb_break",
                                        "vwap_close", "last_hr", "pm_fade", "ah_move", "vader1", "vader5", "vader_mkt", "btc1", "btc5", "eth5", "q_tilt", "spy_sma20", "qqq_sma20", "spy_vs_vwap", "qqq_vs_vwap",
                                        "rs_spy5", "rs_qqq5") or re.fullmatch(r"(r|rs|mk)\d+", f))
    return F


def labels(P, h=HORIZON):
    H, L, C = P["high"], P["low"], P["close"]
    tr = np.maximum(H - L, np.maximum((H - C.shift()).abs(), (L - C.shift()).abs()))
    atr = tr.rolling(14).mean()
    y, done = C * np.nan, C * 0
    for j in range(1, h + 1):                       # which comes first: +1 ATR or -1 ATR
        u, w, open_ = H.shift(-j) >= C + atr, L.shift(-j) <= C - atr, done == 0
        y = y.mask(open_ & u & ~w, 1.0).mask(open_ & w & ~u, 0.0)
        done = done.mask(open_ & (u | w), 1.0)
    dv2 = day_vol(P) ** 2
    return y, {k: np.log(np.sqrt(dv2.rolling(k).mean())).shift(-k) for k in HOLDS}


def make_table(P, x):
    F = signals(P, x)
    y, fv = labels(P)
    idx, cols = P["close"].index, P["close"].columns
    flat = lambda a: a.reindex(index=idx, columns=cols).to_numpy(dtype="float32").ravel()
    X = pd.DataFrame({k: flat(v) for k, v in F.items()})
    for k, v in fv.items():
        X[f"fv{k}"] = flat(v)
    X["y"] = flat(y)
    X.insert(0, "sym", np.tile(cols.to_numpy(), len(idx)))
    X.insert(0, "date", np.repeat(idx.to_numpy(), len(cols)))
    age = P["close"].notna().cumsum()
    X["days"] = age.to_numpy().ravel()
    keep = P["close"].notna().to_numpy().ravel() & (X.date >= START).to_numpy()          # every day of every followed ticker
    X = X[keep].replace([np.inf, -np.inf], np.nan).dropna(subset=["v63", "r63"]).reset_index(drop=True)
    fe = list(F)
    X[fe] = X[fe].clip(-120, 120)
    X["fv"] = X[f"fv{HORIZON}"]
    split_views(X, fe)
    return X, fe


OWN, MARKET = [], []       # inputs that differ between stocks, and inputs that are the same for all
MID = ["v1", "v5", "v21", "v63", "n_v126", "n_ewm8", "n_ewm40", "r5", "r21"]


def split_views(X, fe):
    """Adds each stock's inputs relative to that day's typical stock (d_), and the typical stock itself (m_)."""
    some = X[X.date.isin(np.sort(X.date.unique())[::97])]
    same = some.groupby("date")[fe].std().max().fillna(0) < 1e-5
    MARKET[:], OWN[:] = [f for f in fe if same[f]], [f for f in fe if not same[f]]
    g = X.groupby("date")
    mid = g[OWN].transform("median").astype("float32")
    new = {f"d_{f}": (X[f] - mid[f]).astype("float32") for f in OWN}
    new.update({f"m_{f}": mid[f] for f in MID})
    new.update({f"my{k}": g[f"fv{k}"].transform("median") for k in HOLDS})
    for k, v in new.items():
        X[k] = v

# ================================================================ PART A: models
_HGB = dict(max_iter=150, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=400, l2_regularization=10, max_features=0.6, max_bins=127, random_state=0)


_BIG = dict(max_iter=300, learning_rate=0.03, max_leaf_nodes=31, min_samples_leaf=300, max_features=0.4)


class Trees:
    """Boosted trees that behave the same on every scikit-learn version: some crash on inputs that have no data yet in the
    training years, and some are very slow with weighted rows (so those inputs are grouped into 100 steps first)."""

    def __init__(self, kind, **settings):
        self.model, self.steps = kind(**settings), None

    def fit(self, X, y, **extra):
        self.use = list(X.columns[(X.min() < X.max()).to_numpy()])
        if "sample_weight" in extra:
            A = X[self.use].to_numpy(dtype=float)
            self.steps = [np.unique(np.nanquantile(a, np.linspace(0, 1, 101)[1:-1])) for a in A.T]
        self.model.fit(self.view(X), y, **extra)
        return self

    def view(self, X):
        A = X[self.use].to_numpy(dtype=float)
        if self.steps is None:
            return A
        return np.column_stack([np.where(np.isnan(a), np.nan, np.searchsorted(c, a)) for a, c in zip(A.T, self.steps)])

    def predict(self, X):
        return self.model.predict(self.view(X))

    def predict_proba(self, X):
        return self.model.predict_proba(self.view(X))


def linear(model):
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), model)


def bias_fix(err):
    """Log forecasts understate average variance. The top 1% (earnings-size jumps) is capped so it cannot inflate every ticker."""
    return float(np.sqrt(np.exp(2 * err.clip(upper=err.quantile(0.99))).mean()))


def fit_vol(tr, fe, k, plain=False):
    """Blend of three views. plain=True is the older single view, kept for comparison."""
    z = tr.dropna(subset=[f"fv{k}"])
    days = np.sort(z.date.unique())
    day = z.drop_duplicates("date").set_index("date").sort_index()
    if k >= 5:
        z = z[z.date.isin(days[::2])]                              # neighbouring days overlap: every other day is enough
    y = z[f"fv{k}"]
    m = dict(k=k, fe=fe, plain=plain, a=[Trees(HistGradientBoostingRegressor, **_HGB).fit(z[fe], y), linear(Ridge(10)).fit(z[fe], y)])
    if plain:
        return m
    own, rel = [f for f in OWN if f in fe], ["d_" + f for f in OWN if f in fe]
    m["own"], m["rel"] = own, rel
    m["b"] = Trees(HistGradientBoostingRegressor, **{**_HGB, **_BIG}).fit(z[own], y - z["v63"])
    gap = y - z[f"my{k}"]
    m["c"] = [Trees(HistGradientBoostingRegressor, **{**_HGB, **_BIG, "random_state": 1}).fit(z[rel], gap), linear(Ridge(10)).fit(z[rel], gap)]
    views = [(["m_v5", "m_v21", "m_v63"], 5)]
    if k <= 5:                                                     # the VIX helped up to 5 days ahead and hurt at 20
        views.append((["m_" + f for f in MID] + [f for f in fe if f.startswith("w_")], 60))
    m["mkt"] = [(c, linear(Ridge(a)).fit(day[c], day[f"my{k}"])) for c, a in views]
    return m


def predict_vol(m, X):
    a = np.mean([q.predict(X[m["fe"]]) for q in m["a"]], axis=0)
    if m["plain"]:
        return a
    b = m["b"].predict(X[m["own"]]) + X["v63"].to_numpy()
    c = np.mean([q.predict(X[m["rel"]]) for q in m["c"]], axis=0) + np.mean([q.predict(X[cols]) for cols, q in m["mkt"]], axis=0)
    return (a + b + c) / 3


def fit_stock(tr, fe):
    d = tr.dropna(subset=["y"])
    d = d[d.date.isin(np.sort(d.date.unique())[::2])]
    v = tr.dropna(subset=["fv"])
    return dict(vol={k: fit_vol(tr, fe, k) for k in HOLDS},
                dir=[Trees(HistGradientBoostingClassifier, **_HGB).fit(d[fe], d.y), linear(LogisticRegression(C=0.01, max_iter=500)).fit(d[fe], d.y)],
                base=float(d.y.mean()), simple=LinearRegression().fit(v[["v5", "v21"]], v.fv))


def predict_stock(m, X, fe):
    return ({k: predict_vol(v, X) for k, v in m["vol"].items()},
            np.mean([a.predict_proba(X[fe])[:, 1] for a in m["dir"]], axis=0), m["simple"].predict(X[["v5", "v21"]]))


def test_stock(X, fe):
    dates = np.sort(X.date.unique())
    if len(dates) < FIRST_TEST + 60:
        raise SystemExit(f"Need at least {FIRST_TEST + 60} trading days of history, got {len(dates)}.")
    base = [f for f in BASE if f in fe]
    parts = []
    for a in range(FIRST_TEST, len(dates), TEST_BLOCK):
        tr = X[X.date <= dates[a - max(HOLDS) - 2]]                 # gap so no training label reaches into the test period
        te = X[(X.date >= dates[a]) & (X.date <= dates[min(a + TEST_BLOCK, len(dates)) - 1])].copy()
        m = fit_stock(tr, fe)
        vps, te["dp"], te["vs"] = predict_stock(m, te, fe)
        for k in HOLDS:
            te[f"vp{k}"] = vps[k]
        te["vb"] = predict_vol(fit_vol(tr, base, HORIZON, plain=True), te)
        te["guess"] = float(m["base"] >= 0.5)
        if parts:
            prev = pd.concat(parts)
        else:
            prev = tr[tr.date >= dates[max(0, a - 252)]]
            back = predict_stock(m, prev, fe)[0]
            prev = prev.assign(**{f"vp{k}": back[k] for k in HOLDS})
        for k in HOLDS:
            te[f"vol{k}"] = np.exp(te[f"vp{k}"]) * bias_fix((prev[f"fv{k}"] - prev[f"vp{k}"]).dropna()) * 252 ** 0.5
        parts.append(te)
        print(f"  tested {str(te.date.min())[:10]} to {str(te.date.max())[:10]}", flush=True)
    full = pd.concat(parts)
    save(full[["date", "sym", "dp"] + [f"vol{k}" for k in HOLDS]].reset_index(drop=True), OOF_FILE)
    o = full.dropna(subset=["fv"])
    o = o.assign(vp=o[f"vp{HORIZON}"])
    r2 = lambda p, y=None: float(1 - (((o.fv if y is None else y) - p) ** 2).sum() / (((o.fv if y is None else y) - (o.fv if y is None else y).mean()) ** 2).sum())
    month = lambda d: d.date.dt.to_period("M")
    tstat = lambda s: float(s.mean() / (s.std() / math.sqrt(len(s)))) if len(s) > 3 and s.std() > 0 else 0.0
    vt = tstat(((o.fv - o.vs) ** 2 - (o.fv - o.vp) ** 2).groupby(month(o)).mean())
    vbt = tstat(((o.fv - o.vb) ** 2 - (o.fv - o.vp) ** 2).groupby(month(o)).mean())
    d = o.dropna(subset=["y"]).copy()
    hit, naive = ((d.dp >= 0.5) == (d.y == 1)).astype(float), (d.guess == d.y).astype(float)
    dt_ = tstat((hit - naive).groupby(month(d)).mean())
    sure = (d.dp - 0.5).abs()
    line = float(sure.quantile(0.9))
    sure = sure >= line
    gain = (hit - naive)[sure].groupby(month(d[sure])).mean()
    sure_t = tstat(gain)
    b = np.polyfit((d.dp - 0.5).astype(float), d.y.astype(float) - 0.5, 1)[0]                    # how far to trust the stated odds
    right, conf = (o.vp > o.v21) == (o.fv > o.v21), (o.vp - o.v21).abs()
    top, simple = conf >= conf.quantile(0.8), (o.vs > o.v21) == (o.fv > o.v21)
    z = o.sort_values(["sym", "date"])
    z = z.assign(old=z.groupby("sym").vp.shift()).dropna(subset=["old"])
    sur, need = (z.v1 - z.old).clip(-1.5, 1.5), z.fv - z.old
    half_ = z.date <= z.date.sort_values().iloc[len(z) // 2]
    b1, b0 = np.polyfit(sur[half_].astype(float), need[half_].astype(float), 1)
    e = lambda q: float((q[~half_] ** 2).mean())
    return dict(tested_at=time.time(), features=fe, bars=HISTORY_BARS, first=str(o.date.min())[:10], last=str(o.date.max())[:10], n=len(o), tickers=int(o.sym.nunique()),
                vol_r2=r2(o.vp), vol_r2_simple=r2(o.vs), vol_r2_price_only=r2(o.vb), vol_r2_20d=r2(o.v21), vol_t=vt, extra_t=vbt, vol_ok=bool(vt > 1.65),
                volup_acc=float(right.mean()), volup_simple=float(simple.mean()), volup_acc_top20=float(right[top].mean()), volup_simple_top20=float(simple[top].mean()),
                dir_acc=float(hit.mean()), dir_naive=float(naive.mean()), dir_t=dt_, dir_ok=bool(dt_ > 1.65 and hit.mean() > 0.5),
                dir_sure=float(hit[sure].mean()), dir_sure_naive=float(naive[sure].mean()), dir_sure_t=sure_t, dir_line=line,
                dir_sure_ok=bool(sure_t > 2.3 and hit[sure].mean() > 0.52), dir_trust=float(np.clip(b, 0, 1)),
                live_b0=float(b0), live_b1=float(b1), live_ok=bool(e(need - b0 - b1 * sur) < e(need) and b1 > 0),
                r2_by_hold={k: (lambda q: r2(q[f"vp{k}"], q[f"fv{k}"]))(o.dropna(subset=[f"fv{k}"])) for k in HOLDS},
                scale={k: bias_fix((o[f"fv{k}"] - o[f"vp{k}"]).dropna()) for k in HOLDS})


def report_stock(t):
    print(f"\n=== PART A ACCURACY ({t['first']} to {t['last']}, {t['tickers']} tickers, {t['n']:,} forecasts on unseen dates) ===")
    print(f"(It learns from {START} on. The first {FIRST_TEST} trading days are used only for learning, so the exam starts in {t['first'][:4]}.)")
    print(f"MOVE SIZE  variation explained: ML 10 {t['vol_r2']:.1%} | price-only inputs {t['vol_r2_price_only']:.1%} | simple formula {t['vol_r2_simple']:.1%} | 20-day vol {t['vol_r2_20d']:.1%}")
    print(f"           extra metrics vs price-only: {'reliably better' if t['extra_t'] > 1.65 else 'reliably worse' if t['extra_t'] < -1.65 else 'no reliable difference'} (t {t['extra_t']:+.1f})")
    print(f"           volatility up or down vs last month: {t['volup_acc']:.1%} right (simple formula {t['volup_simple']:.1%}); most confident 20%: {t['volup_acc_top20']:.1%} ({t['volup_simple_top20']:.1%})")
    print("           by holding period: " + " | ".join(f"{k}d {v:.0%}" for k, v in t["r2_by_hold"].items()))
    print(f"           -> {'USED by the scanner' if t['vol_ok'] else 'NOT better than the simple formula: ignored'}")
    print(f"DIRECTION  ML 10 {t['dir_acc']:.1%} | naive guess {t['dir_naive']:.1%} | most confident 10%: {t['dir_sure']:.1%} (naive {t['dir_sure_naive']:.1%})")
    print("           -> " + ("USED by the scanner" if t["dir_ok"] else "USED only when it is very sure (top 10%)" if t["dir_sure_ok"] else "NO PROVEN EDGE: ignored (treated as 50/50)"))


def odds(p, t):
    """Up-probability for the scanner: shrunk to what past accuracy supports, and 50% whenever the ML has no proven opinion."""
    if t["dir_ok"] or (t["dir_sure_ok"] and abs(p - 0.5) >= t["dir_line"]):
        return float(0.5 + t["dir_trust"] * (p - 0.5))
    return 0.5


# ================================================================ your own saved scanner history
SAVED = {"g_press": "Google News sentiment, by date", "g_press_n": "Google News articles, by date", "g_social": "Reddit/StockTwits via Google, by date", "g_social_n": "Reddit/StockTwits via Google, items",
         "exp_pc_oi": "P/C open interest, expired contracts", "exp_oi": "Open interest, expired contracts",
         "pc_oi": "P/C open interest", "oi_total": "Open interest", "oi_near": "Share of OI within 21 days", "oi_change": "Change in open interest", "vol_oi": "Volume / OI",
         "vco": "VCO confirmed share", "spread": "Option bid/ask spread", "depth": "Option depth", "depth_tilt": "Bid vs ask depth", "quote_age": "Quote age",
         "social": "Reddit + StockTwits sentiment", "social_n": "Reddit + StockTwits posts", "press": "Yahoo, Google, Bing, Seeking Alpha sentiment", "press_n": "Yahoo, Google, Bing, Seeking Alpha articles"}
GROUPS = {"Google News by date": ("g_",), "expired-contract open interest": ("exp_",), "your saved scanner files": ("",)}
SESSIONS = ("premarket", "buy_at_open", "after_orb", "intraday", "curb", "after_hours")
SOCIAL, PRESS = ("StockTwits", "Reddit"), ("Yahoo", "Google", "Bing", "Seeking")


def stamp(name):
    """(date, minutes after midnight) from a saved file's name."""
    m = re.search(r"_(\d{8})(?:_(\d{6})(AM|PM)?|_(\d{4}))?(?=\.)", name)
    if not m:
        return None
    try:
        day = datetime.strptime(m[1], "%Y%m%d").strftime("%Y-%m-%d")
        if m[2]:
            t = datetime.strptime(m[2] + (m[3] or ""), "%I%M%S%p" if m[3] else "%H%M%S")
        else:
            t = datetime.strptime(m[4], "%H%M") if m[4] else None
    except ValueError:
        return None
    return day, t.hour * 60 + t.minute if t else None


def about(sym, headline, source, publisher):
    """Search feeds match letters, not companies ("spy" finds Spy Kids): keep only items that name the ticker properly."""
    if publisher in ("StockTwits Stream", "Seeking Alpha"):
        return True
    if re.search(rf"(?<![\w.])\$?{re.escape(sym)}(?![\w-])", headline):
        return True
    return len(sym) > 3 and sym.lower() not in headline.lower()


def read_contracts(f):
    """Open interest saved by the scanner: {ticker: metrics}"""
    day = pd.Timestamp(stamp(f.name)[0])
    got = {}
    for occ, c in (json.loads(f.read_text()).get("contracts") or {}).items():
        m = re.match(r"^([A-Z]+)(\d{6})([CP])\d{8}$", occ)
        if m and c.get("open_interest"):
            dte = (pd.Timestamp("20" + m[2]) - day).days
            if 7 <= dte <= 45:                                      # the same slice, whichever scanner version saved it
                g = got.setdefault(m[1], [0.0, 0.0, 0.0])
                g[m[3] == "P"] += c["open_interest"]
                g[2] += c["open_interest"] * (dte <= 21)
    return {s: dict(pc_oi=math.log((p + 50) / (c + 50)), oi_total=math.log(c + p), oi_near=n / (c + p)) for s, (c, p, n) in got.items() if c + p > 0}


def quote_metrics(d):
    """Per-ticker medians from saved contract quotes."""
    d = d.apply(lambda c: pd.to_numeric(c, errors="coerce") if c.name != "sym" else c)
    d = d[(d.bid > 0) & (d.ask > d.bid)]
    if d.empty:
        return {}
    real = d.oi > 0
    d = d.assign(spread=(d.ask - d.bid) / ((d.ask + d.bid) / 2), depth=np.log1p(d.bs + d["as"]), depth_tilt=d.bs / (d.bs + d["as"]).replace(0, np.nan) - 0.5,
                 vol_oi=np.log1p(d.vol / d.oi.where(real)), age=np.log1p(d.age.where(d.age >= 0)))
    d["vco"] = ((d.vol >= d.oi) & real & (d.bs >= 10) & (d["as"] >= 10) & (d.penny > 0)).astype(float)
    g = d.groupby("sym")
    m = g[["spread", "depth", "depth_tilt", "vol_oi"]].median().join(g[["vco"]].mean()).join(g[["age"]].median()).rename(columns={"age": "quote_age"})
    return {s: {k: float(v) for k, v in r.items() if v == v} for s, r in m.iterrows()}


def read_quotes(f):
    """The scanner's tickets CSV or a --record file. Only quotes taken while options were trading count."""
    at = stamp(f.name)
    if at[1] is None or not 585 <= at[1] < 960:
        return {}
    if f.suffix == ".csv":
        d = pd.read_csv(f)
        need = {"ticker": "sym", "bid": "bid", "ask": "ask", "bid_size": "bs", "ask_size": "as", "true_daily_vol": "vol", "open_interest": "oi", "quote_age_sec": "age", "ppind": "penny"}
        if not {"ticker", "bid", "ask"} <= set(d.columns):
            return {}
        d = d.reindex(columns=list(need)).rename(columns=need)
        d["penny"] = d.penny.astype(str).str.lower().eq("true").astype(float)
        return quote_metrics(d)
    d = pd.read_pickle(f)
    day, mins = at
    taken = pd.Timestamp(day) + pd.Timedelta(minutes=mins)
    q = pd.to_datetime(d.quote_time, utc=True, errors="coerce", format="ISO8601").dt.tz_convert("America/New_York").dt.tz_localize(None)
    x = pd.DataFrame(dict(sym=d.sym, bid=d.bid, ask=d.ask, bs=d.bid_size, **{"as": d.ask_size}, vol=d.volume, oi=d.open_interest, age=(taken - q).dt.total_seconds().clip(lower=0), penny=d.penny.eq(True).astype(float)))
    out = quote_metrics(x)
    side = d.contract.str.extract(r"([CP])\d{8}$")[0]
    oi = pd.to_numeric(d.open_interest, errors="coerce").fillna(0)
    for s, g in oi.groupby([d.sym, side]).sum().unstack(fill_value=0).iterrows():
        c, p = g.get("C", 0), g.get("P", 0)
        if c + p > 0:
            out.setdefault(s, {})["pc_oi"] = math.log((p + 50) / (c + 50))
    return out


def read_news(f):
    """Headlines saved in a scanner session file, counted only if published in the two days before the save."""
    day, mins = stamp(f.name)
    saved = load(f)
    d = saved.get("vader_df") if isinstance(saved, dict) else None
    if not isinstance(d, pd.DataFrame) or d.empty or not {"ticker", "media_source", "published_est", "headline", "compound"} <= set(d.columns):
        return {}
    when = pd.to_datetime(d.published_est.astype(str).str.replace(" EST", ""), format="%m/%d/%Y %I:%M %p", errors="coerce")
    now = pd.Timestamp(day) + pd.Timedelta(minutes=mins if mins is not None else 570)
    ok = (when <= now + pd.Timedelta(minutes=5)) & (when >= now - pd.Timedelta(days=2))
    pub = d.publisher if "publisher" in d else pd.Series("", index=d.index)
    ok &= np.array([about(str(s), str(h), str(m), str(p)) for s, h, m, p in zip(d.ticker, d.headline, d.media_source, pub)], dtype=bool)
    out = {}
    for s, g in d[ok].drop_duplicates(["ticker", "headline"]).groupby("ticker"):
        r = out.setdefault(str(s), {})
        for k, names in (("social", SOCIAL), ("press", PRESS)):
            v = pd.to_numeric(g.compound[g.media_source.astype(str).str.startswith(names)], errors="coerce").dropna()
            if len(v):
                r[k], r[k + "_n"] = float(v.sum() / (len(v) + 2)), math.log1p(len(v))
    return out


def saved_history():
    """Everything your scanner and --record have saved, as one table: day, ticker, metrics. Files are read once and remembered."""
    jobs = [(f, read_contracts) for f in CACHE.glob("v*_contract_meta_*.json")] + [(f, read_quotes) for f in LOG.glob("*.pkl")]
    jobs += [(f, read_quotes) for p in ("*tickets*.csv", "market_top60*.csv") for f in Path(".").glob(p)]
    jobs += [(f, read_news) for f in CACHE.glob("*.pkl") if f.name.startswith(SESSIONS)]
    STORE9.mkdir(parents=True, exist_ok=True)
    book = STORE9 / "saved_history.pkl"
    known, bad, fresh = load(book, {}), [], 0
    for f, reader in jobs:
        key = f"{f.parent.name}/{f.name}"
        name = f.name if f.parent.name != LOG.name else "_" + f.name
        if key in known or not stamp(name):
            continue
        try:
            known[key] = (stamp(name), reader.__name__, reader(f if name == f.name else Named(f, name)))
            fresh += 1
        except Exception as e:                                     # a damaged file must not stop the run
            bad.append(f"{f.name} ({type(e).__name__})")
    if fresh:
        save(known, book)
    if bad:
        print(f"  could not read {len(bad)} saved files, first: {bad[0]}")
    rows = {}
    order = {"read_quotes": 1}
    for (day, mins), _, got in sorted(known.values(), key=lambda v: (v[0][0], order.get(v[1], 0), v[0][1] or 0)):
        for s, m in got.items():                                   # the last save of a day wins
            rows.setdefault((pd.Timestamp(day), s), {}).update(m)
    if not rows:
        return pd.DataFrame(columns=list(SAVED), index=pd.MultiIndex.from_tuples([], names=["date", "sym"]))
    H = pd.DataFrame.from_dict(rows, orient="index")
    H.index = pd.MultiIndex.from_tuples(H.index, names=["date", "sym"])
    H = H.reindex(columns=list(SAVED)).astype(float).sort_index()
    if H.oi_total.notna().any():
        H["oi_change"] = H.oi_total.dropna().groupby(level="sym").diff()
    return H


class Named:
    """A recorded file seen under a name that stamp() understands."""

    def __init__(self, f, name):
        self.f, self.name, self.suffix = f, name, f.suffix

    def __fspath__(self):
        return str(self.f)


# ================================================================ history that can be asked for by date
ETFS = set("SPY QQQ IWM DIA GLD SLV TLT HYG XLF XLE XLK XLV SMH SOXX SOXL SOXS TQQQ SQQQ KRE EEM FXI DRAM SCHD IBIT KWEB VOO SPYM".split())


class Slow(RuntimeError):
    """Google asked us to stop for now."""
    wait = 0                                                          # seconds Google asked for, if it said


def google(query, start, end):
    """[(time in New York, headline, publisher)] published from start up to end. Google's RSS search takes dates: after:2024-01-01 before:2024-01-15"""
    q = f"{query} after:{start - timedelta(days=1):%Y-%m-%d} before:{end + timedelta(days=1):%Y-%m-%d}"
    r = None
    for i in range(3):
        try:
            r = requests.get("https://news.google.com/rss/search", params={"q": q, "hl": "en-US", "gl": "US", "ceid": "US:en"}, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
            break
        except requests.RequestException:
            time.sleep(2 ** i)
    if r is None:
        raise Slow("no connection to news.google.com")
    if r.status_code != 200:
        e = Slow(f"HTTP {r.status_code}")
        after = str((getattr(r, "headers", None) or {}).get("Retry-After") or "")
        e.wait = int(after) if after.isdigit() else 0
        raise e
    try:
        root = ET_XML.fromstring(r.content)
    except ET_XML.ParseError:
        raise Slow("a page that is not a news feed")
    out = []
    for it in root.iter("item"):
        title, pub = html.unescape(it.findtext("title") or "").strip(), (it.findtext("source") or "").strip()
        if pub and title.endswith(" - " + pub):
            title = title[:-len(pub) - 3].strip()
        try:
            t = pd.Timestamp(parsedate_to_datetime(it.findtext("pubDate") or "")).tz_convert("America/New_York").tz_localize(None)
        except (TypeError, ValueError):
            continue
        if title and start <= t < end:                              # Google's own date filter is loose; the item's time decides
            out.append((t, title, pub))
    return out


def google_queries(sym):
    """The same searches the scanner makes."""
    return {"press": f"{sym} {'ETF' if sym in ETFS else 'stock'}", "social": f"{sym} (site:reddit.com OR site:stocktwits.com OR reddit OR wallstreetbets OR stocktwits)"}


def google_history(full):
    """Fills cache/ml9/google_<ticker>.pkl, newest dates first. full=False only refreshes the current window."""
    score = make_scorer()
    if score is None:
        print("  Google News skipped: run  pip install vaderSentiment")
        return
    STORE9.mkdir(parents=True, exist_ok=True)
    now = pd.Timestamp(datetime.now(ET).replace(tzinfo=None))
    starts = list(pd.date_range(START, now, freq=f"{GOOGLE_DAYS}D"))[::-1]
    if not full:
        starts = starts[:1 + ((now - starts[0]).days < 3)]           # early in a window, finish the one before it too
    files = {s: STORE9 / f"google_{s}.pkl" for s in TICKERS}
    if not full:
        files = {s: f for s, f in files.items() if f.exists()}
        if not files:
            return
    store = {s: load(f, {"items": {}, "done": {}}) for s, f in files.items()}
    speed = STORE9 / "speed_google.pkl"                              # the speed Google last accepted, remembered between runs
    gap = max(GOOGLE_WAIT, load(speed, GOOGLE_WAIT))
    jobs = [(a, s, kind) for a in starts for s in files for kind in ("press", "social") if store[s]["done"].get((kind, a), a) < min(a + timedelta(days=GOOGLE_DAYS + 1), now - timedelta(hours=3))]
    if full:
        print(f"Google News, {START} to today: {len(jobs):,} requests left, about {len(jobs) * (gap + 0.5) / 3600:.1f} hours. Press Ctrl+C to stop; run it again to continue.", flush=True)
    last, k, fine = time.time(), 0, 0

    def ask(*q):
        nonlocal gap, fine
        for pause in (*GOOGLE_PAUSES, None):
            try:
                got = google(*q)
                fine += 1
                if fine % 300 == 0:
                    gap = max(GOOGLE_WAIT, gap * 0.8)                 # a long quiet stretch: carefully a little faster
                    save(gap, speed)
                return got
            except Slow as e:
                if not full or pause is None:
                    raise
                gap, fine = min(gap * 1.5, 20), 0
                save(gap, speed)
                rest = max(pause * 60, e.wait)
                print(f"  Google said: too many requests ({e}). Waiting {rest / 60:.0f} minutes, then continuing by itself, slower ({gap:.0f}s apart). Everything so far is saved.", flush=True)
                time.sleep(rest)
    try:
        for k, (a, s, kind) in enumerate(jobs, 1):
            for t, title, pub in ask(google_queries(s)[kind], a, a + timedelta(days=GOOGLE_DAYS)):
                if about(s, title, "Google", pub):
                    store[s]["items"].setdefault((kind, title.lower()), (t, round(score(title), 3)))
            store[s]["done"][(kind, a)] = now                        # everything up to this moment is known
            save(store[s], files[s])
            if time.time() - last > 60:
                last = time.time()
                print(f"  {k:,} of {len(jobs):,}, now at {a:%Y-%m-%d}", flush=True)
            time.sleep(gap)
    except Slow as e:
        print(f"  Google stopped answering ({e}) after {k - 1:,} requests. What was downloaded is saved. Run the same command again tomorrow: it continues where it stopped.")
    except KeyboardInterrupt:
        print("  Stopped. What was downloaded is saved; run the same command to continue.")
        if not full:
            raise
    else:
        if full:
            print("  Google News history is complete.")


def by_day(t):
    """The trading day an item counts for: after 4 PM or at a weekend means the next weekday."""
    t = pd.DatetimeIndex(t)
    d = t.normalize() + pd.to_timedelta((t.hour >= 16).astype(int), unit="D")
    return d + pd.to_timedelta(np.select([d.dayofweek == 5, d.dayofweek == 6], [2, 1], 0), unit="D")


def google_panel():
    """day, ticker -> sentiment and number of items over two trading days. Days never downloaded stay empty, not zero."""
    grid, out = pd.bdate_range(START, datetime.now(ET).strftime("%Y-%m-%d")), []
    for f in STORE9.glob("google_*.pkl"):
        g = load(f, None)
        if not g:
            continue
        P = pd.DataFrame(index=grid)
        for kind in ("press", "social"):
            known = np.zeros(len(grid), bool)
            for (k, a), upto in g["done"].items():
                if k == kind:
                    known |= (grid >= a) & (grid < a + timedelta(days=GOOGLE_DAYS)) & (grid <= upto)
            rows = [v for (k, _), v in g["items"].items() if k == kind]
            n = tot = pd.Series(0.0, index=grid)
            if rows:
                day = by_day([r[0] for r in rows])
                v = pd.Series([r[1] for r in rows], index=day).groupby(level=0).agg(["size", "sum"]).reindex(grid, fill_value=0.0)
                n, tot = v["size"].astype(float), v["sum"]
            n, tot = n.rolling(2, min_periods=1).sum(), tot.rolling(2, min_periods=1).sum()
            P[f"g_{kind}"], P[f"g_{kind}_n"] = (tot / (n + 2)).where(known), np.log1p(n).where(known)
        P = P.dropna(how="all")
        P.index = pd.MultiIndex.from_product([P.index, [f.stem[7:]]], names=["date", "sym"])
        out.append(P)
    return pd.concat(out) if out else None


def expired_oi():
    """Last open interest of contracts that have expired, per ticker and expiration. Alpaca keeps one number per contract, its last."""
    f = STORE9 / "expired_oi.pkl"
    have, today = load(f, {}), pd.Timestamp(datetime.now(ET).strftime("%Y-%m-%d"))
    months = pd.date_range(FIRST[:8] + "01", today, freq="MS")

    def one(job):
        sym, m = job
        out, tok = {}, None
        p = {"underlying_symbols": sym, "status": "inactive", "expiration_date_gte": f"{m:%Y-%m-%d}", "expiration_date_lte": f"{min(m + pd.offsets.MonthEnd(0), today - timedelta(days=1)):%Y-%m-%d}", "limit": 10000}
        while True:
            j = get("/v2/options/contracts", dict(p, page_token=tok) if tok else p, base="https://api.alpaca.markets")
            for c in j.get("option_contracts") or []:
                if c.get("open_interest") is not None and (c.get("open_interest_date") or "9") <= c["expiration_date"]:
                    a = out.setdefault(c["expiration_date"], [0.0, 0.0])
                    a[c["type"] == "put"] += float(c["open_interest"])
            tok = j.get("next_page_token")
            if not tok:
                return out
    if not have:                                                    # one question first: does this account get any?
        try:
            first = one(("SPY", months[-2]))
        except Unavailable as e:
            print(f"  open interest of expired contracts: not available ({e})")
            return {}
        if not any(c + p for c, p in first.values()):
            print("  open interest of expired contracts: Alpaca returned none")
            return {}
    todo = [(s, m) for s in TICKERS for m in months if (s, m) not in have and m < today]
    if todo:
        got = parallel("open interest of expired contracts", one, todo, workers=3)
        keep = {k: v for k, v in got.items() if k[1] + pd.offsets.MonthEnd(0) < today - timedelta(days=3)}
        have.update(keep)
        save(have, f)
        have = {**have, **got}
    return have


def oi_panel(have):
    """The put/call balance of the last expired chain, usable from the weekday after expiration, for five weekdays."""
    rows = {}
    for (sym, _), exps in have.items():
        for exp, (c, p) in exps.items():
            if c + p > 0:
                rows[(pd.Timestamp(exp) + pd.offsets.BDay(1), sym)] = (math.log((p + 50) / (c + 50)), math.log(c + p))
    if not rows:
        return None
    d = pd.DataFrame.from_dict(rows, orient="index", columns=["exp_pc_oi", "exp_oi"])
    d.index = pd.MultiIndex.from_tuples(d.index, names=["date", "sym"])
    w = d.unstack("sym").sort_index()
    w = w.reindex(pd.bdate_range(w.index[0], datetime.now(ET).strftime("%Y-%m-%d"))).ffill(limit=4)
    w.index.name = "date"
    return w.stack("sym", future_stack=True).dropna(how="all")


def dated_history(oi=None):
    """Saved scanner files plus everything that could be downloaded by date."""
    parts = [p for p in (saved_history(), google_panel(), oi_panel(load(STORE9 / "expired_oi.pkl", {}) if oi is None else oi)) if p is not None and len(p)]
    if not parts:
        return saved_history()
    H = pd.concat(parts, axis=0)
    return H.groupby(level=["date", "sym"]).first().reindex(columns=list(SAVED)).sort_index()


def check_dates():
    """Asks every source in the scanner for a week about a year ago and prints the dates that really come back."""
    now = datetime.now(ET)
    a = pd.Timestamp(now.strftime("%Y-%m-%d")) - timedelta(days=364)
    a -= timedelta(days=int(a.dayofweek))                            # a Monday
    b, trading = a + timedelta(days=5), "https://api.alpaca.markets"
    A, B, res = f"{a:%Y-%m-%d}", f"{b:%Y-%m-%d}", {}
    print(f"\n=== CAN IT BE PULLED BY DATE? Asking each source for {A} to {B} ===")

    def show(name, fn):
        try:
            when, note = fn()
        except Exception as e:                                        # one refusing site must not stop the table
            when, note = [], str(e)[:110]
        when = sorted(str(w)[:10] for w in when if w)
        inside = [w for w in when if A <= w <= B]
        res[name] = bool(inside)
        print(f"  {'YES' if inside else 'NO ':3s}  {name:38s} " + (f"{len(when):,} rows dated {when[0]} to {when[-1]}" if when else "nothing came back") + (f" | {note}" if note else ""), flush=True)

    first = lambda j, k, s: (j.get(k) or {}).get(s) or []
    t = lambda path, k, s="SPY", **p: lambda: ([r.get("t") or r.get("d") for r in first(get(path, {"symbols": s, "start": A, "end": B, "limit": 1000, **p}), k, s)], "")
    show("Stock daily bars", t("/v2/stocks/bars", "bars", timeframe="1Day", feed="sip"))
    show("Stock 5-minute bars", t("/v2/stocks/bars", "bars", timeframe="5Min", feed="sip"))
    show("Stock auctions", t("/v2/stocks/auctions", "auctions"))
    show("Stock bid/ask", t("/v2/stocks/quotes", "quotes", feed="sip"))
    show("Alpaca (Benzinga) news", lambda: ([n["created_at"] for n in get("/v1beta1/news", {"symbols": "SPY", "start": A, "end": B, "limit": 50}).get("news") or []], ""))
    show("Dividends", lambda: ([d.get("ex_date") for d in (get("/v1/corporate-actions", {"types": "cash_dividend", "start": A, "end": B, "limit": 1000}).get("corporate_actions") or {}).get("cash_dividends") or []], ""))
    chain = []

    def expired():
        j = get("/v2/options/contracts", {"underlying_symbols": "SPY", "status": "inactive", "expiration_date_gte": B, "expiration_date_lte": f"{b + timedelta(days=9):%Y-%m-%d}", "limit": 10000}, base=trading)
        chain.extend(j.get("option_contracts") or [])
        return [c.get("expiration_date") for c in chain], "the contracts themselves"
    try:
        expired()
    except Unavailable as e:
        print(f"  expired contracts: {e}")
    occ = None
    if chain:
        px = first(get("/v2/stocks/bars", {"symbols": "SPY", "start": A, "end": B, "timeframe": "1Day", "feed": "sip"}), "bars", "SPY")
        spot = px[-1]["c"] if px else 0
        occ = min((c for c in chain if c["type"] == "call"), key=lambda c: (abs(float(c["strike_price"]) - spot), c["expiration_date"]))["symbol"]
    if occ:
        print(f"  (option rows use one expired contract: {occ})")
        show("Option price bars", t("/v1beta1/options/bars", "bars", occ, timeframe="1Day"))
        show("Option trades (sweeps, blocks)", t("/v1beta1/options/trades", "trades", occ))
        show("Option bid/ask/size (spread, depth)", t("/v1beta1/options/quotes", "quotes", occ))
        with_oi = [c for c in chain if c.get("open_interest") is not None]
        d = sorted({c.get("open_interest_date") or "" for c in with_oi})
        print(f"  {'YES' if with_oi else 'NO ':3s}  {'Open interest, expired contracts':38s} {len(with_oi):,} of {len(chain):,} have it" + (f", dated {d[0]} to {d[-1]} (one number per contract, its last)" if with_oi else ""))
        res["expired_oi"] = bool(with_oi)
    lo = f"{now + timedelta(days=7):%Y-%m-%d}"
    show("Open interest, listed contracts", lambda: ([c.get("open_interest_date") for c in get("/v2/options/contracts", {"underlying_symbols": "SPY", "status": "active", "expiration_date_gte": lo, "limit": 1000, "start": A, "end": B, "date": A}, base=trading).get("option_contracts") or []], "sent start, end and date"))
    show("Option snapshot (Greeks, IV, quote age)", lambda: ([(s.get("latestQuote") or {}).get("t") for s in (get("/v1beta1/options/snapshots/SPY", {"feed": "opra", "limit": 100, "expiration_date_gte": lo, "start": A, "end": B, "date": A}).get("snapshots") or {}).values()], "sent start, end and date"))
    show("Google News", lambda: ([i[0] for i in google("NVDA stock", a, b)], ""))
    show("Reddit/StockTwits through Google", lambda: ([i[0] for i in google(google_queries("NVDA")["social"], a, b)], ""))
    ua = {"User-Agent": "Mozilla/5.0"}
    try:                                                              # the same browser-style client the scanner uses for these sites
        from curl_cffi import requests as browser
        web = lambda url, **p: browser.get(url, params=p, impersonate="chrome", timeout=20)
    except ImportError:
        print("  (curl_cffi is not installed, so Reddit and similar sites may refuse:  pip install curl_cffi)")
        web = lambda url, **p: requests.get(url, params=p, headers=ua, timeout=20)

    def rss(url, **p):
        r = web(url, **p)
        if r.status_code != 200:
            raise ValueError(f"HTTP {r.status_code}")
        got = []
        for raw in re.findall(r"<(?:pubDate|published|updated)>([^<]+)<", r.text):
            w = pd.to_datetime(raw, utc=True, errors="coerce")
            got.append(None if pd.isna(w) else w)
        return got, "date words sent in the search"

    def yahoo():
        r = web("https://query1.finance.yahoo.com/v1/finance/search", q="NVDA", newsCount=50, quotesCount=1, period1=int(a.timestamp()), period2=int(b.timestamp()))
        if r.status_code != 200:
            raise ValueError(f"HTTP {r.status_code}")
        return [pd.Timestamp(n["providerPublishTime"], unit="s") for n in r.json().get("news") or [] if n.get("providerPublishTime")], "sent start and end"

    def twits():
        url = "https://api.stocktwits.com/api/2/streams/symbol/NVDA.json"
        r = web(url)
        if r.status_code != 200:
            raise ValueError(f"HTTP {r.status_code}")
        m = r.json().get("messages") or []
        old = web(url, max=int(m[-1]["id"] * 0.9))
        got = (old.json().get("messages") or []) if old.status_code == 200 else []
        return [x["created_at"] for x in got], "asked for much older message numbers; any past date here means it can be paged back"
    show("Yahoo Finance search", yahoo)
    show("Bing News", lambda: rss("https://www.bing.com/news/search", q=f"NVDA stock after:{A} before:{B}", format="rss"))
    show("Seeking Alpha feed", lambda: rss("https://seekingalpha.com/api/sa/combined/NVDA.xml"))
    show("Reddit search feed", lambda: rss("https://www.reddit.com/r/options/search.rss", q=f"NVDA after:{A} before:{B}", restrict_sr="on", sort="new", limit=100))
    show("StockTwits stream", twits)
    print("Paste this whole table back to me.")
    return res


def show_history(H):
    print(f"\n=== HISTORY BY DATE AND FROM YOUR SAVED FILES (each metric needs {MIN_SAVED_DAYS} trading days before it can be tested) ===")
    if H.empty:
        print("  Nothing found yet. Run  python ml_v10.py --news-history  once, and  python ml_v10.py --record  every trading day.")
        return
    days = H.index.get_level_values("date")
    print(f"  {days.min():%Y-%m-%d} to {days.max():%Y-%m-%d}, {H.index.get_level_values('sym').nunique()} tickers")
    for k, name in SAVED.items():
        n = days[H[k].notna()]
        n = n[n.dayofweek < 5].nunique()
        print(f"  {name:46s} {n:4d} days   " + ("ready to test" if n >= MIN_SAVED_DAYS else f"{MIN_SAVED_DAYS - n} more needed"))
    if H.spread.notna().any():
        print(f"  Your real option spreads: typical {H.spread.median():.1%} (the option test assumes {SPREAD:.0%})")


def try_saved(X, H):
    """Do these metrics improve the move-size forecast on later dates? Each source is tested by itself. Returns {ticker: adjustment} from those that pass."""
    show_history(H)
    dates = np.sort(X.date.unique())
    if H.empty:
        return {}
    T = H.reset_index()
    at = np.searchsorted(dates, T.date.to_numpy().astype(dates.dtype))      # a weekend save counts for the next trading day
    T = T[at < len(dates)].assign(date=dates[at[at < len(dates)]]).groupby(["date", "sym"], as_index=False).last()
    ready = [k for k in SAVED if T.date[T[k].notna()].nunique() >= MIN_SAVED_DAYS]
    if not ready:
        return {}
    T[ready] = T[ready] - T.groupby("date")[ready].transform("median")       # each ticker against that day's typical ticker
    o = load(OOF_FILE)
    D = o.merge(X[["date", "sym", "fv"]], on=["date", "sym"]).merge(T[["date", "sym"] + ready], on=["date", "sym"])
    D["miss"] = D.fv - np.log(D[f"vol{HORIZON}"] / 252 ** 0.5)
    D = D.dropna(subset=["miss"])
    model = lambda: make_pipeline(SimpleImputer(strategy="constant", fill_value=0.0), StandardScaler(), Ridge(200))

    def usable(cols):
        d = D.dropna(subset=cols, how="all").copy()
        d["miss"] -= d.groupby("date").miss.transform("median")
        return d
    passed, left = [], list(ready)
    for name, starts in GROUPS.items():
        cols = [k for k in left if k.startswith(starts)]
        left = [k for k in left if k not in cols]
        if not cols:
            continue
        d, parts = usable(cols), []
        days = np.sort(d.date.unique())
        for i in range(60, len(days), 10):
            tr, te = d[d.date <= days[i - HORIZON - 1]], d[d.date.isin(days[i:i + 10])]
            if len(tr) >= 300:
                fix = model().fit(tr[cols], tr.miss).predict(te[cols])
                parts.append(pd.Series((te.miss ** 2 - (te.miss - fix) ** 2).to_numpy(), index=te.date.to_numpy()))
        if not parts:
            print(f"  {name}: not enough finished forecasts to test yet.")
            continue
        g = pd.concat(parts).groupby(level=0).mean()
        b = g.groupby(np.arange(len(g)) // 10).mean()                         # ten-day blocks, because five-day results overlap
        t = float(b.mean() / (b.std() / math.sqrt(len(b)))) if len(b) >= 5 and b.std() > 0 else 0.0
        used = t > 2.5
        print(f"  {name}: fair test on {len(g)} later days: t {t:+.1f} -> " + ("improves the move-size forecast: USED" if used else "no proven improvement: NOT used"))
        passed += cols if used else []
    if not passed:
        return {}
    d, now = usable(passed), T[T.date == dates[-1]].dropna(subset=passed, how="all")
    return dict(zip(now.sym, np.exp(np.clip(model().fit(d[passed], d.miss).predict(now[passed]), -0.3, 0.3)))) if len(now) else {}


def compare_bars():
    """The stock test twice, with 15- and 5-minute history: same tickers, same days, same model. Saves no forecasts."""
    global OOF_FILE
    P, x = gather()
    keep, got, fv = OOF_FILE, {}, None
    try:
        for size in (15, 5):
            print(f"\nTesting with {size}-minute history...", flush=True)
            y = x if size == HISTORY_BARS else {**x, **intraday_frames(P["close"], size)}
            X, fe = make_table(P, y)
            OOF_FILE = STORE9 / f"compare_{size}.pkl"
            test_stock(X, fe)
            got[size] = load(OOF_FILE).set_index(["date", "sym"])
            fv = X.set_index(["date", "sym"])[[f"fv{k}" for k in HOLDS]]
    finally:
        OOF_FILE = keep
    both = got[15].index.intersection(got[5].index)
    print(f"\n=== 5-MINUTE OR 15-MINUTE HISTORY? ({len(both):,} forecasts on unseen dates) ===\n  {'move size over':16s} {'15-minute':>10s} {'5-minute':>10s}   5-minute is")
    t = {}
    for k in HOLDS:
        real, miss = fv.loc[both, f"fv{k}"], {}
        for size in (15, 5):
            e = real - np.log(got[size].loc[both, f"vol{k}"] / 252 ** 0.5)
            miss[size] = (e - e.mean()).dropna()
        gain = miss[15] ** 2 - miss[5] ** 2
        m = gain.groupby(gain.index.get_level_values(0).to_period("Q")).mean()               # by quarter, because long holds overlap
        t[k] = float(m.mean() / (m.std() / math.sqrt(len(m)))) if len(m) > 3 and m.std() > 0 else 0.0
        r2 = {z: 1 - float((e ** 2).sum() / ((real - real.mean()) ** 2).sum()) for z, e in miss.items()}
        print(f"  {k:2d} day{'s' if k > 1 else ' '}          {r2[15]:10.1%} {r2[5]:10.1%}   " + ("better" if t[k] > 2 else "worse" if t[k] < -2 else "no clear difference") + f" (t {t[k]:+.1f})")
    long = [t[k] for k in (5, 10, 20)]                                # the lengths the option trades use
    better = sum(v > 2 for v in long) >= 2 and min(long) > 0
    print("  -> " + ("USE 5: set HISTORY_BARS = 5 near the top of ml_v10.py, then run  python ml_v10.py --retest" if better else "KEEP 15: 5-minute history is not clearly better. Leave HISTORY_BARS = 15"))
    return t


def part_a(retest):
    P, x = gather()
    X, fe = make_table(P, x)
    print(f"  {X.sym.nunique()} tickers, {len(X):,} rows, {len(fe)} inputs, {str(X.date.min())[:10]} to {str(X.date.max())[:10]}.", flush=True)
    per = X.groupby("sym").size()
    print(f"  Training days per ticker: typical {int(per.median()):,}, most {int(per.max()):,}, fewest {int(per.min()):,}. Testing...", flush=True)
    old = (load(MODEL_FILE) or {}).get("test")
    fresh = old and not retest and OOF_FILE.exists() and time.time() - old["tested_at"] < RETEST_DAYS * 86400 and old["features"] == fe and old.get("bars", 15) == HISTORY_BARS
    t = old if fresh else test_stock(X, fe)
    report_stock(t)
    google_history(False)
    extra = try_saved(X, dated_history(expired_oi()))
    m = fit_stock(X, fe)
    live = X[X.date == X.date.max()].copy()
    v, p, _ = predict_stock(m, live, fe)
    out = {s: dict(vol={k: float(np.exp(v[k][i]) * t["scale"][k] * 252 ** 0.5 * extra.get(s, 1.0)) for k in HOLDS}, day=float(np.exp(v[HORIZON][i])), up=odds(float(p[i]), t), days=int(live.days.iloc[i]))
           for i, s in enumerate(live.sym)}
    save(dict(last_bar=str(X.date.max())[:10], horizon=HORIZON, test=t, vol_ok=t["vol_ok"], dir_ok=t["dir_ok"] or t["dir_sure_ok"], tickers=out, untracked=x["untracked"]), MODEL_FILE)
    print(f"Saved forecasts for {len(out)} tickers -> {MODEL_FILE}", flush=True)
    return P, x, X, fe


# ================================================================ PART B: option contracts
def option_bars(job):
    """{contract: [(date, time, open, high, low, close, volume)]}, saved to disk."""
    frame, start, end, syms = job
    f = STORE / (hashlib.md5(repr(job).encode()).hexdigest() + ".pkl")
    if f.exists():
        with open(f, "rb") as fh:
            return pickle.load(fh)
    raw = pages("/v1beta1/options/bars", {"symbols": ",".join(syms), "timeframe": frame, "start": start, "end": end, "limit": 10000})
    out = {s: [(*et(b["t"]), b["o"], b["h"], b["l"], b["c"], b["v"]) for b in sorted(bars, key=lambda x: x["t"])] for s, bars in raw.items()}
    tmp = f.with_suffix(f".{os.getpid()}.tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(out, fh)
    os.replace(tmp, f)
    return out


def run_jobs(name, jobs):
    t0, done, last = time.time(), 0, 0.0
    with ThreadPoolExecutor(8) as ex:
        for i in range(0, len(jobs), 64):                           # small batches, so saved files do not pile up in memory
            for job, res in zip(jobs[i:i + 64], ex.map(option_bars, jobs[i:i + 64])):
                done += 1
                if time.time() - last > 15 or done == len(jobs):
                    last = time.time()
                    print(f"  {name}: {done:,} of {len(jobs):,} ({last - t0:.0f}s)", flush=True)
                yield job, res


def closes(adjust):
    raw = pages("/v2/stocks/bars", {"symbols": ",".join(TICKERS), "timeframe": "1Day", "start": FIRST, "limit": 10000, "feed": "sip", "adjustment": adjust})
    return {s: {b["t"][:10]: b["c"] for b in bars} for s, bars in raw.items()}


def cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def bs(S, K, T, v, call):
    if T <= 0 or v <= 0:
        return max(0.0, S - K if call else K - S)
    q = v * math.sqrt(T)
    d = (math.log(S / K) + (RATE + v * v / 2) * T) / q
    D = K * math.exp(-RATE * T)
    return S * cdf(d) - D * cdf(d - q) if call else D * cdf(q - d) - S * cdf(-d)


def implied(px, S, K, T, call):
    lo, hi = 0.03, 4.0
    if not bs(S, K, T, lo, call) < px < bs(S, K, T, hi, call):
        return None
    for _ in range(40):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if bs(S, K, T, m, call) < px else (lo, m)
    return (lo + hi) / 2


def vol_for(vols, days):
    ks = sorted(vols)
    if days <= ks[0]:
        return vols[ks[0]]
    if days >= ks[-1]:
        return vols[ks[-1]]
    return float(np.sqrt(np.interp(days, ks, [vols[k] ** 2 * k for k in ks]) / days))


def half(x):
    return max(0.015, x * SPREAD / 2)


def expirations(day):
    """About 14, 28 and 42 days out (Fridays), or the monthly when the 42-day one is not a monthly."""
    d0 = pd.Timestamp(day)
    fri = [d0 + timedelta(days=n) for n in range(min_dte, max_dte + 1) if (d0 + timedelta(days=n)).weekday() == 4]
    out = {min(fri, key=lambda e: abs((e - d0).days - n)) for n in (14, 28, 42)}
    out |= {e for e in fri if 15 <= e.day <= 21 and (e - d0).days > 30}
    return sorted(out)


def candidates(px, days, signal, fc):
    dayset, out = set(days), {}
    for day in signal:
        for e in expirations(day):
            exp = e if e.strftime("%Y-%m-%d") in dayset else e - timedelta(days=1)      # Good Friday etc.
            x = exp.strftime("%Y-%m-%d")
            if x > days[-1] or x not in dayset:
                continue
            T = ((exp - pd.Timestamp(day)).days) / 365
            for s in TICKERS:
                S, v = px.get(s, {}).get(day), fc.get((day, s))
                if S is None or v is None or S < min_stock_price:
                    continue
                vol = vol_for(v, T * 252)
                step = 0.5 if S < 30 else 1 if S < 100 else 2.5 if S < 250 else 5
                for K in (round(i * step, 2) for i in range(int(S * 0.75 / step), int(S * 1.25 / step) + 1)):
                    if step == 2.5 and K % 5 and S > 175:
                        continue
                    for call in (True, False):
                        if option_filter != "ALL" and option_filter != ("CALL" if call else "PUT"):
                            continue
                        if not min_contract_price * 0.4 <= bs(S, K, T, vol, call) <= budget_cap / 100 * 2:   # cannot be near the price range
                            continue
                        occ = f"{s}{exp:%y%m%d}{'C' if call else 'P'}{int(round(K * 1000)):08d}"
                        out[(day, occ)] = dict(day=day, sym=s, spot=S, strike=K, call=call, exp=x)
    return out


def trade(c, bars, days, pos, px, split, vols):
    day, S, K, call, exp, sym = c["day"], c["spot"], c["strike"], c["call"], c["exp"], c["sym"]
    today = [b for b in bars if b[0] == day and b[1] < "16:00"]
    if not today or today[-1][1] < "15:30":            # last trade must be near the close to compare with the stock's close
        return []
    mid = today[-1][5]
    if not min_contract_price <= mid <= budget_cap / 100:
        return []
    i0, i1 = pos[day], pos[exp]
    n = i1 - i0
    if n < 3:
        return []
    window = days[i0:i1 + 1]
    adj = [split[sym].get(d, np.nan) / px[sym].get(d, np.nan) for d in window]
    if not np.isfinite(adj).all() or max(adj) / min(adj) > 1.02:
        return []                                      # stock split: the contract's symbol and size change
    T = n / 252
    iv = implied(mid, S, K, T, call)
    if iv is None:
        return []
    path = [b for b in bars if day < b[0] < exp and "09:30" <= b[1] < "16:00"]
    start = [k for k, b in enumerate(path) if b[0] == days[i0 + 1] and "10:00" <= b[1] <= "11:30"]
    if not start:
        return []                                      # nothing traded in the entry window: no fill
    path = path[start[0]:]
    buy = path[0][2] + half(path[0][2])
    if buy * 100 > budget_cap:
        return []
    row = dict(day=day, sym=sym, type="CALL" if call else "PUT", strike=K, exp=exp, dte=(pd.Timestamp(exp) - pd.Timestamp(day)).days,
               iv=iv, forecast=vol_for(vols, n), buy=buy)
    out = []
    for plan, (share, tgt, stp) in PLANS.items():
        last = days[min(i0 + max(2, int(round(n * share))), i1 - 1)]
        sell = None
        got = None
        for k, b in enumerate(path):
            if b[0] > last or (b[0] == last and b[1] > "14:00"):
                break
            got = b
            o, h, lo_ = b[2] - half(b[2]), b[3] - half(b[3]), b[4] - half(b[4])
            if k and stp and o <= buy * stp or k and tgt and o >= buy * tgt:
                sell = o                               # gapped through: filled at the open
            elif stp and lo_ <= buy * stp:
                sell = buy * stp                       # also when the target was touched in the same bar
            elif tgt and h >= buy * tgt:
                sell = buy * tgt
            if sell is not None:
                last = b[0]
                break
        if sell is None:
            q = got[5]
            if got[0] != last:                         # no trade on the exit day: never use a stale high price
                q = min(q, bs(px[sym][last], K, (i1 - pos[last]) / 252, iv, call))
            sell = max(0.0, q - half(q))
        pnl = (sell - buy) * 100 - FEES
        out.append(dict(row, plan=plan, exit=last, sell=sell, pnl=pnl, roi=pnl / (buy * 100)))
    return out


def collect():
    """Downloads (or reloads from disk) everything. Returns shared data, the signal-day option chain, and a stream of (contract, bars)."""
    # contracts are pre-selected with ML 7's saved forecasts when present, so earlier downloads are reused
    f = load(CACHE / "ml_v7_past_forecasts.pkl")
    if f is None or "vol5" not in f:
        f = load(CACHE / "ml_v9_past_forecasts.pkl")
    if f is None:
        f = load(OOF_FILE)
    f = f[f.date >= FIRST]
    ks = [int(c[3:]) for c in f.columns if c.startswith("vol") and c[3:].isdigit()]
    fc = {(d, s): dict(zip(ks, v)) for d, s, v in zip(f.date.dt.strftime("%Y-%m-%d"), f.sym, f[[f"vol{k}" for k in ks]].to_numpy())}
    px, split = closes("raw"), closes("split")
    days = sorted(set().union(*[set(v) for v in px.values()]))[:-1]      # the last day may be unfinished
    pos = {d: i for i, d in enumerate(days)}
    s = pd.Series(days, index=pd.to_datetime(days))
    weekly = s.groupby(s.index.to_period("W")).last().tolist()           # the exam uses these days only, so trades are not counted five times
    signal = days if OPTION_DAYS == "all" else weekly
    cands = candidates(px, days, signal, fc)
    by = {}
    for day, occ in cands:
        by.setdefault(day, []).append(occ)
    nxt = lambda d: (pd.Timestamp(d) + timedelta(days=1)).strftime("%Y-%m-%d")
    jobs = [("1Day", d, nxt(d), tuple(o[i:i + 100])) for d, o in by.items() for i in range(0, len(o), 100)]
    print(f"Part 1 of 2: which of {len(cands):,} possible contracts really traded, {len(signal)} days, {days[0]} to {days[-1]}")
    live, chain = [], []
    for job, res in run_jobs("checked", jobs):
        for occ, bars in res.items():
            for b in bars:
                if b[0] == job[1]:
                    chain.append((job[1], occ, b[5], b[6]))
                if b[0] == job[1] and b[6] >= MIN_VOLUME and min_contract_price * 0.9 <= b[5] <= budget_cap / 100 * 1.1:
                    c = cands[(job[1], occ)]
                    live.append((job[1], c["sym"], c["exp"], c["call"], -b[6], occ))
    live = pd.DataFrame(live, columns=["day", "sym", "exp", "call", "v", "occ"])
    if live.empty:
        raise SystemExit("No past option prices came back. Check that your Alpaca plan includes historical options data.")
    live = live.sort_values(["day", "sym", "exp", "call", "v", "occ"]).groupby(["day", "sym", "exp", "call"]).head(3)       # the 3 busiest of each
    jobs = []
    for (day, exp), g in live.groupby(["day", "exp"]):
        o = g.occ.tolist()
        jobs += [("30Min", day, exp, tuple(o[i:i + 40])) for i in range(0, len(o), 40)]
    print(f"Part 2 of 2: price history of {len(live):,} contracts")

    def stream():
        for job, res in run_jobs("downloaded", jobs):
            for occ, bars in res.items():
                yield occ, cands[(job[1], occ)], bars

    return dict(px=px, split=split, days=days, pos=pos, fc=fc, cands=cands, chain=chain, weekly=set(weekly)), stream()


def greeks(S, K, T, v, call):
    q = v * math.sqrt(T)
    d1 = (math.log(S / K) + (RATE + v * v / 2) * T) / q
    d2, pdf = d1 - q, math.exp(-d1 * d1 / 2) / math.sqrt(2 * math.pi)
    disc = K * math.exp(-RATE * T)
    delta = cdf(d1) if call else cdf(d1) - 1
    theta = -S * pdf * v / (2 * math.sqrt(T)) - (RATE * disc * cdf(d2) if call else -RATE * disc * cdf(-d2))
    rho = T * disc * (cdf(d2) if call else -cdf(-d2))
    return delta, pdf / (S * q), theta / 252, S * pdf * math.sqrt(T) / 100, rho / 100


def black_scholes(S, K, T, mid, ml7, yz, call):
    """Fair price vs market price, and the model's odds, using forecast volatility instead of the market's own."""
    def prob(level):                                   # chance the stock ends beyond this level
        d2 = (math.log(S / level) + (RATE - ml7 * ml7 / 2) * T) / (ml7 * math.sqrt(T))
        return cdf(d2) if call else cdf(-d2)
    fair = lambda v: math.log(max(bs(S, K, T, v, call), 0.01) / mid)
    even = K + mid if call else max(K - mid, 0.01)
    return dict(bs_vs_price=fair(ml7), bs_vs_price_yz=fair(yz) if yz and yz > 0 else float("nan"), bs_prob_itm=prob(K), bs_prob_profit=prob(even))


def chain_signals(x):
    """Per stock and expiration on each signal day: typical IV, call/put IV gap, near/far gap, put/call volume, IV rank."""
    rows = []
    for day, occ, close, vol in x["chain"]:
        c = x["cands"][(day, occ)]
        n = x["pos"][c["exp"]] - x["pos"][day]
        if vol < 5 or n < 2:
            continue
        iv = implied(close, c["spot"], c["strike"], n / 252, c["call"])
        if iv:
            rows.append((day, c["sym"], c["exp"], c["call"], iv, vol))
    d = pd.DataFrame(rows, columns=["day", "sym", "exp", "call", "iv", "vol"])
    e = d.groupby(["day", "sym", "exp"]).agg(chain_iv=("iv", "median")).join(
        d.pivot_table(index=["day", "sym", "exp"], columns="call", values="iv", aggfunc="median").reindex(columns=[False, True]).rename(columns={False: "p", True: "c"}))
    e["put_call_iv"] = np.log(e.p / e.c)
    e = e.reset_index().sort_values(["day", "sym", "exp"])
    g = e.groupby(["day", "sym"]).chain_iv
    e["near_far_iv"] = np.log(g.transform("first") / g.transform("last"))
    w = d.groupby(["day", "sym"]).apply(lambda z: pd.Series(dict(
        put_call_volume=math.log((z.vol[~z.call.astype(bool)].sum() + 50) / (z.vol[z.call.astype(bool)].sum() + 50)), stock_iv=z.iv.median())), include_groups=False).reset_index()
    w["iv_rank"] = w.sort_values("day").groupby("sym").stock_iv.transform(lambda z: z.rolling(*((135, 45) if OPTION_DAYS == "all" else (27, 9))).rank(pct=True))
    return e.set_index(["day", "sym", "exp"])[["chain_iv", "put_call_iv", "near_far_iv"]].to_dict("index"), w.set_index(["day", "sym"]).to_dict("index")


def option_trades(job):
    """Unusual option activity on the signal day, from every trade: dollars, sweeps, blocks, multi-leg share, up-tick buying."""
    day, syms, cond = job
    f = STORE9 / ("uoa_" + hashlib.md5(repr((day, syms)).encode()).hexdigest() + ".pkl")
    out = load(f)
    if out is not None:
        return out
    acc, tok, words, kind = {}, None, dict(cond), {}
    p = {"symbols": ",".join(syms), "start": day, "end": (pd.Timestamp(day) + timedelta(days=1)).strftime("%Y-%m-%d"), "limit": 10000}
    while True:
        j = get("/v1beta1/options/trades", dict(p, page_token=tok) if tok else p)
        for s, tr in (j.get("trades") or {}).items():
            a = acc.setdefault(s, [0.0, 0, 0, 0.0, 0.0, 0, 0, 0.0, 0])       # dollars, sweeps, trades, multi-leg $, signed $, size, blocks, last price, last sign
            for q in tr:
                usd, c = q["p"] * q["s"] * 100, q.get("c") or ""
                c = tuple(c) if isinstance(c, list) else (c,)
                if c not in kind:
                    desc = " ".join(words.get(k, "") for k in c)
                    kind[c] = any(w in desc for w in ("spread", "straddle", "combo", "multi")), any(w in desc for w in ("intermarket", "sweep", "iso"))
                multi, sweep = kind[c]
                a[2] += 1
                a[5] += q["s"]
                sign = 1 if q["p"] > a[7] else -1 if q["p"] < a[7] else a[8]
                if a[7]:
                    a[4] += sign * usd
                a[7], a[8] = q["p"], sign
                if multi:
                    a[3] += usd
                    continue
                a[0] += usd
                a[1] += bool(sweep and (q["s"] >= 25 or usd >= 25000))
                a[6] += usd >= 50000
        tok = j.get("next_page_token")
        if not tok:
            break
    out = {s: tuple(a[:7]) for s, a in acc.items()}
    save(out, f)
    return out


def morning_quotes(need):
    """The stock's best bid and ask at 10:00 AM on each entry day."""
    f = STORE9 / "nbbo.pkl"
    have = load(f, {})

    def one(k):
        s, d = k
        t = pd.Timestamp(f"{d} 10:00", tz="America/New_York").tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
        q = (get("/v2/stocks/quotes", {"symbols": s, "start": t, "limit": 1, "feed": "sip"}).get("quotes") or {}).get(s) or [{}]
        return q[0].get("bp", 0), q[0].get("ap", 0), q[0].get("bs", 0), q[0].get("as", 0)
    todo = [k for k in need if k not in have]
    if todo:
        have.update(parallel("stock bid/ask at entry", one, todo))
        save(have, f)
    return have


OPTION = ["iv", "delta", "gamma_move", "theta_pct", "vega_pct", "rho_pct", "z", "touch", "otm_pct", "breakeven_pct", "dte", "log_price", "log_volume", "vs_opt_vwap", "opt_range",
          "iv_vs_ml7", "iv_vs_ml9", "iv_vs_yz", "iv_vs_chain", "iv_rank", "put_call_iv", "near_far_iv", "put_call_volume", "bs_vs_price", "bs_vs_price_yz", "bs_prob_itm", "bs_prob_profit", "blend_edge", "blend_odds", "blend_iv",
          "uoa_usd", "uoa_sweeps", "uoa_blocks", "uoa_multileg", "uoa_buying", "opt_trade_size", "earnings_inside", "exdiv_inside", "flow_agrees"]
MORNING = ["m_checks", "m_gap", "m_pm_range", "m_pm_volume", "m_orb", "m_orb_range", "m_vs_vwap", "m_rvol", "m_spy", "m_qqq", "m_trigger", "m_news", "m_vader", "m_nbbo_spread", "m_nbbo_imbalance"]


def build_contracts(P, x, X, fe):
    c9, contracts = collect()
    days, pos = c9["days"], c9["pos"]
    kept = []
    for occ, c, bars in contracts:
        r = trade(c, bars, days, pos, c9["px"], c9["split"], c9["fc"][(c["day"], c["sym"])])
        if r:
            today = [b for b in bars if b[0] == c["day"] and b[1] < "16:00"]
            kept.append((occ, c, r, today))
    if not kept:
        raise SystemExit("No contract had enough trades to learn from.")
    print("Building contract signals...", flush=True)
    by_exp, by_stock = chain_signals(c9)
    uoa = {}
    if USE_OPTION_TRADES:
        try:
            cond = tuple(sorted((str(k), str(v).lower()) for k, v in get("/v1beta1/options/meta/conditions/trade", {}).items()))
            per = {}
            for occ, c, _, _ in kept:
                per.setdefault(c["day"], set()).add(occ)
            jobs = [(d, tuple(sorted(o)[i:i + 25]), cond) for d, o in per.items() for i in range(0, len(o), 25)]
            for (d, _, _), part in parallel("past option trades (sweeps, blocks)", option_trades, jobs).items():
                uoa.update({(d, s): v for s, v in part.items()})
        except Unavailable as e:
            print(f"  option trades skipped: {e}")
    nxt = {d: days[pos[d] + 1] for d in {c["day"] for _, c, _, _ in kept}}
    nbbo = morning_quotes(sorted({(c["sym"], nxt[c["day"]]) for _, c, _, _ in kept}))
    oof = load(OOF_FILE)
    oof = oof[oof.date >= FIRST]
    ml9 = {(d, s): (dict(zip(HOLDS, v)), u) for d, s, v, u in zip(oof.date.dt.strftime("%Y-%m-%d"), oof.sym, oof[[f"vol{k}" for k in HOLDS]].to_numpy(), oof.dp)}
    old = load(CACHE / "ml_v9_past_forecasts.pkl")
    old = {} if old is None else {(d, s): dict(zip(HOLDS, v)) for d, s, v in zip(old.date.dt.strftime("%Y-%m-%d"), old.sym, old[[f"vol{k}" for k in HOLDS]].to_numpy())}
    dv2 = day_vol(P) ** 2
    dv2.index = dv2.index.strftime("%Y-%m-%d")
    where = {d: i for i, d in enumerate(dv2.index)}
    dv2 = {s: dv2[s].to_numpy() for s in dv2.columns}
    S = X[(X.date >= FIRST) & X.sym.isin(TICKERS)]
    stock = {(d, s): row for d, s, row in zip(S.date.dt.strftime("%Y-%m-%d"), S.sym, S[fe].to_numpy())}
    morn = morning_signals(P, x)
    signed = np.array([f in SIGNED for f in fe])
    nan, rows, facts, col = float("nan"), [], [], {}
    for occ, c, res, today in kept:
        day, sym, S0, K, call = c["day"], c["sym"], c["spot"], c["strike"], c["call"]
        s = stock.get((day, sym))
        if s is None or (day, sym) not in ml9:
            continue                                               # untracked ticker or no forecast yet
        mid, vol = today[-1][5], sum(b[6] for b in today)
        n = pos[c["exp"]] - pos[day]
        T, sgn = n / 252, 1 if call else -1
        iv, ml7 = res[0]["iv"], res[0]["forecast"]
        v9, up = vol_for(ml9[(day, sym)][0], n), ml9[(day, sym)][1]
        st = dict(zip(fe, s))
        yz = math.exp(st["yz"]) if st.get("yz", nan) == st.get("yz", nan) else nan
        de, ga, th, ve, rh = greeks(S0, K, T, iv, call)
        ce, cs, u = by_exp.get((day, sym, c["exp"]), {}), by_stock.get((day, sym), {}), uoa.get((day, occ))
        dte, m = res[0]["dte"], morn.get((sym, nxt[day]), {})
        q = nbbo.get((sym, nxt[day])) or (0, 0, 0, 0)
        early = st.get("to_earn", nan)
        f = dict(
            iv=iv, delta=abs(de), gamma_move=ga * (S0 * iv / 252 ** 0.5) ** 2 / mid, theta_pct=th / mid, vega_pct=ve / mid, rho_pct=abs(rh) / mid,
            z=sgn * math.log(K / S0) / (iv * T ** 0.5), touch=min(1.0, 2 * cdf(-abs(math.log(K / S0)) / (iv * T ** 0.5))), otm_pct=sgn * (K / S0 - 1),
            breakeven_pct=sgn * ((K + sgn * mid) / S0 - 1) / (v9 * T ** 0.5), log_price=math.log(mid), log_volume=math.log(vol),
            vs_opt_vwap=math.log(mid / (sum(b[5] * b[6] for b in today) / vol)), opt_range=math.log(max(b[3] for b in today) / max(min(b[4] for b in today), 0.01)),
            iv_vs_ml7=math.log(iv / ml7), iv_vs_ml9=math.log(iv / v9), iv_vs_yz=math.log(iv / yz) if yz == yz else nan, iv_vs_chain=math.log(iv / ce["chain_iv"]) if ce else nan,
            iv_rank=cs.get("iv_rank", nan), put_call_iv=sgn * ce.get("put_call_iv", nan), near_far_iv=ce.get("near_far_iv", nan), put_call_volume=sgn * cs.get("put_call_volume", nan),
            uoa_usd=math.log1p(u[0]) if u else nan, uoa_sweeps=math.log1p(u[1]) if u else nan, uoa_blocks=math.log1p(u[6]) if u else nan,
            uoa_multileg=u[3] / (u[0] + u[3] + 1) if u else nan, uoa_buying=u[4] / (u[0] + u[3] + 1) if u else nan, opt_trade_size=math.log(u[5] / u[2]) if u and u[2] else nan,
            earnings_inside=float(early <= dte) if early == early else 0.0, exdiv_inside=float(call and st.get("to_exdiv", 60) <= dte),
            call=float(call), ml9_vol=v9, ml9_up=sgn * (up - 0.5),
            m_nbbo_spread=math.log(q[1] / q[0]) if q[1] > q[0] > 0 else nan, m_nbbo_imbalance=sgn * (q[2] / (q[2] + q[3]) - 0.5) if q[2] + q[3] else nan)
        f.update(black_scholes(S0, K, T, mid, v9, yz, call))
        f.update({k: v * sgn if k in ("m_gap", "m_orb", "m_vs_vwap", "m_spy", "m_qqq", "m_vader") else v for k, v in m.items() if k not in ("up_trigger", "down_trigger")})
        q0 = where.get(day)
        ahead = dv2[sym][q0 + 1:q0 + 1 + n] if q0 is not None else []
        # what really happened, for teaching only: never an input
        f["real_vol"] = math.log(float(np.mean(ahead)) * 252) / 2 if len(ahead) == n and np.isfinite(ahead).all() and np.mean(ahead) > 0 else nan
        f["left"], f["spot"] = n, S0
        f["old_edge"] = math.log(vol_for(old[(day, sym)], n) / iv) if (day, sym) in old else nan
        f["chain_iv"] = ce.get("chain_iv", iv)
        f["m_trigger"] = m.get("up_trigger" if call else "down_trigger", nan)
        # the scanner's own verdicts, rebuilt for the past date: 6 of the 7 checks (the 7th needs the option's bid/ask) and options flow for or against the trade
        rs = (st.get("rsi", 0) + 0.5) * 100
        checks = [f["m_trigger"] >= 0, f.get("m_vs_vwap", nan) >= 0, f.get("m_spy", nan) >= 0, f.get("m_qqq", nan) >= 0, m.get("m_rvol", nan) >= math.log(1.2), rs <= 70 if call else rs >= 30]
        f["m_checks"] = float(sum(checks)) if m else nan
        pc = cs.get("put_call_volume", nan)
        f["flow_agrees"] = sgn * (1.0 if pc <= math.log(0.70) else -1.0 if pc >= math.log(1.15) else 0.0) if pc == pc else nan
        f.update({"s_" + k: v for k, v in zip(fe, np.where(signed, s * sgn, s))})
        v = np.full(len(fe) + 120, np.nan, dtype="float32")                   # one compact row per contract: every day would not fit in memory otherwise
        for k, u in f.items():
            v[col.setdefault(k, len(col))] = u
        rows += [dict(r, contract=occ, done=c["exp"], weekly=day in c9["weekly"], fact=len(facts)) for r in res]
        facts.append(v)
    if not rows:
        raise SystemExit("No contract could be matched with a stock forecast.")
    r = pd.DataFrame(rows)
    for k in ("contract", "sym", "exp", "type", "plan", "done", "day", "exit"):
        r[k] = r[k].map({v: v for v in r[k].unique()})               # one copy of each text, not one per row
    f = np.vstack(facts)[:, :len(col)]
    rows, facts, kept, contracts = None, None, None, None
    f[~np.isfinite(f)] = np.nan
    t = pd.concat([r.drop(columns=[k for k in r if k in col] + ["fact"]), pd.DataFrame(f[r.fact.to_numpy()], columns=list(col))], axis=1)
    for k in OPTION + MORNING:
        if k not in t:
            t[k] = np.nan
    return t


def morning_signals(P, x):
    """What the scanner shows at 10:00 AM: gap, pre-market, opening range, VWAP, volume, SPY/QQQ, price trigger, overnight news."""
    C = P["close"]
    sd = np.log(C).diff().rolling(63).std().shift()
    M = dict(m_gap=np.log(P["open"] / C.shift()) / sd, m_pm_range=np.log(x["pm_h"] / x["pm_l"]) / sd, m_pm_volume=np.log(x["pm_share"] * P["volume"] + 1) - np.log(P["volume"].shift().rolling(20).mean()),
             m_orb=np.log(x["px10"] / x["o"]) / sd, m_orb_range=np.log(x["orb_h"] / x["orb_l"]) / sd, m_vs_vwap=np.log(x["px10"] / x["vwap10"]) / sd,
             m_rvol=np.log(x["vol10"] / x["vol10"].shift().rolling(20, min_periods=5).mean()),
             up_trigger=np.log(x["px10"] / np.maximum(x["orb_h"], x["vwap10"])) / sd, down_trigger=np.log(np.minimum(x["orb_l"], x["vwap10"]) / x["px10"]) / sd)
    for m in ("SPY", "QQQ"):
        if m in C.columns:
            s = M["m_vs_vwap"][m]
            M["m_" + m.lower()] = pd.DataFrame(np.repeat(s.to_numpy()[:, None], C.shape[1], 1), index=C.index, columns=C.columns)
    if x["news"] is not None:
        M["m_news"], M["m_vader"] = np.log1p(x["news"]["night_n"]), x["news"]["night_s"] / (x["news"]["night_n"] + 1)
    keep = [s for s in TICKERS if s in C.columns]
    out = {}
    for name, a in M.items():
        a = a.loc[a.index >= FIRST, keep]
        d = a.index.strftime("%Y-%m-%d")
        for s in keep:
            for day, v in zip(d, a[s].to_numpy()):
                out.setdefault((s, day), {})[name] = float(v)
    return out


def bounds(t, n=3000, block=6):
    """90% range for the average return. Six-week blocks are resampled, because these trades overlap for weeks."""
    w = t.groupby("day").roi.agg(["sum", "size"]).to_numpy()
    m = len(w)
    rng = np.random.default_rng(0)
    ix = (rng.integers(0, m, (n, math.ceil(m / block)))[:, :, None] + np.arange(block)).reshape(n, -1)[:, :m] % m
    b = w[:, 0][ix].sum(1) / w[:, 1][ix].sum(1)
    return np.percentile(b, [5, 95])


def show(name, t):
    if len(t) < 50 or t.day.nunique() < 20:
        print(f"  {name:44s} {len(t):6d} trades: too few")
        return None
    lo, hi = bounds(t)
    print(f"  {name:44s} {len(t):6d} trades | win {(t.pnl > 0).mean():4.0%} | avg ${t.pnl.mean():+7.2f} | return {t.roi.mean():+6.1%} ({lo:+.0%} to {hi:+.0%})")
    return dict(trades=len(t), win=float((t.pnl > 0).mean()), usd=float(t.pnl.mean()), roi=float(t.roi.mean()), lo=float(lo), hi=float(hi))


def fit_score(tr, te, cols):
    """Learns which contracts beat the others of the same week and side, so one good or bad week cannot dominate."""
    y = tr.roi.clip(-1, 3)
    g = y.groupby([tr.day, tr.type])
    y = y - g.transform("mean")
    w = 1 / tr.groupby("day").roi.transform("size")
    w = w / w.mean()
    lin = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), Ridge(300))
    lin.fit(tr[cols], y, ridge__sample_weight=w)
    a = lin.predict(te[cols])
    b = np.mean([Trees(HistGradientBoostingRegressor, max_iter=80, learning_rate=0.04, max_leaf_nodes=8, min_samples_leaf=300, l2_regularization=50,
                                               max_features=0.5, random_state=s).fit(tr[cols], y, sample_weight=w).predict(te[cols]) for s in range(SEEDS)], axis=0)
    return (a + b) / 2


def blend_vol(tr, te):
    """Learns, from finished trades only, how much weight to give ML 10, implied volatility and recent volatility."""
    u = tr[tr.done < te.day.min()].drop_duplicates(["day", "sym", "exp"]).dropna(subset=["real_vol"])
    cols = lambda z: pd.DataFrame(dict(ml=np.log(z.ml9_vol), iv=np.log(z.chain_iv), yz=z.s_yz.fillna(np.log(z.ml9_vol))))
    if len(u) < 500:
        return None
    A, B, y = cols(u), cols(te), u.real_vol
    mid = A.mean()
    m = Ridge(20).fit(A - mid, y)
    fit = m.predict(A - mid)
    fix = 0.5 * math.log(np.exp(2 * (y - fit).clip(upper=(y - fit).quantile(0.99))).mean())      # average variance, not typical variance
    return (lambda z: np.exp(m.predict(cols(z) - mid) + fix)), dict(zip(A.columns, m.coef_)), m.predict(B - mid)


def price_with(z, vol):
    """Black-Scholes value at the blended volatility against the price paid, and the odds of profit."""
    out = np.empty((len(z), 2))
    for i, (S, K, n, v, call, lp) in enumerate(zip(z.spot, z.strike, z.left, vol, z.type == "CALL", z.log_price)):
        T, mid = n / 252, math.exp(lp)
        even = K + mid if call else max(K - mid, 0.01)
        d2 = (math.log(S / even) + (RATE - v * v / 2) * T) / (v * math.sqrt(T))
        out[i] = math.log(max(bs(S, K, T, v, call), 0.01) / mid), cdf(d2) if call else cdf(-d2)
    return out


def walk_forward(t, sets):
    weeks = sorted(t.day[t.weekly].unique())
    if len(weeks) < FIRST_TRAIN_WEEKS + 40:
        raise SystemExit(f"Only {len(weeks)} weeks of option history: need at least {FIRST_TRAIN_WEEKS + 40}.")
    lean = ["day", "sym", "exp", "done", "real_vol", "ml9_vol", "chain_iv", "s_yz", "contract", "spot", "strike", "left", "type", "log_price", "iv"]       # small copies only: the full table is large
    out, trust = [], []
    for i in range(FIRST_TRAIN_WEEKS, len(weeks), BLOCK_WEEKS):
        block = weeks[i:i + BLOCK_WEEKS]
        t["blend_edge"], t["blend_odds"], t["blend_iv"] = np.nan, np.nan, np.nan
        got = blend_vol(t.loc[t.day < block[0], lean], t.loc[t.day.isin(block), lean])
        if got:
            one = t.loc[t.day <= block[-1], lean].drop_duplicates(["day", "contract"])
            v = got[0](one)
            pr = price_with(one, v)
            j = pd.MultiIndex.from_arrays([one.day, one.contract])
            at = j.get_indexer(pd.MultiIndex.from_arrays([t.day, t.contract]))
            ok = at >= 0
            t.loc[ok, "blend_edge"], t.loc[ok, "blend_odds"], t.loc[ok, "blend_iv"] = pr[at[ok], 0], pr[at[ok], 1], np.log(v / one.iv.to_numpy())[at[ok]]
            te1 = t.loc[t.day.isin(block), lean]
            trust.append(te1.assign(guess=got[2]).drop_duplicates(["day", "sym", "exp"])[["day", "real_vol", "ml9_vol", "chain_iv", "guess"]].dropna().assign(**{f"w_{k}": w for k, w in got[1].items()}))
        parts = {}
        for plan in PLANS:                                          # learn from trades already closed
            own = t.plan == plan
            tr, te = t[own & (t.exit < block[0])], t[own & t.day.isin(block)].copy()
            if te.empty or len(tr) < 1000:
                continue
            for name, cols in sets.items():
                te[name] = fit_score(tr, te, cols)
            parts[plan] = te
        if parts:                                                  # exit plans share most of their information: average half of it
            all_ = pd.concat(parts.values())
            for name in sets:
                r = all_.groupby(["day", "plan"])[name].rank(pct=True)
                all_[name] = (r + r.groupby([all_.day, all_.contract]).transform("mean")) / 2
            # the big model alone can drown out its best single clue, so half the final score is that clue: how cheap the option is
            # against the blended volatility forecast
            all_["cheap"] = all_.groupby(["day", "plan"]).blend_iv.rank(pct=True)
            all_["cheap"] = all_.cheap.fillna(all_.groupby(["day", "plan"]).ml9v.rank(pct=True))
            all_["learned"] = all_["ml9"]
            all_["ml9"] = (all_.learned.groupby([all_.day, all_.plan]).rank(pct=True) + all_.cheap) / 2
            out.append(all_)
        print(f"  scored {block[0]} to {block[-1]}", flush=True)
    if not out:
        raise SystemExit("Not enough finished trades to train on.")
    if trust:
        who_knows_best(pd.concat(trust))
    return pd.concat(out)


def who_knows_best(u):
    """Move-size accuracy on unseen dates: the ML, the option market, and both together."""
    err = lambda g: float(1 - ((u.real_vol - g) ** 2).sum() / ((u.real_vol - u.real_vol.mean()) ** 2).sum())
    last = u.iloc[-1]
    print("\n=== WHO FORECASTS THE MOVE BETTER? (variation explained until expiration, unseen dates) ===")
    print(f"  ML 10 alone {err(np.log(u.ml9_vol)):.1%} | option market alone {err(np.log(u.chain_iv)):.1%} | both blended {err(u.guess):.1%}")
    print(f"  Latest weights: ML 10 {last.w_ml:.2f}, option market {last.w_iv:.2f}, recent volatility {last.w_yz:.2f}")


def top(t, score):
    return t[score].groupby(t.day).rank(pct=True, method="first") > 1 - TOP


def ranking(t, score):
    """Extra return of the top 20% over all contracts the same week, averaged over the exit plans. Also its t-value (6-week blocks)."""
    k = t[score].groupby([t.day, t.plan]).rank(pct=True, method="first") > 1 - TOP
    c = (t[k].groupby(["day", "plan"]).roi.mean() - t.groupby(["day", "plan"]).roi.mean()).groupby("day").mean().dropna()
    if len(c) < 24:
        return float(c.mean()) if len(c) else 0.0, 0.0
    b = c.groupby(np.arange(len(c)) // 6).mean()
    return float(c.mean()), float(b.mean() / (b.std() / math.sqrt(len(b))))


def gap_bounds(a, b):
    """90% range for (average return of a) minus (average return of b), resampling the same six-week blocks for both."""
    w = pd.concat([a.groupby("day").roi.agg(["sum", "size"]), b.groupby("day").roi.agg(["sum", "size"])], axis=1).fillna(0).to_numpy()
    m, n = len(w), 3000
    ix = (np.random.default_rng(0).integers(0, m, (n, math.ceil(m / 6)))[:, :, None] + np.arange(6)).reshape(n, -1)[:, :m] % m
    s = w[ix].sum(1)
    return np.percentile(s[:, 0] / s[:, 1] - s[:, 2] / s[:, 3], [5, 95])


def judge(o, cut):
    dev, fin = o[(o.day < cut) & (o.exit < cut)], o[o.day >= cut]
    names = {"old_edge": "Older ML forecast vs IV", "ml9v": "ML 10 forecast vs IV", "cheap": "Blended forecast vs IV", "learned": "Learned from every metric", "ml9": "ML 10 (both together)"}
    print(f"\n=== EXTRA RETURN OF EACH MODEL'S TOP 20% OVER ALL CONTRACTS (t above 2 in BOTH columns is convincing) ===\n  {'':28s} {'before ' + cut:>24s} {cut + ' on':>24s}")
    rk = {}
    for k, nm in names.items():
        a, b = ranking(dev, k), ranking(fin, k)
        rk[k] = dict(early=a, late=b)
        print(f"  {nm:28s} {a[0]:+12.1%} (t {a[1]:+.1f}) {b[0]:+15.1%} (t {b[1]:+.1f})")
    print(f"\n=== STEP 1: CHOOSE, on trades finished before {cut} ({SPREAD:.0%} spread and fees included) ===")
    best = None
    for r, (a, b) in RANGES.items():
        for plan in PLANS:
            d = dev[dev.dte.between(a, b) & (dev.plan == plan)]
            if d.empty:
                continue
            s = show(f"{r}, {plan}", d[top(d, "ml9")])
            if s and s["roi"] > 0 and s["usd"] > 0 and (best is None or s["lo"] > best[2]["lo"]):
                best = (r, plan, s)
    if best is None:
        print("\n=== ML 10 RESULT: FAILED ===\nNo choice made money even on the dates used for choosing, so the final check was not run.")
        return dict(verdict="failed", ranking=rk, cut=cut)
    r, plan, s = best
    a, b = RANGES[r]
    f = fin[fin.dte.between(a, b) & (fin.plan == plan)]
    print(f"\n=== STEP 2: ONE FINAL CHECK, {cut} on: {r}, {plan} ===")
    f9, f8 = f[top(f, "ml9")], f[top(f, "old_edge")]
    x = show("ML 10's top 20%  (decides)", f9)
    show("older ML's top 20%", f8)
    show("everything", f)
    early, late = rk["ml9"]["early"][1], rk["ml9"]["late"][1]
    steady = early > 1 and late > 2                                  # one lucky stretch is not enough: the ranking must work before AND after the cut
    v = "untested" if x is None else "passed" if x["lo"] > 0 and x["usd"] > 0 and steady else "failed"
    if x and x["lo"] > 0 and not steady:
        print(f"  Profitable here, but the ranking was not steady (t {early:+.1f} before, {late:+.1f} after; needs above 1 and 2): this looks like luck.")
    out = dict(verdict=v, cut=cut, dte=r, plan=plan, chosen_on=s, final=x, ranking=rk)
    if x:
        lo, hi = gap_bounds(f9, f8)
        out["vs_older"] = [float(lo), float(hi)]
        say = "better" if lo > 0 else "worse" if hi < 0 else "no proven difference"
        print(f"  ML 10 minus older ML: {f9.roi.mean() - f8.roi.mean():+.1%} ({lo:+.0%} to {hi:+.0%}) -> {say}")
    print("\n=== ML 10 RESULT: " + {"passed": "PASSED ===\nOn past data only. Next step: paper trade exactly this rule.",
                                  "failed": "FAILED ===\nNot reliably profitable. Do not trade it.",
                                  "untested": "NOT ENOUGH TRADES ==="}[v])
    return out


def part_b(P, x, X, fe):
    print("\nPART B: option contracts", flush=True)
    t = build_contracts(P, x, X, fe)
    t["old_edge"] = t.old_edge.fillna(-t.iv_vs_ml7)
    t["ml9v"] = -t.iv_vs_ml9
    every = OPTION + MORNING + ["call", "ml9_vol", "ml9_up"] + ["s_" + f for f in fe]
    print(f"{t.contract.nunique():,} contracts, {len(t) // len(PLANS):,} trades, {t.day.min()} to {t.day.max()}, {len(every)} inputs. Training...", flush=True)
    coverage(t, fe)
    weeks = sorted(t.day[t.weekly].unique())
    o = walk_forward(t, {"ml9": every})
    out = judge(o, weeks[int(len(weeks) * 0.6)])
    o.to_csv("ml_v10_trades.csv", index=False)
    Path("ml_v10_result.json").write_text(json.dumps(out, indent=2))


# ================================================================ which report metrics are used
REPORT = [("Delta / Gamma / Theta / Vega / Rho", ["delta", "gamma_move", "theta_pct", "vega_pct", "rho_pct"]), ("Implied volatility, IV/RV, YZ", ["iv", "iv_vs_yz", "s_yz"]),
          ("IV skew, IV rank, near/far IV", ["put_call_iv", "iv_rank", "near_far_iv"]), ("Black-Scholes price and odds", ["bs_vs_price", "bs_prob_itm", "bs_prob_profit"]),
          ("Touch odds, % OTM, breakeven", ["touch", "otm_pct", "breakeven_pct"]), ("P/C volume, flow bias / divergence", ["put_call_volume", "flow_agrees"]), ("Scanner checks passed (6 of the 7)", ["m_checks"]), ("Option volume, OptVWAP", ["log_volume", "vs_opt_vwap"]),
          ("UOA dollars, sweeps, blocks", ["uoa_usd", "uoa_sweeps", "uoa_blocks"]), ("Days to expiration", ["dte"]), ("Earnings inside the trade (estimated date)", ["s_to_earn", "earnings_inside"]),
          ("Ex-dividend risk", ["s_to_exdiv", "exdiv_inside"]), ("RSI(14), RVOL", ["s_rsi", "s_volz", "m_rvol"]), ("15-min ORB, session VWAP", ["m_orb", "m_orb_range", "m_vs_vwap", "s_orb_break"]),
          ("Price trigger, prior day high/low", ["m_trigger", "s_vs_pdh", "s_vs_pdl"]), ("SPY / QQQ alignment", ["m_spy", "m_qqq", "s_spy_sma20"]),
          ("Overnight gap, pre-market range", ["m_gap", "m_pm_range", "m_pm_volume"]), ("After-hours range", ["s_ah_range", "s_ah_move"]), ("Stock bid/ask spread and imbalance", ["m_nbbo_spread", "m_nbbo_imbalance"]),
          ("Closing auction (MOC), trade surge", ["s_moc", "s_trade_surge"]), ("Screener movers / most active", ["s_mover_rank", "s_active_rank"]),
          ("VADER news sentiment (Alpaca/Benzinga)", ["s_vader1", "s_vader5", "m_vader"]), ("Synthetic VIX, trend regime", ["s_vix", "s_trend_eff"]), ("Bitcoin and Ethereum", ["s_btc1", "s_btc5", "s_btc_vol", "s_eth5"]), ("Splits", ["s_since_split"]), ("Stock bid/ask, every day since 2019", ["s_q_spread", "s_q_tilt"]),
          ("All 24 of the old model's inputs", ["s_macd", "s_ema9_21", "s_bb_width", "s_atr_pct", "s_sma10", "s_hi20", "s_rs_spy5", "s_vol_chg", "s_vol_z20"])]
NO_HISTORY = "daily open interest, P/C OI, Vol/OI, VCO, option bid/ask depth, real option spread and quote age for a past date, penny tick; Global Stock v3 (your account gets a 403). " \
             "Google News, expired-contract open interest and your own saved files are tested separately in Part A. To see what your account can return: python ml_v10.py --check-dates"


def coverage(t, fe):
    print("\n=== REPORT METRICS USED (share of trades with real data) ===")
    for name, cols in REPORT:
        have = [t[c].notna().mean() if c in t else 0.0 for c in cols]
        print(f"  {name:44s} {np.mean(have):5.0%}" + ("" if min(have) > 0 else "   missing: " + ", ".join(c for c, h in zip(cols, have) if h == 0)))
    print("  Not in this table: " + NO_HISTORY)


def download():
    """Everything the ML learns from, by date, without training."""
    P, _ = gather()
    expired_oi()
    if any((CACHE / n).exists() for n in ("ml_v7_past_forecasts.pkl", "ml_v9_past_forecasts.pkl", OOF_FILE.name)):
        print("\nOption prices, every trading day (Alpaca's option history starts in February 2024)", flush=True)
        _, contracts = collect()
        n = sum(1 for _ in contracts)
        print(f"  {n:,} contract histories saved")
    else:
        print("Option prices are downloaded by the full run, because the stock forecasts decide which contracts to ask for.")
    print("Download finished. Now run  python ml_v10.py --retest")


def record():
    """Saves today's live-only metrics. After several months these can be trained on too."""
    LOG.mkdir(parents=True, exist_ok=True)
    now = datetime.now(ET)
    lo, hi = ((now + timedelta(days=d)).strftime("%Y-%m-%d") for d in (min_dte, max_dte))

    def one(sym):
        oi, tok = {}, None
        while True:
            p = {"underlying_symbols": sym, "status": "active", "expiration_date_gte": lo, "expiration_date_lte": hi, "limit": 1000}
            j = get("/v2/options/contracts", dict(p, page_token=tok) if tok else p, base="https://api.alpaca.markets")
            oi.update({c["symbol"]: (c.get("open_interest"), c.get("open_interest_date"), c.get("ppind")) for c in j.get("option_contracts") or []})
            tok = j.get("next_page_token")
            if not tok:
                break
        rows, tok = [], None
        while True:
            p = {"feed": "opra", "limit": 1000, "expiration_date_gte": lo, "expiration_date_lte": hi}
            j = get(f"/v1beta1/options/snapshots/{sym}", dict(p, page_token=tok) if tok else p)
            for occ, s in (j.get("snapshots") or {}).items():
                q, g, d = s.get("latestQuote") or {}, s.get("greeks") or {}, s.get("dailyBar") or {}
                rows.append((sym, occ, q.get("bp"), q.get("ap"), q.get("bs"), q.get("as"), q.get("t"), s.get("impliedVolatility"), g.get("delta"), g.get("gamma"), g.get("theta"), g.get("vega"), g.get("rho"),
                             d.get("v"), d.get("vw"), d.get("n"), *oi.get(occ, (None, None, None))))
            tok = j.get("next_page_token")
            if not tok:
                return rows
    got = parallel("live option chains", one, list(TICKERS))
    d = pd.DataFrame([r for v in got.values() for r in v], columns="sym contract bid ask bid_size ask_size quote_time iv delta gamma theta vega rho volume opt_vwap trades open_interest oi_date penny".split())
    if d.empty:
        raise SystemExit("Nothing recorded: no live option data came back.")
    f = LOG / f"{now:%Y%m%d_%H%M}.pkl"
    d.to_pickle(f)
    print(f"Recorded {len(d):,} contracts -> {f}. Days recorded so far: {len({p.name[:8] for p in LOG.glob('*.pkl')})}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    t0 = time.time()
    if "--history" in argv:
        return show_history(dated_history())
    if "--news-history" in argv:
        return google_history(True)
    if HISTORY_BARS not in (5, 15):
        raise SystemExit("HISTORY_BARS must be 5 or 15.")
    load_env()
    if not os.environ.get("ALPACA_API_KEY") or not os.environ.get("ALPACA_SECRET_KEY"):
        raise SystemExit("Set ALPACA_API_KEY and ALPACA_SECRET_KEY in this terminal, or in a .env file in this folder.")
    for d in (STORE, STORE9):
        d.mkdir(parents=True, exist_ok=True)
    if "--check-dates" in argv:
        check_dates()
        return None
    if "--record" in argv:
        return record()
    try:
        if "--compare-bars" in argv:
            compare_bars()
            return print(f"\nDone in {(time.time() - t0) / 60:.1f} minutes.")
        if "--download" in argv:
            download()
            return print(f"\nDone in {(time.time() - t0) / 60:.1f} minutes.")
        a = part_a("--retest" in argv)
        if "--stock" not in argv:
            part_b(*a)
    except Unavailable as e:
        raise SystemExit(f"Alpaca did not supply required data: {e}")
    print(f"\nDone in {(time.time() - t0) / 60:.1f} minutes.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        os._exit(print("\nStopped. Everything finished so far is saved; run the same command to continue.") or 1)

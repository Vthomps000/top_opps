# --- AUTO-LOAD LOCAL .env (no source .env required) ---
def _load_local_env() -> None:
    import os
    from pathlib import Path
    env_path = Path(__file__).resolve().parent / ".env"
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v

_load_local_env()
# --- END AUTO-LOAD LOCAL .env ---


"""
fastlivev4upgradev5.py (v19_no0dte_v5 Fast Live Re-Run)
Ultra-Fast Live Intraday Options Re-Scanner (~15-25 sec) — Reuses Today's Pre-Market ML & 600-Item VADER Cache
and Refreshes Live OPRA Chains, SIP Snapshots, 5m ORB/VWAP/SPY/QQQ, Option Bars/VWAP & UOA Flow (Strict HTTP 200).
"""
# If running in Jupyter and packages are missing, run in a separate cell first:
# %pip install curl_cffi alpaca-py reportlab vaderSentiment xgboost scikit-learn

import hashlib
import html
import json
import sys
import math
import os
import pickle
import re
import textwrap
import time
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import warnings
import numpy as np
warnings.filterwarnings('ignore', category=UserWarning, module=r'sklearn\.utils\.parallel')
warnings.filterwarnings('ignore', message=r'.*Maximum iterations.*reached and the optimization hasn\'t converged.*')
warnings.filterwarnings('ignore', category=FutureWarning)
import pandas as pd
from curl_cffi import requests as cffi_requests
from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape, letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
except ImportError:
    import nltk
    from nltk.sentiment.vader import SentimentIntensityAnalyzer

    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)

try:
    from alpaca.data.historical import OptionHistoricalDataClient, StockHistoricalDataClient
    from alpaca.data.historical.news import NewsClient
    from alpaca.data.historical.screener import ScreenerClient
    from alpaca.data.requests import (
        MarketMoversRequest,
        MostActivesRequest,
        NewsRequest,
        OptionChainRequest,
        StockBarsRequest,
        StockLatestTradeRequest,
    )
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
    HAS_ALPACA_PY = True
except ImportError:
    HAS_ALPACA_PY = False


# ==============================================================================
# TOP INPUT LINES (EDIT DIRECTLY IN JUPYTER)
# ==============================================================================
ticker = ""                # Leave "" to scan active market tickers for top 60 highest-grossing
num_contracts = 1          # Number of option contracts per ticket
budget_cap = 280.00        # Max dollar cost per contract unit
option_filter = "ALL"      # "ALL", "CALL", or "PUT"
only_confirmed = False     # True = require ORB+VWAP+SPY+QQQ confirmation for live 5-min entries
avoid_rsi_extremes = True  # Filter overbought CALLs & oversold PUTs
min_gross_profit = 50.00   # Minimum projected dollar profit per ticket
min_contract_price = 0.70  # Minimum option mid price
min_stock_price = 15.00    # No penny stocks (skips stocks trading under $15.00 in market-wide scan)
max_tickers = 50           # Widened market-wide scan pool (40-50 active non-penny tickers)
max_expirations = 6        # Number of option expiration dates scanned per ticker
min_dte = 7                # Minimum days to expiration (under 7 is untested)
max_dte = 45               # MYVCO-1: Default 5-45 DTE sweet-spot cap (set None or 450 to include LEAPS)
clean_earnings_only = False # MYVCO-4: Set True to exclude contracts spanning an earnings date
enable_stock_v3 = True     # V3-1..5: Auto-gated global Stock v3 pre-market pulse (graceful skip on HTTP 403)
enable_crypto_proxy = True # T2-3: Optional Alpaca Screener crypto movers proxy badge for IBIT/MSTR
min_ml_days = 300          # Tickers with fewer trading days than this are UNTRACKED and rank last
require_ml_forecast = False # True = drop those tickers completely
bar_minutes = 1            # Live stock bars for VWAP / ORB / RVOL and the ML update: 1 or 5
stop_keep = 0.68           # Stop at this share of the entry price (0.68 = stop after a 32% loss)
target_move = 0.25         # V6: target size in expected (1-sigma) moves. Higher = more profit per win and more contracts, but fewer wins
fit_missing_ml = False     # Old per-ticker ML (leave False; ml_v10.py replaces it). True = also (re)train ML for tickers without today's model (slow; run once pre-market)
collect_news = False       # True (or run with --news) = morning run that collects fresh news; replaces the old main script
build_pdf = True           # V6: False = CSV + console only (fastest)
cache_date_override = ""   # Leave "" for today (auto-falls back to latest cache/premarket_*.pkl if needed)
# ==============================================================================


SCRIPT_VERSION = "v25_ml_v10"
EST_TZ = ZoneInfo("America/New_York")
HISTORY_START_DATE = "2019-01-01"
CONFIDENCE_THRESHOLD = 0.60
FIDELITY_FEE = 0.65

# ==============================================================================
# AUDIT-BACKED TICKER EXPECTANCY TIERS & ML HC GATE (DTE left to user input)
# ==============================================================================
TIER_A_SEED = {
    "KO", "PFE", "UBER", "CMG", "MSTR", "AAPL", "MU", "PLTR",
    "IBIT", "AMZN", "TLT", "GOOGL", "SNDK", "IWM", "ORCL",
}
TIER_C_SEED = {
    "DRAM", "SOXX", "EEM", "INTC", "AMD", "BE", "META", "IONQ",
    "SKHY", "CRWV", "NBIS", "AVGO",
}


def load_dynamic_ticker_tiers(
    ledger_path: str = "validation_ledger.csv",
    min_closed: int = 5,
    tier_a_win_pct: float = 50.0,
    tier_c_win_pct: float = 30.0,
) -> Tuple[set[str], set[str]]:
    """Dynamically builds TIER_A and TIER_C from validation_ledger.csv; falls back to seed sets."""
    tier_a = set(TIER_A_SEED)
    tier_c = set(TIER_C_SEED)
    p = Path(ledger_path)
    if not p.exists():
        return tier_a, tier_c
    try:
        ldf = pd.read_csv(p)
        if ldf.empty or "ticker" not in ldf.columns or "result" not in ldf.columns:
            return tier_a, tier_c
        ldf["ticker"] = ldf["ticker"].astype(str).str.strip().str.upper()
        res_u = ldf["result"].astype(str).str.upper()
        is_win = res_u.str.contains("REALIZED_WIN|REALIZED WIN|TRAIL BE", na=False) | (res_u.str.contains("WON|WIN", na=False) & ~res_u.str.contains("TOUCHED_TGT|TOUCHED TGT|EXPIRED", na=False))
        is_loss = res_u.str.contains("LOST|LOSS|HIT STOP|EXPIRED", na=False)
        closed = ldf[is_win | is_loss].copy()
        closed["_win"] = is_win[is_win | is_loss].astype(int)
        for sym, grp in closed.groupby("ticker"):
            n = len(grp)
            if n < min_closed:
                continue
            wr = (grp["_win"].sum() / n) * 100.0
            if wr >= tier_a_win_pct:
                tier_a.add(sym)
                tier_c.discard(sym)
            elif wr < tier_c_win_pct:
                tier_c.add(sym)
                tier_a.discard(sym)
            else:
                tier_a.discard(sym)
                tier_c.discard(sym)
    except Exception:
        pass
    return tier_a, tier_c


TIER_A_TICKERS, TIER_C_TICKERS = load_dynamic_ticker_tiers()

def load_ticker_win_rate_map(
    ledger_path: str = "validation_ledger.csv", min_closed: int = 5
) -> Dict[str, Tuple[float, int]]:
    """Builds Empirical Bayes ledger win-rate priors from validation_ledger.csv."""
    out: Dict[str, Tuple[float, int]] = {}
    p = Path(ledger_path)
    if not p.exists():
        return out
    try:
        ldf = pd.read_csv(p)
        if ldf.empty or "ticker" not in ldf.columns or "result" not in ldf.columns:
            return out
        ldf["ticker"] = ldf["ticker"].astype(str).str.strip().str.upper()
        ru = ldf["result"].astype(str).str.upper()
        is_w = ru.str.contains("WON|WIN|HIT TGT", na=False)
        is_l = ru.str.contains("LOST|LOSS|HIT STOP", na=False)
        cl = ldf[is_w | is_l].copy()
        cl["_w"] = is_w[is_w | is_l].astype(int)
        for sym, g in cl.groupby("ticker"):
            if len(g) >= min_closed:
                out[sym] = (float(g["_w"].mean()), int(len(g)))
    except Exception:
        pass
    return out


TICKER_LEDGER_WR = load_ticker_win_rate_map()
print(f"[LEDGER AUDIT] Loaded {len(TICKER_LEDGER_WR)} tickers into TICKER_LEDGER_WR (min_closed=5)")
ML_SCHEMA_VER = "v12_ml_purged_embargoed_oof"
try:
    from walk_forward_engine import ML_SCHEMA_VER as _WF_V13_SCHEMA, score_models_walk_forward as _wf_v13_score
    ML_SCHEMA_VER = _WF_V13_SCHEMA
    score_models_walk_forward = _wf_v13_score
except Exception:
    pass

# V6: symmetric labels + out-of-fold skill test. Scores cached by older schemas are rejected (they were PUT-biased).
ML_SCHEMA_VER = "v14_symmetric_oof_skill"
INVERSE_ETFS = {"SQQQ", "SOXS", "SPXU", "SPXS", "SDS", "SH", "PSQ", "QID", "SDOW", "DXD", "DOG", "TZA", "TWM", "RWM", "SARK", "TSLQ", "TSLZ", "NVDQ", "NVD", "UVXY", "UVIX", "VXX", "LABD", "FAZ", "TECS", "YANG", "DRV"}
KNOWN_ETFS = INVERSE_ETFS | {"SPY", "QQQ", "IWM", "DIA", "GLD", "SLV", "XLF", "XLE", "XLK", "XLV", "XLI", "XLU", "XLP", "XLY", "SOXL", "SOXX", "SMH", "TQQQ", "HYG", "TLT", "LQD", "KRE", "EEM", "EFA", "FXI", "SCHD", "IBIT", "ETHA", "KWEB", "VOO", "VTI", "SPYM", "SPXL", "UPRO", "TNA", "ARKK", "USO", "UNG", "GDX", "GDXJ", "EWZ", "TSLL", "NVDL", "MUU", "DRAM", "BITO", "RSP"}

MIN_TRAIN_DAYS = 120

MIN_HC_ACC_FOR_GO = 53.0
MIN_HC_N_FOR_GO = 25
MIN_TOUCH_PCT_BAND = 25
MAX_TOUCH_PCT_BAND = 60

BOX_INNER_W = 104  # Prevents Section 5 card lines from overflowing the 744pt frame width


def load_alpaca_runtime_config() -> Dict[str, Any]:
    """Loads Alpaca configuration strictly from ALPACA_API_KEY, ALPACA_SECRET_KEY, ALPACA_LIVE_TRADE, ALPACA_PROFILE, and ALPACA_OUTPUT."""
    api_key = os.environ.get("ALPACA_API_KEY", "").strip().strip('"').strip("'")
    secret_key = os.environ.get("ALPACA_SECRET_KEY", "").strip().strip('"').strip("'")
    live_trade = os.environ.get("ALPACA_LIVE_TRADE", "true").strip().lower() == "true"
    profile = os.environ.get("ALPACA_PROFILE", "alpaca_dev").strip() or "alpaca_dev"
    output_fmt = os.environ.get("ALPACA_OUTPUT", "json").strip().lower() or "json"
    if output_fmt not in {"json", "csv"}:
        output_fmt = "json"

    cfg_dir = Path.home() / ".config" / "alpaca"
    return {
        "api_key": api_key,
        "secret_key": secret_key,
        "live_trade": live_trade,
        "profile": profile,
        "output": output_fmt,
        "config_dir": cfg_dir,
        "profiles_dir": cfg_dir / "profiles",
    }


ALPACA_CFG = load_alpaca_runtime_config()


def get_alpaca_clients() -> Tuple[Optional[Any], Optional[Any], Optional[Any], Optional[Any]]:
    """Initializes Alpaca Stock, Option, Screener, and News (Benzinga) clients."""
    if not HAS_ALPACA_PY:
        return None, None, None, None
    api_key = (os.environ.get("ALPACA_API_KEY", "") or ALPACA_CFG.get("api_key", "")).strip().strip('"').strip("'")
    secret_key = (os.environ.get("ALPACA_SECRET_KEY", "") or ALPACA_CFG.get("secret_key", "")).strip().strip('"').strip("'")
    if not api_key or not secret_key:
        return None, None, None, None
    return (
        StockHistoricalDataClient(api_key=api_key, secret_key=secret_key),
        OptionHistoricalDataClient(api_key=api_key, secret_key=secret_key),
        ScreenerClient(api_key=api_key, secret_key=secret_key),
        NewsClient(api_key=api_key, secret_key=secret_key),
    )


STOCK_CLIENT, OPTION_CLIENT, SCREENER_CLIENT, NEWS_CLIENT = get_alpaca_clients()


def get_active_stock_feed(now_est: Optional[datetime] = None) -> str:
    """Returns 'boats' for overnight stocks (8:00 PM - 4:00 AM ET) and 'sip' for 4:00 AM - 8:00 PM ET."""
    dt = now_est or datetime.now(EST_TZ)
    mins = dt.hour * 60 + dt.minute
    if dt.weekday() < 5 and (mins >= 1200 or mins < 240):
        return "boats"
    return "sip"


LAUNCH_EXT_OPT_STOCKS = {
    "AAPL", "AMD", "AMZN", "AVGO", "BABA", "BAC", "F", "GOOG", "GOOGL",
    "HOOD", "INTC", "META", "MRVL", "MSFT", "MU", "NFLX", "NOK", "NVDA",
    "ORCL", "PFE", "PLTR", "SNDK", "TSLA", "TSM",
}
LAUNCH_EXT_OPT_ETFS = {"SPY", "QQQ", "IWM", "GLD", "XLF"}
_ALPACA_ETH_CACHE: Dict[str, Optional[bool]] = {}


def check_alpaca_options_eth_eligible(sym: str) -> Optional[bool]:
    """Checks `has_options_extended_hours` from Alpaca Trading API if available; returns None if unknown."""
    s = str(sym or "").strip().upper()
    if not s:
        return None
    if s in _ALPACA_ETH_CACHE:
        return _ALPACA_ETH_CACHE[s]
    api_key = ALPACA_CFG.get("api_key", "")
    secret_key = ALPACA_CFG.get("secret_key", "")
    if not api_key or not secret_key:
        _ALPACA_ETH_CACHE[s] = None
        return None
    try:
        base_url = "https://api.alpaca.markets" if not ALPACA_CFG.get("live_trade") else "https://api.alpaca.markets"
        headers = {"APCA-API-KEY-ID": api_key, "APCA-API-SECRET-KEY": secret_key}
        if cffi_requests is not None:
            resp = cffi_requests.Session(impersonate="chrome").get(f"{base_url}/v2/assets/{s}", headers=headers, timeout=10)
        else:
            import requests as std_requests
            resp = std_requests.get(f"{base_url}/v2/assets/{s}", headers=headers, timeout=10)
        if resp.status_code == 200:
            payload = resp.json()
            if "has_options_extended_hours" in payload:
                val = bool(payload["has_options_extended_hours"])
                _ALPACA_ETH_CACHE[s] = val
                return val
    except Exception:
        pass
    _ALPACA_ETH_CACHE[s] = None
    return None


def load_cboe_ext_hours_lists() -> Tuple[set[str], set[str]]:
    """Loads extended-hours eligible symbols from cboe_ext_hours.json, falling back to Alpaca's 29 launch symbols."""
    cfg_path = Path(os.environ.get("CBOE_EXT_CONFIG_PATH", "cboe_ext_hours.json"))
    if cfg_path.exists():
        try:
            with open(cfg_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            stocks = {str(s).strip().upper() for s in data.get("stocks", []) if str(s).strip()}
            etfs = {str(s).strip().upper() for s in data.get("etfs", []) if str(s).strip()}
            if stocks or etfs:
                return stocks, etfs
        except Exception:
            pass
    return set(LAUNCH_EXT_OPT_STOCKS), set(LAUNCH_EXT_OPT_ETFS)


CBOE_EXT_STOCK_OPTIONS, CBOE_EXT_ETF_OPTIONS = load_cboe_ext_hours_lists()
CBOE_EXT_ALL_OPTIONS = CBOE_EXT_STOCK_OPTIONS | CBOE_EXT_ETF_OPTIONS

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

FINANCE_PHRASE_BOOSTERS = {
    "to the moon": 0.35, "diamond hands": 0.30, "buy the dip": 0.25,
    "short squeeze": 0.30, "gamma squeeze": 0.30, "all time high": 0.25,
    "guidance raise": 0.35, "raised guidance": 0.35, "price target raised": 0.30,
    "beats estimates": 0.30, "beat expectations": 0.30, "unusual call": 0.20,
    "call sweep": 0.22, "golden cross": 0.22, "money printer": 0.25,
    "paper hands": -0.25, "rug pull": -0.35, "dead cat bounce": -0.30,
    "guidance cut": -0.35, "cut guidance": -0.35, "lowered guidance": -0.35,
    "price target cut": -0.30, "missed estimates": -0.30, "missed expectations": -0.30,
    "margin call": -0.35, "iv crush": -0.25, "bag holder": -0.30,
    "death cross": -0.25, "unusual put": -0.20, "put sweep": -0.22,
    "going to zero": -0.40, "sec investigation": -0.35, "going bankrupt": -0.40,
}


_YF_FALLBACK_LOCAL = None


def _get_yf_fallback_session():
    global _YF_FALLBACK_LOCAL
    if _YF_FALLBACK_LOCAL is None:
        import threading as _th
        _YF_FALLBACK_LOCAL = _th.local()
    sess = getattr(_YF_FALLBACK_LOCAL, "sess", None)
    if sess is None:
        sess = cffi_requests.Session(impersonate="chrome")
        _YF_FALLBACK_LOCAL.sess = sess
    return sess


def _fetch_yahoo_daily_bars_fallback(symbol: str, start_date: str = HISTORY_START_DATE) -> pd.DataFrame:
    """Fast fallback daily OHLCV fetcher via Yahoo Finance chart API when Alpaca history is truncated (<260d)."""
    try:
        start_dt = datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=EST_TZ)
        p1 = int(start_dt.timestamp())
        p2 = int(datetime.now(EST_TZ).timestamp()) + 86400
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(symbol.upper())}"
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
            "Accept": "application/json",
        }
        sess = _get_yf_fallback_session()
        resp = sess.get(url, params={"period1": p1, "period2": p2, "interval": "1d", "includeAdjustedClose": "true"}, headers=headers, timeout=4)
        if resp.status_code != 200:
            return pd.DataFrame()
        res_list = (resp.json().get("chart") or {}).get("result") or []
        if not res_list:
            return pd.DataFrame()
        res0 = res_list[0]
        ts_list = res0.get("timestamp") or []
        quote = ((res0.get("indicators") or {}).get("quote") or [{}])[0]
        if not ts_list or not quote:
            return pd.DataFrame()
        df_y = pd.DataFrame({
            "Open": quote.get("open"),
            "High": quote.get("high"),
            "Low": quote.get("low"),
            "Close": quote.get("close"),
            "Volume": quote.get("volume"),
        }, index=pd.to_datetime(ts_list, unit="s", utc=True))
        df_y = df_y.dropna(subset=["Close"])
        df_y["Open"] = df_y["Open"].fillna(df_y["Close"])
        df_y["High"] = df_y["High"].fillna(df_y["Close"])
        df_y["Low"] = df_y["Low"].fillna(df_y["Close"])
        df_y["Volume"] = df_y["Volume"].fillna(0.0)
        return df_y[["Open", "High", "Low", "Close", "Volume"]]
    except Exception:
        return pd.DataFrame()


def fetch_alpaca_daily_bars(symbol: str, start_date: str = HISTORY_START_DATE) -> pd.DataFrame:
    """Fetches split-adjusted daily OHLCV bars from Alpaca, with fast Yahoo fallback only if history is truncated (<260d)."""
    best_df = pd.DataFrame()
    start_dt = datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=EST_TZ)
    expected_long = (datetime.now(EST_TZ).date() - start_dt.date()).days >= 365

    if STOCK_CLIENT is not None:
        try:
            req = StockBarsRequest(
                symbol_or_symbols=[symbol],
                timeframe=TimeFrame.Day,
                start=start_dt,
                limit=10000,
                feed="sip",
                adjustment="all",
            )
            bars = STOCK_CLIENT.get_stock_bars(req)
            df = bars.df if hasattr(bars, "df") else pd.DataFrame()
            if df is not None and not df.empty:
                if isinstance(df.index, pd.MultiIndex):
                    df = df.xs(symbol, level=0)
                rename_map = {"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"}
                df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
                best_df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
                if len(best_df) >= 260 or not expected_long:
                    return best_df
        except Exception as e:
            print(f"[DAILY BAR WARN] {symbol}: {type(e).__name__}: {e}")

    if expected_long and len(best_df) < 260 and STOCK_CLIENT is not None:
        # Alpaca-only market bars (no yfinance/Yahoo OHLCV fallback; Yahoo Finance kept strictly for VADER sentiment)
        print(f"[DAILY BAR WARN] {symbol}: Alpaca returned <260 bars; skipping Yahoo OHLCV fallback.")
    return best_df


def fetch_alpaca_5m_bars(symbol: str, days_back: int = 6, limit: int = 5000) -> pd.DataFrame:
    """Fetches 5-minute intraday bars from Alpaca via SIP so RTH VWAP/ORB/PDH/PDL stay accurate 24/5."""
    if STOCK_CLIENT is None:
        return pd.DataFrame()
    try:
        start_dt = datetime.now(EST_TZ) - timedelta(days=days_back)
        req = StockBarsRequest(
            symbol_or_symbols=[symbol],
            timeframe=TimeFrame(5, TimeFrameUnit.Minute),
            start=start_dt,
            limit=limit,
            feed="sip",
        )
        bars = STOCK_CLIENT.get_stock_bars(req)
        df = bars.df if hasattr(bars, "df") else pd.DataFrame()
        if df is None or df.empty:
            return pd.DataFrame()
        if isinstance(df.index, pd.MultiIndex):
            df = df.xs(symbol, level=0)
        rename_map = {
            "open": "Open", "high": "High", "low": "Low", "close": "Close",
            "volume": "Volume", "vwap": "VWAP", "trade_count": "TradeCount",
        }
        df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
        keep_cols = [c for c in ["Open", "High", "Low", "Close", "Volume", "VWAP", "TradeCount"] if c in df.columns]
        return df[keep_cols].dropna(subset=["Close"])
    except Exception as e:
        print(f"[5M BAR WARN] {symbol}: {type(e).__name__}: {e}")
        return pd.DataFrame()


def _field(obj: Any, key: str, default: Any = 0.0) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        val = obj.get(key, default)
    else:
        val = getattr(obj, key, default)
    return default if val is None else val


def load_alpaca_option_chains(
    sym: str, now_est: datetime, max_expirations: int = 6, min_dte: int = 1, spot: float = 0.0
) -> List[Tuple[str, pd.DataFrame, pd.DataFrame]]:
    """Loads live option chain snapshots from Alpaca and filters DTE & strikes in Python."""
    if OPTION_CLIENT is None:
        return []
    try:
        req = OptionChainRequest(underlying_symbol=sym)
        chain_map = OPTION_CLIENT.get_option_chain(req)
        if not chain_map:
            return []

        by_exp: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
        safe_min_dte = max(1, int(min_dte))
        min_strike = round(spot * 0.80, 2) if spot > 0 else 0.0
        max_strike = round(spot * 1.20, 2) if spot > 0 else float("inf")

        for occ_sym, snap in chain_map.items():
            m = re.match(r"^[A-Z]+(\d{6})([CP])(\d{8})$", str(occ_sym).strip().upper())
            if not m:
                continue
            yymmdd, cp_flag, strike_raw = m.groups()
            exp_dt = datetime.strptime("20" + yymmdd, "%Y%m%d").replace(tzinfo=EST_TZ)
            dte = (exp_dt.date() - now_est.date()).days
            if dte < safe_min_dte:
                continue

            strike_px = float(strike_raw) / 1000.0
            if not (min_strike <= strike_px <= max_strike):
                continue

            exp_str = exp_dt.strftime("%Y-%m-%d")
            q = _field(snap, "latest_quote", None)
            t = _field(snap, "latest_trade", None)
            g = _field(snap, "greeks", None)

            rec = {
                "contractSymbol": occ_sym,
                "strike": strike_px,
                "bid": float(_field(q, "bid_price", 0.0)),
                "ask": float(_field(q, "ask_price", 0.0)),
                "lastPrice": float(_field(t, "price", 0.0)),
                "volume": 0,  # last-trade size is not volume
                "openInterest": int(float(_field(snap, "open_interest", 0.0))),
                "impliedVolatility": float(_field(snap, "implied_volatility", 0.0)),
                "delta": _field(g, "delta", None),
                "gamma": _field(g, "gamma", None),
                "theta": _field(g, "theta", None),
                "vega": _field(g, "vega", None),
            }
            bucket = by_exp.setdefault(exp_str, {"calls": [], "puts": []})
            if cp_flag == "C":
                bucket["calls"].append(rec)
            else:
                bucket["puts"].append(rec)

        sorted_exps = sorted(by_exp.keys())[:max_expirations]
        return [
            (exp_s, pd.DataFrame(by_exp[exp_s]["calls"]), pd.DataFrame(by_exp[exp_s]["puts"]))
            for exp_s in sorted_exps
        ]
    except Exception as e:
        print(f"[CHAIN WARN] {sym}: {type(e).__name__}: {e}")
        return []


def get_ext_options_eligibility(sym: str) -> Dict[str, Any]:
    """Gates execution metadata: only designated ETFs get Fidelity/Schwab extended-hours tags; single-stock equity options strictly tag RTH."""
    s = str(sym or "").strip().upper()
    is_etf = s in CBOE_EXT_ETF_OPTIONS

    if is_etf:
        return {
            "eligible": True,
            "is_etf": True,
            "asset_class": "etf_option",
            "session_code": "EXT_ETF",
            "tag": "[ETF Ext-Hrs: Early 7:30-9:25 AM & RTH to 4:15 PM EST]",
            "short_tag": "EXT-OPT ELIGIBLE (ETF)",
            "broker_note": "Alpaca/Fidelity/Schwab ETF Options: Early 7:30-9:25 AM & RTH to 4:15 PM EST (Day Limit)",
        }
    return {
        "eligible": False,
        "is_etf": False,
        "asset_class": "equity_option",
        "session_code": "RTH",
        "tag": "[RTH Options Only: 9:30 AM-4:00 PM EST]",
        "short_tag": "RTH ONLY",
        "broker_note": "Standard RTH Equity Options Only (9:30 AM-4:00 PM EST) — Fidelity/Schwab RTH only",
    }


def xml_safe(val: Any) -> str:
    return html.escape(str(val or ""), quote=True)


_PILL_BG_MAP = {
    "#15803d": "#dcfce7",  # GREEN (Favorable)
    "#0f766e": "#ccfbf1",  # TEAL (Sweet Spot / Fair Value)
    "#1d4ed8": "#dbeafe",  # BLUE (Benchmark / Delta)
    "#b45309": "#fef3c7",  # AMBER (Caution / Wait)
    "#6d28d9": "#ede9fe",  # PURPLE (Flow / Gamma / MYVCO)
    "#b91c1c": "#fee2e2",  # RED (Unfavorable / Stop-Loss)
    "#475569": "#f1f5f9",  # SLATE (Untrained / Weekend N/A)
}


def _pill_badge(val: Any, fg_hex: str) -> str:
    bg_hex = _PILL_BG_MAP.get(fg_hex, "#f1f5f9")
    return f'<font color="{fg_hex}" backColor="{bg_hex}"><b> {xml_safe(val)} </b></font>'


def c_green(val: Any) -> str:
    return _pill_badge(val, "#15803d")


def c_red(val: Any) -> str:
    return _pill_badge(val, "#b91c1c")


def c_amber(val: Any) -> str:
    return _pill_badge(val, "#b45309")


def c_teal(val: Any) -> str:
    return _pill_badge(val, "#0f766e")


def c_blue(val: Any) -> str:
    return _pill_badge(val, "#1d4ed8")


def c_purple(val: Any) -> str:
    return _pill_badge(val, "#6d28d9")


def c_slate(val: Any) -> str:
    return _pill_badge(val, "#475569")


def c_rsi(val: float) -> str:
    txt = f"{val:.0f}"
    if val >= 70.0 or val <= 30.0:
        return c_red(txt)
    if val >= 60.0 or val <= 40.0:
        return c_amber(txt)
    return c_green(txt)


def c_yz(val: float) -> str:
    txt = f"{val:.0f}%"
    if val >= 100.0:
        return c_red(txt)
    if val >= 50.0:
        return c_amber(txt)
    return c_green(txt)


def c_bold(val: Any) -> str:
    return f'<b>{xml_safe(val)}</b>'


def c_acc(val: float, suffix: str = "%", metric_kind: str = "acc") -> str:
    txt = f"{val:.1f}{suffix}"
    if metric_kind == "hc":
        if val >= 57.0:
            return c_green(txt)
        if val >= 50.0:
            return c_amber(txt)
        return c_red(txt)
    if metric_kind == "f1":
        if val >= 52.0:
            return c_green(txt)
        if val >= 48.0:
            return c_amber(txt)
        return c_red(txt)
    if val >= 53.0:
        return c_green(txt)
    if val >= 50.0:
        return c_amber(txt)
    return c_red(txt)


def c_signed(val: float, fmt: str = "+.2f", prefix: str = "", suffix: str = "") -> str:
    txt = f"{prefix}{format(val, fmt)}{suffix}"
    if val > 0:
        return c_green(txt)
    if val < 0:
        return c_red(txt)
    return c_amber(txt)


def c_bias(label: str) -> str:
    u = str(label or "").upper()
    if "BULL" in u or u == "CALL" or "GO" in u or "TIGHT" in u or "CLEAN" in u:
        return c_green(label)
    if "BEAR" in u or u == "PUT" or "WIDE" in u or "RISK" in u or "EARNINGS" in u or "LOW-CONF" in u:
        return c_red(label)
    if "EXT" in u or "AFTER-HOURS" in u or "GTH" in u or "CURB" in u or "ETH" in u:
        return c_teal(label)
    return c_amber(label)


_COLOR_RULES = [
    # 1. Explicit full-bracket & status tokens first (longest match wins)
    (r"\[WIDE SPREAD\]|WIDE SPREAD|WIDE-LIMIT ONLY|LOW-CONF WATCH|WATCHLIST ONLY|HC-WATCH|ML:HC-WATCH\([0-9.]+%\)|BEARISH FLOW|BEARISH|HIGH IV/RV \(Crush Risk\)|OVERBOUGHT \([^)]*\)|OVERSOLD \([^)]*\)|Spans Earnings \([^)]*\)|\[Earnings Risk: [^\]]*\]|Hard Invalidation:|TOUCHED_TGT|TOUCHED TGT|EXPIRED", "#b91c1c"),
    (r"\[(?:ETF Ext-Hrs|Alpaca(?:/Cboe)? ETH|Cboe Ext-Hrs): [^\]]*\]|AFTER-HOURS ELIGIBLE \(ETF\)|AFTER-HOURS / GTH ELIGIBLE|EXT-OPT ELIGIBLE(?: \(ETF\))?", "#0f766e"),
    (r"ALL 7/7 CONFIRMED \(GO\)|ORB\+VWAP\+SPY\+QQQ PASS \([^)]*\)|ORB\+VWAP PASS \([^)]*\)|SPY\+QQQ ALIGNED \([^)]*\)|TIGHT SPREAD|HIGH-CONF GO|BULLISH FLOW|BULLISH|Clean \(No Earnings\)|\[No Earnings\]|IV/RV Fair|\[PASS vs [^\]]*\]|\[PASS\]|\[OK \([^)]*\)\]|OK \([^)]*\)|\[TRIGGERED\]|\[PENNY TICK\]|\[UOA SWEEP\]|\[UOA BLOCK\]|\[TOP GAINER [^\]]*\]|\[HALF-DAY[^\]]*\]|OptVWAP: Cheap \([^)]*\)|\[VCO CONFIRMED\]|REALIZED_WIN|REALIZED WIN|TRAIL BE", "#15803d"),
    (r"WAIT FOR TRIGGER \([^)]*\)|\[WAIT FOR TRIGGER: [^\]]*\]|\[WAIT\]|\[LOW[^\]]*\]|MODERATE|BALANCED FLOW|NEUTRAL|\[RTH Options Only: [^\]]*\]|\[VCO STANDARD\]|\[LEAPS [0-9]+d\]", "#b45309"),
    (r"P/C OI:N/A \((?:Wknd|No OI|No Chain OI)\)|UNTRAINED \([0-9]+d\)", "#475569"),
    (r"\(Trail BE @ 50% tgt\)", "#15803d"),

    # 2. Dynamic Rules / Auto-Filter / TIF / Bid-Ask / Triggers / Support & Resistance
    (r"Dynamic Rules \([^)]*\):", "#6d28d9"),
    (r"Spread \$0\.60\+ tier \(<=8%\)|Spread \$0\.25-\$0\.59 tier \(<=15%\)|Spread <\$0\.25 tier \(<=25% or <=\$0\.05\)", "#0f766e"),
    (r"RVOL >= [0-9.]+x", "#1d4ed8"),
    (r"RSI [0-9]+-[0-9]+", "#6d28d9"),
    (r"Bid/Ask: \$[0-9.]+/\$[0-9.]+", "#0f766e"),
    (r"TIF: [A-Za-z0-9 /:().-]+?(?=\s*(?:\||$))", "#1d4ed8"),
    (r"Enter ONLY if [A-Z]+ (?:&gt;=|&lt;=|>=|<=) \$[0-9.]+", "#15803d"),
    (r"(?:buf|buy) \$[0-9.]+", "#6d28d9"),
    (r"Next (?:Support PDL|Resist PDH): \$[0-9.]+", "#1d4ed8"),
    (r"Exit if [A-Z]+ (?:&gt;=|&lt;=|>=|<=) \$[0-9.]+", "#b91c1c"),

    # 3. Live Check parenthetical comparisons e.g. ($47.42 <= $48.36)
    (r"\(\$[0-9.]+ (?:&gt;=|&lt;=|>=|<=) \$[0-9.]+\)", "#1d4ed8"),

    # 4. Individual Guardrail Metrics (RSI, RVOL, Spread, IV/RV, Vol/OI, Greeks, Skew, Score, Win Prob, Touch)
    (r"TIER-[ABC] \| ML:[A-Z0-9-]+\([0-9.]+%\)", "#6d28d9"),
    (r"RSI\(14\): (?:[0-2]?[0-9]\.[0-9]|30\.0|[7-9][0-9]\.[0-9]|100\.0)", "#b91c1c"),
    (r"RSI\(14\): (?:3[0-9]\.[0-9]|6[0-9]\.[0-9])", "#b45309"),
    (r"RSI\(14\): [4-5][0-9]\.[0-9]", "#15803d"),
    (r"RVOL: (?:[2-9]\.[0-9]+|1\.[2-9][0-9]*)x", "#15803d"),
    (r"RVOL: (?:1\.[0-1][0-9]*|0\.[8-9][0-9]*)x", "#b45309"),
    (r"RVOL: 0\.[0-7][0-9]*x", "#b91c1c"),
    (r"(?:Spread: )?[0-5]\.[0-9]+% \(\$[0-9.]+\)", "#15803d"),
    (r"(?:Spread: )?(?:[6-9]|1[0-4])\.[0-9]+% \(\$[0-9.]+\)", "#b45309"),
    (r"(?:Spread: )?(?:1[5-9]|[2-9][0-9]|[1-9][0-9]{2})\.[0-9]+% \(\$[0-9.]+\)", "#b91c1c"),
    (r"IV/RV: (?:[2-9]\.[0-9]+|1\.[3-9][0-9]|1\.2[5-9])x", "#b91c1c"),
    (r"IV/RV: [0-9.]+x", "#15803d"),
    (r"Vol:[0-9,]+/OI:[0-9,]+ \(Vol/OI:[0-9.]+x\)", "#0f766e"),
    (r"Delta:[+-][0-9.]+", "#1d4ed8"),
    (r"Gamma:[0-9.]+", "#6d28d9"),
    (r"Theta:[+-]?[0-9.]+", "#b91c1c"),
    (r"Vega:[0-9.]+|Rho:[+-]?[0-9.]+", "#0f766e"),
    (r"IV:[0-9]+%|YZ:[0-9]+%", "#6d28d9"),
    (r"\[HIGH YZ>=120%\]", "#b91c1c"),
    (r"\(?[0-9.]+% (?:OTM|ITM)\)?", "#b45309"),
    (r"P/C (?:Vol|OI):[0-9.]+", "#1d4ed8"),
    (r"IV Skew:[+-][0-9.]+%", "#6d28d9"),
    (r"Score: (?:[6-9][0-9]|100)\.[0-9]/100", "#15803d"),
    (r"Score: 5[0-9]\.[0-9]/100", "#b45309"),
    (r"Score: [0-4]?[0-9]\.[0-9]/100", "#b91c1c"),
    (r"Win Prob: (?:6[0-9]|[7-9][0-9]|100)%|\((?:6[0-9]|[7-9][0-9]|100)%\)", "#15803d"),
    (r"Win Prob: 5[2-9]%?|\(5[2-9]%\)", "#b45309"),
    (r"Win Prob: (?:[0-4]?[0-9]|5[01])%|\((?:[0-4]?[0-9]|5[01])%\)", "#b91c1c"),
    (r"Touch Odds: [0-9]+%|Touch:[0-9]+%", "#0f766e"),
    (r"Target: \$[0-9,]+\.[0-9]{2} \(\+[0-9.]+%\)", "#15803d"),
    (r"1x Profit: \+\$[0-9,]+\.[0-9]{2}|[0-9]+x: \+\$[0-9,]+\.[0-9]{2}", "#15803d"),
    (r"Hard Stop: \$[0-9,]+\.[0-9]{2}", "#b91c1c"),
    (r"\+\$[0-9,]+\.[0-9]{2}(?: \(\+[0-9.]+%\))?", "#15803d"),
    (r"-\$[0-9,]+\.[0-9]{2}", "#b91c1c"),
    (r"\b(?:ORB|VWAP|SPY|QQQ):", "#1d4ed8"),
    (r"Limit @ \$[0-9.]+|BS Fair: \$[0-9.]+", "#0f766e"),
    (r"Stop Loss @ \$[0-9.]+|Stop @ \$[0-9.]+|option hits \$[0-9.]+", "#b91c1c"),
]


def colorize_metric_text(raw_text: Any, preserve_spaces: bool = False) -> str:
    """XML-escapes text and highlights all trading indicators/metrics in bold green, red, amber, or teal for ReportLab Paragraph."""
    s = xml_safe(raw_text)
    placeholders: List[str] = []

    def _stash(match: re.Match, color_hex: str) -> str:
        idx = len(placeholders)
        bg_hex = _PILL_BG_MAP.get(color_hex, "#f1f5f9")
        placeholders.append(f'<font color="{color_hex}" backColor="{bg_hex}"><b> {match.group(0)} </b></font>')
        return f"@@CLR{idx}@@"

    for pat, col in _COLOR_RULES:
        s = re.sub(pat, lambda m, c=col: _stash(m, c), s)

    if preserve_spaces:
        s = s.replace(" ", "&nbsp;").replace("\n", "<br/>")

    for idx, frag in enumerate(placeholders):
        if preserve_spaces:
            frag = re.sub(
                r'(<font color="[^"]+" backColor="[^"]+"><b>)(.*?)(</b></font>)',
                lambda m: m.group(1) + m.group(2).replace(" ", "&nbsp;") + m.group(3),
                frag,
            )
        s = s.replace(f"@@CLR{idx}@@", frag)
    return s


def box_line(text: str) -> str:
    """Wraps long lines cleanly inside the ASCII box with zero truncation."""
    raw = str(text or "")
    if len(raw) <= BOX_INNER_W:
        return f"  |{raw.ljust(BOX_INNER_W)}|"

    lead_spaces = len(raw) - len(raw.lstrip(" "))
    sub_indent = " " * min(lead_spaces + 4, 22)
    wrapped = textwrap.wrap(
        raw,
        width=BOX_INNER_W - 1,
        subsequent_indent=sub_indent,
        break_long_words=False,
        break_on_hyphens=False,
    )
    if not wrapped:
        return f"  |{' ' * BOX_INNER_W}|"
    return "\n".join(f"  |{line.ljust(BOX_INNER_W)}|" for line in wrapped)


def fmt_est(dt: datetime, include_date: bool = True) -> str:
    """Formats any datetime strictly in 12-hour AM/PM EST (never military time)."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=EST_TZ)
    else:
        dt = dt.astimezone(EST_TZ)
    hr = dt.strftime("%I").lstrip("0") or "12"
    time_part = f"{hr}:{dt.strftime('%M %p')} EST"
    if include_date:
        return f"{dt.strftime('%m/%d/%Y')} {time_part}"
    return time_part


def resolve_now_est(now_est: datetime) -> datetime:
    """Optionally shifts now_est to a synthetic EST session window via OPTIONS_SESSION_TAG."""
    override = os.environ.get("OPTIONS_SESSION_TAG", "").strip().upper()
    if not override:
        return now_est
    _override_map = {
        "NIGHT_WEEKEND": (5, 0),            # Sat 12:00 AM EST
        "PRE_MARKET": (1, 6 * 60),          # Tue 6:00 AM EST
        "PREMARKET_GTH": (1, 8 * 60 + 30),  # Tue 8:30 AM EST
        "BTO": (1, 9 * 60 + 35),            # Tue 9:35 AM EST
        "INTRADAY": (1, 11 * 60),           # Tue 11:00 AM EST
        "MIDDAY": (1, 13 * 60),             # Tue 1:00 PM EST
        "POWER_HOUR": (1, 14 * 60 + 30),    # Tue 2:30 PM EST
        "LATE_ETF_RTH": (1, 16 * 60 + 5),   # Tue 4:05 PM EST
        "AFTER_HOURS": (1, 19 * 60),        # Tue 7:00 PM EST
    }
    if override not in _override_map:
        return now_est
    target_wd, mins = _override_map[override]
    delta_days = (target_wd - now_est.weekday()) % 7
    return (now_est + timedelta(days=delta_days)).replace(
        hour=mins // 60, minute=mins % 60, second=0, microsecond=0
    )

def detect_runtime_mode(now_est: datetime) -> Dict[str, str]:
    """Detects exact trading mode based on when the script is run (12-hour EST)."""
    override = os.environ.get("OPTIONS_SESSION_TAG", "").strip().upper()
    if override:
        _override_map = {
            "NIGHT_WEEKEND": (5, 0),
            "PRE_MARKET": (1, 6 * 60),
            "PREMARKET_GTH": (1, 8 * 60 + 30),
            "BTO": (1, 9 * 60 + 35),
            "INTRADAY": (1, 11 * 60),
            "MIDDAY": (1, 13 * 60),
            "POWER_HOUR": (1, 14 * 60 + 30),
            "LATE_ETF_RTH": (1, 16 * 60 + 5),
            "AFTER_HOURS": (1, 19 * 60),
        }
        if override in _override_map:
            target_wd, mins = _override_map[override]
            delta_days = (target_wd - now_est.weekday()) % 7
            now_est = (now_est + timedelta(days=delta_days)).replace(
                hour=mins // 60, minute=mins % 60, second=0, microsecond=0
            )
    wd = now_est.weekday()
    mins = now_est.hour * 60 + now_est.minute

    if wd >= 5:
        return {
            "mode_tag": "AFTER_HOURS",
            "mode_name": "After-Hours / Weekend Closed",
            "active_key": "AFTER_HOURS",
            "sub_window": "WEEKEND",
            "summary": (
                "Market is closed for the weekend. Standard equity options do not trade. "
                "Prepare watchlist, verify Monday pre-market gap at 8:00 AM EST, and wait for "
                "the 9:30 AM EST bell and 9:45 AM EST 15-min ORB confirmation before filling."
            ),
        }
    if 240 <= mins < 570:
        if 450 <= mins <= 565:
            return {
                "mode_tag": "PREMARKET_GTH",
                "mode_name": "Pre-Market / Early Options ETH (7:30 AM - 9:25 AM EST)",
                "active_key": "PREMARKET",
                "sub_window": "PREMARKET_GTH",
                "summary": (
                    "Designated ETF Early Options window active (7:30 AM - 9:25 AM EST) via Day Limit. "
                    "Single-stock equity options remain closed until 9:30 AM EST."
                ),
            }
        return {
            "mode_tag": "PREMARKET",
            "mode_name": "Pre-Market (4:00 AM - 9:29 AM EST)",
            "active_key": "PREMARKET",
            "sub_window": "PREMARKET",
            "summary": (
                "Pre-Market session active. Standard equity options open at 9:30 AM EST. "
                "Track pre-market gap now and wait for 9:45 AM EST 15-min ORB + VWAP confirmation after opening spreads tighten."
            ),
        }
    if 570 <= mins <= 600:
        return {
            "mode_tag": "BUY_AT_OPEN",
            "mode_name": "Buy at Open / Opening Bell (9:30 AM - 10:00 AM EST)",
            "active_key": "BUY_AT_OPEN",
            "sub_window": "OPEN",
            "summary": (
                "Opening Bell window active. Option bid-ask spreads and IV are widest in the first "
                "10-15 minutes. Never use Market orders—use Limit at Mid only after a 5-min candle "
                "closes on the right side of VWAP and confirms the 9:45 AM EST ORB boundary."
            ),
        }
    if 600 < mins < 960:
        if mins < 690:
            sub = "Morning Trend (10:01 AM - 11:30 AM EST)"
            sub_key = "MORNING"
        elif mins < 840:
            sub = "Midday VWAP Pullback (11:31 AM - 2:00 PM EST)"
            sub_key = "MIDDAY"
        else:
            sub = "Power Hour (2:01 PM - 3:59 PM EST)"
            sub_key = "POWER_HOUR"
        return {
            "mode_tag": "INTRADAY",
            "mode_name": f"Intraday Regular Market - {sub}",
            "active_key": "INTRADAY",
            "sub_window": sub_key,
            "summary": (
                f"Live Intraday session ({sub}). Enter via Limit at Mid only when price, VWAP, "
                "15-min ORB, and SPY/QQQ benchmark align. Set GTC Stop-Loss immediately after fill "
                "and close same-day intraday scalps by 3:30 PM - 3:45 PM EST."
            ),
        }
    if 960 <= mins <= 975:
        return {
            "mode_tag": "CURB_SESSION",
            "mode_name": "Late ETF RTH Window (4:00 PM - 4:15 PM EST)",
            "active_key": "AFTER_HOURS",
            "sub_window": "CURB",
            "summary": (
                "Single-stock equity options closed at 4:00 PM EST; designated ETFs trade RTH through 4:15 PM EST."
            ),
        }
    return {
        "mode_tag": "AFTER_HOURS",
        "mode_name": "After-Hours / Overnight (4:16 PM - 3:59 AM EST)",
        "active_key": "AFTER_HOURS",
        "sub_window": "AFTER_HOURS",
        "summary": (
            "Regular equity options closed at 4:00 PM EST (stock shares trade until 8:00 PM EST). "
            "Monitor after-hours stock moves and stage alerts for next session's 9:30 AM EST open / 9:45 AM EST ORB confirmation."
        ),
    }



def _resolve_session_interval_label(now_est: datetime, rt_mode: Dict[str, str]) -> str:
    """Maps current EST time & runtime mode into non-overwriting trading interval labels."""
    active_key = str(rt_mode.get("active_key", "AFTER_HOURS")).upper()
    sub_win = str(rt_mode.get("sub_window", "")).upper()
    mins = now_est.hour * 60 + now_est.minute
    if active_key == "PREMARKET":
        return "premarket_gth" if sub_win == "PREMARKET_GTH" else "premarket"
    if active_key == "BUY_AT_OPEN":
        return "after_orb_buy_to_open" if mins >= 585 else "buy_at_open"
    if active_key == "INTRADAY":
        if sub_win == "MORNING":
            return "intraday_morning"
        if sub_win == "MIDDAY":
            return "intraday_midday"
        if sub_win == "POWER_HOUR":
            return "intraday_power_hour"
        return "intraday"
    if sub_win == "CURB":
        return "curb_session"
    return "after_hours"


def _build_session_pickle_path(now_est: datetime, rt_mode: Dict[str, str], cache_dir: str = "cache") -> Path:
    """Creates a unique, non-overwriting session-interval pickle path per run."""
    interval_lbl = _resolve_session_interval_label(now_est, rt_mode)
    day_s = now_est.strftime("%Y%m%d")
    ts_s = now_est.strftime("%I%M%S%p")
    p = Path(cache_dir) / f"{interval_lbl}_{day_s}_{ts_s}.pkl"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


# ==============================================================================
# GROUP 1: CURL_CFFI SESSION, DISK JSON CACHE & ALPACA 5M / DAILY TELEMETRY
# ==============================================================================
class CurlCacheClient:
    """Bypasses standard requests TLS blocks via curl_cffi and caches payloads on disk."""

    def __init__(self, cache_tag: str, cache_dir: str = "cache", ttl_seconds: int = 900):
        self.ttl_seconds = ttl_seconds
        self.cache_path = Path(cache_dir) / f"{cache_tag.lower()}_finance_cache.json"
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.session = cffi_requests.Session(impersonate="chrome")
        self._store: Dict[str, Dict[str, Any]] = self._load_store()

    def _load_store(self) -> Dict[str, Dict[str, Any]]:
        if self.cache_path.exists():
            try:
                with open(self.cache_path, "r", encoding="utf-8") as fh:
                    return json.load(fh)
            except Exception:
                return {}
        return {}

    def _save_store(self) -> None:
        with open(self.cache_path, "w", encoding="utf-8") as fh:
            json.dump(self._store, fh, indent=2)

    def _cache_key(self, url: str, params: Optional[Dict[str, Any]]) -> str:
        payload = json.dumps({"url": url, "params": params or {}}, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

    def fetch_json(
        self, url: str, params: Optional[Dict[str, Any]] = None, headers: Optional[Dict[str, str]] = None
    ) -> Dict[str, Any]:
        key = self._cache_key(url, params)
        now = time.time()
        hit = self._store.get(key)
        if hit and (now - hit.get("ts", 0)) < self.ttl_seconds:
            return hit["data"]

        req_headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "en-US,en;q=0.9",
        }
        if headers:
            req_headers.update(headers)
        resp = self.session.get(url, params=params, headers=req_headers, timeout=20)
        resp.raise_for_status()
        parsed = resp.json()
        self._store[key] = {"ts": now, "data": parsed}
        self._save_store()
        return parsed

    def fetch_text(self, url: str, params: Optional[Dict[str, Any]] = None) -> str:
        key = self._cache_key(url, params)
        now = time.time()
        hit = self._store.get(key)
        if hit and (now - hit.get("ts", 0)) < self.ttl_seconds:
            cached = hit.get("data", "")
            if cached and len(str(cached).strip()) > 20:
                return cached

        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
            "Accept": "application/rss+xml, application/xml, text/xml, text/html, */*;q=0.9",
            "Accept-Language": "en-US,en;q=0.9",
        }
        txt = ""
        try:
            resp = self.session.get(url, params=params, headers=headers, timeout=20)
            resp.raise_for_status()
            txt = resp.text or ""
        except Exception:
            try:
                import requests as std_requests
                r2 = std_requests.get(url, params=params, headers=headers, timeout=20)
                r2.raise_for_status()
                txt = r2.text or ""
            except Exception:
                txt = ""

        if txt and len(txt.strip()) > 20:
            self._store[key] = {"ts": now, "data": txt}
            self._save_store()
        return txt


def discover_active_tickers(
    client: CurlCacheClient, max_tickers: int = 50, min_stock_px: float = 15.00
) -> List[str]:
    """Dynamically fetches up to `max_tickers` active non-penny US tickers (>= min_stock_px) via Alpaca Screener API."""
    raw_pool: List[str] = []
    seen: set[str] = set()

    def _add(sym_raw: str) -> None:
        sym = str(sym_raw or "").strip().upper()
        if sym and sym.isalpha() and len(sym) <= 5 and sym not in seen:
            seen.add(sym)
            raw_pool.append(sym)

    if SCREENER_CLIENT is not None:
        for by_mode in ("volume", "trades"):
            try:
                actives_resp = SCREENER_CLIENT.get_most_actives(MostActivesRequest(by=by_mode, top=100))
                for item in getattr(actives_resp, "most_actives", []) or []:
                    _add(getattr(item, "symbol", ""))
            except Exception:
                continue

        try:
            movers_resp = SCREENER_CLIENT.get_market_movers(MarketMoversRequest(top=50))
            mover_list = (getattr(movers_resp, "gainers", []) or []) + (getattr(movers_resp, "losers", []) or [])
            for item in mover_list:
                px_q = float(getattr(item, "price", 0.0) or 0.0)
                if px_q == 0 or px_q >= min_stock_px:
                    _add(getattr(item, "symbol", ""))
        except Exception:
            pass

    filtered: List[str] = []
    if STOCK_CLIENT is not None and raw_pool:
        try:
            trades = STOCK_CLIENT.get_stock_latest_trade(
                StockLatestTradeRequest(symbol_or_symbols=raw_pool, feed=get_active_stock_feed())
            )
            for sym in raw_pool:
                t = trades.get(sym) if isinstance(trades, dict) else None
                px = float(getattr(t, "price", 0.0) or 0.0) if t else 0.0
                if px >= min_stock_px:
                    filtered.append(sym)
                    if len(filtered) >= max_tickers:
                        return filtered
        except Exception:
            pass

    return (filtered or raw_pool)[:max_tickers]


def compute_intraday_levels(sym: str, fallback_spot: float) -> Dict[str, Any]:
    """Computes live session VWAP, 15m ORB High/Low, Prior Day High/Low, and RVOL from Alpaca 5m bars."""
    levels = {
        "spot": round(fallback_spot, 2),
        "rth_close": round(fallback_spot, 2),
        "vwap": round(fallback_spot, 2),
        "orb_high": round(fallback_spot * 1.006, 2),
        "orb_low": round(fallback_spot * 0.994, 2),
        "orb_mid": round(fallback_spot, 2),
        "pdh": round(fallback_spot * 1.015, 2),
        "pdl": round(fallback_spot * 0.985, 2),
        "rvol": 1.0,
        "orb_complete": False,
    }
    try:
        bars = fetch_alpaca_5m_bars(sym, days_back=6, limit=5000)
        if bars is None or bars.empty:
            return levels

        idx_est = (
            bars.index.tz_convert(EST_TZ)
            if bars.index.tz is not None
            else bars.index.tz_localize(EST_TZ)
        )
        b = bars.copy()
        b["est_dt"] = idx_est
        b["date_only"] = b["est_dt"].dt.date

        b["mins"] = b["est_dt"].dt.hour * 60 + b["est_dt"].dt.minute
        rth = b[(b["mins"] >= 570) & (b["mins"] < 960)]
        rth_dates = sorted(rth["date_only"].unique())

        live_spot = float(b["Close"].dropna().iloc[-1])
        levels["spot"] = round(live_spot, 2)

        if rth_dates:
            latest_rth_day = rth_dates[-1]
            now_dt = datetime.now(EST_TZ)
            is_today_rth = (latest_rth_day == now_dt.date())
            now_mins = now_dt.hour * 60 + now_dt.minute
            if now_dt.weekday() < 5 and now_mins >= 575 and not is_today_rth:
                print(f"[STALE BAR WARNING] {sym}: latest 5m RTH bar is {latest_rth_day}, not today ({now_dt.date()})!")
            cur_rth = rth[rth["date_only"] == latest_rth_day]
            if not cur_rth["Close"].dropna().empty:
                levels["rth_close"] = round(float(cur_rth["Close"].dropna().iloc[-1]), 2)

            tp = cur_rth["VWAP"] if "VWAP" in cur_rth else (cur_rth["High"] + cur_rth["Low"] + cur_rth["Close"]) / 3.0
            vol_sum = float(cur_rth["Volume"].sum())
            if vol_sum > 0:
                levels["vwap"] = round(float((tp * cur_rth["Volume"]).sum() / vol_sum), 2)
            else:
                levels["vwap"] = round(float(cur_rth["Close"].mean()), 2)

            orb_bars = cur_rth[(cur_rth["mins"] >= 570) & (cur_rth["mins"] < 585)]
            if orb_bars.empty:
                orb_bars = cur_rth[cur_rth["mins"] < int(cur_rth["mins"].iloc[0]) + 15]
            orb_h = float(orb_bars["High"].max())
            orb_l = float(orb_bars["Low"].min())
            levels["orb_high"] = round(orb_h, 2)
            levels["orb_low"] = round(orb_l, 2)
            levels["orb_mid"] = round((orb_h + orb_l) / 2.0, 2)
            levels["orb_complete"] = bool((is_today_rth and now_mins >= 585 and len(orb_bars) >= 3) or (not is_today_rth and now_mins < 570))

            # V6: RVOL = today's volume so far vs prior days' volume through the same time of day
            last_min = int(cur_rth["mins"].iloc[-1])
            prior = rth[(rth["date_only"] != latest_rth_day) & (rth["mins"] <= last_min)].groupby("date_only")["Volume"].sum()
            if len(prior) >= 2:
                prior = prior.iloc[1:]  # oldest day may be cut off by the lookback window
            if len(prior) and float(prior.mean()) > 0:
                levels["rvol"] = round(vol_sum / float(prior.mean()), 2)

            if len(rth_dates) >= 2:
                prev_rth = rth[rth["date_only"] == rth_dates[-2]]
                levels["pdh"] = round(float(prev_rth["High"].max()), 2)
                levels["pdl"] = round(float(prev_rth["Low"].min()), 2)
    except Exception:
        pass
    return levels


def fetch_benchmark_context() -> Dict[str, Dict[str, Any]]:
    """Fetches SPY and QQQ live spot, VWAP, and 15m ORB from Alpaca for automated cross-ticker confirmation."""
    benchmarks: Dict[str, Dict[str, Any]] = {}
    is_ah = detect_runtime_mode(resolve_now_est(datetime.now(EST_TZ))).get("active_key") == "AFTER_HOURS"
    for b_sym in ["SPY", "QQQ"]:
        try:
            h = fetch_alpaca_daily_bars(b_sym, start_date=(datetime.now(EST_TZ) - timedelta(days=10)).strftime("%Y-%m-%d"))
            fb = float(h["Close"].dropna().iloc[-1]) if (h is not None and not h.empty) else 500.0
            lv_b = compute_intraday_levels(b_sym, fb)
            if is_ah and float(lv_b.get("rth_close", 0.0) or 0.0) > 0:
                lv_b["spot"] = float(lv_b["rth_close"])
            benchmarks[b_sym] = lv_b
        except Exception:
            benchmarks[b_sym] = {
                "spot": 0.0, "rth_close": 0.0, "vwap": 0.0, "orb_high": 0.0, "orb_low": 0.0,
                "orb_mid": 0.0, "pdh": 0.0, "pdl": 0.0, "rvol": 1.0,
            }
    return benchmarks


def fetch_macro_history() -> pd.DataFrame:
    """Fetches daily 2019-present SPY & QQQ from Alpaca and calculates dynamic synthetic VIX (20d annualized SPY vol)."""
    frames: Dict[str, pd.Series] = {}
    for col_name, sym in [("spy", "SPY"), ("qqq", "QQQ")]:
        try:
            h = fetch_alpaca_daily_bars(sym, start_date=HISTORY_START_DATE)
            if h is not None and not h.empty:
                s = h["Close"].copy()
                if s.index.tz is not None:
                    s.index = s.index.tz_localize(None)
                s.index = s.index.normalize()
                frames[col_name] = s
        except Exception:
            continue
    if not frames:
        return pd.DataFrame()
    df_m = pd.DataFrame(frames).ffill()
    if "spy" in df_m.columns:
        spy_log_ret = np.log(df_m["spy"] / df_m["spy"].shift(1))
        df_m["vix"] = (spy_log_ret.rolling(20).std() * math.sqrt(252.0) * 100.0).bfill().fillna(18.0)
    else:
        df_m["vix"] = 18.0
    return df_m


def fetch_next_earnings_date_nasdaq(
    sym: str, client: CurlCacheClient, now_est: datetime
) -> Optional[datetime]:
    """Retrieves next upcoming earnings date from Nasdaq with Yahoo Finance calendar fallbacks."""
    s_up = sym.upper()
    def _parse_future_dt(val: Any) -> Optional[datetime]:
        if val is None:
            return None
        if isinstance(val, (int, float)) and val > 1_000_000_000:
            d_est = datetime.fromtimestamp(float(val), tz=EST_TZ)
            return d_est if d_est.date() >= now_est.date() else None
        raw_s = str(val).strip()
        if not raw_s or raw_s.upper() in {"N/A", "NONE", "NULL"}:
            return None
        iso_m = re.match(r"^\d{4}-\d{2}-\d{2}", raw_s)
        dt_p = pd.to_datetime(iso_m.group(0) if iso_m else raw_s.split("-")[0].strip(), errors="coerce")
        if pd.notna(dt_p):
            d_est = dt_p.to_pydatetime().replace(tzinfo=EST_TZ)
            if d_est.date() >= now_est.date():
                return d_est
        return None

    nq_headers = {"Origin": "https://www.nasdaq.com", "Referer": "https://www.nasdaq.com/"}
    try:
        url = f"https://api.nasdaq.com/api/quote/{s_up}/summary?assetclass=stocks"
        data = client.fetch_json(url, headers=nq_headers)
        raw_dt = data.get("data", {}).get("summaryData", {}).get("EarningsDate", {}).get("value", "")
        found = _parse_future_dt(raw_dt)
        if found is not None:
            return found
    except Exception:
        pass
    try:
        url_ed = f"https://api.nasdaq.com/api/analyst/{s_up}/earnings-date"
        data_ed = client.fetch_json(url_ed, headers=nq_headers)
        ann = str(data_ed.get("data", {}).get("announcement", "") or "")
        m_ed = re.search(r"([A-Z][a-z]{2}\s+\d{1,2},\s+\d{4}|\d{1,2}/\d{1,2}/\d{4})", ann)
        found = _parse_future_dt(m_ed.group(1) if m_ed else ann)
        if found is not None:
            return found
    except Exception:
        pass
    # Yahoo Finance earnings fallbacks removed per Alpaca-only market data policy
    return None


def compute_dynamic_guardrails(
    mid: float,
    hist: pd.DataFrame,
    live_spot: float,
    rt_mode: Dict[str, str],
) -> Dict[str, Any]:
    if mid >= 0.60:
        spread_cap_pct, spread_cap_usd, spread_tier = 8.0, 0.08, "$0.60+ tier (<=8%)"
    elif mid >= 0.25:
        spread_cap_pct, spread_cap_usd, spread_tier = 15.0, 0.06, "$0.25-$0.59 tier (<=15%)"
    else:
        spread_cap_pct, spread_cap_usd, spread_tier = 25.0, 0.05, "<$0.25 tier (<=25% or <=$0.05)"

    sub = rt_mode.get("sub_window", "AFTER_HOURS")
    if sub == "OPEN":
        base_rvol = 1.5
    elif sub == "MIDDAY":
        base_rvol = 1.1
    elif sub in {"MORNING", "POWER_HOUR"}:
        base_rvol = 1.3
    else:
        base_rvol = 1.2

    _gk = hist.attrs.get("_guard")
    if _gk is None:
        vol_20 = hist["Volume"].tail(20).dropna()
        _gk = hist.attrs["_guard"] = (
            float(vol_20.std() / vol_20.mean()) if (len(vol_20) >= 5 and vol_20.mean() > 0) else 0.3,
            float(hist["Close"].tail(50).mean()) if len(hist) >= 50 else live_spot,
        )
    vol_cv = _gk[0]
    rvol_min = round(base_rvol + (0.1 if vol_cv > 0.45 else 0.0), 2)

    sma50 = _gk[1]
    sma50_dist = abs(live_spot / sma50 - 1.0) if sma50 > 0 else 0.0
    if sma50_dist >= 0.05:
        rsi_low, rsi_high, regime_label = 25.0, 75.0, "Trending"
    else:
        rsi_low, rsi_high, regime_label = 30.0, 70.0, "Range-Bound"

    return {
        "spread_cap_pct": spread_cap_pct,
        "spread_cap_usd": spread_cap_usd,
        "spread_tier": spread_tier,
        "rvol_min": rvol_min,
        "rsi_low": rsi_low,
        "rsi_high": rsi_high,
        "regime_label": regime_label,
    }


def evaluate_live_checks(
    sym: str,
    opt_type: str,
    live_spot: float,
    lv: Dict[str, Any],
    benchmarks: Dict[str, Dict[str, Any]],
    rsi_14: float,
    spread_pct: float,
    spread_usd: float,
    dyn_guard: Dict[str, Any],
) -> Dict[str, Any]:
    spy_b = benchmarks.get("SPY", {})
    qqq_b = benchmarks.get("QQQ", {})
    spy_spot, spy_vwap = float(spy_b.get("spot", 0.0)), float(spy_b.get("vwap", 0.0))
    qqq_spot, qqq_vwap = float(qqq_b.get("spot", 0.0)), float(qqq_b.get("vwap", 0.0))

    rvol_min = dyn_guard["rvol_min"]
    rsi_low = dyn_guard["rsi_low"]
    rsi_high = dyn_guard["rsi_high"]
    spread_cap_pct = dyn_guard["spread_cap_pct"]
    spread_cap_usd = dyn_guard["spread_cap_usd"]

    bench_up = (opt_type == "CALL") != (sym.upper() in INVERSE_ETFS)  # V6: SQQQ calls need QQQ DOWN
    bop = ">=" if bench_up else "<="
    orb_ready = bool(lv.get("orb_complete", True))
    if opt_type == "CALL":
        orb_ok = orb_ready and (live_spot >= lv["orb_high"])
        vwap_ok = live_spot >= lv["vwap"]
        spy_ok = ((spy_spot >= spy_vwap) if bench_up else (spy_spot <= spy_vwap)) if spy_spot > 0 else False
        qqq_ok = ((qqq_spot >= qqq_vwap) if bench_up else (qqq_spot <= qqq_vwap)) if qqq_spot > 0 else False
        rsi_ok = rsi_14 <= rsi_high
        rsi_note = f"OK (<={rsi_high:.0f})" if rsi_ok else f"OVERBOUGHT (>{rsi_high:.0f})"
        op = ">="
        orb_ref = lv["orb_high"]
    else:
        orb_ok = orb_ready and (live_spot <= lv["orb_low"])
        vwap_ok = live_spot <= lv["vwap"]
        spy_ok = ((spy_spot >= spy_vwap) if bench_up else (spy_spot <= spy_vwap)) if spy_spot > 0 else False
        qqq_ok = ((qqq_spot >= qqq_vwap) if bench_up else (qqq_spot <= qqq_vwap)) if qqq_spot > 0 else False
        rsi_ok = rsi_14 >= rsi_low
        rsi_note = f"OK (>={rsi_low:.0f})" if rsi_ok else f"OVERSOLD (<{rsi_low:.0f})"
        op = "<="
        orb_ref = lv["orb_low"]

    rvol_ok = float(lv.get("rvol", 1.0)) >= rvol_min
    spread_ok = (spread_pct <= spread_cap_pct) or (spread_usd <= spread_cap_usd)

    core_passed = int(orb_ok) + int(vwap_ok) + int(spy_ok) + int(qqq_ok)
    total_passed = core_passed + int(rvol_ok) + int(rsi_ok) + int(spread_ok)

    if core_passed == 4 and rvol_ok and rsi_ok and spread_ok:
        live_status = "ALL 7/7 CONFIRMED (GO)"
    elif core_passed == 4:
        live_status = f"ORB+VWAP+SPY+QQQ PASS ({total_passed}/7)"
    elif orb_ok and vwap_ok:
        live_status = f"ORB+VWAP PASS ({total_passed}/7)"
    elif spy_ok and qqq_ok:
        live_status = f"SPY+QQQ ALIGNED ({total_passed}/7)"
    else:
        live_status = f"WAIT FOR TRIGGER ({total_passed}/7)"

    tag = lambda ok: "PASS" if ok else "WAIT"
    auto_check_summary = (
        f"ORB:[{tag(orb_ok)}] (${live_spot:.2f} {op} ${orb_ref:.2f}) | "
        f"VWAP:[{tag(vwap_ok)}] (${live_spot:.2f} {op} ${lv['vwap']:.2f}) | "
        f"SPY:[{tag(spy_ok)}] (${spy_spot:.2f} {bop} ${spy_vwap:.2f}) | "
        f"QQQ:[{tag(qqq_ok)}] (${qqq_spot:.2f} {bop} ${qqq_vwap:.2f})"
    )
    contract_filter_line = (
        f"Dynamic Rules ({dyn_guard['regime_label']}): "
        f"Spread {dyn_guard['spread_tier']} | RVOL >= {rvol_min:.2f}x | "
        f"RSI {rsi_low:.0f}-{rsi_high:.0f}"
    )

    return {
        "orb_ok": orb_ok, "vwap_ok": vwap_ok, "spy_ok": spy_ok, "qqq_ok": qqq_ok,
        "rvol_ok": rvol_ok, "rsi_ok": rsi_ok, "rsi_note": rsi_note, "spread_ok": spread_ok,
        "core_passed": core_passed, "total_passed": total_passed, "live_status": live_status,
        "auto_check_summary": auto_check_summary, "contract_filter_line": contract_filter_line,
    }


def fetch_extended_hours_telemetry(sym: str, now_est: datetime) -> Dict[str, Any]:
    """Pulls Alpaca 5m intraday bars, computes PM/AH ranges, and saves CSV cache."""
    tail_bars = fetch_alpaca_5m_bars(sym, days_back=6, limit=5000)
    if tail_bars is None:
        tail_bars = pd.DataFrame()
    ts_stamp = now_est.strftime("%Y%m%d_%I%M%S%p")
    csv_5m = f"{sym.lower()}_ext_hours_intraday_{ts_stamp}.csv"
    tail_bars.to_csv(csv_5m)

    reg_daily = fetch_alpaca_daily_bars(sym, start_date=(now_est - timedelta(days=30)).strftime("%Y-%m-%d"))
    prior_rth_close = (
        float(reg_daily["Close"].dropna().iloc[-1])
        if (reg_daily is not None and not reg_daily.empty)
        else (float(tail_bars["Close"].dropna().iloc[-1]) if not tail_bars.empty else 0.0)
    )
    ext_spot = (
        float(tail_bars["Close"].dropna().iloc[-1])
        if (not tail_bars.empty and "Close" in tail_bars)
        else prior_rth_close
    )
    ext_gap_pct = ((ext_spot - prior_rth_close) / prior_rth_close * 100.0) if prior_rth_close > 0 else 0.0

    pm_low, pm_high, pm_last = ext_spot, ext_spot, ext_spot
    ah_low, ah_high, ah_last = prior_rth_close, prior_rth_close, prior_rth_close

    if not tail_bars.empty and isinstance(tail_bars.index, pd.DatetimeIndex):
        idx_est = (
            tail_bars.index.tz_convert(EST_TZ)
            if tail_bars.index.tz is not None
            else tail_bars.index.tz_localize(EST_TZ)
        )
        tb = tail_bars.copy()
        tb["est_dt"] = idx_est
        latest_day = idx_est[-1].date()
        today_bars = tb[tb["est_dt"].dt.date == latest_day]

        pm_bars = today_bars[
            (today_bars["est_dt"].dt.hour >= 4)
            & (
                (today_bars["est_dt"].dt.hour < 9)
                | ((today_bars["est_dt"].dt.hour == 9) & (today_bars["est_dt"].dt.minute < 30))
            )
        ]
        if not pm_bars.empty:
            pm_low = float(pm_bars["Low"].min())
            pm_high = float(pm_bars["High"].max())
            pm_last = float(pm_bars["Close"].iloc[-1])

        ah_bars = today_bars[today_bars["est_dt"].dt.hour >= 16]
        if not ah_bars.empty:
            ah_low = float(ah_bars["Low"].min())
            ah_high = float(ah_bars["High"].max())
            ah_last = float(ah_bars["Close"].iloc[-1])

    pm_pct = ((pm_last - prior_rth_close) / prior_rth_close * 100.0) if prior_rth_close > 0 else 0.0
    ah_pct = ((ah_last - prior_rth_close) / prior_rth_close * 100.0) if prior_rth_close > 0 else 0.0

    return {
        "symbol": sym, "csv_5m": csv_5m, "bars_count": len(tail_bars),
        "ext_spot": round(ext_spot, 2), "prior_rth_close": round(prior_rth_close, 2),
        "ext_gap_pct": round(ext_gap_pct, 2), "pm_last": round(pm_last, 2),
        "pm_pct": round(pm_pct, 2), "pm_range": f"${pm_low:.2f}-${pm_high:.2f}",
        "ah_last": round(ah_last, 2), "ah_pct": round(ah_pct, 2),
        "ah_range": f"${ah_low:.2f}-${ah_high:.2f}",
    }


def parse_to_12h_est(pub_ts: Any, fallback_dt: datetime) -> str:
    if isinstance(pub_ts, (int, float)) and pub_ts > 0:
        return fmt_est(datetime.fromtimestamp(pub_ts, tz=EST_TZ), include_date=True)
    raw = str(pub_ts or "").strip()
    if not raw:
        return fmt_est(fallback_dt, include_date=True)
    try:
        dt_parsed = pd.to_datetime(raw, utc=True)
        return fmt_est(dt_parsed.to_pydatetime().astimezone(EST_TZ), include_date=True)
    except Exception:
        return fmt_est(fallback_dt, include_date=True)


def _parse_rss_items(xml_text: str) -> List[Tuple[str, str, str]]:
    if not xml_text:
        return []
    cleaned = re.sub(r"<!\[CDATA\[(.*?)\]\]>", lambda m: html.escape(m.group(1)), xml_text, flags=re.DOTALL)
    cleaned = re.sub(r"&(?!amp;|lt;|gt;|quot;|apos;|#)", "&amp;", cleaned)
    try:
        root = ET.fromstring(cleaned)
    except Exception:
        titles = re.findall(r"<title[^>]*>(.*?)</title>", cleaned, flags=re.DOTALL | re.IGNORECASE)
        pubs = re.findall(r"<(?:pubDate|published|updated)[^>]*>(.*?)</(?:pubDate|published|updated)>", cleaned, flags=re.DOTALL | re.IGNORECASE)
        out: List[Tuple[str, str, str]] = []
        for idx, raw_t in enumerate(titles[1:] if len(titles) > 1 else titles):
            t_clean = html.unescape(re.sub(r"<[^>]+>", " ", raw_t)).strip()
            p_clean = html.unescape(re.sub(r"<[^>]+>", " ", pubs[idx])).strip() if idx < len(pubs) else ""
            if len(t_clean) > 4:
                out.append((t_clean, p_clean, ""))
        return out

    items: List[Tuple[str, str, str]] = []
    nodes = root.findall(".//item")
    if not nodes:
        nodes = [el for el in root.iter() if el.tag.endswith("item") or el.tag.endswith("entry")]

    for node in nodes:
        title_txt = pub_txt = src_txt = ""
        for child in node:
            tag = child.tag.split("}")[-1].lower()
            txt = "".join(child.itertext()).strip()
            if tag == "title" and not title_txt:
                title_txt = txt
            elif tag in {"pubdate", "published", "updated", "date"} and not pub_txt:
                pub_txt = txt
            elif tag == "source" and not src_txt:
                src_txt = txt
        if title_txt:
            items.append((title_txt, pub_txt, src_txt))
    return items


_CO_NAMES = {
    "AAPL": "Apple", "MSFT": "Microsoft", "NVDA": "Nvidia", "AMZN": "Amazon", "META": "Meta Platforms|Facebook", "GOOGL": "Alphabet|Google", "GOOG": "Alphabet|Google",
    "TSLA": "Tesla", "AVGO": "Broadcom", "AMD": "Advanced Micro", "INTC": "Intel", "MU": "Micron", "ORCL": "Oracle", "CRM": "Salesforce", "ADBE": "Adobe", "NFLX": "Netflix",
    "QCOM": "Qualcomm", "TSM": "TSMC|Taiwan Semi", "ARM": "Arm Holdings", "SMCI": "Super Micro|Supermicro", "MRVL": "Marvell", "PLTR": "Palantir", "COIN": "Coinbase",
    "MSTR": "MicroStrategy|Strategy Inc", "HOOD": "Robinhood", "SOFI": "SoFi", "UBER": "Uber", "SHOP": "Shopify", "SNOW": "Snowflake", "CRWD": "CrowdStrike", "NET": "Cloudflare",
    "PYPL": "PayPal", "XYZ": "Block Inc", "JPM": "JPMorgan", "BAC": "Bank of America", "WFC": "Wells Fargo", "C": "Citigroup", "GS": "Goldman", "MS": "Morgan Stanley",
    "V": "Visa", "MA": "Mastercard", "KO": "Coca-Cola", "PEP": "PepsiCo", "WMT": "Walmart", "COST": "Costco", "TGT": "Target", "HD": "Home Depot", "NKE": "Nike", "SBUX": "Starbucks",
    "MCD": "McDonald", "CMG": "Chipotle", "DIS": "Disney", "PFE": "Pfizer", "LLY": "Eli Lilly", "UNH": "UnitedHealth", "XOM": "Exxon", "CVX": "Chevron", "OXY": "Occidental",
    "F": "Ford", "GM": "General Motors", "BA": "Boeing", "CAT": "Caterpillar", "DAL": "Delta Air", "UAL": "United Airlines", "AAL": "American Airlines", "CCL": "Carnival",
    "T": "AT&T", "VZ": "Verizon", "CSCO": "Cisco", "IBM": "IBM", "BABA": "Alibaba", "NIO": "NIO", "RIVN": "Rivian", "CRWV": "CoreWeave", "SPCX": "SpaceX", "NOK": "Nokia", "SNAP": "Snap Inc",
}
_FIN_WORDS = re.compile(r"stock|share|option|\bcalls?\b|\bputs?\b|\betfs?\b|earning|analyst|price target|upgrade|downgrade|market|trad(?:e|ing|er)|invest|rally|sell-?off|bull|bear|revenue|guidance|dividend|futures|strike|expir|yield|\bfed\b|s&p|nasdaq|\bdte\b|iron condor|hedg|portfolio|valuation|\b\d+(?:\.\d+)?\s?[cp]\b", re.I)


def news_is_relevant(sym: str, text: str, media_source: str = "", publisher: str = "") -> bool:
    """Search feeds match letters, not companies ("spy" finds MyGolfSpy). Keeps an item only if it is really about this ticker."""
    if media_source.startswith("Alpaca") or publisher in ("StockTwits Stream", "Seeking Alpha"):
        return True  # already tagged by ticker at the source
    s = re.escape(sym.upper())
    if re.search(rf"\$\s?{s}\b|\(\s?{s}\s?\)|\b(?:NYSE|NASDAQ|NYSEARCA|ARCA|AMEX|CBOE|BATS)\s?:\s?{s}\b", text, re.I):
        return True
    if not _FIN_WORDS.search(text):
        return False
    if re.search(rf"(?<![\w.]){s}(?![\w-])", text) and not text.isupper():  # upper-case ticker as its own word
        return True
    names = _CO_NAMES.get(sym.upper())
    return bool(names and re.search(rf"\b(?:{names})", text))


def clean_cached_news(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    keep = [news_is_relevant(str(r.ticker), str(r.headline), str(r.media_source), str(r.publisher)) for r in df.itertuples()]
    out = df[keep].reset_index(drop=True)
    out["num"] = out.index + 1
    if len(out) < len(df):
        print(f"[NEWS] Removed {len(df) - len(out)} of {len(df)} cached articles that were not about their ticker.")
    return out


def collect_vader_sentiment_items(
    tickers: List[str],
    client: CurlCacheClient,
    now_est: datetime,
    target_items: int = 600,
) -> Tuple[pd.DataFrame, Dict[str, str], int]:
    analyzer = SentimentIntensityAnalyzer()
    analyzer.lexicon.update(FINANCE_VADER_LEXICON)
    seen_headlines: set[str] = set()
    rows: List[Dict[str, Any]] = []
    raw_total = 0
    diag_counts = {
        "Alpaca News (Benzinga)": 0, "Yahoo Finance": 0, "Google News RSS": 0,
        "Bing News RSS": 0, "Seeking Alpha": 0, "StockTwits": 0, "Reddit (Subreddits RSS)": 0,
    }

    def add_record(sym: str, title: str, summary: str, media_source: str, publisher: str, pub_ts: Any) -> None:
        nonlocal raw_total
        clean_title = re.sub(r"\s+", " ", (title or "")).strip()
        if not clean_title:
            return
        _junk_terms = (
            "red sox", "white sox", "compression socks", "no-show socks", "coziest socks",
            "socks that", "socks for", "pitching depth", "mlb.com", "bathroom hygiene",
            "hygiene request", "bidet", "questcorp", "theralase", "kreditbanken",
            "toyota", "yaris", "rav4", "boxing schedule", "washington wizards",
            "asthma attack", "dazn", "4503.t", "astellas pharma", "anteros metals",
            "reckitt benckiser",
        )
        _junk_pubs = {"mlb.com", "gq", "byrdie"}
        _low_check = f"{clean_title} {summary or ''} {publisher or ''}".lower()
        if any(jt in _low_check for jt in _junk_terms) or str(publisher or "").strip().lower() in _junk_pubs:
            return
        if not news_is_relevant(sym, f"{clean_title} {summary or ''}", media_source, str(publisher or "")):
            return
        raw_total += 1
        diag_counts[media_source] = diag_counts.get(media_source, 0) + 1
        dedup_key = clean_title.lower()
        if dedup_key in seen_headlines or len(rows) >= target_items:
            return
        seen_headlines.add(dedup_key)

        clean_summary = re.sub(r"\s+", " ", (summary or "")).strip()
        text_for_vader = f"{clean_title}. {clean_summary}" if clean_summary else clean_title
        scores = analyzer.polarity_scores(text_for_vader)
        lower_txt = text_for_vader.lower()
        phrase_adj = sum(delta for phrase, delta in FINANCE_PHRASE_BOOSTERS.items() if phrase in lower_txt)
        compound = max(-1.0, min(1.0, float(scores["compound"]) + phrase_adj))
        pos_v = float(scores["pos"])
        neu_v = float(scores["neu"])
        neg_v = float(scores["neg"])
        # If phrase booster shifted compound while token pos/neg stayed 0, reflect proportional pos/neg share
        if pos_v == 0.0 and neg_v == 0.0 and abs(compound) >= 0.05:
            shift = min(0.45, round(abs(compound) * 0.45, 4))
            if compound > 0:
                pos_v = shift
            else:
                neg_v = shift
            neu_v = max(0.0, round(1.0 - pos_v - neg_v, 4))
        sentiment_label = "BULLISH" if compound >= 0.05 else ("BEARISH" if compound <= -0.05 else "NEUTRAL")

        rows.append(
            {
                "num": len(rows) + 1, "ticker": sym, "media_source": media_source,
                "publisher": publisher or media_source, "published_est": parse_to_12h_est(pub_ts, now_est),
                "headline": clean_title, "compound": round(compound, 4),
                "pos": round(pos_v, 4), "neu": round(neu_v, 4),
                "neg": round(neg_v, 4), "sentiment": sentiment_label,
            }
        )

    def fetch_google_rss_feed(query_str: str, limit: int = 50) -> List[Tuple[str, str, str]]:
        enc = urllib.parse.quote(query_str)
        for r_url in [
            f"https://news.google.com/rss/search?q={enc}&hl=en-US&gl=US&ceid=US:en",
            f"https://news.google.com/rss/search?q={enc}",
        ]:
            try:
                parsed = _parse_rss_items(client.fetch_text(r_url))
                if parsed:
                    return parsed[:limit]
            except Exception:
                continue
        return []

    per_ticker_cap = max(14, (target_items // max(len(tickers), 1)) + 5) if len(tickers) > 5 else target_items
    src_cap = max(3, per_ticker_cap // 7 + 1)
    search_endpoint = "https://query1.finance.yahoo.com/v1/finance/search"
    for sym in tickers:
        if len(rows) >= target_items:
            break
        sym_start_n = len(rows)

        if NEWS_CLIENT is not None and len(rows) < target_items:
            alp_added = 0
            try:
                news_resp = NEWS_CLIENT.get_news(NewsRequest(symbols=sym, limit=min(10, src_cap + 2)))
                articles = getattr(news_resp, "news", None) or (news_resp.data.get("news", []) if hasattr(news_resp, "data") else [])
                for art in articles:
                    if alp_added >= src_cap or len(rows) >= target_items:
                        break
                    before_n = len(rows)
                    add_record(
                        sym,
                        getattr(art, "headline", "") or "",
                        getattr(art, "summary", "") or "",
                        "Alpaca News (Benzinga)",
                        getattr(art, "source", "Alpaca/Benzinga") or "Alpaca/Benzinga",
                        getattr(art, "created_at", ""),
                    )
                    if len(rows) > before_n:
                        alp_added += 1
            except Exception:
                pass

        yf_added = 0
        for topic in ["", "options", "earnings", "calls puts", "price target"]:
            if len(rows) >= target_items or yf_added >= src_cap or (len(rows) - sym_start_n) >= per_ticker_cap:
                break
            try:
                payload = client.fetch_json(
                    search_endpoint,
                    params={"q": f"{sym} {topic}".strip(), "quotesCount": 2, "newsCount": 50, "enableFuzzyQuery": "false"},
                )
                for item in payload.get("news", []):
                    if yf_added >= src_cap:
                        break
                    before_n = len(rows)
                    add_record(sym, item.get("title", ""), item.get("summary", ""), "Yahoo Finance", item.get("publisher", "Yahoo Finance"), item.get("providerPublishTime"))
                    if len(rows) > before_n:
                        yf_added += 1
            except Exception:
                continue

        gn_added = 0
        _etf_set = {"SPY", "QQQ", "IWM", "GLD", "XLF", "SOXL", "SOXS", "TQQQ", "SQQQ", "DRAM", "SOXX", "XLE", "HYG", "TLT", "KRE", "EEM", "SCHD", "IBIT", "KWEB", "VOO", "SPYM"}
        _q_kind = "ETF" if sym in _etf_set else "stock"
        for gq in [f"{sym} {_q_kind}", f"{sym} options earnings", f"{sym} analyst price target"]:
            if len(rows) >= target_items or gn_added >= src_cap or (len(rows) - sym_start_n) >= per_ticker_cap:
                break
            for t_str, p_str, s_str in fetch_google_rss_feed(gq, limit=50):
                if gn_added >= src_cap:
                    break
                before_n = len(rows)
                add_record(sym, t_str, "", "Google News RSS", s_str or "Google News", p_str)
                if len(rows) > before_n:
                    gn_added += 1

        bing_added = 0
        if len(rows) < target_items and (len(rows) - sym_start_n) < per_ticker_cap:
            for bq in [f"{sym} {_q_kind}", f"{sym} options"]:
                if len(rows) >= target_items or bing_added >= src_cap or (len(rows) - sym_start_n) >= per_ticker_cap:
                    break
                try:
                    b_xml = client.fetch_text(f"https://www.bing.com/news/search?q={urllib.parse.quote(bq)}&format=rss")
                    for t_str, p_str, s_str in _parse_rss_items(b_xml)[:35]:
                        if bing_added >= src_cap:
                            break
                        before_n = len(rows)
                        add_record(sym, t_str, "", "Bing News RSS", s_str or "Bing News", p_str)
                        if len(rows) > before_n:
                            bing_added += 1
                except Exception:
                    continue

        sa_added = 0
        if len(rows) < target_items and (len(rows) - sym_start_n) < per_ticker_cap:
            sa_got = False
            try:
                parsed_sa = _parse_rss_items(client.fetch_text(f"https://seekingalpha.com/api/sa/combined/{sym}.xml"))
                if parsed_sa:
                    sa_got = True
                    for t_str, p_str, s_str in parsed_sa[:35]:
                        if sa_added >= src_cap:
                            break
                        before_n = len(rows)
                        add_record(sym, t_str, "", "Seeking Alpha", s_str or "Seeking Alpha", p_str)
                        if len(rows) > before_n:
                            sa_added += 1
            except Exception:
                pass
            if not sa_got:
                for t_str, p_str, s_str in fetch_google_rss_feed(f"Seeking Alpha {sym}", limit=20):
                    if sa_added >= src_cap:
                        break
                    before_n = len(rows)
                    add_record(sym, t_str, "", "Seeking Alpha", s_str or "Seeking Alpha", p_str)
                    if len(rows) > before_n:
                        sa_added += 1

        st_added = 0
        if len(rows) < target_items and (len(rows) - sym_start_n) < per_ticker_cap:
            st_got = False
            try:
                msgs = client.fetch_json(f"https://api.stocktwits.com/api/2/streams/symbol/{sym}.json").get("messages", [])
                if msgs:
                    st_got = True
                    for msg in msgs[:35]:
                        if st_added >= src_cap:
                            break
                        before_n = len(rows)
                        add_record(sym, str(msg.get("body", "")), "", "StockTwits", "StockTwits Stream", str(msg.get("created_at", "")))
                        if len(rows) > before_n:
                            st_added += 1
            except Exception:
                pass
            if not st_got:
                for t_str, p_str, s_str in fetch_google_rss_feed(f"StockTwits {sym} options", limit=20):
                    if st_added >= src_cap:
                        break
                    before_n = len(rows)
                    add_record(sym, t_str, "", "StockTwits", s_str or "StockTwits", p_str)
                    if len(rows) > before_n:
                        st_added += 1

        rd_added = 0
        if len(rows) < target_items and (len(rows) - sym_start_n) < per_ticker_cap:
            reddit_hit = False
            for sub_name in ["options", "wallstreetbets", "stocks", "daytrading", "investing"]:
                if len(rows) >= target_items or rd_added >= src_cap or (len(rows) - sym_start_n) >= per_ticker_cap:
                    break
                try:
                    parsed_r = _parse_rss_items(
                        client.fetch_text(f"https://www.reddit.com/r/{sub_name}/search.rss?q={urllib.parse.quote(sym)}&restrict_sr=on&sort=new&limit=20")
                    )
                    if parsed_r:
                        reddit_hit = True
                        for t_str, p_str, _ in parsed_r[:20]:
                            if rd_added >= src_cap:
                                break
                            before_n = len(rows)
                            add_record(sym, t_str, "", "Reddit (Subreddits RSS)", f"Reddit (r/{sub_name})", p_str)
                            if len(rows) > before_n:
                                rd_added += 1
                except Exception:
                    continue
            if not reddit_hit and len(rows) < target_items and rd_added < src_cap and (len(rows) - sym_start_n) < per_ticker_cap:
                for rq in [f"reddit options OR wallstreetbets {sym}", f"reddit stocks OR investing {sym}"]:
                    if rd_added >= src_cap:
                        break
                    for t_str, p_str, s_str in fetch_google_rss_feed(rq, limit=30):
                        if rd_added >= src_cap:
                            break
                        before_n = len(rows)
                        add_record(sym, t_str, "", "Reddit (Subreddits RSS)", s_str or "Reddit (Google RSS)", p_str)
                        if len(rows) > before_n:
                            rd_added += 1
    diagnostics = {k: f"OK ({v} raw items)" for k, v in diag_counts.items()}
    return pd.DataFrame(rows), diagnostics, raw_total


def compute_yang_zhang_vol(df: pd.DataFrame, window: int = 20) -> float:
    if len(df) < window + 2:
        rets = np.log(df["Close"] / df["Close"].shift(1)).dropna()
        return min(1.50, float(rets.std() * math.sqrt(252))) if len(rets) > 2 else 0.40
    o = np.log(df["Open"] / df["Close"].shift(1))
    c = np.log(df["Close"] / df["Open"])
    u = np.log(df["High"] / df["Open"])
    d = np.log(df["Low"] / df["Open"])
    rs = u * (u - c) + d * (d - c)
    k = 0.34 / (1.34 + (window + 1) / (window - 1))
    yz_var = o.rolling(window).var() + k * c.rolling(window).var() + (1.0 - k) * rs.rolling(window).mean()
    val = float(yz_var.dropna().iloc[-1]) if not yz_var.dropna().empty else 0.01
    return min(1.50, math.sqrt(max(val, 1e-6) * 252.0))


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0).rolling(period).mean()
    loss = (-delta.clip(upper=0.0)).rolling(period).mean().replace(0.0, np.nan)
    rs = gain / loss
    return 100.0 - (100.0 / (1.0 + rs))


def compute_triple_barrier_labels(
    df: pd.DataFrame,
    horizon: int = 5,
    tp_mult: float = 1.5,
    sl_mult: float = 1.0,
    horizon_days: Optional[int] = None,
    vol_regime_mult: float = 1.0,
) -> pd.Series:
    """DTE- and volatility-regime-aware triple-barrier labels with option friction haircut."""
    closes = df["Close"].values
    highs = df["High"].values
    lows = df["Low"].values
    atrs = df["atr_14"].values
    n = len(df)
    labels = np.full(n, np.nan, dtype=float)

    base_h = int(horizon_days) if horizon_days is not None else int(horizon)
    eff_h = max(2, min(15, base_h))
    regime_scale = float(np.clip(vol_regime_mult, 0.75, 1.50))
    eff_tp = tp_mult * regime_scale
    eff_sl = sl_mult * regime_scale

    for i in range(n - eff_h):
        c0, atr0 = closes[i], atrs[i]
        if not np.isfinite(c0) or not np.isfinite(atr0) or atr0 <= 0:
            continue
        # Dynamic spread/DTE-scaled friction floor (no extra arrays allocated)
        dyn_bps = 0.003 + 0.0002 * max(0, eff_h - 5)
        friction_pad = max(0.08 * atr0, dyn_bps * c0 * (eff_h / 5.0))
        upper = c0 + eff_tp * atr0 + friction_pad
        lower = c0 - eff_sl * atr0 - friction_pad
        hit = np.nan
        for j in range(1, eff_h + 1):
            if highs[i + j] >= upper and lows[i + j] <= lower:
                break  # both barriers inside one daily bar: order unknown, so no label
            if highs[i + j] >= upper:
                hit = 1.0
                break
            if lows[i + j] <= lower:
                hit = 0.0
                break
        else:
            j = 0
        if np.isnan(hit) and j == 0:
            net_ret = closes[i + eff_h] - c0
            min_move = max(0.35 * atr0, friction_pad * 1.15)
            if abs(net_ret) >= min_move:
                hit = 1.0 if net_ret > 0 else 0.0
            else:
                hit = np.nan
        labels[i] = hit
    return pd.Series(labels, index=df.index)


def score_models_walk_forward(
    hist: pd.DataFrame, macro_hist: Optional[pd.DataFrame] = None
) -> Dict[str, Any]:
    df = hist.copy()
    if isinstance(df.index, pd.DatetimeIndex):
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        df.index = df.index.normalize()

    df["ret1"] = df["Close"].pct_change(1)
    df["ret3"] = df["Close"].pct_change(3)
    df["ret5"] = df["Close"].pct_change(5)
    df["ret10"] = df["Close"].pct_change(10)
    _short_hist = len(df) < 300
    _mp_sma50 = 10 if _short_hist else 50
    _mp_bb = 10 if _short_hist else 20
    _mp_atr = 5 if _short_hist else 14
    _mp_10 = 5 if _short_hist else 10

    df["rsi_14"] = compute_rsi(df["Close"], 14)
    if _short_hist:
        df["rsi_14"] = df["rsi_14"].bfill().fillna(50.0)
    df["vol_10d"] = df["ret1"].rolling(10, min_periods=_mp_10).std()
    df["vol_chg"] = df["Volume"].pct_change(1).replace([np.inf, -np.inf], 0.0).fillna(0.0)
    df["hl_range"] = (df["High"] - df["Low"]) / df["Close"]
    df["sma10_ratio"] = df["Close"] / df["Close"].rolling(10, min_periods=_mp_10).mean() - 1.0
    df["sma50_ratio"] = df["Close"] / df["Close"].rolling(50, min_periods=_mp_sma50).mean() - 1.0
    ema_12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema_26 = df["Close"].ewm(span=26, adjust=False).mean()
    macd_line = ema_12 - ema_26
    macd_sig = macd_line.ewm(span=9, adjust=False).mean()
    df["macd_hist_pct"] = (macd_line - macd_sig) / df["Close"].replace(0.0, np.nan)
    ema_9 = df["Close"].ewm(span=9, adjust=False).mean()
    ema_21 = df["Close"].ewm(span=21, adjust=False).mean()
    df["ema9_21_ratio"] = (ema_9 / ema_21.replace(0.0, np.nan)) - 1.0

    tr = pd.concat(
        [df["High"] - df["Low"], (df["High"] - df["Close"].shift(1)).abs(), (df["Low"] - df["Close"].shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    df["atr_14"] = tr.rolling(14, min_periods=_mp_atr).mean()
    df["atr_pct"] = df["atr_14"] / df["Close"]
    bb_mid = df["Close"].rolling(20, min_periods=_mp_bb).mean()
    bb_std = df["Close"].rolling(20, min_periods=_mp_bb).std()
    df["bb_width"] = (4.0 * bb_std) / bb_mid.replace(0.0, np.nan)

    if macro_hist is not None and not macro_hist.empty:
        m_aligned = macro_hist.reindex(df.index).ffill().bfill()
        df["vix_lvl"] = m_aligned["vix"] if "vix" in m_aligned else 18.0
        df["vix_chg5"] = df["vix_lvl"].pct_change(5).fillna(0.0)
        spy_r5 = m_aligned["spy"].pct_change(5).fillna(0.0) if "spy" in m_aligned else 0.0
        qqq_r5 = m_aligned["qqq"].pct_change(5).fillna(0.0) if "qqq" in m_aligned else 0.0
        df["rs_spy_5d"] = df["ret5"] - spy_r5
        df["rs_qqq_5d"] = df["ret5"] - qqq_r5
    else:
        df["vix_lvl"], df["vix_chg5"], df["rs_spy_5d"], df["rs_qqq_5d"] = 18.0, 0.0, df["ret5"], df["ret5"]
    # v6_ml_acc: 6 high-signal regime & microstructure features (18 -> 24)
    df["gap_pct"] = ((df["Open"] - df["Close"].shift(1)) / df["Close"].shift(1).replace(0.0, np.nan)).fillna(0.0)
    df["ibs"] = ((df["Close"] - df["Low"]) / (df["High"] - df["Low"]).replace(0.0, np.nan)).fillna(0.5)
    vol_mu20 = df["Volume"].rolling(20, min_periods=_mp_bb).mean()
    vol_sd20 = df["Volume"].rolling(20, min_periods=_mp_bb).std().replace(0.0, np.nan)
    df["vol_z20"] = ((df["Volume"] - vol_mu20) / vol_sd20).clip(-4.0, 4.0).fillna(0.0)
    df["dist_hi20"] = (df["Close"] / df["High"].rolling(20, min_periods=_mp_bb).max().replace(0.0, np.nan)) - 1.0
    net_14 = (df["Close"] - df["Close"].shift(14)).abs()
    sum_tr14 = tr.rolling(14, min_periods=_mp_atr).sum().replace(0.0, np.nan)
    df["trend_eff14"] = (net_14 / sum_tr14).clip(0.0, 1.0).fillna(0.5)
    if macro_hist is not None and not macro_hist.empty and "spy" in m_aligned:
        spy_sma20 = m_aligned["spy"].rolling(20, min_periods=5).mean()
        df["spy_regime20"] = ((m_aligned["spy"] / spy_sma20.replace(0.0, np.nan)) - 1.0).fillna(0.0)
    else:
        df["spy_regime20"] = 0.0

    _cfg_min_dte = int(globals().get("min_dte", 2) or 2)
    _cfg_max_dte = globals().get("max_dte", 45)
    _max_dte_val = int(_cfg_max_dte) if _cfg_max_dte is not None else 45
    _mid_dte = max(2, min(21, int(round((_cfg_min_dte + min(_max_dte_val, 45)) * 0.5 * 0.7))))
    _yz_est = compute_yang_zhang_vol(df)
    _vol_mult = float(np.clip(_yz_est / 0.45, 0.80, 1.40))
    df["target"] = compute_triple_barrier_labels(
        df,
        horizon=5,
        tp_mult=1.0,
        sl_mult=1.0,
        horizon_days=_mid_dte,
        vol_regime_mult=_vol_mult,
    )
    _DROP_FEATS = {"vol_chg", "vix_chg5"} if len(df) >= 250 else {"vix_chg5"}
    feats = [
        f for f in [
            "ret1", "ret3", "ret5", "ret10", "rsi_14", "vol_10d", "vol_chg",
            "hl_range", "sma10_ratio", "sma50_ratio", "macd_hist_pct", "ema9_21_ratio",
            "atr_pct", "bb_width", "vix_lvl", "vix_chg5", "rs_spy_5d", "rs_qqq_5d",
            "gap_pct", "ibs", "vol_z20", "dist_hi20", "trend_eff14", "spy_regime20",
        ]
        if f not in _DROP_FEATS
    ]

    feat_clean = df.dropna(subset=feats).copy()
    latest_rsi = round(float(feat_clean["rsi_14"].iloc[-1]), 1) if not feat_clean.empty else 50.0
    train_df = feat_clean.dropna(subset=["target"]).reset_index(drop=True)

    if len(train_df) < MIN_TRAIN_DAYS or feat_clean.empty or len(np.unique(train_df["target"].astype(int).values)) < 2:
        default_m = {"acc": 50.0, "hc_acc": 50.0, "hc_n": 0, "prec": 50.0, "rec": 50.0, "f1": 50.0, "tp": 0, "fp": 0, "fn": 0, "tn": 0, "n": len(train_df)}
        return {
            "xgb": default_m, "gb": default_m, "rf": default_m, "et": default_m,
            "ada": default_m, "mlp": default_m, "lr": default_m,
            "ensemble_up_prob": 0.50, "best_acc": 50.0, "best_hc_acc": 50.0,
            "total_days": len(train_df), "rsi_14": latest_rsi,
            "untrained_history": True,
            "label_method": "Triple-Barrier (5d, +/-1.0x ATR)",
        }

    X = train_df[feats].values
    y = train_df["target"].astype(int).values
    X_live = feat_clean[feats].iloc[-1:].values
    _idx_age = np.arange(len(y) - 1, -1, -1, dtype=float)
    dyn_hl = 168.0 if (len(y) >= 250 and _vol_mult >= 1.05) else (220.0 if len(y) >= 250 else 120.0)
    sample_w = np.exp(-np.log(2.0) * _idx_age / dyn_hl)
    sample_w = sample_w / max(float(np.mean(sample_w)), 1e-9)
    n_pos = max(int(np.sum(y == 1)), 1)
    n_neg = max(int(np.sum(y == 0)), 1)
    pos_ratio = float(np.clip(n_neg / n_pos, 0.55, 1.85))
    _n_rows = len(train_df)
    _n_splits = 5 if _n_rows >= 150 else (4 if _n_rows >= 80 else 3)
    _eff_h = max(2, min(15, int(_mid_dte)))
    _purge_gap = max(_eff_h, min(21, int(round(_eff_h * 1.2)))) if _n_rows >= 80 else 3
    _embargo = max(2, int(round(_eff_h * 0.5))) if _n_rows >= 80 else 0
    _min_leaf_rf = 8 if _n_rows >= 150 else 3
    _min_leaf_et = 6 if _n_rows >= 150 else 3
    _min_child_xgb = 5 if _n_rows >= 150 else 2
    _mlp_early_stop = bool(_n_rows >= 150)
    tscv = TimeSeriesSplit(n_splits=_n_splits)

    def make_xgb():
        if HAS_XGB:
            dyn_trees = 180 if _n_rows >= 1200 else (140 if _n_rows >= 400 else 100)
            dyn_l1 = 1.5 if _n_rows < 600 else 1.0
            return XGBClassifier(
                n_estimators=dyn_trees, max_depth=3, learning_rate=0.035, subsample=0.8,
                colsample_bytree=0.70, min_child_weight=_min_child_xgb,
                reg_alpha=dyn_l1, reg_lambda=3.5, scale_pos_weight=pos_ratio,
                eval_metric="logloss", random_state=42, n_jobs=1,
            )
        return GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.04, random_state=42)

    builders = {
        "xgb": make_xgb,
        "gb": lambda: GradientBoostingClassifier(n_estimators=90, max_depth=3, learning_rate=0.04, subsample=0.8, random_state=42),
        "rf": lambda: RandomForestClassifier(n_estimators=160, max_depth=5, min_samples_leaf=_min_leaf_rf, class_weight="balanced", random_state=42, n_jobs=1),
        "et": lambda: ExtraTreesClassifier(n_estimators=160, max_depth=6, min_samples_leaf=_min_leaf_et, class_weight="balanced", random_state=42, n_jobs=1),
        "ada": lambda: AdaBoostClassifier(n_estimators=80, learning_rate=0.08, random_state=42),
        "mlp": lambda: make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(32, 16), alpha=0.05, max_iter=400, tol=1e-4, n_iter_no_change=10, early_stopping=_mlp_early_stop, random_state=42)),
        "lr": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.35, class_weight="balanced", max_iter=400)),
    }

    metrics_out: Dict[str, Any] = {}
    weighted_probs: List[Tuple[float, float]] = []
    fold_records: List[Dict[str, Any]] = []

    for key, builder in builders.items():
        y_true_all, y_pred_all, y_prob_all = [], [], []
        for fold_i, (tr_idx, te_idx) in enumerate(tscv.split(X)):
            tr_idx = tr_idx[:-_purge_gap] if len(tr_idx) > (_purge_gap + 20) else tr_idx
            te_idx = te_idx[_embargo:] if (_embargo > 0 and len(te_idx) > (_embargo + 5)) else te_idx
            if len(tr_idx) < 20 or len(te_idx) < 5 or len(np.unique(y[tr_idx])) < 2:
                continue
            w_tr = sample_w[tr_idx]
            clf = builder()
            if key == "lr":
                clf.fit(X[tr_idx], y[tr_idx], **{f"{clf.steps[-1][0]}__sample_weight": w_tr})
            elif key == "mlp":
                clf.fit(X[tr_idx], y[tr_idx])
            else:
                clf.fit(X[tr_idx], y[tr_idx], sample_weight=w_tr)
            probs = clf.predict_proba(X[te_idx])[:, 1]
            y_te_list = y[te_idx].tolist()
            p_te_list = probs.tolist()
            y_true_all.extend(y_te_list)
            y_pred_all.extend((probs >= 0.5).astype(int).tolist())
            y_prob_all.extend(p_te_list)
            fold_records.append({"key": key, "fold": fold_i, "y_te": y_te_list, "p_te": p_te_list})

        live_clf = builder()
        if key == "lr":
            live_clf.fit(X, y, **{f"{live_clf.steps[-1][0]}__sample_weight": sample_w})
        elif key == "mlp":
            live_clf.fit(X, y)
        else:
            live_clf.fit(X, y, sample_weight=sample_w)
        live_p = float(live_clf.predict_proba(X_live)[0][1])
        if not y_true_all:
            metrics_out[key] = {"acc": 50.0, "hc_acc": 50.0, "hc_n": 0, "prec": 50.0, "rec": 50.0, "f1": 50.0, "tp": 0, "fp": 0, "fn": 0, "tn": 0, "n": 0}
            weighted_probs.append((live_p, 0.25))
            continue

        cm = confusion_matrix(y_true_all, y_pred_all, labels=[1, 0])
        tp, fn, fp, tn = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
        hc_true, hc_pred = [], []
        for yt, yp, pr in zip(y_true_all, y_pred_all, y_prob_all):
            if pr >= CONFIDENCE_THRESHOLD or pr <= (1.0 - CONFIDENCE_THRESHOLD):
                hc_true.append(yt)
                hc_pred.append(yp)
        hc_acc = round(float(accuracy_score(hc_true, hc_pred)) * 100.0, 1) if hc_true else 50.0
        acc_val = round(float(accuracy_score(y_true_all, y_pred_all)) * 100.0, 1)
        f1_val = round(float(f1_score(y_true_all, y_pred_all, zero_division=0)) * 100.0, 1)
        _brier = float(brier_score_loss(y_true_all, np.clip(np.asarray(y_prob_all, dtype=float), 1e-6, 1.0 - 1e-6)))
        dyn_hc_min = max(20, min(40, int(0.05 * len(y_true_all))))
        w_m = 0.0 if (hc_acc < 52.0 or len(hc_true) < dyn_hc_min) else max(0.0, 0.25 - _brier)
        hc_gated_acc = hc_acc if len(hc_true) >= 25 else 50.0
        quality_score = round(hc_gated_acc - (_brier * 100.0), 2)
        weighted_probs.append((live_p, w_m))

        metrics_out[key] = {
            "acc": acc_val, "hc_acc": hc_acc, "hc_n": len(hc_true),
            "prec": round(float(precision_score(y_true_all, y_pred_all, zero_division=0)) * 100.0, 1),
            "rec": round(float(recall_score(y_true_all, y_pred_all, zero_division=0)) * 100.0, 1),
            "f1": f1_val, "tp": tp, "fp": fp, "fn": fn, "tn": tn, "n": len(y_true_all),
            "quality_score": quality_score,
        }

    # V6: equal-weight ensemble (weights fixed in advance), judged only on out-of-fold predictions.
    by_fold: Dict[int, List[Dict[str, Any]]] = {}
    for fr in fold_records:
        by_fold.setdefault(fr["fold"], []).append(fr)
    oof_p = np.concatenate([np.mean([fr["p_te"] for fr in frs], axis=0) for frs in by_fold.values()]) if by_fold else np.array([])
    oof_y = np.concatenate([np.asarray(frs[0]["y_te"], dtype=int) for frs in by_fold.values()]) if by_fold else np.array([])
    calibrated_prob, edge_ok, oof_acc, edge_floor = 0.50, False, 50.0, 100.0
    if len(oof_y) >= 60 and len(set(oof_y.tolist())) == 2:
        acc_o = float(np.mean((oof_p >= 0.5).astype(int) == oof_y))
        base_o = float(max(np.mean(oof_y), 1.0 - np.mean(oof_y)))
        n_eff = max(10.0, len(oof_y) / float(_eff_h))  # labels overlap for _eff_h days
        need = base_o + 1.645 * math.sqrt(0.25 / n_eff)  # must beat always-guess-the-majority at ~95%
        oof_acc, edge_floor = round(acc_o * 100.0, 1), round(need * 100.0, 1)
        edge_ok = bool(acc_o > need)
        if edge_ok:
            platt = LogisticRegression(C=0.5, max_iter=200).fit(oof_p.reshape(-1, 1), oof_y)
            live_mean = float(np.mean([p for p, _ in weighted_probs]))
            calibrated_prob = float(platt.predict_proba(np.array([[live_mean]]))[0][1])
    metrics_out["edge_ok"], metrics_out["oof_acc"], metrics_out["edge_floor"] = edge_ok, oof_acc, edge_floor

    metrics_out["ensemble_up_prob"] = round(max(0.05, min(0.95, calibrated_prob)), 3)
    all_model_keys = ["xgb", "gb", "rf", "et", "ada", "mlp", "lr"]
    metrics_out["best_acc"] = max(metrics_out[k]["acc"] for k in all_model_keys)
    metrics_out["best_hc_acc"] = max(metrics_out[k]["hc_acc"] for k in all_model_keys)
    metrics_out["total_days"] = len(train_df)
    metrics_out["rsi_14"] = latest_rsi
    cm_tot_xgb = int(metrics_out.get("xgb", {}).get("tp", 0)) + int(metrics_out.get("xgb", {}).get("fn", 0)) + int(metrics_out.get("xgb", {}).get("fp", 0)) + int(metrics_out.get("xgb", {}).get("tn", 0))
    metrics_out["untrained_history"] = bool(cm_tot_xgb == 0)
    metrics_out["label_method"] = "Triple-Barrier (5d, +/-1.0x ATR, Platt-Calibrated)"
    metrics_out["schema_ver"] = ML_SCHEMA_VER
    return metrics_out


US_MARKET_HOLIDAYS = {
    "2026-12-25", "2027-01-01", "2027-01-18", "2027-02-15",
    "2027-03-26", "2027-05-31", "2027-06-18", "2027-07-05",
    "2027-09-06", "2027-11-25", "2027-12-24",
}

def _is_market_closed_day(dt: datetime) -> bool:
    return dt.weekday() >= 5 or dt.strftime("%Y-%m-%d") in US_MARKET_HOLIDAYS

def next_trading_day(dt: datetime) -> datetime:
    nxt = dt + timedelta(days=1)
    while _is_market_closed_day(nxt):
        nxt += timedelta(days=1)
    return nxt


def build_dynamic_entry_exit_schedule(
    now_est: datetime, exp_str: str, dte: int, rt_mode: Dict[str, str], ext_eligible: bool = False
) -> Dict[str, str]:
    active_key, sub_win = rt_mode["active_key"], rt_mode.get("sub_window", "")
    five_min_ahead = now_est + timedelta(minutes=5)
    if active_key == "PREMARKET":
        if sub_win == "PREMARKET_GTH" and ext_eligible:
            entry_dt = five_min_ahead
            order_tif = "Day Limit (ETF Ext-Hrs — 7:30 AM-9:25 AM EST)"
            session_guidance = "Designated ETF Ext-Hrs Eligible: Can trade Day Limit now (7:30 AM-9:25 AM EST), or wait until 9:45 AM EST for tighter RTH spreads & 15-min ORB."
        else:
            orb_ready_dt = now_est.replace(hour=9, minute=46, second=0, microsecond=0)
            entry_dt = max(orb_ready_dt, five_min_ahead)
            order_tif = "Day (Queue at 9:30 AM EST, confirm 9:45 AM EST ORB)"
            session_guidance = "Pre-Market Run: Stage Limit order before bell; confirm fill at 9:45 AM EST after 15-min ORB & VWAP establish."
    elif active_key == "BUY_AT_OPEN":
        orb_ready_dt = now_est.replace(hour=9, minute=46, second=0, microsecond=0)
        entry_dt = max(orb_ready_dt, five_min_ahead)
        order_tif = "Day (Limit at Mid only - avoid opening bell Market orders)"
        session_guidance = "Buy at Open Run: Wait for first 5-15m candle close outside ORB & on correct side of VWAP before hitting Limit at Mid."
    elif active_key == "INTRADAY":
        entry_dt = five_min_ahead
        order_tif = "Day (Limit at Mid immediately on trigger)"
        session_guidance = (
            "Intraday Power Hour Run: Quick momentum scalp only; exit strictly before 3:45 PM EST to avoid closing pin risk."
            if (now_est.hour * 60 + now_est.minute) >= 840
            else "Intraday Run: Enter immediately via Limit at Mid once automated ORB, VWAP, and SPY/QQQ checks show PASS."
        )
    else:
        if sub_win == "CURB" and ext_eligible:
            entry_dt = now_est + timedelta(minutes=1)
            order_tif = "Day Limit (ETF Late RTH — 4:00 PM-4:15 PM EST)"
            session_guidance = "Designated ETF Late RTH Window (4:00 PM-4:15 PM EST): Tradable via Day Limit."
        else:
            base_d = next_trading_day(now_est) if (now_est.weekday() >= 5 or (now_est.hour * 60 + now_est.minute) >= 960) else now_est
            entry_dt = base_d.replace(hour=9, minute=45, second=0, microsecond=0)
            order_tif = "Next-Day Limit (Stage at 9:30 AM EST, confirm 9:45 AM EST ORB)"
            session_guidance = "After-Hours Run: Equity options closed at 4:00 PM EST. Re-run at 9:46 AM EST next trading day to refresh live spreads and ORB."

    exp_dt = datetime.strptime(exp_str, "%Y-%m-%d").replace(tzinfo=EST_TZ)
    same_day_intraday_exit = entry_dt.replace(hour=15, minute=30, second=0, microsecond=0)
    if same_day_intraday_exit <= entry_dt:
        same_day_intraday_exit = min(entry_dt + timedelta(minutes=45), entry_dt.replace(hour=15, minute=45, second=0, microsecond=0))

    if dte <= 2 or exp_dt.date() <= entry_dt.date():
        exit_dt = same_day_intraday_exit
    else:
        prior_day = exp_dt - timedelta(days=1)
        while _is_market_closed_day(prior_day):
            prior_day -= timedelta(days=1)
        exit_dt = same_day_intraday_exit if prior_day.date() <= entry_dt.date() else prior_day.replace(hour=14, minute=30, second=0, microsecond=0)

    return {
        "session": rt_mode["mode_name"], "order_tif": order_tif,
        "entry_est": fmt_est(entry_dt, include_date=True),
        "intraday_exit_est": fmt_est(same_day_intraday_exit, include_date=True),
        "exit_est": fmt_est(exit_dt, include_date=True),
        "session_guidance": session_guidance,
    }



def compute_touch_probability(spot: float, barrier: float, t_yrs: float, sigma: float, r: float = 0.042) -> int:
    """Reflection-principle probability (%) of touching a barrier before expiration."""
    if spot <= 0 or barrier <= 0 or t_yrs <= 0 or sigma <= 0:
        return 50
    if abs(barrier - spot) / spot < 0.0005:
        return 99
    b = math.log(barrier / spot)
    mu = r - 0.5 * sigma * sigma
    vol_sqrt_t = sigma * math.sqrt(t_yrs)
    if b > 0:
        d1 = (-b + mu * t_yrs) / vol_sqrt_t
        d2 = (-b - mu * t_yrs) / vol_sqrt_t
        exp_term = math.exp(max(-50.0, min(50.0, (2.0 * mu * b) / (sigma * sigma))))
        p = norm_cdf(d1) + exp_term * norm_cdf(d2)
    else:
        b_abs = abs(b)
        mu_neg = -mu
        d1 = (-b_abs + mu_neg * t_yrs) / vol_sqrt_t
        d2 = (-b_abs - mu_neg * t_yrs) / vol_sqrt_t
        exp_term = math.exp(max(-50.0, min(50.0, (2.0 * mu_neg * b_abs) / (sigma * sigma))))
        p = norm_cdf(d1) + exp_term * norm_cdf(d2)
    return int(max(1, min(99, round(p * 100.0))))

def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


import functools


@functools.lru_cache(maxsize=4096)
def compute_trading_time_years(now_est: datetime, exp_dt: datetime) -> float:
    """Computes trading-time T in years (trading minutes remaining / 98,280 trading mins per year)."""
    exp_close = exp_dt.replace(hour=16, minute=0, second=0, microsecond=0)
    if exp_close <= now_est:
        return 1.0 / 252.0
    total_mins = 0.0
    cur_date = now_est.date()
    end_date = exp_close.date()
    while cur_date <= end_date:
        if cur_date.weekday() < 5:
            if cur_date == now_est.date():
                cur_m = now_est.hour * 60 + now_est.minute
                if cur_m < 570:
                    total_mins += 390.0
                elif cur_m < 960:
                    total_mins += float(960 - cur_m)
            else:
                total_mins += 390.0
        cur_date += timedelta(days=1)
    return max(30.0, total_mins) / (252.0 * 390.0)


def bs_price_and_greeks(
    spot: float, strike: float, t_years: float, r: float, sigma: float, opt_type: str
) -> Tuple[float, float, float, float, float]:
    """Returns (price, delta, gamma, theta_per_day, vega_per_1pct) from Black-Scholes."""
    if t_years <= 0 or sigma <= 0 or spot <= 0 or strike <= 0:
        intrinsic = max(0.0, spot - strike) if opt_type == "CALL" else max(0.0, strike - spot)
        return round(intrinsic, 2), 0.0, 0.0, 0.0, 0.0
    sqrt_t = math.sqrt(t_years)
    d1 = (math.log(spot / strike) + (r + 0.5 * sigma * sigma) * t_years) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    pdf_d1 = norm_pdf(d1)
    gamma = pdf_d1 / (spot * sigma * sqrt_t)
    vega = (spot * pdf_d1 * sqrt_t) / 100.0
    if opt_type == "CALL":
        px = spot * norm_cdf(d1) - strike * math.exp(-r * t_years) * norm_cdf(d2)
        delta = norm_cdf(d1)
        theta = (-(spot * pdf_d1 * sigma) / (2.0 * sqrt_t) - r * strike * math.exp(-r * t_years) * norm_cdf(d2)) / 365.0
    else:
        px = strike * math.exp(-r * t_years) * norm_cdf(-d2) - spot * norm_cdf(-d1)
        delta = norm_cdf(d1) - 1.0
        theta = (-(spot * pdf_d1 * sigma) / (2.0 * sqrt_t) + r * strike * math.exp(-r * t_years) * norm_cdf(-d2)) / 365.0
    return round(max(0.01, px), 2), round(delta, 2), round(gamma, 4), round(theta, 2), round(vega, 3)


def implied_vol_from_mid(
    mid: float, spot: float, strike: float, t_years: float, r: float, opt_type: str
) -> float:
    """Bisection solver to back out true IV from the live market mid price."""
    if mid <= 0 or t_years <= 0 or spot <= 0 or strike <= 0:
        return 0.40
    lo, hi = 0.05, 3.00
    for _ in range(30):
        guess = 0.5 * (lo + hi)
        px, _, _, _, _ = bs_price_and_greeks(spot, strike, t_years, r, guess, opt_type)
        if px > mid:
            hi = guess
        else:
            lo = guess
    return round(0.5 * (lo + hi), 4)


def validate_card(card: Dict[str, Any]) -> None:
    """Fails loud on bad pricing, broken Greeks, invalid targets, or wrong session tags."""
    mid = (card["bid"] + card["ask"]) / 2.0
    assert mid > 0, "dead quote"
    assert abs(card["bs_fair"] - mid) / mid <= 0.15, "IV/pricing mismatch"
    assert card["gamma"] > 0 and card["vega"] > 0, "broken Greeks"
    assert abs(card["theta"]) < mid, "theta exceeds option price"
    assert card["target_px"] > card["ask"], "bad target (below ask)"
    if card["asset_class"] == "equity_option":
        assert card["session_code"] == "RTH", "invalid extended-hours tag"


def compute_chain_flow_metrics(
    chains: List[Tuple[str, pd.DataFrame, pd.DataFrame]], spot: float
) -> Dict[str, Any]:
    call_vol = put_vol = call_oi = put_oi = 0.0
    otm_call_ivs, otm_put_ivs = [], []
    for _, c_df, p_df in chains:
        if c_df is not None and not c_df.empty:
            call_vol += float(pd.to_numeric(c_df.get("volume", 0), errors="coerce").fillna(0).sum())
            call_oi += float(pd.to_numeric(c_df.get("openInterest", 0), errors="coerce").fillna(0).sum())
            if "strike" in c_df and "impliedVolatility" in c_df and spot > 0:
                otm_c = c_df[(c_df["strike"] > spot * 1.02) & (c_df["strike"] <= spot * 1.15)]
                otm_call_ivs.extend([v for v in pd.to_numeric(otm_c["impliedVolatility"], errors="coerce").dropna() if 0.05 < v < 3.0])
        if p_df is not None and not p_df.empty:
            put_vol += float(pd.to_numeric(p_df.get("volume", 0), errors="coerce").fillna(0).sum())
            put_oi += float(pd.to_numeric(p_df.get("openInterest", 0), errors="coerce").fillna(0).sum())
            if "strike" in p_df and "impliedVolatility" in p_df and spot > 0:
                otm_p = p_df[(p_df["strike"] < spot * 0.98) & (p_df["strike"] >= spot * 0.85)]
                otm_put_ivs.extend([v for v in pd.to_numeric(otm_p["impliedVolatility"], errors="coerce").dropna() if 0.05 < v < 3.0])

    pc_vol = round(put_vol / max(call_vol, 1.0), 2) if (call_vol + put_vol) > 0 else 1.0  # 1.0 = no volume data (neutral)
    has_chain_oi = (call_oi + put_oi) > 0
    pc_oi = round(put_oi / max(call_oi, 1.0), 2) if has_chain_oi else 0.0
    pc_oi_disp = f"{pc_oi:.2f}" if has_chain_oi else "N/A (Wknd)"
    iv_skew = round(((float(np.mean(otm_put_ivs)) if otm_put_ivs else 0.0) - (float(np.mean(otm_call_ivs)) if otm_call_ivs else 0.0)) * 100.0, 1)
    if has_chain_oi:
        flow_bias = "BULLISH FLOW" if (pc_vol <= 0.70 and pc_oi <= 0.85) else ("BEARISH FLOW" if (pc_vol >= 1.15 or pc_oi >= 1.25) else "BALANCED FLOW")
    else:
        flow_bias = "BULLISH FLOW" if pc_vol <= 0.70 else ("BEARISH FLOW" if pc_vol >= 1.15 else "BALANCED FLOW")
    return {"pc_vol": pc_vol, "pc_oi": pc_oi, "pc_oi_disp": pc_oi_disp, "iv_skew": iv_skew, "flow_bias": flow_bias, "flow_summary": f"P/C Vol:{pc_vol:.2f} | P/C OI:{pc_oi_disp} | IV Skew:{iv_skew:+.1f}% ({flow_bias})"}


_ML7: Dict[str, Any] = {}


def load_ml_v7(now_est: datetime) -> str:
    """Loads forecasts written by ml_v10.py (or an older ML if there are none). Out-of-date forecasts are not used."""
    _ML7.clear()
    p = next((q for q in (Path("cache") / f"ml_v{v}.pkl" for v in (10, 9, 7)) if q.exists()), Path("cache") / "ml_v10.pkl")
    _name = "ML " + p.stem[3:].upper()
    if not p.exists():
        return "[ML V10] No forecasts found: every contract is scored as a fair game. Run: python ml_v10.py --stock"
    with open(p, "rb") as fh:
        m = pickle.load(fh)
    done = now_est.date() if (now_est.hour * 60 + now_est.minute >= 975 and not _is_market_closed_day(now_est)) else now_est.date() - timedelta(days=1)
    while _is_market_closed_day(datetime(done.year, done.month, done.day)):
        done -= timedelta(days=1)
    prev = done - timedelta(days=1)
    while _is_market_closed_day(datetime(prev.year, prev.month, prev.day)):
        prev -= timedelta(days=1)
    # a pre-market forecast stays valid through that evening
    ok_from = prev if now_est.hour >= 16 else done
    if m["last_bar"] < str(ok_from):
        return f"[{_name}] Forecasts are old (data through {m['last_bar']}): NOT used. Run: python ml_v10.py --stock"
    _ML7.update(m)
    _ML7["name"] = _name
    bt = Path("cache") / "option_backtest_v7.json"
    own = Path("ml_v10_result.json")
    if _name == "ML V10":                                            # shown in the report: ML 10's own test, not an older one's
        _ML7["result"] = json.loads(own.read_text()).get("verdict", "untested") if own.exists() else "untested"
    _ML7["opt"] = json.loads(bt.read_text()).get("verdict", "untested") if bt.exists() else "untested"
    return f"[{_name}] {len(m['tickers'])} forecasts, data through {m['last_bar']} | move size: {'ON' if m['vol_ok'] else 'off'} | direction: {'ON' if m['dir_ok'] else 'off (no proven edge)'} | option backtest: {_ML7['opt']}"


def hold_days(entry_est: str, exit_est: str) -> float:
    """Trading time between this contract's entry and exit, in trading days."""
    m = [re.match(r"(\d\d/\d\d/\d{4}) (\d+:\d\d [AP]M)", x) for x in (entry_est, exit_est)]
    a, b = (datetime.strptime(" ".join(x.groups()), "%m/%d/%Y %I:%M %p") for x in m)
    left = lambda d: max(0.0, min(390.0, (d.hour * 60 + d.minute) - 570.0)) / 390.0
    n, d = 0, a
    while d.date() < b.date():
        d += timedelta(days=1)
        n += 0 if _is_market_closed_day(d) else 1
    return max(0.02, n + left(b) - left(a))


def live_vol_shift(sym: str, m7: Dict[str, Any]) -> float:
    """Raises or lowers the forecast using how much the stock has moved so far TODAY (from the 1- or 5-minute bars)."""
    test = _ML7.get("test") or {}
    bars = _FIVE_MIN_CACHE.get(sym)
    if not test.get("live_ok") or bars is None or bars.empty:
        return 1.0
    loc = bars.index.tz_convert(EST_TZ)
    mins = np.asarray(loc.hour * 60 + loc.minute)
    day = np.asarray(loc.strftime("%Y-%m-%d"))
    rth = (mins >= 570) & (mins < 960)
    today = datetime.now(EST_TZ).strftime("%Y-%m-%d")
    cur, prev = bars[rth & (day == today)], bars[rth & (day < today)]
    if cur.empty or prev.empty or _ML7.get("last_bar", "") >= today:
        return 1.0  # market not open yet, or today is already in the model
    share = (int(mins[rth & (day == today)][-1]) + int(bar_minutes) - 570) / 390.0
    if share < 0.08:
        return 1.0  # first half hour is too noisy
    o, h, l, c, pc = float(cur["Open"].iloc[0]), float(cur["High"].max()), float(cur["Low"].min()), float(cur["Close"].iloc[-1]), float(prev["Close"].iloc[-1])
    gk = max(1e-8, 0.5 * math.log(h / l) ** 2 - 0.386 * math.log(c / o) ** 2)
    pace = math.sqrt(gk / share + math.log(o / pc) ** 2)  # today's volatility at the current pace
    surprise = max(-1.5, min(1.5, math.log(pace / float(m7["day"]))))
    return math.exp(share * (float(test["live_b0"]) + float(test["live_b1"]) * surprise))  # full weight only by the close


def vol_for_hold(vol: Dict[int, float], days: float) -> float:
    ks = sorted(vol)
    if days <= ks[0]:
        return float(vol[ks[0]])
    if days >= ks[-1]:
        return float(vol[ks[-1]])
    return float(np.sqrt(np.interp(days, ks, [vol[k] ** 2 * k for k in ks]) / days))


def ml7_status(sym: str) -> str:
    """OK, or why this ticker has no usable ML forecast."""
    if not _ML7:
        return "NOT LOADED"
    m = (_ML7.get("tickers") or {}).get(sym)
    if m is None:
        d = (_ML7.get("untracked") or {}).get(sym)
        return f"UNTRACKED ({int(d)}d)" if d is not None else "NO ML FORECAST"
    days = int(m.get("days", 9999))
    return "OK" if days >= int(min_ml_days) else f"UNTRACKED ({days}d)"


def vol_edge_per_share(mid: float, spot: float, strike: float, t_yrs: float, opt_type: str, vol: float, horizon: float) -> Tuple[float, float]:
    """Extra option value if the stock moves at the forecast volatility for the next `horizon` trading days (entry to exit), then as the market expects."""
    iv = implied_vol_from_mid(mid, spot, strike, t_yrs, 0.042, opt_type)
    near = min(t_yrs, horizon / 252.0)
    blend = math.sqrt((vol * vol * near + iv * iv * (t_yrs - near)) / t_yrs)
    a = bs_price_and_greeks(spot, strike, t_yrs, 0.042, blend, opt_type)[0]
    b = bs_price_and_greeks(spot, strike, t_yrs, 0.042, iv, opt_type)[0]
    return a - b, iv


def find_top_roi_contracts(
    tickers: List[str],
    client: CurlCacheClient,
    sent_df: pd.DataFrame,
    benchmarks: Dict[str, Dict[str, Any]],
    macro_hist: pd.DataFrame,
    qty: int,
    max_contract_cost: float,
    now_est: datetime,
    rt_mode: Dict[str, str],
    filter_side: str = "ALL",
    require_confirmed: bool = False,
    filter_rsi: bool = True,
    min_profit: float = 50.00,
    min_opt_px: float = 0.20,
    min_stock_px: float = 15.00,
    max_expirations: int = 6,
    min_dte: int = 1,
    limit_contracts: int = 60,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, Any]], str]:
    candidates: List[Dict[str, Any]] = []
    model_summary_map: Dict[str, Dict[str, Any]] = {}
    blocked_counts: Dict[str, int] = {}
    safe_qty = max(1, int(qty))
    sides = ["CALL", "PUT"] if filter_side == "ALL" else [filter_side]

    for sym in tickers:
        try:
            hist = fetch_alpaca_daily_bars(sym, start_date=HISTORY_START_DATE)
            if hist is None or hist.empty or len(hist) < 30:
                continue

            spot = float(hist["Close"].dropna().iloc[-1])
            if len(tickers) > 1 and spot < min_stock_px:
                continue
            yz_vol = compute_yang_zhang_vol(hist)
            ml_scores = score_models_walk_forward(hist, macro_hist=macro_hist)
            lv = compute_intraday_levels(sym, spot)
            if rt_mode.get("active_key") == "AFTER_HOURS" and float(lv.get("rth_close", 0.0) or 0.0) > 0:
                live_spot = float(lv["rth_close"])
            else:
                live_spot = lv["spot"] if lv["spot"] > 0 else spot

            sym_news = sent_df[sent_df["ticker"] == sym] if not sent_df.empty else pd.DataFrame()
            if not sym_news.empty:
                vader_mean, vader_n = float(sym_news["compound"].mean()), len(sym_news)
            else:
                vader_mean, vader_n = 0.0, 0

            vader_bias = "BULLISH" if vader_mean >= 0.05 else ("BEARISH" if vader_mean <= -0.05 else "NEUTRAL")
            model_summary_map[sym] = {
                "spot": round(live_spot, 2), "yz_vol": round(yz_vol * 100.0, 1),
                "vader_mean": round(vader_mean, 4), "vader_bias": vader_bias,
                "vader_n": vader_n, "rsi_14": ml_scores["rsi_14"], "levels": lv, "ml": ml_scores,
            }

            ext_info = get_ext_options_eligibility(sym)
            next_earn_dt = fetch_next_earnings_date_nasdaq(sym, client, now_est)
            model_summary_map[sym]["next_earn_dt"] = next_earn_dt
            safe_min_dte = max(1, int(min_dte))
            chains = load_alpaca_option_chains(sym, now_est=now_est, max_expirations=max_expirations, min_dte=safe_min_dte, spot=live_spot)
            flow_info = compute_chain_flow_metrics(chains, live_spot)
            model_summary_map[sym]["flow"] = flow_info

            chain_has_oi = any(
                (df_x is not None and not df_x.empty and "openInterest" in df_x.columns and (pd.to_numeric(df_x["openInterest"], errors="coerce").fillna(0) > 0).any())
                for _, c_x, p_x in chains
                for df_x in (c_x, p_x)
            )

            _tr_s = pd.concat(
                [hist["High"] - hist["Low"], (hist["High"] - hist["Close"].shift(1)).abs(), (hist["Low"] - hist["Close"].shift(1)).abs()],
                axis=1,
            ).max(axis=1)
            _atr14 = float(_tr_s.tail(14).mean()) if len(_tr_s.dropna()) >= 14 else 0.0
            _cap_dte = globals().get("max_dte", None)

            for exp, calls_df, puts_df in chains:
                exp_dt = datetime.strptime(exp, "%Y-%m-%d").replace(tzinfo=EST_TZ)
                raw_dte = (exp_dt.date() - now_est.date()).days
                if raw_dte < safe_min_dte or (_cap_dte is not None and raw_dte > int(_cap_dte)):
                    continue
                dte = max(safe_min_dte, raw_dte)
                t_yrs = compute_trading_time_years(now_est, exp_dt)
                timing = build_dynamic_entry_exit_schedule(now_est, exp, dte, rt_mode, ext_eligible=ext_info["eligible"])
                spans_earnings = bool(next_earn_dt is not None and (now_est.date() <= next_earn_dt.date() <= exp_dt.date()))
                if spans_earnings and next_earn_dt is not None:
                    earn_lbl = next_earn_dt.strftime("%b %d")
                    earnings_flag, earnings_tag = f"Spans Earnings ({earn_lbl})", f"[Earnings Risk: {earn_lbl}]"
                elif next_earn_dt is None and sym not in KNOWN_ETFS:
                    earnings_flag, earnings_tag = "Earnings Date Unknown", "[Earnings Unknown]"
                else:
                    earnings_flag, earnings_tag = "Clean (No Earnings)", "[No Earnings]"

                for opt_type in sides:
                    df_side = calls_df if opt_type == "CALL" else puts_df
                    if df_side is None or df_side.empty:
                        continue

                    for r in df_side.to_dict("records"):
                        strike = float(r.get("strike", 0.0))
                        bid = max(0.0, float(r.get("bid", 0.0) or 0.0))
                        ask = max(0.0, float(r.get("ask", 0.0) or 0.0))
                        last_px = max(0.0, float(r.get("lastPrice", 0.0) or 0.0))
                        vol = int(r.get("volume", 0) or 0)
                        oi = int(r.get("openInterest", 0) or 0)
                        iv = float(r.get("impliedVolatility", 0.0) or 0.0)

                        mid = (bid + ask) / 2.0 if (bid > 0 and ask >= bid) else (last_px if last_px > 0 else max(bid, ask))
                        if mid < min_opt_px:
                            continue
                        if bid <= 0:
                            continue
                        if chain_has_oi and oi < 100:
                            continue

                        eff_bid = round(bid if bid > 0 else max(0.01, mid * 0.92), 2)
                        eff_ask = round(ask if ask > eff_bid else mid * 1.08, 2)
                        spread_usd = round(max(0.0, eff_ask - eff_bid), 2)
                        spread_pct = round((spread_usd / max(mid, 0.01)) * 100.0, 1)

                        entry_fill = eff_ask
                        round_trip_fees = round(FIDELITY_FEE * 2.0 * safe_qty, 2)
                        unit_cost = round(entry_fill * 100.0, 2)
                        if unit_cost > max_contract_cost:
                            continue

                        dyn_guard = compute_dynamic_guardrails(mid, hist, live_spot, rt_mode)
                        live_chk = evaluate_live_checks(sym, opt_type, live_spot, lv, benchmarks, ml_scores["rsi_14"], spread_pct, spread_usd, dyn_guard)

                        total_cost = round(unit_cost * safe_qty, 2)
                        all_in_cost = round(total_cost + round_trip_fees, 2)

                        sigma_iv = iv if (0.05 < iv < 3.0) else implied_vol_from_mid(mid, live_spot, strike, t_yrs, 0.042, opt_type)
                        bs_fair, bs_delta, bs_gamma, bs_theta, bs_vega = bs_price_and_greeks(live_spot, strike, t_yrs, 0.042, sigma_iv, opt_type)
                        if abs(bs_fair - mid) / max(mid, 0.01) > 0.05:
                            sigma_iv = implied_vol_from_mid(mid, live_spot, strike, t_yrs, 0.042, opt_type)
                            bs_fair, bs_delta, bs_gamma, bs_theta, bs_vega = bs_price_and_greeks(live_spot, strike, t_yrs, 0.042, sigma_iv, opt_type)

                        iv_rv_ratio = round(sigma_iv / max(yz_vol, 0.10), 2)
                        exit_sigma = sigma_iv * (0.88 if iv_rv_ratio > 1.25 else 0.96)

                        delta = bs_delta
                        gamma = bs_gamma
                        theta = bs_theta
                        vega = bs_vega
                        otm_pct = round(abs(strike - live_spot) / max(live_spot, 1.0) * 100.0, 1)
                        mny_lbl = "ITM" if ((opt_type == "CALL" and strike < live_spot) or (opt_type == "PUT" and strike > live_spot)) else "OTM"
                        touch_pct = compute_touch_probability(live_spot, strike, t_yrs, sigma_iv, 0.042)

                        move_vol = min(sigma_iv, yz_vol, 1.25)
                        move_span = live_spot * move_vol * math.sqrt(t_yrs) * float(globals().get("target_move", 0.25))  # Audit-calibrated 50% tgt
                        target_spot = round(live_spot + move_span, 2) if opt_type == "CALL" else round(max(0.5, live_spot - move_span), 2)
                        t_rem = max(0.5 / 252.0, t_yrs * 0.75)  # Proportional remaining time for calibrated target
                        proj_mid, _, _, _, _ = bs_price_and_greeks(target_spot, strike, t_rem, 0.042, exit_sigma, opt_type)
                        half_spread = max(0.01, spread_usd * 0.50)
                        proj_px = round(max(0.01, proj_mid - half_spread), 2)

                        cash_out = round(max(0.0, (proj_px * 100.0 * safe_qty) - round_trip_fees), 2)
                        gross_win = round(((proj_px - entry_fill) * 100.0 * safe_qty) - round_trip_fees, 2)
                        if gross_win < min_profit:
                            blocked_counts["below min_gross_profit"] = blocked_counts.get("below min_gross_profit", 0) + 1
                            continue
                        roi_pct = round((gross_win / max(total_cost, 1.0)) * 100.0, 1)
                        stop_px = round(max(0.01, entry_fill * float(stop_keep)), 2)
                        stop_lim_px = round(max(0.01, entry_fill * max(0.0, float(stop_keep) - 0.05)), 2)
                        safety_risk = round(-(((entry_fill - stop_px) * 100.0 * safe_qty) + round_trip_fees), 2)

                        dir_vader = vader_mean if opt_type == "CALL" else -vader_mean
                        # V6: Win Prob = chance this contract sells at target before its stop, not a stock-direction score.
                        # With no directional edge an option is a fair game: P = (bid - stop) / (target - stop).
                        m7 = (_ML7.get("tickers") or {}).get(sym)
                        ml_status = ml7_status(sym)
                        if ml_status not in ("OK", "NOT LOADED"):
                            m7 = None  # too little history: score as a fair game
                        vol_edge, vol_fcst, iv_tt = 0.0, 0.0, sigma_iv
                        if m7 and _ML7.get("vol_ok"):
                            _hold = hold_days(timing["entry_est"], timing["exit_est"])
                            if "_shift" not in m7:
                                m7["_shift"] = live_vol_shift(sym, m7)
                            vol_fcst = vol_for_hold(m7["vol"], _hold) * m7["_shift"]
                            vol_edge, iv_tt = vol_edge_per_share(mid, live_spot, strike, t_yrs, opt_type, vol_fcst, _hold)
                            # a near target or stop ends the trade early, so only that share of the edge is earned
                            _rate = max(1e-9, (delta * live_spot * iv_tt) ** 2)
                            _days = max(0.0, proj_px - mid) * max(0.0, mid - stop_px) / _rate * 252.0
                            vol_edge *= min(1.0, _days / _hold)
                            if vol_edge > 0 and _ML7.get("opt") == "failed":
                                vol_edge = 0.0  # did not make money on past option prices
                            if vol_edge > 0 and not earnings_flag.startswith("Clean"):
                                vol_edge = 0.0  # high implied vol may be pricing an event the model cannot see
                        # half credit: the market's own volatility estimate deserves weight too
                        fair_p = min(0.95, max(0.02, (eff_bid + 0.5 * vol_edge - stop_px) / max(proj_px - stop_px, 0.01)))
                        ml_edge = bool(m7 and _ML7.get("dir_ok") and abs(float(m7["up"]) - 0.5) > 1e-6)
                        up_p = min(0.90, max(0.10, float(m7["up"]))) if ml_edge else 0.50
                        dir_ml_prob = up_p if opt_type == "CALL" else 1.0 - up_p
                        _odds = (fair_p / (1.0 - fair_p)) * (dir_ml_prob / (1.0 - dir_ml_prob))
                        win_p = _odds / (1.0 + _odds)
                        win_prob_int = int(round(win_p * 100.0))
                        ev_usd = round(win_p * gross_win - (1.0 - win_p) * abs(safety_risk), 2)
                        breakeven_p = round(abs(safety_risk) / max(abs(safety_risk) + gross_win, 0.01) * 100.0, 1)
                        best_hc_acc_val = round(float((_ML7.get("test") or {}).get("dir_acc", 0.5)) * 100.0, 1)
                        ml_hc_tag = "EDGE" if ml_edge else "NO-EDGE"
                        if ml_edge and dir_ml_prob >= 0.55 and ev_usd > 0:
                            conf_gate, conf_rank = "HIGH-CONF GO", 2
                        elif ml_edge and dir_ml_prob > 0.50:
                            conf_gate, conf_rank = "MODERATE", 1
                        elif vol_edge > 0 and ev_usd > 0 and dir_ml_prob >= 0.50:
                            conf_gate, conf_rank = ("MOVE-SIZE EDGE" if _ML7.get("opt") == "passed" else "MOVE-SIZE (UNTESTED)"), 1
                        elif not ml_edge:
                            conf_gate, conf_rank = "NO PROVEN EDGE", 0
                        else:
                            conf_gate, conf_rank = "LOW-CONF WATCH", -1
                        if ml_status not in ("OK", "NOT LOADED"):
                            conf_gate, conf_rank = ml_status, -1
                        ticker_tier = 1 if sym in TIER_A_TICKERS else (-1 if sym in TIER_C_TICKERS else 0)
                        ticker_tier_lbl = "TIER-A" if ticker_tier == 1 else ("TIER-C" if ticker_tier == -1 else "TIER-B")

                        flow_adj = (
                            6.0 if (opt_type == "CALL" and flow_info["flow_bias"] == "BULLISH FLOW") or (opt_type == "PUT" and flow_info["flow_bias"] == "BEARISH FLOW")
                            else (-6.0 if (opt_type == "CALL" and flow_info["flow_bias"] == "BEARISH FLOW") or (opt_type == "PUT" and flow_info["flow_bias"] == "BULLISH FLOW") else 0.0)
                        )
                        vader_contract_score = round(max(0.0, min(100.0, 50.0 + dir_vader * 30.0 + (dir_ml_prob - 0.5) * 40.0 + flow_adj)), 1)

                        atr_buf = round(min(0.35 * max(_atr14, 0.0), 0.012 * max(live_spot, 0.01)), 2)

                        if opt_type == "CALL":
                            trig_px = round(max(lv["orb_high"], lv["vwap"]) + atr_buf, 2)
                            trig_met = live_spot >= trig_px
                            trig_tag = "[TRIGGERED]" if trig_met else f"[WAIT FOR TRIGGER: ${max(0.0, trig_px - live_spot):.2f} away]"
                            stock_inval = min(lv["orb_mid"], lv["vwap"], round(live_spot * 0.97, 2))
                            price_rule = f"{trig_tag} Enter ONLY if {sym} >= ${trig_px:.2f} (buf ${atr_buf:.2f} | Next Resist PDH: ${lv['pdh']:.2f})"
                            inval_rule = f"Hard Invalidation: Exit if {sym} <= ${stock_inval:.2f} OR option hits ${stop_px:.2f} (Trail BE @ 50% tgt)"
                        else:
                            trig_px = round(min(lv["orb_low"], lv["vwap"]) - atr_buf, 2)
                            trig_met = live_spot <= trig_px
                            trig_tag = "[TRIGGERED]" if trig_met else f"[WAIT FOR TRIGGER: ${max(0.0, live_spot - trig_px):.2f} away]"
                            stock_inval = max(lv["orb_mid"], lv["vwap"], round(live_spot * 1.03, 2))
                            price_rule = f"{trig_tag} Enter ONLY if {sym} <= ${trig_px:.2f} (buf ${atr_buf:.2f} | Next Support PDL: ${lv['pdl']:.2f})"
                            inval_rule = f"Hard Invalidation: Exit if {sym} >= ${stock_inval:.2f} OR option hits ${stop_px:.2f} (Trail BE @ 50% tgt)"

                        flow_div = (
                            (opt_type == "CALL" and flow_info["flow_bias"] == "BEARISH FLOW")
                            or (opt_type == "PUT" and flow_info["flow_bias"] == "BULLISH FLOW")
                        )
                        flow_div_tag = " [FLOW DIVERGENCE]" if flow_div else ""
                        myvco_dte_ok = (5 <= dte <= 45)
                        myvco_tag = "[MYVCO 5-45 DTE]" if myvco_dte_ok else f"[LEAPS {dte}d]"
                        rvol_tag = "PASS" if live_chk["rvol_ok"] else "LOW"
                        spread_tag = "PASS" if live_chk["spread_ok"] else "WIDE-LIMIT ONLY"
                        iv_note = "HIGH IV/RV (Crush Risk)" if iv_rv_ratio > 1.25 else "IV/RV Fair"
                        yz_warn_tag = " [HIGH YZ>=120%]" if yz_vol >= 1.20 else ""
                        extra_guard = (
                            f"RVOL: {lv['rvol']:.2f}x [{rvol_tag} vs >={dyn_guard['rvol_min']:.2f}x] | "
                            f"RSI(14): {ml_scores['rsi_14']:.1f} [{live_chk['rsi_note']}] | "
                            f"Spread: {spread_pct:.1f}% (${spread_usd:.2f}) [{spread_tag}] | "
                            f"IV/RV: {iv_rv_ratio:.2f}x (YZ:{yz_vol*100:.0f}%, {iv_note}){yz_warn_tag} | {ticker_tier_lbl} | ML:{ml_hc_tag}({best_hc_acc_val:.1f}%) | {flow_info['flow_summary']}{flow_div_tag} | {myvco_tag} | {earnings_flag}"
                        )
                        greeks_vader = (
                            f"Delta:{delta:+.2f} Gamma:{gamma:.3f} Theta:{theta:+.2f} Vega:{vega:.2f} IV:{int(round(sigma_iv*100))}% "
                            f"(YZ:{yz_vol*100:.0f}%, {otm_pct:.1f}% {mny_lbl}) | {earnings_flag} | Touch:{touch_pct}% | {live_chk['live_status']}"
                        )
                        reason = (
                            f"{sym} @ ${live_spot:.2f} | Status: {live_chk['live_status']} | "
                            f"ML Gate: {conf_gate} (direction {dir_ml_prob*100:.1f}%; out-of-fold acc {best_hc_acc_val:.1f}%) | "
                            f"VADER {vader_mean:+.3f} ({vader_bias}) | Target ${proj_px:.2f} (+{roi_pct:.1f}% ROI)."
                        )

                        card_rec = {
                            "contract_symbol": str(r.get("contractSymbol", "")), "ticker": sym,
                            "asset_class": ext_info["asset_class"], "session_code": ext_info["session_code"],
                            "ext_opt_eligible": ext_info["eligible"], "ext_opt_tag": ext_info["tag"],
                            "ext_opt_short": ext_info["short_tag"], "ext_opt_broker_note": ext_info["broker_note"],
                            "type": opt_type, "session_tag": rt_mode["mode_tag"], "expiration": exp,
                            "spans_earnings": spans_earnings, "earnings_flag": earnings_flag, "earnings_tag": earnings_tag,
                            "dte": dte, "strike": strike, "qty": safe_qty, "spot": round(live_spot, 2),
                            "bid": eff_bid, "mid": round(mid, 2), "ask": eff_ask,
                            "spread_pct": spread_pct, "spread_usd": spread_usd, "spread_ok": live_chk["spread_ok"],
                            "orb_ok": live_chk["orb_ok"], "vwap_ok": live_chk["vwap_ok"],
                            "rvol_ok": live_chk["rvol_ok"], "rsi_ok": live_chk["rsi_ok"],
                            "contract_filter_line": live_chk["contract_filter_line"],
                            "bs_fair": bs_fair, "delta": delta, "gamma": gamma, "theta": theta, "vega": vega,
                            "iv_pct": int(round(sigma_iv * 100)), "yz_vol_pct": round(yz_vol * 100.0, 1),
                            "iv_rv_ratio": iv_rv_ratio, "pc_vol_ratio": flow_info["pc_vol"],
                            "pc_oi_ratio": flow_info["pc_oi"], "iv_skew_pct": flow_info["iv_skew"],
                            "flow_bias": flow_info["flow_bias"], "otm_pct": otm_pct, "touch_pct": touch_pct,
                            "conf_gate": conf_gate, "conf_rank": conf_rank, "live_status": live_chk["live_status"],
                            "core_passed": live_chk["core_passed"], "passed_checks": live_chk["total_passed"],
                            "auto_check_summary": live_chk["auto_check_summary"], "greeks_vader": greeks_vader,
                            "unit_cost": unit_cost, "total_cost": total_cost, "all_in_cost": all_in_cost,
                            "target_px": proj_px, "target_spot": target_spot, "stock_inval": stock_inval,
                            "stop_px": stop_px, "stop_lim_px": stop_lim_px, "safety_risk": safety_risk,
                            "cash_out": cash_out, "gross_win": gross_win, "roi_pct": roi_pct,
                            "win_prob": win_prob_int, "breakeven_prob": breakeven_p, "ev_usd": ev_usd, "ml_status": ml_status, "vol_forecast_pct": round(vol_fcst * 100.0, 1), "implied_vol_pct": round(iv_tt * 100.0, 1), "hold_days": round(hold_days(timing["entry_est"], timing["exit_est"]), 1), "vol_edge_usd": round(vol_edge * 100.0, 2), "volume": vol, "open_interest": oi,
                            "vader_compound": round(vader_mean, 4), "vader_score": vader_contract_score,
                            "session": timing["session"], "order_tif": timing["order_tif"],
                            "entry_est": timing["entry_est"], "intraday_exit_est": timing["intraday_exit_est"],
                            "exit_est": timing["exit_est"], "session_guidance": timing["session_guidance"],
                            "trigger_px": trig_px, "trigger_met": trig_met, "atr_buf": atr_buf,
                            "flow_divergence": flow_div, "myvco_dte_ok": myvco_dte_ok, "ticker_tier": ticker_tier, "ticker_tier_lbl": ticker_tier_lbl, "ml_hc_tag": ml_hc_tag, "best_hc_acc_val": best_hc_acc_val,
                            "price_rule": price_rule, "extra_guard": extra_guard, "inval_rule": inval_rule, "reason": reason,
                        }
                        try:
                            validate_card(card_rec)
                        except AssertionError as ae:
                            blk_reason = str(ae) or "validation failed"
                            blocked_counts[blk_reason] = blocked_counts.get(blk_reason, 0) + 1
                            continue
                        candidates.append(card_rec)
        except Exception as e:
            print(f"SKIPPED {sym}: {type(e).__name__}: {e}")
            continue

    if blocked_counts:
        blk_str = ", ".join(f"{k}: {v}" for k, v in sorted(blocked_counts.items()))
        print(f"Guardrail Blocked Cards -> {blk_str}")

    if not candidates:
        raise ValueError(f"No {filter_side} contracts passed (budget ${max_contract_cost:.2f}, min profit ${min_profit:.2f}). Rejected: {blocked_counts or 'all over budget / no quotes'}")

    df_all = pd.DataFrame(candidates)
    safe_min_dte_post = max(1, int(min_dte))
    _cfg_max_dte = globals().get("max_dte", None)
    if "dte" in df_all.columns:
        df_all = df_all[df_all["dte"] >= safe_min_dte_post].copy()
        if _cfg_max_dte is not None and int(_cfg_max_dte) >= safe_min_dte_post:
            df_all = df_all[df_all["dte"] <= int(_cfg_max_dte)].copy()
    if bool(globals().get("clean_earnings_only", False)) and "spans_earnings" in df_all.columns:
        df_all = df_all[df_all["earnings_flag"] == "Clean (No Earnings)"].copy()  # strict: unknown dates excluded
    if "iv_rv_ratio" in df_all.columns:
        _fair_iv = df_all[df_all["iv_rv_ratio"] <= 1.25].copy()
        if not _fair_iv.empty:
            df_all = _fair_iv

    df_all = df_all[df_all["gross_win"] >= min_profit].copy()
    if df_all.empty:
        raise ValueError(
            f"No {filter_side} contracts met the strict >=${min_profit:.2f} gross profit floor under ${max_contract_cost:.2f}. "
            "Lower `min_gross_profit` or raise `budget_cap` and re-run."
        )

    if filter_rsi:
        df_all = df_all[df_all["rsi_ok"]].copy()
        if df_all.empty:
            raise ValueError("No contracts passed the RSI extreme filter (`avoid_rsi_extremes=True`).")

    if require_confirmed:
        df_all = df_all[
            (df_all["orb_ok"]) & (df_all["vwap_ok"]) & (df_all["core_passed"] == 4) & (df_all["conf_rank"] >= 0)
        ].copy()
        if df_all.empty:
            raise ValueError("No contracts passed strict confirmation (`only_confirmed=True`: ORB+VWAP+SPY+QQQ, not opposed by ML).")

    if require_ml_forecast:
        df_all = df_all[df_all["ml_status"].isin(["OK", "NOT LOADED"])].copy()
        if df_all.empty:
            raise ValueError("No contracts left after dropping tickers without an ML forecast (`require_ml_forecast=True`).")
    if "touch_pct" in df_all.columns:
        _touch_band = df_all[(df_all["touch_pct"] >= MIN_TOUCH_PCT_BAND) & (df_all["touch_pct"] <= MAX_TOUCH_PCT_BAND)].copy()
        if not _touch_band.empty:
            df_all = _touch_band
    if "ticker_tier" not in df_all.columns:
        df_all["ticker_tier"] = 0
    tight_df = df_all[df_all["spread_ok"]].sort_values(by=["conf_rank", "ev_usd", "passed_checks", "gross_win"], ascending=[False, False, False, False]).groupby("ticker", sort=False).head(3).copy()
    tight_df["spread_tier_tag"] = "TIGHT SPREAD"

    remaining_slots = max(0, limit_contracts - len(tight_df))
    wide_df = pd.DataFrame()
    if remaining_slots > 0:
        wide_df = df_all[~df_all["spread_ok"]].sort_values(by=["conf_rank", "ev_usd", "passed_checks", "gross_win"], ascending=[False, False, False, False]).groupby("ticker", sort=False).head(3).head(remaining_slots).copy()
        if not wide_df.empty:
            wide_df["spread_tier_tag"] = "WIDE SPREAD"
            wide_df["live_status"] = "WIDE SPREAD | " + wide_df["live_status"].astype(str)
            wide_df["greeks_vader"] = "[WIDE SPREAD] " + wide_df["greeks_vader"].astype(str)

    ranked_df = pd.concat([tight_df, wide_df], ignore_index=True)
    ranked_df = ranked_df.sort_values(by="ml_status", key=lambda c: ~c.isin(["OK", "NOT LOADED"]), kind="stable").head(limit_contracts).reset_index(drop=True)
    blk_note = f" | Blocked: {sum(blocked_counts.values())}" if blocked_counts else ""
    filter_note = (
        f"Pool: {len(tickers)} Tickers x {max_expirations} Exps (Min {safe_min_dte_post} DTE / No 0DTE, No Penny <${min_stock_px:.0f}) | "
        f"Strict Profit >=${min_profit:.0f} | "
        f"{int((ranked_df['spread_tier_tag'] == 'TIGHT SPREAD').sum())} Tight-Spread + {int((ranked_df['spread_tier_tag'] == 'WIDE SPREAD').sum())} WIDE SPREAD Backfill{blk_note}"
    )
    ranked_df["rank"] = ranked_df.index + 1
    return ranked_df, model_summary_map, filter_note


def format_console_banner(
    now_est: datetime, rt_mode: Dict[str, str], telemetry: Dict[str, Any],
    tickets_csv: str, pdf_out: str, top60_df: pd.DataFrame, vader_df: pd.DataFrame, filter_note: str,
) -> str:
    n_contracts = len(top60_df) if top60_df is not None else 0
    n_vader = len(vader_df) if vader_df is not None else 0
    return "\n".join(
        [
            f"Run-Time Mode ({fmt_est(now_est)}) [{SCRIPT_VERSION}]: {rt_mode['mode_name']}",
            f"Auto-Filter Mode: {filter_note}",
            f"Saved extended-hours 5m cache ({telemetry['bars_count']} bars, prepost=True): {telemetry['csv_5m']}",
            f"Saved Top 60 Tickets CSV: {tickets_csv}",
            f"PDF Generated ({n_contracts} Highest-Grossing Contracts + {n_vader} VADER Articles) -> {pdf_out}" if build_pdf else "PDF skipped (build_pdf = False)",
        ]
    )


def format_console_fidelity_ticket(c: pd.Series) -> str:
    bet_dir = "Betting stock goes UP" if c["type"] == "CALL" else "Betting stock goes DOWN"
    win_odds = int(c.get("win_prob", 50))
    touch_odds = int(c.get("touch_pct", 0))
    comp_score = float(c.get("vader_score", 50.0))
    lines = [
        f"  OPTION {int(c['rank'])} [{c['type']} | {c['session_tag']} | {c['spread_tier_tag']} | {c['live_status']}] -> Win Prob: {win_odds}% | Touch Odds: {touch_odds}% | Profit: +${c['gross_win']:.2f} (+{c['roi_pct']:.1f}%) | Cash Out: ${c['cash_out']:.2f}",
        "  +" + ("-" * BOX_INNER_W) + "+",
        box_line(" STEP 1 — HOW TO BUY THIS (FIDELITY & CHARLES SCHWAB):"),
        box_line(f"   1. Symbol:          {c['ticker']}   (Chain Code: {c['contract_symbol']})  {c['ext_opt_tag']}"),
        box_line("   2. Action:          Buy to Open"),
        box_line(f"   3. Quantity:        {int(c['qty'])} Contract (Costs ${c['total_cost']:.2f} total | ${c['all_in_cost']:.2f} w/ round-trip fees)"),
        box_line(f"   4. Expiration Date: {c['expiration']} ({int(c['dte'])} days away) {c['earnings_tag']} | Strike: ${c['strike']:.2f} | {c['type']} ({bet_dir})"),
        box_line(f"   5. Order Type:      Limit @ ${c['mid']:.2f} (Bid/Ask: ${c['bid']:.2f}/${c['ask']:.2f} | BS Fair: ${c['bs_fair']:.2f}) | TIF: {c['order_tif']}"),
        "  +" + ("-" * BOX_INNER_W) + "+",
        box_line(" STEP 2 — SAFETY NET STOP-LOSS (DO THIS RIGHT AFTER YOU BUY):"),
        box_line(f"   * Safety Net: Ask ${c['ask']:.2f}. If it drops to ${c['stop_px']:.2f}, sell right away; loss is capped near (-${abs(c['safety_risk']):.2f})!"),
        box_line(f"   * FIDELITY: Positions -> Click Contract -> Close -> Sell to Close | Qty: {int(c['qty'])} | Stop Loss @ ${c['stop_px']:.2f} | TIF: GTC"),
        box_line(f"   * SCHWAB:   Positions -> Click Contract -> Close -> Sell to Close | Qty: {int(c['qty'])} | Stop @ ${c['stop_px']:.2f} | Timing: GTC"),
        "  +" + ("-" * BOX_INNER_W) + "+",
        box_line(" STEP 3 — AUTOMATED 7-POINT CHECKS (DYNAMIC PER CONTRACT) & TIMING (ALL 12h EST):"),
        box_line(f"   * AUTO STATUS:   {c['live_status']} | ML Gate: {c['conf_gate']} (Win Prob: {win_odds}% | Touch Odds: {touch_odds}% | Score: {comp_score:.1f}/100)"),
        box_line(f"   * AUTO-FILTER:   {c['contract_filter_line']}"),
        box_line(f"   * LIVE CHECKS:   {c['auto_check_summary']}"),
        box_line(f"   * PRICE TRIGGER: {c['price_rule']}"),
        box_line(f"   * EXTRA CHECKS:  {c['extra_guard']}"),
        *[box_line(x) for x in ml_tools_lines(c)],
        box_line(f"   * INVALIDATION:  {c['inval_rule']}"),
        box_line(f"   * EXT-HRS RULE:  {c['ext_opt_broker_note']}"),
        box_line(f"   * ENTRY (EST):   {c['entry_est']} | INTRADAY EXIT: {c['intraday_exit_est']} | TARGET EXIT: {c['exit_est']}"),
        "  +" + ("-" * BOX_INNER_W) + "+",
    ]
    return "\n".join(lines)


def format_watchlist_json_snippet(c: pd.Series, now_est: datetime, default_active: bool = False) -> str:
    """Formats a ready-to-paste watchlist JSON block for a single contract ticket."""
    return json.dumps(
        [
            {
                "active": bool(default_active),
                "ticker": str(c["ticker"]),
                "contract_symbol": str(c["contract_symbol"]),
                "side": str(c["type"]),
                "qty": int(c["qty"]),
                "entry_price": round(float(c["ask"]), 2),
                "entry_time_est": str(c["entry_est"]),
                "generated_est": fmt_est(now_est, include_date=True),
                "target_price": round(float(c["target_px"]), 2),
                "stop_price": round(float(c["stop_px"]), 2),
                "stock_invalidation": round(float(c["stock_inval"]), 2),
                "intraday_exit_est": str(c["intraday_exit_est"]),
                "target_exit_est": str(c["exit_est"]),
            }
        ],
        indent=2,
    )


def format_watchlist_json_list(
    contracts_df: pd.DataFrame,
    now_est: datetime,
    max_items: int = 10,
    default_active: bool = False,
) -> str:
    """Formats a ready-to-paste watchlist JSON block for the top N ranked contracts."""
    if contracts_df is None or contracts_df.empty:
        return "[]"
    records: List[Dict[str, Any]] = []
    for _, c in contracts_df.head(max(1, int(max_items))).iterrows():
        records.append(
            {
                "active": bool(default_active),
                "ticker": str(c["ticker"]),
                "contract_symbol": str(c["contract_symbol"]),
                "side": str(c["type"]),
                "qty": int(c["qty"]),
                "entry_price": round(float(c["ask"]), 2),
                "entry_time_est": str(c["entry_est"]),
                "generated_est": fmt_est(now_est, include_date=True),
                "target_price": round(float(c["target_px"]), 2),
                "stop_price": round(float(c["stop_px"]), 2),
                "stock_invalidation": round(float(c["stock_inval"]), 2),
                "intraday_exit_est": str(c["intraday_exit_est"]),
                "target_exit_est": str(c["exit_est"]),
            }
        )
    return json.dumps(records, indent=2)


# ==============================================================================
# GROUP 4: LANDSCAPE REPORTLAB PDF (EXACT V18 LAYOUT — ALL 6 SECTIONS + 3B)
# ==============================================================================
def ml_tools(c: Any) -> List[str]:
    """The newer per-contract numbers, each marked [GOOD], [MODERATE] or [BAD]; colorize_metric_text() colors them."""
    def num(k: str, d: float = 0.0) -> float:
        v = pd.to_numeric(c.get(k), errors="coerce")
        return float(v) if pd.notna(v) else d

    def rate(v: float, good: float, bad: float) -> str:
        return "[GOOD]" if v >= good else "[BAD]" if v <= bad else "[MODERATE]"
    money = lambda v: f"{'-' if v < 0 else '+'}${abs(v):,.2f}"
    win, need, ev, small = num("win_prob"), num("breakeven_prob"), num("ev_usd"), max(1.0, 0.02 * num("total_cost"))
    if need <= 0:
        return ["ML Move: N/A"]
    out = [f"Odds: {win:.0f}% vs {need:.0f}% needed {rate(win - need, 1, -1)}", f"EV: {money(ev)} {rate(ev, small, -small)}"]
    ml, iv, edge = num("vol_forecast_pct"), num("implied_vol_pct"), num("vol_edge_usd")
    if ml > 0 and iv > 0:
        out += [f"ML Move: {ml:.0f}% vs Market {iv:.0f}% {rate(ml / iv, 1.10, 0.90).replace('[MODERATE]', '[FAIR VALUE]')}", f"Edge: {money(edge)} {rate(edge, small, -small)}"]
    else:
        out.append("ML Move: N/A")
    age = num("quote_age_sec", -1)
    if age >= 0:
        n = f"{age:.0f}s" if age < 120 else f"{age / 60:.0f}m" if age < 7200 else f"{age / 3600:.0f}h" if age < 172800 else f"{age / 86400:.0f}d"
        live = str(c.get("session_tag", "")) in ("INTRADAY", "BUY_AT_OPEN")
        out.append(f"Quote Age: {n} " + (rate(-age, -60, -600) if live else "[MARKET CLOSED]"))
    if num("sip_vwap") > 0:                                          # share of the stock's bid + ask size that is on the bid
        buy = num("stock_nbbo_imbal", 0.5)
        out.append(f"Stock Buyers: {buy * 100:.0f}% " + rate(round(buy if c.get("type") == "CALL" else 1 - buy, 4), 0.60, 0.40))
    return out + [f"Hold: {num('hold_days'):.1f}d"]


def ml_tools_text(c: Any) -> str:
    return " | ".join(ml_tools(c))


def ml_tools_lines(c: Any) -> List[str]:
    """For the fixed-width ticket: a tool is never split over two lines, so it keeps its color."""
    lines, head = [], "   * ML TOOLS:      "
    for x in ml_tools(c):
        if lines and len(lines[-1]) + len(x) + 3 <= BOX_INNER_W:
            lines[-1] += " | " + x
        else:
            lines.append((head if not lines else " " * len(head)) + x)
    return lines


def ml7_headline(full: bool = False) -> str:
    """ML V7 test results for the PDF. Never advertises direction accuracy unless it beat a naive guess."""
    t = _ML7.get("test") or {}
    if not t:
        return "<b>ML V10:</b> no current forecasts loaded (run ml_v10.py)"
    d = c_green("ON") if _ML7.get("dir_ok") else c_amber("OFF (no proven edge)")
    verdict = str(_ML7.get("result") or _ML7.get("opt") or "untested").upper()
    v = (c_green if verdict == "PASSED" else c_red if verdict == "FAILED" else c_amber)(verdict)
    size = (c_green if _ML7.get("vol_ok") else c_red)(f"{t['vol_r2']:.0%} vs {t['vol_r2_simple']:.0%} simple formula")
    out = f"<b>{_ML7.get('name', 'ML V10')} Move Size:</b> explains {size} | <b>Direction:</b> {d} | <b>Option Test:</b> {v}"
    if full:
        out += f" | Volatility up/down vs last month: {t['volup_acc']:.1%} (simple formula {t['volup_simple']:.1%}) | Direction test: {t['dir_acc']:.1%} vs naive {t['dir_naive']:.1%} | Tested {t['first']} to {t['last']}, {t['tickers']} tickers"
    return out


def build_comprehensive_pdf(
    pdf_path: str, report_title: str, telemetry: Dict[str, Any], benchmarks: Dict[str, Dict[str, Any]],
    rt_mode: Dict[str, str], filter_note: str, qty: int, max_contract_cost: float,
    now_est: datetime, cache_file: Path, tickets_csv: str, sent_df: pd.DataFrame,
    diagnostics: Dict[str, str], raw_sent_count: int, contracts_df: pd.DataFrame,
    model_summary_map: Dict[str, Dict[str, Any]], news_at_est: str = "",
) -> None:
    doc = SimpleDocTemplate(
        pdf_path, pagesize=landscape(letter),
        leftMargin=0.25 * inch, rightMargin=0.25 * inch,
        topMargin=0.30 * inch, bottomMargin=0.30 * inch,
    )
    styles = getSampleStyleSheet()
    title_st = ParagraphStyle("TitleSt", parent=styles["Heading1"], fontSize=13.5, leading=16.5, textColor=colors.HexColor("#0f172a"), spaceAfter=3)
    sec_st = ParagraphStyle("SecSt", parent=styles["Heading2"], fontSize=10.4, leading=13.2, textColor=colors.HexColor("#1e3a8a"), spaceBefore=7, spaceAfter=3.5)
    body_st = ParagraphStyle("BodySt", parent=styles["Normal"], fontSize=8.0, leading=10.4, textColor=colors.HexColor("#1e293b"))
    cell_st = ParagraphStyle("CellSt", parent=styles["Normal"], fontSize=6.6, leading=8.6, textColor=colors.HexColor("#0f172a"))
    console_hdr_st = ParagraphStyle("ConsoleHdrSt", parent=styles["Code"], fontName="Courier-Bold", fontSize=10.5, leading=13.0, textColor=colors.HexColor("#020617"), leftIndent=0, rightIndent=0, wordWrap="LTR")
    console_st = ParagraphStyle("ConsoleSt", parent=styles["Code"], fontName="Courier-Bold", fontSize=9.5, leading=11.5, textColor=colors.HexColor("#020617"), leftIndent=0, rightIndent=0, wordWrap="LTR")

    story: List[Any] = []
    mean_vader = float(sent_df["compound"].mean()) if not sent_df.empty else 0.0
    vader_agg = "BULLISH" if mean_vader >= 0.05 else ("BEARISH" if mean_vader <= -0.05 else "NEUTRAL")
    run_est_str = fmt_est(now_est, include_date=True)

    story.append(Paragraph(xml_safe(report_title), title_st))
    header_p = (
        f"<b>Version:</b> {xml_safe(SCRIPT_VERSION)} | <b>ML:</b> {_ML7.get('name', 'ML V10')} | <b>Generated:</b> {xml_safe(run_est_str)} | "
        f"<b>History Span:</b> 01/01/2019 to {xml_safe(run_est_str)} | "
        f"<b>Active Mode:</b> {c_teal(rt_mode['mode_name'])} | "
        f"<b>Lead Spot ({xml_safe(telemetry['symbol'])}):</b> <b>${telemetry['ext_spot']:.2f}</b> "
        f"({c_signed(telemetry['ext_gap_pct'], '+.2f', suffix='%')}) | "
        f"{ml7_headline()} | "
        f"<b>VADER:</b> {c_bias(vader_agg)} ({c_signed(mean_vader, '+.4f')}) across <b>{len(sent_df)}</b> Unique" + (f", collected {xml_safe(news_at_est)}" if news_at_est else "")
    )
    story.append(Paragraph(header_p, body_st))
    story.append(Spacer(1, 0.06 * inch))

    # --- SECTION 1 ---
    story.append(Paragraph("1. Extended-Hours Session Telemetry & Market Benchmarks (SPY / QQQ VWAP & 15m ORB)", sec_st))
    spy_b, qqq_b = benchmarks.get("SPY", {}), benchmarks.get("QQQ", {})
    spy_sp, spy_vw = float(spy_b.get("spot", 0)), float(spy_b.get("vwap", 0))
    qqq_sp, qqq_vw = float(qqq_b.get("spot", 0)), float(qqq_b.get("vwap", 0))
    spy_lbl = c_green(f"${spy_sp:.2f} >= VWAP ${spy_vw:.2f} (BULL)") if spy_sp >= spy_vw else c_red(f"${spy_sp:.2f} < VWAP ${spy_vw:.2f} (BEAR)")
    qqq_lbl = c_green(f"${qqq_sp:.2f} >= VWAP ${qqq_vw:.2f} (BULL)") if qqq_sp >= qqq_vw else c_red(f"${qqq_sp:.2f} < VWAP ${qqq_vw:.2f} (BEAR)")
    t1_tel = Table(
        [
            ["Active Mode (EST)", "Lead Symbol", "Live Ext Spot", "Prior RTH Close", "Ext Gap (%)", "Pre-Market Range", "After-Hours Range", "SPY Spot / VWAP / ORB", "QQQ Spot / VWAP / ORB"],
            [
                Paragraph(c_teal(f"{rt_mode['mode_tag']} ({fmt_est(now_est, False)})"), cell_st),
                Paragraph(c_bold(telemetry["symbol"]), cell_st),
                Paragraph(c_bold(f"${telemetry['ext_spot']:.2f}"), cell_st),
                Paragraph(f"${telemetry['prior_rth_close']:.2f}", cell_st),
                Paragraph(c_signed(telemetry["ext_gap_pct"], "+.2f", suffix="%"), cell_st),
                Paragraph(c_bold(telemetry["pm_range"]), cell_st),
                Paragraph(c_bold(telemetry["ah_range"]), cell_st),
                Paragraph(f"{spy_lbl}<br/>{colorize_metric_text('ORB: $' + format(float(spy_b.get('orb_low', 0)), '.2f') + '-$' + format(float(spy_b.get('orb_high', 0)), '.2f'))}", cell_st),
                Paragraph(f"{qqq_lbl}<br/>{colorize_metric_text('ORB: $' + format(float(qqq_b.get('orb_low', 0)), '.2f') + '-$' + format(float(qqq_b.get('orb_high', 0)), '.2f'))}", cell_st),
            ],
        ],
        colWidths=[1.18 * inch, 0.75 * inch, 0.78 * inch, 0.85 * inch, 0.68 * inch, 1.16 * inch, 1.16 * inch, 1.92 * inch, 1.92 * inch],
    )
    t1_tel.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 6.8), ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cbd5e1")), ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#f8fafc")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    story.append(t1_tel)
    story.append(Spacer(1, 0.06 * inch))
    if "_append_v5_section1_blocks" in globals():
        _append_v5_section1_blocks(story, sec_st, cell_st, body_st)

    # --- SECTION 1B ---
    story.append(Paragraph("1B. ML Move-Size Forecasts (one model trained on all tickers, tested on later dates)", sec_st))
    story.append(Paragraph(ml7_headline(full=True), cell_st))
    acc_rows = [["Ticker", "Days", "Spot / RSI", "Vol Now (YZ)", "Forecast 1d", "Forecast 5d", "Forecast 10d", "Forecast 20d", "5d vs Now", "ML Status"]]
    for sym, st in model_summary_map.items():
        m7 = (_ML7.get("tickers") or {}).get(sym) or {}
        stat, yz = ml7_status(sym), float(st["yz_vol"])
        ok = stat == "OK"
        fc = [vol_for_hold(m7["vol"], h) * 100.0 for h in (1, 5, 10, 20)] if ok else []
        chg = fc[1] - yz if ok else 0.0
        acc_rows.append([
            Paragraph(c_bold(sym), cell_st), Paragraph(str(m7.get("days", "-")), cell_st),
            Paragraph(f"<b>${st['spot']:.2f}</b>/{c_rsi(float(st['rsi_14']))}", cell_st), Paragraph(c_yz(yz), cell_st),
            *[Paragraph(c_yz(v) if ok else c_slate("N/A"), cell_st) for v in (fc or [0.0] * 4)],
            Paragraph((c_green if chg >= 0.10 * yz else c_red if chg <= -0.10 * yz else c_amber)(f"{chg:+.1f} pts") if ok else c_slate("N/A"), cell_st),
            Paragraph(c_green(stat) if ok else c_slate(stat), cell_st),
        ])
    acc_table = Table(acc_rows, colWidths=[0.7 * inch, 0.6 * inch, 1.3 * inch, 1.0 * inch, 1.05 * inch, 1.05 * inch, 1.05 * inch, 1.05 * inch, 1.05 * inch, 1.6 * inch], repeatRows=1)
    acc_table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 6.6), ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cbd5e1")), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f5f9")]), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    story.append(acc_table)
    story.append(Spacer(1, 0.03 * inch))
    legend_footer = (
        f"<b>Built-In Color Legend:</b> "
        f"{c_green('GREEN = Favorable / GO')} | "
        f"{c_teal('TEAL = Sweet Spot / Fair Value (Touch 25%-58%, Limit @ Mid)')} | "
        f"{c_blue('BLUE = Benchmark / Delta (ORB, VWAP, SPY, QQQ)')} | "
        f"{c_amber('AMBER = Caution / Wait (Pending Trigger)')} | "
        f"{c_purple('PURPLE = Flow / Gamma / MYVCO')} | "
        f"{c_red('RED = Skip / Danger / Stop-Loss / Wide Spread')} | "
        f"{c_slate('SLATE = No ML forecast / Weekend N/A')}"
    )
    story.append(Paragraph(legend_footer, cell_st))
    story.append(Spacer(1, 0.05 * inch))

    # --- SECTION 1C ---
    story.append(Paragraph(xml_safe(f"1C. Run-Time Execution Timing Playbook — Active Mode at {fmt_est(now_est, False)}: {rt_mode['mode_name']}"), sec_st))
    story.append(Paragraph(f"<b>Active Run-Time Instruction:</b> {colorize_metric_text(rt_mode['summary'])} | {colorize_metric_text(filter_note)}", body_st))
    story.append(Paragraph("<b>Fidelity Same-Day (0DTE) Note:</b> Fidelity allows buying/closing same-day expiring index options (e.g., SPX/XSP) and daily ETFs (SPY/QQQ/IWM) subject to account tier/rules; single-stock 0DTE opening is restricted on many accounts (typically &gt;=$1M net worth), so favor &gt;=1 DTE or check live ticket eligibility before ordering.", body_st))
    story.append(Spacer(1, 0.04 * inch))

    def _status_badge(key: str) -> Paragraph:
        return Paragraph(c_green("ACTIVE") if rt_mode["active_key"] == key else c_slate("Standby"), cell_st)

    playbook_rows = [
        ["Trading Window (EST)", "Status Now", "How Run-Time Affects Order Entry", "Dynamic Per-Contract 7-Point Rule", "Exit & Stop-Loss Timing (EST)"],
        [Paragraph("<b>Pre-Market</b><br/>(4:00 AM - 9:29 AM EST)", cell_st), _status_badge("PREMARKET"), Paragraph(f"Standard equity options are closed ({c_teal('ETF Ext-Hrs 7:30-9:25 AM EST')} on designated ETFs only). Review overnight gap and stage {c_green('Limit Buy-to-Open')} for 9:30 AM / 9:45 AM EST.", cell_st), Paragraph(f"Mark Pre-Market High/Low. Wait for {c_blue('9:30 AM - 9:45 AM EST 15-min ORB')} to form and confirm automated {c_green('PASS')} flags before filling.", cell_st), Paragraph(f"Set {c_red('GTC Hard Stop-Loss')} immediately after fill. Same-day scalp exit by {c_amber('3:30 PM EST')}; swing exit 1 day prior to expiry at {c_amber('2:30 PM EST')}.", cell_st)],
        [Paragraph("<b>Buy at Open</b><br/>(9:30 AM - 10:00 AM EST)", cell_st), _status_badge("BUY_AT_OPEN"), Paragraph(f"Opening bell volatility widens option spreads. {c_red('Never use Market orders')}—use {c_green('Limit at Mid')} only after initial 5-15m shakeout.", cell_st), Paragraph(f"Higher dynamic {c_purple('RVOL bar (>=1.5x)')} during open. Require {c_green('ALL 7/7 CONFIRMED')} or {c_green('ORB+VWAP PASS')} before hitting {c_teal('Limit at Mid')}.", cell_st), Paragraph(f"Trail stop tightly if morning momentum stalls by {c_amber('10:30 AM EST')}; lock gains into {c_green('11:00 AM EST')} or close intraday by {c_amber('3:30 PM EST')}.", cell_st)],
        [Paragraph("<b>Intraday Regular</b><br/>(10:01 AM - 3:59 PM EST)", cell_st), _status_badge("INTRADAY"), Paragraph(f"Live options market open. Enter immediately via {c_green('Limit at Mid (TIF: Day)')} when automated checks show {c_green('PASS')}.", cell_st), Paragraph(f"Dynamic {c_blue('RVOL')} scales by window ({c_green('1.3x')} Morning/Power Hour, {c_amber('1.1x')} Midday). {c_teal('Spread cap')} adapts by contract price tier.", cell_st), Paragraph(f"Place {c_red('GTC Hard Stop-Loss')} right after fill. Close intraday scalps by {c_amber('3:30 PM - 3:45 PM EST')} to avoid closing-bell theta/pin risk.", cell_st)],
        [Paragraph("<b>After-Hours / Overnight</b><br/>(4:00 PM - 3:59 AM EST &amp; Wknd)", cell_st), _status_badge("AFTER_HOURS"), Paragraph(f"Standard equity options closed at 4:00 PM EST ({c_teal('designated ETFs RTH to 4:15 PM EST')}). {c_red('Do not place Market orders.')}", cell_st), Paragraph(f"Re-check pre-market gap at {c_blue('8:00 AM EST')} next trading day. Re-run script at {c_blue('9:46 AM EST')} to refresh live {c_green('7-point PASS')} flags.", cell_st), Paragraph(f"Queue {c_green('Profit Target Limit')} &amp; {c_red('GTC Stop-Loss')} once filled next session. Target exit by {c_amber('2:30 PM - 3:30 PM EST')} on target day.", cell_st)],
    ]
    t1c = Table(playbook_rows, colWidths=[1.50 * inch, 0.68 * inch, 2.78 * inch, 2.78 * inch, 2.66 * inch], repeatRows=1)
    active_r = {"PREMARKET": 1, "BUY_AT_OPEN": 2, "INTRADAY": 3, "AFTER_HOURS": 4}.get(rt_mode["active_key"], 4)
    t1c.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 6.5), ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cbd5e1")), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5), ("BACKGROUND", (0, active_r), (-1, active_r), colors.HexColor("#dcfce7"))]))
    story.append(t1c)
    story.append(Spacer(1, 0.06 * inch))

    # --- SECTION 1D ---
    story.append(Paragraph("1D. Quick Reference: Automated Dynamic 7-Point Guardrails (Per Contract)", sec_st))
    t1d = Table(
        [
            ["Indicator / Check", "How It Adapts Per Contract", "CALL Pass Condition (GREEN = GO)", "PUT Pass Condition (RED = BEARISH GO)"],
            [Paragraph(c_blue("15-Min ORB"), cell_st), Paragraph(f"High-to-low price box formed during the first 15 minutes after open ({c_blue('9:30 AM - 9:45 AM EST')}).", cell_st), Paragraph(c_green("Ticker price >= 15m ORB High (bullish breakout)."), cell_st), Paragraph(c_red("Ticker price <= 15m ORB Low (bearish breakdown)."), cell_st)],
            [Paragraph(c_blue("Session VWAP"), cell_st), Paragraph(f"Volume-Weighted Average Price for the day—the institutional benchmark for {c_teal('intraday fair value')}.", cell_st), Paragraph(c_green("Ticker price >= VWAP (buyers control above fair value)."), cell_st), Paragraph(c_red("Ticker price <= VWAP (sellers control below fair value)."), cell_st)],
            [Paragraph(c_blue("SPY & QQQ Auto-Check"), cell_st), Paragraph(f"Code automatically checks {c_blue('SPY')} and {c_blue('QQQ')} live prices vs their own VWAPs so you don't have to watch 3 charts.", cell_st), Paragraph(c_green("SPY >= SPY VWAP AND QQQ >= QQQ VWAP."), cell_st), Paragraph(c_red("SPY <= SPY VWAP AND QQQ <= QQQ VWAP."), cell_st)],
            [Paragraph(c_purple("Dynamic Spread / RVOL / RSI"), cell_st), Paragraph(f"{c_teal('Spread cap')} scales by price tier ({c_green('<=8% for $0.60+')}, {c_amber('<=15% for $0.25-$0.59')}, {c_red('<=25% or <=$0.05 under $0.25')}). {c_blue('RVOL')} scales by session + volume volatility. {c_purple('RSI')} widens to {c_purple('25-75')} in trends vs {c_purple('30-70')} in ranges.", cell_st), Paragraph(c_green("Spread PASS, RVOL >= dynamic floor, RSI <= dynamic upper bound."), cell_st), Paragraph(c_red("Spread PASS, RVOL >= dynamic floor, RSI >= dynamic lower bound."), cell_st)],
        ],
        colWidths=[1.48 * inch, 3.88 * inch, 2.52 * inch, 2.52 * inch], repeatRows=1,
    )
    t1d.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#334155")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 6.5), ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cbd5e1")), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story.append(t1d)

    # --- SECTION 1E (WIN PROB + TOUCH ODDS GUIDE) ---
    story.append(Spacer(1, 0.06 * inch))
    story.append(Paragraph("1E. Quick Reference: How to Use Win Prob & Touch Odds Together", sec_st))
    story.append(Paragraph(
        "<b>Rule of Thumb:</b> <b>Win Prob</b> is the chance the contract sells at target before its stop, after the spread. Compare it with the breakeven_prob CSV column: below breakeven means negative expected value. "
        "<b>Touch Odds</b> is the chance the stock touches the strike. Enter via <b>Limit @ Live Mid</b> on your broker ticket "
        "and place your <b>GTC Hard Stop-Loss</b> immediately after fill.",
        body_st,
    ))
    story.append(Spacer(1, 0.04 * inch))
    t1e = Table(
        [
            ["ML Direction (only if EDGE)", "Touch Odds (Option Delta)", "Verdict", "What It Means & How to Filter in 30 Seconds"],
            [
                Paragraph(c_green(">= 60% (HIGH-CONF GO)"), cell_st),
                Paragraph(c_green("25% - 50%"), cell_st),
                Paragraph(c_green("Strongest Setup"), cell_st),
                Paragraph("ML models back the direction and the strike is close enough to realistically hit before theta drains it. Prioritize these first in <b>Section 3B</b>.", cell_st),
            ],
            [
                Paragraph(c_green(">= 60% (HIGH-CONF GO)"), cell_st),
                Paragraph(c_red("< 20%"), cell_st),
                Paragraph(c_red("Lottery Ticket Trap"), cell_st),
                Paragraph("Even if the stock moves your way, the strike is too far OTM—time decay usually eats the contract first. Favor higher Touch Odds over inflated ROI.", cell_st),
            ],
            [
                Paragraph(c_amber("< 55% (MODERATE / LOW-CONF)"), cell_st),
                Paragraph(c_amber(">= 30%"), cell_st),
                Paragraph(c_amber("Coin Flip"), cell_st),
                Paragraph("The strike is reachable, but the ML ensemble lacks strong directional conviction. Treat as secondary / trigger-only.", cell_st),
            ],
            [
                Paragraph(c_red("< 55%"), cell_st),
                Paragraph(c_red("< 20%"), cell_st),
                Paragraph(c_red("Hard Skip"), cell_st),
                Paragraph(f"Weak directional edge combined with a far-OTM strike. Tie-breakers for top picks: {c_green('[TIGHT SPREAD]')}, {c_green('IV/RV Fair')}, {c_green('[No Earnings]')}, and {c_green('ALL 7/7 CONFIRMED (GO)')}.", cell_st),
            ],
        ],
        colWidths=[1.85 * inch, 1.45 * inch, 1.40 * inch, 5.70 * inch],
        repeatRows=1,
    )
    t1e.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 6.5),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(t1e)
    story.append(Spacer(1, 0.06 * inch))
    story.append(Paragraph("1F. Quick Reference: The ML Tools Line on Every Contract", sec_st))
    t1f = Table([["Tool", "What It Tells You", "GOOD", "MODERATE", "BAD"]] + [[Paragraph(x, cell_st) for x in ({"ML Move vs Market": c_purple, "Quote Age": c_teal}.get(r[0], c_bold)(r[0]), r[1], c_green(r[2]), (c_teal if "fair" in r[3] else c_amber)(r[3]), c_red(r[4]))] for r in [
        ("Odds vs needed", "Chance of reaching the target before the stop, next to the chance you need just to break even.", "1+ points above", "About even", "1+ points below"),
        ("EV", "Average dollars per trade if those odds are right, after the spread and fees.", "+2% of cost or more", "Near zero", "-2% of cost or worse"),
        ("ML Move vs Market", "Yearly volatility ML 10 expects, next to what the option price already assumes.", "10%+ higher: option cheap", "Within 10%: fair value", "10%+ lower: expensive"),
        ("Edge", "Dollars per contract from that difference.", "+2% of cost or more", "Near zero", "-2% of cost or worse"),
        ("Quote Age", "How old the option quote is. Gray means the market is closed.", "Up to 60 seconds", "Up to 10 minutes", "Over 10 minutes"),
        ("Stock Buyers", "Share of the stock's bid and ask size on the bid side. Changes every second: a last look, not a signal.", "60%+ on your side", "40% to 60%", "60%+ against you"),
        ("5d vs Now (table 1B)", "Expected volatility over 5 days against now. Bigger moves help option buyers.", "10%+ higher", "Within 10%", "10%+ lower"),
    ]], colWidths=[1.35 * inch, 4.25 * inch, 1.65 * inch, 1.50 * inch, 1.65 * inch], repeatRows=1)
    t1f.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 6.5), ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cbd5e1")), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story.append(t1f)
    story.append(PageBreak())

    # --- SECTION 2 ---
    story.append(Paragraph("2. All-Media VADER Sentiment Summary, Source Breakdown & Safety-Net Staging Guide", sec_st))
    if not sent_df.empty:
        bull_n, neu_n, bear_n, n_tot = int((sent_df["sentiment"] == "BULLISH").sum()), int((sent_df["sentiment"] == "NEUTRAL").sum()), int((sent_df["sentiment"] == "BEARISH").sum()), len(sent_df)
        med_c, sd_c = float(sent_df["compound"].median()), (float(sent_df["compound"].std()) if n_tot > 1 else 0.0)
        min_c, max_c = float(sent_df["compound"].min()), float(sent_df["compound"].max())
        top_hl, bot_hl = sent_df.loc[sent_df["compound"].idxmax()], sent_df.loc[sent_df["compound"].idxmin()]
        t2_sent = Table(
            [
                ["Aggregate Sentiment", "Articles / Posts", "Mean Comp", "Median Comp", "Std Dev & Range", "Bullish", "Neutral", "Bearish"],
                [Paragraph(c_bias(vader_agg), cell_st), Paragraph(f"<b>{n_tot}</b> Unique ({raw_sent_count} Raw)", cell_st), Paragraph(c_signed(mean_vader, "+.4f"), cell_st), Paragraph(c_signed(med_c, "+.4f"), cell_st), Paragraph(f"{c_purple(f'SD: {sd_c:.3f}')} [{c_signed(min_c, '+.2f')} to {c_signed(max_c, '+.2f')}]", cell_st), Paragraph(c_green(f"{bull_n} ({bull_n/n_tot*100:.1f}%)"), cell_st), Paragraph(c_amber(f"{neu_n} ({neu_n/n_tot*100:.1f}%)"), cell_st), Paragraph(c_red(f"{bear_n} ({bear_n/n_tot*100:.1f}%)"), cell_st)],
            ],
            colWidths=[1.30 * inch, 1.55 * inch, 1.00 * inch, 1.00 * inch, 1.95 * inch, 1.20 * inch, 1.20 * inch, 1.20 * inch],
        )
        t2_sent.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 6.9), ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cbd5e1")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
        story.append(t2_sent)
        story.append(Spacer(1, 0.04 * inch))
        story.append(Paragraph(f"{c_green('Highest Bullish')} ({c_signed(float(top_hl['compound']), '+.4f')} | <b>{xml_safe(top_hl['media_source'])}</b>): {xml_safe(top_hl['headline'])}", body_st))
        story.append(Paragraph(f"{c_red('Lowest Bearish')} ({c_signed(float(bot_hl['compound']), '+.4f')} | <b>{xml_safe(bot_hl['media_source'])}</b>): {xml_safe(bot_hl['headline'])}", body_st))
        story.append(Paragraph(f"<b>Feed Diagnostics:</b> {xml_safe(diagnostics)}", cell_st))
        story.append(Spacer(1, 0.05 * inch))

        src_rows = [["Media Source", "Articles", "Share (%)", "Mean Comp", "Med Comp", "Mean Pos", "Mean Neu", "Mean Neg", "Bull / Neu / Bear"]]
        for m_src, grp in sent_df.groupby("media_source"):
            b_n, n_n, br_n = int((grp["sentiment"] == "BULLISH").sum()), int((grp["sentiment"] == "NEUTRAL").sum()), int((grp["sentiment"] == "BEARISH").sum())
            src_rows.append([
                Paragraph(c_bold(str(m_src)), cell_st), Paragraph(c_bold(str(len(grp))), cell_st), Paragraph(f"{len(grp)/len(sent_df)*100:.1f}%", cell_st),
                Paragraph(c_signed(float(grp["compound"].mean()), "+.4f"), cell_st), Paragraph(c_signed(float(grp["compound"].median()), "+.4f"), cell_st),
                Paragraph(c_green(f"{grp['pos'].mean():.3f}"), cell_st), Paragraph(c_amber(f"{grp['neu'].mean():.3f}"), cell_st), Paragraph(c_red(f"{grp['neg'].mean():.3f}"), cell_st),
                Paragraph(f"{c_green(str(b_n))} / {c_amber(str(n_n))} / {c_red(str(br_n))}", cell_st),
            ])
        t_src = Table(src_rows, colWidths=[1.85 * inch, 0.80 * inch, 0.90 * inch, 1.00 * inch, 1.00 * inch, 1.00 * inch, 1.00 * inch, 1.00 * inch, 1.85 * inch], repeatRows=1)
        t_src.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#334155")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 6.8), ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#cbd5e1")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
        story.append(t_src)
        story.append(Spacer(1, 0.06 * inch))

    t2_guide = Table(
        [
            ["Broker", "After-Hours Order Queuing", "Step 1: Open Position", "Step 2: Select Stop Order Type", "Step 3: Safety-Net Price & Timing"],
            [Paragraph(c_bold("Fidelity"), cell_st), Paragraph("Queue <b>Limit</b> after 4:00 PM EST; single-stock options fill at 9:30 AM EST RTH bell.", cell_st), Paragraph("Positions -&gt; Click Option -&gt; <b>Close (Sell to Close)</b>", cell_st), Paragraph(f"Order Type: {c_red('Stop Loss')} (or <b>Stop Limit</b>)", cell_st), Paragraph(f"Enter {c_red('Hard Stop Price')} | TIF: {c_green('GTC')} -&gt; Place Order", cell_st)],
            [Paragraph(c_bold("Charles Schwab"), cell_st), Paragraph("Queue <b>Limit</b> after 4:00 PM EST; single-stock options fill at 9:30 AM EST RTH bell.", cell_st), Paragraph("Positions -&gt; Click Option -&gt; <b>Close (Sell to Close)</b>", cell_st), Paragraph(f"Order Type: {c_red('Stop')} (or <b>Stop Limit</b>)", cell_st), Paragraph(f"Enter {c_red('Hard Stop Price')} | Timing: {c_green('GTC')} -&gt; Place Order", cell_st)],
            [Paragraph(c_bold("Alpaca (API / Dashboard)"), cell_st), Paragraph("Standard RTH <b>9:30 AM-4:00 PM EST</b> (designated ETFs to 4:15 PM EST).", cell_st), Paragraph("Positions -&gt; Select Option Contract -&gt; <b>Sell to Close</b>", cell_st), Paragraph(f"Order Type: {c_red('Limit / Stop')}", cell_st), Paragraph(f"Set {c_red('Hard Stop Price')} during RTH | TIF: {c_green('Day / GTC')}", cell_st)],
        ],
        colWidths=[1.20 * inch, 2.40 * inch, 2.35 * inch, 1.95 * inch, 2.50 * inch],
    )
    t2_guide.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 6.9), ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cbd5e1")), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    story.append(t2_guide)
    story.append(PageBreak())

    # --- SECTION 3 (EXACT ORIGINAL FORMAT) ---
    story.append(Paragraph(xml_safe(f"3. Top {len(contracts_df)} Highest-Grossing Contracts — Dynamic 7-Point Checks & Schedule (12h EST)"), sec_st))
    s3_rows = [["#", "Contract & Status", "Qty / Cost / Profit", "Automated Live Checks & Per-Contract Dynamic Guardrails", "Entry / Intraday / Target Exit (EST)"]]
    for _, c in contracts_df.iterrows():
        exp_lbl = datetime.strptime(c["expiration"], "%Y-%m-%d").strftime("%m/%d/%Y")
        spread_badge = c_red("[WIDE SPREAD]") + "<br/>" if c["spread_tier_tag"] == "WIDE SPREAD" else c_green("[TIGHT SPREAD]") + " "
        ext_badge = c_teal("[EXT-HRS ETF]") + " " if c.get("ext_opt_eligible") else ""
        side_p = c_green("CALL") if c["type"] == "CALL" else c_red("PUT")
        profit_txt = f"+${c['gross_win']:.2f} (+{c['roi_pct']:.1f}%)"
        s3_rows.append([
            Paragraph(c_bold(str(int(c["rank"]))), cell_st),
            Paragraph(f"{spread_badge}{ext_badge}<b>{xml_safe(c['ticker'])}</b> {side_p} <b>${c['strike']:.2f}</b><br/><b>Exp:</b> {exp_lbl} ({int(c['dte'])}d)<br/>{colorize_metric_text(c['live_status'])}", cell_st),
            Paragraph(f"<b>Qty:</b> {int(c['qty'])} | <b>Cost:</b> ${c['total_cost']:.2f}<br/><b>Profit:</b> {c_green(profit_txt)}<br/><b>ML Gate:</b> {colorize_metric_text(c['conf_gate'])}", cell_st),
            Paragraph(
                f"<b>Auto-Filter:</b> {colorize_metric_text(c['contract_filter_line'])}<br/>"
                f"<b>Live Checks:</b> {colorize_metric_text(c['auto_check_summary'])}<br/>"
                f"<b>Price Trigger:</b> {colorize_metric_text(c['price_rule'])}<br/>"
                f"<b>ML Tools:</b> {colorize_metric_text(ml_tools_text(c))}<br/>"
                f"<b>Guardrails:</b> {colorize_metric_text(c['extra_guard'])} | "
                f"<b>Stop:</b> {colorize_metric_text(c['inval_rule'])}",
                cell_st,
            ),
            Paragraph(f"<b>Entry:</b> {xml_safe(c['entry_est'])}<br/><b>Intraday:</b> {xml_safe(c['intraday_exit_est'])}<br/><b>Target Exit:</b> {xml_safe(c['exit_est'])}", cell_st),
        ])
    t3_reasons = Table(s3_rows, colWidths=[0.32 * inch, 1.52 * inch, 1.38 * inch, 5.08 * inch, 2.10 * inch], repeatRows=1)
    t3_reasons.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 6.5), ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cbd5e1")), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 4.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5)]))
    story.append(t3_reasons)
    story.append(PageBreak())

    # --- SECTION 3B (COMPACT ACTIONABLE AUDIT SUMMARY TABLE) ---
    story.append(Paragraph(xml_safe(f"3B. Compact Actionable Summary — ML-First Ranked ({len(contracts_df)} Contracts, Realistic Ask/Bid + Fees — See Section 1E Guide)"), sec_st))
    s3b_rows = [["#", "Contract & Session", "ML Gate & Checks", "Cost / Realistic Target", "Action & Risk Rule"]]
    for _, c in contracts_df.iterrows():
        exp_lbl = datetime.strptime(c["expiration"], "%Y-%m-%d").strftime("%m/%d/%Y")
        side_p = c_green("CALL") if c["type"] == "CALL" else c_red("PUT")
        sess_lbl = c_teal(c["ext_opt_short"]) if c.get("ext_opt_eligible") else '<font color="#64748b"><b>RTH Only</b></font>'
        iv_lbl = c_red("HIGH IV/RV") if float(c.get("iv_rv_ratio", 1.0)) > 1.25 else c_green("IV/RV Fair")
        if c["conf_gate"] == "HIGH-CONF GO":
            action_p = f"{c_green('Priority Watch')}<br/>Limit @ ${c['mid']:.2f}; set GTC hard stop (${c['stop_px']:.2f}) immediately after fill."
        elif c["conf_gate"] == "MODERATE":
            action_p = f"{c_amber('Secondary / Trigger Only')}<br/>{colorize_metric_text(c['price_rule'])}"
        else:
            action_p = f"{c_red('Watch Only (Low ML Conf)')}<br/>Wait for full ORB+VWAP confirmation before sizing."
        s3b_rows.append([
            Paragraph(c_bold(str(int(c["rank"]))), cell_st),
            Paragraph(f"<b>{xml_safe(c['ticker'])}</b> {side_p} <b>${c['strike']:.2f}</b><br/>Exp: {exp_lbl} ({int(c['dte'])}d)<br/>{c_bias(c['spread_tier_tag'])} | {sess_lbl}", cell_st),
            Paragraph(f"{colorize_metric_text(c['conf_gate'])} ({int(c['win_prob'])}%)<br/>{colorize_metric_text(c['live_status'])}<br/>{iv_lbl}<br/>{colorize_metric_text(ml_tools_text(c))}", cell_st),
            Paragraph(f"{colorize_metric_text('Cost: $' + format(c['total_cost'], '.2f'))} ({int(c['qty'])}x)<br/><b>Est. Profit:</b> {c_green('+$' + format(c['gross_win'], '.2f') + ' (+' + format(c['roi_pct'], '.0f') + '%)')}<br/>{colorize_metric_text('Hard Stop: -$' + format(abs(c['safety_risk']), '.2f'))}", cell_st),
            Paragraph(action_p, cell_st),
        ])
    t3b = Table(s3b_rows, colWidths=[0.35 * inch, 2.15 * inch, 2.15 * inch, 2.15 * inch, 3.60 * inch], repeatRows=1)
    t3b.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 6.8), ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cbd5e1")), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 4.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5)]))
    story.append(t3b)
    story.append(PageBreak())

    # --- SECTION 4 ---
    ext_elig_cnt = int(contracts_df["ext_opt_eligible"].sum()) if "ext_opt_eligible" in contracts_df.columns else 0
    rth_only_cnt = len(contracts_df) - ext_elig_cnt
    story.append(Paragraph(xml_safe(f"4. Qualifying Fidelity & Schwab Options Order Tickets Table ({len(contracts_df)} Highest-Grossing Contracts)"), sec_st))
    story.append(Paragraph(f"<b>Session Eligibility Breakdown:</b> {c_teal(f'{ext_elig_cnt} Designated ETF Extended-Hours Eligible')} | <b>{rth_only_cnt} Regular Market Hours (RTH 9:30 AM - 4:00 PM EST) Only</b>", body_st))
    story.append(Spacer(1, 0.04 * inch))
    fid_rows = [["#", "OCC Symbol & Type", "Action / Qty", "Exp & Strike", "Entry Limit & Cost", "Profit Exit & Stop-Limit", "Target Gain / Risk", "BS Greeks & Live Status", "Session / After-Hours", "Entry & Exit (EST)"]]
    for _, c in contracts_df.iterrows():
        side_p = c_green("CALL") if c["type"] == "CALL" else c_red("PUT")
        if c.get("ext_opt_eligible"):
            sess_p = c_teal("EXT-HRS ELIGIBLE (ETF)") + "<br/>Early 7:30-9:25 AM &amp; RTH to 4:15 PM EST<br/>Alpaca/Fidelity/Schwab (Day Limit)"
        else:
            sess_p = '<font color="#64748b"><b>RTH ONLY</b></font><br/>9:30 AM - 4:00 PM EST<br/>No After-Hours Options'
        fid_rows.append([
            Paragraph(c_bold(str(int(c["rank"]))), cell_st),
            Paragraph(f"<b>{xml_safe(c['contract_symbol'])}</b><br/>(<b>{xml_safe(c['ticker'])}</b> {side_p})", cell_st),
            Paragraph(f"<b>Buy to Open</b><br/>Qty: <b>{int(c['qty'])}</b>", cell_st),
            Paragraph(f"<b>{xml_safe(c['expiration'])}</b><br/><b>${c['strike']:.2f}</b> ({int(c['dte'])}d)", cell_st),
            Paragraph(f"<b>Limit @ ${c['mid']:.2f}</b><br/>Ask Cost: <b>${c['total_cost']:.2f}</b> (${c['all_in_cost']:.2f})", cell_st),
            Paragraph(f"{c_green('Tgt: $' + format(c['target_px'], '.2f') + ' (GTC)')}<br/>{c_red('Stp: $' + format(c['stop_px'], '.2f') + ' / Lim: $' + format(c['stop_lim_px'], '.2f'))}", cell_st),
            Paragraph(f"{c_green('+$' + format(c['gross_win'], '.2f') + ' (+' + format(c['roi_pct'], '.1f') + '%)')}<br/>{c_red('Risk: -$' + format(abs(c['safety_risk']), '.2f'))}", cell_st),
            Paragraph(colorize_metric_text(c["greeks_vader"]), cell_st),
            Paragraph(sess_p, cell_st),
            Paragraph(f"<b>In:</b> {xml_safe(c['entry_est'])}<br/><b>Out:</b> {xml_safe(c['exit_est'])}", cell_st),
        ])
    fid_table = Table(fid_rows, colWidths=[0.26 * inch, 1.24 * inch, 0.62 * inch, 0.76 * inch, 1.16 * inch, 1.24 * inch, 1.06 * inch, 1.46 * inch, 1.15 * inch, 1.45 * inch], repeatRows=1)
    fid_table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 6.3), ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#cbd5e1")), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story.append(fid_table)
    story.append(PageBreak())

    # --- SECTION 5 (SPLIT HEADER/BODY CARDS — NO LAYOUTERROR) ---
    story.append(Paragraph(xml_safe(f"5. Exact Code-Run Console Output — Fidelity & Charles Schwab Step-by-Step Tickets (All {len(contracts_df)} Contracts)"), sec_st))
    banner_txt = format_console_banner(now_est, rt_mode, telemetry, tickets_csv, pdf_path, contracts_df, sent_df, filter_note)
    banner_tbl = Table([[Paragraph(colorize_metric_text(banner_txt, preserve_spaces=True), console_st)]], colWidths=[10.50 * inch])
    banner_tbl.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f1f5f9")), ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#1e3a8a")), ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6), ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    story.append(banner_tbl)
    story.append(Spacer(1, 0.10 * inch))

    for _, c in contracts_df.iterrows():
        ticket_lines = format_console_fidelity_ticket(c).splitlines()
        hdr_p = colorize_metric_text(ticket_lines[0] if ticket_lines else "", preserve_spaces=True)
        body_p = colorize_metric_text("\n".join(ticket_lines[1:]) if len(ticket_lines) > 1 else "", preserve_spaces=True)
        card_border = colors.HexColor("#b91c1c") if c["spread_tier_tag"] == "WIDE SPREAD" else colors.HexColor("#15803d")
        hdr_bg = colors.HexColor("#fef2f2") if c["spread_tier_tag"] == "WIDE SPREAD" else colors.HexColor("#ecfdf5")

        t_hdr = Table([[Paragraph(hdr_p, console_hdr_st)]], colWidths=[10.50 * inch])
        t_hdr.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), hdr_bg),
            ("BOX", (0, 0), (-1, -1), 1.5, card_border),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))

        t_body = Table([[Paragraph(body_p, console_st)]], colWidths=[10.50 * inch])
        t_body.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
            ("BOX", (0, 0), (-1, -1), 1.5, card_border),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))

        story.append(t_hdr)
        story.append(t_body)
        story.append(Spacer(1, 0.12 * inch))

    story.append(PageBreak())

    # --- SECTION 6 ---
    story.append(Paragraph(xml_safe(f"6. Complete VADER Scored Media & Article Log (ALL {len(sent_df)} Unique Articles — 12h EST)"), sec_st))
    if sent_df.empty:
        story.append(Paragraph("No VADER articles collected.", body_st))
    else:
        s_rows = [["#", "Ticker", "Media Source / Publisher", "Published (EST)", "Bias", "Comp", "Pos / Neu / Neg", "Headline"]]
        for _, r in sent_df.iterrows():
            s_rows.append([
                Paragraph(c_bold(str(int(r["num"]))), cell_st), Paragraph(c_bold(str(r["ticker"])), cell_st),
                Paragraph(xml_safe(f"{r['media_source']} ({r['publisher']})"), cell_st), Paragraph(xml_safe(r["published_est"]), cell_st),
                Paragraph(c_bias(str(r["sentiment"])), cell_st), Paragraph(c_signed(float(r["compound"]), "+.4f"), cell_st),
                Paragraph(f"{c_green(format(r['pos'], '.2f'))} / {c_amber(format(r['neu'], '.2f'))} / {c_red(format(r['neg'], '.2f'))}", cell_st),
                Paragraph(xml_safe(r["headline"]), cell_st),
            ])
        s_tbl = Table(s_rows, colWidths=[0.35 * inch, 0.50 * inch, 1.50 * inch, 1.25 * inch, 0.65 * inch, 0.60 * inch, 0.88 * inch, 4.67 * inch], repeatRows=1)
        s_tbl.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 6.5), ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#cbd5e1")), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        story.append(s_tbl)

    # --- SECTION 8: HIGHEST-PROBABILITY CONTRACTS MEETING ALL TRIGGERS, GUARDRAILS, INDICATORS & METRICS ---
    story.append(PageBreak())
    sec8_hdr_st = ParagraphStyle("Sec8HdrSt", parent=sec_st, textColor=colors.HexColor("#15803d"))
    story.append(Paragraph("8. Highest-Probability Contracts Meeting All Triggers, Guardrails, Indicators & Metrics", sec8_hdr_st))
    story.append(Paragraph(
        "Audited across all ranked contracts against every trigger, guardrail, indicator, and metric ("
        f"{c_green('HIGH-CONF GO >=60%')} + {c_green('[TIGHT SPREAD]')} + {c_green('IV/RV Fair <=1.25x')} + "
        f"{c_green('RVOL >= floor')} + {c_green('Healthy RSI(14)')} + {c_green('Clean (No Earnings)')} + "
        f"{c_teal('Touch Odds 25%-60%')}):",
        body_st,
    ))
    story.append(Spacer(1, 0.05 * inch))

    s8_rows = [[
        "Contract & Tier",
        "ML & Touch Odds",
        "All Passing Guardrails & Metrics",
        "Dynamic Trigger & Invalidation",
        "Target & Stop (1x / Ticket)",
    ]]

    s8_qualified: List[Tuple[int, Any]] = []
    if contracts_df is not None and not contracts_df.empty:
        for _, c in contracts_df.iterrows():
            sp_ok = bool(c.get("spread_ok", False))
            iv_ok = float(c.get("iv_rv_ratio", 99.0)) <= 1.25
            rvol_ok = bool(c.get("rvol_ok", False))
            rsi_ok = bool(c.get("rsi_ok", False))
            earn_ok = str(c.get("earnings_flag", "")).startswith("Clean")
            touch_v = int(c.get("touch_pct", 0))
            touch_ok = 25 <= touch_v <= 60
            if not (sp_ok and iv_ok and rvol_ok and rsi_ok and earn_ok and touch_ok):
                continue
            wp_v = int(c.get("win_prob", 0))
            pc_v = int(c.get("passed_checks", 0))
            if int(c.get("conf_rank", 0)) >= 2:
                s8_qualified.append((1, c))
            elif pc_v >= 6:
                s8_qualified.append((2, c))

        s8_qualified.sort(
            key=lambda item: (
                item[0],
                -int(item[1].get("passed_checks", 0)),
                -int(item[1].get("win_prob", 0)),
                -float(item[1].get("gross_win", 0.0)),
            )
        )

    if not s8_qualified:
        s8_rows.append([
            Paragraph(f"{c_amber('STAND BY')}<br/>No contract passed all Tier 1/2 guardrails", cell_st),
            Paragraph(c_slate("Awaiting >=60% ML or 6/7+ ORB+VWAP"), cell_st),
            Paragraph("Requires Tight Spread, IV/RV <= 1.25x, RVOL >= floor, Healthy RSI, Clean Earnings, Touch 25%-60%.", cell_st),
            Paragraph(c_amber("Re-run at 9:45 AM EST for confirmed 15m ORB + VWAP alignment."), cell_st),
            Paragraph(c_amber("Stay in Cash / Watchlist"), cell_st),
        ])
    else:
        for idx_s8, (tier_num, c) in enumerate(s8_qualified, start=1):
            exp_lbl = datetime.strptime(str(c["expiration"]), "%Y-%m-%d").strftime("%m/%d/%Y")
            side_p = c_green("CALL") if c["type"] == "CALL" else c_red("PUT")
            tier_badge = (
                c_green(f"TOP TIER #{idx_s8} (HIGH-CONF GO)")
                if tier_num == 1
                else c_teal(f"RUNNER-UP #{idx_s8} ({int(c['passed_checks'])}/7 PASS)")
            )
            mny_lbl = "ITM" if ((c["type"] == "CALL" and c["strike"] < c["spot"]) or (c["type"] == "PUT" and c["strike"] > c["spot"])) else "OTM"
            one_x_win = round(float(c["gross_win"]) / max(int(c["qty"]), 1), 2)
            vco_b = str(c.get("vco_badge", "[VCO STANDARD]"))
            s8_rows.append([
                Paragraph(
                    f"<b>#{idx_s8} {xml_safe(c['ticker'])}</b> {side_p} <b>${c['strike']:.2f}</b><br/>"
                    f"Exp: {exp_lbl} ({int(c['dte'])}d) [Rank #{int(c['rank'])}]<br/>{tier_badge}",
                    cell_st,
                ),
                Paragraph(
                    f"{colorize_metric_text(c['conf_gate'])} {colorize_metric_text('(' + str(int(c['win_prob'])) + '%)')}<br/>"
                    f"{colorize_metric_text('Touch Odds: ' + str(int(c['touch_pct'])) + '%')}<br/>"
                    f"{colorize_metric_text('Delta:' + format(c['delta'], '+.2f'))} {colorize_metric_text('(' + format(c['otm_pct'], '.1f') + '% ' + mny_lbl + ')')}<br/>"
                    f"{colorize_metric_text('Gamma:' + format(c['gamma'], '.3f'))}",
                    cell_st,
                ),
                Paragraph(
                    colorize_metric_text(
                        f"[TIGHT SPREAD] Spread: {c['spread_pct']:.1f}% (${c['spread_usd']:.2f}) | "
                        f"IV/RV: {c['iv_rv_ratio']:.2f}x (IV:{int(c['iv_pct'])}% vs YZ:{float(c['yz_vol_pct']):.0f}% Fair) | "
                        f"RVOL: {c['extra_guard'].split('|')[0].replace('RVOL:', '').strip()} | "
                        f"{vco_b} | {c['earnings_flag']}"
                    )
                    + "<br/>" + colorize_metric_text(ml_tools_text(c)),
                    cell_st,
                ),
                Paragraph(
                    f"{colorize_metric_text(c['price_rule'])}<br/>"
                    f"Spot: {c_blue('$' + format(c['spot'], '.2f'))} | {colorize_metric_text(c['live_status'])}<br/>"
                    f"{colorize_metric_text(c['inval_rule'])}",
                    cell_st,
                ),
                Paragraph(
                    f"{colorize_metric_text('Limit @ $' + format(c['mid'], '.2f'))} ({colorize_metric_text('BS Fair: $' + format(c['bs_fair'], '.2f'))})<br/>"
                    f"{c_green('Target: $' + format(c['target_px'], '.2f') + ' (+' + format(c['roi_pct'], '.1f') + '%)')}<br/>"
                    f"{c_green('1x Profit: +$' + format(one_x_win, '.2f'))} ({c_green(str(int(c['qty'])) + 'x: +$' + format(c['gross_win'], '.2f'))})<br/>"
                    f"{c_red('Hard Stop: $' + format(c['stop_px'], '.2f'))}",
                    cell_st,
                ),
            ])

    t8_best = Table(
        s8_rows,
        colWidths=[1.85 * inch, 1.55 * inch, 2.75 * inch, 2.45 * inch, 1.80 * inch],
        repeatRows=1,
    )
    t8_best.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#15803d")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 6.5),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f0fdf4")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
    ]))
    story.append(t8_best)

    doc.build(story)


# ==============================================================================
# SPEED-BOOST PATCH: PARALLEL HTTP/ALPACA FETCHING + DAILY ML DISK CACHE
# ==============================================================================
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

_ORIG_CURL_CLIENT_CLS = CurlCacheClient
_ORIG_COLLECT_VADER_FN = collect_vader_sentiment_items
_ORIG_SCORE_MODELS_FN = score_models_walk_forward
_ORIG_FIND_TOP_ROI_FN = find_top_roi_contracts


class FastCurlCacheClient(_ORIG_CURL_CLIENT_CLS):
    """Thread-safe curl_cffi client with short timeouts, negative caching, and batched disk saves."""

    def __init__(self, cache_tag: str, cache_dir: str = "cache", ttl_seconds: int = 900):
        super().__init__(cache_tag=cache_tag, cache_dir=cache_dir, ttl_seconds=ttl_seconds)
        self._lock = threading.Lock()
        self._local = threading.local()
        self._dirty_writes = 0

    def _get_session(self):
        sess = getattr(self._local, "session", None)
        if sess is None:
            sess = cffi_requests.Session(impersonate="chrome")
            self._local.session = sess
        return sess

    def flush(self) -> None:
        with self._lock:
            if self._dirty_writes > 0:
                super()._save_store()
                self._dirty_writes = 0

    def _record_store(self, key: str, entry: Dict[str, Any]) -> None:
        with self._lock:
            self._store[key] = entry
            self._dirty_writes += 1
            if self._dirty_writes >= 25:
                super()._save_store()
                self._dirty_writes = 0

    def fetch_json(
        self, url: str, params: Optional[Dict[str, Any]] = None, headers: Optional[Dict[str, str]] = None
    ) -> Dict[str, Any]:
        key = self._cache_key(url, params)
        now = time.time()
        with self._lock:
            hit = self._store.get(key)
        if hit:
            ttl = 900 if hit.get("neg") else self.ttl_seconds
            if (now - hit.get("ts", 0)) < ttl:
                return hit["data"]

        req_headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "en-US,en;q=0.9",
        }
        if headers:
            req_headers.update(headers)
        try:
            resp = self._get_session().get(url, params=params, headers=req_headers, timeout=6)
            resp.raise_for_status()
            parsed = resp.json()
            self._record_store(key, {"ts": now, "data": parsed, "neg": False})
            return parsed
        except Exception:
            self._record_store(key, {"ts": now, "data": {}, "neg": True})
            raise

    def fetch_text(self, url: str, params: Optional[Dict[str, Any]] = None) -> str:
        key = self._cache_key(url, params)
        now = time.time()
        with self._lock:
            hit = self._store.get(key)
        if hit:
            ttl = 900 if hit.get("neg") else self.ttl_seconds
            if (now - hit.get("ts", 0)) < ttl:
                return str(hit.get("data", ""))

        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
            "Accept": "application/rss+xml, application/xml, text/xml, text/html, */*;q=0.9",
            "Accept-Language": "en-US,en;q=0.9",
        }
        txt = ""
        try:
            resp = self._get_session().get(url, params=params, headers=headers, timeout=6)
            resp.raise_for_status()
            txt = resp.text or ""
        except Exception:
            txt = ""

        if txt and len(txt.strip()) > 20:
            self._record_store(key, {"ts": now, "data": txt, "neg": False})
            return txt
        self._record_store(key, {"ts": now, "data": "", "neg": True})
        return ""


CurlCacheClient = FastCurlCacheClient


_ML_DISK_CACHE_PATH = Path("cache") / "ml_walkforward_cache.pkl"
_ML_CACHE_LOCK = threading.Lock()
_ML_MEM_CACHE: Dict[Any, Any] = {}
if _ML_DISK_CACHE_PATH.exists():
    try:
        with open(_ML_DISK_CACHE_PATH, "rb") as _mfh:
            _ML_MEM_CACHE = pickle.load(_mfh)
    except Exception:
        _ML_MEM_CACHE = {}


def score_models_walk_forward(
    hist: pd.DataFrame, macro_hist: Optional[pd.DataFrame] = None
) -> Dict[str, Any]:
    """V6: trains on completed daily bars only, so one fit per ticker per day is valid all session."""
    if hist is None or hist.empty:
        return _ORIG_SCORE_MODELS_FN(hist, macro_hist=macro_hist)
    done = completed_bars(hist)
    key = ml_cache_key(hist)
    with _ML_CACHE_LOCK:
        hit = _ML_MEM_CACHE.get(key)
    if hit is not None:
        return hit
    res = _ORIG_SCORE_MODELS_FN(done, macro_hist=macro_hist)
    res["schema_ver"], res["fit_key"] = ML_SCHEMA_VER, key
    with _ML_CACHE_LOCK:
        _ML_MEM_CACHE[key] = res
        _ML_CACHE_DIRTY.append(key)
    return res


_ML_CACHE_DIRTY: List[Any] = []


def completed_bars(hist: pd.DataFrame) -> pd.DataFrame:
    """Drops today's still-forming daily bar."""
    now = datetime.now(EST_TZ)
    if str(hist.index[-1])[:10] == now.strftime("%Y-%m-%d") and now.hour < 16 and len(hist) > 1:
        out = hist.iloc[:-1].copy()
        out.attrs = {"sym": hist.attrs.get("sym", "")}
        return out
    return hist


def ml_cache_key(hist: pd.DataFrame) -> Tuple[str, str, str]:
    return (ML_SCHEMA_VER, str(hist.attrs.get("sym", "")).upper(), str(completed_bars(hist).index[-1])[:10])


def flush_ml_cache() -> None:
    with _ML_CACHE_LOCK:
        if not _ML_CACHE_DIRTY:
            return
        keep = {k: v for k, v in _ML_MEM_CACHE.items() if isinstance(k, tuple) and k and k[0] == ML_SCHEMA_VER}
        _ML_DISK_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(_ML_DISK_CACHE_PATH, "wb") as _mfh:
            pickle.dump(keep, _mfh)
        _ML_CACHE_DIRTY.clear()


def collect_vader_sentiment_items(
    tickers: List[str],
    client: CurlCacheClient,
    now_est: datetime,
    target_items: int = 600,
) -> Tuple[pd.DataFrame, Dict[str, str], int]:
    """Fetches sentiment feeds across tickers concurrently while preserving exact deduplication and source counts."""
    if len(tickers) <= 3:
        out = _ORIG_COLLECT_VADER_FN(tickers, client=client, now_est=now_est, target_items=target_items)
        if hasattr(client, "flush"):
            client.flush()
        return out

    per_ticker_target = max(16, (target_items // max(len(tickers), 1)) + 6)
    per_sym_results: Dict[str, Tuple[pd.DataFrame, Dict[str, str], int]] = {}

    def _fetch_one_sym(sym: str) -> Tuple[str, pd.DataFrame, Dict[str, str], int]:
        df_s, diag_s, raw_s = _ORIG_COLLECT_VADER_FN([sym], client=client, now_est=now_est, target_items=per_ticker_target)
        return sym, df_s, diag_s, raw_s

    with ThreadPoolExecutor(max_workers=10) as pool:
        futures = [pool.submit(_fetch_one_sym, s) for s in tickers]
        for fut in as_completed(futures):
            try:
                sym, df_s, diag_s, raw_s = fut.result()
                per_sym_results[sym] = (df_s, diag_s, raw_s)
            except Exception:
                continue

    if hasattr(client, "flush"):
        client.flush()

    seen_headlines: set[str] = set()
    merged_rows: List[Dict[str, Any]] = []
    raw_total = 0
    diag_totals: Dict[str, int] = {
        "Alpaca News (Benzinga)": 0, "Yahoo Finance": 0, "Google News RSS": 0,
        "Bing News RSS": 0, "Seeking Alpha": 0, "StockTwits": 0, "Reddit (Subreddits RSS)": 0,
    }

    for sym in tickers:
        if sym not in per_sym_results:
            continue
        df_s, diag_s, raw_s = per_sym_results[sym]
        raw_total += raw_s
        for k, v_str in diag_s.items():
            m = re.search(r"\((\d+)\s+raw", str(v_str))
            if m:
                diag_totals[k] = diag_totals.get(k, 0) + int(m.group(1))
        if df_s is None or df_s.empty:
            continue
        for _, r in df_s.iterrows():
            if len(merged_rows) >= target_items:
                break
            hl = str(r.get("headline", "")).strip()
            dk = hl.lower()
            if not hl or dk in seen_headlines:
                continue
            seen_headlines.add(dk)
            rec = r.to_dict()
            rec["num"] = len(merged_rows) + 1
            merged_rows.append(rec)

    diagnostics = {k: f"OK ({v} raw items)" for k, v in diag_totals.items()}
    return pd.DataFrame(merged_rows), diagnostics, raw_total


def find_top_roi_contracts(
    tickers: List[str],
    client: CurlCacheClient,
    sent_df: pd.DataFrame,
    benchmarks: Dict[str, Dict[str, Any]],
    macro_hist: pd.DataFrame,
    qty: int,
    max_contract_cost: float,
    now_est: datetime,
    rt_mode: Dict[str, str],
    filter_side: str = "ALL",
    require_confirmed: bool = False,
    filter_rsi: bool = True,
    min_profit: float = 50.00,
    min_opt_px: float = 0.20,
    min_stock_px: float = 15.00,
    max_expirations: int = 6,
    min_dte: int = 1,
    limit_contracts: int = 60,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, Any]], str]:
    """Pre-warms daily bars, 5m levels, option chains, earnings, and ML scores in parallel across tickers."""
    prefetched: Dict[str, Dict[str, Any]] = {}
    safe_min_dte = max(1, int(min_dte))

    def _prep_ticker(sym: str) -> Optional[Tuple[str, Dict[str, Any]]]:
        hist = fetch_alpaca_daily_bars(sym, start_date=HISTORY_START_DATE)
        if hist is None or hist.empty or len(hist) < 30:
            return None
        hist.attrs["sym"] = sym
        spot = float(hist["Close"].dropna().iloc[-1])
        if len(tickers) > 1 and spot < min_stock_px:
            return None
        ml_res = score_models_walk_forward(hist, macro_hist=macro_hist)
        lv_res = compute_intraday_levels(sym, spot)
        if rt_mode.get("active_key") == "AFTER_HOURS" and float(lv_res.get("rth_close", 0.0) or 0.0) > 0:
            live_sp = float(lv_res["rth_close"])
        else:
            live_sp = lv_res["spot"] if lv_res["spot"] > 0 else spot
        earn_dt = fetch_next_earnings_date_nasdaq(sym, client, now_est)
        chains_res = load_alpaca_option_chains(
            sym, now_est=now_est, max_expirations=max_expirations, min_dte=safe_min_dte, spot=live_sp
        )
        return sym, {"hist": hist, "ml": ml_res, "lv": lv_res, "earn": earn_dt, "chains": chains_res}

    with ThreadPoolExecutor(max_workers=12) as pool:
        for fut in as_completed([pool.submit(_prep_ticker, s) for s in tickers]):
            try:
                item = fut.result()
                if item is not None:
                    prefetched[item[0]] = item[1]
            except Exception as _e:
                print(f"[PREP WARN] {type(_e).__name__}: {_e}")
                continue

    flush_ml_cache()
    if hasattr(client, "flush"):
        client.flush()

    _orig_daily = fetch_alpaca_daily_bars
    _orig_5m = compute_intraday_levels
    _orig_earn = fetch_next_earnings_date_nasdaq
    _orig_chains = load_alpaca_option_chains
    _orig_ml = score_models_walk_forward

    try:
        def _p_daily(sym: str, start_date: str = HISTORY_START_DATE) -> pd.DataFrame:
            return prefetched[sym]["hist"] if sym in prefetched else _orig_daily(sym, start_date=start_date)

        def _p_5m(sym: str, fallback_spot: float) -> Dict[str, Any]:
            return prefetched[sym]["lv"] if sym in prefetched else _orig_5m(sym, fallback_spot)

        def _p_earn(sym: str, cl: CurlCacheClient, dt: datetime) -> Optional[datetime]:
            return prefetched[sym]["earn"] if sym in prefetched else _orig_earn(sym, cl, dt)

        def _p_chains(sym: str, now_est: datetime, max_expirations: int = 6, min_dte: int = 1, spot: float = 0.0):
            return prefetched[sym]["chains"] if sym in prefetched else _orig_chains(
                sym, now_est=now_est, max_expirations=max_expirations, min_dte=min_dte, spot=spot
            )

        def _p_ml(hist: pd.DataFrame, macro_hist: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
            s_tag = getattr(hist, "attrs", {}).get("sym", "")
            if s_tag in prefetched:
                return prefetched[s_tag]["ml"]
            return _orig_ml(hist, macro_hist=macro_hist)

        globals()["fetch_alpaca_daily_bars"] = _p_daily
        globals()["compute_intraday_levels"] = _p_5m
        globals()["fetch_next_earnings_date_nasdaq"] = _p_earn
        globals()["load_alpaca_option_chains"] = _p_chains
        globals()["score_models_walk_forward"] = _p_ml

        active_tickers = [s for s in tickers if s in prefetched] or tickers
        return _ORIG_FIND_TOP_ROI_FN(
            tickers=active_tickers,
            client=client,
            sent_df=sent_df,
            benchmarks=benchmarks,
            macro_hist=macro_hist,
            qty=qty,
            max_contract_cost=max_contract_cost,
            now_est=now_est,
            rt_mode=rt_mode,
            filter_side=filter_side,
            require_confirmed=require_confirmed,
            filter_rsi=filter_rsi,
            min_profit=min_profit,
            min_opt_px=min_opt_px,
            min_stock_px=min_stock_px,
            max_expirations=max_expirations,
            min_dte=min_dte,
            limit_contracts=limit_contracts,
        )
    finally:
        globals()["fetch_alpaca_daily_bars"] = _orig_daily
        globals()["compute_intraday_levels"] = _orig_5m
        globals()["fetch_next_earnings_date_nasdaq"] = _orig_earn
        globals()["load_alpaca_option_chains"] = _orig_chains
        globals()["score_models_walk_forward"] = _orig_ml


# ==============================================================================
# V5 ADDITIVE UPGRADE LAYER: RL-0 + TIER 1 (T1-1..4) + TIER 2 (T2-1..4) + STOCK V3 (V3-1..5)
# ==============================================================================
import random

# Extend PDF metric highlighting for new V5 badges without removing existing rules
_COLOR_RULES.extend([
    (r"\[Ex-Div Risk: [^\]]*\]|\[TOP LOSER [^\]]*\]|\[STALE QUOTE [^\]]*\]|OptVWAP: Stretched \([^)]*\)|\[FLOW DIVERGENCE\]", "#b91c1c"),
    (r"\[HEAVY MOC [^\]]*\]|\[UNUSUAL VOL/OI\]|\[MYVCO 5-45 DTE\]|GlobalSemi: [^\|\]]+", "#6d28d9"),
    (r"Depth:[0-9]+x[0-9]+|OptVWAP: Fair \([^)]*\)|UOA:\$[0-9,.]+[KM]?", "#0f766e"),
    (r"\[HIGH YZ>=120%\]", "#b91c1c"),
    (r"WATCHLIST ONLY|HC-WATCH", "#b45309"),
    (r"P/C OI:N/A \(No Chain OI\)", "#475569"),
    # labels that did not exist in the original report, in the original palette
    (r"NO ML FORECAST|UNTRACKED \([0-9]+d\)", "#475569"),
    (r"MOVE-SIZE EDGE", "#15803d"),
    (r"\[MARKET CLOSED\]|ML Move: N/A", "#475569"),
    (r"Hold: [0-9.]+d", "#1d4ed8"),
    (r"MOVE-SIZE \(UNTESTED\)|NO PROVEN EDGE|Earnings Date Unknown|\[Earnings Unknown\]", "#b45309"),
])


# ML Tools line: each tool is good / moderate / bad; volatility keeps purple, quotes and fair value keep teal. First in the list so the whole tool gets one color;
# the original rules below are unchanged.
_ML_TOOL = r"(?:Odds|EV|Edge|Stock Buyers): [^|\[]*"
_COLOR_RULES[:0] = [(_ML_TOOL + r"\[GOOD\]", "#15803d"), (_ML_TOOL + r"\[MODERATE\]", "#b45309"), (_ML_TOOL + r"\[BAD\]", "#b91c1c"),
                    (r"ML Move: [0-9.]+% vs Market [0-9.]+%", "#6d28d9"), (r"Quote Age: [0-9]+[smhd]", "#0f766e"),          # purple = volatility, teal = quote and fair value, as in the original
                    (r"\[FAIR VALUE\]", "#0f766e"), (r"\[GOOD\]", "#15803d"), (r"\[MODERATE\]", "#b45309"), (r"\[BAD\]", "#b91c1c")]


def _v5_float(val: Any, default: float = 0.0) -> float:
    try:
        if val is None or val == "":
            return default
        return float(val)
    except Exception:
        return default


def _v5_int(val: Any, default: int = 0) -> int:
    try:
        if val is None or val == "":
            return default
        return int(float(val))
    except Exception:
        return default


class AlpacaDualRateLimiter:
    """RL-0: Dual-bucket HTTP 200 rate-limit controller for Trading API (200/m) and Market Data API (10,000/m)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._local = threading.local()
        self._sem = {
            "trading": threading.Semaphore(3),
            "data": threading.Semaphore(8),
        }
        self._floors = {"trading": 15, "data": 250}
        self._state: Dict[str, Dict[str, Any]] = {
            "trading": {"limit": 200, "remaining": 200, "reset": 0.0, "calls": 0, "ok_200": 0, "r429": 0},
            "data": {"limit": 10000, "remaining": 10000, "reset": 0.0, "calls": 0, "ok_200": 0, "r429": 0},
        }
        self._forbidden: set[str] = set()
        self._active_opt_feed: str = "opra"

    def _get_session(self):
        sess = getattr(self._local, "session", None)
        if sess is None:
            sess = cffi_requests.Session(impersonate="chrome")
            self._local.session = sess
        return sess

    def is_forbidden(self, feature_key: str) -> bool:
        with self._lock:
            return feature_key in self._forbidden

    def mark_forbidden(self, feature_key: str, note: str = "") -> None:
        with self._lock:
            self._forbidden.add(feature_key)

    def _auth_headers(self) -> Dict[str, str]:
        api_key = (os.environ.get("ALPACA_API_KEY", "") or ALPACA_CFG.get("api_key", "")).strip().strip('"').strip("'")
        secret_key = (os.environ.get("ALPACA_SECRET_KEY", "") or ALPACA_CFG.get("secret_key", "")).strip().strip('"').strip("'")
        return {
            "APCA-API-KEY-ID": api_key,
            "APCA-API-SECRET-KEY": secret_key,
            "Accept": "application/json",
        }

    def trading_base(self) -> str:
        live_env = os.environ.get("ALPACA_LIVE_TRADE", "").strip().lower()
        is_live = (live_env == "true") if live_env else bool(ALPACA_CFG.get("live_trade"))
        return "https://api.alpaca.markets" if is_live else "https://api.alpaca.markets"

    def data_base(self) -> str:
        return "https://data.alpaca.markets"

    def get_json(
        self,
        domain: str,
        path: str,
        params: Optional[Dict[str, Any]] = None,
        feature_key: Optional[str] = None,
        timeout: int = 12,
    ) -> Tuple[int, Dict[str, Any]]:
        """Executes a rate-paced GET request, enforcing HTTP 200 pacing, 429 reset sleep, and 403 auto-gating."""
        if feature_key and self.is_forbidden(feature_key):
            return 403, {}
        headers = self._auth_headers()
        if not headers["APCA-API-KEY-ID"] or not headers["APCA-API-SECRET-KEY"]:
            return 401, {}

        base = self.trading_base() if domain == "trading" else self.data_base()
        url = f"{base}{path}"
        floor = self._floors.get(domain, 15)

        for attempt in range(4):
            sleep_for = 0.0
            with self._lock:
                st = self._state[domain]
                if st["remaining"] <= floor and st["reset"] > time.time():
                    sleep_for = min(15.0, max(0.25, st["reset"] - time.time() + 0.25))
            if sleep_for > 0:
                time.sleep(sleep_for)

            with self._sem[domain]:
                try:
                    resp = self._get_session().get(url, params=params, headers=headers, timeout=timeout)
                except Exception as exc:
                    if attempt < 2:
                        time.sleep(0.5 * (2 ** attempt))
                        continue
                    print(f"[V5 HTTP WARN] {domain} {path}: {type(exc).__name__}: {exc}")
                    return 0, {}

            code = int(getattr(resp, "status_code", 0) or 0)
            hdrs = {str(k).lower(): str(v) for k, v in (getattr(resp, "headers", {}) or {}).items()}
            with self._lock:
                st = self._state[domain]
                st["calls"] += 1
                if "x-ratelimit-limit" in hdrs:
                    st["limit"] = _v5_int(hdrs["x-ratelimit-limit"], st["limit"])
                if "x-ratelimit-remaining" in hdrs:
                    st["remaining"] = _v5_int(hdrs["x-ratelimit-remaining"], st["remaining"])
                if "x-ratelimit-reset" in hdrs:
                    st["reset"] = _v5_float(hdrs["x-ratelimit-reset"], st["reset"])
                if code == 200:
                    st["ok_200"] += 1
                elif code == 429:
                    st["r429"] += 1

            if code == 200:
                try:
                    return 200, resp.json()
                except Exception:
                    return 200, {}
            if code == 401:
                return 401, {}
            if code == 403:
                if feature_key:
                    self.mark_forbidden(feature_key, path)
                return 403, {}
            if code == 400:
                return 400, {}
            if code == 429:
                reset_ts = _v5_float(hdrs.get("x-ratelimit-reset"), 0.0)
                wait_s = max(0.5, reset_ts - time.time() + 0.25) if reset_ts > time.time() else (1.0 * (2 ** attempt))
                time.sleep(min(20.0, wait_s + random.uniform(0.05, 0.25)))
                continue
            if code in {500, 502, 503, 504} and attempt < 2:
                time.sleep(0.6 * (2 ** attempt))
                continue
            return code, {}

        return 429, {}

    def health_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "trading": dict(self._state["trading"]),
                "data": dict(self._state["data"]),
                "opt_feed": self._active_opt_feed,
                "forbidden": sorted(self._forbidden),
            }


_V5_RL = AlpacaDualRateLimiter()

# Session-level additive state stores (never mutate original V4 structures)
_V5_LIVE_CALENDAR: Dict[str, Dict[str, str]] = {}
_V5_CLOCK_INFO: Dict[str, Any] = {}
_V5_OPTIONS_ENABLED: set[str] = set()
_V5_DIV_EX_DATES: Dict[str, datetime] = {}
_V5_CONTRACT_META: Dict[str, Dict[str, Any]] = {}
_V5_CHAIN_EXTRAS: Dict[str, Dict[str, Any]] = {}
_V5_STOCK_SNAP: Dict[str, Dict[str, Any]] = {}
_V5_STOCK_AUCTIONS: Dict[str, Dict[str, Any]] = {}
_V5_SCREENER_META: Dict[str, Dict[str, Any]] = {}
_V5_CRYPTO_PROXY: Dict[str, Any] = {}
_V5_OPRA_COND_MAP: Dict[str, str] = {}
_V5_OPRA_EXCH_MAP: Dict[str, str] = {}
_V5_GLOBAL_V3_PULSE: Dict[str, Any] = {"status": "Disabled", "feeds": {}, "semi_bias": "N/A", "summary": "Stock v3 disabled"}


def _v5_load_daily_cache(name: str, now_est: datetime) -> Optional[Any]:
    p = Path("cache") / f"{name}_{now_est.strftime('%Y%m%d')}.json"
    if p.exists():
        try:
            with open(p, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except Exception:
            return None
    return None


def _v5_save_daily_cache(name: str, now_est: datetime, payload: Any) -> None:
    p = Path("cache") / f"{name}_{now_est.strftime('%Y%m%d')}.json"
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
    except Exception:
        pass


# --- T1-4: Official Exchange Calendar (including 1:00 PM half-days), Clock, options_enabled & Ex-Div ---
def v5_sync_calendar_clock_assets(now_est: datetime) -> None:
    global _V5_LIVE_CALENDAR, _V5_CLOCK_INFO, _V5_OPTIONS_ENABLED

    cal_cached = _v5_load_daily_cache("v5_calendar", now_est)
    if isinstance(cal_cached, dict) and cal_cached:
        _V5_LIVE_CALENDAR = cal_cached
    else:
        start_s = (now_est - timedelta(days=5)).strftime("%Y-%m-%d")
        end_s = (now_est + timedelta(days=460)).strftime("%Y-%m-%d")
        code, data = _V5_RL.get_json("trading", "/v2/calendar", params={"start": start_s, "end": end_s}, feature_key="trading:calendar")
        if code == 200 and isinstance(data, list):
            parsed = {}
            for row in data:
                d_s = str(row.get("date", "")).strip()
                if d_s:
                    parsed[d_s] = {"open": str(row.get("open", "09:30")), "close": str(row.get("close", "16:00"))}
            if parsed:
                _V5_LIVE_CALENDAR = parsed
                _v5_save_daily_cache("v5_calendar", now_est, parsed)

    code_c, clk = _V5_RL.get_json("trading", "/v2/clock", feature_key="trading:clock")
    if code_c == 200 and isinstance(clk, dict):
        _V5_CLOCK_INFO = clk

    opt_cached = _v5_load_daily_cache("v5_options_enabled", now_est)
    if isinstance(opt_cached, list) and opt_cached:
        _V5_OPTIONS_ENABLED = set(opt_cached)
    else:
        code_a, assets = _V5_RL.get_json(
            "trading",
            "/v2/assets",
            params={"status": "active", "attributes": "options_enabled"},
            feature_key="trading:assets_opt",
        )
        if code_a == 200 and isinstance(assets, list):
            syms = sorted({str(a.get("symbol", "")).strip().upper() for a in assets if a.get("symbol")})
            if syms:
                _V5_OPTIONS_ENABLED = set(syms)
                _v5_save_daily_cache("v5_options_enabled", now_est, syms)


def v5_prefetch_corporate_actions_dividends(tickers: List[str], now_est: datetime) -> None:
    """T1-4: Fetches upcoming cash dividend ex-dates to flag CALL early-assignment risk."""
    if not tickers:
        return
    start_s = now_est.strftime("%Y-%m-%d")
    end_s = (now_est + timedelta(days=200)).strftime("%Y-%m-%d")
    for i in range(0, len(tickers), 50):
        chunk = tickers[i : i + 50]
        code, payload = _V5_RL.get_json(
            "data",
            "/v1/corporate-actions",
            params={"symbols": ",".join(chunk), "types": "cash_dividend", "start": start_s, "end": end_s, "limit": 1000},
            feature_key="data:corporate_actions",
        )
        if code != 200 or not isinstance(payload, dict):
            continue
        ca_box = payload.get("corporate_actions", payload)
        divs = ca_box.get("cash_dividends", []) if isinstance(ca_box, dict) else []
        for dv in divs or []:
            sym = str(dv.get("symbol", "")).strip().upper()
            ex_raw = str(dv.get("ex_date", "")).strip()
            if not sym or not ex_raw:
                continue
            dt_p = pd.to_datetime(ex_raw, errors="coerce")
            if pd.notna(dt_p):
                d_est = dt_p.to_pydatetime().replace(tzinfo=EST_TZ)
                if d_est.date() >= now_est.date():
                    prev = _V5_DIV_EX_DATES.get(sym)
                    if prev is None or d_est < prev:
                        _V5_DIV_EX_DATES[sym] = d_est


# Upgrade market-closed check & half-day exit adjustment additively
_ORIG_V4_IS_CLOSED = _is_market_closed_day
_ORIG_V4_BUILD_SCHED = build_dynamic_entry_exit_schedule


def _is_market_closed_day(dt: datetime) -> bool:
    if _V5_LIVE_CALENDAR:
        d_s = dt.strftime("%Y-%m-%d")
        dates_sorted = sorted(_V5_LIVE_CALENDAR.keys())
        if dates_sorted and dates_sorted[0] <= d_s <= dates_sorted[-1]:
            return d_s not in _V5_LIVE_CALENDAR
    return _ORIG_V4_IS_CLOSED(dt)


def build_dynamic_entry_exit_schedule(
    now_est: datetime, exp_str: str, dte: int, rt_mode: Dict[str, str], ext_eligible: bool = False
) -> Dict[str, str]:
    sched = _ORIG_V4_BUILD_SCHED(now_est, exp_str, dte, rt_mode, ext_eligible=ext_eligible)
    if not _V5_LIVE_CALENDAR:
        return sched
    for key_lbl, target_hm in [("intraday_exit_est", "12:30 PM EST"), ("exit_est", "12:15 PM EST")]:
        raw = str(sched.get(key_lbl, ""))
        m = re.match(r"^(\d{2})/(\d{2})/(\d{4})\s+", raw)
        if m:
            iso_d = f"{m.group(3)}-{m.group(1)}-{m.group(2)}"
            cal_row = _V5_LIVE_CALENDAR.get(iso_d)
            if cal_row and str(cal_row.get("close", "16:00")).startswith("13:"):
                sched[key_lbl] = f"{m.group(1)}/{m.group(2)}/{m.group(3)} {target_hm} [HALF-DAY]"
    return sched


# --- T2-3: Retain Full Screener Metrics + Optional Crypto Proxy ---
_ORIG_V4_DISCOVER = discover_active_tickers


def discover_active_tickers(
    client: CurlCacheClient, max_tickers: int = 50, min_stock_px: float = 15.00
) -> List[str]:
    v5_sync_calendar_clock_assets(datetime.now(EST_TZ))
    raw_pool: List[str] = []
    seen: set[str] = set()

    def _add(sym_raw: str) -> None:
        sym = str(sym_raw or "").strip().upper()
        if sym and sym.isalpha() and len(sym) <= 5 and sym not in seen:
            if _V5_OPTIONS_ENABLED and sym not in _V5_OPTIONS_ENABLED:
                return
            seen.add(sym)
            raw_pool.append(sym)

    for by_mode in ("volume", "trades"):
        code, payload = _V5_RL.get_json(
            "data",
            "/v1beta1/screener/stocks/most-actives",
            params={"by": by_mode, "top": 100},
            feature_key="data:screener_actives",
        )
        if code == 200 and isinstance(payload, dict):
            last_upd = str(payload.get("last_updated", ""))
            for item in payload.get("most_actives", []) or []:
                sym = str(item.get("symbol", "")).strip().upper()
                vol_s = _v5_int(item.get("volume"), 0)
                trd_s = _v5_int(item.get("trade_count"), 0)
                avg_sh = round(vol_s / max(trd_s, 1), 1)
                meta = _V5_SCREENER_META.setdefault(sym, {})
                meta.update({
                    "volume": max(vol_s, meta.get("volume", 0)),
                    "trade_count": max(trd_s, meta.get("trade_count", 0)),
                    "avg_shares_per_trade": avg_sh,
                    "last_updated": last_upd,
                    "screener_tag": meta.get("screener_tag", "MOST ACTIVE"),
                })
                _add(sym)

    code_m, m_payload = _V5_RL.get_json(
        "data",
        "/v1beta1/screener/stocks/movers",
        params={"top": 50},
        feature_key="data:screener_movers",
    )
    if code_m == 200 and isinstance(m_payload, dict):
        last_upd = str(m_payload.get("last_updated", ""))
        for bucket_key, tag_lbl in [("gainers", "TOP GAINER"), ("losers", "TOP LOSER")]:
            for item in m_payload.get(bucket_key, []) or []:
                sym = str(item.get("symbol", "")).strip().upper()
                px_q = _v5_float(item.get("price"), 0.0)
                chg = _v5_float(item.get("change"), 0.0)
                pct = _v5_float(item.get("percent_change"), 0.0)
                meta = _V5_SCREENER_META.setdefault(sym, {})
                meta.update({
                    "change": chg,
                    "percent_change": round(pct, 2),
                    "screener_tag": f"{tag_lbl} {pct:+.1f}%",
                    "last_updated": last_upd or meta.get("last_updated", ""),
                })
                if px_q == 0.0 or px_q >= min_stock_px:
                    _add(sym)

    if globals().get("enable_crypto_proxy", True):
        code_cr, cr_payload = _V5_RL.get_json(
            "data",
            "/v1beta1/screener/crypto/movers",
            params={"top": 10},
            feature_key="data:screener_crypto",
        )
        if code_cr == 200 and isinstance(cr_payload, dict):
            g_list = cr_payload.get("gainers", []) or []
            l_list = cr_payload.get("losers", []) or []
            top_g = g_list[0] if g_list else {}
            top_l = l_list[0] if l_list else {}
            _V5_CRYPTO_PROXY.update({
                "top_gainer": f"{top_g.get('symbol', 'N/A')} ({_v5_float(top_g.get('percent_change')):+.1f}%)" if top_g else "N/A",
                "top_loser": f"{top_l.get('symbol', 'N/A')} ({_v5_float(top_l.get('percent_change')):+.1f}%)" if top_l else "N/A",
                "last_updated": str(cr_payload.get("last_updated", "")),
            })

    if not raw_pool:
        return _ORIG_V4_DISCOVER(client, max_tickers=max_tickers, min_stock_px=min_stock_px)

    filtered: List[str] = []
    code_s, snaps = _V5_RL.get_json(
        "data",
        "/v2/stocks/snapshots",
        params={"symbols": ",".join(raw_pool[:150]), "feed": get_active_stock_feed()},
        feature_key="data:stocks_snapshots",
    )
    if code_s == 200 and isinstance(snaps, dict):
        for sym in raw_pool:
            sn = snaps.get(sym) or {}
            px = _v5_float((sn.get("latestTrade") or {}).get("p"), 0.0) or _v5_float((sn.get("dailyBar") or {}).get("c"), 0.0)
            if px >= min_stock_px:
                filtered.append(sym)
                if len(filtered) >= max_tickers:
                    return filtered

    return (filtered or raw_pool)[:max_tickers]


# --- T2-1: Single-Call Batched /v2/stocks/snapshots ---
def v5_prefetch_stock_snapshots(tickers: List[str]) -> None:
    syms = sorted({s.upper() for s in tickers if s})
    if not syms:
        return
    code, payload = _V5_RL.get_json(
        "data",
        "/v2/stocks/snapshots",
        params={"symbols": ",".join(syms), "feed": get_active_stock_feed()},
        feature_key="data:stocks_snapshots",
    )
    if code != 200 or not isinstance(payload, dict):
        return
    for sym, sn in payload.items():
        if not isinstance(sn, dict):
            continue
        db = sn.get("dailyBar") or {}
        pb = sn.get("prevDailyBar") or {}
        lq = sn.get("latestQuote") or {}
        bp, ap = _v5_float(lq.get("bp")), _v5_float(lq.get("ap"))
        bs, asz = _v5_int(lq.get("bs")), _v5_int(lq.get("as"))
        mid_q = (bp + ap) / 2.0 if (bp > 0 and ap >= bp) else max(bp, ap)
        nbbo_sp = round(((ap - bp) / mid_q) * 100.0, 3) if mid_q > 0 else 0.0
        nbbo_imbal = round(bs / max(bs + asz, 1), 2) if (bs + asz) > 0 else 0.50
        p_close = _v5_float(pb.get("c"))
        d_open = _v5_float(db.get("o"))
        gap_pct = round(((d_open - p_close) / p_close) * 100.0, 2) if (p_close > 0 and d_open > 0) else 0.0
        d_n, p_n = _v5_int(db.get("n")), _v5_int(pb.get("n"))
        _V5_STOCK_SNAP[sym.upper()] = {
            "sip_vwap": round(_v5_float(db.get("vw")), 2),
            "daily_vol": _v5_int(db.get("v")),
            "overnight_gap_pct": gap_pct,
            "trade_surge": round(d_n / max(p_n, 1), 2) if d_n > 0 else 1.0,
            "nbbo_spread_pct": nbbo_sp,
            "nbbo_imbal": nbbo_imbal,
        }


# --- T2-2: SIP-Exclusive /v2/stocks/auctions ---
def v5_prefetch_stock_auctions(tickers: List[str], now_est: datetime) -> None:
    syms = sorted({s.upper() for s in tickers if s})
    start_s = (now_est - timedelta(days=5)).strftime("%Y-%m-%d")
    for i in range(0, len(syms), 25):
        chunk = syms[i : i + 25]
        code, payload = _V5_RL.get_json(
            "data",
            "/v2/stocks/auctions",
            params={"symbols": ",".join(chunk), "start": start_s, "limit": 1000},
            feature_key="data:stocks_auctions",
        )
        if code != 200 or not isinstance(payload, dict):
            continue
        auc_map = payload.get("auctions") or {}
        for sym, days_list in auc_map.items():
            if not days_list:
                continue
            latest = days_list[-1]
            o_list = latest.get("o") or []
            c_list = latest.get("c") or []
            open_px = _v5_float(o_list[-1].get("p")) if o_list else 0.0
            open_sz = sum(_v5_int(x.get("s")) for x in o_list)
            moc_px = _v5_float(c_list[-1].get("p")) if c_list else 0.0
            moc_sz = sum(_v5_int(x.get("s")) for x in c_list)
            d_vol = _V5_STOCK_SNAP.get(sym.upper(), {}).get("daily_vol", 0)
            moc_pct = round((moc_sz / max(d_vol, 1)) * 100.0, 1) if (moc_sz > 0 and d_vol > 0) else 0.0
            _V5_STOCK_AUCTIONS[sym.upper()] = {
                "date": str(latest.get("d", "")),
                "open_auc_px": round(open_px, 2),
                "open_auc_size": open_sz,
                "moc_px": round(moc_px, 2),
                "moc_size": moc_sz,
                "moc_vol_pct": moc_pct,
            }


# Anchor after-hours rth_close with official MOC closing auction when available
_ORIG_V4_COMPUTE_LEVELS = compute_intraday_levels


def compute_intraday_levels(sym: str, fallback_spot: float) -> Dict[str, Any]:
    lv = _ORIG_V4_COMPUTE_LEVELS(sym, fallback_spot)
    auc = _V5_STOCK_AUCTIONS.get(sym.upper())
    if auc and auc.get("moc_px", 0.0) > 0:
        ref = float(lv.get("rth_close", 0.0) or fallback_spot or 1.0)
        if abs(auc["moc_px"] - ref) / max(ref, 1.0) <= 0.10:
            lv["rth_close"] = round(float(auc["moc_px"]), 2)
    return lv


# --- T1-1: Batched /v2/options/contracts (True Open Interest, ppind, Deliverables) ---
def v5_prefetch_option_contracts_meta(tickers: List[str], now_est: datetime, min_dte: int) -> None:
    syms = sorted({s.upper() for s in tickers if s})
    if not syms:
        return
    min_exp = (now_est + timedelta(days=max(1, int(min_dte)))).strftime("%Y-%m-%d")
    max_exp = (now_est + timedelta(days=int(globals().get("max_dte") or 450))).strftime("%Y-%m-%d")
    chunks = [syms[i : i + 6] for i in range(0, len(syms), 6)]

    def _fetch_chunk(ch: List[str]) -> None:
        page_token = None
        page_lim = 10000
        for _ in range(60):
            params: Dict[str, Any] = {
                "underlying_symbols": ",".join(ch),
                "status": "active",
                "expiration_date_gte": min_exp,
                "expiration_date_lte": max_exp,
                "limit": page_lim,
            }
            if page_token:
                params["page_token"] = page_token
            code, payload = _V5_RL.get_json("trading", "/v2/options/contracts", params=params, feature_key="trading:opt_contracts")
            if code in {400, 422} and page_lim > 1000:
                page_lim = 1000
                continue
            if code != 200 or not isinstance(payload, dict):
                break
            contracts = payload.get("option_contracts") or []
            for c in contracts:
                occ = str(c.get("symbol", "")).strip().upper()
                if not occ:
                    continue
                _V5_CONTRACT_META[occ] = {
                    "open_interest": _v5_int(c.get("open_interest"), 0),
                    "open_interest_date": str(c.get("open_interest_date") or ""),
                    "ppind": bool(c.get("ppind", False)),
                    "multiplier": _v5_float(c.get("multiplier"), 100.0),
                    "style": str(c.get("style") or "american"),
                    "tradable": bool(c.get("tradable", True)),
                    "deliverables": c.get("deliverables") or [],
                    "close_price": _v5_float(c.get("close_price"), 0.0),
                }
            page_token = payload.get("next_page_token")
            if not page_token:
                break

    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(_fetch_chunk, c) for c in chunks]
        for fut in as_completed(futs):
            try:
                fut.result()
            except Exception:
                continue


# --- T1-2: Server-Side OPRA Option Chain Snapshots, Full Pagination, Quote Depth & Rho ---
_ORIG_V4_LOAD_CHAINS = load_alpaca_option_chains


def _calc_bs_rho(spot: float, strike: float, t_yrs: float, r: float, sigma: float, opt_type: str) -> float:
    if spot <= 0 or strike <= 0 or t_yrs <= 0 or sigma <= 0:
        return 0.0
    sqrt_t = math.sqrt(t_yrs)
    d1 = (math.log(spot / strike) + (r + 0.5 * sigma * sigma) * t_yrs) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    if opt_type == "CALL":
        return round((strike * t_yrs * math.exp(-r * t_yrs) * norm_cdf(d2)) / 100.0, 4)
    return round((-strike * t_yrs * math.exp(-r * t_yrs) * norm_cdf(-d2)) / 100.0, 4)


def load_alpaca_option_chains(
    sym: str, now_est: datetime, max_expirations: int = 6, min_dte: int = 1, spot: float = 0.0
) -> List[Tuple[str, pd.DataFrame, pd.DataFrame]]:
    """T1-2 + T1-1: Server-side OPRA chain snapshots with full pagination, merged OCC Open Interest, ppind, bs/as depth, and Rho."""
    safe_min_dte = max(1, int(min_dte))
    min_exp = (now_est + timedelta(days=safe_min_dte)).strftime("%Y-%m-%d")
    min_strike = round(spot * 0.80, 2) if spot > 0 else 0.0
    max_strike = round(spot * 1.20, 2) if spot > 0 else float("inf")

    feed_try = _V5_RL._active_opt_feed
    all_snaps: Dict[str, Any] = {}
    chain_ok = True
    page_token = None

    for _ in range(20):
        params: Dict[str, Any] = {
            "feed": feed_try,
            "expiration_date_gte": min_exp,
            "limit": 1000,
        }
        if globals().get("max_dte", None) is not None:
            params["expiration_date_lte"] = (now_est + timedelta(days=int(globals()["max_dte"]))).strftime("%Y-%m-%d")
        if spot > 0:
            params["strike_price_gte"] = f"{min_strike:.2f}"
            params["strike_price_lte"] = f"{max_strike:.2f}"
        if page_token:
            params["page_token"] = page_token

        code, payload = _V5_RL.get_json("data", f"/v1beta1/options/snapshots/{sym.upper()}", params=params)
        if code == 403 and feed_try == "opra":
            print("[OPRA FALLBACK] OPRA returned 403 (check OPRA agreement in Alpaca dashboard); switching to `indicative`.")
            _V5_RL._active_opt_feed = "indicative"
            feed_try = "indicative"
            params["feed"] = feed_try
            code, payload = _V5_RL.get_json("data", f"/v1beta1/options/snapshots/{sym.upper()}", params=params)
        if code != 200 or not isinstance(payload, dict):
            chain_ok = False
            break
        batch = payload.get("snapshots") or {}
        if isinstance(batch, dict):
            all_snaps.update(batch)
        page_token = payload.get("next_page_token")
        if not page_token:
            break

    if not all_snaps and chain_ok:
        return []  # nothing listed in the DTE window
    if not all_snaps:
        return _ORIG_V4_LOAD_CHAINS(sym, now_est=now_est, max_expirations=max_expirations, min_dte=min_dte, spot=spot)

    by_exp: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    now_utc_ts = now_est.timestamp()

    for occ_raw, snap in all_snaps.items():
        occ_sym = str(occ_raw).strip().upper()
        m = re.match(r"^[A-Z]+(\d{6})([CP])(\d{8})$", occ_sym)
        if not m:
            continue
        yymmdd, cp_flag, strike_raw = m.groups()
        exp_dt = datetime.strptime("20" + yymmdd, "%Y%m%d").replace(tzinfo=EST_TZ)
        dte = (exp_dt.date() - now_est.date()).days
        if dte < safe_min_dte:
            continue

        strike_px = float(strike_raw) / 1000.0
        if not (min_strike <= strike_px <= max_strike):
            continue

        c_meta = _V5_CONTRACT_META.get(occ_sym, {})
        if c_meta:
            if not c_meta.get("tradable", True):
                continue
            if abs(_v5_float(c_meta.get("multiplier"), 100.0) - 100.0) > 1e-6:
                continue
            deliv = c_meta.get("deliverables") or []
            if isinstance(deliv, list) and len(deliv) > 1:
                continue

        q = snap.get("latestQuote") or {}
        t = snap.get("latestTrade") or {}
        g = snap.get("greeks") or {}

        q_age_sec = -1
        q_t_str = str(q.get("t") or "")
        if q_t_str:
            try:
                q_age_sec = max(0, int(now_utc_ts - datetime.fromisoformat(q_t_str[:19] + "+00:00").timestamp()))
            except ValueError:
                q_age_sec = -1

        oi_val = _v5_int(c_meta.get("open_interest"), 0) if c_meta else _v5_int(snap.get("openInterest"), 0)
        iv_val = _v5_float(snap.get("impliedVolatility"), 0.0)
        rho_raw = g.get("rho")
        rho_val = round(_v5_float(rho_raw), 4) if rho_raw is not None else _calc_bs_rho(
            spot, strike_px, compute_trading_time_years(now_est, exp_dt), 0.042, iv_val if (0.05 < iv_val < 3.0) else 0.40, "CALL" if cp_flag == "C" else "PUT"
        )

        is_rth_now = (now_est.weekday() < 5) and (570 <= (now_est.hour * 60 + now_est.minute) < 960)
        stale_q = bool(is_rth_now and q_age_sec > 600 and not os.environ.get("OPTIONS_SESSION_TAG", "").strip())
        if stale_q:
            continue  # V6: never price a ticket from a 10+ minute old quote
        _V5_CHAIN_EXTRAS[occ_sym] = {
            "bid_size": _v5_int(q.get("bs"), 0),
            "ask_size": _v5_int(q.get("as"), 0),
            "quote_age_sec": q_age_sec,
            "stale_quote": stale_q,
            "ppind": bool(c_meta.get("ppind", False)),
            "rho": rho_val,
            "open_interest": oi_val,
        }

        rec = {
            "contractSymbol": occ_sym,
            "strike": strike_px,
            "bid": _v5_float(q.get("bp"), 0.0),
            "ask": _v5_float(q.get("ap"), 0.0),
            "lastPrice": _v5_float(t.get("p"), 0.0),
            "volume": _v5_int((snap.get("dailyBar") or {}).get("v"), 0),  # V6: was last-trade SIZE, not volume
            "openInterest": oi_val,
            "impliedVolatility": iv_val,
            "delta": g.get("delta"),
            "gamma": g.get("gamma"),
            "theta": g.get("theta"),
            "vega": g.get("vega"),
        }
        exp_str = exp_dt.strftime("%Y-%m-%d")
        bucket = by_exp.setdefault(exp_str, {"calls": [], "puts": []})
        if cp_flag == "C":
            bucket["calls"].append(rec)
        else:
            bucket["puts"].append(rec)

    sorted_exps = sorted(by_exp.keys())[:max_expirations]
    return [
        (exp_s, pd.DataFrame(by_exp[exp_s]["calls"]), pd.DataFrame(by_exp[exp_s]["puts"]))
        for exp_s in sorted_exps
    ]


# --- T1-3: Batched /v1beta1/options/bars (True Daily Volume, Vol/OI, Option VWAP) ---
def v5_fetch_option_bars_map(occ_symbols: List[str], now_est: datetime) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    syms = sorted({s.upper() for s in occ_symbols if s})
    start_s = (now_est - timedelta(days=7)).strftime("%Y-%m-%d")
    for i in range(0, len(syms), 100):
        chunk = syms[i : i + 100]
        code, payload = _V5_RL.get_json(
            "data",
            "/v1beta1/options/bars",
            params={"symbols": ",".join(chunk), "timeframe": "1Day", "start": start_s, "limit": 1000},
            feature_key="data:opt_bars",
        )
        if code != 200 or not isinstance(payload, dict):
            continue
        bars_map = payload.get("bars") or {}
        for occ, b_list in bars_map.items():
            if not b_list:
                continue
            last_b = b_list[-1]
            out[occ.upper()] = {
                "true_daily_vol": _v5_int(last_b.get("v"), 0),
                "opt_vwap": round(_v5_float(last_b.get("vw"), 0.0), 2),
                "opt_trade_count": _v5_int(last_b.get("n"), 0),
            }
    return out


# --- T2-4: OPRA Meta Maps & Batched /v1beta1/options/trades (UOA Dollar Flow + Sweep Classifier) ---
def v5_load_opra_meta(now_est: datetime) -> None:
    global _V5_OPRA_COND_MAP, _V5_OPRA_EXCH_MAP
    cached = _v5_load_daily_cache("v5_opra_meta", now_est)
    if isinstance(cached, dict) and cached.get("cond"):
        _V5_OPRA_COND_MAP = cached.get("cond", {})
        _V5_OPRA_EXCH_MAP = cached.get("exch", {})
        return
    c1, cond = _V5_RL.get_json("data", "/v1beta1/options/meta/conditions/trade", feature_key="data:opt_meta")
    c2, exch = _V5_RL.get_json("data", "/v1beta1/options/meta/exchanges", feature_key="data:opt_meta")
    if c1 == 200 and isinstance(cond, dict):
        _V5_OPRA_COND_MAP = {str(k): str(v) for k, v in cond.items()}
    if c2 == 200 and isinstance(exch, dict):
        _V5_OPRA_EXCH_MAP = {str(k): str(v) for k, v in exch.items()}
    if _V5_OPRA_COND_MAP or _V5_OPRA_EXCH_MAP:
        _v5_save_daily_cache("v5_opra_meta", now_est, {"cond": _V5_OPRA_COND_MAP, "exch": _V5_OPRA_EXCH_MAP})


def v5_fetch_uoa_trades_map(occ_symbols: List[str], now_est: datetime) -> Dict[str, Dict[str, Any]]:
    v5_load_opra_meta(now_est)
    out: Dict[str, Dict[str, Any]] = {}
    syms = sorted({s.upper() for s in occ_symbols if s})
    start_s = (now_est - timedelta(days=5)).strftime("%Y-%m-%d")
    for i in range(0, len(syms), 100):
        chunk = syms[i : i + 100]
        code, payload = _V5_RL.get_json(
            "data",
            "/v1beta1/options/trades",
            params={"symbols": ",".join(chunk), "start": start_s, "limit": 1000, "sort": "desc"},
            feature_key="data:opt_trades",
        )
        if code != 200 or not isinstance(payload, dict):
            continue
        t_map = payload.get("trades") or {}
        for occ, tr_list in t_map.items():
            notional = 0.0
            sweep_cnt = 0
            spread_cnt = 0
            for tr in tr_list or []:
                px = _v5_float(tr.get("p"), 0.0)
                sz = _v5_int(tr.get("s"), 0)
                val_usd = px * sz * 100.0
                c_raw = tr.get("c")
                codes = c_raw if isinstance(c_raw, list) else ([str(c_raw)] if c_raw else [])
                desc = " ".join(_V5_OPRA_COND_MAP.get(str(cd), "").lower() for cd in codes)
                is_spread = any(w in desc for w in ("spread", "straddle", "combo", "multi-leg", "multileg"))
                if is_spread:
                    spread_cnt += 1
                    continue
                notional += val_usd
                is_sweep = ("intermarket" in desc or "sweep" in desc or "iso" in desc) and (sz >= 25 or val_usd >= 25000.0)
                if is_sweep or val_usd >= 50000.0:
                    sweep_cnt += 1
            badge = "[UOA SWEEP]" if sweep_cnt > 0 else ("[UOA BLOCK]" if notional >= 100000.0 else "")
            out[occ.upper()] = {
                "uoa_notional_usd": round(notional, 2),
                "uoa_sweep_count": sweep_cnt,
                "uoa_spread_filtered": spread_cnt,
                "uoa_badge": badge,
            }
    return out


# --- V3-1..5: Stock v3 Global Pre-Market / Overnight Overlay w/ 403 Auto-Gate ---
_V3_BASKETS = {
    "euroctp": ["BMW:XETR", "SAP:XETR", "ASML:XAMS"],
    "xetr": ["BMW:XETR", "SAP:XETR", "IFX:XETR"],
    "xhkg": ["9988:XHKG", "700:XHKG", "981:XHKG"],
    "xlon": ["VOD:XLON", "SHEL:XLON", "BP:XLON"],
    "delayed_xlon": ["VOD:XLON", "SHEL:XLON", "BP:XLON"],
    "xsau": ["2222:XSAU"],
}
_V3_SEMI_SYMS = {"NVDA", "SOXL", "SOXX", "AVGO", "AMD", "MU", "INTC", "TSM", "SMH", "DRAM", "SNDK"}


def v5_fetch_stock_v3_global_pulse() -> Dict[str, Any]:
    global _V5_GLOBAL_V3_PULSE
    if not globals().get("enable_stock_v3", True):
        _V5_GLOBAL_V3_PULSE = {"status": "Disabled", "feeds": {}, "semi_bias": "N/A", "summary": "Stock v3 disabled"}
        return _V5_GLOBAL_V3_PULSE

    feeds_out: Dict[str, Dict[str, Any]] = {}
    feed_codes: Dict[str, int] = {}
    semi_rets: List[float] = []
    any_200 = False

    feed_order = ["euroctp", "xetr", "xhkg", "xlon", "delayed_xlon", "xsau"]
    for feed in feed_order:
        if feed == "delayed_xlon" and "xlon" in feeds_out:
            continue
        syms = _V3_BASKETS[feed]
        code, payload = _V5_RL.get_json(
            "data",
            f"/v3/stocks/{feed}/snapshots",
            params={"symbols": ",".join(syms)},
            feature_key=f"v3:{feed}",
            timeout=8,
        )
        feed_codes[feed] = code
        if code != 200 or not isinstance(payload, dict):
            continue
        any_200 = True
        snaps = payload.get("snapshots") if isinstance(payload.get("snapshots"), dict) else payload
        feed_rets: List[float] = []
        sint_cnt = 0
        imbal_list: List[float] = []
        for sym_mic, sn in (snaps or {}).items():
            if not isinstance(sn, dict):
                continue
            db = sn.get("daily_bar") or {}
            pb = sn.get("prev_daily_bar") or {}
            lq = sn.get("latest_quote") or {}
            lt = sn.get("latest_trade") or {}
            c_px = _v5_float(db.get("c")) or _v5_float(lt.get("p"))
            p_px = _v5_float(pb.get("c"))
            if c_px > 0 and p_px > 0:
                ret_pct = ((c_px - p_px) / p_px) * 100.0
                feed_rets.append(ret_pct)
                if any(k in sym_mic.upper() for k in ("ASML", "STMPA", "IFX", "981", "0981")):
                    semi_rets.append(ret_pct)
            if str(lt.get("m", "")).upper() == "SINT":
                sint_cnt += 1
            bs, asz = _v5_int(lq.get("bs")), _v5_int(lq.get("as"))
            if (bs + asz) > 0:
                imbal_list.append(bs / (bs + asz))
        if feed_rets:
            avg_r = round(float(np.mean(feed_rets)), 2)
            feeds_out[feed] = {
                "avg_ret_pct": avg_r,
                "bias": "BULL" if avg_r >= 0.25 else ("BEAR" if avg_r <= -0.25 else "FLAT"),
                "sint_prints": sint_cnt,
                "avg_imbal": round(float(np.mean(imbal_list)), 2) if imbal_list else 0.50,
            }

    if not any_200:
        code_str = ", ".join(f"{k}:{v}" for k, v in feed_codes.items())
        if feed_codes and all(v == 401 for v in feed_codes.values()):
            lbl = f"Auth Error 401 ({code_str})"
        elif feed_codes and all(v == 403 for v in feed_codes.values()):
            lbl = f"Not Subscribed 403 ({code_str})"
        else:
            lbl = f"Unavailable ({code_str})"
        _V5_GLOBAL_V3_PULSE = {
            "status": lbl,
            "feeds": {},
            "semi_bias": "N/A",
            "summary": f"Global Stock v3: {lbl}",
        }
    else:
        semi_avg = round(float(np.mean(semi_rets)), 2) if semi_rets else 0.0
        semi_bias = f"{'BULL' if semi_avg >= 0.25 else ('BEAR' if semi_avg <= -0.25 else 'FLAT')} ({semi_avg:+.2f}%)" if semi_rets else "N/A"
        parts = [f"{fd.upper()}: {v['avg_ret_pct']:+.2f}% ({v['bias']})" for fd, v in feeds_out.items()]
        _V5_GLOBAL_V3_PULSE = {
            "status": f"Active ({len(feeds_out)} feeds)",
            "feeds": feeds_out,
            "semi_bias": semi_bias,
            "summary": " | ".join(parts) if parts else "Active (No live quotes)",
        }
    return _V5_GLOBAL_V3_PULSE


# --- Additive Section 1 PDF Telemetry Strip ---
def _append_v5_section1_blocks(story: List[Any], sec_st: Any, cell_st: Any, body_st: Any) -> None:
    h = _V5_RL.health_snapshot()
    tr_st, dt_st = h["trading"], h["data"]
    opt_feed_lbl = c_green("OPRA (Live)") if h["opt_feed"] == "opra" else c_amber(f"{h['opt_feed'].upper()} (Fallback)")
    clk_open = _V5_CLOCK_INFO.get("is_open")
    clk_lbl = c_green("OPEN") if clk_open else (c_amber("CLOSED") if clk_open is False else "N/A")
    cal_cnt = len(_V5_LIVE_CALENDAR)
    cr_txt = f"Top: {_V5_CRYPTO_PROXY.get('top_gainer', 'N/A')} | Lag: {_V5_CRYPTO_PROXY.get('top_loser', 'N/A')}" if _V5_CRYPTO_PROXY else "Off"
    v3_txt = _V5_GLOBAL_V3_PULSE.get("summary", "Not Subscribed")

    t1_v5 = Table(
        [
            ["API Quota Health (200 OK)", "Option Feed & Clock", "Calendar & Optionable Gate", "Crypto Risk Proxy (T2-3)", "Global Stock v3 Pulse (V3-1..5)"],
            [
                Paragraph(
                    f"<b>Trading:</b> {tr_st['remaining']}/{tr_st['limit']} left ({tr_st['calls']} calls, {tr_st['r429']} 429s)<br/>"
                    f"<b>Data:</b> {dt_st['remaining']}/{dt_st['limit']} left ({dt_st['calls']} calls, {dt_st['r429']} 429s)",
                    cell_st,
                ),
                Paragraph(f"<b>Feed:</b> {opt_feed_lbl}<br/><b>Clock:</b> {clk_lbl}", cell_st),
                Paragraph(f"<b>Live Calendar:</b> {cal_cnt} trading days<br/><b>Optionable Pool:</b> {len(_V5_OPTIONS_ENABLED)} syms", cell_st),
                Paragraph(xml_safe(cr_txt), cell_st),
                Paragraph(colorize_metric_text(v3_txt), cell_st),
            ],
        ],
        colWidths=[2.35 * inch, 1.45 * inch, 1.75 * inch, 1.95 * inch, 2.90 * inch],
    )
    t1_v5.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f766e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 6.6),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cbd5e1")),
        ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#f0fdfa")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(t1_v5)
    story.append(Spacer(1, 0.06 * inch))


# --- Master V5 Wrapper around find_top_roi_contracts (Zero Disruption to Core Ranking) ---
_V5_PREV_FIND_TOP_ROI = find_top_roi_contracts


def find_top_roi_contracts(
    tickers: List[str],
    client: CurlCacheClient,
    sent_df: pd.DataFrame,
    benchmarks: Dict[str, Dict[str, Any]],
    macro_hist: pd.DataFrame,
    qty: int,
    max_contract_cost: float,
    now_est: datetime,
    rt_mode: Dict[str, str],
    filter_side: str = "ALL",
    require_confirmed: bool = False,
    filter_rsi: bool = True,
    min_profit: float = 50.00,
    min_opt_px: float = 0.20,
    min_stock_px: float = 15.00,
    max_expirations: int = 6,
    min_dte: int = 1,
    limit_contracts: int = 60,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, Any]], str]:
    def _snap_then_auctions() -> None:
        v5_prefetch_stock_snapshots(list(tickers) + ["SPY", "QQQ"])
        v5_prefetch_stock_auctions(list(tickers) + ["SPY", "QQQ"], now_est)

    with ThreadPoolExecutor(max_workers=5) as _pp:
        _futs = {
            "calendar": _pp.submit(v5_sync_calendar_clock_assets, now_est) if not _V5_LIVE_CALENDAR else None,
            "snapshots": _pp.submit(_snap_then_auctions),
            "open interest": _pp.submit(v5_prefetch_option_contracts_meta, list(tickers), now_est, min_dte),
            "dividends": _pp.submit(v5_prefetch_corporate_actions_dividends, list(tickers), now_est),
            "stock v3": _pp.submit(v5_fetch_stock_v3_global_pulse),
        }
        for _nm, _f in _futs.items():
            try:
                if _f is not None:
                    _f.result()
            except Exception as _e:
                print(f"[PREFETCH WARN] {_nm}: {type(_e).__name__}: {_e}")

    ranked_df, model_summary_map, filter_note = _V5_PREV_FIND_TOP_ROI(
        tickers=tickers,
        client=client,
        sent_df=sent_df,
        benchmarks=benchmarks,
        macro_hist=macro_hist,
        qty=qty,
        max_contract_cost=max_contract_cost,
        now_est=now_est,
        rt_mode=rt_mode,
        filter_side=filter_side,
        require_confirmed=require_confirmed,
        filter_rsi=filter_rsi,
        min_profit=min_profit,
        min_opt_px=min_opt_px,
        min_stock_px=min_stock_px,
        max_expirations=max_expirations,
        min_dte=min_dte,
        limit_contracts=limit_contracts,
    )

    if ranked_df is None or ranked_df.empty:
        return ranked_df, model_summary_map, filter_note

    occ_list = [str(x).upper() for x in ranked_df["contract_symbol"].tolist() if str(x).strip()]
    bars_map = v5_fetch_option_bars_map(occ_list, now_est)
    uoa_map = v5_fetch_uoa_trades_map(occ_list, now_est)

    new_cols: Dict[str, List[Any]] = {
        "true_daily_vol": [], "vol_oi_ratio": [], "opt_vwap": [], "opt_vwap_status": [],
        "bid_size": [], "ask_size": [], "quote_age_sec": [], "ppind": [], "rho": [],
        "ex_div_flag": [], "sip_vwap": [], "stock_nbbo_imbal": [], "moc_vol_pct": [],
        "uoa_notional_usd": [], "uoa_badge": [], "screener_tag": [], "screener_pct_chg": [],
        "global_v3_pulse": [], "vco_confirmed": [], "vco_badge": [],
    }

    upd_extra_guard: List[str] = []
    upd_greeks_vader: List[str] = []
    upd_vol_col: List[int] = []

    for _, row in ranked_df.iterrows():
        occ = str(row["contract_symbol"]).upper()
        sym = str(row["ticker"]).upper()
        side = str(row["type"]).upper()
        mid_px = _v5_float(row.get("mid"), 0.0)
        oi_val = max(0, _v5_int(row.get("open_interest"), 0))
        exp_dt = datetime.strptime(str(row["expiration"]), "%Y-%m-%d").replace(tzinfo=EST_TZ)

        ex_info = _V5_CHAIN_EXTRAS.get(occ, {})
        b_info = bars_map.get(occ, {})
        u_info = uoa_map.get(occ, {})
        st_sn = _V5_STOCK_SNAP.get(sym, {})
        st_au = _V5_STOCK_AUCTIONS.get(sym, {})
        sc_mt = _V5_SCREENER_META.get(sym, {})

        t_vol = b_info.get("true_daily_vol", _v5_int(row.get("volume"), 0))
        vol_oi = round(t_vol / max(oi_val, 1), 2) if (t_vol > 0 and oi_val > 0) else 0.0
        o_vwap = b_info.get("opt_vwap", 0.0)
        if o_vwap > 0 and mid_px > 0:
            if mid_px <= o_vwap * 0.98:
                o_vwap_st = f"Cheap (${o_vwap:.2f})"
            elif mid_px >= o_vwap * 1.05:
                o_vwap_st = f"Stretched (${o_vwap:.2f})"
            else:
                o_vwap_st = f"Fair (${o_vwap:.2f})"
        else:
            o_vwap_st = "N/A"

        bsz = _v5_int(ex_info.get("bid_size"), 0)
        asz = _v5_int(ex_info.get("ask_size"), 0)
        q_age = _v5_int(ex_info.get("quote_age_sec"), -1)
        is_penny = bool(ex_info.get("ppind", False))
        rho_v = _v5_float(ex_info.get("rho"), 0.0)

        ex_div_dt = _V5_DIV_EX_DATES.get(sym)
        if side == "CALL" and ex_div_dt is not None and (now_est.date() <= ex_div_dt.date() <= exp_dt.date()):
            ex_div_lbl = f"[Ex-Div Risk: {ex_div_dt.strftime('%b %d')}]"
        else:
            ex_div_lbl = "No Ex-Div"

        sip_vw = _v5_float(st_sn.get("sip_vwap"), 0.0)
        nbbo_im = _v5_float(st_sn.get("nbbo_imbal"), 0.50)
        moc_pct = _v5_float(st_au.get("moc_vol_pct"), 0.0)
        uoa_usd = _v5_float(u_info.get("uoa_notional_usd"), 0.0)
        uoa_b = str(u_info.get("uoa_badge") or "")
        sc_tag = str(sc_mt.get("screener_tag") or "")
        sc_pct = _v5_float(sc_mt.get("percent_change"), 0.0)
        v3_badge = f"GlobalSemi: {_V5_GLOBAL_V3_PULSE['semi_bias']}" if (sym in _V3_SEMI_SYMS and _V5_GLOBAL_V3_PULSE.get("semi_bias") != "N/A") else ""

        new_cols["true_daily_vol"].append(t_vol)
        new_cols["vol_oi_ratio"].append(vol_oi)
        new_cols["opt_vwap"].append(o_vwap)
        new_cols["opt_vwap_status"].append(o_vwap_st)
        new_cols["bid_size"].append(bsz)
        new_cols["ask_size"].append(asz)
        new_cols["quote_age_sec"].append(q_age)
        new_cols["ppind"].append(is_penny)
        new_cols["rho"].append(rho_v)
        new_cols["ex_div_flag"].append(ex_div_lbl)
        new_cols["sip_vwap"].append(sip_vw)
        new_cols["stock_nbbo_imbal"].append(nbbo_im)
        new_cols["moc_vol_pct"].append(moc_pct)
        new_cols["uoa_notional_usd"].append(uoa_usd)
        new_cols["uoa_badge"].append(uoa_b)
        new_cols["screener_tag"].append(sc_tag)
        new_cols["screener_pct_chg"].append(sc_pct)
        vco_ok = bool(vol_oi >= 1.0 and bsz >= 10 and asz >= 10 and is_penny)
        vco_b = "[VCO CONFIRMED]" if vco_ok else "[VCO STANDARD]"
        new_cols["global_v3_pulse"].append(v3_badge)
        new_cols["vco_confirmed"].append(vco_ok)
        new_cols["vco_badge"].append(vco_b)
        upd_vol_col.append(t_vol)

        eg_base = str(row.get("extra_guard", ""))
        has_pc_oi_in_base = "P/C OI:" in eg_base
        if _v5_float(row.get("pc_oi_ratio"), 0.0) <= 0.0 and "P/C OI:0.00" in eg_base:
            eg_base = eg_base.replace("P/C OI:0.00", "P/C OI:N/A (No OI)", 1)
        eg_parts = [eg_base]
        pc_oi_val = _v5_float(row.get("pc_oi_ratio"), 0.0)
        pc_oi_prefix = "" if has_pc_oi_in_base else (f"P/C OI:{pc_oi_val:.2f} | " if pc_oi_val > 0 else "P/C OI:N/A (No Chain OI) | ")
        eg_parts.append(f"{pc_oi_prefix}Vol:{t_vol}/OI:{oi_val} (Vol/OI:{vol_oi:.2f}x){' [UNUSUAL VOL/OI]' if vol_oi >= 1.0 else ''} {vco_b}")
        if o_vwap_st != "N/A":
            eg_parts.append(f"OptVWAP: {o_vwap_st}")
        if bsz > 0 or asz > 0:
            eg_parts.append(f"Depth:{bsz}x{asz}")
        if is_penny:
            eg_parts.append("[PENNY TICK]")
        if ex_div_lbl.startswith("[Ex-Div"):
            eg_parts.append(ex_div_lbl)
        if sc_tag and ("GAINER" in sc_tag or "LOSER" in sc_tag):
            eg_parts.append(f"[{sc_tag}]")
        if moc_pct >= 15.0:
            eg_parts.append(f"[HEAVY MOC {moc_pct:.0f}%]")
        if uoa_usd > 0:
            uoa_fmt = f"${uoa_usd/1000.0:.1f}K" if uoa_usd < 1_000_000 else f"${uoa_usd/1_000_000.0:.2f}M"
            eg_parts.append(f"UOA:{uoa_fmt} {uoa_b}".strip())
        if v3_badge:
            eg_parts.append(v3_badge)
        upd_extra_guard.append(" | ".join(eg_parts))

        gv_base = str(row.get("greeks_vader", ""))
        gv_add = f"Rho:{rho_v:+.3f}" + (" [PENNY TICK]" if is_penny else "") + (f" {uoa_b}" if uoa_b else "")
        upd_greeks_vader.append(f"{gv_base} | {gv_add}")

    ranked_df = ranked_df.copy()
    ranked_df["volume"] = upd_vol_col
    ranked_df["extra_guard"] = upd_extra_guard
    ranked_df["greeks_vader"] = upd_greeks_vader
    for col_k, col_vals in new_cols.items():
        ranked_df[col_k] = col_vals

    # Step 4: Prefer OptVWAP Cheap/Fair over Stretched when available
    if "opt_vwap_status" in ranked_df.columns:
        _not_stretched = ranked_df[~ranked_df["opt_vwap_status"].astype(str).str.startswith("Stretched")].copy()
        if not _not_stretched.empty:
            _cut = len(ranked_df) - len(_not_stretched)
            ranked_df = _not_stretched.reset_index(drop=True)
            ranked_df["rank"] = ranked_df.index + 1
            if _cut:
                _tags = ranked_df["spread_tier_tag"]
                filter_note = re.sub(r"\d+ Tight-Spread \+ \d+ WIDE SPREAD Backfill", f"{int((_tags == 'TIGHT SPREAD').sum())} Tight-Spread + {int((_tags == 'WIDE SPREAD').sum())} WIDE SPREAD Backfill ({_cut} dropped: price stretched above option VWAP)", filter_note)

    h_snap = _V5_RL.health_snapshot()
    v5_note = (
        f" | V5 OPRA={h_snap['opt_feed'].upper()} "
        f"(Data {h_snap['data']['calls']} calls / Trading {h_snap['trading']['calls']} calls, 0-429 Guard)"
    )
    return ranked_df, model_summary_map, filter_note + v5_note


# ==============================================================================
# FAST-LIVE V5 ACCELERATION LAYER (15-25s LIVE ENTRY RE-SCANNER)
# ==============================================================================
def _fl_load_premarket_cache(now_est: datetime, date_override: str = "") -> Tuple[Optional[Dict[str, Any]], Optional[Path]]:
    """Loads the freshest matching session-interval pickle (premarket, after_orb_buy_to_open, intraday_*) without mutating history."""
    cache_dir = Path("cache")
    override_s = str(date_override or "").strip()
    if override_s:
        direct = Path(override_s)
        if direct.exists() and direct.suffix == ".pkl":
            with open(direct, "rb") as fh:
                return pickle.load(fh), direct
        cand_exact = cache_dir / f"premarket_{override_s}.pkl"
        if cand_exact.exists():
            with open(cand_exact, "rb") as fh:
                return pickle.load(fh), cand_exact
        interval_matches = sorted(
            cache_dir.glob(f"*_{override_s}_*.pkl"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if interval_matches:
            with open(interval_matches[0], "rb") as fh:
                return pickle.load(fh), interval_matches[0]

    day_s = now_est.strftime("%Y%m%d")
    rt_mode = detect_runtime_mode(now_est)
    cur_interval = _resolve_session_interval_label(now_est, rt_mode)

    # Priority order for adapting to the current trading interval
    priority_prefixes = {
        "premarket": ["premarket", "premarket_gth", "after_hours"],
        "premarket_gth": ["premarket_gth", "premarket", "after_hours"],
        "buy_at_open": ["after_orb_buy_to_open", "buy_at_open", "premarket_gth", "premarket"],
        "after_orb_buy_to_open": ["after_orb_buy_to_open", "buy_at_open", "premarket"],
        "intraday_morning": ["intraday_morning", "after_orb_buy_to_open", "intraday", "premarket"],
        "intraday_midday": ["intraday_midday", "intraday_morning", "after_orb_buy_to_open", "intraday", "premarket"],
        "intraday_power_hour": ["intraday_power_hour", "intraday_midday", "intraday_morning", "intraday", "premarket"],
        "intraday": ["intraday", "intraday_midday", "intraday_morning", "after_orb_buy_to_open", "premarket"],
        "curb_session": ["curb_session", "intraday_power_hour", "intraday", "after_orb_buy_to_open"],
        "after_hours": ["after_hours", "intraday_power_hour", "intraday", "after_orb_buy_to_open", "premarket"],
    }.get(cur_interval, ["intraday", "after_orb_buy_to_open", "premarket"])

    for pref in priority_prefixes:
        today_matches = sorted(
            cache_dir.glob(f"{pref}_{day_s}_*.pkl"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not today_matches and os.environ.get("OPTIONS_SESSION_TAG", "").strip():
            fallback_matches = sorted(
                cache_dir.glob(f"{pref}_*.pkl"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if fallback_matches:
                with open(fallback_matches[0], "rb") as fh:
                    return pickle.load(fh), fallback_matches[0]
        if today_matches:
            with open(today_matches[0], "rb") as fh:
                return pickle.load(fh), today_matches[0]

    legacy_today = cache_dir / f"premarket_{day_s}.pkl"
    if legacy_today.exists():
        with open(legacy_today, "rb") as fh:
            return pickle.load(fh), legacy_today

    all_interval_pkls = sorted(
        [p for p in cache_dir.glob("*.pkl") if not p.name.startswith("ml_")],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if all_interval_pkls:
        with open(all_interval_pkls[0], "rb") as fh:
            return pickle.load(fh), all_interval_pkls[0]
    return None, None

def _fl_prefetch_short_daily_bars_batched(tickers: List[str], now_est: datetime, lookback_days: int = 95) -> Dict[str, pd.DataFrame]:
    """Fetches ~65 trading days of daily OHLCV for all tickers in 1-2 batched SIP calls (<0.5s) for SMA50, VolCV & YZ Vol."""
    out: Dict[str, pd.DataFrame] = {}
    syms = sorted({s.upper() for s in tickers if s})
    if not syms:
        return out
    start_s = (now_est - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    for i in range(0, len(syms), 25):
        chunk = syms[i : i + 25]
        page_token = None
        bars_acc: Dict[str, List[Dict[str, Any]]] = {}
        for _ in range(5):
            params: Dict[str, Any] = {
                "symbols": ",".join(chunk),
                "timeframe": "1Day",
                "start": start_s,
                "limit": 10000,
                "feed": "sip",
                "adjustment": "all",
            }
            if page_token:
                params["page_token"] = page_token
            code, payload = _V5_RL.get_json("data", "/v2/stocks/bars", params=params, feature_key="data:fast_daily_bars")
            if code != 200 or not isinstance(payload, dict):
                break
            b_map = payload.get("bars") or {}
            for s_k, rows in b_map.items():
                bars_acc.setdefault(s_k.upper(), []).extend(rows or [])
            page_token = payload.get("next_page_token")
            if not page_token:
                break
        for s_k, rows in bars_acc.items():
            if not rows:
                continue
            df_b = pd.DataFrame(rows)
            if "t" in df_b.columns:
                df_b["t"] = pd.to_datetime(df_b["t"], utc=True, errors="coerce")
                df_b = df_b.dropna(subset=["t"]).set_index("t").sort_index()
            df_b = df_b.rename(columns={"o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"})
            keep = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df_b.columns]
            if len(keep) == 5:
                df_clean = df_b[keep].dropna(subset=["Close"]).copy()
                df_clean.attrs["sym"] = s_k
                out[s_k] = df_clean
    return out


_FIVE_MIN_CACHE: Dict[str, pd.DataFrame] = {}
_ORIG_FETCH_5M = fetch_alpaca_5m_bars


def prefetch_5m_bars(tickers: List[str], now_est: datetime, days_back: int = 6) -> None:
    """V6: 5-minute SIP bars for all tickers in a few parallel multi-symbol calls."""
    syms = sorted({t.upper() for t in tickers if t})
    start_s = (datetime.now(EST_TZ) - timedelta(days=days_back)).isoformat()

    def _one(chunk: List[str]) -> None:
        acc: Dict[str, List[Dict[str, Any]]] = {}
        tok = None
        while True:
            params: Dict[str, Any] = {"symbols": ",".join(chunk), "timeframe": f"{int(bar_minutes)}Min", "start": start_s, "limit": 10000, "feed": "sip", "adjustment": "split"}
            if tok:
                params["page_token"] = tok
            code, payload = _V5_RL.get_json("data", "/v2/stocks/bars", params=params)
            if code != 200 or not isinstance(payload, dict):
                return  # incomplete data is never cached; the per-ticker fetch takes over
            for k, rows in (payload.get("bars") or {}).items():
                acc.setdefault(k.upper(), []).extend(rows or [])
            tok = payload.get("next_page_token")
            if not tok:
                break
        for k, rows in acc.items():
            df = pd.DataFrame(rows)
            df.index = pd.to_datetime(df["t"], utc=True)
            df = df.rename(columns={"o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume", "vw": "VWAP", "n": "TradeCount"})
            _FIVE_MIN_CACHE[k] = df[[c for c in ["Open", "High", "Low", "Close", "Volume", "VWAP", "TradeCount"] if c in df.columns]].sort_index()

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(_one, [syms[i : i + 8] for i in range(0, len(syms), 8)]))


def fetch_alpaca_5m_bars(symbol: str, days_back: int = 6, limit: int = 5000) -> pd.DataFrame:
    hit = _FIVE_MIN_CACHE.get(symbol.upper())
    return hit if hit is not None else _ORIG_FETCH_5M(symbol, days_back=days_back, limit=limit)


NEUTRAL_ML = {k: {"acc": 50.0, "hc_acc": 50.0, "hc_n": 0, "prec": 50.0, "rec": 50.0, "f1": 50.0, "tp": 0, "fp": 0, "fn": 0, "tn": 0, "n": 0} for k in ("xgb", "gb", "rf", "et", "ada", "mlp", "lr")}
NEUTRAL_ML.update({"ensemble_up_prob": 0.50, "best_acc": 50.0, "best_hc_acc": 50.0, "total_days": 0, "rsi_14": 50.0, "untrained_history": True, "edge_ok": False, "oof_acc": 50.0, "label_method": "none"})


# Wrap static daily V5 metadata fetchers with daily disk cache -> 0 Trading API calls on intraday refreshes!
_ORIG_V5_PREFETCH_CONTRACTS = v5_prefetch_option_contracts_meta
_ORIG_V5_PREFETCH_DIVS = v5_prefetch_corporate_actions_dividends


def v5_prefetch_option_contracts_meta(tickers: List[str], now_est: datetime, min_dte: int) -> None:
    """Reuses today's cached OCC Open Interest & ppind map on disk (0 Trading API calls on repeat intraday runs)."""
    _ck = f"v6_contract_meta_{int(min_dte)}_{globals().get('max_dte')}"
    cached = _v5_load_daily_cache(_ck, now_est)
    cached_syms: set[str] = set()
    if isinstance(cached, dict) and cached.get("contracts"):
        _V5_CONTRACT_META.update(cached["contracts"])
        cached_syms = {str(s).upper() for s in (cached.get("tickers") or [])}
    missing = [s.upper() for s in tickers if s and s.upper() not in cached_syms]
    if missing:
        _ORIG_V5_PREFETCH_CONTRACTS(missing, now_est, min_dte=min_dte)
        got = {re.sub(r"\d{6}[CP]\d{8}$", "", k) for k in _V5_CONTRACT_META}
        all_syms = sorted(cached_syms | (set(missing) & got))  # failed tickers are retried next run
        _v5_save_daily_cache(_ck, now_est, {"tickers": all_syms, "contracts": _V5_CONTRACT_META})


def v5_prefetch_corporate_actions_dividends(tickers: List[str], now_est: datetime) -> None:
    """Reuses today's cached ex-dividend dates on disk (0 extra calls on repeat intraday runs)."""
    cached = _v5_load_daily_cache("v5_div_ex_dates", now_est)
    cached_syms: set[str] = set()
    if isinstance(cached, dict) and cached.get("dates") is not None:
        for k_s, iso_d in (cached.get("dates") or {}).items():
            dt_p = pd.to_datetime(iso_d, errors="coerce")
            if pd.notna(dt_p):
                _V5_DIV_EX_DATES[str(k_s).upper()] = dt_p.to_pydatetime().replace(tzinfo=EST_TZ)
        cached_syms = {str(s).upper() for s in (cached.get("tickers") or [])}
    missing = [s.upper() for s in tickers if s and s.upper() not in cached_syms]
    if missing:
        _ORIG_V5_PREFETCH_DIVS(missing, now_est)
        ser_dates = {k: v.strftime("%Y-%m-%d") for k, v in _V5_DIV_EX_DATES.items()}
        all_syms = sorted(cached_syms | set(missing))
        _v5_save_daily_cache("v5_div_ex_dates", now_est, {"tickers": all_syms, "dates": ser_dates})


# ==============================================================================
# GROUP 5: FAST LIVE V5 EXECUTION (__MAIN__ GUARDED, REUSES ML/VADER, LIVE QUOTES)
# ==============================================================================
if __name__ == "__main__":
    _fl_t0 = time.time()
    clean_ticker = str(ticker or "").strip().upper()
    clean_qty = max(1, int(num_contracts))
    clean_budget = max(1.0, float(budget_cap))
    clean_max_tickers = max(1, int(max_tickers))
    clean_max_expirations = max(1, int(max_expirations))
    clean_min_dte = max(1, int(min_dte))
    clean_filter = str(option_filter or "ALL").strip().upper()
    if clean_filter not in {"ALL", "CALL", "PUT"}:
        clean_filter = "ALL"

    now_est = datetime.now(EST_TZ)
    now_est = resolve_now_est(now_est)
    rt_mode = detect_runtime_mode(now_est)
    ts_str = now_est.strftime("%Y%m%d_%I%M%S%p")
    cache_id = f"fast_live_{clean_ticker.lower()}" if clean_ticker else "fast_live_market_top60"
    curl_client = CurlCacheClient(cache_tag=cache_id, cache_dir="cache", ttl_seconds=900)

    # 1. Load Pre-Market Cache (ML scores, 600-item VADER sentiment, earnings dates, macro history)
    _prep_data, _prep_src = _fl_load_premarket_cache(now_est, date_override=str(cache_date_override or ""))
    cached_stats: Dict[str, Dict[str, Any]] = {}
    vader_df = pd.DataFrame()
    feed_diagnostics: Dict[str, str] = {}
    raw_sent_count = 0
    news_at_est = ""
    macro_hist = pd.DataFrame()

    if _prep_data:
        cached_stats = _prep_data.get("stats_by_ticker") or {}
        vader_df = _prep_data.get("vader_df") if isinstance(_prep_data.get("vader_df"), pd.DataFrame) else pd.DataFrame()
        feed_diagnostics = _prep_data.get("feed_diagnostics") or {}
        vader_df = clean_cached_news(vader_df)
        raw_sent_count = int(_prep_data.get("raw_sent_count") or 0)
        news_at_est = str(_prep_data.get("news_at_est") or _prep_data.get("saved_at_est") or "")
        try:
            _age_h = (now_est.replace(tzinfo=None) - datetime.strptime(" ".join(news_at_est.split()[:3]), "%m/%d/%Y %I:%M %p")).total_seconds() / 3600.0
        except ValueError:
            _age_h = 999.0
        if _age_h > 24 and not vader_df.empty:
            print(f"[NEWS] Saved articles are from {news_at_est or 'an unknown time'}: too old, not used. For fresh news run: python scanner_v10.py --news")
            vader_df, raw_sent_count, news_at_est = pd.DataFrame(), 0, ""
        macro_hist = _prep_data.get("macro_hist") if isinstance(_prep_data.get("macro_hist"), pd.DataFrame) else pd.DataFrame()
        cached_tickers = [str(s).strip().upper() for s in (_prep_data.get("scan_tickers") or []) if str(s).strip()]
        _p_saved = _prep_data.get("saved_at_est", "Unknown Time")
        _p_sess = _prep_data.get("session_tag", "PREMARKET")
        _p_orb = bool(_prep_data.get("orb_confirmed", False))
        _orb_note = "POST-ORB" if _p_orb else "PRE-ORB (live prices/ORB/chains refreshed now)"
        print(f"[FAST LIVE V5] Loaded ML + {len(vader_df)} VADER from {_prep_src} (Saved: {_p_saved} | {_p_sess} | {_orb_note}).")
    else:
        cached_tickers = []
        print("[FAST LIVE V5] No premarket_*.pkl cache found; running live fallback discovery & VADER.")

    if clean_ticker:
        scan_tickers = [clean_ticker]
        lead_sym = clean_ticker
        report_title = f"{clean_ticker} — Fast Live V5 Options & VADER Fidelity Report ({SCRIPT_VERSION})"
        pdf_out = f"fast_live_{clean_ticker.lower()}_options_{SCRIPT_VERSION}_{rt_mode['mode_tag'].lower()}_{ts_str}.pdf"
        tickets_csv = f"fast_live_{clean_ticker.lower()}_fidelity_tickets_{SCRIPT_VERSION}_{rt_mode['mode_tag'].lower()}_{ts_str}.csv"
    else:
        # V6: always re-scan the market; the morning ticker list goes stale
        scan_tickers = discover_active_tickers(
            curl_client, max_tickers=clean_max_tickers, min_stock_px=float(min_stock_price)
        ) or cached_tickers[:clean_max_tickers]
        lead_sym = scan_tickers[0] if scan_tickers else "SPY"
        report_title = f"Fast Live V5 Top 60 Options Contracts (All Market Stocks) — Fidelity & Schwab Report ({SCRIPT_VERSION})"
        pdf_out = f"fast_live_options_{SCRIPT_VERSION}_{rt_mode['mode_tag'].lower()}_{ts_str}.pdf"
        tickets_csv = f"fast_live_fidelity_tickets_{SCRIPT_VERSION}_{rt_mode['mode_tag'].lower()}_{ts_str}.csv"

    # Only fetch macro/VADER if cache was missing
    if fit_missing_ml and (macro_hist is None or macro_hist.empty):
        macro_hist = fetch_macro_history()
    if collect_news or "--news" in sys.argv:
        news_at_est = fmt_est(now_est, include_date=True)
        vader_df, feed_diagnostics, raw_sent_count = collect_vader_sentiment_items(
            scan_tickers, client=curl_client, now_est=now_est, target_items=600
        )

    # 2. Live Refresh: Telemetry, SPY/QQQ Benchmarks, and 1-Call Batched Short Daily Bars
    with ThreadPoolExecutor(max_workers=4) as _pp:
        _f5 = _pp.submit(prefetch_5m_bars, list(scan_tickers) + ["SPY", "QQQ"], now_est)
        _fd = _pp.submit(_fl_prefetch_short_daily_bars_batched, scan_tickers, now_est, 95)
        _f5.result()
        _ft = _pp.submit(fetch_extended_hours_telemetry, lead_sym, now_est)
        benchmarks = fetch_benchmark_context()
        telemetry, _fl_short_bars = _ft.result(), _fd.result()

    # 3. Temporarily wire instant cached ML + Earnings + Batched Short Daily Bars into V5 scanner
    _fl_orig_daily_fn = fetch_alpaca_daily_bars
    _fl_orig_ml_fn = score_models_walk_forward
    _fl_orig_earn_fn = fetch_next_earnings_date_nasdaq

    def _fl_today_ml(sym_u: str) -> Optional[Dict[str, Any]]:
        """Model trained on data through the last completed bar, else None."""
        bars = _fl_short_bars.get(sym_u)
        if bars is None or bars.empty:
            return None
        key = ml_cache_key(bars)
        old = (cached_stats.get(sym_u) or {}).get("ml") or {}
        return _ML_MEM_CACHE.get(key) or (old if old.get("fit_key") == key else None)

    def _fl_fast_daily(sym: str, start_date: str = HISTORY_START_DATE) -> pd.DataFrame:
        s_u = str(sym).upper()
        if len(_fl_short_bars.get(s_u, ())) >= 30 and (not fit_missing_ml or _fl_today_ml(s_u)):
            return _fl_short_bars[s_u]
        return _fl_orig_daily_fn(sym, start_date=start_date)

    def _fl_fast_ml(hist: pd.DataFrame, macro_hist: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        s_u = str(getattr(hist, "attrs", {}).get("sym", "")).upper()
        ml = _fl_today_ml(s_u) or (_fl_orig_ml_fn(hist, macro_hist=macro_hist) if fit_missing_ml else NEUTRAL_ML)
        _rsi = compute_rsi(hist["Close"], 14).iloc[-1]  # live RSI, never the pre-market one
        return dict(ml, rsi_14=round(float(_rsi), 1) if pd.notna(_rsi) else 50.0)

    def _fl_fast_earn(sym: str, client: CurlCacheClient, now_est: datetime) -> Optional[datetime]:
        s_u = str(sym).upper()
        if s_u in cached_stats and "next_earn_dt" in cached_stats[s_u]:
            return cached_stats[s_u]["next_earn_dt"]
        return _fl_orig_earn_fn(sym, client, now_est)

    print(load_ml_v7(now_est))
    top60_df = pd.DataFrame()
    stats_by_ticker: Dict[str, Dict[str, Any]] = {}
    filter_note = f"No {clean_filter} option contracts found under ${clean_budget:.2f}."

    try:
        globals()["fetch_alpaca_daily_bars"] = _fl_fast_daily
        globals()["score_models_walk_forward"] = _fl_fast_ml
        globals()["fetch_next_earnings_date_nasdaq"] = _fl_fast_earn

        top60_df, stats_by_ticker, filter_note = find_top_roi_contracts(
            tickers=scan_tickers,
            client=curl_client,
            sent_df=vader_df,
            benchmarks=benchmarks,
            macro_hist=macro_hist,
            qty=clean_qty,
            max_contract_cost=clean_budget,
            now_est=now_est,
            rt_mode=rt_mode,
            filter_side=clean_filter,
            require_confirmed=bool(only_confirmed),
            filter_rsi=bool(avoid_rsi_extremes),
            min_profit=float(min_gross_profit),
            min_opt_px=float(min_contract_price),
            min_stock_px=float(min_stock_price),
            max_expirations=clean_max_expirations,
            min_dte=clean_min_dte,
            limit_contracts=60,
        )
    except ValueError as ve:
        filter_note = str(ve)
    finally:
        globals()["fetch_alpaca_daily_bars"] = _fl_orig_daily_fn
        globals()["score_models_walk_forward"] = _fl_orig_ml_fn
        globals()["fetch_next_earnings_date_nasdaq"] = _fl_orig_earn_fn

    # Refresh Section 1B spot/RSI from live stats_by_ticker so fallback cached_stats never displays pre-market spot:
    merged_summary_map = dict(stats_by_ticker) or dict(cached_stats)

    _fl_elapsed = round(time.time() - _fl_t0, 1)
    filter_note = f"FAST LIVE ({_fl_elapsed}s) | {filter_note}"

    # 4. Export CSV & Build Full 6-Section + 3B + V5 Quota/Pulse ReportLab PDF
    top60_df.to_csv(tickets_csv, index=False)

    if not top60_df.empty:
        print(f"\n=== TOP {len(top60_df)} CONTRACTS ===")
        _tab = top60_df[["rank", "ticker", "type", "strike", "expiration", "entry_est", "exit_est", "ask", "target_px", "stop_px", "gross_win", "win_prob", "breakeven_prob", "ev_usd", "vol_forecast_pct", "implied_vol_pct", "conf_gate"]]
        print(_tab.to_string(index=False))
        if len(top60_df) < 60:
            print(f"\nOnly {len(top60_df)} contracts passed every filter. For more: raise target_move, budget_cap or max_dte, or lower min_gross_profit.")
        _bad = int((top60_df["ev_usd"] <= 0).sum())
        print(f"\n{_bad} of {len(top60_df)} have negative expected value: Win Prob is below breakeven after spread and fees.")
        print(f"Ready in {_fl_elapsed}s (CSV: {tickets_csv}). Building PDF..." if build_pdf else f"Ready in {_fl_elapsed}s (CSV: {tickets_csv}).")

    if build_pdf:
        build_comprehensive_pdf(
            pdf_path=pdf_out,
            report_title=report_title,
            telemetry=telemetry,
            benchmarks=benchmarks,
            rt_mode=rt_mode,
            filter_note=filter_note,
            qty=clean_qty,
            max_contract_cost=clean_budget,
            now_est=now_est,
            cache_file=curl_client.cache_path,
            tickets_csv=tickets_csv,
            sent_df=vader_df,
            diagnostics=feed_diagnostics,
            raw_sent_count=raw_sent_count,
            contracts_df=top60_df,
            model_summary_map=merged_summary_map,
            news_at_est=news_at_est,
        )

    # Tell the ML engine which tickers to cover next time
    try:
        _want = Path("cache") / "ml_v7_wanted.json"
        _old = json.loads(_want.read_text()) if _want.exists() else []
        _want.write_text(json.dumps(list(dict.fromkeys(list(scan_tickers) + _old))[:200]))
    except (OSError, ValueError):
        pass

    # Persist non-overwriting interval snapshot for downstream intraday/next-session continuity
    _new_news = (collect_news or "--news" in sys.argv) and vader_df is not None and not vader_df.empty
    if scan_tickers and (stats_by_ticker or _new_news):              # fresh news is kept even when no contract passed
        _fl_interval_lbl = _resolve_session_interval_label(now_est, rt_mode)
        _fl_snap_path = _build_session_pickle_path(now_est, rt_mode, cache_dir="cache")
        try:
            with open(_fl_snap_path, "wb") as _sfh:
                pickle.dump({
                    "saved_at_est": fmt_est(now_est, include_date=True),
                    "saved_ts": now_est.timestamp(),
                    "session_tag": rt_mode["mode_tag"],
                    "sub_window": rt_mode.get("sub_window", ""),
                    "interval_label": _fl_interval_lbl,
                    "orb_confirmed": bool((now_est.hour * 60 + now_est.minute) >= 585 and now_est.weekday() < 5),
                    "scan_tickers": scan_tickers,
                    "stats_by_ticker": merged_summary_map,
                    "vader_df": vader_df,
                    "feed_diagnostics": feed_diagnostics,
                    "raw_sent_count": raw_sent_count,
                    "news_at_est": news_at_est,
                    "macro_hist": macro_hist,
                }, _sfh)
            print(f"[FAST LIVE V5] Saved non-overwriting {_fl_interval_lbl} snapshot -> {_fl_snap_path}")
            if _new_news:
                _by = vader_df["media_source"].value_counts()
                print(f"[NEWS] Saved {len(vader_df)} items for {vader_df['ticker'].nunique()} tickers: " + ", ".join(f"{k} {v}" for k, v in _by.items()))
        except Exception as _e:
            print(f"[NEWS] WARNING: this scan was NOT saved ({type(_e).__name__}: {_e})")

    # 5. Print Exact Clean Console Banner, Option 1 Fidelity/Schwab Ticket & Copy-Paste Watchlist JSON
    print(format_console_banner(now_est, rt_mode, telemetry, tickets_csv, pdf_out, top60_df, vader_df, filter_note) + "\n")
    if top60_df is not None and not top60_df.empty:
        sample_row = top60_df.iloc[0]
        print(format_console_fidelity_ticket(sample_row))
        print("\n=== COPY-PASTE WATCHLIST JSON (TOP 1 CONTRACT) ===")
        print(format_watchlist_json_snippet(sample_row, now_est, default_active=False))
        top_n_count = min(10, len(top60_df))
        print(f"\n=== COPY-PASTE WATCHLIST JSON (TOP {top_n_count} CONTRACTS) ===")
        print(format_watchlist_json_list(top60_df, now_est, max_items=10, default_active=False))
    else:
        print(f"No option contracts passed current filters ({filter_note}).")
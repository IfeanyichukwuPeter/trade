"""Multi-Timeframe Trade Analyzer (single file).

Run:    streamlit run app.py
Test:   pytest -q tests/        (tests import this file; nothing runs until main() is called)

Python pulls candles and computes the levels. The AI only chooses among them.
Python then filters, sizes, logs and grades every call.

Sections:  1 risk logic | 2 grading | 3 journal & stats | 4 market data & levels
           5 AI schema & calls | 6 analysis pipeline | 7 Streamlit UI
"""

from __future__ import annotations

import math
import os
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import pandas as pd
import streamlit as st
from google import genai
from google.genai import errors, types
from PIL import Image
from pydantic import BaseModel, Field

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


# ==============================================================================
# 1. RISK LOGIC: level resolution, plan validation, sizing, consensus
# ==============================================================================

WAIT = "NO SETUP / WAIT"


@dataclass
class Filters:
    min_rr: float = 1.5  # minimum reward:risk to TP1
    min_stop_atr: float = 0.5  # stop tighter than this = noise-stop
    max_stop_atr: float = 3.0  # stop wider than this = too much room
    max_entry_dist_atr: float = 1.0  # entry too far from live price
    stop_buffer_atr: float = 0.25  # extra room placed beyond the stop level


@dataclass
class Resolved:
    entry: float = 0.0
    sl: float = 0.0
    tp1: float = 0.0
    tp2: float = 0.0
    entry_type: str = ""  # "MARKET" or "PENDING"
    errors: list[str] = field(default_factory=list)


@dataclass
class PlanCheck:
    ok: bool = True
    reasons: list[str] = field(default_factory=list)  # reasons it was rejected
    warnings: list[str] = field(default_factory=list)


def resolve_levels(
    bias: str,
    entry_id: str,
    stop_id: str,
    tp1_id: str,
    tp2_id: str,
    level_map: dict[str, float],
    ref_price: float,
    atr: float,
    stop_buffer_atr: float = 0.25,
) -> Resolved:
    """Turn the model's chosen level IDs into real prices.

    The model never types a price; it can only pick from the candidate list
    Python built from real candles. Unknown IDs are errors, not guesses.
    """
    out = Resolved()
    if bias == WAIT:
        return out

    lm = {k.strip().upper(): v for k, v in level_map.items()}

    def lookup(raw: str, what: str) -> float | None:
        key = (raw or "").strip().upper()
        if key in lm:
            return lm[key]
        out.errors.append(f"{what}: unknown level id '{raw}'")
        return None

    e_key = (entry_id or "").strip().upper()
    if e_key == "MARKET":
        entry = ref_price
        out.entry_type = "MARKET"
    else:
        entry = lookup(entry_id, "entry")
        out.entry_type = "PENDING"

    stop_lvl = lookup(stop_id, "stop")
    tp1 = lookup(tp1_id, "tp1")

    t2_key = (tp2_id or "").strip().upper()
    if t2_key in ("", "NONE"):
        tp2 = 0.0
    else:
        tp2 = lookup(tp2_id, "tp2")

    if out.errors or entry is None or stop_lvl is None or tp1 is None or tp2 is None:
        return out

    buffer = stop_buffer_atr * atr
    sl = stop_lvl - buffer if bias == "LONG" else stop_lvl + buffer
    out.entry, out.sl, out.tp1, out.tp2 = (
        float(entry),
        float(sl),
        float(tp1),
        float(tp2),
    )
    return out


def levels_coherent(
    bias: str, entry: float, sl: float, tp1: float, tp2: float
) -> list[str]:
    """Return a list of problems with the *ordering* of the levels."""
    errs: list[str] = []
    if bias == "LONG":
        if not sl < entry:
            errs.append("LONG: stop must be below entry")
        if not tp1 > entry:
            errs.append("LONG: TP1 must be above entry")
        if tp2 > 0 and tp2 < tp1:
            errs.append("LONG: TP2 must be at or above TP1")
    elif bias == "SHORT":
        if not sl > entry:
            errs.append("SHORT: stop must be above entry")
        if not tp1 < entry:
            errs.append("SHORT: TP1 must be below entry")
        if tp2 > 0 and tp2 > tp1:
            errs.append("SHORT: TP2 must be at or below TP1")
    else:
        errs.append(f"Unknown bias '{bias}'")
    return errs


def validate_plan(
    bias: str,
    entry: float,
    sl: float,
    tp1: float,
    tp2: float,
    ref_price: float,
    atr: float | None,
    filters: Filters,
    *,
    news_blackout: bool = False,
    data_age_min: float | None = None,
    stale_after_min: float | None = None,
    halt_reasons: list[str] | None = None,
    extra_warnings: list[str] | None = None,
) -> PlanCheck:
    """Hard rule-based gate. Any reason in `.reasons` means: do not trade."""
    check = PlanCheck()
    if bias == WAIT:
        return check

    check.reasons += levels_coherent(bias, entry, sl, tp1, tp2)
    if atr is None or atr <= 0:
        check.reasons.append("No ATR available, cannot sanity-check the stop")

    if not check.reasons:
        risk = abs(entry - sl)
        stop_atr = risk / atr
        if stop_atr < filters.min_stop_atr:
            check.reasons.append(
                f"Stop is only {stop_atr:.2f} ATR away (minimum {filters.min_stop_atr:.2f}); likely to be noise-stopped"
            )
        if stop_atr > filters.max_stop_atr:
            check.reasons.append(
                f"Stop is {stop_atr:.2f} ATR away (maximum {filters.max_stop_atr:.2f}); too wide"
            )
        dist_atr = abs(entry - ref_price) / atr
        if dist_atr > filters.max_entry_dist_atr:
            check.reasons.append(
                f"Entry is {dist_atr:.2f} ATR from the live price (maximum {filters.max_entry_dist_atr:.2f})"
            )
        rr1 = abs(tp1 - entry) / risk
        if rr1 < filters.min_rr:
            check.reasons.append(
                f"TP1 reward:risk is 1:{rr1:.2f}, below your 1:{filters.min_rr:.2f} minimum"
            )
        if tp2 <= 0:
            check.warnings.append(
                "No TP2 given; the whole position is assumed to close at TP1"
            )

    if news_blackout:
        check.reasons.append("You flagged a high-impact news window; no new trades")
    if (
        data_age_min is not None
        and stale_after_min is not None
        and data_age_min > stale_after_min
    ):
        check.reasons.append(
            f"Market data is stale (last bar {data_age_min:.0f} min old); market closed or feed delayed"
        )
    check.reasons += list(halt_reasons or [])
    check.warnings += list(extra_warnings or [])
    check.ok = not check.reasons
    return check


def compute_risk_metrics(
    bias: str,
    entry: float,
    sl: float,
    tp1: float,
    tp2: float,
    account_balance: float,
    risk_pct: float,
) -> dict:
    """Position size, dollar risk and R:R, computed deterministically."""
    dollar_risk = account_balance * (risk_pct / 100.0)
    risk_per_unit = abs(entry - sl)
    empty = {
        "valid_trade": False,
        "risk_per_unit": 0.0,
        "dollar_risk": dollar_risk,
        "position_units": 0.0,
        "notional": 0.0,
        "rr_tp1": 0.0,
        "rr_tp2": 0.0,
    }
    if bias == WAIT or entry <= 0 or sl <= 0 or risk_per_unit == 0:
        return empty
    if levels_coherent(bias, entry, sl, tp1, tp2):
        return empty

    units = dollar_risk / risk_per_unit
    return {
        "valid_trade": True,
        "risk_per_unit": risk_per_unit,
        "dollar_risk": dollar_risk,
        "position_units": units,
        "notional": units * entry,
        "rr_tp1": abs(tp1 - entry) / risk_per_unit if tp1 > 0 else 0.0,
        "rr_tp2": abs(tp2 - entry) / risk_per_unit if tp2 > 0 else 0.0,
    }


def pick_consensus(votes: list[dict]) -> tuple[int | None, dict]:
    """Majority vote across several model runs.

    Each vote is {"bias", "stop_id", "tp1_id"}. A trade needs a majority on
    direction AND a majority on the same stop and TP1 level. Disagreement
    between runs is itself treated as a "do not trade" signal.
    Returns (index of the chosen run or None, info dict).
    """
    n = len(votes)
    needed = n // 2 + 1
    counts = Counter(v["bias"] for v in votes)
    info = {
        "n": n,
        "needed": needed,
        "bias_votes": dict(counts),
        "agreed": False,
        "reason": "",
    }
    if n == 0:
        info["reason"] = "No model runs succeeded"
        return None, info

    top_bias, top_n = counts.most_common(1)[0]
    if top_n < needed:
        info["reason"] = f"No majority on direction across runs {dict(counts)}"
        return None, info

    idxs = [i for i, v in enumerate(votes) if v["bias"] == top_bias]
    if top_bias == WAIT:
        info["agreed"] = True
        return idxs[0], info

    groups = Counter((votes[i]["stop_id"], votes[i]["tp1_id"]) for i in idxs)
    best_key, best_n = groups.most_common(1)[0]
    if best_n < needed:
        info["reason"] = (
            "Runs agree on direction but choose different stop/target levels"
        )
        return None, info
    for i in idxs:
        if (votes[i]["stop_id"], votes[i]["tp1_id"]) == best_key:
            info["agreed"] = True
            return i, info
    return None, info  # unreachable, kept for safety


# ==============================================================================
# 2. GRADING: fill-aware, cost-aware, conservative same-bar rules
# ==============================================================================

WIN_OUTCOMES = {"WIN_TP1", "WIN_TP2"}
CLOSED_OUTCOMES = WIN_OUTCOMES | {"LOSS"}
# Outcomes that are still live and should be re-graded next time.
OPEN_OUTCOMES = {
    "",
    "PENDING",
    "PENDING_FILL",
    "PENDING_NO_BARS",
    "OPEN",
    "OPEN_AFTER_TP1",
}
# Outcomes worth retrying (temporary failures).
RETRY_OUTCOMES = OPEN_OUTCOMES | {"NO_DATA", "EVAL_ERROR"}


@dataclass
class GradeParams:
    expiry_bars: int = 32  # unfilled orders are cancelled after this many bars
    tp1_fraction: float = 0.5  # share of the position closed at TP1


@dataclass
class GradeResult:
    outcome: str
    realized_r: float | None = None
    filled_at: str = ""
    note: str = ""


def to_float(x, default: float = 0.0) -> float:
    try:
        v = float(x)
        return v if v == v else default  # NaN check
    except (TypeError, ValueError):
        return default


def _bar_interval(idx: pd.DatetimeIndex) -> pd.Timedelta:
    if len(idx) > 1:
        return pd.Series(idx).diff().median()
    return pd.Timedelta(minutes=15)


def grade_trade(
    bias: str,
    entry: float,
    sl: float,
    tp1: float,
    tp2: float,
    ref_price: float,
    start_dt: datetime,
    bars: pd.DataFrame | None,
    cost_pct: float = 0.0,
    entry_type: str = "PENDING",
    params: GradeParams | None = None,
) -> GradeResult:
    params = params or GradeParams()
    if bias not in ("LONG", "SHORT"):
        return GradeResult("NO_TRADE")
    problems = levels_coherent(bias, entry, sl, tp1, tp2)
    if entry <= 0 or sl <= 0 or ref_price <= 0 or problems:
        return GradeResult(
            "INVALID_LEVELS",
            note="; ".join(problems) or "missing entry/stop/reference price",
        )
    if bars is None or bars.empty:
        return GradeResult("NO_DATA")

    idx = bars.index
    bar_td = _bar_interval(idx)
    if idx.min() > start_dt + bar_td:
        return GradeResult(
            "DATA_EXPIRED",
            note=f"candle history starts {idx.min():%Y-%m-%d %H:%M} UTC, after the setup was logged",
        )
    post = bars[bars.index >= start_dt]  # first FULL bar after the analysis time
    if post.empty:
        return GradeResult("PENDING_NO_BARS")

    risk = abs(entry - sl)
    rr1 = abs(tp1 - entry) / risk
    has_tp2 = tp2 > 0 and tp2 != tp1
    rr2 = abs(tp2 - entry) / risk if has_tp2 else rr1
    cost_r = (entry * cost_pct / 100.0) / risk
    f = min(max(params.tp1_fraction, 0.0), 1.0)
    is_long = bias == "LONG"

    # Is the entry a limit order (waiting for a pullback) or a stop order (breakout)?
    if entry_type == "MARKET":

        def touches_entry(hi: float, lo: float) -> bool:
            return True

    elif is_long and entry <= ref_price:

        def touches_entry(hi: float, lo: float) -> bool:
            return lo <= entry

    elif is_long:

        def touches_entry(hi: float, lo: float) -> bool:
            return hi >= entry

    elif entry >= ref_price:

        def touches_entry(hi: float, lo: float) -> bool:
            return hi >= entry

    else:

        def touches_entry(hi: float, lo: float) -> bool:
            return lo <= entry

    def stop_hit(hi: float, lo: float) -> bool:
        return lo <= sl if is_long else hi >= sl

    def be_hit(hi: float, lo: float) -> bool:
        return lo <= entry if is_long else hi >= entry

    def level_hit(hi: float, lo: float, level: float) -> bool:
        return hi >= level if is_long else lo <= level

    highs = post["High"].to_numpy(dtype=float)
    lows = post["Low"].to_numpy(dtype=float)
    times = post.index

    filled = False
    fill_ts = ""
    tp1_done = False

    for i in range(len(post)):
        hi, lo = highs[i], lows[i]

        if not filled:
            if i >= params.expiry_bars:
                return GradeResult(
                    "EXPIRED_UNFILLED",
                    note=f"never filled within {params.expiry_bars} bars",
                )
            if touches_entry(hi, lo):
                filled = True
                fill_ts = times[i].isoformat()
                if stop_hit(hi, lo):  # conservative: stop touched on the fill bar
                    return GradeResult(
                        "LOSS", -1.0 - cost_r, fill_ts, "stop touched on the fill bar"
                    )
                continue  # targets are not credited on the fill bar
            if level_hit(hi, lo, tp1):
                return GradeResult(
                    "CANCELLED_MISSED",
                    None,
                    "",
                    "price reached TP1 without ever filling the entry",
                )
            continue

        if not tp1_done:
            s_hit = stop_hit(hi, lo)
            t_hit = level_hit(hi, lo, tp1)
            if s_hit:
                note = (
                    "stop and TP1 in the same bar; counted as a loss" if t_hit else ""
                )
                return GradeResult("LOSS", -1.0 - cost_r, fill_ts, note)
            if t_hit:
                if not has_tp2:
                    return GradeResult(
                        "WIN_TP1", rr1 - cost_r, fill_ts, "single target"
                    )
                tp1_done = True
                if level_hit(hi, lo, tp2):
                    return GradeResult(
                        "WIN_TP2", f * rr1 + (1 - f) * rr2 - cost_r, fill_ts
                    )
            continue

        # After TP1: stop on the remainder is at breakeven (checked first = conservative).
        if be_hit(hi, lo):
            return GradeResult(
                "WIN_TP1", f * rr1 - cost_r, fill_ts, "runner stopped at breakeven"
            )
        if level_hit(hi, lo, tp2):
            return GradeResult("WIN_TP2", f * rr1 + (1 - f) * rr2 - cost_r, fill_ts)

    if filled and tp1_done:
        return GradeResult(
            "OPEN_AFTER_TP1",
            None,
            fill_ts,
            f"TP1 banked ({f * rr1:.2f}R locked), runner still open",
        )
    if filled:
        return GradeResult("OPEN", None, fill_ts)
    return GradeResult("PENDING_FILL")


def grade_row(row, bars_loader, params: GradeParams, cache: dict) -> GradeResult:
    """Grade one journal row. `bars_loader(symbol)` returns (DataFrame|None, error|None)."""
    bias = str(row.get("bias", "")).strip().upper()
    if bias not in ("LONG", "SHORT"):
        return GradeResult("NO_TRADE")
    symbol = str(row.get("ticker_symbol", "")).strip().upper()
    if not symbol:
        return GradeResult("MISSING_TICKER")
    try:
        start_dt = datetime.fromisoformat(str(row["timestamp_utc"]))
        if start_dt.tzinfo is None:
            start_dt = start_dt.replace(tzinfo=timezone.utc)
    except Exception:
        return GradeResult("INVALID_TIMESTAMP")

    if symbol not in cache:
        cache[symbol] = bars_loader(symbol)
    bars, err = cache[symbol]
    if bars is None:
        return GradeResult("NO_DATA", note=str(err or ""))

    try:
        return grade_trade(
            bias=bias,
            entry=to_float(row.get("entry")),
            sl=to_float(row.get("sl")),
            tp1=to_float(row.get("tp1")),
            tp2=to_float(row.get("tp2")),
            ref_price=to_float(row.get("ref_price")),
            start_dt=start_dt,
            bars=bars,
            cost_pct=to_float(row.get("cost_pct")),
            entry_type=str(row.get("entry_type", "PENDING")).strip().upper()
            or "PENDING",
            params=params,
        )
    except Exception as e:  # never let one bad row break the whole grading run
        return GradeResult("EVAL_ERROR", note=f"{type(e).__name__}: {e}")


# ==============================================================================
# 3. JOURNAL: safe CSV I/O, grading runner, account risk controls, honest statistics
# ==============================================================================

# New file name on purpose: the old journal used different columns and
# grading assumptions, so its rows are not comparable.
JOURNAL_PATH = Path("trade_journal_v2.csv")

JOURNAL_COLUMNS = [
    "run_id",
    "timestamp_utc",
    "source",  # AI or BASELINE
    "model",
    "ticker_symbol",
    "timeframes",
    "selected_style",
    "strategy_used",
    "strategy_override_reason",
    "market_regime",
    "bias",
    "decision",  # TRADE / REJECTED / WAIT
    "reject_reasons",
    "entry_type",  # MARKET / PENDING
    "ref_price",  # live price when the plan was made
    "atr_ref",
    "entry",
    "sl",
    "tp1",
    "tp2",
    "rr_tp1",
    "rr_tp2",
    "dollar_risk",
    "position_units",
    "cost_pct",
    "invalidation",
    "opposing_view",
    "notes",
    "votes",
    "taken",  # YES when you actually took the trade
    "outcome",
    "realized_r",
    "filled_at_utc",
    "evaluated_at_utc",
    "grading_note",
]


# ------------------------------------------------------------------ I/O
def load_journal() -> pd.DataFrame:
    """Load the journal as strings (no NaN/float surprises)."""
    if not JOURNAL_PATH.exists() or JOURNAL_PATH.stat().st_size == 0:
        return pd.DataFrame(columns=JOURNAL_COLUMNS, dtype=str)
    df = pd.read_csv(JOURNAL_PATH, dtype=str, keep_default_na=False)
    for col in JOURNAL_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    return df[JOURNAL_COLUMNS]


def save_journal(df: pd.DataFrame) -> None:
    """Atomic write so a crash mid-save cannot corrupt the journal."""
    tmp = JOURNAL_PATH.with_suffix(".tmp")
    df[JOURNAL_COLUMNS].to_csv(tmp, index=False)
    os.replace(tmp, JOURNAL_PATH)


def append_rows(rows: list[dict]) -> None:
    df = load_journal()
    new = pd.DataFrame([{c: str(r.get(c, "")) for c in JOURNAL_COLUMNS} for r in rows])
    updated = new if df.empty else pd.concat([df, new], ignore_index=True)
    save_journal(updated)


def mark_taken(run_id: str) -> None:
    df = load_journal()
    mask = (df["run_id"] == run_id) & (df["source"] == "AI")
    df.loc[mask, "taken"] = "YES"
    save_journal(df)


# -------------------------------------------------------------- grading
def grade_journal(
    df: pd.DataFrame, bars_loader, params: GradeParams, only_taken: bool = False
):
    """Grade every unresolved row. Returns (df, report)."""
    cache: dict = {}
    report = {"updated": 0, "wins": 0, "losses": 0, "open": 0, "unfilled": 0}
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for idx, row in df.iterrows():
        prev = str(row.get("outcome", "")).strip()
        if prev not in RETRY_OUTCOMES:
            continue
        if only_taken and str(row.get("taken", "")) != "YES":
            continue
        res = grade_row(row, bars_loader, params, cache)
        df.at[idx, "outcome"] = res.outcome
        df.at[idx, "realized_r"] = (
            "" if res.realized_r is None else f"{res.realized_r:.4f}"
        )
        df.at[idx, "filled_at_utc"] = res.filled_at
        df.at[idx, "evaluated_at_utc"] = now
        df.at[idx, "grading_note"] = res.note
        if res.outcome != prev:
            report["updated"] += 1
        if res.outcome in WIN_OUTCOMES:
            report["wins"] += 1
        elif res.outcome == "LOSS":
            report["losses"] += 1
        elif res.outcome in ("OPEN", "OPEN_AFTER_TP1"):
            report["open"] += 1
        elif res.outcome in ("PENDING_FILL", "PENDING_NO_BARS"):
            report["unfilled"] += 1
    return df, report


# ------------------------------------------- account-level risk controls
def _taken_ai(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df["source"] == "AI") & (df["taken"] == "YES")]


def open_taken(df: pd.DataFrame) -> pd.DataFrame:
    t = _taken_ai(df)
    return t[t["outcome"].isin(OPEN_OUTCOMES) & t["bias"].isin(["LONG", "SHORT"])]


def has_unresolved_taken(df: pd.DataFrame) -> bool:
    return not open_taken(df).empty


def todays_realized_r(df: pd.DataFrame, now: datetime | None = None) -> float:
    now = now or datetime.now(timezone.utc)
    t = _taken_ai(df)
    if t.empty:
        return 0.0
    ts = pd.to_datetime(t["timestamp_utc"], utc=True, errors="coerce")
    t = t[ts.dt.date == now.date()]
    return float(pd.to_numeric(t["realized_r"], errors="coerce").fillna(0.0).sum())


def risk_halt_reasons(
    df: pd.DataFrame, max_open: int, max_daily_loss_r: float
) -> list[str]:
    reasons = []
    n_open = len(open_taken(df))
    if n_open >= max_open:
        reasons.append(f"Risk rule: {n_open} trade(s) already open (limit {max_open})")
    day_r = todays_realized_r(df)
    if day_r <= -abs(max_daily_loss_r):
        reasons.append(
            f"Risk rule: daily loss limit reached ({day_r:.2f}R, limit -{abs(max_daily_loss_r):.2f}R)"
        )
    return reasons


def symbol_currencies(symbol: str) -> set[str]:
    s = symbol.upper().replace("=X", "").replace("/", "-")
    if "-" in s:
        return {p for p in s.split("-") if p}
    if len(s) == 6 and s.isalpha():
        return {s[:3], s[3:]}
    return {s}


def correlation_warnings(df: pd.DataFrame, symbol: str) -> list[str]:
    mine = symbol_currencies(symbol)
    out = []
    for _, r in open_taken(df).iterrows():
        other = str(r["ticker_symbol"])
        shared = mine & symbol_currencies(other)
        if shared and other.upper() != symbol.upper():
            out.append(
                f"Open trade in {other} shares {', '.join(sorted(shared))} exposure with {symbol.upper()}; may be one correlated bet"
            )
    return out


# ------------------------------------------------------------ statistics
def closed_trades(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df["outcome"].isin(CLOSED_OUTCOMES)].copy()
    d["r"] = pd.to_numeric(d["realized_r"], errors="coerce")
    d = d.dropna(subset=["r"])
    d["is_win"] = d["outcome"].isin(WIN_OUTCOMES)
    return d


def wilson_interval(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = wins / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def summarize(d: pd.DataFrame) -> dict:
    n = len(d)
    if n == 0:
        return {
            "n": 0,
            "wins": 0,
            "win_rate": 0.0,
            "wr_lo": 0.0,
            "wr_hi": 0.0,
            "avg_r": 0.0,
            "r_lo": float("nan"),
            "r_hi": float("nan"),
            "total_r": 0.0,
        }
    wins = int(d["is_win"].sum())
    lo, hi = wilson_interval(wins, n)
    mean = float(d["r"].mean())
    if n >= 2:
        se = float(d["r"].std(ddof=1)) / math.sqrt(n)
        r_lo, r_hi = mean - 1.96 * se, mean + 1.96 * se
    else:
        r_lo = r_hi = float("nan")
    return {
        "n": n,
        "wins": wins,
        "win_rate": wins / n,
        "wr_lo": lo,
        "wr_hi": hi,
        "avg_r": mean,
        "r_lo": r_lo,
        "r_hi": r_hi,
        "total_r": float(d["r"].sum()),
    }


def bucket_table(d: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    rows = []
    for key, g in d.groupby(by, dropna=False):
        s = summarize(g)
        key = key if isinstance(key, tuple) else (key,)
        rows.append(
            {
                **dict(zip(by, key)),
                "trades": s["n"],
                "win_rate_%": round(s["win_rate"] * 100, 1),
                "win_rate_95%_range": f"{s['wr_lo'] * 100:.0f}-{s['wr_hi'] * 100:.0f}%",
                "avg_R": round(s["avg_r"], 2),
                "total_R": round(s["total_r"], 2),
            }
        )
    return pd.DataFrame(rows)


def edge_verdict(s: dict, min_n: int = 30) -> str:
    """Plain-language reading of the numbers; deliberately cautious."""
    if s["n"] < min_n:
        return f"Only {s['n']} closed trade(s). Collect at least {min_n} before reading anything into the numbers."
    if math.isnan(s["r_lo"]):
        return "Not enough data for a confidence range."
    if s["r_lo"] > 0:
        return (
            f"Average {s['avg_r']:+.2f}R per trade and the 95% range ({s['r_lo']:+.2f} to {s['r_hi']:+.2f}R) "
            "is above zero. Encouraging, but still check it against the baseline and with live results."
        )
    if s["r_hi"] < 0:
        return (
            f"Average {s['avg_r']:+.2f}R per trade and the 95% range ({s['r_lo']:+.2f} to {s['r_hi']:+.2f}R) "
            "is below zero. This version is losing; do not trade it with real money."
        )
    return (
        f"Average {s['avg_r']:+.2f}R per trade, but the 95% range ({s['r_lo']:+.2f} to {s['r_hi']:+.2f}R) "
        "includes zero. No proven edge yet."
    )


# ==============================================================================
# 4. MARKET DATA: candles, indicators, candidate levels, baseline rule
# ==============================================================================

TF_SPECS = {
    "1d": {"interval": "1d", "period": "1y", "resample": None, "minutes": 1440},
    "4h": {
        "interval": "1h",
        "period": "60d",
        "resample": "4h",
        "minutes": 240,
    },  # built from 1h
    "1h": {"interval": "1h", "period": "30d", "resample": None, "minutes": 60},
    "15m": {"interval": "15m", "period": "10d", "resample": None, "minutes": 15},
}
TF_PRESETS = {
    "4H → 1H → 15M": ["4h", "1h", "15m"],
    "1D → 4H → 1H": ["1d", "4h", "1h"],
    "1H → 15M": ["1h", "15m"],
}
OHLC = ["Open", "High", "Low", "Close"]


# ---------------------------------------------------------------- fetching
def _clean(raw: pd.DataFrame | None, to_utc: bool = True) -> pd.DataFrame | None:
    if raw is None or raw.empty or not all(c in raw.columns for c in OHLC):
        return None
    df = raw.copy()
    if "Volume" not in df.columns:
        df["Volume"] = 0.0
    df = df[OHLC + ["Volume"]].dropna(subset=OHLC)
    if df.empty:
        return None
    if to_utc:
        df.index = (
            df.index.tz_localize("UTC")
            if df.index.tz is None
            else df.index.tz_convert("UTC")
        )
    return df[~df.index.duplicated(keep="last")].sort_index()


def fetch_candles(symbol: str, tf: str) -> tuple[pd.DataFrame | None, str | None]:
    spec = TF_SPECS[tf]
    try:
        import yfinance as yf

        raw = yf.Ticker(symbol).history(
            period=spec["period"], interval=spec["interval"]
        )
    except Exception as e:
        return None, f"{tf}: {type(e).__name__}: {e}"
    df = _clean(raw, to_utc=(tf != "1d"))
    if df is None:
        return None, f"{tf}: no data returned for '{symbol}' (check the ticker format)"
    if spec["resample"]:
        df = (
            df.resample(spec["resample"])
            .agg(
                {
                    "Open": "first",
                    "High": "max",
                    "Low": "min",
                    "Close": "last",
                    "Volume": "sum",
                }
            )
            .dropna(subset=["Open"])
        )
    if len(df) < 30:
        return None, f"{tf}: only {len(df)} bars available, need at least 30"
    return df, None


def fetch_grading_bars(symbol: str) -> tuple[pd.DataFrame | None, str | None]:
    """15-minute candles (about 60 days available) used to grade logged setups."""
    try:
        import yfinance as yf

        raw = yf.Ticker(symbol).history(period="60d", interval="15m")
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"
    df = _clean(raw, to_utc=True)
    if df is None:
        return None, f"no 15m data for '{symbol}'"
    return df, None


# -------------------------------------------------------------- indicators
def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()  # Wilder smoothing


def ema(series: pd.Series, n: int) -> pd.Series:
    return series.ewm(span=n, adjust=False, min_periods=n).mean()


def swing_points(df: pd.DataFrame, n: int = 3) -> tuple[list[tuple], list[tuple]]:
    """Confirmed fractal pivots: a bar whose high/low is the extreme of n bars either side."""
    win = 2 * n + 1
    hi, lo = df["High"], df["Low"]
    is_hi = hi == hi.rolling(win, center=True).max()
    is_lo = lo == lo.rolling(win, center=True).min()
    return list(hi[is_hi].items()), list(lo[is_lo].items())


@dataclass
class TFSummary:
    tf: str
    last_close: float
    atr: float
    ema20: float | None
    ema50: float | None
    ema200: float | None
    trend: str
    slope_atr: float


def summarize_tf(tf: str, df: pd.DataFrame) -> TFSummary:
    close = df["Close"]
    a = atr(df).iloc[-1]
    a = float(a) if pd.notna(a) else 0.0
    e20, e50, e200 = ema(close, 20), ema(close, 50), ema(close, 200)

    def last(s: pd.Series) -> float | None:
        v = s.iloc[-1]
        return float(v) if pd.notna(v) else None

    slope = 0.0
    if len(e50) > 6 and pd.notna(e50.iloc[-1]) and pd.notna(e50.iloc[-6]) and a > 0:
        slope = float((e50.iloc[-1] - e50.iloc[-6]) / a)
    lc = float(close.iloc[-1])
    ema50_v = last(e50)
    trend = "FLAT/MIXED"
    if ema50_v is not None:
        if lc > ema50_v and slope > 0.1:
            trend = "UP"
        elif lc < ema50_v and slope < -0.1:
            trend = "DOWN"
    return TFSummary(tf, lc, a, last(e20), ema50_v, last(e200), trend, slope)


# ------------------------------------------------------------------ levels
@dataclass
class Level:
    id: str
    price: float
    label: str


def build_levels(
    frames: dict[str, pd.DataFrame],
    order: list[str],
    ref_price: float,
    atr_ref: float,
    daily: pd.DataFrame | None = None,
    swing_n: int = 3,
    per_side: int = 4,
    window_atr: float = 8.0,
    merge_atr: float = 0.15,
) -> list[Level]:
    raw: list[tuple[float, str]] = []
    for tf in order:
        df = frames[tf]
        highs, lows = swing_points(df, swing_n)
        raw += [(float(p), f"{tf} swing high") for _, p in highs[-per_side:]]
        raw += [(float(p), f"{tf} swing low") for _, p in lows[-per_side:]]
        for n in (20, 50, 200):
            v = ema(df["Close"], n).iloc[-1]
            if pd.notna(v):
                raw.append((float(v), f"{tf} EMA{n}"))

    if daily is not None and len(daily) >= 3:
        raw += [
            (float(daily["High"].iloc[-2]), "prior day high"),
            (float(daily["Low"].iloc[-2]), "prior day low"),
        ]
        try:
            weekly = daily.resample("W").agg({"High": "max", "Low": "min"}).dropna()
            if len(weekly) >= 2:
                raw += [
                    (float(weekly["High"].iloc[-2]), "prior week high"),
                    (float(weekly["Low"].iloc[-2]), "prior week low"),
                ]
        except Exception:
            pass

    raw = [(p, l) for p, l in raw if abs(p - ref_price) <= window_atr * atr_ref]
    raw.sort(key=lambda x: x[0])

    merged: list[list] = []  # [price, [labels]]
    tol = merge_atr * atr_ref
    for p, l in raw:
        if merged and p - merged[-1][0] <= tol:
            merged[-1][1].append(l)
        else:
            merged.append([p, [l]])
    merged.sort(key=lambda m: -m[0])
    return [
        Level(f"L{i + 1:02d}", m[0], " / ".join(dict.fromkeys(m[1])))
        for i, m in enumerate(merged)
    ]


# ---------------------------------------------------------------- snapshot
@dataclass
class Snapshot:
    symbol: str
    tfs: list[str]
    frames: dict
    summaries: dict
    ref_price: float
    ref_time: pd.Timestamp
    atr_ref: float
    atr_ref_tf: str
    levels: list[Level]
    data_age_min: float | None
    stale_after_min: float | None
    warnings: list[str] = field(default_factory=list)


def build_snapshot(symbol: str, tfs: list[str]) -> tuple[Snapshot | None, list[str]]:
    symbol = symbol.strip().upper()
    errors: list[str] = []
    frames: dict[str, pd.DataFrame] = {}
    for tf in tfs:
        df, err = fetch_candles(symbol, tf)
        if err:
            errors.append(err)
        else:
            frames[tf] = df
    if errors:
        return None, errors

    warnings: list[str] = []
    daily = frames.get("1d")
    if daily is None:
        daily, derr = fetch_candles(symbol, "1d")
        if derr:
            warnings.append(f"Prior day/week levels unavailable ({derr})")

    summaries = {tf: summarize_tf(tf, frames[tf]) for tf in tfs}
    atr_tf = tfs[(len(tfs) - 1) // 2]  # middle timeframe (first one if only two)
    atr_ref = summaries[atr_tf].atr
    if atr_ref <= 0:
        return None, [f"{atr_tf}: ATR could not be computed"]

    low_tf = tfs[-1]
    ref_price = float(frames[low_tf]["Close"].iloc[-1])
    ref_time = frames[low_tf].index[-1]
    age = stale_after = None
    if low_tf != "1d":
        now = datetime.now(timezone.utc)
        age = (now - ref_time.to_pydatetime()).total_seconds() / 60.0
        stale_after = TF_SPECS[low_tf]["minutes"] * 3 + 30

    levels = build_levels(frames, tfs, ref_price, atr_ref, daily)
    if len(levels) < 4:
        warnings.append(
            "Few candidate levels found near price; the plan may be low quality"
        )
    return (
        Snapshot(
            symbol,
            tfs,
            frames,
            summaries,
            ref_price,
            ref_time,
            atr_ref,
            atr_tf,
            levels,
            age,
            stale_after,
            warnings,
        ),
        [],
    )


def price_decimals(p: float) -> int:
    if p >= 1000:
        return 2
    if p >= 10:
        return 3
    if p >= 1:
        return 5
    return 6


def snapshot_to_text(s: Snapshot, bars_per_tf: int = 40) -> str:
    d = price_decimals(s.ref_price)
    f = lambda v: "n/a" if v is None else f"{v:.{d}f}"  # noqa: E731
    lines = [
        f"SYMBOL: {s.symbol}",
        f"CURRENT PRICE: {f(s.ref_price)} (last {s.tfs[-1]} bar opened {s.ref_time:%Y-%m-%d %H:%M} UTC)",
        f"ATR14 on {s.atr_ref_tf}: {f(s.atr_ref)}",
        "",
        "TIMEFRAME STATE:",
    ]
    for tf in s.tfs:
        t = s.summaries[tf]
        lines.append(
            f"- {tf}: close {f(t.last_close)}, ATR14 {f(t.atr)}, EMA20 {f(t.ema20)}, EMA50 {f(t.ema50)}, "
            f"EMA200 {f(t.ema200)}, trend {t.trend} (EMA50 slope {t.slope_atr:+.2f} ATR over 5 bars)"
        )
    lines.append("")
    for tf in s.tfs:
        lines.append(
            f"RECENT {tf} CANDLES, oldest to newest (time UTC, open, high, low, close):"
        )
        for ts, r in s.frames[tf].tail(bars_per_tf).iterrows():
            lines.append(
                f"{ts:%m-%d %H:%M},{f(r['Open'])},{f(r['High'])},{f(r['Low'])},{f(r['Close'])}"
            )
        lines.append("")
    lines.append("CANDIDATE LEVELS (choose ONLY from these ids), highest price first:")
    placed = False
    for lv in s.levels:
        if not placed and lv.price < s.ref_price:
            lines.append(f"---- CURRENT PRICE {f(s.ref_price)} ----")
            placed = True
        lines.append(f"{lv.id} | {f(lv.price)} | {lv.label}")
    if not placed:
        lines.append(f"---- CURRENT PRICE {f(s.ref_price)} ----")
    return "\n".join(lines)


# ---------------------------------------------------------------- baseline
def baseline_plan(s: Snapshot) -> dict:
    """Deliberately dumb rule used as a yardstick: trade the highest-timeframe
    EMA50 trend at market with an ATR bracket. If the AI cannot beat this over
    a decent sample, it is adding noise."""
    htf = s.summaries[s.tfs[0]]
    bias = WAIT
    if htf.ema50 is not None:
        if htf.last_close > htf.ema50 and htf.slope_atr > 0.1:
            bias = "LONG"
        elif htf.last_close < htf.ema50 and htf.slope_atr < -0.1:
            bias = "SHORT"
    if bias == WAIT:
        return {
            "bias": WAIT,
            "entry": 0.0,
            "sl": 0.0,
            "tp1": 0.0,
            "tp2": 0.0,
            "reason": f"{s.tfs[0]} trend is flat or mixed",
        }
    sign = 1 if bias == "LONG" else -1
    entry, risk = s.ref_price, 1.5 * s.atr_ref
    return {
        "bias": bias,
        "entry": entry,
        "sl": entry - sign * risk,
        "tp1": entry + sign * 1.5 * risk,
        "tp2": entry + sign * 3.0 * risk,
        "reason": f"{s.tfs[0]} close vs EMA50 and slope; stop 1.5 ATR, TP1 1.5R, TP2 3R",
    }


# ==============================================================================
# 5. AI: schema, prompt, model calls
# ==============================================================================

MIN_BUCKET_N = 20  # buckets smaller than this are not interpreted

# Override with GEMINI_MODELS="model-a,model-b" in your .env if a name stops working.
MODEL_CANDIDATES = [
    m.strip()
    for m in os.environ.get(
        "GEMINI_MODELS",
        "gemini-3.8-flash,gemini-3.6-flash,gemini-3.5-flash-lite,gemini-2.5-flash",
    ).split(",")
    if m.strip()
]
FALLBACK_CODES = {404, 429, 500, 503}  # 404 = unknown/retired model name

STRATEGIES = [
    "Price Action",
    "Smart Money Concepts",
    "Trend Following",
    "Indicator-Based",
]
AUTO = "Auto-select best strategy"


# ------------------------------------------------------------------ schema
class TradePlan(BaseModel):
    market_regime: Literal[
        "TRENDING", "RANGING / CHOPPY", "HIGH-VOLATILITY / NEWS SPIKE"
    ] = Field(description="Regime on the highest timeframe")
    strategy_used: Literal[
        "Price Action", "Smart Money Concepts", "Trend Following", "Indicator-Based"
    ] = Field(description="Framework actually applied")
    strategy_override_reason: str = Field(
        description="If strategy_used differs from the user's preference, say why. Otherwise 'Matched preference.'"
    )
    bias: Literal["LONG", "SHORT", "NO SETUP / WAIT"]
    entry_level_id: str = Field(
        description="A level id from the candidate list for a pending (limit/stop) entry, 'MARKET' to enter at the current price, or 'NONE' if no setup"
    )
    stop_level_id: str = Field(
        description="Level id where the setup is invalidated (the stop goes just beyond it), or 'NONE'"
    )
    tp1_level_id: str = Field(description="Level id for take-profit 1, or 'NONE'")
    tp2_level_id: str = Field(description="Level id for take-profit 2, or 'NONE'")
    invalidation: str = Field(
        description="Plain-English condition that cancels the setup"
    )
    opposing_view: str = Field(
        description="Devil's advocate: the strongest reason this trade fails"
    )
    notes: str = Field(
        description="HTF structure, LTF trigger, why this regime suits the strategy. Be concise."
    )


def build_prompt(data_text: str, style_pref: str | None, notes: str) -> str:
    pref = style_pref or "no preference (choose the best fit)"
    return f"""You are a disciplined technical analyst. Below is real market data computed in Python:
candles for several timeframes (highest first), indicator state, and a numbered list of candidate price levels.

{data_text}

User strategy preference: {pref}
User notes: {notes or 'None'}

Rules:
1. NEVER write a price. Choose entry, stop, TP1 and TP2 ONLY by level id from the candidate list
   (entry may also be 'MARKET'; use 'NONE' for anything not needed).
2. Classify the highest-timeframe regime first: TRENDING, RANGING / CHOPPY, or HIGH-VOLATILITY / NEWS SPIKE.
3. Pick the strategy that best fits what the candles actually show. Do not force the user's preference;
   if you differ, explain in strategy_override_reason.
4. Regime rules: in TRENDING favour trend-aligned pullbacks/continuations. In RANGING / CHOPPY avoid the
   middle of the range (range extremes or NO SETUP / WAIT). In HIGH-VOLATILITY or when timeframes conflict
   output NO SETUP / WAIT.
5. LONG: stop id below entry, TP ids above. SHORT: stop id above entry, TP ids below. The stop id must be the
   level that, if broken, proves the idea wrong; Python adds a volatility buffer beyond it.
6. A pending entry should be a level near the current price (within about 1 ATR), not a distant one.
7. If there is no clean, asymmetric trade, output NO SETUP / WAIT. Waiting is a valid and often correct answer.
8. Always give an honest opposing_view.
"""


# ------------------------------------------------------------- model calls
def call_model(client, contents: list, temperature: float):
    order = list(MODEL_CANDIDATES)
    preferred = st.session_state.get("working_model")
    if preferred in order:
        order.remove(preferred)
        order.insert(0, preferred)

    last_err: Exception | None = None
    for name in order:
        try:
            resp = client.models.generate_content(
                model=name,
                contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=TradePlan,
                    temperature=temperature,
                ),
            )
        except errors.APIError as e:
            last_err = e
            if e.code in FALLBACK_CODES:
                if e.code in (429, 503):
                    time.sleep(1.5)
                continue
            raise

        plan = (
            resp.parsed
            if isinstance(getattr(resp, "parsed", None), TradePlan)
            else None
        )
        if plan is None:
            try:
                plan = TradePlan.model_validate_json(resp.text)
            except Exception as e:  # truncated / malformed JSON: try the next model
                last_err = e
                continue
        st.session_state["working_model"] = name
        return plan, name
    raise RuntimeError(f"No model produced a valid plan. Last error: {last_err}")


# ==============================================================================
# 6. ANALYSIS PIPELINE
# ==============================================================================


def run_analysis(S, images: list[tuple[str, Image.Image]]) -> dict:
    snap, errs = build_snapshot(S.symbol, S.tfs)
    if snap is None:
        return {"error": "Could not build market data:\n\n- " + "\n- ".join(errs)}

    # Refresh grading of trades you actually took, so the risk limits are current.
    jdf = load_journal()
    if has_unresolved_taken(jdf):
        jdf, _ = grade_journal(jdf, fetch_grading_bars, S.gparams, only_taken=True)
        save_journal(jdf)
    halt = risk_halt_reasons(jdf, S.max_open, S.max_daily_loss_r)
    corr = correlation_warnings(jdf, S.symbol)

    prompt = build_prompt(snapshot_to_text(snap), S.style_pref, S.notes)
    contents: list = [prompt]
    for label, img in images:
        contents += [f"Optional screenshot ({label}):", img]

    client = genai.Client()
    level_map = {lv.id: lv.price for lv in snap.levels}
    level_labels = {lv.id: lv.label for lv in snap.levels}
    # Temperature must be above 0 for the votes to differ; a single run stays near-deterministic.
    temp = 0.4 if S.votes > 1 else 0.1

    runs = []
    for _ in range(S.votes):
        plan, model = call_model(client, contents, temp)
        res = resolve_levels(
            plan.bias,
            plan.entry_level_id,
            plan.stop_level_id,
            plan.tp1_level_id,
            plan.tp2_level_id,
            level_map,
            snap.ref_price,
            snap.atr_ref,
            S.filters.stop_buffer_atr,
        )
        bias = plan.bias if not res.errors else WAIT
        runs.append(
            {
                "plan": plan,
                "model": model,
                "res": res,
                "bias": bias,
                "stop_id": plan.stop_level_id.strip().upper(),
                "tp1_id": plan.tp1_level_id.strip().upper(),
            }
        )

    idx, cinfo = pick_consensus(runs)
    reasons: list[str] = []
    if idx is None:
        chosen, bias, res = runs[0], WAIT, Resolved()
        reasons.append(cinfo["reason"])
    else:
        chosen, bias, res = runs[idx], runs[idx]["bias"], runs[idx]["res"]
        if chosen["res"].errors:
            reasons += [
                f"Model chose invalid levels: {e}" for e in chosen["res"].errors
            ]

    check = validate_plan(
        bias,
        res.entry,
        res.sl,
        res.tp1,
        res.tp2,
        snap.ref_price,
        snap.atr_ref,
        S.filters,
        news_blackout=S.news,
        data_age_min=snap.data_age_min,
        stale_after_min=snap.stale_after_min,
        halt_reasons=halt,
        extra_warnings=corr + snap.warnings,
    )
    reasons += check.reasons
    if idx is None:
        decision = "REJECTED"
    elif bias == WAIT:
        decision = "WAIT"
    else:
        decision = "TRADE" if not reasons else "REJECTED"

    metrics = compute_risk_metrics(
        bias, res.entry, res.sl, res.tp1, res.tp2, S.balance, S.risk_pct
    )
    plan: TradePlan = chosen["plan"]
    override_note = ""
    if S.style_pref and plan.strategy_used != S.style_pref:
        override_note = plan.strategy_override_reason

    # Baseline yardstick logged next to every AI call.
    base = baseline_plan(snap)
    base_m = compute_risk_metrics(
        base["bias"],
        base["entry"],
        base["sl"],
        base["tp1"],
        base["tp2"],
        S.balance,
        S.risk_pct,
    )

    run_id = uuid.uuid4().hex[:10]
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    common = {
        "run_id": run_id,
        "timestamp_utc": ts,
        "ticker_symbol": S.symbol,
        "timeframes": " > ".join(S.tfs),
        "ref_price": snap.ref_price,
        "atr_ref": snap.atr_ref,
        "cost_pct": S.cost_pct,
        "taken": "",
    }
    ai_row = {
        **common,
        "source": "AI",
        "model": chosen["model"],
        "selected_style": S.style,
        "strategy_used": plan.strategy_used,
        "strategy_override_reason": plan.strategy_override_reason,
        "market_regime": plan.market_regime,
        "bias": bias,
        "decision": decision,
        "reject_reasons": " | ".join(reasons),
        "entry_type": res.entry_type,
        "entry": res.entry,
        "sl": res.sl,
        "tp1": res.tp1,
        "tp2": res.tp2,
        "rr_tp1": round(metrics["rr_tp1"], 2),
        "rr_tp2": round(metrics["rr_tp2"], 2),
        "dollar_risk": round(metrics["dollar_risk"], 2),
        "position_units": round(metrics["position_units"], 4),
        "invalidation": plan.invalidation,
        "opposing_view": plan.opposing_view,
        "notes": plan.notes,
        "votes": f"{cinfo['bias_votes']}",
        "outcome": "PENDING" if bias != WAIT else "NO_TRADE",
    }
    base_row = {
        **common,
        "source": "BASELINE",
        "model": "rule",
        "selected_style": "n/a",
        "strategy_used": "Baseline: HTF EMA50 trend + ATR bracket",
        "market_regime": "",
        "bias": base["bias"],
        "decision": "TRADE" if base["bias"] != WAIT else "WAIT",
        "entry_type": "MARKET" if base["bias"] != WAIT else "",
        "entry": base["entry"],
        "sl": base["sl"],
        "tp1": base["tp1"],
        "tp2": base["tp2"],
        "rr_tp1": round(base_m["rr_tp1"], 2),
        "rr_tp2": round(base_m["rr_tp2"], 2),
        "dollar_risk": round(base_m["dollar_risk"], 2),
        "position_units": round(base_m["position_units"], 4),
        "notes": base["reason"],
        "outcome": "PENDING" if base["bias"] != WAIT else "NO_TRADE",
    }
    append_rows([ai_row, base_row])

    return {
        "run_id": run_id,
        "snap": snap,
        "plan": plan,
        "bias": bias,
        "decision": decision,
        "reasons": reasons,
        "warnings": check.warnings,
        "res": res,
        "metrics": metrics,
        "cinfo": cinfo,
        "runs": runs,
        "model": chosen["model"],
        "base": base,
        "level_labels": level_labels,
        "override_note": override_note,
        "style_pref": S.style_pref,
        "taken": False,
        "made_at": ts,
    }


def _on_take(run_id: str) -> None:
    mark_taken(run_id)
    if "analysis" in st.session_state:
        st.session_state["analysis"]["taken"] = True


def level_text(price: float, level_id: str, labels: dict, decimals: int) -> str:
    lab = labels.get(level_id.strip().upper())
    return f"{price:.{decimals}f}" + (f"  ({level_id.upper()}: {lab})" if lab else "")


def render_analysis(S, a: dict) -> None:
    snap, plan, res, m = a["snap"], a["plan"], a["res"], a["metrics"]
    d = price_decimals(snap.ref_price)
    st.divider()
    st.subheader(f"{snap.symbol}: {a['bias']}")
    st.caption(
        f"Made {a['made_at']} UTC | Regime **{plan.market_regime}** | Strategy **{plan.strategy_used}** | "
        f"Model `{a['model']}` | Live price {snap.ref_price:.{d}f} | ATR({snap.atr_ref_tf}) {snap.atr_ref:.{d}f}"
        + (
            f" | Data age {snap.data_age_min:.0f} min"
            if snap.data_age_min is not None
            else ""
        )
    )

    if a["decision"] == "TRADE":
        st.success(
            "Passed every filter. This is a candidate, not advice. Paper trade it until the journal says otherwise."
        )
    elif a["decision"] == "REJECTED":
        st.error(
            "REJECTED, do not trade this:\n\n"
            + "\n".join(f"- {r}" for r in a["reasons"])
        )
    else:
        st.info("The model's call is NO SETUP / WAIT. Waiting is a valid result.")
    for w in a["warnings"]:
        st.warning(w)
    if a["override_note"]:
        st.info(f"Strategy choice note: {a['override_note']}")

    if a["bias"] != WAIT:
        lab = a["level_labels"]
        p = plan  # the chosen run's plan (bias != WAIT implies consensus picked a run)

        def lbl(level_id: str) -> str:
            name = lab.get(level_id.strip().upper(), "")
            return f"{level_id.strip().upper()}: {name}" if name else level_id

        entry_src = (
            "at current price" if res.entry_type == "MARKET" else lbl(p.entry_level_id)
        )
        tp2_txt = level_text(res.tp2, p.tp2_level_id, lab, d) if res.tp2 > 0 else "none"
        st.markdown(
            f"**Entry ({res.entry_type.lower()}):** {res.entry:.{d}f} ({entry_src})  \n"
            f"**Stop:** {res.sl:.{d}f} (beyond {lbl(p.stop_level_id)}, plus ATR buffer)  \n"
            f"**TP1:** {level_text(res.tp1, p.tp1_level_id, lab, d)}  \n"
            f"**TP2:** {tp2_txt}  \n"
            f"**R:R (TP1 / TP2):** 1:{m['rr_tp1']:.2f} / 1:{m['rr_tp2']:.2f}  \n"
            f"**Invalidation:** {p.invalidation}"
        )
        st.markdown("### Position sizing")
        if a["decision"] == "TRADE" and m["valid_trade"]:
            st.markdown(
                f"**Risk:** ${m['dollar_risk']:.2f} ({S.risk_pct:.2f}% of ${S.balance:,.2f})  \n"
                f"**Stop distance:** {m['risk_per_unit']:.{d}f} ({m['risk_per_unit'] / snap.atr_ref:.2f} ATR)  \n"
                f"**Position size:** {m['position_units']:.4f} units, notional about ${m['notional']:,.2f}  \n"
                "*Check your broker's contract size / pip value / lot step before using this number.*"
            )
            if a["taken"]:
                st.success(
                    "Marked as taken. It now counts toward your open-trade and daily-loss limits."
                )
            else:
                st.button(
                    "✅ I took this trade",
                    on_click=_on_take,
                    args=(a["run_id"],),
                    key=f"take_{a['run_id']}",
                )
        else:
            st.caption(
                "Position size is hidden because the plan did not pass the filters."
            )

    with st.expander(f"Model runs ({a['cinfo']['n']}) and agreement"):
        st.write(
            f"Direction votes: {a['cinfo']['bias_votes']} (need {a['cinfo']['needed']} to agree). "
            + (a["cinfo"]["reason"] or "Runs agreed.")
        )
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "model": r["model"],
                        "bias": r["bias"],
                        "stop": r["stop_id"],
                        "tp1": r["tp1_id"],
                        "regime": r["plan"].market_regime,
                    }
                    for r in a["runs"]
                ]
            ),
            hide_index=True,
        )

    st.markdown("### Opposing view (devil's advocate)")
    st.warning(plan.opposing_view)
    st.markdown("### Notes")
    st.write(plan.notes)

    with st.expander("Baseline rule for comparison (also logged and graded)"):
        b = a["base"]
        if b["bias"] == WAIT:
            st.write(f"Baseline: NO TRADE ({b['reason']}).")
        else:
            st.write(
                f"Baseline: {b['bias']} at market {b['entry']:.{d}f}, stop {b['sl']:.{d}f}, "
                f"TP1 {b['tp1']:.{d}f}, TP2 {b['tp2']:.{d}f}. {b['reason']}."
            )
    with st.expander("Candidate levels the AI could choose from"):
        st.dataframe(
            pd.DataFrame(
                [
                    {"id": lv.id, "price": round(lv.price, d), "what": lv.label}
                    for lv in snap.levels
                ]
            ),
            hide_index=True,
        )


# ==============================================================================
# 7. STREAMLIT UI
# ==============================================================================


def sidebar_settings() -> SimpleNamespace:
    with st.sidebar:
        st.header("Instrument")
        symbol = st.text_input(
            "Symbol", placeholder="e.g. BTC-USD, EURUSD=X, GC=F, AAPL"
        )
        tf_choice = st.selectbox("Timeframes (highest → lowest)", list(TF_PRESETS))
        style = st.selectbox(
            "Preferred strategy (AI may override)", [AUTO] + STRATEGIES
        )
        notes = st.text_area(
            "Extra context", placeholder="e.g. London session, waiting for pullback..."
        )
        news_flag = st.checkbox(
            "High-impact news within the next hour",
            help="Check your economic calendar yourself. If ticked, no new trade is allowed.",
        )

        st.divider()
        st.header("AI runs")
        votes = st.slider(
            "Runs per analysis (majority vote)",
            1,
            5,
            3,
            help="A trade needs a majority on direction AND on the same stop/TP1 level. More runs use more API quota.",
        )

        st.divider()
        st.header("Account & risk")
        balance = st.number_input(
            "Account balance ($)", min_value=10.0, value=10000.0, step=100.0
        )
        risk_pct = st.number_input(
            "Risk per trade (%)",
            min_value=0.1,
            max_value=2.0,
            value=0.5,
            step=0.1,
            help="Capped at 2%. Keep it small while the system is unproven.",
        )
        min_rr = st.number_input(
            "Minimum R:R to TP1", min_value=0.5, max_value=10.0, value=1.5, step=0.1
        )
        cost_pct = st.number_input(
            "Round-trip cost (% of price)",
            min_value=0.0,
            max_value=2.0,
            value=0.02,
            step=0.01,
            help="Spread + fees + slippage. Subtracted from every graded trade.",
        )
        max_open = st.number_input(
            "Max open trades", min_value=1, max_value=10, value=2, step=1
        )
        max_daily_loss_r = st.number_input(
            "Max daily loss (R)", min_value=0.5, max_value=10.0, value=2.0, step=0.5
        )

        with st.expander("Advanced filters & grading"):
            min_stop_atr = st.number_input("Min stop (ATR)", 0.1, 3.0, 0.5, 0.1)
            max_stop_atr = st.number_input("Max stop (ATR)", 0.5, 10.0, 3.0, 0.5)
            max_entry_dist = st.number_input(
                "Max entry distance from price (ATR)", 0.1, 5.0, 1.0, 0.1
            )
            stop_buffer = st.number_input(
                "Stop buffer beyond level (ATR)", 0.0, 1.0, 0.25, 0.05
            )
            expiry_bars = st.number_input(
                "Cancel unfilled orders after (15m bars)", 4, 200, 32, 4
            )
            tp1_fraction = st.slider(
                "Share of position closed at TP1",
                0.0,
                1.0,
                0.5,
                0.1,
                help="The rest moves to breakeven and runs to TP2.",
            )

    return SimpleNamespace(
        symbol=symbol.strip().upper(),
        tfs=TF_PRESETS[tf_choice],
        style=style,
        style_pref=None if style == AUTO else style,
        notes=notes,
        news=news_flag,
        votes=votes,
        balance=balance,
        risk_pct=risk_pct,
        cost_pct=cost_pct,
        max_open=int(max_open),
        max_daily_loss_r=max_daily_loss_r,
        filters=Filters(
            min_rr, min_stop_atr, max_stop_atr, max_entry_dist, stop_buffer
        ),
        gparams=GradeParams(int(expiry_bars), tp1_fraction),
    )


def main() -> None:
    st.set_page_config(page_title="Trade Analyzer", layout="wide")
    st.title("📊 Multi-Timeframe Trade Analyzer")
    st.caption(
        "Python pulls the candles and computes the levels. The AI only chooses among them. "
        "Python then filters, sizes, logs and grades every call."
    )
    S = sidebar_settings()

    tab_analyze, tab_journal = st.tabs(["🔍 Analyzer", "📓 Journal & Self-Test"])

    with tab_analyze:
        with st.expander("Optional: add screenshots with your own markup"):
            files = st.file_uploader(
                "Screenshots",
                type=["png", "jpg", "jpeg", "webp"],
                accept_multiple_files=True,
            )
            images: list[tuple[str, Image.Image]] = []
            for i, f in enumerate(files or []):
                tf_label = st.text_input(
                    f"Timeframe for {f.name}",
                    key=f"tf_{i}_{f.name}",
                    placeholder="e.g. 1H",
                )
                images.append((tf_label or f"image {i + 1}", Image.open(f)))
            if images:
                st.caption(
                    "Screenshots are context only. Levels still come from the candidate list."
                )

        if st.button("Analyze", type="primary"):
            if not S.symbol:
                st.error("Enter a symbol first.")
            elif not (
                os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            ):
                st.error(
                    "GEMINI_API_KEY not found. Set it in your terminal or .env file."
                )
            else:
                try:
                    with st.spinner(
                        "Fetching candles, computing levels, asking the model, checking risk..."
                    ):
                        st.session_state["analysis"] = run_analysis(S, images)
                except Exception as e:
                    st.session_state.pop("analysis", None)
                    st.error(f"Analysis failed: {type(e).__name__}: {e}")

        a = st.session_state.get("analysis")
        if a:
            if "error" in a:
                st.error(a["error"])
            else:
                render_analysis(S, a)

    with tab_journal:
        jdf = load_journal()
        if jdf.empty:
            st.info("Nothing logged yet. Run an analysis first.")
        else:
            if st.button("Run post-trade market check", type="primary"):
                with st.spinner(
                    "Grading logged setups against the candles that followed..."
                ):
                    jdf, rep = grade_journal(jdf, fetch_grading_bars, S.gparams)
                    save_journal(jdf)
                st.session_state["last_eval_report"] = rep
                st.rerun()
            if "last_eval_report" in st.session_state:
                r = st.session_state["last_eval_report"]
                st.success(
                    f"Grading done. Updated {r['updated']} | wins {r['wins']} | losses {r['losses']} | "
                    f"open {r['open']} | waiting to fill {r['unfilled']}"
                )
            st.caption(
                "Grade at least weekly: free 15-minute history only goes back about 60 days, "
                "after which old setups become ungradeable (DATA_EXPIRED)."
            )

            closed = closed_trades(jdf)
            ai_pass = closed[
                (closed["source"] == "AI") & (closed["decision"] == "TRADE")
            ]
            s = summarize(ai_pass)

            st.subheader("AI trades that passed the filters")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Closed trades", s["n"])
            c2.metric(
                "Win rate",
                f"{s['win_rate'] * 100:.1f}%",
                help=f"95% range {s['wr_lo'] * 100:.0f}-{s['wr_hi'] * 100:.0f}%",
            )
            c3.metric("Average R", f"{s['avg_r']:+.2f}")
            c4.metric("Total R", f"{s['total_r']:+.2f}")
            st.progress(
                min(1.0, s["n"] / 30),
                text=f"{s['n']} / 30 closed trades before the numbers mean much",
            )
            st.info(edge_verdict(s))

            st.subheader("AI vs baseline vs filtered-out")
            if closed.empty:
                st.caption(
                    "No closed trades yet. Run the market check once setups have played out."
                )
            else:
                st.dataframe(
                    bucket_table(closed, ["source", "decision"]), hide_index=True
                )
                st.caption(
                    "If the AI's 'TRADE' row does not beat 'BASELINE' over a decent sample, the AI is adding noise. "
                    "If 'REJECTED' does as well as 'TRADE', your filters are not helping."
                )

                ai_dec = jdf[jdf["source"] == "AI"][["run_id", "decision"]].rename(
                    columns={"decision": "AI decision"}
                )
                base_closed = closed[closed["source"] == "BASELINE"].merge(
                    ai_dec, on="run_id", how="left"
                )
                if not base_closed.empty:
                    st.markdown(
                        "**Were the AI's WAIT calls right?** Baseline results grouped by what the AI decided:"
                    )
                    st.dataframe(
                        bucket_table(base_closed, ["AI decision"]), hide_index=True
                    )

                taken = closed[(closed["source"] == "AI") & (closed["taken"] == "YES")]
                if not taken.empty:
                    st.markdown("**Trades you actually took:**")
                    ts_ = summarize(taken)
                    st.write(
                        f"{ts_['n']} closed | win rate {ts_['win_rate'] * 100:.1f}% | avg {ts_['avg_r']:+.2f}R | total {ts_['total_r']:+.2f}R"
                    )

                if not ai_pass.empty:
                    st.subheader("Where the AI is strong or weak")
                    c_l, c_r = st.columns(2)
                    with c_l:
                        st.markdown("**By market regime**")
                        st.dataframe(
                            bucket_table(ai_pass, ["market_regime"]), hide_index=True
                        )
                    with c_r:
                        st.markdown("**By strategy used**")
                        st.dataframe(
                            bucket_table(ai_pass, ["strategy_used"]), hide_index=True
                        )
                    notes_out, skipped = [], []
                    for col in ("market_regime", "strategy_used"):
                        for key, g in ai_pass.groupby(col):
                            gs = summarize(g)
                            if gs["n"] < MIN_BUCKET_N:
                                skipped.append(f"{key} ({gs['n']})")
                            elif gs["avg_r"] < 0:
                                notes_out.append(
                                    f"**{key}**: average {gs['avg_r']:+.2f}R over {gs['n']} trades. "
                                    "Consider forcing NO SETUP in this bucket."
                                )
                    for n_ in notes_out:
                        st.warning(n_)
                    if skipped:
                        st.caption(
                            f"Not interpreted (under {MIN_BUCKET_N} trades): "
                            + ", ".join(skipped)
                        )

            st.subheader("What happened to every signal")
            directional = jdf[jdf["bias"].isin(["LONG", "SHORT"])]
            if not directional.empty:
                st.dataframe(
                    directional.groupby(["source", "outcome"])
                    .size()
                    .rename("count")
                    .reset_index(),
                    hide_index=True,
                )

            st.divider()
            st.subheader("Full journal")
            st.dataframe(jdf)
            st.download_button(
                "Download journal CSV",
                jdf.to_csv(index=False),
                file_name="trade_journal_v2.csv",
            )


if __name__ == "__main__":
    main()

import csv
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st
from google import genai
from google.genai import errors, types
from PIL import Image
from pydantic import BaseModel, Field

JOURNAL_PATH = Path("trade_journal.csv")


# 1. Define strict output schema with regime, opposing view, and numeric levels
class TradePlan(BaseModel):
    pair_and_timeframes: str = Field(
        description="Detected ticker/pair and timeframes shown"
    )
    market_regime: str = Field(
        description="Classify HTF regime as 'TRENDING', 'RANGING / CHOPPY', or 'HIGH-VOLATILITY / NEWS SPIKE'"
    )
    bias: str = Field(description="LONG, SHORT, or NO SETUP / WAIT")
    current_price_read: float = Field(
        description="Approximate current price read from the chart Y-axis (0.0 if unreadable)"
    )
    entry: float = Field(
        description="Numeric entry price level (use 0.0 if bias is NO SETUP / WAIT)"
    )
    sl: float = Field(
        description="Numeric stop-loss price level beyond clear structural invalidation (use 0.0 if NO SETUP / WAIT)"
    )
    tp1: float = Field(
        description="Numeric conservative take-profit target 1 (use 0.0 if NO SETUP / WAIT)"
    )
    tp2: float = Field(
        description="Numeric extended take-profit target 2 (use 0.0 if NO SETUP / WAIT)"
    )
    opposing_view: str = Field(
        description="Devil's advocate: strongest reason this setup could fail or get invalidated (e.g., opposing HTF level, momentum divergence, range top/bottom)"
    )
    invalidation: str = Field(
        description="Exact price condition that cancels this setup"
    )
    notes: str = Field(
        description="HTF structure, LTF trigger, regime suitability, and concise trade notes"
    )


def append_to_journal(row: dict) -> None:
    """Append a single trade analysis record to trade_journal.csv."""
    file_exists = JOURNAL_PATH.exists() and JOURNAL_PATH.stat().st_size > 0
    fieldnames = list(row.keys())
    with JOURNAL_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def compute_risk_metrics(
    bias: str,
    entry: float,
    sl: float,
    tp1: float,
    tp2: float,
    account_balance: float,
    risk_pct: float,
    min_rr: float,
) -> dict:
    """Compute position size, dollar risk, and R:R deterministically in Python."""
    risk_per_unit = abs(entry - sl)
    dollar_risk = account_balance * (risk_pct / 100.0)

    if bias == "NO SETUP / WAIT" or entry <= 0 or sl <= 0 or risk_per_unit == 0:
        return {
            "valid_trade": False,
            "risk_per_unit": 0.0,
            "dollar_risk": dollar_risk,
            "position_units": 0.0,
            "rr_tp1": 0.0,
            "rr_tp2": 0.0,
            "low_rr_warning": False,
        }

    position_units = dollar_risk / risk_per_unit
    reward_tp1 = abs(tp1 - entry) if tp1 > 0 else 0.0
    reward_tp2 = abs(tp2 - entry) if tp2 > 0 else 0.0

    rr_tp1 = (reward_tp1 / risk_per_unit) if reward_tp1 > 0 else 0.0
    rr_tp2 = (reward_tp2 / risk_per_unit) if reward_tp2 > 0 else 0.0

    # Flag if TP1 R:R is below user threshold (when TP1 is provided)
    low_rr_warning = (tp1 > 0) and (rr_tp1 < min_rr)

    return {
        "valid_trade": True,
        "risk_per_unit": risk_per_unit,
        "dollar_risk": dollar_risk,
        "position_units": position_units,
        "rr_tp1": rr_tp1,
        "rr_tp2": rr_tp2,
        "low_rr_warning": low_rr_warning,
    }


# 2. Configure Streamlit UI
st.set_page_config(page_title="Chart Trade Analyzer", layout="wide")
st.title("📊 Multi-Timeframe Chart Analyzer")
st.caption(
    "Upload TradingView screenshots from highest timeframe to lowest (e.g., 4H → 1H → 15M)."
)

with st.sidebar:
    st.header("Strategy & Context")
    style = st.selectbox(
        "Trading Style / Strategy Context",
        [
            "Price Action & Market Structure (Support/Resistance, Liquidity)",
            "Smart Money Concepts (Order Blocks, FVG, BOS/CHoCH)",
            "Trend Following (EMA Pullbacks & Breakouts)",
            "Indicator-Based (Use visible indicators on chart)",
        ],
    )
    extra_notes = st.text_area(
        "Extra Context (Price, ATR, Session)",
        placeholder="e.g., XAUUSD, current ~2642.5, 1H ATR ~8.4, London session...",
    )

    st.divider()
    st.header("Risk & Position Sizing")
    account_balance = st.number_input(
        "Account Balance ($)",
        min_value=10.0,
        value=10000.0,
        step=100.0,
    )
    risk_pct = st.number_input(
        "Risk Per Trade (%)",
        min_value=0.1,
        max_value=10.0,
        value=1.0,
        step=0.1,
    )
    min_rr = st.number_input(
        "Minimum R:R Threshold (TP1)",
        min_value=0.5,
        max_value=10.0,
        value=1.5,
        step=0.1,
    )

uploaded_files = st.file_uploader(
    "Drop TradingView Screenshots Here (4H, 1H, 15M...)",
    type=["png", "jpg", "jpeg", "webp"],
    accept_multiple_files=True,
)

if uploaded_files:
    cols = st.columns(len(uploaded_files))
    images = []
    for idx, file in enumerate(uploaded_files):
        img = Image.open(file)
        images.append(img)
        with cols[idx]:
            st.image(
                img, caption=f"Chart {idx + 1}: {file.name}", use_container_width=True
            )

    if st.button("Analyze Charts", type="primary", use_container_width=True):
        if not os.environ.get("GEMINI_API_KEY"):
            st.error(
                "GEMINI_API_KEY environment variable not found. Set it in your terminal and restart."
            )
        else:
            with st.spinner("Detecting market regime, levels, and opposing risks..."):
                client = genai.Client()

                prompt = f"""
                You are a disciplined technical chart analyst. Analyze the attached TradingView screenshots
                in sequence from highest timeframe to lowest timeframe.

                Focus framework: {style}
                Additional user context (may include exact current price, ATR, or session):
                {extra_notes if extra_notes else 'None'}

                Rules:
                1. Read price levels carefully from the right-hand Y-axis or any user-provided price/ATR notes.
                2. First classify the higher-timeframe market regime: TRENDING, RANGING / CHOPPY, or HIGH-VOLATILITY / NEWS SPIKE.
                3. Adapt your bias to the regime:
                   - In TRENDING regimes, favor trend-aligned pullbacks/continuations.
                   - In RANGING / CHOPPY regimes, be cautious mid-range; favor range extremes or output 'NO SETUP / WAIT'.
                   - In HIGH-VOLATILITY / NEWS SPIKE regimes or conflicting timeframes, output 'NO SETUP / WAIT'.
                4. Provide numeric prices for entry, sl, tp1, and tp2 (use 0.0 if NO SETUP / WAIT). Place sl beyond structural invalidation.
                5. Always provide a candid opposing_view explaining how this trade could fail.
                """

                models_to_try = [
                    "gemini-3.8-flash",
                    "gemini-3.6-flash",
                    "gemini-3.5-flash-lite",
                    "gemini-2.5-flash",
                ]
                response = None
                used_model = None

                for model_name in models_to_try:
                    try:
                        response = client.models.generate_content(
                            model=model_name,
                            contents=[*images, prompt],
                            config=types.GenerateContentConfig(
                                response_mime_type="application/json",
                                response_schema=TradePlan,
                                temperature=0.2,
                            ),
                        )
                        used_model = model_name
                        break
                    except (errors.ServerError, errors.ClientError) as e:
                        if e.code in (429, 503):
                            time.sleep(2)
                            continue
                        raise

                if response is None:
                    st.error(
                        "All free-tier models hit rate/quota limits or are busy. Check ai.dev/rate-limit or try again shortly."
                    )
                    st.stop()

                plan = TradePlan.model_validate_json(response.text)
                metrics = compute_risk_metrics(
                    bias=plan.bias,
                    entry=plan.entry,
                    sl=plan.sl,
                    tp1=plan.tp1,
                    tp2=plan.tp2,
                    account_balance=account_balance,
                    risk_pct=risk_pct,
                    min_rr=min_rr,
                )

                st.divider()
                st.subheader(f"{plan.pair_and_timeframes} — {plan.bias}")
                st.caption(f"Regime: **{plan.market_regime}** | Model: `{used_model}`")

                if metrics["low_rr_warning"]:
                    st.error(
                        f"Low R:R Warning: TP1 Risk-to-Reward is 1:{metrics['rr_tp1']:.2f}, "
                        f"which is below your {min_rr:.2f} minimum threshold."
                    )

                st.markdown(f"""
                    **entry:** {plan.entry}  
                    **sl:** {plan.sl}  
                    **tp1:** {plan.tp1}  
                    **tp2:** {plan.tp2}  
                    **r:r (tp1 / tp2):** 1:{metrics['rr_tp1']:.2f} / 1:{metrics['rr_tp2']:.2f}  
                    **invalidation:** {plan.invalidation}
                    """)

                st.markdown("### Position Sizing (Python Guardrail)")
                if metrics["valid_trade"]:
                    st.markdown(f"""
                        **risk amount:** ${metrics['dollar_risk']:.2f} ({risk_pct:.2f}% of ${account_balance:.2f})  
                        **stop distance:** {metrics['risk_per_unit']:.5f} price units  
                        **position size:** {metrics['position_units']:.4f} units *(verify contract/pip/lot multiplier for your instrument)*
                        """)
                else:
                    st.info(
                        "Position size not calculated (no active numeric entry/SL trade setup)."
                    )

                st.markdown("### Opposing View (Devil's Advocate)")
                st.warning(plan.opposing_view)

                st.markdown("### Notes")
                st.write(plan.notes)

                # Automatically log to CSV journal
                log_entry = {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(
                        timespec="seconds"
                    ),
                    "model": used_model,
                    "pair_and_timeframes": plan.pair_and_timeframes,
                    "market_regime": plan.market_regime,
                    "bias": plan.bias,
                    "current_price_read": plan.current_price_read,
                    "entry": plan.entry,
                    "sl": plan.sl,
                    "tp1": plan.tp1,
                    "tp2": plan.tp2,
                    "rr_tp1": round(metrics["rr_tp1"], 2),
                    "rr_tp2": round(metrics["rr_tp2"], 2),
                    "dollar_risk": round(metrics["dollar_risk"], 2),
                    "position_units": round(metrics["position_units"], 4),
                    "invalidation": plan.invalidation,
                    "opposing_view": plan.opposing_view,
                    "notes": plan.notes,
                }
                append_to_journal(log_entry)
                st.success(f"Logged to `{JOURNAL_PATH}`")

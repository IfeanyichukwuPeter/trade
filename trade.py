import os
import time
import streamlit as st
from PIL import Image
from pydantic import BaseModel, Field
from google import genai
from google.genai import errors, types

# 1. Define the strict output structure for the Trade Card
class TradePlan(BaseModel):
    pair_and_timeframes: str = Field(description="Detected ticker/pair and timeframes shown")
    bias: str = Field(description="LONG, SHORT, or NO SETUP / WAIT")
    entry: str = Field(description="Entry price or zone")
    sl: str = Field(description="Stop-loss price level")
    tp: str = Field(description="Take-profit price level(s), e.g. TP1: ..., TP2: ...")
    risk_reward: str = Field(description="Estimated Risk-to-Reward ratio, e.g. 1:2.5")
    invalidation: str = Field(description="Condition that cancels the setup")
    notes: str = Field(description="Higher-timeframe context, lower-timeframe trigger, and key observations")

# 2. Configure the Streamlit UI
st.set_page_config(page_title="Chart Trade Analyzer", layout="wide")
st.title("📊 Multi-Timeframe Chart Analyzer")
st.caption("Upload TradingView screenshots in order from highest timeframe to lowest (e.g., 4H → 1H → 15M).")

with st.sidebar:
    st.header("Settings")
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
        "Extra Context (Optional)",
        placeholder="e.g., Gold (XAUUSD), London session, looking for continuation...",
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
            st.image(img, caption=f"Chart {idx + 1}: {file.name}", use_container_width=True)

    if st.button("Analyze Charts", type="primary", use_container_width=True):
        if not os.environ.get("GEMINI_API_KEY"):
            st.error("GEMINI_API_KEY environment variable not found. Set it in your terminal and restart.")
        else:
            with st.spinner("Reading market structure and levels..."):
                client = genai.Client()

                prompt = f"""
                You are an objective technical chart analyst. Analyze the attached TradingView screenshots
                in sequence from higher timeframe to lower timeframe.

                Focus framework: {style}
                Additional user notes: {extra_notes if extra_notes else 'None'}

                Rules:
                1. Read exact price levels carefully from the right-hand Y-axis of each chart.
                2. Anchor directional bias on the highest timeframe chart first, then look for execution levels on the lowest timeframe chart.
                3. Place Stop-Loss beyond clear structural invalidation (swing high/low), never at arbitrary distances.
                4. If timeframes conflict or price is stuck mid-range with poor Risk-to-Reward, set bias to 'NO SETUP / WAIT'.
                """

                models_to_try = ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"]
                response = None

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
                        break
                    except errors.ServerError as e:
                        if e.code == 503:
                            time.sleep(2)
                            continue
                        raise

                if response is None:
                    st.error("All selected models are temporarily busy. Please try again in a moment.")
                    st.stop()

                plan = TradePlan.model_validate_json(response.text)

                st.divider()
                st.subheader(f"{plan.pair_and_timeframes} — {plan.bias}")

                st.markdown(
                    f"""
                    **entry:** {plan.entry}  
                    **sl:** {plan.sl}  
                    **tp:** {plan.tp}  
                    **r:r:** {plan.risk_reward}  
                    **invalidation:** {plan.invalidation}
                    """
                )

                st.markdown("### Notes")
                st.write(plan.notes)
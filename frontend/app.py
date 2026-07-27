import os
import sys
from pathlib import Path
# Add workspace root to sys.path to allow imports starting with 'backend' or 'scripts'
sys.path.append(str(Path(__file__).resolve().parent.parent))

import streamlit as st
import pandas as pd
import requests
import yfinance as yf
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="MarketPulse AI - Prediction Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Backend endpoint
try:
    BACKEND_URL = st.secrets.get("BACKEND_URL", os.getenv("BACKEND_URL", "http://localhost:8000"))
except Exception:
    BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

# Load Custom CSS
def load_css():
    css_file = os.path.join(os.path.dirname(__file__), "styles.css")
    if os.path.exists(css_file):
        with open(css_file, "r") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    else:
        st.markdown("<style>body { background-color: #0d1117; color: white; }</style>", unsafe_allow_html=True)

load_css()

# --- UTILITY FUNCTIONS ---

@st.cache_data(ttl=30)
def fetch_live_tickers():
    """Fetches real-time stock prices."""
    ticker_data = {}
    try:
        response = requests.get(f"{BACKEND_URL}/live-stocks", timeout=8)
        if response.status_code == 200:
            stocks = response.json()
            for s in stocks:
                sym = s["symbol"]
                price = s["price"]
                change = s["change"]
                pct_change = s["pct_change"]
                ticker_data[sym] = {
                    "price": f"{price:,.2f}" if price > 0 else "N/A",
                    "change": f"{'+' if change >= 0 else ''}{change:,.2f}",
                    "pct_change": f"{'+' if change >= 0 else ''}{pct_change:.2f}%",
                    "raw_pct": pct_change,
                    "raw_close": price
                }
            if ticker_data:
                return ticker_data
    except Exception:
        pass
    
    return ticker_data

def get_latest_news_api(keywords=None):
    """Fetches ingested news from the FastAPI backend."""
    try:
        params = {}
        if keywords:
            params["keywords"] = ",".join(keywords)
        response = requests.get(f"{BACKEND_URL}/latest-news", params=params, timeout=15)
        if response.status_code == 200:
            return response.json()
    except Exception:
        pass
    return []

def get_portfolio_api():
    try:
        response = requests.get(f"{BACKEND_URL}/portfolio", timeout=5)
        if response.status_code == 200:
            return response.json()
    except Exception:
        pass
    return []

def add_portfolio_api(symbol, price, qty):
    try:
        payload = {"stock_symbol": symbol, "buy_price": price, "quantity": qty}
        response = requests.post(f"{BACKEND_URL}/portfolio", json=payload, timeout=5)
        if response.status_code == 200:
            return True
    except Exception:
        pass
    return False

def delete_portfolio_api(item_id):
    try:
        response = requests.delete(f"{BACKEND_URL}/portfolio/{item_id}", timeout=5)
        if response.status_code == 200:
            return True
    except Exception:
        pass
    return False

def check_backend_status():
    """Checks the health of the FastAPI backend."""
    try:
        response = requests.get(f"{BACKEND_URL}/health", timeout=10)
        if response.status_code == 200:
            return True, response.json()
    except Exception:
        pass
    return False, {}

def get_market_condition_api():
    try:
        response = requests.get(f"{BACKEND_URL}/market-condition", timeout=25)
        if response.status_code == 200:
            return response.json()
    except Exception:
        pass
    return None

def suggest_stocks_api(theme):
    try:
        response = requests.get(f"{BACKEND_URL}/suggest-stocks?theme={theme}", timeout=15)
        if response.status_code == 200:
            return response.json().get("suggestions", [])
    except Exception:
        pass
    return []

def predict_stock_impact_api(news_text: str, stock_symbol: str, sector: str = "General"):
    """Posts stock prediction request to backend."""
    payload = {
        "news_text": news_text,
        "stock_symbol": stock_symbol,
        "sector": sector
    }
    try:
        response = requests.post(f"{BACKEND_URL}/predict-stock", json=payload, timeout=120)
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Backend API error: {response.json().get('detail')}")
    except Exception as e:
        st.error(f"Could not connect to FastAPI Backend at {BACKEND_URL}. Details: {e}")
    return None

# --- UI HEADER ---
st.markdown("""
    <div style='text-align: center; padding: 20px 0 10px 0;'>
        <h1 class='gradient-title animate-fade-in'>MARKETPULSE AI</h1>
        <p class='animate-fade-in delay-1' style='color: var(--text-secondary); font-size: 1.25rem; font-weight: 300; letter-spacing: 0.05em;'>
            PREDICT TOMORROW'S MARKET TRENDS USING TODAY'S FINANCIAL NEWS
        </p>
    </div>
""", unsafe_allow_html=True)

# --- SIDEBAR NAVIGATION ---
is_online, health_data = check_backend_status()
if is_online:
    st.sidebar.success("🟢 API Backend Connected")
else:
    st.sidebar.error("🔴 Backend Offline")

page = st.sidebar.radio(
    "Select Screen:",
    ["Dashboard & News", "Predict Impact", "Portfolio"]
)

st.sidebar.markdown("---")
st.sidebar.info("MarketPulse AI is an AI-driven decision support tool. It does NOT provide financial advice.")

# --- PAGES IMPLEMENTATION ---

if page == "Dashboard & News":
    st.header("📰 News Feed")
    
    st.write("Select specific topics to fetch relevant market news quickly:")
    
    available_keywords = ["economy", "inflation", "RBI", "Fed", "earnings", "crude oil", "geopolitics", "tariffs", "technology", "banks"]
    selected_keywords = st.multiselect("Topics", available_keywords, default=["economy", "RBI"])
    
    if st.button("🔄 Sync News Feed"):
        if is_online:
            with st.spinner(f"Fetching latest news for {', '.join(selected_keywords)}..."):
                try:
                    response = requests.get(f"{BACKEND_URL}/latest-news?keywords={','.join(selected_keywords)}&limit=15", timeout=20)
                    if response.status_code == 200:
                        st.toast("✅ News feed successfully updated!")
                    else:
                        st.error("Sync error occurred.")
                except Exception as e:
                    st.error(f"Sync failed: {e}")
        else:
            st.warning("Backend offline!")
            
    news_articles = get_latest_news_api(keywords=selected_keywords)
    
    if not news_articles:
        st.info("No news available. Try syncing or check if backend is online.")
    else:
        for idx, art in enumerate(news_articles):
            with st.container():
                st.markdown(f"""
                    <div class="news-card animate-fade-in" style="margin-bottom: 20px; padding: 15px; border-radius: 8px; background: rgba(255,255,255,0.05);">
                        <div style="font-size:0.8rem; color:var(--text-muted);">{art['publication_time']} - {art['source']}</div>
                        <h4 style="margin: 8px 0; font-size:1.2rem; color:var(--text-primary);">{art['headline']}</h4>
                        <p style="color:var(--text-secondary); font-size:0.95rem;">{art['article']}</p>
                        <div style="font-size:0.8rem; color:#38bdf8;">Tags: {art['sectors']} | {art['companies']}</div>
                    </div>
                """, unsafe_allow_html=True)

elif page == "Predict Impact":
    st.header("🔮 Predict Stock-Level Impact")
    
    # 1. Today's Market Condition
    st.subheader("📊 Today's Market Condition")
    market_cond = get_market_condition_api()
    if market_cond:
        color = "#00e676" if "Bullish" in market_cond['summary'] else "#ff1744" if "Bearish" in market_cond['summary'] else "#94a3b8"
        st.markdown(f"""
            <div style="background:rgba(255,255,255,0.05); padding:15px; border-radius:8px; border-left: 5px solid {color}; margin-bottom: 20px;">
                <h4 style="margin:0; color:{color};">{market_cond['summary']}</h4>
            </div>
        """, unsafe_allow_html=True)
        
    # 2. Theme-based Stock Suggestions
    st.subheader("💡 Theme-based Stock Suggestions")
    theme_input = st.text_input("Enter an investment theme (e.g., 'oil', 'condom', 'fmcg', 'auto'):")
    if theme_input:
        suggestions = suggest_stocks_api(theme_input)
        if suggestions:
            st.success(f"Suggested stocks for '{theme_input}': **{', '.join(suggestions)}**")
        else:
            st.warning(f"No specific stocks mapped for '{theme_input}'. Try another theme.")
            
    st.markdown("---")
    
    # 3. Prediction Form
    st.write("Run the full ML pipeline to classify stock-specific news sentiment.")
    with st.form("prediction_form"):
        stock_select = st.selectbox("Target Stock:", ["RELIANCE", "ONGC", "BPCL", "IOC", "ITC", "HUL", "DABUR", "SUNPHARMA", "TCS", "INFY", "WIPRO", "HDFCBANK", "ICICIBANK", "SBIN", "AAPL", "TSLA", "TATAMOTORS", "MARUTI", "MSFT"])
        news_input = st.text_area("Input News Headline / Content (Optional):", placeholder="Leave empty to auto-fetch the latest news for this stock...")
        submit_btn = st.form_submit_button("Predict Stock Movement")
        
    if submit_btn:
        with st.spinner("Analyzing headline sentiment & running model inference..."):
            res = predict_stock_impact_api(news_input, stock_select)
            if res:
                pred_class = res["prediction"]
                color = "#00e676" if pred_class == "UP" else "#ff1744" if pred_class == "DOWN" else "#94a3b8"
                
                st.markdown(f"""
                    <div style="background:rgba(255,255,255,0.05); padding:20px; border-radius:10px; margin-top:20px; border-left: 5px solid {color};">
                        <h4>Analyzed News: <span style="font-weight:normal; color:#94a3b8;">{res['headline']}</span></h4>
                        <h3>Prediction: <span style="color:{color};">{pred_class}</span> (Confidence: {res['confidence_score']}%)</h3>
                        <p><strong>Rationale:</strong> {res['explanation']}</p>
                    </div>
                """, unsafe_allow_html=True)

elif page == "Portfolio":
    st.header("💼 My Portfolio")
    st.write("Track your investments and see live profit/loss based on current market prices.")
    
    portfolio_items = get_portfolio_api()
    
    if portfolio_items:
        df_data = []
        for item in portfolio_items:
            pl_str = "N/A"
            pl_pct_str = ""
            if item['profit_loss'] is not None:
                pl_color = "green" if item['profit_loss'] >= 0 else "red"
                sign = "+" if item['profit_loss'] >= 0 else ""
                pl_str = f"{sign}{item['profit_loss']:,.2f}"
                pl_pct_str = f"({sign}{item['profit_loss_pct']:.2f}%)"
            else:
                pl_color = "gray"
                
            df_data.append({
                "ID": item["id"],
                "Stock": item["stock_symbol"],
                "Buy Price": f"{item['buy_price']:,.2f}",
                "Quantity": item["quantity"],
                "Live Price": f"{item['live_price']:,.2f}" if item['live_price'] else "N/A",
                "Profit/Loss": f"<span style='color:{pl_color}; font-weight:bold;'>{pl_str} {pl_pct_str}</span>"
            })
            
        st.markdown(pd.DataFrame(df_data).to_html(escape=False, index=False), unsafe_allow_html=True)
        
        st.markdown("<br/>", unsafe_allow_html=True)
        del_id = st.text_input("Enter ID of portfolio item to remove:")
        if st.button("Delete Item"):
            if del_id.isdigit():
                if delete_portfolio_api(int(del_id)):
                    st.success("Item deleted!")
                    st.rerun()
                else:
                    st.error("Failed to delete.")
    else:
        st.info("Your portfolio is empty. Add a stock below.")
        
    st.markdown("---")
    st.subheader("Add New Investment")
    with st.form("add_portfolio"):
        new_symbol = st.selectbox("Stock Symbol:", ["RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK", "SBIN", "AAPL", "TSLA", "MSFT"])
        new_price = st.number_input("Average Buy Price:", min_value=0.01, value=100.0, format="%.2f")
        new_qty = st.number_input("Quantity:", min_value=1, value=10, step=1)
        if st.form_submit_button("Add to Portfolio"):
            if add_portfolio_api(new_symbol, new_price, new_qty):
                st.success("Successfully added to portfolio!")
                st.rerun()
            else:
                st.error("Failed to add to portfolio.")

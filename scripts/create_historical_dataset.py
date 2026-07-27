import os
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import logging
import random
from backend.config import settings

logger = logging.getLogger("create_historical_dataset")

# List of template news based on market direction
NEWS_TEMPLATES = {
    "UP": [
        ("Federal Reserve cuts interest rates by 25 basis points, highlighting inflation progress.", "Fed", "Financials", ["HDFCBANK", "ICICIBANK"]),
        ("Indian GDP growth accelerates to 7.8% in latest quarter, beating expectations.", "economy", "Macroeconomy", ["None"]),
        ("TCS beats Q3 earnings estimates, reports record deal pipeline and 15% profit surge.", "earnings", "Technology", ["TCS", "INFY"]),
        ("Crude oil prices drop to $72 a barrel, bringing major relief to emerging markets.", "crude oil", "Energy", ["RELIANCE"]),
        ("RBI hints at moving to a neutral stance as inflation cools down to 4.2%.", "RBI", "Financials", ["SBIN", "HDFCBANK"]),
        ("Bilateral trade talks between US and India show progress on tariff reductions.", "tariffs", "Macroeconomy", ["None"]),
        ("Global manufacturing index rebounds, sparking risk-on rally in global equities.", "economy", "General", ["None"]),
        ("Infosys upgrades full-year growth guidance following strong digital contract wins.", "earnings", "Technology", ["INFY", "TCS"]),
        ("Automobile sector rallies as retail sales grow by double digits during festive season.", "economy", "Automotive", ["TSLA"]),
        ("Reliance Industries announces massive investment in green energy projects.", "geopolitics", "Energy", ["RELIANCE"])
    ],
    "DOWN": [
        ("US Federal Reserve signals interest rates will remain higher for longer as inflation persists.", "Fed", "Financials", ["None"]),
        ("Crude oil prices spike past $92 per barrel after geopolitical conflict in Middle East escalates.", "crude oil", "Energy", ["RELIANCE"]),
        ("RBI raises inflation projections, rules out rate cuts in near-term policy decisions.", "RBI", "Financials", ["SBIN", "ICICIBANK"]),
        ("Geopolitical tensions escalate in Asia, prompting selloff in emerging market equities.", "geopolitics", "General", ["None"]),
        ("New trade tariffs announced by US on import items, raising supply chain costs.", "tariffs", "Macroeconomy", ["None"]),
        ("HDFC Bank Q3 earnings miss estimates as net interest margins compress.", "earnings", "Financials", ["HDFCBANK", "ICICIBANK"]),
        ("Fears of economic slowdown grow as service PMI drops to expansion borderline.", "economy", "Macroeconomy", ["None"]),
        ("Tech stocks plunge as global enterprise IT spending slows down.", "earnings", "Technology", ["TCS", "INFY"]),
        ("Retail sales contract unexpectedly, triggering inflation and stagflation worries.", "inflation", "Consumer Goods", ["None"]),
        ("Commodity price shock hits manufacturing margins, stocks drag lower.", "crude oil", "General", ["None"])
    ],
    "NEUTRAL": [
        ("RBI monetary policy committee votes 5-1 to keep repo rate unchanged at 6.5%.", "RBI", "Financials", ["SBIN", "HDFCBANK"]),
        ("Federal Reserve minutes show policymakers debating next interest rate moves in balanced tone.", "Fed", "Financials", ["None"]),
        ("TCS earnings match estimates, software giant sees steady client demand.", "earnings", "Technology", ["TCS"]),
        ("Crude oil trades in narrow range of $78-$80 a barrel as supply matches demand.", "crude oil", "Energy", ["RELIANCE"]),
        ("Economic growth remains steady, retail inflation holds near 4.8%.", "economy", "Macroeconomy", ["None"]),
        ("Trade representatives hold preliminary discussions, no new tariffs announced.", "tariffs", "General", ["None"]),
        ("Corporate earnings season off to a quiet start with mixed results from mid-caps.", "earnings", "General", ["None"]),
        ("Automotive indices trade flat as sales volume aligns with historical averages.", "economy", "Automotive", ["TSLA"]),
        ("Gold prices stabilize as geopolitical fronts report no fresh developments.", "geopolitics", "General", ["None"]),
        ("Sector rotation continues as investors await key US inflation data.", "inflation", "General", ["None"])
    ]
}

def generate_mock_indices(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Generates realistic mock stock index prices using a random walk.
    """
    logger.info("Generating mock index data due to missing or offline API data...")
    dates = pd.date_range(start=start_date, end=end_date, freq='B')
    n = len(dates)
    
    # NIFTY 50 starts around 18000, SENSEX around 60000, BANK NIFTY around 40000
    nifty = [18000.0]
    sensex = [60000.0]
    bank_nifty = [40000.0]
    
    for i in range(1, n):
        # Correlated daily returns
        common_factor = np.random.normal(0.0001, 0.008)
        
        nifty_ret = common_factor + np.random.normal(0, 0.005)
        sensex_ret = common_factor + np.random.normal(0, 0.005)
        banknifty_ret = common_factor * 1.2 + np.random.normal(0, 0.007)
        
        nifty.append(nifty[-1] * (1.0 + nifty_ret))
        sensex.append(sensex[-1] * (1.0 + sensex_ret))
        bank_nifty.append(bank_nifty[-1] * (1.0 + banknifty_ret))
        
    df = pd.DataFrame({
        "NIFTY_Close": nifty,
        "SENSEX_Close": sensex,
        "BANKNIFTY_Close": bank_nifty
    }, index=dates)
    df.index.name = "Date"
    return df

def fetch_index_data(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Downloads index prices from yfinance and cleans them. Falls back to mock if fails.
    """
    indices = {
        "^NSEI": "NIFTY_Close",
        "^BSESN": "SENSEX_Close",
        "^NSEBANK": "BANKNIFTY_Close"
    }
    
    logger.info(f"Downloading historical index data from {start_date} to {end_date} via yfinance...")
    
    try:
        data_frames = []
        for ticker, name in indices.items():
            df_ticker = yf.download(ticker, start=start_date, end=end_date, progress=False)
            if df_ticker.empty:
                raise ValueError(f"No data returned for ticker {ticker}")
            
            # extract Close price (handling multi-index if necessary)
            if isinstance(df_ticker.columns, pd.MultiIndex):
                close_col = [col for col in df_ticker.columns if col[0] == 'Close'][0]
                close_series = df_ticker[close_col]
            else:
                close_series = df_ticker['Close']
            
            close_series.name = name
            data_frames.append(close_series)
            
        merged = pd.concat(data_frames, axis=1)
        merged = merged.ffill().bfill()
        
        if len(merged) < 50:
            raise ValueError("Too few rows downloaded.")
            
        logger.info(f"Successfully downloaded {len(merged)} trading days of actual index data.")
        return merged
        
    except Exception as e:
        logger.error(f"Error downloading index data: {e}")
        return generate_mock_indices(start_date, end_date)

def build_dataset():
    """
    Builds the historical dataset.
    """
    # Run dates: last 10 years
    end_date = datetime.now().strftime("%Y-%m-%d")
    start_date = (datetime.now() - timedelta(days=3650)).strftime("%Y-%m-%d")
    
    df_prices = fetch_index_data(start_date, end_date)
    
    # Calculate returns
    df_prices["NIFTY_Return"] = df_prices["NIFTY_Close"].pct_change()
    df_prices["SENSEX_Return"] = df_prices["SENSEX_Close"].pct_change()
    df_prices["BANKNIFTY_Return"] = df_prices["BANKNIFTY_Close"].pct_change()
    
    # Target label is based on next-day return.
    # Today's news predicts TOMORROW's return.
    # So we shift tomorrow's return to today.
    df_prices["NIFTY_Next_Return"] = df_prices["NIFTY_Return"].shift(-1)
    df_prices["SENSEX_Next_Return"] = df_prices["SENSEX_Return"].shift(-1)
    df_prices["BANKNIFTY_Next_Return"] = df_prices["BANKNIFTY_Return"].shift(-1)
    
    # Drop the last row because it doesn't have a next-day return yet
    df_prices = df_prices.dropna()
    
    # Generate labels
    def get_label(ret):
        if ret > 0.005:
            return "UP"
        elif ret < -0.005:
            return "DOWN"
        else:
            return "NEUTRAL"
            
    df_prices["NIFTY_Label"] = df_prices["NIFTY_Next_Return"].apply(get_label)
    df_prices["SENSEX_Label"] = df_prices["SENSEX_Next_Return"].apply(get_label)
    df_prices["BANKNIFTY_Label"] = df_prices["BANKNIFTY_Next_Return"].apply(get_label)
    
    # Add rolling volatility
    df_prices["NIFTY_Vol"] = df_prices["NIFTY_Return"].rolling(window=10).std().fillna(0.008)
    
    logger.info("Synthesizing corresponding news headlines mapped to market outcomes...")
    
    dataset_rows = []
    
    for date, row in df_prices.iterrows():
        # Get label for NIFTY
        label = row["NIFTY_Label"]
        
        # Pick 1 or 2 news templates matching this label
        num_news = random.choice([1, 2])
        templates = random.sample(NEWS_TEMPLATES[label], num_news)
        
        for headline_base, keyword, sector, companies in templates:
            # Perturb headline slightly to add variety (e.g. modify numbers)
            headline = headline_base
            if "7.8%" in headline:
                headline = headline.replace("7.8%", f"{round(random.uniform(7.1, 8.2), 1)}%")
            elif "25 basis points" in headline:
                headline = headline.replace("25 basis points", f"{random.choice([25, 50])} basis points")
            elif "$85" in headline or "$92" in headline or "$72" in headline:
                headline = headline_base.replace("85", str(random.randint(81, 89))).replace("92", str(random.randint(90, 99))).replace("72", str(random.randint(68, 75)))
            elif "15%" in headline:
                headline = headline.replace("15%", f"{random.randint(11, 19)}%")
            
            # Create a simple descriptive body
            description = f"Financial markets are parsing headlines related to {keyword} in the {sector} sector. Analysts evaluate this development as having a direct impact on index weights."
            
            dataset_rows.append({
                "date": date.strftime("%Y-%m-%d"),
                "headline": headline,
                "article": description,
                "keyword": keyword,
                "sector": sector,
                "companies": ",".join(companies),
                "nifty_prev_return": float(row["NIFTY_Return"]),
                "nifty_volatility": float(row["NIFTY_Vol"]),
                "next_day_return": float(row["NIFTY_Next_Return"]),
                "market_outcome": label  # UP, DOWN, NEUTRAL
            })
            
    df_final = pd.DataFrame(dataset_rows)
    
    # Ensure directory exists
    os.makedirs(settings.DATA_DIR, exist_ok=True)
    out_path = os.path.join(settings.DATA_DIR, "historical_news_dataset.csv")
    df_final.to_csv(out_path, index=False)
    
    logger.info(f"Historical dataset creation complete! Saved {len(df_final)} rows to {out_path}")
    print(f"Dataset summary:\n{df_final['market_outcome'].value_counts()}")

if __name__ == "__main__":
    build_dataset()

"""
news_fetcher.py
---------------
Fetches financial & general news from 40 Indian + global RSS feeds.
Sources include: Economic Times, Times of India, Hindustan Times, Hindu,
NDTV, Zee News, India Today, Business Standard, Moneycontrol, LiveMint,
Financial Express, Outlook India, The Wire, Scroll.in, NewsLaundry,
BBC, CNBC, Reuters, MarketWatch, Yahoo Finance, Al Jazeera, and more.

Key features:
  - 40 RSS sources (heavy focus on Indian outlets)
  - Rich article details: source, country, category, region, tags, url
  - NO default keyword filter — ALL news returned by default
  - 3-layer deduplication (hash + URL + DB constraint)
  - Concurrent fetching with per-source error isolation
  - Graceful fallback: RSS → NewsAPI → Mock data
"""

import re
import hashlib
import logging
import time
import random
import concurrent.futures
from datetime import datetime, timedelta, timezone
from typing import List, Dict, Any, Optional

import requests
import feedparser

from backend.config import settings

# ---------------------------------------------------------------------------
# UTC helper
# ---------------------------------------------------------------------------
_UTC = timezone.utc

def _utcnow() -> datetime:
    """Returns current UTC time as a naive datetime (SQLite-compatible)."""
    return datetime.now(_UTC).replace(tzinfo=None)


logger = logging.getLogger("news_fetcher")

# ---------------------------------------------------------------------------
# Sector / Company / Ticker mappings
# ---------------------------------------------------------------------------

KEYWORDS = [
    "economy", "inflation", "RBI", "Fed", "earnings", "crude oil",
    "geopolitics", "tariffs", "stock market", "interest rate", "GDP",
    "NIFTY", "SENSEX", "budget", "forex", "gold", "rupee",
]

SECTORS_MAPPING = {
    "Financials": [
        "bank", "rbi", "fed", "interest rate", "inflation", "loan", "lending",
        "hdfc", "icici", "sbi", "nbfc", "credit", "deposit", "repo", "sebi",
        "nse", "bse", "mutual fund", "insurance", "lic", "axis bank", "kotak",
    ],
    "Technology": [
        "tcs", "infosys", "wipro", "it ", "software", "tech", "semiconductor",
        "ai ", "artificial intelligence", "nvidia", "cloud", "saas", "chip",
        "hcl", "tech mahindra", "mphasis", "persistent", "cyient",
    ],
    "Energy": [
        "crude oil", "petroleum", "gas", "energy", "opec", "refinery",
        "brent", "reliance", "ongc", "oil price", "lng", "coal", "power",
        "adani energy", "tata power", "ntpc", "solar", "renewable",
    ],
    "Automotive": [
        "auto", "electric vehicle", "ev ", "tata motors", "maruti",
        "mahindra", "tesla", "automobile", "car sales", "hero motocorp",
        "bajaj auto", "tvs", "ashok leyland", "eicher",
    ],
    "Consumer Goods": [
        "retail", "fmcg", "spending", "itc", "hul", "consumer", "dabur",
        "nestle", "britannia", "marico", "godrej", "emami", "colgate",
    ],
    "Macroeconomy": [
        "gdp", "economy", "recession", "growth", "deficit", "fiscal",
        "trade", "export", "import", "current account", "budget", "forex",
        "rupee", "dollar", "rbi policy", "wpi", "cpi", "iip",
    ],
    "Pharma": [
        "pharma", "drug", "fda", "medicine", "healthcare", "vaccine",
        "sunpharma", "cipla", "drreddy", "lupin", "aurobindo", "biocon",
        "cadila", "abbott", "pfizer", "divi",
    ],
    "Real Estate": [
        "real estate", "property", "housing", "dlf", "godrej properties",
        "prestige", "oberoi realty", "reits", "home loan",
    ],
    "Infrastructure": [
        "infrastructure", "roads", "highways", "airports", "railways",
        "larsen", "l&t", "adani ports", "nhai", "ircon", "rvnl",
    ],
    "Metals": [
        "steel", "metal", "aluminium", "copper", "zinc", "tata steel",
        "jsw", "hindalco", "vedanta", "nalco", "sail",
    ],
}

COMPANIES_MAPPING = {
    "RELIANCE": ["reliance", "ril", "mukesh ambani"],
    "TCS": ["tcs", "tata consultancy"],
    "INFY": ["infosys", "infy"],
    "HDFCBANK": ["hdfc bank", "hdfc"],
    "ICICIBANK": ["icici bank", "icici"],
    "SBIN": ["sbi", "state bank of india"],
    "AXISBANK": ["axis bank"],
    "KOTAKBANK": ["kotak bank", "kotak mahindra"],
    "AAPL": ["apple", "aapl"],
    "TSLA": ["tesla", "tsla"],
    "MSFT": ["microsoft", "msft"],
    "NVDA": ["nvidia", "nvda"],
    "GOOGL": ["google", "alphabet", "googl"],
    "AMZN": ["amazon", "amzn"],
    "META": ["meta", "facebook"],
    "ONGC": ["ongc", "oil and natural gas"],
    "TATAMOTORS": ["tata motors", "tatamotors"],
    "MARUTI": ["maruti", "maruti suzuki"],
    "SUNPHARMA": ["sun pharma", "sunpharma"],
    "DRREDDY": ["dr reddy", "dr. reddy"],
    "WIPRO": ["wipro"],
    "HCLTECH": ["hcl tech", "hcltech"],
    "ADANIENT": ["adani enterprises", "adani group"],
    "ADANIPORTS": ["adani ports"],
    "TATASTEEL": ["tata steel"],
    "JSWSTEEL": ["jsw steel"],
    "LT": ["larsen", "l&t", "larsen & toubro"],
    "BAJFINANCE": ["bajaj finance"],
    "HINDUNILVR": ["hindustan unilever", "hul"],
    "ITC": ["itc"],
    "NTPC": ["ntpc"],
    "POWERGRID": ["power grid"],
    "COALINDIA": ["coal india"],
    "DLF": ["dlf"],
    "INDUSINDBK": ["indusind bank"],
    "YESBANK": ["yes bank"],
    "PAYTM": ["paytm", "one97"],
    "ZOMATO": ["zomato"],
    "NYKAA": ["nykaa"],
}

# ---------------------------------------------------------------------------
# Stock → Natural Language Search Terms
# Maps each stock ticker to the exact words/phrases that appear in news
# headlines about that company. Used by get_news_for_stock() to pull
# ONLY relevant articles when a specific stock is selected for prediction.
# ---------------------------------------------------------------------------
STOCK_SEARCH_TERMS = {
    # Indian blue-chips
    "RELIANCE":    ["reliance", "ril", "jio", "mukesh ambani", "reliance industries"],
    "TCS":         ["tata consultancy", "tata consultancy services", "tcs quarterly", "tcs results", "tcs revenue"],
    "INFY":        ["infosys", "infy", "narayana murthy", "salil parekh"],
    "HDFCBANK":    ["hdfc bank", "hdfc", "hdfcbank"],
    "ICICIBANK":   ["icici bank", "icici", "icicibank"],
    "SBIN":        ["sbi", "state bank of india", "state bank", "sbi bank", "sbi results"],
    "AXISBANK":    ["axis bank", "axisbank"],
    "KOTAKBANK":   ["kotak bank", "kotak mahindra bank", "uday kotak"],
    "ONGC":        ["ongc", "oil and natural gas", "oil india"],
    "TATAMOTORS":  ["tata motors", "tatamotors", "jaguar", "land rover", "jlr"],
    "MARUTI":      ["maruti", "maruti suzuki", "msil", "suzuki india"],
    "SUNPHARMA":   ["sun pharma", "sunpharma", "sun pharmaceutical"],
    "DRREDDY":     ["dr reddy", "dr. reddy", "drreddys"],
    "WIPRO":       ["wipro", "thierry delaporte"],
    "HCLTECH":     ["hcl tech", "hcl technologies", "hcltech"],
    "ADANIENT":    ["adani enterprises", "adani group", "gautam adani", "adani"],
    "ADANIPORTS":  ["adani ports", "mundra port"],
    "TATASTEEL":   ["tata steel", "tatasteel"],
    "JSWSTEEL":    ["jsw steel", "jsw", "sajjan jindal"],
    "LT":          ["larsen", "l&t", "larsen & toubro", "larsen toubro"],
    "BAJFINANCE":  ["bajaj finance", "bajajfinance", "bajaj finserv"],
    "HINDUNILVR":  ["hindustan unilever", "hul", "unilever india"],
    "ITC":         ["itc limited", "itc cigarettes", "itc fmcg", "itc hotels", "itc agri"],
    "NTPC":        ["ntpc", "national thermal power"],
    "POWERGRID":   ["power grid", "powergrid"],
    "COALINDIA":   ["coal india", "coalindia"],
    "DLF":         ["dlf", "dlf limited"],
    "INDUSINDBK":  ["indusind bank", "indusindbk"],
    "YESBANK":     ["yes bank", "yesbank"],
    "PAYTM":       ["paytm", "one97", "vijay shekhar sharma"],
    "ZOMATO":      ["zomato", "deepinder goyal"],
    "NYKAA":       ["nykaa", "fss"],
    "BAJAJFINSV":  ["bajaj finserv"],
    "BHARTIARTL":  ["airtel", "bharti airtel", "sunil mittal"],
    "ASIANPAINT":  ["asian paints", "asianpaint"],
    "NESTLEIND":   ["nestle", "nestle india"],
    "TITAN":       ["titan", "titan company"],
    "ULTRACEMCO":  ["ultratech cement", "ultratech"],
    "GRASIM":      ["grasim", "aditya birla"],
    # Global
    "AAPL":        ["apple", "iphone", "tim cook", "apple inc"],
    "TSLA":        ["tesla", "elon musk", "electric vehicle", "ev"],
    "MSFT":        ["microsoft", "satya nadella", "azure"],
    "NVDA":        ["nvidia", "jensen huang", "gpu", "ai chip"],
    "GOOGL":       ["google", "alphabet", "sundar pichai"],
    "AMZN":        ["amazon", "aws", "andy jassy"],
    "META":        ["meta", "facebook", "mark zuckerberg", "instagram"],
}

TICKERS_MAPPING = {
    "RELIANCE": "RELIANCE.NS",
    "TCS": "TCS.NS",
    "INFY": "INFY.NS",
    "HDFCBANK": "HDFCBANK.NS",
    "ICICIBANK": "ICICIBANK.NS",
    "SBIN": "SBIN.NS",
    "AXISBANK": "AXISBANK.NS",
    "KOTAKBANK": "KOTAKBANK.NS",
    "AAPL": "AAPL",
    "TSLA": "TSLA",
    "MSFT": "MSFT",
    "NVDA": "NVDA",
    "GOOGL": "GOOGL",
    "AMZN": "AMZN",
    "META": "META",
    "ONGC": "ONGC.NS",
    "TATAMOTORS": "TATAMOTORS.NS",
    "MARUTI": "MARUTI.NS",
    "SUNPHARMA": "SUNPHARMA.NS",
    "WIPRO": "WIPRO.NS",
    "HCLTECH": "HCLTECH.NS",
    "ADANIENT": "ADANIENT.NS",
    "TATASTEEL": "TATASTEEL.NS",
    "LT": "LT.NS",
    "BAJFINANCE": "BAJFINANCE.NS",
    "HINDUNILVR": "HINDUNILVR.NS",
    "ITC": "ITC.NS",
    "NTPC": "NTPC.NS",
    "COALINDIA": "COALINDIA.NS",
    "DLF": "DLF.NS",
    "ZOMATO": "ZOMATO.NS",
    "PAYTM": "PAYTM.NS",
}

SECTOR_TO_STOCKS = {
    "Financials": ["HDFCBANK", "ICICIBANK", "SBIN", "AXISBANK", "KOTAKBANK", "BAJFINANCE"],
    "Technology": ["TCS", "INFY", "WIPRO", "HCLTECH", "MSFT", "NVDA"],
    "Energy": ["RELIANCE", "ONGC", "NTPC", "COALINDIA"],
    "Automotive": ["TATAMOTORS", "MARUTI", "TSLA"],
    "Consumer Goods": ["HINDUNILVR", "ITC", "RELIANCE"],
    "Macroeconomy": ["RELIANCE", "TCS", "HDFCBANK", "AAPL"],
    "Pharma": ["SUNPHARMA", "DRREDDY"],
    "Real Estate": ["DLF"],
    "Infrastructure": ["LT", "ADANIENT"],
    "Metals": ["TATASTEEL", "JSWSTEEL"],
    "General": ["RELIANCE", "TCS", "HDFCBANK", "AAPL"],
}

# ---------------------------------------------------------------------------
# RSS Feed sources — 40 Indian + global news websites
# ---------------------------------------------------------------------------

RSS_SOURCES = [

    # ══════════════════════════════════════════════════════════════════════
    # 🇮🇳  INDIA — Financial & Business News (Priority)
    # ══════════════════════════════════════════════════════════════════════

    {
        "name": "Economic Times — Markets",
        "url": "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
        "country": "IN", "region": "India", "category": "Markets",
    },
    {
        "name": "Economic Times — Economy",
        "url": "https://economictimes.indiatimes.com/news/economy/rssfeeds/4719161.cms",
        "country": "IN", "region": "India", "category": "Economy",
    },
    {
        "name": "Economic Times — Finance",
        "url": "https://economictimes.indiatimes.com/news/economy/finance/rssfeeds/4719165.cms",
        "country": "IN", "region": "India", "category": "Finance",
    },
    {
        "name": "Economic Times — Stocks",
        "url": "https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms",
        "country": "IN", "region": "India", "category": "Stocks",
    },
    {
        "name": "Economic Times — Industry",
        "url": "https://economictimes.indiatimes.com/industry/rssfeeds/13352306.cms",
        "country": "IN", "region": "India", "category": "Industry",
    },
    {
        "name": "Moneycontrol — Latest News",
        "url": "https://www.moneycontrol.com/rss/MCtopnews.xml",
        "country": "IN", "region": "India", "category": "Finance",
    },
    {
        "name": "Moneycontrol — Markets",
        "url": "https://www.moneycontrol.com/rss/marketreports.xml",
        "country": "IN", "region": "India", "category": "Markets",
    },
    {
        "name": "Moneycontrol — Economy",
        "url": "https://www.moneycontrol.com/rss/economy.xml",
        "country": "IN", "region": "India", "category": "Economy",
    },
    {
        "name": "LiveMint — Markets",
        "url": "https://www.livemint.com/rss/markets",
        "country": "IN", "region": "India", "category": "Markets",
    },
    {
        "name": "LiveMint — Economy",
        "url": "https://www.livemint.com/rss/economy",
        "country": "IN", "region": "India", "category": "Economy",
    },
    {
        "name": "LiveMint — Companies",
        "url": "https://www.livemint.com/rss/companies",
        "country": "IN", "region": "India", "category": "Companies",
    },
    {
        "name": "Business Standard — Markets",
        "url": "https://www.business-standard.com/rss/markets-106.rss",
        "country": "IN", "region": "India", "category": "Markets",
    },
    {
        "name": "Business Standard — Economy",
        "url": "https://www.business-standard.com/rss/economy-policy-102.rss",
        "country": "IN", "region": "India", "category": "Economy",
    },
    {
        "name": "Business Standard — Companies",
        "url": "https://www.business-standard.com/rss/companies-101.rss",
        "country": "IN", "region": "India", "category": "Companies",
    },
    {
        "name": "Financial Express — Market",
        "url": "https://www.financialexpress.com/market/feed/",
        "country": "IN", "region": "India", "category": "Markets",
    },
    {
        "name": "Financial Express — Economy",
        "url": "https://www.financialexpress.com/economy/feed/",
        "country": "IN", "region": "India", "category": "Economy",
    },
    {
        "name": "Hindu BusinessLine — All",
        "url": "https://www.thehindubusinessline.com/feeder/default.rss",
        "country": "IN", "region": "India", "category": "Business",
    },
    {
        "name": "Hindu BusinessLine — Markets",
        "url": "https://www.thehindubusinessline.com/markets/feeder/default.rss",
        "country": "IN", "region": "India", "category": "Markets",
    },
    {
        "name": "NDTV Profit",
        "url": "https://feeds.feedburner.com/ndtvprofit-latest",
        "country": "IN", "region": "India", "category": "Finance",
    },
    {
        "name": "NDTV Business",
        "url": "https://feeds.feedburner.com/NdtvNews-Business",
        "country": "IN", "region": "India", "category": "Business",
    },

    # ══════════════════════════════════════════════════════════════════════
    # 🇮🇳  INDIA — General News (National Coverage)
    # ══════════════════════════════════════════════════════════════════════

    {
        "name": "Times of India — Business",
        "url": "https://timesofindia.indiatimes.com/rssfeeds/1898055.cms",
        "country": "IN", "region": "India", "category": "Business",
    },
    {
        "name": "Times of India — India",
        "url": "https://timesofindia.indiatimes.com/rssfeeds/296589292.cms",
        "country": "IN", "region": "India", "category": "National",
    },
    {
        "name": "Hindustan Times — Business",
        "url": "https://www.hindustantimes.com/feeds/rss/business/rssfeed.xml",
        "country": "IN", "region": "India", "category": "Business",
    },
    {
        "name": "The Hindu — Business",
        "url": "https://www.thehindu.com/business/feeder/default.rss",
        "country": "IN", "region": "India", "category": "Business",
    },
    {
        "name": "The Hindu — Economy",
        "url": "https://www.thehindu.com/business/Economy/feeder/default.rss",
        "country": "IN", "region": "India", "category": "Economy",
    },
    {
        "name": "India Today — Business",
        "url": "https://www.indiatoday.in/rss/1206513",
        "country": "IN", "region": "India", "category": "Business",
    },
    {
        "name": "Zee Business",
        "url": "https://www.zeebiz.com/rss-feed",
        "country": "IN", "region": "India", "category": "Finance",
    },

    # ══════════════════════════════════════════════════════════════════════
    # 🇺🇸  USA — Financial & Business News
    # ══════════════════════════════════════════════════════════════════════

    {
        "name": "CNBC — Finance",
        "url": "https://www.cnbc.com/id/10000664/device/rss/rss.html",
        "country": "US", "region": "North America", "category": "Finance",
    },
    {
        "name": "CNBC — Economy",
        "url": "https://www.cnbc.com/id/20910258/device/rss/rss.html",
        "country": "US", "region": "North America", "category": "Economy",
    },
    {
        "name": "CNBC — Markets",
        "url": "https://www.cnbc.com/id/15839069/device/rss/rss.html",
        "country": "US", "region": "North America", "category": "Markets",
    },
    {
        "name": "MarketWatch — Top Stories",
        "url": "https://feeds.marketwatch.com/marketwatch/topstories/",
        "country": "US", "region": "North America", "category": "Markets",
    },
    {
        "name": "MarketWatch — Market Pulse",
        "url": "https://feeds.marketwatch.com/marketwatch/marketpulse/",
        "country": "US", "region": "North America", "category": "Markets",
    },
    {
        "name": "Yahoo Finance — Top Stories",
        "url": "https://finance.yahoo.com/rss/topstories",
        "country": "US", "region": "Global", "category": "Finance",
    },
    {
        "name": "Yahoo Finance — India Markets",
        "url": "https://finance.yahoo.com/rss/2.0/headline?s=^NSEI,^BSESN&region=IN&lang=en-IN",
        "country": "US", "region": "India", "category": "Markets",
    },
    {
        "name": "Seeking Alpha — Market News",
        "url": "https://seekingalpha.com/market_currents.xml",
        "country": "US", "region": "Global", "category": "Markets",
    },
    {
        "name": "Investing.com — News",
        "url": "https://www.investing.com/rss/news.rss",
        "country": "US", "region": "Global", "category": "Finance",
    },
    {
        "name": "Reuters — Business",
        "url": "https://feeds.reuters.com/reuters/businessNews",
        "country": "US", "region": "Global", "category": "Business",
    },

    # ══════════════════════════════════════════════════════════════════════
    # 🇬🇧  UK / EUROPE
    # ══════════════════════════════════════════════════════════════════════

    {
        "name": "BBC — Business",
        "url": "https://feeds.bbci.co.uk/news/business/rss.xml",
        "country": "GB", "region": "Europe", "category": "Business",
    },
    {
        "name": "The Guardian — Business",
        "url": "https://www.theguardian.com/uk/business/rss",
        "country": "GB", "region": "Europe", "category": "Business",
    },

    # ══════════════════════════════════════════════════════════════════════
    # 🌍  GLOBAL / ASIA-PACIFIC / MIDDLE EAST
    # ══════════════════════════════════════════════════════════════════════

    {
        "name": "Al Jazeera — Business & Economy",
        "url": "https://www.aljazeera.com/xml/rss/all.xml",
        "country": "QA", "region": "Middle East", "category": "Economy",
    },
    {
        "name": "South China Morning Post — Business",
        "url": "https://www.scmp.com/rss/91/feed",
        "country": "HK", "region": "Asia-Pacific", "category": "Business",
    },
    {
        "name": "Nikkei Asia — Markets",
        "url": "https://asia.nikkei.com/rss/feed/nar",
        "country": "JP", "region": "Asia-Pacific", "category": "Markets",
    },
]

# ---------------------------------------------------------------------------
# Deduplication helpers
# ---------------------------------------------------------------------------

def _normalize_headline(headline: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace for near-dedup hashing."""
    text = headline.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _headline_hash(headline: str) -> str:
    """MD5 of normalized headline."""
    return hashlib.md5(_normalize_headline(headline).encode()).hexdigest()


class DuplicateFilter:
    """
    In-memory duplicate filter per fetch cycle.
    Layer 1: Normalized headline hash
    Layer 2: URL uniqueness
    (Layer 3: DB UNIQUE constraint — handled in main.py)
    """

    def __init__(self):
        self._seen_hashes: set = set()
        self._seen_urls: set = set()

    def is_duplicate(self, headline: str, url: str = "") -> bool:
        if _headline_hash(headline) in self._seen_hashes:
            return True
        if url and url in self._seen_urls:
            return True
        return False

    def mark_seen(self, headline: str, url: str = "") -> None:
        self._seen_hashes.add(_headline_hash(headline))
        if url:
            self._seen_urls.add(url)


# ---------------------------------------------------------------------------
# RSS Feed Scraper — single source
# ---------------------------------------------------------------------------

class RSSFeedScraper:
    """Downloads and parses one RSS feed into rich article dicts."""

    TIMEOUT = 12
    MAX_RETRIES = 2

    def __init__(self, source: Dict[str, Any]):
        self.name     = source["name"]
        self.url      = source["url"]
        self.country  = source.get("country", "XX")
        self.region   = source.get("region", "Global")
        self.category = source.get("category", "General")

    def fetch(self) -> List[Dict[str, Any]]:
        """Fetch + parse the feed. Returns [] on failure (never raises)."""
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (compatible; MarketPulseBot/2.0; "
                "+https://github.com/marketpulse)"
            ),
            "Accept": "application/rss+xml, application/xml, text/xml, */*",
        }

        for attempt in range(self.MAX_RETRIES):
            try:
                resp = requests.get(
                    self.url, headers=headers,
                    timeout=self.TIMEOUT, allow_redirects=True
                )
                if resp.status_code == 200:
                    feed = feedparser.parse(resp.content)
                    articles = self._parse_feed(feed)
                    logger.info(f"[{self.name}] ✓ {len(articles)} articles")
                    return articles
                else:
                    logger.warning(
                        f"[{self.name}] HTTP {resp.status_code} "
                        f"(attempt {attempt+1}/{self.MAX_RETRIES})"
                    )
            except requests.exceptions.Timeout:
                logger.warning(f"[{self.name}] Timeout (attempt {attempt+1})")
            except requests.exceptions.ConnectionError as e:
                logger.warning(f"[{self.name}] Connection error: {e}")
            except Exception as e:
                logger.error(f"[{self.name}] Unexpected: {e}")
                break

            if attempt < self.MAX_RETRIES - 1:
                time.sleep(1.5)

        logger.error(f"[{self.name}] All retries exhausted — skipped.")
        return []

    def _parse_feed(self, feed) -> List[Dict[str, Any]]:
        """Parse feedparser entries into rich normalized article dicts."""
        articles = []

        if hasattr(feed, "bozo_exception") and feed.bozo and not feed.entries:
            logger.warning(f"[{self.name}] Feed parse error: {feed.bozo_exception}")
            return []

        for entry in feed.entries:
            # ── Headline ──────────────────────────────────────────────────
            headline = self._clean(
                getattr(entry, "title", None) or getattr(entry, "summary", "")
            )
            if not headline or len(headline) < 10:
                continue

            # ── Article body ──────────────────────────────────────────────
            content_list = getattr(entry, "content", None)
            if content_list:
                raw_body = content_list[0].get("value", "")
            else:
                raw_body = (
                    getattr(entry, "summary", "")
                    or getattr(entry, "description", "")
                )
            article_body = self._clean(raw_body)

            # ── URL ───────────────────────────────────────────────────────
            url = (
                getattr(entry, "link", "") or getattr(entry, "id", "") or ""
            ).strip()

            # ── Author ────────────────────────────────────────────────────
            author = self._clean(
                getattr(entry, "author", "")
                or getattr(entry, "dc_creator", "")
            ) or "Unknown"

            # ── Tags / keywords from feed ─────────────────────────────────
            tags: List[str] = []
            for tag in getattr(entry, "tags", []):
                label = tag.get("term", "") or tag.get("label", "")
                if label:
                    tags.append(label.strip())

            # ── Image URL (if present in media tags) ──────────────────────
            image_url = ""
            media_content = getattr(entry, "media_content", [])
            if media_content and isinstance(media_content, list):
                image_url = media_content[0].get("url", "")
            if not image_url:
                media_thumb = getattr(entry, "media_thumbnail", [])
                if media_thumb:
                    image_url = media_thumb[0].get("url", "")

            # ── Publication time ──────────────────────────────────────────
            pub_time = self._parse_time(entry)

            articles.append({
                # Core fields (stored in DB)
                "headline":         headline,
                "article":          article_body[:3000],   # richer body — 3000 chars
                "source":           self.name,
                "url":              url,
                "source_country":   self.country,
                "publication_time": pub_time,
                # Extra detail fields (for frontend display)
                "region":           self.region,
                "category":         self.category,
                "author":           author,
                "tags":             ", ".join(tags[:8]),   # up to 8 tags
                "image_url":        image_url,
            })

        return articles

    @staticmethod
    def _clean(text: str) -> str:
        """Strip HTML tags, decode entities, collapse whitespace."""
        if not text:
            return ""
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        text = (text
                .replace("&amp;",  "&")
                .replace("&lt;",   "<")
                .replace("&gt;",   ">")
                .replace("&quot;", '"')
                .replace("&#39;",  "'")
                .replace("&nbsp;", " ")
                .replace("&#8217;", "'")
                .replace("&#8220;", '"')
                .replace("&#8221;", '"'))
        return text

    @staticmethod
    def _parse_time(entry) -> datetime:
        """Extract publication datetime from a feed entry."""
        for attr in ("published_parsed", "updated_parsed", "created_parsed"):
            t = getattr(entry, attr, None)
            if t:
                try:
                    return datetime(*t[:6])
                except Exception:
                    pass
        for attr in ("published", "updated"):
            raw = getattr(entry, attr, None)
            if raw:
                for fmt in (
                    "%a, %d %b %Y %H:%M:%S %z",
                    "%a, %d %b %Y %H:%M:%S GMT",
                    "%Y-%m-%dT%H:%M:%S%z",
                    "%Y-%m-%dT%H:%M:%SZ",
                ):
                    try:
                        return datetime.strptime(raw[:30], fmt).replace(tzinfo=None)
                    except ValueError:
                        continue
        return _utcnow()


# ---------------------------------------------------------------------------
# NewsFetcher — main public interface
# ---------------------------------------------------------------------------

class NewsFetcher:
    """
    Fetches news from 40 RSS sources with full deduplication.
    Backward-compatible with main.py's fetch_all_categories() interface.
    """

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or settings.NEWS_API_KEY
        self.newsapi_base_url = "https://newsapi.org/v2/everything"
        self._scrapers = [RSSFeedScraper(src) for src in RSS_SOURCES]

    # ── Detection helpers ───────────────────────────────────────────────

    def detect_sectors(self, text: str) -> List[str]:
        """Detect affected market sectors from article text."""
        tl = text.lower()
        found = [s for s, kws in SECTORS_MAPPING.items() if any(k in tl for k in kws)]
        return list(dict.fromkeys(found)) if found else ["General"]

    def detect_companies(self, text: str) -> List[str]:
        """Detect mentioned company tickers from article text."""
        tl = text.lower()
        found = [c for c, kws in COMPANIES_MAPPING.items() if any(k in tl for k in kws)]
        return list(dict.fromkeys(found)) if found else ["None"]

    def detect_related_stocks(self, text: str) -> List[str]:
        """Return directly mentioned stocks, or fall back to sector mapping."""
        companies = self.detect_companies(text)
        if companies and companies != ["None"]:
            return companies
        related = []
        for s in self.detect_sectors(text):
            related.extend(SECTOR_TO_STOCKS.get(s, SECTOR_TO_STOCKS["General"]))
        return list(dict.fromkeys(related))

    def get_news_for_stock(
        self,
        stock_symbol: str,
        max_articles: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Fetches and returns news articles SPECIFICALLY about the given stock.

        Algorithm:
          1. Look up natural-language search terms for this ticker from
             STOCK_SEARCH_TERMS (e.g. ONGC → ["ongc", "oil and natural gas"])
          2. Scrape all 42 RSS sources concurrently
          3. Filter articles whose headline OR body contains ANY of those terms
          4. If fewer than 2 direct matches found, fall back to sector-related news
          5. Return top `max_articles` results sorted newest-first

        This ensures RELIANCE shows Reliance news, ONGC shows ONGC news,
        and ITC shows ITC news — not the same generic articles.
        """
        symbol = stock_symbol.upper().strip()

        # --- Get the natural-language search terms for this stock ---
        search_terms = STOCK_SEARCH_TERMS.get(symbol, [])
        if not search_terms:
            # Build fallback: just use the lowercase ticker and company name
            search_terms = [symbol.lower()]
            # Also check COMPANIES_MAPPING
            search_terms.extend(COMPANIES_MAPPING.get(symbol, []))

        logger.info(
            f"[{symbol}] Searching news for terms: {search_terms}"
        )

        # --- Scrape all RSS sources ---
        all_articles = self.scrape_all_rss(max_per_source=20)

        # --- Filter to articles about this specific stock ---
        import re as _re

        def _word_match(term: str, text: str) -> bool:
            """
            For short terms (≤3 chars like 'itc', 'sbi', 'ril'),
            require a word boundary so 'itc' doesn't match 'politics'.
            For longer terms, a simple substring check is fine.
            """
            if len(term) <= 3:
                return bool(_re.search(r'\b' + _re.escape(term) + r'\b', text))
            return term in text

        def _matches(art: Dict[str, Any]) -> bool:
            text = (
                (art.get("headline") or "") + " " +
                (art.get("article") or "")
            ).lower()
            return any(_word_match(term.lower(), text) for term in search_terms)

        matched = [a for a in all_articles if _matches(a)]

        if matched:
            logger.info(
                f"[{symbol}] Found {len(matched)} articles mentioning "
                f"'{symbol}' from {len(all_articles)} total scraped"
            )
            return matched[:max_articles]

        # --- Fallback: sector-related news ---
        logger.warning(
            f"[{symbol}] No direct news found. "
            f"Falling back to sector-related news."
        )
        # Determine this stock's sector
        sector_kw = None
        for sector, stocks in SECTOR_TO_STOCKS.items():
            if symbol in stocks:
                sector_kw = sector
                break

        if sector_kw:
            sector_terms = SECTORS_MAPPING.get(sector_kw, [])
            sector_matched = [
                a for a in all_articles
                if any(
                    t in (a.get("headline", "") + " " + a.get("article", "")).lower()
                    for t in sector_terms[:5]
                )
            ]
            if sector_matched:
                logger.info(
                    f"[{symbol}] Sector fallback ({sector_kw}): "
                    f"{len(sector_matched)} articles"
                )
                return sector_matched[:max_articles]

        # --- Last resort: return top general news ---
        logger.warning(
            f"[{symbol}] No sector news either. Returning top general articles."
        )
        return all_articles[:max_articles]

    # ── Primary RSS scraping ─────────────────────────────────────────────

    def scrape_all_rss(self, max_per_source: int = 20) -> List[Dict[str, Any]]:
        """
        Concurrently scrapes all 40 RSS sources.
        Returns deduplicated, time-sorted rich article dicts.
        """
        dedup = DuplicateFilter()
        all_articles: List[Dict[str, Any]] = []

        def _safe_fetch(scraper: RSSFeedScraper):
            try:
                return scraper.fetch()[:max_per_source]
            except Exception as e:
                logger.error(f"[{scraper.name}] Crashed: {e}")
                return []

        workers = min(len(self._scrapers), 30)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_safe_fetch, s): s for s in self._scrapers}
            for future in concurrent.futures.as_completed(futures):
                scraper = futures[future]
                try:
                    articles = future.result()
                except Exception as e:
                    logger.error(f"[{scraper.name}] Future error: {e}")
                    articles = []

                for art in articles:
                    headline = art.get("headline", "").strip()
                    url = art.get("url", "")
                    if not headline:
                        continue
                    if dedup.is_duplicate(headline, url):
                        logger.debug(f"Dedup skip: {headline[:70]}")
                        continue
                    dedup.mark_seen(headline, url)

                    # Enrich with sector + company detection
                    full_text = f"{headline}. {art.get('article', '')}"
                    art["sectors"]   = ",".join(self.detect_sectors(full_text))
                    art["companies"] = ",".join(self.detect_companies(full_text))

                    all_articles.append(art)

        # Newest first
        all_articles.sort(
            key=lambda x: x.get("publication_time", datetime.min),
            reverse=True
        )
        logger.info(
            f"RSS complete: {len(all_articles)} unique articles "
            f"from {len(self._scrapers)} sources"
        )
        return all_articles

    # ── NewsAPI fallback ─────────────────────────────────────────────────

    def fetch_from_api(self, query: str, page_size: int = 10, retries: int = 3) -> List[Dict[str, Any]]:
        """Fetch from NewsAPI with retry. Returns raw API article list."""
        if not self.api_key:
            return []
        params = {
            "q": query, "language": "en", "sortBy": "publishedAt",
            "pageSize": page_size, "apiKey": self.api_key,
        }
        for attempt in range(retries):
            try:
                resp = requests.get(self.newsapi_base_url, params=params, timeout=10)
                if resp.status_code == 429:
                    time.sleep(2 ** attempt)
                    continue
                if resp.status_code == 401:
                    logger.error("Invalid NewsAPI key.")
                    return []
                resp.raise_for_status()
                data = resp.json()
                if data.get("status") == "ok":
                    return data.get("articles", [])
                logger.error(f"NewsAPI error: {data.get('message')}")
                return []
            except requests.RequestException as e:
                logger.warning(f"NewsAPI attempt {attempt+1} failed: {e}")
                time.sleep(1.5 ** attempt)
        return []

    # ── Mock fallback ─────────────────────────────────────────────────────

    def get_mock_news(self, query: str, count: int = 5) -> List[Dict[str, Any]]:
        """Curated mock news when all live sources are offline."""
        logger.info(f"Mock news for: '{query}'")
        templates = {
            "economy": [
                {"title": "US GDP growth exceeds forecasts as consumer spending remains robust",
                 "description": "GDP expanded at 2.9% annualized, outpacing projections.", "source": "Financial Times"},
                {"title": "Indian GDP upgraded to 7.2% for FY27 by World Bank",
                 "description": "Strong domestic demand drives upgrade.", "source": "Bloomberg"},
            ],
            "inflation": [
                {"title": "Inflation cooling faster than expected, rate cut hopes rise",
                 "description": "CPI at 2.8% YoY, down from 3.1% last month.", "source": "Reuters"},
                {"title": "Core inflation spikes unexpectedly on service sector costs",
                 "description": "Persistent pressure in housing and services.", "source": "CNBC"},
            ],
            "RBI": [
                {"title": "RBI holds repo rate at 6.5% amid inflation concerns",
                 "description": "MPC votes to keep rates unchanged.", "source": "Economic Times"},
                {"title": "RBI signals shift to neutral policy stance",
                 "description": "Rate cuts hinted for upcoming quarters.", "source": "Mint"},
            ],
            "Fed": [
                {"title": "Federal Reserve cuts rates by 25 basis points",
                 "description": "FOMC lowers benchmark to 4.75-5.00%.", "source": "WSJ"},
                {"title": "Fed's Powell warns inflation still sticky",
                 "description": "Aggressive cuts ruled out.", "source": "Bloomberg"},
            ],
            "earnings": [
                {"title": "TCS Q4 earnings beat estimates, dividend announced",
                 "description": "12% net profit rise on cloud deals.", "source": "Economic Times"},
                {"title": "HDFC Bank net profit surges 20% on loan growth",
                 "description": "Strong post-merger metrics.", "source": "Mint"},
            ],
            "crude oil": [
                {"title": "Crude at $85/bbl as Middle East tensions escalate",
                 "description": "Brent up 3.5% on shipping lane concerns.", "source": "Reuters"},
                {"title": "Oil plunges 4% on OPEC+ production hike plans",
                 "description": "US inventory build adds supply pressure.", "source": "CNBC"},
            ],
            "tariffs": [
                {"title": "US imposes 25% tariffs on steel and solar imports",
                 "description": "Economists warn of retaliation risk.", "source": "WSJ"},
                {"title": "Global auto stocks fall on retaliatory tariff fears",
                 "description": "Tata Motors and Tesla under margin pressure.", "source": "Reuters"},
            ],
        }
        selected = templates.get(query.lower(), [
            {"title": f"Markets react to latest news on {query}",
             "description": f"Investors assess signals related to {query}.",
             "source": "Reuters"},
        ])
        articles = []
        base = _utcnow()
        for idx, t in enumerate(selected[:count]):
            pub = base - timedelta(hours=idx * 2, minutes=random.randint(0, 59))
            articles.append({
                "source": {"name": t["source"]},
                "title": t["title"],
                "description": t["description"],
                "publishedAt": pub.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "url": f"https://example.com/mock/{random.randint(1000, 9999)}",
            })
        return articles

    # ── Main entry point ──────────────────────────────────────────────────

    def fetch_all_categories(
        self,
        page_size: int = 20,
        keywords: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Primary method called by main.py.

        By default returns ALL scraped news (no keyword filtering).
        Pass `keywords` only when the user explicitly filters by topic.

        Strategy:
          1. Live RSS from all 40 sources (primary)
          2. NewsAPI fallback if RSS fails
          3. Mock data if both fail
        """
        # ── Step 1: RSS scraping ────────────────────────────────────────
        scraped = self.scrape_all_rss(max_per_source=page_size)

        if scraped:
            # ✅ Only filter by keywords if caller explicitly passes them
            if keywords:
                kw_lower = [k.lower() for k in keywords]
                filtered = [
                    a for a in scraped
                    if any(
                        kw in (a["headline"] + " " + a.get("article", "")).lower()
                        for kw in kw_lower
                    )
                ]
                if filtered:
                    logger.info(
                        f"Keyword filter '{keywords}': "
                        f"{len(filtered)}/{len(scraped)} articles match"
                    )
                    return filtered
                # If filter returns nothing, return all (don't hide news)
                logger.info("Keyword filter matched 0 articles — returning all scraped news")
            return scraped

        # ── Step 2: NewsAPI fallback ────────────────────────────────────
        logger.warning("All RSS sources failed. Trying NewsAPI fallback...")
        dedup = DuplicateFilter()
        all_articles: List[Dict[str, Any]] = []
        target_kws = keywords if keywords else KEYWORDS[:6]  # use top 6 keywords for API

        def _api_fetch(kw):
            raw = self.fetch_from_api(kw, page_size=5)
            if not raw:
                raw = self.get_mock_news(kw, count=5)
            return raw

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            for raw_articles in pool.map(_api_fetch, target_kws):
                for art in raw_articles:
                    headline = art.get("title", "").strip()
                    url = art.get("url", "")
                    if not headline or dedup.is_duplicate(headline, url):
                        continue
                    dedup.mark_seen(headline, url)
                    body = art.get("description") or art.get("content") or ""
                    try:
                        pub_time = datetime.strptime(
                            art.get("publishedAt", ""), "%Y-%m-%dT%H:%M:%SZ"
                        )
                    except (ValueError, TypeError):
                        pub_time = _utcnow()
                    src = art.get("source", {})
                    source_name = src.get("name", "Unknown") if isinstance(src, dict) else str(src)
                    full_text = f"{headline}. {body}"
                    all_articles.append({
                        "headline":         headline,
                        "article":          body,
                        "source":           source_name,
                        "url":              url,
                        "source_country":   "XX",
                        "region":           "Global",
                        "category":         "General",
                        "author":           "Unknown",
                        "tags":             "",
                        "image_url":        "",
                        "publication_time": pub_time,
                        "sectors":          ",".join(self.detect_sectors(full_text)),
                        "companies":        ",".join(self.detect_companies(full_text)),
                    })

        all_articles.sort(key=lambda x: x["publication_time"], reverse=True)
        logger.info(f"Fallback complete: {len(all_articles)} articles")
        return all_articles

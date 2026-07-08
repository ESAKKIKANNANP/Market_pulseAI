import requests
import logging
import time
import random
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional
from backend.config import settings

logger = logging.getLogger("news_fetcher")

# Keywords requested
KEYWORDS = [
    "economy", "inflation", "RBI", "Fed", 
    "earnings", "crude oil", "geopolitics", "tariffs"
]

# Sectors mapping to keywords/regex
SECTORS_MAPPING = {
    "Financials": ["bank", "rbi", "fed", "interest rate", "inflation", "loan", "lending", "hdfc", "icici", "sbi"],
    "Technology": ["tcs", "infosys", "wipro", "it", "software", "tech", "semiconductor", "ai", "nvidia"],
    "Energy": ["crude oil", "petroleum", "gas", "energy", "opec", "refinery", "brent", "reliance"],
    "Automotive": ["auto", "electric vehicle", "ev", "tata motors", "maruti", "mahindra", "tesla"],
    "Consumer Goods": ["retail", "fmcg", "inflation", "spending", "huel", "itc"],
    "Macroeconomy": ["gdp", "economy", "recession", "growth", "deficit", "fiscal"]
}

# Companies mapping to keywords/regex
COMPANIES_MAPPING = {
    "RELIANCE": ["reliance", "ril"],
    "TCS": ["tcs", "tata consultancy"],
    "INFY": ["infosys", "infy"],
    "HDFCBANK": ["hdfc", "hdfc bank"],
    "ICICIBANK": ["icici", "icici bank"],
    "SBIN": ["sbi", "state bank of india"],
    "AAPL": ["apple", "aapl"],
    "TSLA": ["tesla", "tsla"],
    "MSFT": ["microsoft", "msft"]
}

# Tickers corresponding to companies mapped to yfinance tickers
TICKERS_MAPPING = {
    "RELIANCE": "RELIANCE.NS",
    "TCS": "TCS.NS",
    "INFY": "INFY.NS",
    "HDFCBANK": "HDFCBANK.NS",
    "ICICIBANK": "ICICIBANK.NS",
    "SBIN": "SBIN.NS",
    "AAPL": "AAPL",
    "TSLA": "TSLA",
    "MSFT": "MSFT"
}

# Sector to representative stocks mapping
SECTOR_TO_STOCKS = {
    "Financials": ["HDFCBANK", "ICICIBANK", "SBIN"],
    "Technology": ["TCS", "INFY", "MSFT", "AAPL"],
    "Energy": ["RELIANCE"],
    "Automotive": ["TSLA"],
    "Consumer Goods": ["RELIANCE", "AAPL"],
    "Macroeconomy": ["RELIANCE", "TCS", "HDFCBANK"],
    "General": ["RELIANCE", "TCS", "HDFCBANK", "AAPL"]
}

class NewsFetcher:
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or settings.NEWS_API_KEY
        self.base_url = "https://newsapi.org/v2/everything"

    def detect_sectors(self, text: str) -> List[str]:
        """
        Scans headline and article body to detect affected sectors.
        """
        text_lower = text.lower()
        detected = []
        for sector, indicators in SECTORS_MAPPING.items():
            if any(ind in text_lower for ind in indicators):
                detected.append(sector)
        return list(set(detected)) if detected else ["General"]

    def detect_companies(self, text: str) -> List[str]:
        """
        Scans headline and article body to detect mentioned companies.
        """
        text_lower = text.lower()
        detected = []
        for company, indicators in COMPANIES_MAPPING.items():
            if any(ind in text_lower for ind in indicators):
                detected.append(company)
        return list(set(detected)) if detected else ["None"]

    def detect_related_stocks(self, text: str) -> List[str]:
        """
        Detects specific companies/stocks mentioned. If none are directly mentioned,
        falls back to mapping detected sectors to constituent stocks.
        """
        companies = self.detect_companies(text)
        if companies and companies != ["None"]:
            return companies
        
        # Fallback to sector mapping
        sectors = self.detect_sectors(text)
        related = []
        for sector in sectors:
            related.extend(SECTOR_TO_STOCKS.get(sector, SECTOR_TO_STOCKS["General"]))
        
        # Deduplicate and return
        return list(set(related))

    def fetch_from_api(self, query: str, page_size: int = 10, retries: int = 3) -> List[Dict[str, Any]]:
        """
        Fetches news articles from NewsAPI with retry logic.
        """
        if not self.api_key:
            logger.warning("No NewsAPI key provided. Skipping API request.")
            return []

        # NewsAPI requires a query string
        params = {
            "q": query,
            "language": "en",
            "sortBy": "publishedAt",
            "pageSize": page_size,
            "apiKey": self.api_key
        }

        for attempt in range(retries):
            try:
                logger.info(f"Fetching news for query '{query}' (Attempt {attempt + 1}/{retries})...")
                response = requests.get(self.base_url, params=params, timeout=10)
                
                # Check for rate limiting or unauthorized
                if response.status_code == 429:
                    logger.warning("Rate limit hit. Waiting before retry...")
                    time.sleep(2 ** attempt)
                    continue
                elif response.status_code == 401:
                    logger.error("Unauthorized! Invalid NewsAPI key.")
                    return []
                
                response.raise_for_status()
                data = response.json()
                
                if data.get("status") == "ok":
                    return data.get("articles", [])
                else:
                    logger.error(f"NewsAPI error response: {data.get('message')}")
                    return []

            except requests.RequestException as e:
                logger.warning(f"Request failed: {e}. Retrying...")
                time.sleep(1.5 ** attempt)
        
        logger.error(f"Failed to fetch news for query '{query}' after {retries} attempts.")
        return []

    def get_mock_news(self, query: str, count: int = 5) -> List[Dict[str, Any]]:
        """
        Generates realistic, structured mock financial news.
        This enables testing and demonstration without a NewsAPI key.
        """
        logger.info(f"Generating mock news for query: '{query}'")
        
        mock_templates = {
            "economy": [
                {
                    "title": "US GDP growth exceeds forecasts as consumer spending remains robust",
                    "description": "The Commerce Department reported that the gross domestic product expanded at an annualized rate of 2.9% in the last quarter, outpacing projections of 2.6%. The expansion was largely propelled by resilient consumer spending despite higher interest rates.",
                    "source": "Financial Times"
                },
                {
                    "title": "Indian GDP growth forecast upgraded to 7.2% for FY27 by World Bank",
                    "description": "Citing strong domestic demand, robust public infrastructure spending, and resilient private consumption, the World Bank raised India's growth projections, making it the fastest-growing major economy.",
                    "source": "Bloomberg"
                }
            ],
            "inflation": [
                {
                    "title": "Inflation cooling faster than expected, raising hopes for immediate rate cuts",
                    "description": "Consumer price index indicators showed a 2.8% year-over-year increase, down from 3.1% last month. Economists suggest the slowing inflation prints could encourage central banks to pivot to monetary easing.",
                    "source": "Reuters"
                },
                {
                    "title": "Core inflation spikes unexpectedly amid rising service sector costs",
                    "description": "Despite falling energy costs, inflation indicators excluding food and energy climbed by 0.4% this month, signaling persistent price pressures in the services and housing sectors that may keep rates higher for longer.",
                    "source": "CNBC"
                }
            ],
            "RBI": [
                {
                    "title": "RBI monetary policy committee keeps interest rates unchanged at 6.5%",
                    "description": "The Reserve Bank of India decided to maintain the repo rate in its latest policy meeting. Governor Shaktikanta Das emphasized that while inflation is moderating, the committee remains focused on aligning inflation to the 4% target.",
                    "source": "Economic Times"
                },
                {
                    "title": "RBI signals policy shift towards neutral stance as core inflation declines",
                    "description": "Minutes from the latest Reserve Bank of India MPC meeting show members debating a transition to a neutral stance, hinting at potential rate cuts in the upcoming quarters as domestic growth stabilizes.",
                    "source": "Mint"
                }
            ],
            "Fed": [
                {
                    "title": "Federal Reserve cuts interest rates by 25 basis points, shifts focus to labor market",
                    "description": "In a widely anticipated move, the Federal Open Market Committee lowered its benchmark rate to a range of 4.75%-5.00%. Chair Jerome Powell noted that the risks to achieving inflation and employment goals have moved into balance.",
                    "source": "Wall Street Journal"
                },
                {
                    "title": "Fed Chairman Powell warns that inflation remains sticky, rules out rapid cuts",
                    "description": "Speaking at the economic symposium, Fed Chair Jerome Powell warned that bringing inflation sustainably down to 2% is a long process, dampening market expectations for aggressive interest rate cuts this year.",
                    "source": "Bloomberg"
                }
            ],
            "earnings": [
                {
                    "title": "TCS reports blockbuster Q4 earnings, announces special dividend",
                    "description": "Tata Consultancy Services surpassed analyst expectations with a 12% rise in net profit, driven by strong growth in cloud transformation deals and robust demand from banking clients in North America.",
                    "source": "Economic Times"
                },
                {
                    "title": "HDFC Bank net profit surges 20% on strong loan growth and merger synergies",
                    "description": "HDFC Bank delivered stellar quarterly results with net interest income rising sharply. The bank also reported improving asset quality metrics and stable margins post its mega-merger.",
                    "source": "Mint"
                }
            ],
            "crude oil": [
                {
                    "title": "Crude oil prices surge to $85 per barrel amid escalations in Middle East",
                    "description": "Brent crude futures gained 3.5% after geopolitical tensions threatened key shipping lanes. Energy analysts warn that sustained oil prices above $80 could trigger fresh inflation concerns globally.",
                    "source": "Reuters"
                },
                {
                    "title": "Crude oil plunges 4% as OPEC+ plans production increases and US inventory builds",
                    "description": "Oil markets faced heavy selling pressure as the US energy information administration reported a larger-than-expected crude build. Speculation that OPEC+ will roll back voluntary cuts in the autumn added to supply worries.",
                    "source": "CNBC"
                }
            ],
            "geopolitics": [
                {
                    "title": "New trade agreements signed between India and European Union, boost for IT exports",
                    "description": "The bilateral trade pact focuses on lowering barriers in technology services and pharmaceutical sectors. The announcement sparked a major rally in IT stocks and cheered market participants.",
                    "source": "Bloomberg"
                },
                {
                    "title": "Geopolitical escalation triggers global flight to safety, gold hits record high",
                    "description": "Global equity markets fell sharply as investors fled risky assets, driving up the price of gold and US Treasuries. Analysts cite widening regional disputes as the primary catalyst.",
                    "source": "Financial Times"
                }
            ],
            "tariffs": [
                {
                    "title": "US announces sweeping new tariffs on steel, aluminum and solar panel imports",
                    "description": "The administration announced import duties of 25% on steel and 50% on solar components to protect domestic manufacturing. Economists warn the move could spark retaliatory tariffs and disrupt supply chains.",
                    "source": "Wall Street Journal"
                },
                {
                    "title": "Global auto stocks plummet as retaliatory tariffs target automobile exports",
                    "description": "Auto shares fell globally after trade partners announced counter-duties. Sector analysts estimate the friction could compress margins of major exporters like Tata Motors and Tesla.",
                    "source": "Reuters"
                }
            ]
        }

        # Fallback template if query is not in list
        generic_templates = [
            {
                "title": f"Market sentiment fluctuates on latest macro headlines matching {query}",
                "description": f"Investors are assessing incoming signals related to {query}. Analysts note that market indices are showing heightened volatility as institutional players rebalance their portfolios.",
                "source": "Reuters"
            }
        ]

        selected_templates = mock_templates.get(query.lower(), generic_templates)
        
        articles = []
        base_time = datetime.now()
        
        # Build articles
        for idx, template in enumerate(selected_templates[:count]):
            # Perturb time slightly for each article
            pub_time = base_time - timedelta(hours=idx * 2, minutes=random.randint(0, 59))
            
            articles.append({
                "source": {"name": template["source"]},
                "title": template["title"],
                "description": template["description"],
                "publishedAt": pub_time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "url": f"https://example.com/mock-financial-news/{random.randint(1000, 9999)}"
            })
            
        return articles

    def fetch_all_categories(self, page_size: int = 5, keywords: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """
        Loops over keywords, fetches news concurrently, maps metadata, and returns a unified list.
        """
        import concurrent.futures

        all_articles = []
        seen_headlines = set()
        
        target_keywords = keywords if keywords else KEYWORDS

        def fetch_for_keyword(kw):
            raw_articles = []
            if self.api_key:
                raw_articles = self.fetch_from_api(kw, page_size=page_size)
            
            # Fall back to mock if API returns nothing or is disabled
            if not raw_articles:
                raw_articles = self.get_mock_news(kw, count=page_size)
            return kw, raw_articles

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(target_keywords), 10)) as executor:
            future_to_kw = {executor.submit(fetch_for_keyword, kw): kw for kw in target_keywords}
            for future in concurrent.futures.as_completed(future_to_kw):
                kw, raw_articles = future.result()
                
                for art in raw_articles:
                    headline = art.get("title")
                    if not headline or headline in seen_headlines:
                        continue
                    seen_headlines.add(headline)

                    article_body = art.get("description") or art.get("content") or ""
                    pub_time_str = art.get("publishedAt")
                    
                    try:
                        # Clean up publication time formats
                        pub_time = datetime.strptime(pub_time_str, "%Y-%m-%dT%H:%M:%SZ")
                    except (ValueError, TypeError):
                        pub_time = datetime.utcnow()

                    source_name = art.get("source", {}).get("name") if isinstance(art.get("source"), dict) else "Unknown"

                    # Detect metadata
                    full_text = f"{headline}. {article_body}"
                    sectors = self.detect_sectors(full_text)
                    companies = self.detect_companies(full_text)

                    all_articles.append({
                        "headline": headline,
                        "article": article_body,
                        "source": source_name,
                        "publication_time": pub_time,
                        "companies": ",".join(companies),
                        "sectors": ",".join(sectors)
                    })

        # Sort by publication time descending
        all_articles.sort(key=lambda x: x["publication_time"], reverse=True)
        logger.info(f"Ingested a total of {len(all_articles)} unique news articles.")
        return all_articles

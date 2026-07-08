import os
import sys
import json
import requests
import logging
from datetime import datetime, timedelta
from typing import List, Dict, Any, Tuple

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.config import settings
from backend.database import SessionLocal, NewsArticleDB
from backend.sentiment import sentiment_analyzer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("summarize_today_news")

def filter_relevant_news(articles: List[NewsArticleDB]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Categorizes articles into Corporate/Stocks, Commodities/Materials, and Macroeconomy.
    """
    corp_news = []
    materials_news = []
    macro_news = []

    # Material keywords
    material_keywords = ["oil", "crude", "brent", "petroleum", "energy", "steel", "aluminum", "solar", "gold", "gas", "commodity", "metals"]

    for art in articles:
        text_lower = f"{art.headline} {art.article or ''}".lower()
        
        # Check companies
        has_companies = art.companies and art.companies.strip() != "None"
        
        # Check materials
        is_material = any(kw in text_lower for kw in material_keywords) or "energy" in (art.sectors or "").lower() or "automotive" in (art.sectors or "").lower()
        
        # Check macro
        is_macro = any(kw in text_lower for kw in ["gdp", "inflation", "rbi", "fed", "tariff", "interest rate", "recession", "economy"]) or "macroeconomy" in (art.sectors or "").lower()

        art_dict = {
            "headline": art.headline,
            "article": art.article or "",
            "source": art.source or "Unknown",
            "time": art.publication_time.strftime("%Y-%m-%d %H:%M:%S"),
            "companies": art.companies or "None",
            "sectors": art.sectors or "General"
        }

        if has_companies:
            corp_news.append(art_dict)
        elif is_material:
            materials_news.append(art_dict)
        elif is_macro:
            macro_news.append(art_dict)
        else:
            # Fallback based on sectors
            if "financials" in (art.sectors or "").lower() or "technology" in (art.sectors or "").lower():
                corp_news.append(art_dict)
            else:
                macro_news.append(art_dict)

    return corp_news, materials_news, macro_news

def generate_llm_summary(prompt: str) -> str:
    """
    Queries the LLM provider configured in settings, falling back to None if it fails.
    """
    provider = settings.LLM_PROVIDER.lower()
    
    if provider == "gemini" and settings.GEMINI_API_KEY:
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={settings.GEMINI_API_KEY}"
            headers = {"Content-Type": "application/json"}
            data = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"maxOutputTokens": 1000, "temperature": 0.3}
            }
            res = requests.post(url, headers=headers, json=data, timeout=12)
            res.raise_for_status()
            return res.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
        except Exception as e:
            logger.error(f"Gemini summary generation failed: {e}")
            
    elif provider == "openai" and settings.OPENAI_API_KEY:
        try:
            headers = {
                "Authorization": f"Bearer {settings.OPENAI_API_KEY}",
                "Content-Type": "application/json"
            }
            data = {
                "model": "gpt-3.5-turbo",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 1000,
                "temperature": 0.3
            }
            res = requests.post("https://api.openai.com/v1/chat/completions", headers=headers, json=data, timeout=12)
            res.raise_for_status()
            return res.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            logger.error(f"OpenAI summary generation failed: {e}")
            
    return ""

def generate_fallback_summary(corp: List[Dict[str, Any]], mats: List[Dict[str, Any]], macro: List[Dict[str, Any]]) -> str:
    """
    Generates a structured rule-based summary report of the news feed.
    """
    summary = "# Today's Stock & Materials News Summary (Rule-based Fallback)\n\n"
    summary += "> **Notice**: LLM API provider offline or not configured. Generating a lexicon-based structured analysis.\n\n"
    
    # Analyze sentiments
    def get_avg_sentiment(news_list: List[Dict[str, Any]]) -> str:
        if not news_list:
            return "No news reported."
        pos_count = 0
        neg_count = 0
        for item in news_list:
            sent = sentiment_analyzer.fallback_analyze(item["headline"])
            if sent["positive"] > sent["negative"] and sent["positive"] > 0.3:
                pos_count += 1
            elif sent["negative"] > sent["positive"] and sent["negative"] > 0.3:
                neg_count += 1
        
        if pos_count > neg_count:
            return f"Bullish bias ({pos_count} positive, {neg_count} negative headlines)"
        elif neg_count > pos_count:
            return f"Bearish bias ({neg_count} positive, {pos_count} negative headlines)"
        else:
            return "Mixed / Neutral sentiment"

    summary += f"## 📈 Market Pulse Overview\n"
    summary += f"- **Corporate & Stocks Outlook**: {get_avg_sentiment(corp)}\n"
    summary += f"- **Materials & Commodities Outlook**: {get_avg_sentiment(mats)}\n"
    summary += f"- **Macroeconomic Environment**: {get_avg_sentiment(macro)}\n\n"

    summary += "## 🏢 Key Corporate & Stock Highlights\n"
    if not corp:
        summary += "*No corporate headlines ingested today.*\n"
    for item in corp[:5]:
        summary += f"- **{item['headline']}** ({item['source']}) - *Exposed Stocks: {item['companies']}*\n"
        
    summary += "\n## 🛢️ Materials & Commodities Outlook\n"
    if not mats:
        summary += "*No material/commodity headlines ingested today.*\n"
    for item in mats[:5]:
        summary += f"- **{item['headline']}** ({item['source']}) - *Exposed Sectors: {item['sectors']}*\n"

    summary += "\n## 🌍 Macroeconomic Indicators\n"
    if not macro:
        summary += "*No macroeconomic indicators reported today.*\n"
    for item in macro[:5]:
        summary += f"- **{item['headline']}** ({item['source']})\n"

    return summary

def build_today_summary() -> Tuple[str, Dict[str, Any]]:
    """
    Main orchestration function to fetch and summarize news.
    """
    db = SessionLocal()
    try:
        # Fetch news from last 24h
        cutoff = datetime.utcnow() - timedelta(days=1)
        articles = db.query(NewsArticleDB).filter(NewsArticleDB.publication_time >= cutoff).all()
        
        # If no articles in last 24h, grab the 15 most recent articles in DB
        if not articles:
            articles = db.query(NewsArticleDB).order_by(NewsArticleDB.publication_time.desc()).limit(15).all()

        if not articles:
            return "# No Ingested News Available\nPlease run the news API sync first to pull news articles into the database.", {}

        corp, mats, macro = filter_relevant_news(articles)
        
        # Build prompt for LLM
        prompt_intro = (
            "You are an expert financial analyst. Synthesize and summarize today's stock and materials/commodities news. "
            "Write a structured daily briefing with: \n"
            "1. An overall executive summary of market sentiment (Nifty, Sensex, Global factors).\n"
            "2. Highlights of key stock news (specifically mentioning companies like Reliance, TCS, HDFC Bank, etc.).\n"
            "3. Commodity and materials updates (specifically covering crude oil, steel, aluminum, energy, tariffs, and their implications).\n"
            "4. Short-term forecast (Next trading day outlook).\n\n"
            "Here are the ingested headlines for today:\n\n"
        )
        
        prompt_data = "--- CORPORATE & STOCKS NEWS ---\n"
        for item in corp[:10]:
            prompt_data += f"- {item['headline']} ({item['article']})\n"
        
        prompt_data += "\n--- MATERIALS & COMMODITIES NEWS ---\n"
        for item in mats[:10]:
            prompt_data += f"- {item['headline']} ({item['article']})\n"
            
        prompt_data += "\n--- MACROECONOMY NEWS ---\n"
        for item in macro[:10]:
            prompt_data += f"- {item['headline']} ({item['article']})\n"

        prompt = prompt_intro + prompt_data + "\n\nProvide the final output in structured markdown format with clean headings. Avoid financial advice warnings."

        # Attempt LLM summary
        summary = generate_llm_summary(prompt)
        
        # Fallback to rule-based summary if LLM failed or not configured
        if not summary:
            summary = generate_fallback_summary(corp, mats, macro)
            
        metadata = {
            "total_articles": len(articles),
            "corporate_count": len(corp),
            "materials_count": len(mats),
            "macro_count": len(macro),
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        return summary, metadata
    finally:
        db.close()

if __name__ == "__main__":
    print("Fetching and summarizing today's financial news...")
    report, meta = build_today_summary()
    
    # Save to data/today_news_summary.md
    output_dir = settings.DATA_DIR
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "today_news_summary.md")
    
    with open(output_path, "w") as f:
        f.write(report)
        
    print(f"Summary Report successfully produced!")
    print(f"Location: {output_path}")
    print(f"Metadata: {json.dumps(meta, indent=2)}")

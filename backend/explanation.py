import requests
import logging
from typing import Dict, Any, List, Optional
from backend.config import settings

logger = logging.getLogger("explanation")

class ExplanationEngine:
    def __init__(self):
        self.provider = settings.LLM_PROVIDER.lower()
        logger.info(f"Initialized ExplanationEngine with provider: {self.provider}")

    def generate_explanation(
        self, 
        headline: str,
        prediction: str, 
        confidence: float, 
        similar_events: List[Dict[str, Any]], 
        sentiment: Dict[str, float]
    ) -> str:
        """
        Generates an explanation text for a market prediction based on the configured LLM provider,
        falling back to a rule-based summary if needed.
        """
        # Prepare content for LLM prompt
        sentiment_summary = f"Positive: {sentiment['positive']:.2f}, Negative: {sentiment['negative']:.2f}, Neutral: {sentiment['neutral']:.2f}"
        
        events_summary = ""
        for i, ev in enumerate(similar_events):
            events_summary += f"{i+1}. Date: {ev['date']} | Headline: '{ev['headline']}' | Outcome: {ev['market_outcome']} | Similarity: {ev['similarity_score']:.1f}%\n"

        prompt = (
            f"You are a Senior Financial Analyst and MLOps Engineer. Explain the next-day index direction prediction.\n\n"
            f"Current News: '{headline}'\n"
            f"Predicted Next-Day Movement: {prediction}\n"
            f"Prediction Confidence: {confidence}%\n\n"
            f"FinBERT Sentiment Scores:\n{sentiment_summary}\n\n"
            f"Top historically similar events retrieved via RAG:\n{events_summary}\n"
            f"Write a concise explanation (maximum 4 sentences) detailing WHY this prediction was made. "
            f"Refer to the historical similarity and the sentiment breakdown. Do NOT offer financial advice. "
            f"Keep the tone professional and empirical."
        )

        if self.provider == "openai" and settings.OPENAI_API_KEY:
            explanation = self._query_openai(prompt)
            if explanation:
                return explanation
        elif self.provider == "gemini" and settings.GEMINI_API_KEY:
            explanation = self._query_gemini(prompt)
            if explanation:
                return explanation
        elif self.provider == "claude" and settings.ANTHROPIC_API_KEY:
            explanation = self._query_claude(prompt)
            if explanation:
                return explanation
        elif self.provider == "ollama":
            explanation = self._query_ollama(prompt)
            if explanation:
                return explanation

        # Fall back to rule-based explanation
        return self._generate_rule_based_explanation(headline, prediction, confidence, similar_events, sentiment)

    def _query_openai(self, prompt: str) -> Optional[str]:
        try:
            headers = {
                "Authorization": f"Bearer {settings.OPENAI_API_KEY}",
                "Content-Type": "application/json"
            }
            data = {
                "model": "gpt-3.5-turbo",  # default cost-effective model
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 150,
                "temperature": 0.3
            }
            res = requests.post("https://api.openai.com/v1/chat/completions", headers=headers, json=data, timeout=8)
            res.raise_for_status()
            return res.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            logger.error(f"OpenAI API call failed: {e}")
            return None

    def _query_gemini(self, prompt: str) -> Optional[str]:
        try:
            # Google Gemini Developer API call format
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={settings.GEMINI_API_KEY}"
            headers = {"Content-Type": "application/json"}
            data = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"maxOutputTokens": 150, "temperature": 0.3}
            }
            res = requests.post(url, headers=headers, json=data, timeout=8)
            res.raise_for_status()
            return res.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
        except Exception as e:
            logger.error(f"Gemini API call failed: {e}")
            return None

    def _query_claude(self, prompt: str) -> Optional[str]:
        try:
            headers = {
                "x-api-key": settings.ANTHROPIC_API_KEY,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json"
            }
            data = {
                "model": "claude-3-haiku-20240307",
                "max_tokens": 150,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.3
            }
            res = requests.post("https://api.anthropic.com/v1/messages", headers=headers, json=data, timeout=8)
            res.raise_for_status()
            return res.json()["content"][0]["text"].strip()
        except Exception as e:
            logger.error(f"Claude API call failed: {e}")
            return None

    def _query_ollama(self, prompt: str) -> Optional[str]:
        try:
            url = f"{settings.OLLAMA_API_BASE}/api/generate"
            data = {
                "model": "llama3",
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.3, "num_predict": 150}
            }
            res = requests.post(url, json=data, timeout=12)
            res.raise_for_status()
            return res.json()["response"].strip()
        except Exception as e:
            logger.error(f"Ollama API call failed: {e}")
            return None

    def _generate_rule_based_explanation(
        self, 
        headline: str,
        prediction: str, 
        confidence: float, 
        similar_events: List[Dict[str, Any]], 
        sentiment: Dict[str, float]
    ) -> str:
        """
        Generates a structured, highly informative rule-based fallback summary.
        """
        pos = sentiment["positive"]
        neg = sentiment["negative"]
        neu = sentiment["neutral"]

        # Sentiment description
        if pos > neg and pos > 0.4:
            sent_desc = f"strongly positive (positive: {pos:.2f}, negative: {neg:.2f})"
        elif neg > pos and neg > 0.4:
            sent_desc = f"strongly negative (negative: {neg:.2f}, positive: {pos:.2f})"
        else:
            sent_desc = f"largely neutral/mixed (neutral: {neu:.2f}, positive: {pos:.2f}, negative: {neg:.2f})"

        # RAG breakdown
        up_count = sum(1 for e in similar_events if e["market_outcome"] == "UP")
        down_count = sum(1 for e in similar_events if e["market_outcome"] == "DOWN")
        neutral_count = sum(1 for e in similar_events if e["market_outcome"] == "NEUTRAL")
        total = len(similar_events) or 1
        
        # Sector analysis
        sectors = [e["sector"] for e in similar_events if "sector" in e]
        top_sector = max(set(sectors), key=sectors.count) if sectors else "General"

        explanation = (
            f"The index next-day direction is predicted as {prediction} with {confidence}% confidence. "
            f"Today's news presents a sentiment that is {sent_desc}. "
            f"A RAG search of top {total} historically similar news events shows that the market reacted "
            f"UP in {up_count} cases, DOWN in {down_count} cases, and NEUTRAL in {neutral_count} cases, "
            f"representing a clear precedent matching the prediction. "
            f"Similar events were heavily concentrated in the '{top_sector}' sector with an average historical similarity of "
            f"{sum(e['similarity_score'] for e in similar_events) / len(similar_events) if similar_events else 0:.1f}%."
        )
        return explanation

# Singleton instance
explanation_engine = ExplanationEngine()

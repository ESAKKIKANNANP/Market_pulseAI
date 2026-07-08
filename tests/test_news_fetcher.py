import pytest
from backend.news_fetcher import NewsFetcher

def test_detect_sectors():
    fetcher = NewsFetcher()
    
    # Financial indicators test
    text_fin = "HDFC Bank interest rates might spike due to RBI inflation policy."
    sectors = fetcher.detect_sectors(text_fin)
    assert "Financials" in sectors
    
    # Tech indicators test
    text_tech = "TCS and Infosys sign new digital agreements with global clients."
    sectors = fetcher.detect_sectors(text_tech)
    assert "Technology" in sectors
    
    # Energy indicators test
    text_energy = "Crude oil imports plunge as Brent prices hit OPEC quotas."
    sectors = fetcher.detect_sectors(text_energy)
    assert "Energy" in sectors
    
    # General fallback test
    text_gen = "Banana prices increase in local markets."
    sectors = fetcher.detect_sectors(text_gen)
    assert sectors == ["General"]

def test_detect_companies():
    fetcher = NewsFetcher()
    
    text1 = "Reliance Industries reports profit growth."
    companies1 = fetcher.detect_companies(text1)
    assert "RELIANCE" in companies1
    
    text2 = "Infosys wins IT cloud deal."
    companies2 = fetcher.detect_companies(text2)
    assert "INFY" in companies2
    
    text3 = "HDFC Bank launches credit card."
    companies3 = fetcher.detect_companies(text3)
    assert "HDFCBANK" in companies3
    
    text_none = "Orange exports increase."
    companies_none = fetcher.detect_companies(text_none)
    assert companies_none == ["None"]

def test_get_mock_news():
    fetcher = NewsFetcher()
    articles = fetcher.get_mock_news("economy", count=2)
    assert len(articles) == 2
    assert "title" in articles[0]
    assert "description" in articles[0]
    assert "publishedAt" in articles[0]
    assert articles[0]["source"]["name"] in ["Financial Times", "Bloomberg", "Reuters", "CNBC"]

def test_fetch_all_categories():
    fetcher = NewsFetcher()
    # Mocking API key as None to trigger mock fallbacks for all keywords
    fetcher.api_key = None
    all_news = fetcher.fetch_all_categories(page_size=1)
    
    assert len(all_news) > 0
    assert "headline" in all_news[0]
    assert "article" in all_news[0]
    assert "companies" in all_news[0]
    assert "sectors" in all_news[0]
    # Check sorted descending
    for i in range(len(all_news) - 1):
        assert all_news[i]["publication_time"] >= all_news[i+1]["publication_time"]

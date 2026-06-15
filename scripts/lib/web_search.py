"""
Web search connector.
Primary:  Brave Search API  (set BRAVE_API_KEY)
Fallback: DuckDuckGo instant answer API (no key, limited but functional)
"""

import os
import requests
from typing import List, Dict

BRAVE_URL      = "https://api.search.brave.com/res/v1/web/search"
DDG_URL        = "https://api.duckduckgo.com/"


def search_web(query: str, limit: int = 10, days: int = 30) -> List[Dict]:
    """
    Search the web for recent articles and discussions.

    Args:
        query:  Search terms
        limit:  Max results
        days:   Freshness hint (Brave respects this; DDG does not)
    Returns:
        List of result dicts with keys: title, url, description, source
    """
    brave_key = os.environ.get("BRAVE_API_KEY", "")
    if brave_key:
        return _brave_search(query, limit, days, brave_key)
    return _ddg_search(query, limit)


def _brave_search(query: str, limit: int, days: int, api_key: str) -> List[Dict]:
    """Brave Search API — 2,000 free queries/month."""
    freshness_map = {7: "pw", 30: "pm", 365: "py"}
    freshness = next((v for k, v in freshness_map.items() if days <= k), "py")

    headers = {
        "Accept":              "application/json",
        "Accept-Encoding":     "gzip",
        "X-Subscription-Token": api_key,
    }
    params = {
        "q":         query,
        "count":     min(limit, 20),
        "freshness": freshness,
        "search_lang": "en",
        # Exclude social platforms — they're covered by other connectors
        "result_filter": "web",
    }

    try:
        resp = requests.get(BRAVE_URL, headers=headers, params=params, timeout=12)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        return [{"error": str(e), "source": "web_brave"}]

    results = []
    for r in data.get("web", {}).get("results", []):
        url = r.get("url", "")
        # Skip Reddit/X/HN — covered by dedicated connectors
        if any(d in url for d in ["reddit.com", "x.com", "twitter.com", "news.ycombinator.com"]):
            continue
        results.append({
            "source":      "web",
            "title":       r.get("title", ""),
            "url":         url,
            "description": r.get("description", "")[:300],
            "site_name":   r.get("meta_url", {}).get("hostname", "").replace("www.", ""),
            "age":         r.get("age", ""),
        })
    return results


def _ddg_search(query: str, limit: int) -> List[Dict]:
    """
    DuckDuckGo fallback — uses the instant answer API.
    Returns fewer results but requires no API key.
    """
    params = {
        "q":      query,
        "format": "json",
        "no_html": "1",
        "skip_disambig": "1",
    }
    try:
        resp = requests.get(DDG_URL, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        return [{"error": str(e), "source": "web_ddg"}]

    results = []

    # RelatedTopics gives the most useful links
    for item in data.get("RelatedTopics", [])[:limit]:
        if isinstance(item, dict) and item.get("FirstURL"):
            results.append({
                "source":      "web",
                "title":       item.get("Text", "")[:100],
                "url":         item.get("FirstURL", ""),
                "description": item.get("Text", "")[:300],
                "site_name":   "DuckDuckGo",
                "age":         "",
            })

    # Abstract result (if any)
    if data.get("AbstractURL"):
        results.insert(0, {
            "source":      "web",
            "title":       data.get("Heading", query),
            "url":         data.get("AbstractURL", ""),
            "description": data.get("AbstractText", "")[:300],
            "site_name":   data.get("AbstractSource", ""),
            "age":         "",
        })

    return results[:limit]

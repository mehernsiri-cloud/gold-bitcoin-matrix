"""Free financial event-intelligence agent.

No paid LLM/API: RSS collection + deterministic, explainable rules.
Verification here means source/date/link validation and cross-source corroboration,
not independent fact-checking of the underlying claims.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import html
import json
import os
import re
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import requests

# Streamlit is needed only by dashboard rendering. The scheduled CLI collector
# must run in a lightweight GitHub Actions environment without installing Streamlit.
try:
    import streamlit as st
except ImportError:
    st = None

def _cache_data(*args, **kwargs):
    if st is not None:
        return st.cache_data(*args, **kwargs)
    return lambda function: function

try:
    import feedparser
except ImportError:
    feedparser = None

DATA_DIR = Path("data")
EVENTS_FILE = DATA_DIR / "financial_events.csv"
ALERTS_FILE = DATA_DIR / "financial_alerts.csv"
STATE_FILE = DATA_DIR / "financial_agent_state.json"
USER_AGENT = "Mozilla/5.0 (compatible; FinancialEventAgent/1.0)"

# Curated editorial, financial and institutional feeds. No API key required.
RSS_FEEDS = {
    "Reuters World (Google News)": "https://news.google.com/rss/search?q=site%3Areuters.com+world+economy+markets&hl=en-US&gl=US&ceid=US:en",
    "Reuters Business (Google News)": "https://news.google.com/rss/search?q=site%3Areuters.com+business+finance+markets&hl=en-US&gl=US&ceid=US:en",
    "Financial Times (Google News)": "https://news.google.com/rss/search?q=site%3Aft.com+markets+economy+central+banks&hl=en-US&gl=US&ceid=US:en",
    "CNBC Markets": "https://www.cnbc.com/id/100003114/device/rss/rss.html",
    "BBC World": "https://feeds.bbci.co.uk/news/world/rss.xml",
    "BBC Business": "https://feeds.bbci.co.uk/news/business/rss.xml",
    "France 24": "https://www.france24.com/fr/rss",
    "Franceinfo Monde": "https://www.franceinfo.fr/monde.rss",
    "ECB Press": "https://www.ecb.europa.eu/rss/press.html",
    "Federal Reserve": "https://www.federalreserve.gov/feeds/press_all.xml",
    "BleepingComputer Cyber": "https://www.bleepingcomputer.com/feed/",
    "The Record Cyber": "https://therecord.media/feed",
    "SecurityWeek Cyber": "https://www.securityweek.com/feed/",
    "CERT-FR": "https://www.cert.ssi.gouv.fr/alerte/feed/",
    "CISA Advisories": "https://www.cisa.gov/cybersecurity-advisories/all.xml",
    "Google News · SAP Cybersecurity": "https://news.google.com/rss/search?q=SAP%20(cyberattack%20OR%20%22cyber%20attack%22%20OR%20%22security%20incident%22%20OR%20intrusion%20OR%20GitHub%20OR%20%22source%20code%22)%20when%3A7d&hl=en-US&gl=US&ceid=US:en",
    "Google News · Critical Cyber Incidents": "https://news.google.com/rss/search?q=(cyberattack%20OR%20ransomware%20OR%20%22data%20breach%22%20OR%20intrusion)%20(critical%20infrastructure%20OR%20bank%20OR%20energy%20OR%20telecom)%20when%3A2d&hl=en-US&gl=US&ceid=US:en",
}

TOPICS = {
    "Central banks & rates": ["federal reserve", "fed ", "ecb", "bce", "interest rate", "rate cut", "rate hike", "central bank", "monetary policy", "powell", "lagarde"],
    "Inflation, debt & economy": ["inflation", "cpi", "pce", "recession", "gdp", "sovereign debt", "government debt", "default", "unemployment", "economic growth"],
    "Geopolitics & conflict": ["war ", "war:", "military", "missile", "attack", "invasion", "conflict", "ceasefire", "sanction", "sanctions", "iran", "ukraine", "russia", "israel", "taiwan", "nato", "strait of hormuz"],
    "Energy & commodities": ["oil", "crude", "brent", "wti", "natural gas", "lng", "opec", "gold", "silver", "copper", "uranium"],
    "Financial system & liquidity": ["bank failure", "banking crisis", "liquidity", "credit crunch", "capital control", "deposit", "contagion", "systemic risk", "insolvency", "bank run"],
    "Equity markets & companies": ["stock market", "shares", "equities", "earnings", "profit warning", "guidance", "layoffs", "merger", "acquisition", "ipo"],
    "Crypto & Bitcoin": ["bitcoin", "crypto", "cryptocurrency", "stablecoin", "sec ", "etf inflow", "etf outflow"],
    "AI, electricity & infrastructure": ["artificial intelligence", "data center", "data centre", "electricity demand", "power grid", "grid investment", "semiconductor", "chipmaker"],
    "Defence & aerospace": ["defence", "defense", "military spending", "arms", "missile system", "aerospace"],
    "Cybersecurity": ["cyberattack", "cyber attack", "ransomware", "data breach", "critical infrastructure", "zero-day", "security incident", "cyber incident", "security breach", "suspicious activity", "intrusion", "compromised", "credential theft", "source code", "github environment", "token theft", "supply chain attack", "hacked"],
    "Healthcare": ["healthcare", "pharma", "biotech", "drug approval", "clinical trial"],
    "FX & safe havens": ["swiss franc", "chf", "dollar", "dxy", "currency", "foreign exchange", "safe haven", "gold reserve"],
}
HIGH_IMPACT = ["emergency", "crisis", "default", "bank failure", "capital control", "invasion", "war ", "missile", "sanction", "rate decision", "rate cut", "rate hike", "intervention", "shutdown", "cyberattack", "cyber attack", "intrusion", "data breach", "compromised", "credential theft", "suspicious activity", "security incident", "cyber incident", "security breach", "source code", "github environment", "contagion", "liquidity"]
MEDIUM_IMPACT = ["inflation", "cpi", "recession", "earnings", "profit warning", "opec", "oil supply", "strike", "election", "regulation", "etf inflow", "etf outflow"]
POSITIVE = ["ceasefire", "rate cut", "approval", "record profit", "strong earnings", "deal reached", "stimulus", "inflow", "upgrade"]
NEGATIVE = ["attack", "war", "invasion", "default", "crisis", "downgrade", "profit warning", "recession", "sanction", "outflow", "bank failure", "ransomware"]
SOURCE_TRUST = {
    "Reuters": 5, "Financial Times": 5, "Federal Reserve": 5, "ECB": 5,
    "CNBC": 4, "BBC": 4, "France 24": 4, "Franceinfo": 4,
    "BleepingComputer": 4, "The Record": 4, "SecurityWeek": 4,
    "CERT-FR": 5, "CISA": 5,
}

# User-confirmed portfolio snapshot from broker screenshots and user-provided weights (Dec 2026).
# EUR values are taken from the latest screenshot where visible; smaller positions are estimated
# from the user's reported portfolio weights and an approximate portfolio value of €1,415.58.
# The historical "Investissement général" contribution line is NOT an asset and is excluded.
PORTFOLIO = [
    {"symbol":"VWCE","name":"Vanguard FTSE All-World UCITS ETF Acc","value_eur":247.95,"return_pct":0.0,"group":"Global equities","factors":["global_growth","rates","usd","equity_risk"]},
    {"symbol":"TTE","name":"TotalEnergies SE","value_eur":159.32,"return_pct":0.0,"group":"Energy","factors":["brent","gas","energy_supply","usd","rates"]},
    {"symbol":"ASML","name":"ASML Holding NV","value_eur":149.67,"return_pct":0.0,"group":"Semiconductors","factors":["ai_investment","semiconductor_demand","rates","usd","equity_risk"]},
    {"symbol":"GOLD","name":"Or (0,033176 XAU)","value_eur":112.07,"cost_eur":100.00,"return_pct":0.0,"group":"Gold / safe haven","factors":["real_rates","inflation","usd","geopolitics","liquidity","safe_haven"]},
    {"symbol":"WELS","name":"Amundi S&P Global Health Care ESG UCITS ETF","value_eur":100.93,"return_pct":0.0,"group":"Healthcare","factors":["healthcare","rates","usd","equity_risk"]},
    {"symbol":"XDWU","name":"Xtrackers MSCI World Utilities UCITS ETF","value_eur":97.85,"return_pct":0.0,"group":"Utilities","factors":["electricity","rates","regulation","usd"]},
    {"symbol":"XOM","name":"Exxon Mobil","value_eur":96.66,"return_pct":0.0,"group":"Energy","factors":["brent","gas","energy_supply","usd","rates"]},
    {"symbol":"O4JO","name":"iShares S&P 500 Equal Weight ETF","value_eur":52.52,"return_pct":0.0,"group":"US equities","factors":["us_growth","rates","usd","equity_risk"]},
    {"symbol":"TSM","name":"Taiwan Semiconductor Manufacturing","value_eur":81.25,"return_pct":0.0,"group":"Semiconductors","factors":["ai_investment","semiconductor_demand","taiwan_geopolitics","rates","usd","equity_risk"]},
    {"symbol":"AI","name":"Air Liquide S.A.","value_eur":62.12,"return_pct":0.0,"group":"Industrials","factors":["industrial_growth","energy_costs","rates","usd"]},
    {"symbol":"FTAI","name":"FTAI Aviation Ltd","value_eur":55.98,"return_pct":0.0,"group":"Aerospace","factors":["aviation","credit","rates","industrial_growth"]},
    {"symbol":"FRO","name":"Frontline Ltd.","value_eur":40.34,"return_pct":0.0,"group":"Shipping","factors":["tanker_rates","brent","trade_routes","energy_supply"]},
    {"symbol":"HO","name":"Thales","value_eur":30.44,"return_pct":0.0,"group":"Defence & technology","factors":["defence_budgets","geopolitics","cybersecurity","industrial_growth"]},
    {"symbol":"LMT","name":"Lockheed Martin","value_eur":30.15,"return_pct":0.0,"group":"Defence","factors":["defence_budgets","geopolitics","rates","usd"]},
    {"symbol":"RHM.DE","name":"Rheinmetall","value_eur":7.36,"return_pct":0.0,"group":"Defence","factors":["defence_budgets","geopolitics","industrial_growth","execution_risk"]},
]
CASH_EUR = 0.0  # Current cash balance not confirmed in the latest screenshots.
PORTFOLIO_TOTAL_EUR = 1324.61  # Sum of the listed asset values; historical contributions are excluded.
# Historical contributions are not holdings and are deliberately excluded from allocation and exposure.
PORTFOLIO_RETURN_PCT = 0.0

# Topic-to-portfolio transmission map. Directions are conditional sensitivities, not price forecasts.
IMPACT_MAP = {
    "Central banks & rates": {"positive":["TTE","XOM","FRO"],"negative":["XDWU","VWCE","WELS","O4JO","FTAI","AI","LMT","HO","GOLD"],"watch":["USD exposure in US-listed holdings"],"reason":"Une hausse des taux peut peser sur les valorisations et le financement ; l'effet devise et les anticipations de croissance peuvent compenser."},
    "Inflation, debt & economy": {"positive":["TTE","XOM","GOLD"],"negative":["XDWU","VWCE","WELS","O4JO","FTAI","AI"],"watch":["FRO","LMT","HO"],"reason":"Une inflation persistante peut retarder les baisses de taux ; l'effet dépend de sa composante énergie/salaires et de la réaction des rendements."},
    "Geopolitics & conflict": {"positive":["TTE","XOM","LMT","HO","GOLD"],"negative":["VWCE","O4JO","FTAI"],"watch":["FRO","XDWU","WELS","AI"],"reason":"Le canal dépend des sanctions, des flux énergétiques, des routes maritimes et des budgets de défense ; les valeurs défense ne montent pas mécaniquement."},
    "Energy & commodities": {"positive":["TTE","XOM"],"negative":["AI","WELS"],"watch":["FRO","VWCE","XDWU","O4JO"],"reason":"Un choc d'offre pétrolière peut soutenir les producteurs mais renchérir les coûts et peser sur la demande ; les tarifs des tankers dépendent aussi de l'offre de navires et des routes."},
    "Financial system & liquidity": {"positive":["GOLD"],"negative":["VWCE","WELS","XDWU","O4JO","FTAI"],"watch":["TTE","XOM","FRO","AI","LMT","HO"],"reason":"Un resserrement du crédit touche d'abord les actifs risqués et les entreprises dépendantes du financement ; rechercher des signes confirmés de contagion."},
    "AI, electricity & infrastructure": {"positive":["XDWU","AI"],"negative":[],"watch":["VWCE","O4JO"],"reason":"La hausse des investissements réseau et de la demande électrique peut soutenir utilities et fournisseurs industriels, sous réserve de valorisations, contrats et financement."},
    "Defence & aerospace": {"positive":["LMT","HO"],"negative":[],"watch":["FTAI","VWCE","O4JO"],"reason":"Les annonces budgétaires ne deviennent un catalyseur qu'après budgets votés, contrats attribués et calendrier d'exécution."},
    "Cybersecurity": {"positive":["HO"],"negative":[],"watch":["VWCE","O4JO"],"reason":"Thales a une exposition aux activités cyber, mais l'effet boursier dépend de l'ampleur de l'incident et des contrats ; un incident n'est pas automatiquement positif."},
    "Healthcare": {"positive":["WELS"],"negative":[],"watch":["VWCE","O4JO"],"reason":"Les décisions réglementaires et résultats cliniques peuvent toucher les composants santé ; l'ETF diversifié amortit les risques propres à une entreprise."},
    "Crypto & Bitcoin": {"positive":[],"negative":[],"watch":["VWCE","O4JO","XDWU"],"reason":"Aucune exposition directe au Bitcoin n'apparaît dans le portefeuille communiqué ; seul un effet indirect via liquidité et appétit pour le risque est possible."},
    "FX & safe havens": {"positive":["GOLD"],"negative":[],"watch":["VWCE","TTE","XOM","WELS","O4JO","LMT"],"reason":"Les variations EUR/USD affectent la conversion en euros des actifs et revenus en dollars ; le sens dépend de la devise de cotation, couverture et revenus."},
    "Equity markets & companies": {"positive":[],"negative":[],"watch":["VWCE","WELS","O4JO","XDWU","TTE","XOM","FTAI","FRO","AI","LMT","HO"],"reason":"L'impact dépend de l'entreprise ou de l'indice cité, de la surprise par rapport aux attentes et de la réaction du cours."},
}

COLUMNS = ["event_id", "published_at", "collected_at", "source", "domain", "title",
           "summary", "url", "topic", "impact_score", "priority", "sentiment",
           "confidence", "corroboration_count", "corroborating_sources",
           "why_it_matters", "verification_status"]


def _clean(value: str) -> str:
    value = re.sub(r"<[^>]+>", " ", str(value or ""))
    return re.sub(r"\s+", " ", html.unescape(value)).strip()


def _date(entry) -> datetime | None:
    for key in ("published", "updated", "created"):
        raw = entry.get(key)
        if not raw:
            continue
        try:
            dt = parsedate_to_datetime(raw)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        except Exception:
            try:
                return pd.to_datetime(raw, utc=True).to_pydatetime()
            except Exception:
                continue
    return None


def _event_id(title: str, url: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()
    return hashlib.sha256((normalized[:180] or url).encode("utf-8")).hexdigest()[:16]


def classify(title: str, summary: str, source: str, domain: str) -> dict:
    text = f"{title} {summary}".lower()
    matched = [(topic, sum(1 for word in words if word in text)) for topic, words in TOPICS.items()]
    matched = [(topic, count) for topic, count in matched if count]
    cyber_signals = ("cyberattack", "cyber attack", "ransomware", "data breach", "security incident", "suspicious activity", "intrusion", "compromised", "credential theft", "source code", "github environment", "token theft", "supply chain attack", "hacked")
    # Security incidents take precedence over generic words such as attack, which
    # otherwise risk being misclassified as geopolitics.
    topic = "Cybersecurity" if any(term in text for term in cyber_signals) else (max(matched, key=lambda x: x[1])[0] if matched else "Other / unclassified")
    high = sum(1 for word in HIGH_IMPACT if word in text)
    medium = sum(1 for word in MEDIUM_IMPACT if word in text)
    trust = next((score for brand, score in SOURCE_TRUST.items() if brand.lower() in source.lower() or brand.lower() in domain.lower()), 3)
    impact = min(100, 22 + high * 17 + medium * 8 + (12 if topic in ("Financial system & liquidity", "Geopolitics & conflict", "Cybersecurity") else 0))
    sentiment_hits = sum(1 for word in POSITIVE if word in text) - sum(1 for word in NEGATIVE if word in text)
    sentiment = "Positive" if sentiment_hits > 0 else "Negative" if sentiment_hits < 0 else "Mixed / unclear"
    return {"topic": topic, "impact_score": impact, "source_trust": trust, "sentiment": sentiment}


def collect_events(days: int = 4, max_per_feed: int = 30) -> tuple[pd.DataFrame, list[str]]:
    """Collect RSS feeds concurrently so a slow publisher cannot delay the whole scan."""
    if feedparser is None:
        return pd.DataFrame(columns=COLUMNS), ["feedparser is not installed"]
    DATA_DIR.mkdir(exist_ok=True)
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(days=days)

    def fetch_one(source: str, feed_url: str):
        try:
            response = requests.get(
                feed_url, headers={"User-Agent": USER_AGENT}, timeout=(4, 9)
            )
            response.raise_for_status()
            parsed = feedparser.parse(response.content)
            if not parsed.entries:
                return [], f"{source}: no RSS entries"
            feed_rows = []
            for entry in parsed.entries[:max_per_feed]:
                title = _clean(entry.get("title", ""))
                link = entry.get("link", "")
                published = _date(entry)
                if (not title or not link or
                        not urlparse(link).scheme.startswith("http") or
                        not published or published < cutoff or
                        published > now + timedelta(minutes=15)):
                    continue
                summary = _clean(entry.get("summary", entry.get("description", "")))[:3000]
                editorial_text = f"{title} {summary}".lower()
                # NVIDIA-specific corporate stories are deliberately outside this dashboard's remit.
                if any(term in editorial_text for term in ("nvidia", "jensen huang", "colette kress")):
                    continue

                source_meta = entry.get("source") or {}
                publisher = _clean(source_meta.get("title", ""))
                display_source = f"{source} · {publisher}" if source.startswith("Google News") and publisher else source
                source_link = source_meta.get("href") or source_meta.get("link") or link
                domain = urlparse(source_link).netloc.lower().removeprefix("www.")
                signals = classify(title, summary, display_source, domain)
                feed_rows.append({
                    "event_id": _event_id(title, link),
                    "published_at": published.isoformat(),
                    "collected_at": now.isoformat(),
                    "source": display_source,
                    "domain": domain,
                    "title": title,
                    "summary": summary,
                    "url": link,
                    **signals,
                    "priority": "P1" if signals["impact_score"] >= 75 else "P2" if signals["impact_score"] >= 55 else "P3" if signals["impact_score"] >= 35 else "P4",
                    "confidence": 0,
                    "corroboration_count": 1,
                    "corroborating_sources": display_source,
                    "why_it_matters": "",
                    "verification_status": "Source/date/link validated; corroboration pending",
                })
            return feed_rows, None
        except Exception as exc:
            return [], f"{source}: {type(exc).__name__}"

    rows, errors = [], []
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {
            executor.submit(fetch_one, source, feed_url): source
            for source, feed_url in RSS_FEEDS.items()
        }
        for future in as_completed(futures):
            try:
                feed_rows, error = future.result()
                rows.extend(feed_rows)
                if error:
                    errors.append(error)
            except Exception as exc:
                errors.append(f"{futures[future]}: {type(exc).__name__}")

    if not rows:
        return pd.DataFrame(columns=COLUMNS), errors

    df = pd.DataFrame(rows).sort_values("published_at", ascending=False)
    # Group identical headlines across publishers, keeping the newest and richest copy.
    df["_key"] = df["title"].str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip().str[:100]
    grouped = []
    for _, group in df.groupby("_key", sort=False):
        best = group.sort_values(
            ["published_at", "source_trust", "impact_score"],
            ascending=False,
        ).iloc[0].to_dict()
        sources = sorted(set(group["source"].astype(str)))
        domains = sorted(set(group["domain"].astype(str)))
        count = len(domains)
        best["corroboration_count"] = count
        best["corroborating_sources"] = "; ".join(sources)
        best["confidence"] = min(95, 35 + int(best["source_trust"]) * 8 + max(0, count - 1) * 12)
        best["verification_status"] = "Cross-source corroborated" if count >= 2 else "Single-source; not independently corroborated"
        best["impact_score"] = min(100, int(best["impact_score"]) + (8 if count >= 2 else 0))
        best["priority"] = "P1" if best["impact_score"] >= 75 else "P2" if best["impact_score"] >= 55 else "P3" if best["impact_score"] >= 35 else "P4"
        topic = best["topic"]
        best["why_it_matters"] = {
            "Financial system & liquidity": "Potential implications for funding conditions, counterparty risk and capital preservation.",
            "Geopolitics & conflict": "Could affect risk appetite, energy supply, safe-haven demand and market volatility.",
            "Central banks & rates": "May change rate expectations, bond yields, FX and equity valuations.",
            "Energy & commodities": "Could affect inflation expectations, energy producers and transport costs.",
            "AI, electricity & infrastructure": "Potential signal for electricity demand, grid investment and AI infrastructure.",
            "Defence & aerospace": "May influence defence budgets, procurement cycles and sector sentiment.",
            "Crypto & Bitcoin": "Potential impact on crypto regulation, flows, liquidity and volatility.",
            "Cybersecurity": "Potential operational, software supply-chain and customer-security implications; confirmation and scope must be distinguished.",
        }.get(topic, "Potential market relevance; impact needs follow-up against market prices and primary documents.")
        grouped.append(best)
    out = pd.DataFrame(grouped).drop(columns=["_key"], errors="ignore")
    return out.reindex(columns=COLUMNS + ["source_trust"]), errors

def persist_events(new_events: pd.DataFrame) -> tuple[int, int]:
    """Merge fresh events with the existing store, even when a feed returns zero rows."""
    DATA_DIR.mkdir(exist_ok=True)
    existing = pd.read_csv(EVENTS_FILE) if EVENTS_FILE.exists() and EVENTS_FILE.stat().st_size else pd.DataFrame(columns=COLUMNS)
    incoming = new_events.reindex(columns=COLUMNS) if new_events is not None else pd.DataFrame(columns=COLUMNS)
    combined = pd.concat([existing.reindex(columns=COLUMNS), incoming], ignore_index=True)
    if not combined.empty:
        # Purge stale NVIDIA stories already stored by earlier agent runs.
        combined_text = (combined["title"].fillna("").astype(str) + " " + combined["summary"].fillna("").astype(str)).str.lower()
        excluded = combined_text.str.contains(r"nvidia|jensen huang|colette kress", regex=True, na=False)
        combined = combined.loc[~excluded].copy()
        combined = combined.drop_duplicates("event_id", keep="last")  # incoming updates replace stale copies of the same event
        combined["published_at"] = pd.to_datetime(combined["published_at"], errors="coerce", utc=True)
        combined = combined.dropna(subset=["published_at"]).sort_values("published_at", ascending=False)
        combined = combined[combined["published_at"] >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=45)]
    added = max(0, len(combined) - len(existing.drop_duplicates("event_id")))
    combined.to_csv(EVENTS_FILE, index=False)
    # Alert only P1-P3; P4 remains searchable in the event log.
    alerts = combined[combined["priority"].isin(["P1", "P2", "P3"])].copy() if not combined.empty else pd.DataFrame(columns=COLUMNS)
    alerts.to_csv(ALERTS_FILE, index=False)
    STATE_FILE.write_text(json.dumps({"last_run_utc": datetime.now(timezone.utc).isoformat(),
        "events_total": int(len(combined)), "alerts_total": int(len(alerts)),
        "new_events": int(added)}, indent=2), encoding="utf-8")
    return added, len(alerts)


def run_agent(days: int = 7) -> dict:
    events, errors = collect_events(days=days)
    added, alert_count = persist_events(events)
    return {"collected": int(len(events)), "new_events": added, "alerts_total": alert_count,
            "errors": errors, "run_at": datetime.now(timezone.utc).isoformat()}


def _decision_view(df: pd.DataFrame) -> pd.DataFrame:
    """Select market-moving topics and attach a concise investor interpretation."""
    if df.empty:
        return df.copy()
    out = df.copy()
    out["published_at"] = pd.to_datetime(out["published_at"], errors="coerce", utc=True)
    out = out.dropna(subset=["published_at"])
    text = (out["title"].fillna("").astype(str) + " " + out["summary"].fillna("").astype(str)).str.lower()
    noise = ["sex scandal", "celebrity", "reality tv", "dating", "royal family", "football transfer", "movie star", "pop star", "gossip", "influencer"]
    # The dashboard is a macro/portfolio monitor, not a single-company celebrity or CEO feed.
    excluded_names = ["nvidia", "jensen huang", "colette kress"]
    out = out[
        ~text.loc[out.index].apply(
            lambda value: any(k in value for k in noise + excluded_names)
        )
    ].copy()
    lenses = {
        "Central banks & rates": ("Taux, obligations, devises et valorisation des actions", "Une inflexion des banques centrales peut modifier rapidement les anticipations de taux et les valorisations.", "Surveiller les rendements obligataires et les anticipations de taux ; ne pas agir sur un titre seul.", "SURVEILLER LES TAUX"),
        "Inflation, debt & economy": ("Inflation, croissance, crédit et pouvoir d'achat", "Une surprise macroéconomique peut déplacer les taux, les devises et l'appétit pour le risque.", "Attendre la donnée confirmée puis observer la réaction des taux et des indices.", "ATTENDRE CONFIRMATION"),
        "Geopolitics & conflict": ("Pétrole, transport, défense, devises refuges et volatilité", "Le risque devient financier s'il perturbe l'approvisionnement, les routes commerciales, les sanctions ou les flux de capitaux.", "Vérifier les conséquences concrètes sur énergie, transport maritime, or et actifs refuges.", "VÉRIFIER L'IMPACT MARCHÉ"),
        "Energy & commodities": ("Brent, gaz, inflation et producteurs d'énergie", "Un choc d'offre peut affecter les marges des producteurs, les coûts de transport et l'inflation.", "Comparer l'annonce aux prix et aux volumes réellement perturbés.", "SURVEILLER LES PRIX"),
        "Financial system & liquidity": ("Liquidité, banques, crédit et risque de contrepartie", "C'est un signal de préservation du capital si dépôts, financement ou paiements sont touchés.", "Rechercher des confirmations auprès des autorités et de plusieurs sources indépendantes.", "VÉRIFICATION PRIORITAIRE"),
        "AI, electricity & infrastructure": ("Électricité, réseaux, semi-conducteurs et investissement IA", "Peut signaler une évolution structurelle de la demande électrique et des dépenses d'infrastructure.", "Distinguer contrats financés et projets annoncés ; surveiller résultats et carnets de commandes.", "SUIVRE LES FONDAMENTAUX"),
        "Defence & aerospace": ("Budgets de défense, commandes et industriels", "L'effet dépend des budgets votés, contrats attribués et calendriers de livraison.", "Vérifier les financements et commandes réels avant toute conclusion sectorielle.", "VÉRIFIER LES CONTRATS"),
        "Crypto & Bitcoin": ("Bitcoin, liquidité globale, réglementation et flux ETF", "Les flux et conditions de liquidité peuvent amplifier les mouvements à court terme.", "Comparer l'annonce aux flux, volumes et prix ; tenir compte de la volatilité.", "SURVEILLER LES FLUX"),
        "Healthcare": ("Santé mondiale, médicaments et réglementation", "Les résultats cliniques, décisions réglementaires et dépenses de santé peuvent influencer les composants de l'ETF GLHL.", "Distinguer les annonces scientifiques des autorisations et résultats financiers ; surveiller l'impact sur GLHL.", "SUIVRE LA SANTÉ"),
        "Cybersecurity": ("Risque opérationnel et infrastructures critiques", "Un incident devient systémique s'il touche paiements, énergie, télécoms ou fournisseurs majeurs.", "Vérifier l'ampleur et les systèmes touchés avant d'extrapoler.", "ÉVALUER L'AMPLEUR"),
        "FX & safe havens": ("EUR/CHF, dollar, or et flux refuges", "Les mouvements de change influencent la valeur en euros des actifs en devises.", "Comparer le mouvement aux taux et au contexte de risque avant toute réallocation.", "SURVEILLER LES DEVISES"),
        "Equity markets & companies": ("Résultats, guidance, crédit et sentiment actions", "L'impact dépend de l'écart entre résultats publiés, attentes et perspectives.", "Comparer les chiffres aux attentes puis observer la réaction du cours.", "COMPARER AUX ATTENTES"),
    }
    out = out[out["topic"].isin(lenses)].copy()
    if out.empty:
        return out
    out["decision_channel"] = out["topic"].map(lambda t: lenses[t][0])
    out["decision_why"] = out["topic"].map(lambda t: lenses[t][1])
    out["decision_action"] = out["topic"].map(lambda t: lenses[t][2])
    out["decision_tag"] = out["topic"].map(lambda t: lenses[t][3])
    for col, default in [("impact_score", 0), ("confidence", 0), ("corroboration_count", 1)]:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(default)
    now = pd.Timestamp.now(tz="UTC")
    # Front-page intelligence is a 7-day rolling window. Strong recency decay
    # prevents one older headline from monopolising a topic for several days.
    out = out.loc[out["published_at"] >= now - pd.Timedelta(days=7)].copy()
    age = (now - out["published_at"]).dt.total_seconds().clip(lower=0) / 3600
    recency = (8 / (8 + age)).clip(0.02, 1.0)
    out["decision_score"] = (out["impact_score"] * .55 + out["confidence"] * .25 + out["corroboration_count"].clip(upper=3) * 7) * recency
    out = out.sort_values(["decision_score", "published_at"], ascending=False)
    # Keep multiple distinct stories per topic; only exact event IDs are removed.
    return out.drop_duplicates(subset=["event_id"], keep="first").head(100)


def _portfolio_impact(topic: str) -> dict:
    mapping = IMPACT_MAP.get(topic, {})
    by_symbol = {p["symbol"]: p for p in PORTFOLIO}
    return {
        "positive": [by_symbol[x] for x in mapping.get("positive", []) if x in by_symbol],
        "negative": [by_symbol[x] for x in mapping.get("negative", []) if x in by_symbol],
        "watch": [by_symbol[x] for x in mapping.get("watch", []) if x in by_symbol],
        "reason": mapping.get("reason", "Transmission au portefeuille non suffisamment établie."),
    }


def _event_polarity(row: pd.Series) -> tuple[int, str]:
    """Return event-specific transmission direction, not generic article sentiment."""
    text = f"{row.get('title','')} {row.get('summary','')}".lower()
    topic = str(row.get("topic", ""))
    hawkish = ["higher than expected", "above expectations", "hotter", "accelerat", "rate hike", "hawkish", "inflation rises", "inflation higher"]
    dovish = ["below expectations", "cooler than expected", "slowing inflation", "disinflation", "rate cut", "dovish", "inflation falls"]
    escalation = ["escalat", "attack", "invasion", "missile", "blockade", "sanction", "strike", "war"]
    deescalation = ["ceasefire", "peace deal", "de-escalat", "deal reached", "truce"]
    positive = ["beats estimates", "above expectations", "record profit", "upgrade", "approval", "strong earnings", "deal reached"]
    negative = ["misses estimates", "below expectations", "profit warning", "downgrade", "default", "bank failure", "recession"]
    if topic in ("Central banks & rates", "Inflation, debt & economy"):
        if any(k in text for k in hawkish): return -1, "Surprise restrictive : pression potentielle sur les taux et les valorisations."
        if any(k in text for k in dovish): return 1, "Surprise désinflationniste/dovish : détente potentielle des taux."
    if topic == "Geopolitics & conflict":
        if any(k in text for k in escalation): return -1, "Escalade : hausse possible de l'aversion au risque et perturbation des flux."
        if any(k in text for k in deescalation): return 1, "Désescalade : détente possible des primes de risque et des coûts logistiques."
    if topic == "Energy & commodities":
        if any(k in text for k in ["supply disruption", "production cut", "oil output cut", "pipeline attack", "supply outage"]):
            return 1, "Choc d'offre énergétique : soutien possible aux producteurs, mais pression sur les coûts."
        if any(k in text for k in ["supply increase", "output increase", "production rises", "oil glut"]):
            return -1, "Détente de l'offre : pression possible sur les producteurs, bénéfice potentiel pour les coûts."
    if any(k in text for k in negative): return -1, "Surprise défavorable explicitement identifiée dans l'événement."
    if any(k in text for k in positive): return 1, "Surprise favorable explicitement identifiée dans l'événement."
    return 0, "Direction non établie par le titre : les deux branches restent ouvertes."


def _event_exposure(topic: str) -> dict:
    mapping = IMPACT_MAP.get(topic, {})
    return {
        "positive": list(mapping.get("positive", [])),
        "negative": list(mapping.get("negative", [])),
        "watch": list(mapping.get("watch", [])),
        "reason": mapping.get("reason", "Transmission au portefeuille non suffisamment établie."),
    }


def _event_scenario(row: pd.Series, live: dict) -> dict | None:
    """Event-specific portfolio sensitivity. Explicitly heuristic; no generic volatility curve."""
    title = str(row.get("title", ""))
    text = f"{title} {row.get('summary','')}".lower()
    topic = str(row.get("topic", ""))
    # Distinct transmission fingerprints: percentage move assumptions for a moderate event.
    # Values are illustrative sensitivities, not forecasts or measured causal betas.
    profiles = [
        (["inflation", "cpi", "pce", "hotter than expected", "higher than expected"], "Inflation surprise",
         {"VWCE":-0.65,"TTE":0.20,"WELS":-0.35,"XOM":0.15,"XDWU":-0.90,"AI":-0.45,"O4JO":-0.70,"FTAI":-0.75,"FRO":0.05,"LMT":-0.15,"HO":-0.15,"GOLD":0.45}),
        (["fed", "federal reserve", "rate hike", "hawkish", "higher for longer", "ecb", "interest rate"], "Taux plus élevés",
         {"VWCE":-0.80,"TTE":-0.10,"WELS":-0.55,"XOM":-0.10,"XDWU":-1.00,"AI":-0.65,"O4JO":-0.85,"FTAI":-0.90,"FRO":-0.10,"LMT":-0.30,"HO":-0.25,"GOLD":-0.65}),
        (["hormuz", "oil supply", "oil disruption", "opec", "brent", "crude", "pipeline"], "Choc d'offre énergétique",
         {"VWCE":-0.25,"TTE":0.90,"WELS":-0.20,"XOM":0.85,"XDWU":-0.45,"AI":-0.35,"O4JO":-0.30,"FTAI":-0.25,"FRO":0.35,"LMT":0.05,"HO":0.05,"GOLD":0.20}),
        (["war", "invasion", "missile", "escalation", "sanction", "ceasefire"], "Choc géopolitique",
         {"VWCE":-0.85,"TTE":0.40,"WELS":-0.35,"XOM":0.35,"XDWU":-0.35,"AI":-0.30,"O4JO":-0.90,"FTAI":-0.65,"FRO":-0.55,"LMT":0.35,"HO":0.35,"GOLD":0.85}),
        (["data center", "data centre", "electricity demand", "power grid", "grid investment", "ai infrastructure"], "Investissements IA & électricité",
         {"VWCE":0.15,"TTE":0.00,"WELS":0.00,"XOM":0.00,"XDWU":0.95,"AI":0.75,"O4JO":0.20,"FTAI":0.00,"FRO":0.00,"LMT":0.00,"HO":0.10}),
        (["defence budget", "defense budget", "military spending", "arms contract", "missile system", "procurement"], "Commandes & budgets défense",
         {"VWCE":0.05,"TTE":0.00,"WELS":0.00,"XOM":0.00,"XDWU":0.00,"AI":0.05,"O4JO":0.05,"FTAI":0.10,"FRO":0.00,"LMT":0.85,"HO":0.75}),
        (["cyberattack", "cyber attack", "ransomware", "data breach", "zero-day", "security incident", "suspicious activity", "source code", "github", "credential", "token theft", "compromised", "intrusion"], "Incident cyber / chaîne logicielle",
         {"VWCE":-0.10,"TTE":0.00,"WELS":0.00,"XOM":0.00,"XDWU":0.00,"AI":0.00,"O4JO":-0.10,"FTAI":0.00,"FRO":0.00,"LMT":0.15,"HO":0.65}),
        (["clinical trial", "drug approval", "healthcare", "pharma"], "Catalyseur santé",
         {"VWCE":0.05,"TTE":0.00,"WELS":0.65,"XOM":0.00,"XDWU":0.00,"AI":0.00,"O4JO":0.05,"FTAI":0.00,"FRO":0.00,"LMT":0.00,"HO":0.00}),
        (["bank failure", "liquidity", "credit crunch", "banking crisis", "default"], "Stress de liquidité / crédit",
         {"VWCE":-1.00,"TTE":-0.45,"WELS":-0.60,"XOM":-0.45,"XDWU":-0.70,"AI":-0.65,"O4JO":-1.10,"FTAI":-1.25,"FRO":-0.80,"LMT":-0.35,"HO":-0.35,"GOLD":0.75}),
    ]
    selected = next((p for p in profiles if any(k in text for k in p[0])), None)
    if not selected:
        return None
    _, event_type, impacts = selected
    # Event intensity depends on explicit surprise / disruption language and corroboration.
    intensity = 1.0
    if any(k in text for k in ["unexpected", "higher than expected", "below expectations", "emergency", "halt", "shutdown", "attack", "default", "invasion", "suspicious activity", "source code", "credential", "token theft", "compromised"]):
        intensity = 1.5
    if any(k in text for k in ["minor", "slight", "marginal", "in line with expectations"]):
        intensity = 0.55
    confidence = float(pd.to_numeric(pd.Series([row.get("confidence", 0)]), errors="coerce").fillna(0).iloc[0])
    corroboration = int(pd.to_numeric(pd.Series([row.get("corroboration_count", 1)]), errors="coerce").fillna(1).iloc[0])
    evidence_factor = min(1.0, 0.65 + confidence / 250 + max(0, corroboration-1)*0.08)
    holdings = live["holdings"].set_index("symbol")
    baseline = float(live["total"])
    base = {}; favorable = {}; adverse = {}; rows=[]
    for symbol, pct in impacts.items():
        if symbol not in holdings.index or abs(pct) < 0.04: continue
        value=float(holdings.loc[symbol,"value_eur"])
        # Directional impact is specific to the event and the security's economic exposure.
        central=pct*intensity*evidence_factor
        # Best/worst are alternative event outcomes, not the same volatility band for every headline.
        favorable_pct=central*0.45
        adverse_pct=central*1.65
        base[symbol]=value
        favorable[symbol]=value*(1+favorable_pct/100)
        adverse[symbol]=value*(1+adverse_pct/100)
        rows.append({"symbol":symbol,"value_eur":value,"impact_pct":central,
                     "favorable_eur":value*favorable_pct/100,"adverse_eur":value*adverse_pct/100})
    if not rows: return None
    current=float(sum(base.values()))
    favorable_delta=sum(favorable[k]-base[k] for k in base)
    adverse_delta=sum(adverse[k]-base[k] for k in base)
    return {"event_type":event_type,"rows":rows,"exposed_value":current,
            "favorable_delta":favorable_delta,"adverse_delta":adverse_delta,
            "favorable_pct":(favorable_delta/current*100 if current else 0),            "adverse_pct":(adverse_delta/current*100 if current else 0),
            "baseline":baseline,"affected_count":len(rows),"intensity":intensity,
            "evidence_factor":evidence_factor}


YF_SYMBOLS={"VWCE":"VWCE.DE","TTE":"TTE.PA","WELS":"WELS.PA","XOM":"XOM","XDWU":"XDWU.DE","AI":"AI.PA","O4JO":"O4JO.DE","FTAI":"FTAI","FRO":"FRO","LMT":"LMT","HO":"HO.PA","ASML":"ASML.AS","TSM":"TSM","RHM.DE":"RHM.DE","GOLD":"GC=F"}
QUOTE_CURRENCY={"XOM":"USD","FTAI":"USD","FRO":"USD","LMT":"USD","O4JO":"EUR","GOLD":"USD"}
QUOTE_BASELINE_FILE=DATA_DIR/"portfolio_quote_baseline_v2.json"


def _portfolio_live_snapshot():
    try:
        import yfinance as yf
        symbols=list(YF_SYMBOLS.values())+["EURUSD=X","EURGBP=X"]
        raw=yf.download(symbols,period="6mo",interval="1d",auto_adjust=True,group_by="ticker",progress=False,threads=True)
        if raw.empty: return None,"Yahoo Finance n'a retourné aucun cours."
        close={}
        for sym in symbols:
            try:
                series=raw[sym]["Close"].dropna()
                if not series.empty: close[sym]=series
            except Exception: pass
        baseline={}
        if QUOTE_BASELINE_FILE.exists():
            try: baseline=json.loads(QUOTE_BASELINE_FILE.read_text(encoding="utf-8"))
            except Exception: baseline={}
        latest={}; histories={}
        fx_usd=close.get("EURUSD=X")
        fx_gbp=close.get("EURGBP=X")
        for p in PORTFOLIO:
            sym=p["symbol"]
            # Some broker lines (e.g. "Investissement général") are not identified securities.
            # Keep their broker value in the portfolio, but do not attempt a Yahoo lookup.
            yf_sym=YF_SYMBOLS.get(sym)
            if not yf_sym or yf_sym not in close: continue
            s=close[yf_sym].dropna()
            cur=QUOTE_CURRENCY.get(sym,"EUR")
            if cur=="USD":
                if fx_usd is None: continue
                s=s/fx_usd.reindex(s.index).ffill()
            elif cur=="GBP":
                if fx_gbp is None: continue
                s=s/fx_gbp.reindex(s.index).ffill()
            s=s.dropna()
            if s.empty: continue
            histories[sym]=s
            latest[sym]=float(s.iloc[-1])
            if sym not in baseline:
                baseline[sym]={"price_eur":latest[sym],"anchor_value_eur":float(p["value_eur"])}
        QUOTE_BASELINE_FILE.write_text(json.dumps(baseline,indent=2),encoding="utf-8")
        # Broker-confirmed snapshot is the anchor. Live prices only move each line from this anchor.
        # Scale only broker holdings to the broker snapshot. Gold is a separate asset class
        # Gold is already included in the broker screenshot total at €104.61; do not add a second gold line.
        anchor_positions=sum(float(p["value_eur"]) for p in PORTFOLIO if p["symbol"] != "GOLD")
        scale=(PORTFOLIO_TOTAL_EUR-CASH_EUR-112.07)/anchor_positions if anchor_positions else 1.0
        rows=[]
        for p in PORTFOLIO:
            sym=p["symbol"]
            anchor=float(p["value_eur"]) if sym == "GOLD" else float(p["value_eur"])*scale
            if sym in latest and sym in baseline:
                b=baseline[sym]
                value=anchor*latest[sym]/float(b["price_eur"])
                quote_change=(latest[sym]/float(b["price_eur"])-1)*100
            else:
                value=anchor
                quote_change=0.0
            rows.append({"symbol":sym,"value_eur":value,"change_pct":quote_change,"anchor_value_eur":anchor,"quote_available":sym in latest})
        holdings=pd.DataFrame(rows)
        total=float(holdings.value_eur.sum()+CASH_EUR)
        broker_total=float(holdings.loc[holdings["symbol"] != "GOLD","value_eur"].sum()+CASH_EUR)
        # Return is calculated only on the broker portfolio: the gold cost basis is not known.
        anchor_cost=PORTFOLIO_TOTAL_EUR-CASH_EUR
        perf=None  # No broker-wide PRU/performance figure is visible in the supplied screenshots.
        updated=max(s.index.max() for s in histories.values()) if histories else pd.Timestamp.now(tz="UTC")
        return {"holdings":holdings,"total":total,"broker_total":broker_total,"initial":anchor_cost,"perf":perf,"histories":histories,"updated":updated},None
    except Exception as exc:
        return None,f"Erreur cours : {type(exc).__name__}: {exc}"



# -------------------------------------------------------------------
# PORTFOLIO ENRICHMENT — TOP 5 OPPORTUNITIES
# -------------------------------------------------------------------
# Seed list is a fallback and adds thematic names not always present in index tables.
# The live universe below is rebuilt from major global index constituents.
ENRICHMENT_CANDIDATES = [
    {"symbol": "MSFT", "name": "Microsoft", "type": "Action", "theme": "Logiciels · cloud · IA", "color": "#4776C8", "reason": "FY2026 : Azure progresse de 41 % et Microsoft Cloud de 27 %, tandis que les engagements commerciaux restant à exécuter atteignent 678 Md$ (+84 %), donnant une forte visibilité sur les revenus futurs."},
    {"symbol": "GOOGL", "name": "Alphabet", "type": "Action", "theme": "Publicité · cloud · IA", "color": "#168C87", "reason": "T3 2026 : Google Cloud croît de 103 % à 30,7 Md$ et la recherche de 12 %, montrant qu'Alphabet monétise l'IA tout en conservant un moteur publicitaire majeur."},
    {"symbol": "SAP", "name": "SAP", "type": "Action", "theme": "Logiciels d'entreprise", "color": "#D49A28", "reason": "S1 2026 : le carnet de commandes cloud courant atteint 22,9 Md€ (+27 %) et le chiffre d'affaires cloud progresse de 22 %, apportant visibilité et revenus récurrents."},
    {"symbol": "ASML", "name": "ASML", "type": "Action", "theme": "Semi-conducteurs", "color": "#7656B5", "reason": "T3 2026 : ventes record de 11,7 Md€ et marge brute de 57,5 % ; ASML indique que sa capacité prévue pour 2027–2028 ne suffira pas à répondre à la demande de ses clients."},
    {"symbol": "V", "name": "Visa", "type": "Action", "theme": "Paiements", "color": "#C44E62", "reason": "Exercice 2026 : chiffre d'affaires +15 %, volume de paiements +9 % et transactions transfrontalières +13 %, confirmant la croissance du réseau de paiement mondial."},
    {"symbol": "DBK.DE", "name": "Deutsche Bank", "type": "Action", "theme": "Banques / finance", "color": "#4776C8", "reason": "9 premiers mois 2026 : bénéfice après impôt record de 5,9 Md€ (+7 %) et ratio coûts/revenus ramené à 61,4 % ; la hausse des provisions de crédit reste un risque à surveiller."},
    {"symbol": "ALV.DE", "name": "Allianz", "type": "Action", "theme": "Assurance / finance", "color": "#168C87", "reason": "9 premiers mois 2026 : résultat opérationnel record de 14,1 Md€ (+7,8 %) et ratio de solvabilité Solvency II de 219 %, combinant progression des bénéfices et coussin de capital élevé."},
    {"symbol": "CARL-B.CO", "name": "Carlsberg", "type": "Action", "theme": "Biens de consommation", "color": "#D49A28", "reason": "T3 2026 : chiffre d'affaires organique +3 %, catégories de croissance en volume +5 % et boissons sans alcool +11 % ; la faiblesse de l'Asie (-6,7 % en volume) reste un risque."},
    {"symbol": "EUNI.L", "name": "iShares MSCI Emerging Markets Small Cap UCITS ETF", "type": "ETF UCITS", "theme": "Marchés émergents", "color": "#7656B5", "reason": "L'ETF répartit l'exposition sur 1 783 petites capitalisations émergentes ; ses dix premières lignes pèsent 4,77 %, mais les frais de 0,74 % et le poids de Taïwan (26,46 %) comptent."},
    {"symbol": "XDJP.DE", "name": "Xtrackers Nikkei 225 UCITS ETF", "type": "ETF UCITS", "theme": "Japon", "color": "#C44E62", "reason": "L'ETF donne accès à 225 grandes sociétés japonaises, notamment dans les semi-conducteurs et l'automatisation ; attention, ses dix premières lignes représentent 47,09 % du portefeuille."},

    {"symbol":"NOVO-B.CO","name":"Novo Nordisk","type":"Action","theme":"Santé","color":"#168C87","reason":"Pharmacie et traitements métaboliques ; concurrence à surveiller."},
    {"symbol":"LLY","name":"Eli Lilly","type":"Action","theme":"Santé","color":"#168C87","reason":"Traitements métaboliques ; valorisation et concurrence à surveiller."},
    {"symbol":"JNJ","name":"Johnson & Johnson","type":"Action","theme":"Santé défensive","color":"#168C87","reason":"Activités diversifiées en santé."},
    {"symbol":"TSM","name":"TSMC","type":"Action","theme":"Semi-conducteurs","color":"#7656B5","reason":"Fonderie avancée au cœur de la chaîne des puces."},
    {"symbol":"AVGO","name":"Broadcom","type":"Action","theme":"Semi-conducteurs · logiciels","color":"#7656B5","reason":"Semi-conducteurs réseau et logiciels d'infrastructure."},
    {"symbol":"AMD","name":"AMD","type":"Action","theme":"Semi-conducteurs · IA","color":"#7656B5","reason":"Processeurs et accélérateurs ; concurrence élevée."},
    {"symbol":"AMZN","name":"Amazon","type":"Action","theme":"E-commerce · cloud","color":"#4776C8","reason":"AWS et commerce en ligne."},
    {"symbol":"ORCL","name":"Oracle","type":"Action","theme":"Logiciels · cloud","color":"#4776C8","reason":"Logiciels d'entreprise et infrastructure cloud."},
    {"symbol":"COST","name":"Costco","type":"Action","theme":"Distribution défensive","color":"#D49A28","reason":"Distribution à adhésion ; valorisation à surveiller."},
    {"symbol":"WMT","name":"Walmart","type":"Action","theme":"Distribution défensive","color":"#D49A28","reason":"Distribution alimentaire et omnicanale."},
    {"symbol":"KO","name":"Coca-Cola","type":"Action","theme":"Consommation défensive","color":"#D49A28","reason":"Marques mondiales et demande résiliente."},
    {"symbol":"XOM","name":"Exxon Mobil","type":"Action","theme":"Énergie · pétrole","color":"#B7791F","reason":"Production et raffinage ; sensibilité au pétrole."},
    {"symbol":"TTE.PA","name":"TotalEnergies","type":"Action","theme":"Énergie diversifiée","color":"#B7791F","reason":"Pétrole, gaz, GNL et électricité."},
    {"symbol":"SHEL","name":"Shell","type":"Action","theme":"Énergie · GNL","color":"#B7791F","reason":"Gaz naturel liquéfié et production énergétique."},
    {"symbol":"NEE","name":"NextEra Energy","type":"Action","theme":"Utilities · renouvelables","color":"#168C87","reason":"Réseaux électriques et renouvelables ; sensibilité aux taux."},
    {"symbol":"RTX","name":"RTX","type":"Action","theme":"Défense · aéronautique","color":"#4776C8","reason":"Défense et systèmes aéronautiques."},
    {"symbol":"AIR.PA","name":"Airbus","type":"Action","theme":"Aéronautique","color":"#4776C8","reason":"Carnets de commandes aéronautiques ; risques industriels."},
    {"symbol":"MC.PA","name":"LVMH","type":"Action","theme":"Luxe","color":"#C44E62","reason":"Marques mondiales ; sensibilité à la demande haut de gamme."},
    {"symbol":"OR.PA","name":"L'Oréal","type":"Action","theme":"Consommation · beauté","color":"#D49A28","reason":"Marques mondiales et diversification géographique."},
    {"symbol":"IWDA.AS","name":"iShares Core MSCI World","type":"ETF UCITS","theme":"Actions mondiales","color":"#7656B5","reason":"Exposition large aux marchés développés."},
    {"symbol":"EIMI.L","name":"iShares Core MSCI EM IMI","type":"ETF UCITS","theme":"Marchés émergents","color":"#7656B5","reason":"Exposition large aux marchés émergents."},
    # NVIDIA is explicitly included as a core semiconductor / AI name.
    {"symbol":"NVDA","name":"NVIDIA","type":"Action","theme":"Semi-conducteurs · IA","color":"#76B900","reason":"Concepteur majeur de GPU et plateformes de calcul IA ; analyser croissance, valorisation, marges et cycle d'investissement."},
    {"symbol":"META","name":"Meta Platforms","type":"Action","theme":"Communication · publicité · IA","color":"#4776C8","reason":"Plateformes sociales mondiales et investissements IA ; suivre monétisation, capex et marges."},
    {"symbol":"NFLX","name":"Netflix","type":"Action","theme":"Communication · médias","color":"#C44E62","reason":"Streaming mondial ; suivre croissance des abonnés, revenus publicitaires et valorisation."},
    {"symbol":"CRM","name":"Salesforce","type":"Action","theme":"Logiciels · cloud","color":"#4776C8","reason":"Logiciels CRM et données d'entreprise ; suivre croissance récurrente et génération de trésorerie."},
    {"symbol":"ADBE","name":"Adobe","type":"Action","theme":"Logiciels · création · IA","color":"#4776C8","reason":"Logiciels créatifs et documentaires ; suivre monétisation IA et évolution des abonnements."},
    {"symbol":"QCOM","name":"Qualcomm","type":"Action","theme":"Semi-conducteurs","color":"#7656B5","reason":"Puces mobiles, automobile et edge AI ; suivre diversification et cycle des smartphones."},
    {"symbol":"MU","name":"Micron Technology","type":"Action","theme":"Semi-conducteurs · mémoire","color":"#7656B5","reason":"Mémoire DRAM et HBM ; activité cyclique liée aux serveurs et à l'IA."},
    {"symbol":"INTC","name":"Intel","type":"Action","theme":"Semi-conducteurs","color":"#7656B5","reason":"Fabrication et conception de puces ; restructuration et investissements industriels à surveiller."},
    {"symbol":"ARM","name":"Arm Holdings","type":"Action","theme":"Semi-conducteurs · architecture","color":"#7656B5","reason":"Architecture de processeurs sous licence ; valorisation et croissance des royalties à examiner."},
    {"symbol":"PLTR","name":"Palantir","type":"Action","theme":"Logiciels · IA","color":"#4776C8","reason":"Logiciels d'analyse de données et IA ; croissance forte potentielle mais valorisation à contrôler."},
    {"symbol":"BABA","name":"Alibaba","type":"Action","theme":"E-commerce · cloud","color":"#D49A28","reason":"E-commerce et cloud chinois ; risque réglementaire, géopolitique et de gouvernance."},
    {"symbol":"SIE.DE","name":"Siemens","type":"Action","theme":"Industrie · automatisation","color":"#4776C8","reason":"Automatisation, électrification et logiciels industriels."},
    {"symbol":"RHM.DE","name":"Rheinmetall","type":"Action","theme":"Défense","color":"#4776C8","reason":"Défense européenne ; carnet de commandes et valorisation à surveiller."},
    {"symbol":"SU.PA","name":"Schneider Electric","type":"Action","theme":"Électrification · automatisation","color":"#168C87","reason":"Gestion énergétique, centres de données et automatisation."},
    {"symbol":"SAF.PA","name":"Safran","type":"Action","theme":"Aéronautique · défense","color":"#4776C8","reason":"Moteurs et équipements aéronautiques ; cycle de maintenance et production."},
    {"symbol":"BNP.PA","name":"BNP Paribas","type":"Action","theme":"Banques","color":"#168C87","reason":"Banque européenne diversifiée ; sensibilité aux taux et au risque de crédit."},
    {"symbol":"NESN.SW","name":"Nestlé","type":"Action","theme":"Consommation défensive","color":"#D49A28","reason":"Alimentation et boissons mondiales ; pricing power et croissance organique."},
    {"symbol":"ROG.SW","name":"Roche","type":"Action","theme":"Santé · pharmacie","color":"#168C87","reason":"Pharmacie et diagnostics ; pipeline clinique et brevets à surveiller."},
    {"symbol":"NOVN.SW","name":"Novartis","type":"Action","theme":"Santé · pharmacie","color":"#168C87","reason":"Pharmacie mondiale ; croissance du portefeuille et échéances de brevets."},
    {"symbol":"UBSG.SW","name":"UBS Group","type":"Action","theme":"Banques · gestion de fortune","color":"#168C87","reason":"Gestion de fortune mondiale ; intégration, capital et risques réglementaires."},
    {"symbol":"AZN.L","name":"AstraZeneca","type":"Action","theme":"Santé · pharmacie","color":"#168C87","reason":"Pharmacie mondiale ; pipeline et croissance des médicaments."},
    {"symbol":"HSBA.L","name":"HSBC","type":"Action","theme":"Banques","color":"#168C87","reason":"Banque internationale ; exposition Asie, crédit et dividende."},
    {"symbol":"MC.PA","name":"LVMH","type":"Action","theme":"Luxe","color":"#C44E62","reason":"Luxe mondial ; sensibilité à la demande chinoise et aux marges."},
]
SP500_REFERENCE_RETURN = 17.0
SP500_REFERENCE_LABEL = "Goldman Sachs · prévision S&P 500 d'environ +17 % jusqu'à fin 2027 (17/11/2026)"


def _as_number(value):
    """Convert Yahoo Finance values to finite floats, otherwise None."""
    try:
        number = pd.to_numeric(value, errors="coerce")
        return float(number) if pd.notna(number) and pd.notna(float(number)) else None
    except Exception:
        return None


def _first_valid(mapping, keys):
    if not isinstance(mapping, dict):
        return None
    for key in keys:
        value = _as_number(mapping.get(key))
        if value is not None and value > 0:
            return value
    return None


# Yahoo Finance circuit breaker: one HTTP 429 pauses the whole broad scan for 15 minutes.
# This prevents concurrent workers from continuing to hammer the same blocked provider.
_YAHOO_RATE_LIMIT_LOCK = threading.Lock()
_YAHOO_RATE_LIMITED_UNTIL = 0.0


def _yahoo_rate_limit_active() -> bool:
    global _YAHOO_RATE_LIMITED_UNTIL
    with _YAHOO_RATE_LIMIT_LOCK:
        return time.time() < _YAHOO_RATE_LIMITED_UNTIL


def _pause_yahoo_after_rate_limit() -> None:
    global _YAHOO_RATE_LIMITED_UNTIL
    with _YAHOO_RATE_LIMIT_LOCK:
        _YAHOO_RATE_LIMITED_UNTIL = max(_YAHOO_RATE_LIMITED_UNTIL, time.time() + 900)


def _sec_user_agent() -> str:
    """SEC requests should identify this application; allow deployment-specific contact configuration."""
    if st is not None:
        try:
            configured = st.secrets.get("SEC_USER_AGENT", "")
            if configured:
                return str(configured)
        except Exception:
            pass
    return os.getenv("SEC_USER_AGENT", "GoldBitcoinMatrix/1.0 (public financial research dashboard)")


@_cache_data(ttl=86400, show_spinner=False)
def _sec_ticker_cik_map() -> dict:
    """Download the SEC's public ticker-to-CIK reference once per day."""
    response = requests.get(
        "https://www.sec.gov/files/company_tickers.json",
        headers={"User-Agent": _sec_user_agent(), "Accept-Encoding": "gzip, deflate"},
        timeout=(8, 20),
    )
    response.raise_for_status()
    payload = response.json()
    mapping = {}
    for item in payload.values() if isinstance(payload, dict) else []:
        ticker = str(item.get("ticker", "")).strip().upper()
        cik = item.get("cik_str")
        if ticker and cik:
            mapping[ticker] = str(cik).zfill(10)
    return mapping


def _sec_latest_value(facts: dict, tags: tuple[str, ...]) -> tuple[float | None, list[tuple[str, float]]]:
    """Return latest annual USD value and sorted annual history for candidate US-GAAP tags."""
    us_gaap = facts.get("facts", {}).get("us-gaap", {})
    for tag in tags:
        unit_groups = us_gaap.get(tag, {}).get("units", {})
        observations = unit_groups.get("USD", [])
        annual = []
        for item in observations:
            if item.get("form") not in ("10-K", "20-F", "40-F") or not item.get("fy"):
                continue
            end = str(item.get("end", ""))
            start = str(item.get("start", ""))
            # Flow metrics (revenue/cash flow) must be full-year values, not Q1/Q2/Q3.
            if start and end:
                try:
                    duration_days = (pd.Timestamp(end) - pd.Timestamp(start)).days
                    if not 300 <= duration_days <= 400:
                        continue
                except Exception:
                    continue
            try:
                annual.append((end, float(item["val"])))
            except (TypeError, ValueError):
                continue
        if annual:
            # SEC may expose amendments for the same fiscal year; retain the latest entry per end date.
            by_end = {}
            for end, value in annual:
                by_end[end] = value
            annual = sorted(by_end.items(), key=lambda pair: pair[0])
            return annual[-1][1], annual
    return None, []


def _sec_edgar_fundamentals(symbol: str) -> dict:
    """Free SEC company-facts fallback for US issuers; no analyst or market-price estimates."""
    empty = {}
    ticker = str(symbol).upper().strip()
    if not ticker or "." in ticker or not re.fullmatch(r"[A-Z0-9-]+", ticker):
        return empty
    try:
        cik = _sec_ticker_cik_map().get(ticker)
        if not cik:
            return empty
        response = requests.get(
            f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json",
            headers={"User-Agent": _sec_user_agent(), "Accept-Encoding": "gzip, deflate"},
            timeout=(8, 25),
        )
        response.raise_for_status()
        facts = response.json()
        revenue, revenue_history = _sec_latest_value(facts, (
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            "Revenues", "SalesRevenueNet", "SalesRevenueGoodsNet",
        ))
        operating_income, _ = _sec_latest_value(facts, ("OperatingIncomeLoss",))
        net_income, _ = _sec_latest_value(facts, ("NetIncomeLoss",))
        operating_cash, _ = _sec_latest_value(facts, ("NetCashProvidedByUsedInOperatingActivities",))
        capex, _ = _sec_latest_value(facts, ("PaymentsToAcquirePropertyPlantAndEquipment",))
        current_assets, _ = _sec_latest_value(facts, ("AssetsCurrent",))
        current_liabilities, _ = _sec_latest_value(facts, ("LiabilitiesCurrent",))
        long_debt, _ = _sec_latest_value(facts, ("LongTermDebtAndFinanceLeaseObligationsCurrent", "LongTermDebtCurrent"))
        noncurrent_debt, _ = _sec_latest_value(facts, ("LongTermDebtAndFinanceLeaseObligationsNoncurrent", "LongTermDebtNoncurrent"))
        equity, _ = _sec_latest_value(facts, ("StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"))
        out = {"sec_source": "SEC EDGAR · Company Facts"}
        if revenue and operating_income is not None:
            out["operating_margin"] = operating_income / revenue
        if revenue and net_income is not None:
            out["profit_margin"] = net_income / revenue
        if len(revenue_history) >= 2:
            previous = next((v for d, v in reversed(revenue_history[:-1]) if v != 0), None)
            if previous is not None:
                out["revenue_growth"] = revenue / previous - 1
        if operating_cash is not None and capex is not None:
            out["operating_cashflow"] = operating_cash
            out["free_cashflow"] = operating_cash - abs(capex)
        total_debt = (long_debt or 0) + (noncurrent_debt or 0)
        if equity and equity > 0 and (long_debt is not None or noncurrent_debt is not None):
            out["debt_to_equity"] = total_debt / equity * 100
        if current_assets is not None and current_liabilities and current_liabilities > 0:
            out["current_ratio"] = current_assets / current_liabilities

        # StockAnalysis is a secondary public source for market/analyst context,
        # not a substitute for SEC-reported fundamentals.
        try:
            page = requests.get(
                f"https://stockanalysis.com/stocks/{ticker.lower()}/forecast/",
                headers={"User-Agent": USER_AGENT, "Accept": "text/html"},
                timeout=(5, 12),
            )
            page.raise_for_status()
            visible = html.unescape(re.sub(r"<[^>]+>", " ", page.text))
            visible = re.sub(r"\\s+", " ", visible)
            price_match = re.search(
                r"(?:Real-Time|Delayed) Price\\s*[·|]\\s*[A-Z]{3}\\s+([0-9,]+(?:\\.[0-9]+)?)",
                visible, re.I,
            )
            analyst_match = re.search(
                r"According to\\s+(\\d+)\\s+analysts.*?(?:average price target (?:of|is)|12-month stock price target is)\\s*[$€£]\\s*([0-9,]+(?:\\.[0-9]+)?)",
                visible, re.I,
            )
            if price_match:
                out["price"] = _as_number(price_match.group(1).replace(",", ""))
                out["price_source"] = "StockAnalysis"
            if analyst_match:
                out["opinions"] = _as_number(analyst_match.group(1))
                out["target"] = _as_number(analyst_match.group(2).replace(",", ""))
            if out.get("price") and out.get("target"):
                out["expected_return"] = (out["target"] / out["price"] - 1) * 100
                out["analyst_source"] = "StockAnalysis"
        except Exception:
            pass
        return out
    except Exception as exc:
        return {"sec_error": f"SEC EDGAR indisponible : {type(exc).__name__}"}


@_cache_data(ttl=1800, show_spinner=False)
def _load_enrichment_data(symbol: str, fast_mode: bool = False) -> dict:
    """Retrieve fundamentals; fast_mode avoids secondary Yahoo endpoints during broad scans."""
    result = {
        "price": None, "target": None, "expected_return": None, "opinions": None,
        "strong_buy": None, "buy": None, "hold": None, "sell": None, "strong_sell": None,
        "ratings_total": None, "buy_share": None, "holder_count": None,
        "institutional_pct": None, "consensus_label": None, "analyst_source": None, "price_source": None,
        "trailing_pe": None, "forward_pe": None, "price_to_book": None, "ev_to_ebitda": None,
        "revenue_growth": None, "earnings_growth": None, "profit_margin": None, "operating_margin": None,
        "return_on_equity": None, "debt_to_equity": None, "total_debt": None, "total_cash": None,
        "free_cashflow": None, "operating_cashflow": None, "current_ratio": None, "beta": None,
        "fifty_two_week_low": None, "fifty_two_week_high": None,
        "target_low": None, "target_high": None, "next_earnings": None,
        "errors": [],
    }
    if _yahoo_rate_limit_active():
        sec_data = _sec_edgar_fundamentals(symbol)
        result.update({k: v for k, v in sec_data.items() if k in result})
        if sec_data.get("sec_source"):
            result["fundamentals_source"] = sec_data["sec_source"]
            result["source_status"] = "sec_fallback"
            return result
        result["errors"].append("Yahoo Finance rate limit active : SEC EDGAR ne couvre pas ce titre ou ses données sont indisponibles.")
        if sec_data.get("sec_error"):
            result["errors"].append(sec_data["sec_error"])
        result["source_status"] = "rate_limited"
        return result

    try:
        import yfinance as yf
        ticker = yf.Ticker(symbol)
    except Exception as exc:
        result["errors"].append(f"Initialisation Yahoo Finance : {type(exc).__name__}")
        return result

    # 1) Quote and summary information. Try info, fast_info and recent history separately.
    info = {}
    try:
        info = ticker.get_info() or {}
    except Exception as exc:
        result["errors"].append(f"Fiche société : {type(exc).__name__}")
        rate_limited = any(token in str(exc).lower() for token in ("too many requests", "rate limit", "ratelimit", "http 429"))
        if rate_limited:
            _pause_yahoo_after_rate_limit()
            sec_data = _sec_edgar_fundamentals(symbol)
            result.update({k: v for k, v in sec_data.items() if k in result})
            if sec_data.get("sec_source"):
                result["fundamentals_source"] = sec_data["sec_source"]
                result["errors"].append("Yahoo Finance limité ; fondamentaux récupérés via SEC EDGAR.")
                result["source_status"] = "sec_fallback"
                return result
            result["errors"].append("Yahoo Finance : HTTP 429 ; SEC EDGAR ne couvre pas ce titre ou ses données sont indisponibles.")
            if sec_data.get("sec_error"):
                result["errors"].append(sec_data["sec_error"])
            result["source_status"] = "rate_limited"
            return result
        try:
            info = ticker.info or {}
        except Exception as fallback_exc:
            result["errors"].append(f"Fiche alternative : {type(fallback_exc).__name__}")
    result["price"] = _first_valid(info, ("currentPrice", "regularMarketPrice", "navPrice"))
    result["target"] = _first_valid(info, ("targetMeanPrice",))
    result["opinions"] = _first_valid(info, ("numberOfAnalystOpinions",))
    # Fundamental quality, valuation and balance-sheet indicators (Yahoo Finance).
    for output, key in {
        "trailing_pe": "trailingPE", "forward_pe": "forwardPE", "price_to_book": "priceToBook",
        "ev_to_ebitda": "enterpriseToEbitda", "revenue_growth": "revenueGrowth",
        "earnings_growth": "earningsGrowth", "profit_margin": "profitMargins",
        "operating_margin": "operatingMargins", "return_on_equity": "returnOnEquity",
        "debt_to_equity": "debtToEquity", "total_debt": "totalDebt", "total_cash": "totalCash",
        "free_cashflow": "freeCashflow", "operating_cashflow": "operatingCashflow",
        "current_ratio": "currentRatio", "beta": "beta",
        "fifty_two_week_low": "fiftyTwoWeekLow", "fifty_two_week_high": "fiftyTwoWeekHigh",
        "target_low": "targetLowPrice", "target_high": "targetHighPrice",
    }.items():
        result[output] = _as_number(info.get(key))
    result["institutional_pct"] = _as_number(info.get("heldPercentInstitutions"))

    try:
        calendar = ticker.calendar
        if isinstance(calendar, dict):
            earnings = calendar.get("Earnings Date")
            if earnings is not None:
                if isinstance(earnings, (list, tuple, pd.Series)) and len(earnings):
                    earnings = earnings[0]
                result["next_earnings"] = pd.to_datetime(earnings, errors="coerce")
        elif isinstance(calendar, pd.DataFrame) and not calendar.empty and "Earnings Date" in calendar.index:
            earnings = calendar.loc["Earnings Date"].dropna()
            if not earnings.empty:
                result["next_earnings"] = pd.to_datetime(earnings.iloc[0], errors="coerce")
    except Exception as exc:
        result["errors"].append(f"Calendrier résultats : {type(exc).__name__}")
    if result["institutional_pct"] is not None:
        result["institutional_pct"] = max(0.0, min(1.0, result["institutional_pct"]))

    if result["price"] is None:
        try:
            fast_info = ticker.fast_info
            result["price"] = _first_valid(dict(fast_info), ("last_price", "regular_market_price"))
        except Exception as exc:
            result["errors"].append(f"Cours fast_info : {type(exc).__name__}")
    if result["price"] is None:
        try:
            hist = ticker.history(period="5d", auto_adjust=False)
            if isinstance(hist, pd.DataFrame) and not hist.empty and "Close" in hist:
                result["price"] = _as_number(hist["Close"].dropna().iloc[-1])
        except Exception as exc:
            result["errors"].append(f"Historique des cours : {type(exc).__name__}")

    # 2) Analyst price target: info first, then the dedicated price-target endpoint.
    try:
        targets = ticker.analyst_price_targets
        if isinstance(targets, dict):
            result["target"] = result["target"] or _first_valid(targets, ("mean", "median", "current"))
        elif isinstance(targets, pd.Series):
            result["target"] = result["target"] or _first_valid(targets.to_dict(), ("mean", "median", "current"))
    except Exception as exc:
        result["errors"].append(f"Objectifs analystes : {type(exc).__name__}")

    # 3) Consensus: try recommendations_summary, then recommendations/get_recommendations.
    rec_frame = None
    try:
        rec_frame = ticker.recommendations_summary
    except Exception as exc:
        result["errors"].append(f"Consensus résumé : {type(exc).__name__}")
    if not isinstance(rec_frame, pd.DataFrame) or rec_frame.empty:
        try:
            rec_frame = ticker.recommendations
        except Exception as exc:
            result["errors"].append(f"Consensus détaillé : {type(exc).__name__}")
    if (not isinstance(rec_frame, pd.DataFrame) or rec_frame.empty) and hasattr(ticker, "get_recommendations"):
        try:
            rec_frame = ticker.get_recommendations()
        except Exception as exc:
            result["errors"].append(f"Consensus alternatif : {type(exc).__name__}")
    if isinstance(rec_frame, pd.DataFrame) and not rec_frame.empty:
        normalized = {str(c).lower().replace("_", "").replace(" ", ""): c for c in rec_frame.columns}
        row = rec_frame.iloc[0]
        counts = {}
        for key in ("strongbuy", "buy", "hold", "sell", "strongsell"):
            col = normalized.get(key)
            counts[key] = max(0, int(_as_number(row.get(col)) or 0)) if col is not None else None
        # Recommendations history may use a single "To Grade" column instead of counts.
        if all(v is None for v in counts.values()) and "tograde" in normalized:
            grades = rec_frame[normalized["tograde"]].astype(str).str.lower()
            counts = {
                "strongbuy": int(grades.str.contains("strong buy", regex=False).sum()),
                "buy": int((grades.eq("buy") | grades.eq("outperform") | grades.eq("overweight")).sum()),
                "hold": int((grades.eq("hold") | grades.eq("neutral") | grades.eq("equal-weight")).sum()),
                "sell": int((grades.eq("sell") | grades.eq("underperform") | grades.eq("underweight")).sum()),
                "strongsell": int(grades.str.contains("strong sell", regex=False).sum()),
            }
        if any(v is not None for v in counts.values()):
            for key, value in counts.items():
                result[{"strongbuy":"strong_buy","strongsell":"strong_sell"}.get(key,key)] = value
            vals = [v for v in counts.values() if v is not None]
            result["ratings_total"] = sum(vals)
            result["opinions"] = result["opinions"] or result["ratings_total"]
            if result["ratings_total"] > 0:
                result["buy_share"] = ((counts["strongbuy"] or 0) + (counts["buy"] or 0)) / result["ratings_total"]

    # 3b) Yahoo public-page fallback. The old regex was over-escaped.
    if result["price"] is None or result["target"] is None or result["buy_share"] is None:
        try:
            page = requests.get(
                f"https://finance.yahoo.com/quote/{symbol}/",
                headers={"User-Agent": USER_AGENT, "Accept": "text/html"},
                timeout=(5, 12),
            )
            page.raise_for_status()
            body = page.text
            def _html_raw(key):
                patterns = (
                    rf'"{re.escape(key)}"\s*:\s*\{{\s*"raw"\s*:\s*(-?[0-9]+(?:\.[0-9]+)?)',
                    rf'"{re.escape(key)}"\s*:\s*(-?[0-9]+(?:\.[0-9]+)?)',
                )
                for pattern in patterns:
                    match = re.search(pattern, body)
                    if match:
                        return _as_number(match.group(1))
                return None
            result["price"] = result["price"] or _html_raw("regularMarketPrice") or _html_raw("currentPrice")
            result["target"] = result["target"] or _html_raw("targetMeanPrice")
            result["opinions"] = result["opinions"] or _html_raw("numberOfAnalystOpinions")
            rec_counts = {k: _html_raw(k) for k in ("strongBuy", "buy", "hold", "sell", "strongSell")}
            if any(v is not None for v in rec_counts.values()):
                total = sum(int(v or 0) for v in rec_counts.values())
                if total:
                    result["strong_buy"] = int(rec_counts["strongBuy"] or 0)
                    result["buy"] = int(rec_counts["buy"] or 0)
                    result["hold"] = int(rec_counts["hold"] or 0)
                    result["sell"] = int(rec_counts["sell"] or 0)
                    result["strong_sell"] = int(rec_counts["strongSell"] or 0)
                    result["ratings_total"] = total
                    result["opinions"] = result["opinions"] or total
                    result["buy_share"] = (result["strong_buy"] + result["buy"]) / total
        except Exception as exc:
            result["errors"].append(f"Page Yahoo Finance : {type(exc).__name__}")

    # 3c) StockAnalysis fallback for US-listed shares (S&P Global analyst data).
    if (result["price"] is None or result["target"] is None or
            result["buy_share"] is None) and "." not in symbol and symbol.isalpha():
        try:
            page = requests.get(
                f"https://stockanalysis.com/stocks/{symbol.lower()}/forecast/",
                headers={"User-Agent": USER_AGENT, "Accept": "text/html"},
                timeout=(5, 12),
            )
            page.raise_for_status()
            visible = html.unescape(re.sub(r"<[^>]+>", " ", page.text))
            visible = re.sub(r"\s+", " ", visible)
            if result["price"] is None:
                price_match = re.search(
                    r"(?:Real-Time|Delayed) Price\s*[·|]\s*[A-Z]{3}\s+([0-9,]+(?:\.[0-9]+)?)",
                    visible, re.I,
                )
                if price_match:
                    result["price"] = _as_number(price_match.group(1).replace(",", ""))
            analyst_match = re.search(
                r"According to\s+(\d+)\s+analysts.*?(?:average price target (?:of|is)|12-month stock price target is)\s*[$€£]\s*([0-9,]+(?:\.[0-9]+)?)",
                visible, re.I,
            )
            if analyst_match:
                result["opinions"] = result["opinions"] or _as_number(analyst_match.group(1))
                result["target"] = result["target"] or _as_number(analyst_match.group(2).replace(",", ""))
            consensus_match = re.search(
                r'(?:consensus rating (?:is|of)|Analyst Consensus:)\s*["\']?(Strong Buy|Buy|Hold|Neutral|Sell|Strong Sell)',
                visible, re.I,
            )
            if consensus_match:
                result["consensus_label"] = consensus_match.group(1).title()
                result["analyst_source"] = "StockAnalysis / S&P Global"
            if result["price"] is not None:
                result["price_source"] = result.get("price_source") or "StockAnalysis"
        except Exception as exc:
            result["errors"].append(f"StockAnalysis : {type(exc).__name__}")

    if result["price"] and result["target"]:
        result["expected_return"] = (result["target"] / result["price"] - 1) * 100

    if fast_mode:
        if result["institutional_pct"] is not None:
            result["institutional_pct"] = max(0.0, min(1.0, result["institutional_pct"]))
        if result["price"] and result["target"]:
            result["expected_return"] = (result["target"] / result["price"] - 1) * 100
        return result

    # 4) Institutional data is independent from the analyst endpoints.
    try:
        holders = ticker.get_institutional_holders()
        if isinstance(holders, pd.DataFrame):
            result["holder_count"] = int(len(holders))
    except Exception as exc:
        result["errors"].append(f"Détention institutionnelle : {type(exc).__name__}")
        try:
            holders = ticker.institutional_holders
            if isinstance(holders, pd.DataFrame):
                result["holder_count"] = int(len(holders))
        except Exception as fallback_exc:
            result["errors"].append(f"Détention alternative : {type(fallback_exc).__name__}")

    return result



# Durable scan cache: successful fundamentals survive Streamlit reruns/restarts
# when the deployment filesystem is retained. Rate-limit/error responses are never cached.
SCAN_CACHE_FILE = DATA_DIR / "equity_scan_cache.sqlite3"
SCAN_CACHE_TTL_HOURS = 24


def _scan_cache_get(symbol: str) -> dict | None:
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(SCAN_CACHE_FILE, timeout=10) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS equity_scan_cache ("
                "symbol TEXT PRIMARY KEY, payload TEXT NOT NULL, updated_at TEXT NOT NULL)"
            )
            row = conn.execute(
                "SELECT payload, updated_at FROM equity_scan_cache WHERE symbol = ?",
                (str(symbol).upper(),),
            ).fetchone()
        if not row:
            return None
        updated = pd.to_datetime(row[1], utc=True, errors="coerce")
        if pd.isna(updated) or (pd.Timestamp.now(tz="UTC") - updated) > pd.Timedelta(hours=SCAN_CACHE_TTL_HOURS):
            return None
        payload = json.loads(row[0])
        return payload if isinstance(payload, dict) else None
    except Exception:
        return None


def _scan_cache_put(symbol: str, payload: dict) -> None:
    errors = " ".join(str(x) for x in payload.get("errors", [])).lower()
    if any(token in errors for token in ("too many requests", "rate limit", "ratelimit")):
        return
    # Do not persist empty/error-only responses as if they were usable fundamentals.
    useful_fields = (
        "price", "target", "revenue_growth", "earnings_growth", "profit_margin",
        "operating_margin", "return_on_equity", "debt_to_equity", "free_cashflow",
        "operating_cashflow", "current_ratio", "forward_pe", "trailing_pe",
    )
    if not any(payload.get(key) is not None for key in useful_fields):
        return
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(payload, ensure_ascii=False, default=str)
        with sqlite3.connect(SCAN_CACHE_FILE, timeout=10) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS equity_scan_cache ("
                "symbol TEXT PRIMARY KEY, payload TEXT NOT NULL, updated_at TEXT NOT NULL)"
            )
            conn.execute(
                "INSERT INTO equity_scan_cache(symbol, payload, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(symbol) DO UPDATE SET payload=excluded.payload, updated_at=excluded.updated_at",
                (str(symbol).upper(), encoded, datetime.now(timezone.utc).isoformat()),
            )
    except Exception:
        # Cache failure must never interrupt the investment scan.
        return


def _scan_cache_clear() -> None:
    try:
        if SCAN_CACHE_FILE.exists():
            with sqlite3.connect(SCAN_CACHE_FILE, timeout=10) as conn:
                conn.execute("DELETE FROM equity_scan_cache")
    except Exception:
        return


def _load_enrichment_data_cached(symbol: str, fast_mode: bool = False) -> dict:
    cached = _scan_cache_get(symbol)
    if cached is not None:
        cached["cache_status"] = "persistent_cache"
        return cached
    fresh = _load_enrichment_data(symbol, fast_mode)
    _scan_cache_put(symbol, fresh)
    fresh["cache_status"] = "live_source"
    return fresh


@_cache_data(ttl=86400, show_spinner=False)
def _dynamic_equity_universe_report() -> dict:
    """Load a broad global equity universe and retain per-index collection diagnostics."""
    pages = [
        ("S&P 500", "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", "US"),
        ("Russell 1000", "https://en.wikipedia.org/wiki/List_of_Russell_1000_companies", "US"),
        ("Nasdaq 100", "https://en.wikipedia.org/wiki/Nasdaq-100", "US"),
        ("STOXX Europe 600", "https://en.wikipedia.org/wiki/STOXX_Europe_600", "EU"),
        ("CAC 40", "https://en.wikipedia.org/wiki/CAC_40", "PA"),
        ("DAX", "https://en.wikipedia.org/wiki/DAX", "DE"),
        ("FTSE 100", "https://en.wikipedia.org/wiki/FTSE_100_Index", "L"),
        ("SMI", "https://en.wikipedia.org/wiki/Swiss_Market_Index", "SW"),
        ("IBEX 35", "https://en.wikipedia.org/wiki/IBEX_35", "MC"),
        ("FTSE MIB", "https://en.wikipedia.org/wiki/FTSE_MIB", "MI"),
        ("Nikkei 225", "https://indexes.nikkei.co.jp/en/nkave/index/component", "T"),
        ("Hang Seng", "https://en.wikipedia.org/wiki/Hang_Seng_Index", "HK"),
    ]
    suffix_by_country = {
        "united kingdom": "L", "uk": "L", "france": "PA", "germany": "DE",
        "switzerland": "SW", "spain": "MC", "italy": "MI", "netherlands": "AS",
        "belgium": "BR", "sweden": "ST", "denmark": "CO", "norway": "OL",
        "finland": "HE", "ireland": "IR", "japan": "T", "hong kong": "HK",
    }
    found, diagnostics = {}, []
    headers = {"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml"}
    for label, url, market in pages:
        before_page, error = len(found), None
        try:
            response = requests.get(url, headers=headers, timeout=(8, 20))
            response.raise_for_status()
            tables = pd.read_html(response.text)
            for table in tables:
                cols = {str(col).strip().lower(): col for col in table.columns}
                symbol_col = next((col for key, col in cols.items() if any(token in key for token in ("symbol", "ticker", "epic", "code"))), None)
                name_col = next((col for key, col in cols.items() if any(token in key for token in ("security", "company", "name", "constituent"))), None)
                country_col = next((col for key, col in cols.items() if any(token in key for token in ("country", "market"))), None)
                if symbol_col is None:
                    continue
                for _, item in table.iterrows():
                    raw = str(item.get(symbol_col, "")).strip()
                    name = str(item.get(name_col, raw)).strip() if name_col is not None else raw
                    if not raw or raw.lower() in ("nan", "symbol", "ticker"):
                        continue
                    symbol = raw.replace(".", "-") if market == "US" else raw
                    if market == "HK":
                        hk_match = re.search(r"(?:SEHK\\s*:\\s*)?(\\d{1,4})", raw, re.I)
                        if hk_match:
                            symbol = f"{int(hk_match.group(1)):04d}.HK"
                    suffix = market
                    if market == "EU":
                        country = str(item.get(country_col, "")).strip().lower() if country_col is not None else ""
                        suffix = next((v for k, v in suffix_by_country.items() if k in country), "")
                        if not suffix and "." not in symbol:
                            continue
                    if suffix not in ("US", "EU") and "." not in symbol:
                        symbol = f"{symbol}.{suffix}"
                    if len(symbol) > 24 or not re.match(r"^[A-Z0-9^_-]+(?:\.[A-Z0-9]+)?$", symbol):
                        continue
                    found.setdefault(symbol.upper(), {
                        "symbol": symbol, "name": name if name.lower() != "nan" else symbol,
                        "type": "Action", "theme": label, "color": "#4776C8",
                        "reason": f"Constituant de l'indice {label} · univers dynamique."
                    })
                if len(found) > before_page:
                    break
            if len(found) == before_page:
                error = "Aucun tableau de constituants exploitable"
        except Exception as exc:
            error = f"{type(exc).__name__}: {str(exc)[:140]}"
        diagnostics.append({"index": label, "added": len(found) - before_page, "error": error})
    return {"candidates": list(found.values()), "sources": diagnostics}


def _dynamic_equity_universe() -> list:
    """Compatibility wrapper returning only dynamically collected equities."""
    return _dynamic_equity_universe_report().get("candidates", [])


MAX_EQUITY_ANALYSIS = 500

def _all_equity_candidates(limit: int = MAX_EQUITY_ANALYSIS) -> list:
    """Build a balanced, relevance-ranked global universe capped at 500 equities."""
    merged = {str(c["symbol"]).upper(): dict(c) for c in ENRICHMENT_CANDIDATES if c.get("type") == "Action"}
    try:
        for candidate in _dynamic_equity_universe():
            merged.setdefault(str(candidate["symbol"]).upper(), candidate)
    except Exception:
        pass

    held = {str(p["symbol"]).upper() for p in PORTFOLIO}
    groups = {key: [] for key in ("held", "swiss", "europe", "asia", "us", "other")}
    for candidate in merged.values():
        symbol = str(candidate.get("symbol", "")).upper()
        context = EQUITY_CONTEXT.get(symbol, ("", "", ""))
        country = str(context[1] or "").lower()
        theme = str(candidate.get("theme", "")).lower()
        if symbol in held:
            key = "held"
        elif "switzerland" in country or "suisse" in country or "smi" in theme:
            key = "swiss"
        elif any(x in country for x in ("japan", "hong kong", "taiwan", "china", "south korea")) or any(x in theme for x in ("nikkei", "hang seng")):
            key = "asia"
        elif any(x in country for x in ("france", "germany", "united kingdom", "spain", "italy", "netherlands", "sweden", "denmark", "norway", "finland", "ireland")) or any(x in theme for x in ("europe", "cac", "dax", "ftse", "ibex", "mib")):
            key = "europe"
        elif any(x in theme for x in ("s&p", "nasdaq", "russell")) or country in ("united states", "usa"):
            key = "us"
        else:
            key = "other"
        groups[key].append(candidate)

    quotas = {"held": 30, "swiss": 35, "europe": 125, "asia": 90, "us": 190, "other": 30}
    selected, seen = [], set()
    for key in ("held", "swiss", "europe", "asia", "us", "other"):
        count = 0
        for candidate in groups[key]:
            symbol = str(candidate["symbol"]).upper()
            if symbol in seen:
                continue
            selected.append(candidate)
            seen.add(symbol)
            count += 1
            if count >= quotas[key] or len(selected) >= limit:
                break
    if len(selected) < limit:
        for key in ("us", "europe", "asia", "swiss", "other"):
            for candidate in groups[key]:
                symbol = str(candidate["symbol"]).upper()
                if symbol not in seen:
                    selected.append(candidate)
                    seen.add(symbol)
                    if len(selected) >= limit:
                        break
            if len(selected) >= limit:
                break
    return selected[:limit]


def _score_enrichment_candidate(candidate: dict, data: dict) -> dict:
    """Score /100 from analyst-implied upside and consensus; ownership is optional."""
    result = {**candidate, **data, "score": None, "return_score": None,
              "analyst_score": None, "institutional_score": None, "excess_return": None}
    expected_return = data.get("expected_return")
    opinions = _as_number(data.get("opinions") or data.get("ratings_total"))
    consensus_label = str(data.get("consensus_label") or "").lower()
    label_score = {
        "strong buy": 1.0, "buy": 0.8, "hold": 0.5, "neutral": 0.5,
        "sell": 0.2, "strong sell": 0.0,
    }.get(consensus_label)
    buy_share = data.get("buy_share")
    if buy_share is None:
        buy_share = label_score
    # Multi-factor score remains calculable when analyst coverage is absent.
    # Components: analyst upside/consensus 25, growth/profitability 30,
    # balance-sheet/cash flow 20, valuation 15. Trend is checked only after shortlist
    # selection to avoid hundreds of additional Yahoo history requests.
    def n(key):
        value = _as_number(data.get(key))
        return value if value is not None else None

    analyst_component = None
    if expected_return is not None:
        upside_points = max(0.0, min(15.0, (float(expected_return) + 10.0) / 40.0 * 15.0))
        consensus_points = (10.0 * float(buy_share) * min(float(opinions or 0) / 8.0, 1.0)
                            if buy_share is not None and opinions and opinions > 0 else 0.0)
        analyst_component = upside_points + consensus_points

    growth = n("revenue_growth")
    earnings = n("earnings_growth")
    margin = n("operating_margin")
    fcf = n("free_cashflow")
    debt = n("debt_to_equity")
    current = n("current_ratio")
    fpe = n("forward_pe")
    tpe = n("trailing_pe")
    growth_points = 0.0
    if growth is not None:
        growth_points += 10.0 * max(0.0, min(1.0, (growth + .05) / .25))
    if earnings is not None:
        growth_points += 10.0 * max(0.0, min(1.0, (earnings + .10) / .35))
    if margin is not None:
        growth_points += 10.0 * max(0.0, min(1.0, (margin + .05) / .30))
    balance_points = 0.0
    if fcf is not None:
        balance_points += 10.0 if fcf > 0 else 0.0
    if debt is not None:
        balance_points += 6.0 * max(0.0, min(1.0, (250.0 - debt) / 250.0))
    if current is not None:
        balance_points += 4.0 * max(0.0, min(1.0, (current - .5) / 1.5))
    valuation_points = 0.0
    if fpe is not None and fpe > 0:
        valuation_points = 15.0 * max(0.0, min(1.0, (55.0 - fpe) / 45.0))
    elif tpe is not None and tpe > 0:
        valuation_points = 15.0 * max(0.0, min(1.0, (60.0 - tpe) / 50.0))
    # A missing analyst component is not a disqualifier; its weight is redistributed
    # proportionally over the observable fundamental factors.
    # Trend data is fetched only for the small shortlist shown in the UI.
    trend_points = 0.0
    fundamental_total = growth_points + balance_points + valuation_points
    observed_fundamental_weight = (30.0 if growth is not None or earnings is not None or margin is not None else 0.0) + (20.0 if fcf is not None or debt is not None or current is not None else 0.0) + (15.0 if fpe is not None or tpe is not None else 0.0)
    # Missing fields earn no points rather than inflating the remaining metrics.
    # Redistribute the former 10 trend points proportionally across observable
    # fundamentals, preserving a 100-point scale without fetching 500 histories.
    total_score = fundamental_total * (75.0 / 65.0) + (analyst_component or 0.0)
    result.update({
        "return_score": analyst_component, "analyst_score": analyst_component,
        "institutional_score": None, "score": round(max(0.0, min(100.0, total_score)), 1)
            if observed_fundamental_weight >= 30 else None,
        "status": ("Score multicritère · consensus informatif" if analyst_component is not None
                   else "Score fondamental/technique · couverture analystes indisponible")
            if observed_fundamental_weight >= 30 else "Données fondamentales insuffisantes",
    })
    return result

def _gadget_metric(label: str, value: str, color: str, detail: str = "") -> str:
    detail_html = f"<div style='font-size:11px;color:#64748b;margin-top:3px'>{detail}</div>" if detail else ""
    return (
        f"<div style='background:#ffffff;border:1px solid #e5e7eb;border-top:3px solid {color};"
        f"border-radius:10px;padding:9px 10px;min-height:72px'>"
        f"<div style='font-size:10px;letter-spacing:.04em;text-transform:uppercase;color:#64748b'>{label}</div>"
        f"<div style='font-size:17px;font-weight:750;color:{color};margin-top:4px'>{value}</div>"
        f"{detail_html}</div>"
    )


@_cache_data(ttl=3600, show_spinner=False)
def _bitcoin_market_data() -> dict:
    """Bitcoin entry indicators based on daily BTC-USD market history."""
    try:
        import yfinance as yf
        hist = yf.Ticker("BTC-USD").history(period="2y", interval="1d", auto_adjust=True)
        if hist is None or hist.empty or "Close" not in hist:
            return {"error": "Historique Bitcoin indisponible."}
        close = hist["Close"].dropna()
        if len(close) < 210:
            return {"error": "Historique insuffisant pour calculer la moyenne mobile 200 jours."}
        last = float(close.iloc[-1])
        ma50 = float(close.rolling(50).mean().iloc[-1])
        ma200 = float(close.rolling(200).mean().iloc[-1])
        delta = close.diff()
        gains = delta.clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
        losses = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
        rs = gains / losses.replace(0, float("nan"))
        rsi = float((100 - (100 / (1 + rs))).iloc[-1])
        if pd.isna(rsi):
            rsi = 100.0 if float(losses.iloc[-1]) == 0 else 50.0
        high_52w = float(close.tail(365).max())
        drawdown = (last / high_52w - 1) * 100 if high_52w else 0.0
        close_30 = float(close.iloc[-31]) if len(close) >= 31 else None
        close_90 = float(close.iloc[-91]) if len(close) >= 91 else None
        change_30 = (last / close_30 - 1) * 100 if close_30 else None
        change_90 = (last / close_90 - 1) * 100 if close_90 else None
        recent = close.loc[close.index >= close.index[-1] - pd.DateOffset(months=6)]
        return {
            "history": recent, "price": last, "ma50": ma50, "ma200": ma200,
            "rsi14": rsi, "high_52w": high_52w, "drawdown_52w": drawdown,
            "change_30d": change_30, "change_90d": change_90,
            "updated": close.index[-1],
        }
    except Exception as exc:
        return {"error": f"Impossible de récupérer Bitcoin : {type(exc).__name__}"}


@_cache_data(ttl=3600, show_spinner=False)
def _alphabet_market_data() -> dict:
    """Live GOOGL price history and six-month performance from Yahoo Finance."""
    try:
        import yfinance as yf
        hist = yf.Ticker("GOOGL").history(period="1y", interval="1d", auto_adjust=True)
        if hist is None or hist.empty or "Close" not in hist:
            return {"error": "Historique Yahoo Finance indisponible."}
        close = hist["Close"].dropna()
        if len(close) < 2:
            return {"error": "Historique de cours insuffisant."}
        six_month = close.loc[close.index >= close.index[-1] - pd.DateOffset(months=6)]
        month = close.loc[close.index >= close.index[-1] - pd.DateOffset(months=1)]
        if len(six_month) < 2 or len(month) < 2:
            return {"error": "Historique récent incomplet."}
        last, high_52w = float(close.iloc[-1]), float(close.tail(252).max())
        return {"history": six_month, "price": last,
                "change_6m": (last / float(six_month.iloc[0]) - 1) * 100,
                "change_1m": (last / float(month.iloc[0]) - 1) * 100,
                "high_52w": high_52w, "drawdown_high": (last / high_52w - 1) * 100,
                "updated": close.index[-1]}
    except Exception as exc:
        return {"error": f"Impossible de récupérer GOOGL : {type(exc).__name__}"}


@_cache_data(ttl=3600, show_spinner=False)
def _candidate_market_data(symbol: str) -> dict:
    """Comparable adjusted market history for recommended equities."""
    try:
        import yfinance as yf
        hist = yf.Ticker(symbol).history(period="1y", interval="1d", auto_adjust=True)
        if hist is None or hist.empty or "Close" not in hist:
            return {"error": "Historique Yahoo Finance indisponible."}
        close = hist["Close"].dropna()
        if len(close) < 30:
            return {"error": "Historique de cours insuffisant."}
        last = float(close.iloc[-1])
        six_month = close.loc[close.index >= close.index[-1] - pd.DateOffset(months=6)]
        month = close.loc[close.index >= close.index[-1] - pd.DateOffset(months=1)]
        if len(six_month) < 2 or len(month) < 2:
            return {"error": "Historique récent incomplet."}
        high = float(close.tail(252).max())
        return {"history": six_month, "price": last,
                "change_6m": (last / float(six_month.iloc[0]) - 1) * 100,
                "change_1m": (last / float(month.iloc[0]) - 1) * 100,
                "high_52w": high, "drawdown_high": (last / high - 1) * 100,
                "updated": close.index[-1]}
    except Exception as exc:        return {"error": f"Historique indisponible : {type(exc).__name__}"}

def render_alphabet_analysis() -> None:
    st.markdown("### 🔎 Alphabet (GOOGL) · Analyse d'achat et exposition indirecte")
    st.caption("Cours et performance actualisés depuis Yahoo Finance · exposition ETF calculée à partir des dernières positions connues du portefeuille.")
    data = _alphabet_market_data()
    if data.get("error"):
        st.warning(data["error"])
    else:
        a, b, c, d = st.columns(4)
        a.metric("Cours GOOGL", f"{data['price']:,.2f} USD")
        b.metric("Performance 6 mois", f"{data['change_6m']:+.1f} %")
        c.metric("Performance 1 mois", f"{data['change_1m']:+.1f} %")
        d.metric("Écart au plus haut 52 semaines", f"{data['drawdown_high']:.1f} %")
        st.line_chart(data["history"].rename("GOOGL · USD"), height=210)
        st.caption(f"Dernière séance disponible : {pd.Timestamp(data['updated']).strftime('%d/%m/%Y')} · plus haut 52 semaines : {data['high_52w']:,.2f} USD. Performance calculée sur les cours ajustés.")

    # VWCE: Vanguard factsheet 31 Oct 2026, Alphabet Class A + C combined.
    # EWSP: indicative estimate for two Alphabet classes in an equal-weight S&P 500 index.
    vwce_value = next((float(p["value_eur"]) for p in PORTFOLIO if p["symbol"] == "VWCE"), 0.0)
    ewsp_value = next((float(p["value_eur"]) for p in PORTFOLIO if p["symbol"] == "O4JO"), 0.0)
    vwce_weight, ewsp_weight = 0.0281, 0.0040
    vwce_exposure, ewsp_exposure = vwce_value * vwce_weight, ewsp_value * ewsp_weight
    total_exposure = vwce_exposure + ewsp_exposure
    st.markdown("#### Ton exposition actuelle à Alphabet")
    x, y, z = st.columns(3)
    x.metric("Via VWCE", f"{vwce_exposure:.2f} €", f"{vwce_weight*100:.2f} % du fonds")
    y.metric("Via EWSP", f"≈ {ewsp_exposure:.2f} €", "estimation · pondération égale")
    z.metric("Total indirect estimé", f"≈ {total_exposure:.2f} €", f"{total_exposure/float(PORTFOLIO_TOTAL_EUR)*100:.2f} % du portefeuille")
    st.caption("VWCE : poids cumulé Alphabet A + C publié par Vanguard au 31/10/2026. EWSP : estimation indicative basée sur deux classes Alphabet dans un indice S&P 500 à pondération égale ; poids exact à confirmer dans le fichier quotidien iShares. Montants calculés sur les valeurs communiquées, pas sur un inventaire broker en temps réel.")

    st.markdown("#### Ce qui explique la baisse — et ce qui peut soutenir le titre")
    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown("**Points de pression**")
        st.markdown("- Free cash-flow du T3 2026 : **−9,1 Md$** ; dépenses d'investissement très élevées.")
        st.markdown("- Capex 2026 guidé à **195–205 Md$**, avec une nouvelle hausse significative annoncée pour 2027.")
        st.markdown("- Revenus publicitaires de **82 Md$**, inférieurs aux attentes ; interrogation sur la monétisation des réponses IA.")
        st.markdown("- Utilisation accrue de capacités cloud tierces : pression attendue sur les marges à court terme.")
    with right:
        st.markdown("**Éléments de solidité**")
        st.markdown("- Chiffre d'affaires T3 : **+25 % à 127,6 Md$**.")
        st.markdown("- Google Cloud : **+103 % à 30,7 Md$** ; forte demande en infrastructure IA.")
        st.markdown("- Google Search : **+12 %** et croissance des requêtes au plus haut depuis cinq ans.")
        st.markdown("- Résultat opérationnel : **+30 %** sur un an.")
    st.caption("Prochain catalyseur à surveiller : résultats du T4 2026 attendus début février 2027, notamment le capex 2027, la croissance Search et les marges Cloud.")

    st.markdown("#### Lecture d'investissement")
    if not data.get("error") and data["change_6m"] <= -15:
        st.warning("Correction importante : le titre mérite une surveillance active, mais une baisse de 15–20 % ne prouve pas à elle seule une sous-évaluation. Le risque central est le rendement futur des dépenses IA et la génération de trésorerie.")
    elif not data.get("error") and data["change_6m"] < 0:
        st.info("Le titre est en repli sur six mois ; il faut distinguer correction de marché et dégradation durable des fondamentaux.")
    else:
        st.info("Le cours ne montre pas actuellement une correction de six mois supérieure à 15 % ; ne pas conclure à une opportunité sur le seul prix.")
    st.markdown("**Approche prudente :** si tu souhaites ouvrir une ligne, privilégier une entrée fractionnée en 2 ou 3 achats plutôt qu'un achat intégral immédiat, et définir à l'avance le montant maximal d'exposition directe + ETF. Ne pas renforcer automatiquement avant d'avoir vérifié les résultats et les dépenses 2027.")


# Company context for a compact, sector-first equity shortlist.
EQUITY_CONTEXT = {
    "MSFT": ("Technology · Software & cloud", "United States", "Microsoft develops Windows, Office/Microsoft 365, Azure cloud and enterprise AI tools."),
    "GOOGL": ("Communication services · Internet & cloud", "United States", "Alphabet owns Google Search, YouTube, Android and Google Cloud. Advertising funds its cloud and AI investments."),
    "META": ("Technology · Digital platforms & advertising", "United States", "Meta operates Facebook, Instagram and WhatsApp; its advertising platforms and large AI infrastructure investments create material technology-sector exposure."),
    "SAP": ("Technology · Enterprise software", "Germany", "SAP supplies ERP and business software to large companies worldwide; cloud migration drives recurring revenue."),
    "V": ("Financials · Payments", "United States", "Visa operates a global card-payment network and earns fees on payment volumes rather than lending directly."),
    "DBK.DE": ("Financials · Banking", "Germany", "Deutsche Bank is a global bank focused on corporate banking, investment banking and private banking."),
    "ALV.DE": ("Financials · Insurance", "Germany", "Allianz is a major insurer and asset manager across property, life, health and investments."),
    "CARL-B.CO": ("Consumer staples · Beverages", "Denmark", "Carlsberg brews and distributes beer and other beverages across Europe and Asia."),
    "NOVO-B.CO": ("Healthcare · Pharmaceuticals", "Denmark", "Novo Nordisk develops medicines for diabetes, obesity and other chronic diseases."),
    "LLY": ("Healthcare · Pharmaceuticals", "United States", "Eli Lilly develops medicines including treatments for diabetes, obesity, oncology and immunology."),
    "JNJ": ("Healthcare · Pharmaceuticals & medtech", "United States", "Johnson & Johnson combines innovative medicines with medical technology."),
    "TSM": ("Technology · Semiconductor foundry", "Taiwan", "TSMC manufactures advanced chips designed by other companies and is central to the global chip supply chain."),
    "RHM.DE": ("Industrials · Defence", "Germany", "Rheinmetall develops military vehicles, ammunition, air-defence systems and other defence technologies; execution, order conversion and valuation remain key risks."),
    "AVGO": ("Technology · Semiconductors & software", "United States", "Broadcom supplies networking, connectivity and custom silicon, alongside infrastructure software."),
    "AMD": ("Technology · Semiconductors", "United States", "AMD designs CPUs, GPUs and data-centre accelerators; execution and competition are key."),
    "AMZN": ("Consumer discretionary · E-commerce & cloud", "United States", "Amazon combines online retail, logistics, subscriptions and AWS cloud infrastructure."),
    "ORCL": ("Technology · Enterprise software & cloud", "United States", "Oracle sells databases, enterprise applications and cloud infrastructure to corporate customers."),
    "COST": ("Consumer staples · Retail", "United States", "Costco operates membership warehouses; renewal rates and high sales volumes support its model."),
    "WMT": ("Consumer staples · Retail", "United States", "Walmart is a global mass retailer with grocery, e-commerce and logistics operations."),
    "KO": ("Consumer staples · Beverages", "United States", "Coca-Cola owns beverage brands and a global distribution system."),
    "SHEL": ("Energy · Integrated oil & gas", "United Kingdom", "Shell operates across oil, gas, LNG, trading and energy solutions."),
    "NEE": ("Utilities · Electricity & renewables", "United States", "NextEra combines regulated electricity networks with large-scale renewable power development."),
    "RTX": ("Industrials · Aerospace & defence", "United States", "RTX supplies aircraft engines, avionics, missiles and air-defence systems."),
    "AIR.PA": ("Industrials · Aerospace", "France", "Airbus manufactures commercial aircraft, helicopters and defence/aerospace systems."),
    "MC.PA": ("Consumer discretionary · Luxury", "France", "LVMH owns luxury brands across fashion, leather goods, wines, jewellery and retail."),
    "OR.PA": ("Consumer staples · Beauty", "France", "L’Oréal develops and sells cosmetics, skincare, haircare and fragrances."),
}
PORTFOLIO_SYMBOL_ALIASES = {
    "TTE": "TTE.PA", "TTE.PA": "TTE.PA", "HO": "HO.PA", "HO.PA": "HO.PA",
    "AI": "AI.PA", "AI.PA": "AI.PA", "O4JO": "O4JO.DE", "O4JO.DE": "O4JO.DE",
    "ASML": "ASML", "VWCE": "VWCE", "XOM": "XOM", "FTAI": "FTAI",
    "FRO": "FRO", "LMT": "LMT", "TSM": "TSM", "RHM.DE": "RHM.DE", "WELS": "WELS.PA", "XDWU": "XDWU.DE",
}
ETF_LOOKTHROUGH = {
    "VWCE": "VWCE.DE", "WELS": "WELS.PA", "XDWU": "XDWU.DE", "O4JO": "O4JO.DE",
}
ETF_NAME_MATCH = {
    "MSFT": ("Microsoft",), "GOOGL": ("Alphabet", "Google"), "META": ("Meta Platforms", "Facebook"), "SAP": ("SAP SE", "SAP"),
    "V": ("Visa",), "DBK.DE": ("Deutsche Bank",), "ALV.DE": ("Allianz",),
    "CARL-B.CO": ("Carlsberg",), "NOVO-B.CO": ("Novo Nordisk",), "LLY": ("Eli Lilly",),
    "JNJ": ("Johnson & Johnson",), "TSM": ("Taiwan Semiconductor", "TSMC"), "RHM.DE": ("Rheinmetall",), "ASML": ("ASML",),
    "AVGO": ("Broadcom",), "AMD": ("Advanced Micro Devices",), "AMZN": ("Amazon",),
    "ORCL": ("Oracle",), "COST": ("Costco",), "WMT": ("Walmart",),
    "KO": ("Coca-Cola",), "SHEL": ("Shell",), "NEE": ("NextEra",),
    "RTX": ("RTX", "Raytheon"), "AIR.PA": ("Airbus",), "MC.PA": ("LVMH",),
    "OR.PA": ("L'Oreal", "L’Oréal"),
}

@_cache_data(ttl=86400, show_spinner=False)
def _owned_etf_holdings() -> dict:
    """Best-effort top holdings from Yahoo Finance; unknown weights stay unknown."""
    import yfinance as yf
    result = {}
    for portfolio_symbol, yf_symbol in ETF_LOOKTHROUGH.items():
        try:
            top = yf.Ticker(yf_symbol).funds_data.top_holdings
            rows = {}
            if isinstance(top, pd.DataFrame) and not top.empty:
                for _, item in top.iterrows():
                    symbol = str(item.get("Symbol", item.get("symbol", ""))).upper()
                    name = str(item.get("Name", item.get("name", item.name if hasattr(item, "name") else "")))
                    weight = _as_number(item.get("Holding Percent", item.get("holdingPercent", item.get("Weight", item.get("weight")))))
                    rows[symbol] = {"name": name, "weight": weight}
            result[portfolio_symbol] = rows
        except Exception:
            result[portfolio_symbol] = {}
    return result


def _candidate_etf_exposure(symbol: str, holdings: dict) -> list:
    aliases = ETF_NAME_MATCH.get(symbol, ())
    exposures = []
    for fund_symbol, rows in holdings.items():
        fund_value = next((float(p["value_eur"]) for p in PORTFOLIO if p["symbol"] == fund_symbol), 0.0)
        if fund_value <= 0:
            continue
        match = None
        for holding_symbol, item in rows.items():
            name = str(item.get("name", "")).lower()
            if holding_symbol == symbol.upper() or any(alias.lower() in name for alias in aliases):
                match = item
                break
        if match and match.get("weight") is not None:
            weight = float(match["weight"])
            if weight > 1:
                weight /= 100.0
            if 0 <= weight <= 1:
                exposures.append({"fund": fund_symbol, "weight": weight, "value": fund_value * weight})
    return exposures


def _portfolio_fit_score(symbol: str, sector_detail: str, theme: str,
                         direct_value: float, indirect: list, portfolio_total: float,
                         etf_holdings: dict | None = None) -> dict:
    """Score the marginal portfolio fit, including direct sector and ETF look-through exposure."""
    total = max(float(portfolio_total or 0), 1.0)
    issuer_pct = (float(direct_value) + sum(float(x.get("value", 0)) for x in indirect)) / total * 100
    key = f"{sector_detail} {theme}".lower()
    is_semiconductor = any(x in key for x in ("semiconductor", "semi-conduct"))
    is_defence = any(x in key for x in ("defence", "defense"))
    is_energy = (
        any(x in key for x in ("énergie", "energie", "pétrole", "petrole", "oil", "gas", "lng"))
        or str(symbol).upper() in {"SHEL", "XOM", "CVX", "COP", "BP", "TTE", "TTE.PA", "ENI.MI", "EQNR"}
    )
    is_technology = (
        any(x in key for x in ("technology", "tech", "software", "cloud", "digital platform",
                               "social media", "internet platform", "semiconductor", "semi-conduct"))
        or str(symbol).upper() in {"META", "MSFT", "GOOGL", "GOOG", "AMZN", "ORCL", "SAP",
                                    "CRM", "ADBE", "PLTR", "NVDA", "AVGO", "AMD", "QCOM",
                                    "MU", "INTC", "ARM", "TSM", "ASML"}
    )
    if is_semiconductor:
        sector_label = "Semi-conducteurs"
        direct_sector_symbols = {"ASML", "TSM"}
        sector_points_thresholds = ((8,35),(15,27),(22,16))
    elif is_defence:
        sector_label = "Défense"
        direct_sector_symbols = {"HO", "LMT", "RHM.DE"}
        sector_points_thresholds = ((4,35),(8,27),(12,16))
    elif is_energy:
        sector_label = "Énergie · pétrole et gaz"
        direct_sector_symbols = {"TTE", "TTE.PA", "XOM"}
        sector_points_thresholds = ((8,35),(15,27),(22,16))
    elif is_technology:
        sector_label = "Technologie au sens large"
        # Include semiconductors and digital platforms/software; exclude defence contractors
        # whose primary economic exposure is defence rather than the technology sector.
        direct_sector_symbols = {"ASML", "TSM"}
        sector_points_thresholds = ((10,35),(20,27),(30,16))
    else:
        sector_label = sector_detail or "Secteur"
        direct_sector_symbols = set()
        sector_points_thresholds = None

    by_symbol = {str(p["symbol"]).upper(): float(p.get("value_eur", 0)) for p in PORTFOLIO}
    direct_sector_value = sum(v for sym, v in by_symbol.items() if sym in direct_sector_symbols)
    etf_sector_value = 0.0
    etf_sector_known = False
    tech_symbols = {"MSFT","AAPL","NVDA","GOOGL","GOOG","META","AMZN","AVGO","ORCL","CRM",
                    "ADBE","AMD","QCOM","INTC","MU","TXN","CSCO","NOW","IBM","SAP","PLTR",
                    "ASML","TSM","ARM"}
    tech_name_terms = ("microsoft","apple","nvidia","alphabet","meta platforms","facebook",
                       "amazon","broadcom","oracle","salesforce","adobe","qualcomm","intel",
                       "micron","cisco","servicenow","ibm","sap se","palantir","asml",
                       "taiwan semiconductor","advanced micro devices","arm holdings")
    energy_symbols = {"SHEL","XOM","CVX","COP","BP","TTE","TTE.PA","ENI.MI","EQNR","SLB","EOG","OXY","PSX","VLO"}
    energy_name_terms = ("shell plc","exxon mobil","chevron","conocophillips","bp plc","totalenergies",
                         "eni s.p.a","equinor","schlumberger","eog resources","occidental petroleum",
                         "phillips 66","valero energy")
    if (is_technology or is_energy) and isinstance(etf_holdings, dict):
        for fund_symbol, rows in etf_holdings.items():
            fund_value = by_symbol.get(str(fund_symbol).upper(), 0.0)
            if fund_value <= 0 or not isinstance(rows, dict):
                continue
            for holding_symbol, item in rows.items():
                name = str(item.get("name", "")).lower()
                weight = _as_number(item.get("weight"))
                if weight is None:
                    continue
                if weight > 1:
                    weight /= 100.0
                if not 0 <= weight <= 1:
                    continue
                matches_technology = is_technology and (
                    str(holding_symbol).upper() in tech_symbols or any(term in name for term in tech_name_terms)
                )
                matches_energy = is_energy and (
                    str(holding_symbol).upper() in energy_symbols or any(term in name for term in energy_name_terms)
                )
                if matches_technology or matches_energy:
                    etf_sector_value += fund_value * weight
                    etf_sector_known = True
    sector_value = direct_sector_value + etf_sector_value
    sector_pct = sector_value / total * 100 if (direct_sector_symbols or etf_sector_known) else None
    if sector_pct is None:
        sector_points = 26.0
        sector_note = f"{sector_label} : exposition non calculable intégralement ; look-through ETF indisponible."
    else:
        sector_points = next((points for limit, points in sector_points_thresholds if sector_pct <= limit), 7.0)
        sector_note = (f"{sector_label} : environ {sector_pct:.1f}% du portefeuille "
                       f"(positions directes + principales lignes ETF identifiées).")
        if is_technology:
            sector_note += " Les plateformes numériques comme Meta sont classées dans la poche Technologie pour mesurer le risque économique commun."
    if issuer_pct <= 0.5:
        issuer_points, issuer_note = 35.0, "Exposition à l'entreprise faible."
    elif issuer_pct <= 2:
        issuer_points, issuer_note = 30.0, "Exposition à l'entreprise modérée."
    elif issuer_pct <= 5:
        issuer_points, issuer_note = 23.0, "Exposition à l'entreprise déjà significative."
    elif issuer_pct <= 8:
        issuer_points, issuer_note = 14.0, "Exposition à l'entreprise élevée."
    else:
        issuer_points, issuer_note = 6.0, "Exposition à l'entreprise très élevée."
    overlap_points = 20.0
    if (is_technology or is_energy) and sector_pct is not None and sector_pct > 12:
        overlap_points = 8.0
    if (is_technology or is_energy) and not etf_sector_known:
        # Missing ETF holdings must not make a sector addition look artificially diversified.
        sector_points = min(sector_points, 16.0)
    elif is_semiconductor and sector_pct is not None and sector_pct > 12:
        overlap_points = 8.0
    elif is_defence and sector_pct is not None and sector_pct > 4:
        overlap_points = 13.0
    data_points = 10.0 if indirect else 6.0
    score = round(issuer_points + sector_points + overlap_points + data_points, 1)
    if score >= 75:
        label, color = "Bonne complémentarité", "#168653"
    elif score >= 55:
        label, color = "Complémentarité moyenne", "#B7791F"
    else:
        label, color = "Risque de concentration", "#C74646"
    return {"score": score, "label": label, "color": color,
            "issuer_pct": issuer_pct, "sector_pct": sector_pct,
            "sector_label": sector_label, "sector_note": sector_note,
            "issuer_note": issuer_note,
            "coverage_note": "Look-through ETF partiel : seules les principales positions publiées sont prises en compte."}



def render_swiss_chf_section() -> None:
    """Swissquote CHF sleeve: broker-reported values, kept separate from EUR assets."""
    positions = [
        {"Support": "CHSPI", "Type": "Actions suisses", "Valeur CHF": 180.00, "Rôle": "ETF large marché suisse · SPI"},
        {"Support": "CSBGC3", "Type": "Obligations souveraines CHF", "Valeur CHF": 123.00, "Rôle": "Dette publique suisse · maturités 1–3 ans"},
        {"Support": "CSWCHF", "Type": "Actions suisses", "Valeur CHF": 97.00, "Rôle": "ETF grandes capitalisations suisses · MSCI Switzerland"},
        {"Support": "CHCORP", "Type": "Obligations corporate CHF", "Valeur CHF": 96.00, "Rôle": "Obligations d’entreprises en CHF"},
        {"Support": "ZGLDHC", "Type": "Or couvert en CHF", "Valeur CHF": 87.00, "Rôle": "Or avec couverture de change CHF"},
    ]
    df = pd.DataFrame(positions)
    total = float(df["Valeur CHF"].sum())
    equity = float(df.loc[df["Type"] == "Actions suisses", "Valeur CHF"].sum())
    bonds = float(df[df["Type"].str.startswith("Obligations")]["Valeur CHF"].sum())
    gold = float(df.loc[df["Type"] == "Or couvert en CHF", "Valeur CHF"].sum())

    st.markdown("### 🇨🇭 Suisse · portefeuille en CHF")
    st.caption("Compte Swissquote suivi séparément du portefeuille en euros. Montants issus des dernières positions communiquées ; à actualiser avec les quantités et le solde espèces du compte.")
    a, b, c, d = st.columns(4)
    a.metric("Positions suivies", f"{total:,.0f} CHF")
    b.metric("Actions suisses", f"{equity:,.0f} CHF", f"{equity / total:.1%} du compte investi")
    c.metric("Obligations CHF", f"{bonds:,.0f} CHF", f"{bonds / total:.1%} du compte investi")
    d.metric("Or couvert CHF", f"{gold:,.0f} CHF", f"{gold / total:.1%} du compte investi")

    left, right = st.columns([1.15, 1])
    with left:
        st.markdown("**Positions déjà détenues**")
        view = df.copy()
        view["Poids"] = view["Valeur CHF"].map(lambda x: f"{x / total:.1%}")
        view["Valeur CHF"] = view["Valeur CHF"].map(lambda x: f"{x:,.2f}")
        st.dataframe(view, use_container_width=True, hide_index=True)
    with right:
        st.markdown("**Lecture du portefeuille**")
        st.markdown(
            f"- **Actions suisses : {equity:,.0f} CHF.** CHSPI et CSWCHF investissent tous deux dans les grandes sociétés suisses : leurs expositions se recoupent fortement. Les détenir ensemble ne double pas la diversification."
        )
        st.markdown(
            f"- **Obligations : {bonds:,.0f} CHF.** CSBGC3 apporte une exposition courte aux obligations souveraines suisses ; CHCORP ajoute du risque de crédit d’entreprises."
        )
        st.markdown(
            f"- **Or : {gold:,.0f} CHF.** ZGLDHC ajoute une poche défensive, mais sa couverture CHF ne supprime pas le risque de variation du prix de l’or."
        )
        st.caption("Répartition calculée sur les 583 CHF investis communiqués ; le cash non investi n’est pas inclus faute de solde confirmé.")

    with st.expander("Positions CHF à étudier · sans signal d’achat automatique", expanded=True):
        candidates = [
            ("IWDC", "Actions mondiales couvertes en CHF", "Diversifier géographiquement tout en gardant une valeur de compte en CHF. Attention : chevauchement avec VWCE détenu en euros et frais courants de 0,55 % ; la couverture ne supprime pas totalement le risque de change."),
            ("SRECHA", "Immobilier suisse coté", "Ajouter une classe d’actifs immobilière suisse. Sensible aux taux, aux valorisations immobilières et au marché locatif ; ce n’est pas un substitut à une réserve de cash."),
            ("ABBN / NOVN / ZURN", "Actions suisses individuelles", "ABB (industrie), Novartis (santé) ou Zurich Insurance (assurance) peuvent servir à exprimer une conviction ciblée. Ces sociétés sont déjà présentes dans les ETF suisses : ce serait une surpondération, pas une diversification."),
        ]
        for ticker, category, reason in candidates:
            st.markdown(f"**{ticker} · {category}**")
            st.write(reason)
        st.info("Priorité de construction : conserver une poche CHF réellement liquide avant d’ajouter des lignes. Avec un compte de taille limitée, les frais minimums par ordre peuvent absorber une part importante du rendement ; vérifier l’entité Swissquote et le tarif exact avant toute transaction.")


def _candidate_fundamental_profile(row) -> str:
    """Apply the same four-signal rules used by the detailed candidate card."""
    def number(key):
        try:
            value = float(row.get(key))
            return value if pd.notna(value) else None
        except (TypeError, ValueError):
            return None

    fpe, ev_ebitda, pb = number("forward_pe"), number("ev_to_ebitda"), number("price_to_book")
    if fpe is not None and fpe > 0:
        valuation = "Favorable" if fpe <= 20 else "À surveiller" if fpe <= 30 else "Défavorable"
    else:
        valuation = "Données insuffisantes"
    if (ev_ebitda is not None and ev_ebitda > 100) or (pb is not None and pb > 100):
        valuation = "À surveiller"

    revenue, earnings = number("revenue_growth"), number("earnings_growth")
    if revenue is None or earnings is None:
        growth = "Données insuffisantes"
    elif revenue < 0 or earnings < 0:
        growth = "Défavorable"
    elif revenue >= 0.05 and earnings > 0 and (number("operating_margin") is None or number("operating_margin") > 0) and (number("profit_margin") is None or number("profit_margin") > 0):
        growth = "Favorable"
    else:
        growth = "À surveiller"

    debt, cash, total_debt, current = number("debt_to_equity"), number("total_cash"), number("total_debt"), number("current_ratio")
    free_cashflow = number("free_cashflow")
    if free_cashflow is None or debt is None:
        health = "Données insuffisantes"
    elif free_cashflow < 0 or debt > 200 or (current is not None and current < 0.8):
        health = "Défavorable"
    elif free_cashflow > 0 and debt < 100 and (cash is None or total_debt is None or cash >= total_debt) and (current is None or current >= 1.2):
        health = "Favorable"
    else:
        health = "À surveiller"

    beta, target_low, price = number("beta"), number("target_low"), number("price")
    if beta is None and (target_low is None or price is None or price <= 0):
        risk = "Données insuffisantes"
    else:
        downside = ((target_low / price) - 1) * 100 if target_low is not None and price is not None and price > 0 else None
        if (beta is not None and beta > 1.7) or (downside is not None and downside <= -20):
            risk = "Défavorable"
        elif (beta is not None and beta > 1.0) or (downside is not None and downside < 0):
            risk = "À surveiller"
        else:
            risk = "Favorable"

    signals = [valuation, growth, health, risk]
    favorable, unfavorable = signals.count("Favorable"), signals.count("Défavorable")
    if unfavorable >= 2 or (unfavorable == 1 and favorable == 0):
        return "À ÉVITER POUR LE MOMENT"
    if favorable >= 3 and unfavorable == 0:
        return "PROFIL PLUTÔT FAVORABLE"
    return "À SURVEILLER · PAS DE SIGNAL CLAIR"


def render_portfolio_enrichment() -> None:
    st.markdown("### ⭐ Opportunités d’investissement")
    st.caption("Univers dynamique : constituants des grands indices américains, européens et suisses + sélection complémentaire. Score multicritère >70/100 ; le consensus analystes n'est plus obligatoire.")
    st.markdown("---")
    st.markdown("#### ₿ Bitcoin · fenêtre d’achat")
    st.caption("Analyse indépendante des actions : prix BTC/USD, correction, tendance longue et momentum. Actualisation des données via Yahoo Finance · cache 1 h.")
    btc = _bitcoin_market_data()
    if btc.get("error"):
        st.warning(btc["error"])
    else:
        price, ma50, ma200 = btc["price"], btc["ma50"], btc["ma200"]
        drawdown, rsi = btc["drawdown_52w"], btc["rsi14"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Bitcoin", f"${price:,.0f}", "BTC/USD")
        m2.metric("Écart au plus haut 52 sem.", f"{drawdown:+.1f}%")
        m3.metric("RSI 14 jours", f"{rsi:.0f}/100")
        m4.metric("Performance 90 jours", f"{btc['change_90d']:+.1f}%" if btc["change_90d"] is not None else "N/D")
        st.line_chart(btc["history"].rename("Bitcoin · USD"), height=180)
        st.caption(f"Dernière donnée : {pd.Timestamp(btc['updated']).strftime('%d/%m/%Y')} · MM50 : ${ma50:,.0f} · MM200 : ${ma200:,.0f}.")
        btc_signals = []
        # A meaningful pullback can improve the entry price, but very deep falls
        # are treated as elevated risk rather than automatically cheap.
        if -35 <= drawdown <= -15:
            correction_status, correction_msg = "Favorable", f"Correction de {drawdown:.1f}% depuis le plus haut annuel : zone de repli intéressante à étudier."
        elif -50 <= drawdown < -35:
            correction_status, correction_msg = "À surveiller", f"Repli marqué ({drawdown:.1f}%) : prix plus bas, mais risque de tendance baissière prolongée."
        elif drawdown < -50:
            correction_status, correction_msg = "Défavorable", f"Baisse supérieure à 50% : risque de marché élevé, ne pas assimiler à une décote certaine."
        elif drawdown < -5:
            correction_status, correction_msg = "À surveiller", f"Correction limitée ({drawdown:.1f}%) : attendre une meilleure marge de sécurité."
        else:
            correction_status, correction_msg = "Défavorable", "Cours proche du plus haut annuel : peu de décote visible."
        btc_signals.append(("Correction / prix", correction_status, correction_msg))
        ma_gap = (price / ma200 - 1) * 100 if ma200 else 0
        if price >= ma200:
            trend_status, trend_msg = "Favorable", f"Cours au-dessus de la moyenne 200 jours ({ma_gap:+.1f}%) : tendance longue constructive."
        elif ma_gap >= -10:
            trend_status, trend_msg = "À surveiller", f"Cours légèrement sous la MM200 ({ma_gap:+.1f}%) : tendance à confirmer."
        else:
            trend_status, trend_msg = "Défavorable", f"Cours nettement sous la MM200 ({ma_gap:+.1f}%) : risque de tendance baissière."
        btc_signals.append(("Tendance long terme", trend_status, trend_msg))
        if 40 <= rsi <= 60:
            rsi_status, rsi_msg = "Favorable", f"RSI à {rsi:.0f} : momentum sans surchauffe marquée."
        elif 30 <= rsi < 40 or 60 < rsi <= 70:
            rsi_status, rsi_msg = "À surveiller", f"RSI à {rsi:.0f} : momentum fragile ou déjà soutenu."
        elif rsi < 30:
            rsi_status, rsi_msg = "À surveiller", f"RSI à {rsi:.0f} : marché survendu possible, mais risque de poursuite de la baisse."
        else:
            rsi_status, rsi_msg = "Défavorable", f"RSI à {rsi:.0f} : zone de surachat, risque d'entrée après une forte hausse."
        btc_signals.append(("Momentum / RSI", rsi_status, rsi_msg))
        change90 = btc["change_90d"]
        if change90 is None:
            momentum_status, momentum_msg = "Données insuffisantes", "Performance 90 jours indisponible."
        elif -10 <= change90 <= 15:
            momentum_status, momentum_msg = "Favorable", f"Variation 90 jours de {change90:+.1f}% : évolution modérée."
        elif (-25 <= change90 < -10) or (15 < change90 <= 30):
            momentum_status, momentum_msg = "À surveiller", f"Variation 90 jours de {change90:+.1f}% : mouvement déjà marqué."
        else:
            momentum_status, momentum_msg = "Défavorable", f"Variation 90 jours de {change90:+.1f}% : dynamique trop baissière ou trop rapide."
        btc_signals.append(("Dynamique 3 mois", momentum_status, momentum_msg))
        colors = {"Favorable": "#168653", "À surveiller": "#B7791F", "Défavorable": "#C74646", "Données insuffisantes": "#68727D"}
        green_count = sum(1 for _, status, _ in btc_signals if status == "Favorable")
        red_count = sum(1 for _, status, _ in btc_signals if status == "Défavorable")
        if green_count >= 3 and red_count == 0:
            btc_overall, btc_color = "ZONE D’ACHAT PROGRESSIF", "#168653"
            btc_action = "Un premier achat fractionné peut être étudié ; conserver des réserves pour d’éventuels replis."
        elif red_count >= 2:
            btc_overall, btc_color = "ATTENDRE · RISQUE ÉLEVÉ", "#C74646"
            btc_action = "Pas de signal d’entrée suffisamment propre. Éviter de chercher à attraper le point bas."
        else:
            btc_overall, btc_color = "SURVEILLER · SIGNAL MIXTE", "#B7791F"
            btc_action = "Pas de feu vert net. Attendre une amélioration des indicateurs ou, si un plan long terme est déjà défini, entrer par petites tranches espacées."
        st.markdown(
            f"<div style='padding:12px;border-radius:9px;background:{btc_color}12;border:1px solid {btc_color};margin:10px 0'>"
            f"<div style='font-size:0.75rem;font-weight:700;color:{btc_color}'>LECTURE GLOBALE BITCOIN</div>"
            f"<div style='font-size:1.05rem;font-weight:800;color:{btc_color}'>{btc_overall}</div>"
            f"<div style='font-size:0.88rem'>{btc_action}</div></div>",
            unsafe_allow_html=True,
        )
        for label, status, message in btc_signals:
            color = colors[status]
            st.markdown(
                f"<div style='display:flex;align-items:center;gap:9px;padding:8px 10px;border-radius:8px;"
                f"background:{color}12;border-left:4px solid {color};margin:5px 0'>"
                f"<div style='min-width:145px;font-weight:700'>{label}</div>"
                f"<div style='color:{color};font-weight:700;min-width:125px'>{status}</div>"
                f"<div style='font-size:0.88rem'>{message}</div></div>",
                unsafe_allow_html=True,
            )
        st.caption("Repères techniques indicatifs, non prédictifs. Le RSI peut rester bas pendant une baisse prolongée ; une correction ne prouve pas une sous-évaluation. Les moyennes mobiles et performances passées ne garantissent pas le rebond.")
    st.markdown("---")

    refresh_col, info_col = st.columns([1, 3])
    with refresh_col:
        refresh = st.button("🔄 Actualiser les données", key="refresh_enrichment")
    with info_col:
        st.caption("Données publiques : Yahoo Finance · repli fondamental SEC EDGAR pour les émetteurs américains en cas de limitation · StockAnalysis en complément · cache local persistant 24 h.")
    if refresh:
        _bitcoin_market_data.clear()
        _load_enrichment_data.clear()
        _scan_cache_clear()
        _candidate_market_data.clear()
        _owned_etf_holdings.clear()
        _dynamic_equity_universe_report.clear()

    held_symbols = {
        PORTFOLIO_SYMBOL_ALIASES.get(str(p["symbol"]).upper(), str(p["symbol"]).upper())
        for p in PORTFOLIO
    }
    # Keep owned individual shares in the shortlist: a high score can justify
    # reviewing an additional purchase, but never triggers an automatic buy.
    universe_report = _dynamic_equity_universe_report()
    dynamic_candidates = universe_report.get("candidates", [])
    candidates = _all_equity_candidates()
    with st.spinner(f"Analyse fondamentale de {len(candidates)} actions maximum · collecte allégée…"):
        rows = []
        rate_limited = False
        sec_fallback_count = 0
        sec_unavailable_count = 0
        completed_count = 0
        progress = st.progress(0, text="Collecte des fondamentaux · démarrage…")
        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = {executor.submit(_load_enrichment_data_cached, c["symbol"], True): c for c in candidates}
            for future in as_completed(futures):
                candidate = futures[future]
                try:
                    data = future.result()
                    errors = " ".join(data.get("errors", [])).lower()
                    if data.get("source_status") in ("sec_fallback", "rate_limited") or any(
                        token in errors for token in ("too many requests", "rate limit", "ratelimit", "http 429")
                    ):
                        rate_limited = True
                    if data.get("source_status") == "sec_fallback":
                        sec_fallback_count += 1
                    elif data.get("source_status") == "rate_limited":
                        sec_unavailable_count += 1
                    rows.append(_score_enrichment_candidate(candidate, data))
                except Exception as exc:
                    rows.append(_score_enrichment_candidate(candidate, {
                        "errors": [f"Collecte indisponible : {type(exc).__name__}"]
                    }))
                completed_count += 1
                progress.progress(completed_count / max(len(candidates), 1),
                                  text=f"Fondamentaux collectés · {completed_count}/{len(candidates)}")
                # Do not stop the scan on Yahoo HTTP 429: subsequent US issuers
                # are routed to SEC EDGAR, while unsupported markets remain explicitly unscored.
        progress.empty()
    frame = pd.DataFrame(rows)
    analyzed_count = int(frame["score"].notna().sum()) if not frame.empty else 0
    processed_count = len(rows)
    insufficient_count = max(0, processed_count - analyzed_count)
    not_processed_count = max(0, len(candidates) - processed_count)
    if rate_limited:
        st.warning(
            f"Limite Yahoo Finance détectée : le scan a continué sans relancer Yahoo. "
            f"{sec_fallback_count} titre(s) ont été repris via SEC EDGAR ; "
            f"{sec_unavailable_count} titre(s) n'ont pas de couverture SEC exploitable et restent non notés. "
            "Les marchés hors États-Unis nécessitent encore une source publique complémentaire."
        )
    qualified = frame[frame["score"].notna() & (frame["score"] > 70)].copy()
    qualified = qualified.sort_values(["score", "expected_return"], ascending=False)
    fundamental_qualified_count = len(qualified)
    held_qualified = sum(
        1 for symbol in qualified["symbol"]
        if PORTFOLIO_SYMBOL_ALIASES.get(str(symbol).upper(), str(symbol).upper()) in held_symbols
    )
    holdings = _owned_etf_holdings()
    if not qualified.empty:
        qualified["sector"] = qualified["symbol"].map(lambda s: EQUITY_CONTEXT.get(s, ("Autres", "", ""))[0].split(" · ")[0])
        priority_flags = []
        for _, candidate_row in qualified.iterrows():
            context = EQUITY_CONTEXT.get(candidate_row["symbol"], ("Secteur à confirmer", "", ""))
            sector_detail = context[0]
            direct_value = next((float(p["value_eur"]) for p in PORTFOLIO if PORTFOLIO_SYMBOL_ALIASES.get(str(p["symbol"]).upper(), str(p["symbol"]).upper()) == str(candidate_row["symbol"]).upper()), 0.0)
            indirect = _candidate_etf_exposure(str(candidate_row["symbol"]), holdings)
            fit = _portfolio_fit_score(
                str(candidate_row["symbol"]), sector_detail, str(candidate_row.get("theme", "")),
                direct_value, indirect, PORTFOLIO_TOTAL_EUR, holdings
            )
            fundamental_profile = _candidate_fundamental_profile(candidate_row)
            priority_flags.append(
                fundamental_profile == "PROFIL PLUTÔT FAVORABLE" and float(fit["score"]) >= 75
            )
        qualified["_priority_candidate"] = priority_flags
        priority_count = int(qualified["_priority_candidate"].sum())
        qualified = qualified[qualified["_priority_candidate"]].copy()

    priority_count = int(qualified["_priority_candidate"].sum()) if "_priority_candidate" in qualified.columns else 0
    st.markdown(
        f"**{priority_count} candidat(s) prioritaire(s)** · filtre strict : fondamentaux favorables + Portfolio Fit ≥75/100"
    )
    metric_cols = st.columns(6)
    metric_values = [
        ("Univers sélectionné", len(candidates)),
        ("Actions analysées", analyzed_count),
        ("Données insuffisantes", insufficient_count),
        ("Non traitées", not_processed_count),
        ("Score fondamental >70", fundamental_qualified_count),
        ("Candidats prioritaires", priority_count),
    ]
    for metric_col, (label, value) in zip(metric_cols, metric_values):
        metric_col.metric(label, f"{value:,}".replace(",", " "))
    st.caption(
        f"Univers mondial collecté : {len(dynamic_candidates)} titres · "
        f"{len(ENRICHMENT_CANDIDATES)} titres de référence avant dédoublonnage · plafond d'analyse : {MAX_EQUITY_ANALYSIS}. "
        "Les ETF détenus restent pris en compte dans l'exposition indirecte et le Portfolio Fit ; ce scan fondamental porte sur les actions."
    )
    failed_sources = [x for x in universe_report.get("sources", []) if x.get("error")]
    if failed_sources:
        with st.expander(f"Diagnostic de collecte des indices · {len(failed_sources)} source(s) en échec"):
            for source in universe_report.get("sources", []):
                if source.get("error"):
                    st.warning(f"{source['index']} : {source['error']}")
                else:
                    st.write(f"{source['index']} : +{source['added']} actions")
    render_swiss_chf_section()
    st.markdown("---")
    if qualified.empty:
        st.info("Aucune action ne satisfait actuellement les deux critères simultanément : fondamentaux plutôt favorables et Portfolio Fit ≥75/100. Les actions qui ne passent pas ce filtre sont volontairement masquées ; le seuil n’est pas assoupli automatiquement.")
        return

    sector_order = sorted(qualified["sector"].dropna().unique())
    for sector in sector_order:
        group = qualified[qualified["sector"] == sector]
        st.markdown(f"#### {sector} · {len(group)} action(s)")
        for offset in range(0, len(group), 2):
            cols = st.columns(2, gap="medium")
            for col, (_, row) in zip(cols, group.iloc[offset:offset + 2].iterrows()):
                with col:
                    context = EQUITY_CONTEXT.get(row["symbol"], ("Secteur à confirmer", "Pays à confirmer", row.get("reason", "")))
                    sector_detail, country, description = context
                    accent = row.get("color", "#4776C8")
                    score = float(row["score"])
                    is_owned = PORTFOLIO_SYMBOL_ALIASES.get(str(row["symbol"]).upper(), str(row["symbol"]).upper()) in held_symbols
                    market = _candidate_market_data(row["symbol"])
                    six_month = market.get("change_6m") if not market.get("error") else None
                    drawdown = market.get("drawdown_high") if not market.get("error") else None
                    upside = row.get("expected_return")
                    entry_label = "Correction à étudier" if six_month is not None and six_month <= -15 else "Repli modéré" if six_month is not None and six_month < 0 else "Pas de décote 6 mois"
                    direct_value = next((float(p["value_eur"]) for p in PORTFOLIO if PORTFOLIO_SYMBOL_ALIASES.get(str(p["symbol"]).upper(), str(p["symbol"]).upper()) == row["symbol"].upper()), 0.0)
                    indirect = _candidate_etf_exposure(row["symbol"], holdings)
                    indirect_total = sum(x["value"] for x in indirect)
                    total_exposure = direct_value + indirect_total
                    with st.container(border=True):
                        st.markdown(
                            f"<div style='background:linear-gradient(115deg,{accent}22,#ffffff 78%);"
                            f"border:1px solid {accent}66;border-left:5px solid {accent};border-radius:11px;"
                            f"padding:10px 12px;margin-bottom:8px'>"
                            f"<div style='display:flex;justify-content:space-between;align-items:center;gap:8px'>"
                            f"<div><div style='font-size:10px;font-weight:700;color:{accent}'>{html.escape(sector_detail)} · {html.escape(country)}</div>"
                            f"<div style='font-size:10px;font-weight:700;color:{'#B7791F' if is_owned else '#23845B'}'>{'DÉJÀ EN PORTEFEUILLE · RENFORCEMENT À ÉTUDIER' if is_owned else 'NOUVELLE LIGNE POTENTIELLE'}</div>"
                            f"<div style='font-size:16px;font-weight:800;color:#172033'>{html.escape(str(row['name']))}</div>"
                            f"<div style='font-size:10px;color:#667085'>{html.escape(str(row['symbol']))}</div></div>"
                            f"<div style='background:{accent};color:white;padding:6px 9px;border-radius:8px;font-size:13px;font-weight:800;white-space:nowrap'>{score:.1f}/100</div>"
                            f"</div></div>",
                            unsafe_allow_html=True,
                        )
                        st.write(description)
                        st.caption(f"**Pourquoi la suivre :** {row.get('reason') or 'Thèse à documenter.'}")
                        a, b = st.columns(2)
                        a.metric("Potentiel analystes", f"{float(upside):+.1f}%" if pd.notna(upside) else "N/D",
                                 f"Objectif moyen : {float(row['target']):,.2f} · cours : {float(row['price']):,.2f}" if pd.notna(row.get("target")) and pd.notna(row.get("price")) else "Objectif / cours indisponible")
                        b.metric("Performance 6 mois", f"{six_month:+.1f}%" if six_month is not None else "N/D")
                        c, d = st.columns(2)
                        c.metric("Écart au plus haut 52 sem.", f"{drawdown:.1f}%" if drawdown is not None else "N/D")
                        d.metric("Lecture entrée", entry_label)
                        st.markdown("**Ton exposition actuelle**")
                        st.caption(f"Direct : {direct_value:.2f} €")
                        if indirect:
                            for item in indirect:
                                fund_value = next(float(p["value_eur"]) for p in PORTFOLIO if p["symbol"] == item["fund"])
                                st.caption(f"{item['fund']} : {item['weight']*100:.2f}% du fonds × {fund_value:.2f} € = {item['value']:.2f} €")
                        else:
                            st.caption("Aucune présence identifiée dans les principales positions publiées des ETF détenus (cela ne garantit pas une exposition nulle : les petites lignes peuvent ne pas être publiées).")
                        st.metric("Exposition totale identifiée", f"{total_exposure:.2f} €", f"{total_exposure / PORTFOLIO_TOTAL_EUR * 100:.2f}% du portefeuille")

                        fit = _portfolio_fit_score(
                            str(row["symbol"]), sector_detail, str(row.get("theme", "")),
                            direct_value, indirect, PORTFOLIO_TOTAL_EUR, holdings
                        )
                        fit_col, exposure_col = st.columns(2)
                        fit_col.metric("Portfolio Fit Score", f"{fit['score']:.1f}/100", fit["label"])
                        exposure_col.metric("Exposition émetteur", f"{fit['issuer_pct']:.2f}%",
                                            "directe + indirecte identifiée")
                        st.caption(f"{fit['sector_note']} {fit['issuer_note']} {fit['coverage_note']}")
                        st.markdown(
                            f"<div style='padding:9px 11px;border-left:4px solid {fit['color']};"
                            f"background:{fit['color']}12;border-radius:7px;margin:5px 0 9px'>"
                            f"<b style='color:{fit['color']}'>Lecture portefeuille · {fit['label']}</b><br>"
                            f"<span style='font-size:0.84rem'>Ce score évalue l'intérêt de la ligne dans ton allocation actuelle, "
                            f"pas la qualité intrinsèque de l'entreprise. Il complète le score fondamental de {score:.1f}/100.</span></div>",
                            unsafe_allow_html=True,
                        )
                        with st.expander(f"Lecture rapide · {row['symbol']}", expanded=True):
                            # Compact, color-coded screening. These are broad heuristics,
                            # not a valuation model or an automatic buy/sell recommendation.
                            def _v(key):
                                value = row.get(key)
                                try:
                                    value = float(value)
                                    return value if pd.notna(value) else None
                                except (TypeError, ValueError):
                                    return None

                            def _signal(label, status, message, interpretation):
                                colors = {"Favorable": "#168653", "À surveiller": "#B7791F",
                                          "Défavorable": "#C74646", "Données insuffisantes": "#68727D"}
                                color = colors.get(status, "#68727D")
                                st.markdown(
                                    f"<div style='display:flex;align-items:flex-start;gap:9px;padding:9px 10px;"
                                    f"border-radius:8px;background:{color}12;border-left:4px solid {color};margin:6px 0'>"
                                    f"<div style='min-width:125px;font-weight:700'>{label}</div>"
                                    f"<div style='min-width:125px'><div style='color:{color};font-weight:700'>{status}</div></div>"
                                    f"<div style='font-size:0.88rem;flex:1'><div style='font-weight:650'>{message}</div>"
                                    f"<div style='font-size:0.82rem;color:#59636E;margin-top:3px'>{interpretation}</div></div></div>",
                                    unsafe_allow_html=True,
                                )

                            # Valuation: use forward P/E as a simple first-pass indicator.
                            # Extreme EV/EBITDA or P/B values are treated as data-quality warnings.
                            fpe, tpe = _v("forward_pe"), _v("trailing_pe")
                            ev_ebitda, pb = _v("ev_to_ebitda"), _v("price_to_book")
                            if fpe is not None and fpe > 0:
                                if fpe <= 20:
                                    val_status = "Favorable"
                                elif fpe <= 30:
                                    val_status = "À surveiller"
                                else:
                                    val_status = "Défavorable"
                                val_msg = f"P/E prévisionnel : {fpe:.1f}x"
                                if tpe is not None and tpe > 0:
                                    val_msg += f" · contre {tpe:.1f}x actuellement"
                                    val_explain = f"Le marché paie {fpe:.1f} fois les bénéfices attendus, contre {tpe:.1f} fois les bénéfices passés. L’écart suggère que les analystes anticipent une progression ou une normalisation des bénéfices. C’est intéressant si ces prévisions se réalisent ; il faut aussi comparer le multiple aux entreprises du même secteur."
                                else:
                                    val_explain = f"Le titre se paie {fpe:.1f} fois les bénéfices attendus. Ce niveau peut être raisonnable, mais il n’a de sens qu’en comparaison avec le secteur, la croissance et l’historique de l’entreprise."
                            else:
                                val_status, val_msg = "Données insuffisantes", "Multiple prévisionnel indisponible ou non exploitable."
                                val_explain = "Sans estimation fiable des bénéfices futurs, on ne peut pas conclure que le titre est bon marché ou cher."
                            if (ev_ebitda is not None and ev_ebitda > 100) or (pb is not None and pb > 100):
                                val_status = "À surveiller"
                                val_msg += " · autre multiple extrême : donnée à vérifier, non interprétée."
                                val_explain += " Un autre ratio de valorisation ressort à un niveau inhabituel : vérifier la donnée et le modèle économique avant de conclure."

                            rev, earn = _v("revenue_growth"), _v("earnings_growth")
                            opm, margin = _v("operating_margin"), _v("profit_margin")
                            if rev is None or earn is None:
                                growth_status, growth_msg = "Données insuffisantes", "Croissance du chiffre d’affaires ou des bénéfices indisponible."
                            elif rev < 0 or earn < 0:
                                growth_status, growth_msg = "Défavorable", f"CA {rev*100:+.1f}% · bénéfices {earn*100:+.1f}% : au moins un indicateur recule."
                            elif rev >= .05 and earn > 0 and (opm is None or opm > 0) and (margin is None or margin > 0):
                                growth_status, growth_msg = "Favorable", f"CA {rev*100:+.1f}% · bénéfices {earn*100:+.1f}% : dynamique positive."
                            else:
                                growth_status, growth_msg = "À surveiller", f"CA {rev*100:+.1f}% · bénéfices {earn*100:+.1f}% : croissance positive mais modérée."
                            if rev is not None and earn is not None:
                                if rev >= 0 and earn >= 0 and earn > rev:
                                    growth_explain = "Les bénéfices progressent plus vite que le chiffre d’affaires : cela peut traduire une amélioration des marges ou un effet de levier opérationnel. Vérifier que cette accélération ne vient pas seulement d’une base de comparaison faible ou d’un élément exceptionnel."
                                elif rev >= 0 and earn >= 0:
                                    growth_explain = "L’activité et les bénéfices avancent, mais la rentabilité ne s’accélère pas plus vite que les ventes. Il faut regarder les marges et la régularité de cette croissance."
                                else:
                                    growth_explain = "Au moins une des deux mesures recule : identifier si la baisse est temporaire, liée au cycle ou révélatrice d’une dégradation durable."
                            else:
                                growth_explain = "Les données de chiffre d’affaires et de bénéfices sont incomplètes ; le statut ne peut pas être interprété comme un signal positif."

                            debt, cash, fcf, current = _v("debt_to_equity"), _v("total_cash"), _v("total_debt"), _v("current_ratio")
                            free_cf = _v("free_cashflow")
                            if free_cf is None or debt is None:
                                health_status, health_msg = "Données insuffisantes", "Trésorerie ou niveau d’endettement incomplet."
                            elif free_cf < 0 or debt > 200 or (current is not None and current < .8):
                                health_status, health_msg = "Défavorable", "Cash-flow négatif, dette élevée ou liquidité courte."
                            elif free_cf > 0 and debt < 100 and (cash is None or fcf is None or cash >= fcf) and (current is None or current >= 1.2):
                                health_status, health_msg = "Favorable", "Génère du cash et présente un endettement / une liquidité plutôt maîtrisés."
                            else:
                                health_status, health_msg = "À surveiller", "Situation intermédiaire : vérifier dette, trésorerie et liquidité."
                            if free_cf is not None and debt is not None:
                                health_explain = f"Le flux de trésorerie disponible est {'positif' if free_cf > 0 else 'négatif' if free_cf < 0 else 'proche de zéro'} et la dette rapportée aux fonds propres est de {debt:.0f} %. Un cash-flow positif aide à financer les investissements et à réduire la dette sans dépendre uniquement des marchés. Vérifier aussi les échéances de dette et les besoins futurs de financement."
                            else:
                                health_explain = "Il manque des données de cash-flow ou de dette : la solidité du bilan reste à confirmer."

                            beta, target_low, price = _v("beta"), _v("target_low"), _v("price")
                            if beta is None and (target_low is None or price is None or price <= 0):
                                risk_status, risk_msg = "Données insuffisantes", "Indicateurs de risque incomplets."
                                risk_explain = "Le beta et l’objectif analyste bas ne sont pas suffisamment renseignés : impossible de caractériser la sensibilité du titre ou un scénario prudent."
                            else:
                                downside = ((target_low / price) - 1) * 100 if target_low is not None and price is not None and price > 0 else None
                                if (beta is not None and beta > 1.7) or (downside is not None and downside <= -20):
                                    risk_status = "Défavorable"
                                elif (beta is not None and beta > 1.0) or (downside is not None and downside < 0):
                                    risk_status = "À surveiller"
                                else:
                                    risk_status = "Favorable"
                                risk_parts = []
                                if beta is not None: risk_parts.append(f"beta {beta:.2f} (sensibilité historique du marché = 1)")
                                if downside is not None: risk_parts.append(f"objectif analyste bas {downside:+.1f}% vs cours")
                                risk_msg = " · ".join(risk_parts) or "Risque non quantifiable avec les données disponibles."
                                risk_explain_parts = []
                                if beta is not None:
                                    risk_explain_parts.append(f"Un beta de {beta:.2f} signifie que le titre a historiquement été environ {abs(beta-1)*100:.0f} % plus {'sensible' if beta > 1 else 'stable'} que le marché ; ce n’est pas une prévision de perte.")
                                if downside is not None:
                                    if downside > 0:
                                        risk_explain_parts.append(f"Même l’objectif analyste le plus bas reste {downside:.1f} % au-dessus du cours actuel. Ce n’est pas un plancher garanti : les analystes peuvent se tromper ou réviser leurs objectifs.")
                                    else:
                                        risk_explain_parts.append(f"L’objectif analyste le plus bas est {abs(downside):.1f} % sous le cours actuel ; cela illustre un scénario prudent possible, pas une perte maximale.")
                                risk_explain = " ".join(risk_explain_parts) or "Les données disponibles ne permettent pas de mesurer correctement l’amplitude des baisses possibles."

                            signals = [val_status, growth_status, health_status, risk_status]
                            green_count, red_count = signals.count("Favorable"), signals.count("Défavorable")
                            if red_count >= 2 or (red_count == 1 and green_count == 0):
                                overall, overall_color = "À ÉVITER POUR LE MOMENT", "#C74646"
                            elif green_count >= 3 and red_count == 0:
                                overall, overall_color = "PROFIL PLUTÔT FAVORABLE", "#168653"
                            else:
                                overall, overall_color = "À SURVEILLER · PAS DE SIGNAL CLAIR", "#B7791F"
                            st.markdown(
                                f"<div style='padding:12px;border-radius:9px;background:{overall_color}12;"
                                f"border:1px solid {overall_color};margin-bottom:10px'>"
                                f"<div style='font-size:0.75rem;font-weight:700;color:{overall_color}'>LECTURE GLOBALE</div>"
                                f"<div style='font-size:1.05rem;font-weight:800;color:{overall_color}'>{overall}</div>"
                                f"<div style='font-size:0.8rem'>Synthèse de 4 familles d’indicateurs · ne remplace pas l’analyse du prix d’achat.</div></div>",
                                unsafe_allow_html=True,
                            )

                            # Combined decision aid: company quality AND portfolio complementarity.
                            fit_score = float(fit["score"])
                            if overall == "PROFIL PLUTÔT FAVORABLE" and fit_score >= 75:
                                decision = "CANDIDAT PRIORITAIRE À ÉTUDIER"
                                decision_color = "#168653"
                                decision_text = "Les fondamentaux sont plutôt favorables et la ligne complète correctement le portefeuille. C'est la combinaison recherchée ; vérifier encore le prix d'entrée, les résultats à venir et la taille de position avant tout achat."
                            elif overall == "PROFIL PLUTÔT FAVORABLE" and fit_score >= 55:
                                decision = "BONNE ENTREPRISE · RENFORCEMENT À LIMITER"
                                decision_color = "#B7791F"
                                decision_text = "Les fondamentaux sont favorables, mais la complémentarité avec le portefeuille est moyenne. Une entrée peut accentuer une concentration existante : comparer avec les autres opportunités."
                            elif overall == "PROFIL PLUTÔT FAVORABLE":
                                decision = "BONNE ENTREPRISE · MAUVAIS FIT PORTEFEUILLE"
                                decision_color = "#B7791F"
                                decision_text = "La qualité intrinsèque paraît favorable, mais l'ajout est peu adapté à l'allocation actuelle. Ne pas acheter uniquement sur le score fondamental."
                            elif overall == "À ÉVITER POUR LE MOMENT":
                                decision = "PAS D'ACHAT · FONDAMENTAUX DÉGRADÉS"
                                decision_color = "#C74646"
                                decision_text = "Même si la ligne diversifie le portefeuille, les signaux fondamentaux sont trop faibles ou défavorables. La complémentarité ne compense pas une qualité insuffisante."
                            else:
                                decision = "ATTENDRE · SIGNAL FONDAMENTAL INCOMPLET"
                                decision_color = "#B7791F"
                                decision_text = "La ligne peut compléter le portefeuille, mais les fondamentaux ne donnent pas de signal suffisamment clair. Attendre une amélioration des indicateurs ou davantage de données."
                            st.markdown(
                                f"<div style='padding:12px;border-radius:9px;background:{decision_color}12;"
                                f"border:1px solid {decision_color};border-radius:9px;margin:9px 0'>"
                                f"<div style='font-size:0.75rem;font-weight:800;color:{decision_color}'>SYNTHÈSE COMBINÉE · FONDAMENTAUX + PORTEFEUILLE</div>"
                                f"<div style='font-size:1rem;font-weight:850;color:{decision_color}'>{decision}</div>"
                                f"<div style='font-size:0.86rem;margin-top:4px'>{decision_text}</div>"
                                f"<div style='font-size:0.75rem;margin-top:6px;color:#59636E'>Ce classement est un filtre de décision, pas un ordre d'achat. Le prix d'entrée, la liquidité, les risques spécifiques et le budget disponible restent à valider.</div></div>",
                                unsafe_allow_html=True,
                            )
                            _signal("Valorisation", val_status, val_msg, val_explain)
                            _signal("Croissance", growth_status, growth_msg, growth_explain)
                            _signal("Santé financière", health_status, health_msg, health_explain)
                            _signal("Risque / baisse", risk_status, risk_msg, risk_explain)
                            if pd.notna(row.get("next_earnings")):
                                st.caption(f"📅 Prochains résultats estimés : {pd.Timestamp(row['next_earnings']).strftime('%d/%m/%Y')}")
                            if not market.get("error"):
                                st.line_chart(market["history"].rename(f"{row['symbol']} · cours ajusté"), height=110)
                                st.caption(f"Dernière séance : {pd.Timestamp(market['updated']).strftime('%d/%m/%Y')} · cours indicatif : {market['price']:,.2f}.")
                            else:
                                st.caption(market["error"])
    with st.expander("Méthode de calcul du score et des projections"):
        st.write("Projection de cours : objectif moyen à 12 mois publié par les analystes, comparé au dernier cours disponible. Potentiel implicite = (objectif moyen ÷ cours actuel − 1) × 100. Ce n’est ni une prévision maison ni un rendement garanti ; l’objectif peut être révisé et n’intègre pas nécessairement dividendes, frais ou fiscalité.")
        st.write("Score sur 100 = composante potentiel (0–60) + composante consensus (0–40). Potentiel : ((potentiel implicite + 10) ÷ 40) × 60, borné entre 0 et 60. Consensus : part Buy + Strong Buy × 40 × min(nombre d’analystes ÷ 10, 1). Le score est calculé uniquement si cours, objectif et consensus/nombre d’analystes sont disponibles.")
        st.write("L'univers est constitué quotidiennement à partir des composants disponibles des indices S&P 500, Nasdaq 100, CAC 40, DAX, FTSE 100 et SMI, complétés par la liste thématique. La disponibilité des données varie selon les marchés et les limites des sources publiques. Le seuil reste strictement supérieur à 70.")
        st.write("La performance 6 mois et l’écart au plus haut 52 semaines proviennent des cours ajustés Yahoo Finance ; ils décrivent le passé et ne sont pas ajoutés au score.")
        st.write("Les fiches affichent désormais des indicateurs de valorisation (P/E, P/E prévisionnel, EV/EBITDA, P/B), de croissance (chiffre d’affaires et bénéfices), de rentabilité (marges, ROE), de bilan (dette, trésorerie, ratio de liquidité), de cash-flow (FCF et flux opérationnel), de risque (beta, distance au plus haut) et de dispersion des objectifs analystes. Ces champs proviennent de Yahoo Finance et peuvent être incomplets ou décalés selon les marchés.")
        st.write("Le beta mesure la volatilité historique relative au marché, pas une perte maximale ni un risque de baisse garanti. La fourchette d’objectifs bas/haut mesure la dispersion des analystes, pas un intervalle de confiance statistique. La guidance de la direction et la date des résultats sont affichées seulement lorsqu’une donnée fiable est disponible ; sinon elles sont signalées comme indisponibles.")
        st.write("Le score fondamental mesure l’entreprise et ses perspectives ; le Portfolio Fit Score mesure sa complémentarité avec les positions directes et les principales positions ETF identifiées. Il pénalise la concentration par émetteur et par secteur. Il ne mesure pas une corrélation statistique et le look-through ETF reste partiel.")
        st.write("Portfolio Fit Score sur 100 : 35 points liés à l’exposition à l’émetteur, 35 à l’exposition sectorielle directe connue, 20 à la superposition de facteurs/risques et 10 à la disponibilité du look-through. Pour les secteurs non reconnus, la composante sectorielle reste neutre et le score est moins discriminant. Ce score ne constitue pas un signal d’achat.")
        st.write("Les actions déjà détenues sont conservées dans la liste si elles dépassent le seuil : elles sont identifiées comme pistes de renforcement, avec exposition directe et indirecte affichée. Cela ne constitue pas une instruction d’achat.")
        st.write("L’exposition indirecte est calculée à partir des principales positions retournées par Yahoo Finance pour VWCE, WELS, XDWU et O4JO. Les poids absents ou les positions hors top holdings ne sont pas inventés ; l’exposition affichée peut donc être partielle.")
        st.write("Règle combinée : profil fondamental favorable + Portfolio Fit ≥75 = candidat prioritaire à étudier, jamais achat automatique. Profil favorable + Fit 55–74 = entreprise intéressante mais renforcement à limiter ; Fit <55 = faible complémentarité. Profil fondamental à surveiller = attendre même si le Fit est bon. Profil à éviter = pas d’achat même si la diversification serait utile. Dans tous les cas, le prix d’entrée et le risque spécifique doivent être validés séparément.")
        st.write("Une correction de cours est un point de départ pour l’analyse, jamais un signal d’achat automatique.")

def render_financial_intelligence_dashboard() -> None:
    render_portfolio_enrichment()
    st.markdown("---")
    st.markdown("## Financial Intelligence · Event Impact")
    st.caption("Deux classements côte à côte : événements à impact net favorable à gauche, événements à risque net défavorable à droite.")
    with st.spinner("Actualisation des cours…"):
        live,error=_portfolio_live_snapshot()
    if live is None:
        st.error(error or "Données de marché indisponibles"); return
    if error: st.warning(error)
    a,b,c,d=st.columns(4)
    a.metric("Total des actifs suivis",f"{live['total']:,.2f} €")
    b.metric("Portefeuille hors or",f"{live['broker_total']:,.2f} €","PRU à compléter" if live["perf"] is None else f"{live['perf']:+.2f}%")
    c.metric("Actifs avec cours",f"{int(live['holdings']['quote_available'].sum())}/{len(PORTFOLIO)}")
    d.metric("Cours jusqu'au",live["updated"].strftime("%d/%m/%Y"))
    st.caption("Instantané de portefeuille actualisé à partir des dernières captures et pondérations communiquées en décembre 2026 : valeur des positions identifiées estimée à 1 324,61 €, dont 112,07 € sur la ligne Or (0,033176 XAU). Les valeurs des petites lignes non visibles sont estimées depuis les pondérations déclarées ; les apports cumulés sont exclus des actifs. Le solde espèces n'est pas inclus et reste à confirmer. GC=F sert uniquement de benchmark de marché, pas de valorisation exacte du support détenu.")
    st.markdown("### Événements classés selon leur impact estimé sur ton portefeuille")

    # A missing or stale CSV must trigger a real collection, not a dead-end empty state.
    state = {}
    if STATE_FILE.exists():
        try:
            state = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            state = {}
    last_run = pd.to_datetime(state.get("last_run_utc"), errors="coerce", utc=True)
    stale = pd.isna(last_run) or (pd.Timestamp.now(tz="UTC") - last_run) > pd.Timedelta(minutes=30)
    has_store = EVENTS_FILE.exists() and EVENTS_FILE.stat().st_size > 0
    if not pd.isna(last_run):
        st.caption(f"Dernière collecte des actualités : {last_run.strftime('%d/%m/%Y · %H:%M UTC')} · actualisation planifiée toutes les 15 minutes.")
    col_collect, col_status = st.columns([1, 3])
    with col_collect:
        manual_collect = st.button("🔄 Collecter les événements", key="financial_intelligence_collect")
    if manual_collect or (not has_store and not st.session_state.get("_fi_initial_collection_attempted", False)) or (stale and not st.session_state.get("_fi_stale_collection_attempted", False)):
        if not has_store:
            st.session_state["_fi_initial_collection_attempted"] = True
        if stale:
            st.session_state["_fi_stale_collection_attempted"] = True
        with st.spinner("Collecte des actualités financières et géopolitiques depuis les flux RSS…"):
            result = run_agent(days=7)
        st.session_state["_fi_last_collection_result"] = result
        if result["collected"] > 0:
            st.success(f"Collecte terminée : {result['collected']} événement(s) détecté(s), {result['new_events']} nouveau(x), {result['alerts_total']} alerte(s) suivie(s).")
        elif result["errors"]:
            st.warning("La collecte n'a retourné aucun événement. Consulte les erreurs de flux ci-dessous ; les événements déjà enregistrés sont conservés.")
        else:
            st.info("Les flux ont répondu, mais aucun article daté des 7 derniers jours n'a été retenu.")
        st.rerun()

    last_result = st.session_state.get("_fi_last_collection_result")
    if last_result:
        with st.expander("Détails de la dernière collecte", expanded=bool(last_result.get("errors"))):
            st.write(f"Exécution : {last_result.get('run_at', 'inconnue')} · {last_result.get('collected', 0)} événement(s) · {last_result.get('new_events', 0)} nouveau(x)")
            if last_result.get("errors"):
                st.warning("Sources en erreur : " + " · ".join(last_result["errors"]))
    if not has_store:
        st.error("Le fichier d'événements est absent ou vide et aucune actualité n'a pu être enregistrée. Utilise « Collecter les événements » pour relancer la collecte et consulte les erreurs de flux.")
        return
    events=pd.read_csv(EVENTS_FILE)
    events["published_at"]=pd.to_datetime(events["published_at"],errors="coerce",utc=True)
    decisions=_decision_view(events.dropna(subset=["published_at"]))
    if decisions.empty:
        st.info("Aucun événement suffisamment pertinent.")
        return
    topic_colors = {
        "Central banks & rates":"#4776C8", "Inflation, debt & economy":"#D97732",
        "Geopolitics & conflict":"#C44E62", "Energy & commodities":"#D49A28",
        "Financial system & liquidity":"#7656B5", "AI, electricity & infrastructure":"#168C87",
        "Defence & aerospace":"#536A9C", "Cybersecurity":"#27856A",
        "Healthcare":"#B65B91", "FX & safe havens":"#4C91B8",
        "Equity markets & companies":"#68727D",
    }
    names={p["symbol"]:p["name"] for p in PORTFOLIO}
    positive_events=[]
    risk_events=[]
    for _,row in decisions.iterrows():
        scenario=_event_scenario(row,live)
        if scenario is None: continue
        impact=pd.DataFrame(scenario["rows"])
        impact["name"]=impact["symbol"].map(names).fillna(impact["symbol"])
        impact["delta_eur"]=impact["value_eur"]*impact["impact_pct"]/100
        gains=impact[impact["delta_eur"]>0.005].sort_values("delta_eur",ascending=False)
        losses=impact[impact["delta_eur"]<-0.005].sort_values("delta_eur")
        gain_total=float(gains["delta_eur"].sum()) if not gains.empty else 0.0
        loss_total=float(losses["delta_eur"].sum()) if not losses.empty else 0.0
        net=gain_total-abs(loss_total)
        confidence=float(pd.to_numeric(pd.Series([row.get("confidence",0)]),errors="coerce").fillna(0).iloc[0])
        corroboration=int(pd.to_numeric(pd.Series([row.get("corroboration_count",1)]),errors="coerce").fillna(1).iloc[0])
        # Ranking combines the net portfolio impact with source confidence and corroboration.
        evidence=max(0.25,min(1.0,0.55+confidence/250+max(0,corroboration-1)*0.08))
        item={"row":row,"scenario":scenario,"gains":gains,"losses":losses,
              "gain_total":gain_total,"loss_total":loss_total,"net":net,
              "rank":abs(net)*evidence}
        if net > 0.005:
            positive_events.append(item)
        elif net < -0.005:
            risk_events.append(item)
    positive_events.sort(key=lambda x:x["rank"],reverse=True)
    risk_events.sort(key=lambda x:x["rank"],reverse=True)

    def render_event(item, side, card_index):
        row=item["row"]; scenario=item["scenario"]
        color=topic_colors.get(str(row.get("topic","")),"#68727D")
        pastel_topics = {
            "Central banks & rates":"#EEF3FC", "Inflation, debt & economy":"#FFF4E8",
            "Geopolitics & conflict":"#FCEEF0", "Energy & commodities":"#FFF8E8",
            "Financial system & liquidity":"#F3EFFB", "AI, electricity & infrastructure":"#EAF7F5",
            "Defence & aerospace":"#EEF1F9", "Cybersecurity":"#EAF6F0",
            "Healthcare":"#F9EEF5", "FX & safe havens":"#EDF5FA",
            "Equity markets & companies":"#F0F2F4",
        }
        # The side tint reinforces the meaning while topic colors keep events visually distinct.
        bg=pastel_topics.get(str(row.get("topic","")), "#F4F5F7")
        if side=="positive":
            bg={"#FCEEF0":"#F0F8F1","#FFF4E8":"#F3F9EF"}.get(bg,bg)
            accent="#23845B"
        else:
            bg={"#EEF3FC":"#FFF0EF","#EAF7F5":"#FFF1F0"}.get(bg,bg)
            accent="#C43D4D"
        # Use the broadly supported container API; older Streamlit Cloud
        # runtimes do not accept the newer container(key=...) argument.
        with st.container(border=True):
            st.markdown(
                f"<div style='background:{bg};border-left:5px solid {accent};"
                f"border-radius:9px;padding:10px 12px;margin:0 0 10px 0'>"
                f"<span style='font-size:0.78rem;color:{accent};font-weight:700'>"
                f"{'ÉVÉNEMENT FAVORABLE' if side=='positive' else 'ÉVÉNEMENT À RISQUE'}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )
            st.markdown(f"<div style='height:4px;background:{color};border-radius:5px;margin-bottom:8px'></div>",unsafe_allow_html=True)
            st.markdown(f"**{row.get('title','')}**")
            st.caption(f"{scenario['event_type']} · {row.get('source','')} · {pd.to_datetime(row['published_at']).strftime('%d/%m %H:%M UTC')}")
            k1,k2,k3=st.columns(3)
            k1.metric("Impact net",f"{item['net']:+.2f} €")
            k2.metric("Potentiel +",f"+{item['gain_total']:.2f} €")
            k3.metric("Risque −",f"−{item['loss_total']:.2f} €")
            st.caption(f"{scenario['affected_count']} supports exposés · {scenario['exposed_value']:,.0f} € concernés")
            total_swing=item["gain_total"]+item["loss_total"]
            if total_swing>0:
                gain_share=item["gain_total"]/total_swing
                risk_share=item["loss_total"]/total_swing
                st.markdown(
                    f"<div style='font-size:0.78rem;font-weight:600;margin:5px 0 4px'>Répartition gain / risque</div>"
                    f"<div style='display:flex;height:12px;border-radius:8px;overflow:hidden;background:#E5E7EB'>"
                    f"<div style='width:{gain_share*100:.1f}%;background:#26966A'></div>"
                    f"<div style='width:{risk_share*100:.1f}%;background:#D94B58'></div></div>"
                    f"<div style='display:flex;justify-content:space-between;font-size:0.72rem;margin-top:3px'>"
                    f"<span style='color:#18764F'>Gain {item['gain_total']:.2f} €</span>"
                    f"<span style='color:#B83243'>Risque {item['loss_total']:.2f} €</span></div>",
                    unsafe_allow_html=True,
                )
            if side=="positive":
                st.markdown("**Principaux moteurs positifs**")
                assets=item["gains"].head(4)
                bar_color="#26966A"
                if assets.empty:
                    st.caption("Aucun support positif identifié.")
                else:
                    max_delta=max(float(x) for x in assets["delta_eur"].abs()) or 1.0
                    for _,asset in assets.iterrows():
                        name_col,value_col=st.columns([2.5,1])
                        name_col.markdown(f"**{asset['name']}**")
                        value_col.markdown(f"<div style='text-align:right;color:{bar_color};font-weight:700'>+{asset['delta_eur']:.2f} €</div>",unsafe_allow_html=True)
                        width=max(2.0,min(100.0,abs(float(asset["delta_eur"]))/max_delta*100))
                        st.markdown(f"<div style='height:7px;background:#DCE8E0;border-radius:8px;margin:-5px 0 7px'><div style='height:7px;width:{width:.1f}%;background:{bar_color};border-radius:8px'></div></div>",unsafe_allow_html=True)
                if item["loss_total"]>0.005:
                    st.caption(f"Contre-effet négatif : −{item['loss_total']:.2f} €")
            else:
                st.markdown("**Principaux facteurs de perte**")
                assets=item["losses"].head(4)
                bar_color="#D94B58"
                if assets.empty:
                    st.caption("Aucun support négatif identifié.")
                else:
                    max_delta=max(float(x) for x in assets["delta_eur"].abs()) or 1.0
                    for _,asset in assets.iterrows():
                        name_col,value_col=st.columns([2.5,1])
                        name_col.markdown(f"**{asset['name']}**")
                        value_col.markdown(f"<div style='text-align:right;color:{bar_color};font-weight:700'>{asset['delta_eur']:.2f} €</div>",unsafe_allow_html=True)
                        width=max(2.0,min(100.0,abs(float(asset["delta_eur"]))/max_delta*100))
                        st.markdown(f"<div style='height:7px;background:#F1DCDD;border-radius:8px;margin:-5px 0 7px'><div style='height:7px;width:{width:.1f}%;background:{bar_color};border-radius:8px'></div></div>",unsafe_allow_html=True)
                if item["gain_total"]>0.005:
                    st.caption(f"Compensation positive : +{item['gain_total']:.2f} €")
            st.caption("Barres vertes = contributions positives · barres rouges = contributions négatives. Longueur relative aux supports affichés, pas une probabilité.")
            url=str(row.get("url","") or "")
            if url.startswith("http"):
                st.markdown(f"[Source de l'événement]({url})")

    # Biais directionnel agrégé sur les événements actuellement retenus.
    # Les événements peuvent se recouper : ce cumul est un indicateur de pression,
    # pas une prévision de performance ni une probabilité statistique.
    favorable_pressure=sum(item["net"] for item in positive_events)
    adverse_pressure=sum(abs(item["net"]) for item in risk_events)
    directional_net=favorable_pressure-adverse_pressure
    gross_pressure=favorable_pressure+adverse_pressure
    directional_pct=(directional_net/live["total"]*100) if live["total"] else 0.0
    adverse_share=(adverse_pressure/gross_pressure*100) if gross_pressure else 0.0
    if gross_pressure <= 0.005:
        bias_label="Neutre · aucun biais net mesurable"
        bias_color="#68727D"
        bias_icon="⚪"
    elif directional_net > gross_pressure*0.10:
        bias_label="Biais favorable"
        bias_color="#168653"
        bias_icon="🟢"
    elif directional_net < -gross_pressure*0.10:
        bias_label="Biais défavorable"
        bias_color="#C74646"
        bias_icon="🔴"
    else:
        bias_label="Biais équilibré · incertitude élevée"
        bias_color="#B7791F"
        bias_icon="🟠"

    st.markdown("### Biais directionnel net du portefeuille")
    with st.container(border=True):
        st.markdown(
            f"<div style='padding:12px 14px;border-radius:10px;background:#F4F6F8;"
            f"border-left:5px solid {bias_color};margin-bottom:10px'>"
            f"<div style='font-size:0.78rem;color:#59636E;font-weight:700'>PRESSION AGRÉGÉE DES ÉVÉNEMENTS SUIVIS</div>"
            f"<div style='font-size:1.35rem;font-weight:750;color:{bias_color};margin-top:3px'>{bias_icon} {bias_label}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )
        m1,m2,m3=st.columns(3)
        m1.metric("Impact net estimé",f"{directional_net:+,.2f} €",f"{directional_pct:+.2f}% du portefeuille")
        m2.metric("Pression favorable",f"+{favorable_pressure:,.2f} €",f"{len(positive_events)} événement(s)")
        m3.metric("Pression défavorable",f"-{adverse_pressure:,.2f} €",f"{len(risk_events)} événement(s)")
        if gross_pressure > 0.005:
            green_width=100.0-adverse_share
            st.markdown(
                f"<div style='display:flex;justify-content:space-between;font-size:0.76rem;color:#59636E;margin:5px 0 4px'>"
                f"<span>Favorable {green_width:.0f}%</span><span>Défavorable {adverse_share:.0f}%</span></div>"
                f"<div style='height:13px;display:flex;overflow:hidden;border-radius:20px;background:#E7EAEE'>"
                f"<div style='width:{green_width:.2f}%;background:#20A36A'></div>"
                f"<div style='width:{adverse_share:.2f}%;background:#D94B4B'></div></div>",
                unsafe_allow_html=True,
            )
        st.caption("Lecture directionnelle des impacts nets estimés sur les événements affichés. Les événements peuvent se recouper : les montants ne sont pas additifs au sens d'une prévision de perte ou de gain.")
    st.markdown("---")

    left,right=st.columns(2,gap="large")
    with left:
        st.markdown("### 🟢 Événements favorables")
        st.caption("Impact positif net estimé le plus élevé sur le portefeuille.")
        if not positive_events:
            st.info("Aucun événement avec un avantage net identifiable pour le moment.")
        else:
            for idx,item in enumerate(positive_events[:6]):
                render_event(item,"positive",idx)
    with right:
        st.markdown("### 🔴 Événements à risque")
        st.caption("Impact négatif net estimé le plus élevé sur le portefeuille.")
        if not risk_events:
            st.info("Aucun événement avec un risque net identifiable pour le moment.")
        else:
            for idx,item in enumerate(risk_events[:6]):
                render_event(item,"risk",idx)
    with st.expander("Méthode et limites"):
        st.write("Les événements sont répartis dans la colonne gauche si la somme des impacts positifs estimés dépasse la somme des impacts négatifs ; ils sont placés à droite dans le cas inverse. Chaque colonne est triée par ampleur de l'impact net, pondérée par la confiance dans les sources et leur corroboration.")
        st.write("Ce classement ne constitue pas une probabilité que l'événement se produise ni une probabilité statistique de gain ou de perte. Les sensibilités restent heuristiques et conditionnelles ; elles ne sont pas des prévisions de cours.")
        st.write("Le biais directionnel net additionne les impacts estimés des événements retenus pour donner une indication de pression favorable ou défavorable. Des événements peuvent se recouper ou décrire le même facteur macroéconomique : ce cumul ne doit donc pas être interprété comme une perte/gain attendu ni comme une prévision de performance.")
        st.write("Le suivi des cours est ancré à l'instantané communiqué. Sans quantités exactes, les variations sont estimées à partir des valeurs de départ. Certains tickers ou conversions peuvent être indisponibles.")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(run_agent(args.days), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
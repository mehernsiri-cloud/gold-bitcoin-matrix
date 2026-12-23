"""Critical daily-life and systemic-risk alerts.

Aggregates official CERT/government advisories and current reporting on incidents
that may disrupt banking, payments, telecoms, energy, healthcare, transport or
other essential services. A news report is not automatically a confirmed attack.
"""
import re
import html
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from urllib.parse import quote

import feedparser
import pandas as pd
import requests
import streamlit as st

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; CriticalRiskMonitor/1.0)"}
TIMEOUT = 8
MAX_AGE_DAYS = 14
FRONT_PAGE_HOURS = 96

OFFICIAL_FEEDS = {
    "CERT-FR / ANSSI": "https://www.cert.ssi.gouv.fr/alerte/feed/",
    "CISA – États-Unis": "https://www.cisa.gov/cybersecurity-advisories/all.xml",
    "NCSC – Royaume-Uni": "https://www.ncsc.gov.uk/api/1/services/v1/report-rss-feed.xml",
}
NEWS_FEEDS = {
    "Cyber – incidents internationaux": "https://www.bleepingcomputer.com/feed/",
    "The Record – cybersécurité": "https://therecord.media/feed",
    "Krebs on Security": "https://krebsonsecurity.com/feed/",
    "SecurityWeek": "https://www.securityweek.com/feed/",
}
GOOGLE_NEWS_QUERIES = {
    "France – banques, paiements et services essentiels":
        '(cyberattaque OR ransomware OR panne OR piratage) (banque OR paiement OR hôpital OR énergie OR télécom OR transport) France when:7d',
    "États-Unis – banques et infrastructures":
        '(cyberattack OR ransomware OR bank outage OR payment outage) (bank OR payments OR power grid OR telecom OR hospital) United States when:7d',
    "International – infrastructures critiques":
        '(cyberattack OR ransomware OR outage) (banking OR SWIFT OR electricity OR energy OR telecom OR hospital OR transport) when:7d',
    "SAP – cyberattaque et chaîne logicielle":
        'SAP (cyberattack OR "cyber attack" OR "security incident" OR intrusion OR GitHub OR "source code" OR "stolen tokens") when:7d',
}

KEYWORDS = {
    "Banques & paiements": [
        "bank", "banque", "banking", "payment", "paiement", "swift", "visa outage",
        "mastercard", "zelle", "virement", "atm", "distributeur", "financial system",
    ],
    "Énergie & eau": [
        "power grid", "electricity", "électricité", "énerg", "electric grid",
        "blackout", "power outage", "water supply", "eau potable", "pipeline",
    ],
    "Télécoms & Internet": [
        "telecom", "télécom", "internet outage", "mobile network", "réseau mobile",
        "cloudflare outage", "dns outage", "通信",
    ],
    "Santé & hôpitaux": [
        "hospital", "hôpital", "healthcare", "santé", "clinic", "patient",
        "medical systems", "pharmacy", "pharmacie",
    ],
    "Transport & logistique": [
        "airport", "aéroport", "rail", "train", "metro", "métro", "port",
        "transport", "logistics", "logistique", "air traffic",
    ],
    "Cyber & données": [
        "cyberattack", "cyberattaque", "ransomware", "data breach", "fuite de données",
        "hacked", "hacké", "intrusion", "malware", "ddos", "supply chain",
        "security incident", "cyber incident", "security breach", "suspicious activity", "source code", "github",
        "credential theft", "stolen token", "compromised",
    ],
}
CRITICAL_TERMS = [
    "nationwide", "national outage", "major outage", "widespread", "critical infrastructure",
    "infrastructure critique", "banking system", "payment system", "payment outage",
    "power grid", "blackout", "emergency", "urgence", "massive outage",
]
HIGH_TERMS = [
    "cyberattack", "cyberattaque", "ransomware", "bank", "banque", "hospital", "hôpital",
    "energy", "énergie", "telecom", "télécom", "government", "gouvernement",
    "data breach", "fuite de données", "outage", "panne", "swift",
    "security incident", "suspicious activity", "source code", "github",
    "credential theft", "stolen token", "compromised", "intrusion",
]
COUNTRY_TERMS = {
    "France": ["france", "french", "français", "française", "paris", "anssi", "cert-fr"],
    "États-Unis": ["united states", "u.s.", "usa", "american", "fbi", "cisa", "new york"],
    "Europe": ["europe", "european", "eu ", "european union", "européen"],
    "Allemagne": ["germany", "german", "deutschland", "walldorf"],
    "International": [],
}

def _clean(value):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html.unescape(str(value or "")))).strip()

def _parse_date(entry):
    for key in ("published_parsed", "updated_parsed", "created_parsed"):
        parsed = entry.get(key)
        if parsed:
            try:
                import calendar
                return datetime.fromtimestamp(calendar.timegm(parsed), tz=timezone.utc)
            except Exception:
                pass
    return None

def _classify(title, summary, source, official=False):
    text = (title + " " + summary).lower()
    # One primary family per incident, avoiding multi-category duplication.
    family_rules = [
        ("Banques & paiements", ["bank", "banque", "banking", "payment", "paiement", "swift", "visa", "mastercard", "zelle", "virement", "atm", "financial system"]),
        ("Énergie & eau", ["power grid", "electricity", "électricité", "énerg", "electric grid", "blackout", "power outage", "water supply", "eau potable", "pipeline"]),
        ("Télécoms & Internet", ["telecom", "télécom", "internet outage", "mobile network", "réseau mobile", "cloudflare", "dns outage"]),
        ("Santé & hôpitaux", ["hospital", "hôpital", "healthcare", "santé", "clinic", "patient", "medical systems", "pharmacy", "pharmacie"]),
        ("Transport & logistique", ["airport", "aéroport", "rail", "train", "metro", "métro", "port", "transport", "logistics", "logistique", "air traffic"]),
        ("Cyber & données", ["cyberattack", "cyberattaque", "ransomware", "data breach", "fuite de données", "hacked", "hacké", "intrusion", "malware", "ddos", "supply chain"]),
    ]
    cyber_indicators = [
        "cyberattack", "cyberattaque", "ransomware", "data breach", "fuite de données",
        "hacked", "hacké", "intrusion", "malware", "ddos", "supply chain",
        "security incident", "suspicious activity", "source code", "github",
        "credential theft", "stolen token", "compromised",
    ]
    # A software/security incident must not be hidden under a generic company or
    # infrastructure category simply because its text mentions another sector.
    category = (
        "Cyber & données"
        if any(w in text for w in cyber_indicators)
        else next((name for name, words in family_rules if any(w in text for w in words)), "Autres risques essentiels")
    )
    countries = [name for name, words in COUNTRY_TERMS.items() if any(w in text for w in words)]
    if not countries:
        countries = ["À préciser"]
    if any(w in text for w in CRITICAL_TERMS):
        severity, score = "CRITIQUE", 95
    elif any(w in text for w in HIGH_TERMS):
        severity, score = "ÉLEVÉ", 75
    else:
        severity, score = "À SURVEILLER", 45
    confidence = "Source officielle" if official else "Information média – à corroborer"
    return severity, score, category, ", ".join(countries[:2]), confidence

# Words that add little value when comparing incident headlines.
STOPWORDS = set("""
the and for with from that this have has was are were into after over under about
dans pour avec sans sur les des une un aux par est sont cette ces leur leurs
lorsque selon après avant entre contre chez depuis mais plus moins
cyber cyberattack cyberattaque attack attaque incident update latest
""".split())

def _tokens(value):
    words = re.findall(r"[a-z0-9]{3,}", _clean(value).lower())
    return {w for w in words if w not in STOPWORDS and not w.isdigit()}

def _headline_similarity(a, b):
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / max(1, len(ta | tb))

def _same_incident(a, b):
    if a["category"] != b["category"]:
        return False
    ca = set(a["country"].split(", "))
    cb = set(b["country"].split(", "))
    if ca != {"À préciser"} and cb != {"À préciser"} and not (ca & cb):
        return False
    title_score = _headline_similarity(a["title"], b["title"])
    combined_score = _headline_similarity(
        a["title"] + " " + a["summary"][:250],
        b["title"] + " " + b["summary"][:250],
    )
    # Require topical overlap; a shared company name alone (e.g. Siemens)
    # must never merge unrelated incidents.
    return title_score >= 0.48 or combined_score >= 0.43

def _group_incidents(items):
    """Cluster cross-source coverage of the same event into one incident card."""
    clusters = []
    ordered = sorted(
        items,
        key=lambda x: (x["score"], x["published"] or datetime.min.replace(tzinfo=timezone.utc)),
        reverse=True,
    )
    for item in ordered:
        match = None
        for cluster in clusters:
            if any(_same_incident(item, member) for member in cluster["articles"]):
                match = cluster
                break
        if match is None:
            clusters.append({"articles": [item]})
        else:
            match["articles"].append(item)

    grouped = []
    for cluster in clusters:
        articles = cluster["articles"]
        primary = max(articles, key=lambda x: (x["score"], bool(x["published"])))
        merged = dict(primary)
        merged["sources"] = list(dict.fromkeys(x["source"] for x in articles))
        merged["source_count"] = len(merged["sources"])
        merged["article_count"] = len(articles)
        merged["related_links"] = [
            {"source": x["source"], "url": x["url"], "title": x["title"]}
            for x in articles
        ]
        dates = [x["published"] for x in articles if x["published"]]
        merged["published"] = max(dates) if dates else None
        # Retain official confirmation if any article in the cluster is official.
        if any(x["confidence"] == "Source officielle" for x in articles):
            merged["confidence"] = "Au moins une source officielle"
        grouped.append(merged)
    grouped.sort(
        key=lambda x: (x["score"], x["published"] or datetime.min.replace(tzinfo=timezone.utc)),
        reverse=True,
    )
    return grouped

def _google_news_url(query):
    q = quote(query)
    return f"https://news.google.com/rss/search?q={q}&hl=fr&gl=FR&ceid=FR:fr"

@st.cache_data(ttl=300, show_spinner=False)
def load_critical_alerts():
    feeds = {}
    feeds.update({k: (v, True) for k, v in OFFICIAL_FEEDS.items()})
    feeds.update({k: (v, False) for k, v in NEWS_FEEDS.items()})
    feeds.update({k: (_google_news_url(v), False) for k, v in GOOGLE_NEWS_QUERIES.items()})
    cutoff = datetime.now(timezone.utc) - timedelta(days=MAX_AGE_DAYS)

    def fetch_one(source, url, official):
        try:
            response = requests.get(url, headers=HEADERS, timeout=(4, TIMEOUT))
            response.raise_for_status()
            parsed = feedparser.parse(response.content)
            items = []
            for entry in parsed.entries[:35]:
                title = _clean(entry.get("title"))
                link = entry.get("link", "")
                summary = _clean(entry.get("summary", entry.get("description", "")))[:900]
                if not title or not link:
                    continue
                published = _parse_date(entry)
                if published and published < cutoff:
                    continue
                publisher = _clean((entry.get("source") or {}).get("title", ""))
                display_source = f"{source} · {publisher}" if source.startswith("Google News") and publisher else source
                severity, score, category, country, confidence = _classify(title, summary, display_source, official)
                items.append({
                    "title": title, "summary": summary, "url": link,
                    "source": display_source, "published": published,
                    "severity": severity, "score": score, "category": category,
                    "country": country, "confidence": confidence,
                })
            return items, f"OK · {len(items)} publication(s)"
        except Exception as exc:
            return [], f"Indisponible · {type(exc).__name__}"

    items, statuses = [], {}
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {
            executor.submit(fetch_one, source, url, official): source
            for source, (url, official) in feeds.items()
        }
        for future in as_completed(futures):
            source = futures[future]
            try:
                feed_items, status = future.result()
                items.extend(feed_items)
                statuses[source] = status
            except Exception as exc:
                statuses[source] = f"Indisponible · {type(exc).__name__}"

    # First remove exact duplicate URLs/headlines, then cluster cross-media coverage.
    seen = set()
    deduped = []
    for item in items:
        key = (item["url"].split("?")[0].rstrip("/"), re.sub(r"[^a-z0-9]", "", item["title"].lower()))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    incidents = _group_incidents(deduped)
    return incidents, statuses

def _fmt_date(value):
    return value.astimezone().strftime("%d/%m/%Y · %H:%M") if value else "Date non fournie par la source"

def _render_alert(item):
    colors = {"CRITIQUE": "#b42318", "ÉLEVÉ": "#c66a12", "À SURVEILLER": "#64748b"}
    color = colors.get(item["severity"], "#64748b")
    title = html.escape(item["title"])
    summary = html.escape(item["summary"][:360])
    source = html.escape(item["source"])
    category = html.escape(item["category"])
    country = html.escape(item["country"])
    confidence = html.escape(item["confidence"])
    source_count = int(item.get("source_count", 1))
    source_label = f"{source_count} sources recoupées" if source_count > 1 else "1 source"
    url = html.escape(item["url"], quote=True)
    st.markdown(f"""
    <div style="height:100%;min-height:255px;border:1px solid rgba(128,128,128,.35);
      border-left:6px solid {color};border-radius:13px;padding:15px;
      background:var(--secondary-background-color);display:flex;flex-direction:column">
      <div style="display:flex;justify-content:space-between;gap:8px;align-items:center">
        <span style="background:{color};color:white;padding:5px 9px;border-radius:6px;
          font-size:12px;font-weight:800">{item["severity"]}</span>
        <span style="font-size:11px;opacity:.7">{_fmt_date(item["published"])}</span>
      </div>
      <div style="font-size:16px;font-weight:750;line-height:1.35;margin:12px 0 8px">{title}</div>
      <div style="font-size:13px;opacity:.85;line-height:1.45;flex:1">{summary}</div>
      <div style="font-size:12px;margin-top:12px;opacity:.8">{category} · {country}</div>
      <div style="font-size:11px;margin:5px 0 10px;opacity:.7">{source} · {confidence} · {source_label}</div>
      <a href="{url}" target="_blank" rel="noopener noreferrer"
       style="display:block;text-align:center;padding:8px;border:1px solid rgba(128,128,128,.45);
       border-radius:8px;text-decoration:none;font-weight:650">Lire la source ↗</a>
    </div>
    """, unsafe_allow_html=True)


# -------------------------------------------------------------------
# HISTORICAL EDUCATIONAL TIMELINE — SECOND WORLD WAR (1937–1945)
# -------------------------------------------------------------------
def render_ww2_timeline():
    """Responsive, educational chronology from the Asian conflict to Japan's surrender."""
    events = [
        {"date":"7 juillet 1937","year":"1937","place":"Pont Marco-Polo, près de Pékin · Chine","kind":"Contexte asiatique","color":"#64748b","title":"La guerre sino-japonaise s'intensifie","text":"Un affrontement entre troupes japonaises et chinoises près de Pékin devient le point de départ d'une guerre ouverte à grande échelle entre le Japon et la Chine. Le conflit asiatique précède donc le déclenchement de la guerre en Europe.","impact":"L'expansion japonaise en Asie et dans le Pacifique constitue l'un des foyers majeurs du conflit mondial."},
        {"date":"23 août 1939","year":"1939","place":"Moscou · URSS","kind":"Diplomatie","color":"#64748b","title":"Pacte germano-soviétique","text":"L'Allemagne nazie et l'Union soviétique signent un pacte de non-agression. Un protocole secret prévoit le partage de zones d'influence en Europe orientale, notamment en Pologne.","impact":"Hitler réduit temporairement le risque d'une guerre sur deux fronts et prépare l'invasion de la Pologne."},
        {"date":"1er septembre 1939","year":"1939","place":"Pologne","kind":"Déclenchement","color":"#b42318","title":"L'Allemagne envahit la Pologne","text":"Les forces allemandes attaquent la Pologne. La guerre en Europe commence. Le 17 septembre, l'Armée rouge entre à son tour en Pologne par l'est, conformément aux arrangements secrets du pacte.","impact":"La Pologne est écrasée et partagée entre l'Allemagne et l'URSS. La souveraineté européenne est bouleversée."},
        {"date":"3 septembre 1939","year":"1939","place":"Londres et Paris","kind":"Déclarations de guerre","color":"#b42318","title":"Le Royaume-Uni et la France déclarent la guerre","text":"Après le refus allemand de se retirer de Pologne, Londres et Paris déclarent la guerre à l'Allemagne. Le conflit devient une guerre européenne entre grandes puissances.","impact":"Le conflit ne reste plus une invasion régionale : les alliances entraînent les principales puissances occidentales."},
        {"date":"Avril–juin 1940","year":"1940","place":"Danemark, Norvège, Pays-Bas, Belgique et France","kind":"Expansion de l'Axe","color":"#c66a12","title":"L'Europe occidentale s'effondre","text":"L'Allemagne envahit le Danemark et la Norvège, puis lance son offensive à l'ouest le 10 mai. Les Pays-Bas et la Belgique sont vaincus. Les troupes britanniques et françaises évacuent Dunkerque ; Paris est occupée le 14 juin et l'armistice français est signé le 22 juin.","impact":"La majeure partie de l'Europe occidentale passe sous domination allemande. Le Royaume-Uni reste le principal adversaire européen non vaincu."},
        {"date":"Juillet–octobre 1940","year":"1940","place":"Ciel britannique et Manche · Royaume-Uni","kind":"Bataille aérienne","color":"#c66a12","title":"La bataille d'Angleterre","text":"La Luftwaffe tente de prendre le contrôle du ciel britannique afin de préparer une éventuelle invasion. La Royal Air Force résiste ; l'Allemagne abandonne son projet d'invasion à court terme.","impact":"La Grande-Bretagne reste dans la guerre et devient une base essentielle pour la future reconquête de l'Europe."},
        {"date":"22 juin 1941","year":"1941","place":"Front oriental · de la Baltique à la mer Noire","kind":"Front oriental","color":"#c66a12","title":"Opération Barbarossa : l'Allemagne attaque l'URSS","text":"L'Allemagne et ses alliés envahissent l'Union soviétique malgré le pacte de 1939. L'offensive avance rapidement, mais les distances, la résistance soviétique, les pertes et l'hiver empêchent une victoire rapide.","impact":"Le front oriental devient le théâtre terrestre central de la guerre en Europe et mobilise des ressources immenses."},
        {"date":"7 décembre 1941","year":"1941","place":"Pearl Harbor · Hawaï, États-Unis","kind":"Guerre mondiale","color":"#7c3aed","title":"Le Japon attaque Pearl Harbor","text":"L'aviation japonaise frappe par surprise la flotte américaine du Pacifique à Hawaï. Le lendemain, les États-Unis déclarent la guerre au Japon ; le 11 décembre, l'Allemagne et l'Italie déclarent la guerre aux États-Unis.","impact":"La puissance industrielle et militaire américaine entre directement dans le conflit. La guerre devient pleinement mondiale."},
        {"date":"4–7 juin 1942","year":"1942","place":"Atoll de Midway · Pacifique central","kind":"Tournant dans le Pacifique","color":"#2563eb","title":"Bataille de Midway","text":"La marine américaine intercepte l'offensive japonaise et détruit plusieurs porte-avions japonais. La bataille repose notamment sur le renseignement et la capacité américaine à anticiper l'opération.","impact":"Le Japon perd une part importante de sa capacité aéronavale embarquée. L'initiative stratégique commence à passer aux Alliés dans le Pacifique."},
        {"date":"Août 1942 – février 1943","year":"1942–43","place":"Stalingrad · Union soviétique","kind":"Tournant à l'est","color":"#2563eb","title":"Bataille de Stalingrad","text":"Les combats urbains et l'encerclement de la 6e armée allemande se terminent par sa capitulation. L'Armée rouge lance ensuite des offensives qui repoussent progressivement les forces allemandes vers l'ouest.","impact":"Défaite majeure de l'Allemagne nazie sur le front oriental : l'expansion allemande est stoppée et le rapport de force bascule."},
        {"date":"23 octobre – 4 novembre 1942","year":"1942","place":"El-Alamein · Égypte","kind":"Tournant en Afrique","color":"#2563eb","title":"Seconde bataille d'El-Alamein","text":"Les forces britanniques du général Montgomery battent l'armée germano-italienne en Égypte. Les forces de l'Axe commencent une longue retraite vers l'ouest de l'Afrique du Nord.","impact":"Le canal de Suez et l'Égypte sont sécurisés pour les Alliés ; l'Axe perd l'initiative en Afrique du Nord."},
        {"date":"8 novembre 1942","year":"1942","place":"Maroc et Algérie","kind":"Offensive alliée","color":"#2563eb","title":"Opération Torch : débarquements alliés en Afrique du Nord","text":"Les forces américaines et britanniques débarquent au Maroc et en Algérie. Elles rejoignent progressivement les forces britanniques venant d'Égypte pour prendre l'Axe en tenaille en Afrique du Nord.","impact":"Les Alliés ouvrent un nouveau front à l'ouest et préparent l'invasion de l'Italie."},
        {"date":"10 juillet – 17 août 1943","year":"1943","place":"Sicile · Italie","kind":"Ouverture du front italien","color":"#0f766e","title":"Débarquement allié en Sicile","text":"Les Alliés envahissent la Sicile. Le régime de Mussolini s'effondre ; l'Italie signe un armistice en septembre. Les forces allemandes prennent toutefois le contrôle d'une grande partie du pays et poursuivent la résistance au sud.","impact":"L'Axe perd son partenaire italien comme allié combattant. L'Italie devient un nouveau front européen long et difficile."},
        {"date":"19 avril – 16 mai 1943","year":"1943","place":"Ghetto de Varsovie · Pologne occupée","kind":"Résistance et persécution","color":"#7f1d1d","title":"Soulèvement du ghetto de Varsovie","text":"Des groupes de résistants juifs se soulèvent contre les forces allemandes venues liquider le ghetto et déporter ses habitants. Malgré une résistance organisée et courageuse, les forces nazies écrasent l'insurrection et détruisent une grande partie du quartier.","impact":"Cet événement incarne la résistance juive face à la politique nazie d'extermination et rappelle que les populations persécutées ont aussi résisté, malgré des moyens très inégaux."},
        {"date":"6 juin 1944","year":"1944","place":"Normandie · France","kind":"Débarquement allié","color":"#0f766e","title":"Jour J : débarquement en Normandie","text":"Les forces américaines, britanniques, canadiennes et alliées débarquent sur cinq plages normandes. Elles établissent une tête de pont, puis font entrer progressivement davantage de troupes et de matériel en France.","impact":"Un puissant front occidental est ouvert. L'Allemagne doit combattre simultanément les armées alliées à l'ouest et l'Armée rouge à l'est."},
        {"date":"15–25 août 1944","year":"1944","place":"Provence puis Paris · France","kind":"Libération","color":"#0f766e","title":"Débarquement de Provence et libération de Paris","text":"Les Alliés débarquent en Provence le 15 août. À Paris, l'insurrection et l'arrivée de la 2e division blindée française et des forces alliées conduisent à la libération de la capitale le 25 août.","impact":"La France est progressivement libérée et les Alliés disposent de ports et de voies d'approvisionnement supplémentaires."},
        {"date":"16 décembre 1944 – janvier 1945","year":"1944–45","place":"Ardennes · Belgique et Luxembourg","kind":"Dernière offensive allemande à l'ouest","color":"#c66a12","title":"Bataille des Ardennes","text":"L'Allemagne lance une contre-offensive surprise dans les Ardennes pour diviser les armées alliées et reprendre l'initiative. Après de durs combats, l'offensive échoue faute de réserves et de carburant suffisants.","impact":"La dernière grande tentative allemande à l'ouest est brisée. Les Alliés reprennent leur progression vers l'Allemagne."},
        {"date":"27 janvier 1945","year":"1945","place":"Auschwitz · Pologne occupée","kind":"Fin du système concentrationnaire nazi","color":"#7f1d1d","title":"Libération d'Auschwitz","text":"Les troupes soviétiques entrent dans le complexe d'Auschwitz. Les nazis avaient évacué de nombreux prisonniers lors de marches forcées ; les survivants témoignent de l'ampleur du système concentrationnaire et du génocide.","impact":"La progression alliée met au jour les preuves matérielles des crimes nazis dans les camps."},
        {"date":"16 avril – 2 mai 1945","year":"1945","place":"Berlin · Allemagne","kind":"Effondrement du Reich","color":"#b42318","title":"Bataille de Berlin et chute du régime nazi","text":"L'Armée rouge encercle puis conquiert Berlin. Adolf Hitler se suicide le 30 avril. Les forces allemandes cessent progressivement de combattre sur les différents fronts européens.","impact":"Le régime nazi s'effondre. La capitulation allemande devient imminente, mais la guerre continue en Asie et dans le Pacifique."},
        {"date":"7–8 mai 1945","year":"1945","place":"Reims puis Berlin · Allemagne","kind":"Fin de la guerre en Europe","color":"#15803d","title":"Capitulation sans condition de l'Allemagne","text":"L'acte de capitulation est signé à Reims le 7 mai et prend effet le 8 mai. Une seconde cérémonie a lieu à Berlin ; le décalage horaire explique la commémoration du 9 mai en Russie et dans plusieurs pays de l'ex-URSS.","impact":"La guerre prend fin en Europe. Le conflit se poursuit contre le Japon dans le Pacifique."},
        {"date":"6 et 9 août 1945","year":"1945","place":"Hiroshima et Nagasaki · Japon","kind":"Armes nucléaires","color":"#7f1d1d","title":"Bombardements atomiques d'Hiroshima et Nagasaki","text":"Les États-Unis larguent des bombes atomiques sur Hiroshima le 6 août et Nagasaki le 9 août. Les destructions et les effets radiologiques provoquent des souffrances massives parmi les populations civiles.","impact":"Ces bombardements, combinés à l'entrée en guerre de l'URSS contre le Japon et à l'effondrement de la position japonaise, précipitent la décision de capituler. Leur nécessité et leurs conséquences restent débattues par les historiens."},
        {"date":"8–9 août 1945","year":"1945","place":"Mandchourie · nord-est de la Chine","kind":"Offensive soviétique","color":"#7c3aed","title":"L'URSS entre en guerre contre le Japon","text":"L'Union soviétique déclare la guerre au Japon et lance une offensive majeure contre les forces japonaises en Mandchourie. L'armée japonaise perd rapidement ses positions continentales.","impact":"Le Japon fait face à un nouvel adversaire majeur sur le continent, en plus de la pression militaire américaine dans le Pacifique."},
        {"date":"15 août – 2 septembre 1945","year":"1945","place":"Tokyo · baie de Tokyo, Japon","kind":"Fin de la guerre mondiale","color":"#15803d","title":"Capitulation du Japon : fin de la Seconde Guerre mondiale","text":"L'empereur Hirohito annonce l'acceptation de la capitulation le 15 août. Le document officiel est signé le 2 septembre 1945 à bord de l'USS Missouri, dans la baie de Tokyo.","impact":"La Seconde Guerre mondiale prend officiellement fin. Le monde entre dans une nouvelle période marquée par l'ONU, la reconstruction, la décolonisation et la rivalité entre États-Unis et URSS."},
    ]

        # Detailed context for each milestone. Weaponry is described at a broad
    # historical level: battles were decided by combined systems, logistics,
    # intelligence and command, not by one magic weapon.
    details = {
      "La guerre sino-japonaise s'intensifie": {
        "gravity":"Très élevée · guerre régionale de grande ampleur",
        "military":"Offensives terrestres japonaises, appui aérien et contrôle progressif des grands axes et villes.",
        "key_means":"Artillerie, aviation et forces terrestres mécanisées. Aucun système unique n'explique les succès japonais.",
        "why":"Supériorité matérielle et organisationnelle japonaise dans plusieurs campagnes, mais résistance chinoise prolongée, profondeur du territoire et difficultés logistiques empêchent une victoire rapide.",
        "human":"Violences massives contre les civils, déplacements, destructions et crise humanitaire durable.",
      },
      "Pacte germano-soviétique": {
        "gravity":"Décision stratégique majeure · conséquences continentales",
        "military":"Événement diplomatique : il facilite temporairement la liberté d'action allemande à l'est et prévoit des zones d'influence secrètes.",
        "key_means":"Sans objet : aucun armement ne décide d'un accord diplomatique. L'effet est géopolitique et logistique.",
        "why":"Le pacte réduit temporairement le risque d'un affrontement immédiat entre Berlin et Moscou et facilite le déclenchement de la guerre contre la Pologne.",
        "human":"Le partage de territoires expose des millions de personnes à l'occupation, à la répression et aux déportations.",
      },
      "L'Allemagne envahit la Pologne": {
        "gravity":"Critique · début de la guerre européenne",
        "military":"Guerre de mouvement combinant percées blindées, aviation tactique, infanterie motorisée et attaques coordonnées sur plusieurs axes.",
        "key_means":"Chars, artillerie, aviation et communications radio utilisés conjointement ; ce n'est pas une arme isolée qui explique la campagne.",
        "why":"La coordination interarmes, la surprise opérationnelle et la supériorité allemande sur plusieurs secteurs désorganisent la défense polonaise. L'invasion soviétique à l'est scelle le partage du pays.",
        "human":"Occupation, répression, déplacements forcés et début d'une catastrophe pour les populations civiles polonaises, notamment les Juifs.",
      },
      "Le Royaume-Uni et la France déclarent la guerre": {
        "gravity":"Critique · régionalisation en guerre entre grandes puissances",
        "military":"Mobilisation et blocus ; au début, peu d'opérations terrestres majeures à l'ouest avant l'offensive allemande de 1940.",
        "key_means":"Sans vainqueur de bataille à ce stade. Les flottes, l'aviation et les armées mobilisées structurent la confrontation.",
        "why":"Les garanties données à la Pologne et les déclarations de guerre transforment l'invasion en conflit entre puissances européennes.",
        "human":"La mobilisation générale et la guerre économique touchent rapidement les sociétés et les économies européennes.",
      },
      "L'Europe occidentale s'effondre": {
        "gravity":"Critique · basculement stratégique de l'Europe",
        "military":"Offensive rapide, concentration des forces, percée dans les Ardennes, encerclement et exploitation par des unités mobiles.",
        "key_means":"Chars, aviation d'appui, artillerie et infanterie motorisée ; la coordination et le rythme opérationnel sont déterminants.",
        "why":"Les forces alliées sont surprises par l'axe principal de l'offensive et peinent à coordonner leur réponse. L'effondrement est aussi lié aux décisions de commandement et aux communications.",
        "human":"Occupation de territoires, exode de civils, prisonniers de guerre et persécutions.",
      },
      "La bataille d'Angleterre": {
        "gravity":"Très élevée · bataille décisive pour la survie britannique",
        "military":"Défense aérienne intégrée : détection radar, observation, contrôle au sol et interception coordonnée des raids.",
        "key_means":"Avions de chasse et réseau radar, soutenus par un système de commandement et de contrôle efficace.",
        "why":"Le Royaume-Uni conserve une capacité de défense aérienne et oblige l'Allemagne à renoncer à obtenir la maîtrise du ciel nécessaire à une invasion.",
        "human":"Bombardements de villes, victimes civiles et destruction d'infrastructures, sans capitulation britannique.",
      },
      "Opération Barbarossa : l'Allemagne attaque l'URSS": {
        "gravity":"Critique · ouverture du front terrestre le plus meurtrier en Europe",
        "military":"Offensive de grande profondeur avec encerclements, colonnes mobiles et frappes aériennes ; la résistance soviétique et les distances épuisent l'offensive.",
        "key_means":"Forces blindées, aviation, artillerie et infanterie ; la logistique, les chemins de fer et le ravitaillement deviennent décisifs.",
        "why":"Les succès initiaux ne suffisent pas à obtenir une victoire rapide. L'immensité du front, les pertes, la résistance soviétique et les problèmes de ravitaillement bloquent l'avance.",
        "human":"Guerre d'anéantissement, massacres de masse, famine, prisonniers maltraités et destructions à une échelle extrême.",
      },
      "Le Japon attaque Pearl Harbor": {
        "gravity":"Critique · entrée directe des États-Unis dans la guerre",
        "military":"Attaque aéronavale surprise contre une base navale ; elle vise à retarder la capacité américaine d'intervenir dans le Pacifique.",
        "key_means":"Aviation embarquée et porte-avions, démontrant le rôle croissant de la puissance aérienne navale.",
        "why":"L'attaque inflige des dégâts importants mais ne détruit pas durablement la capacité industrielle américaine ni tous les moyens stratégiques de la flotte.",
        "human":"Victimes militaires et civiles, choc politique majeur et extension rapide du conflit dans le Pacifique.",
      },
      "Bataille de Midway": {
        "gravity":"Très élevée · tournant naval majeur du Pacifique",
        "military":"Renseignement, décryptage, reconnaissance et opérations aéronavales coordonnées pour intercepter la flotte japonaise.",
        "key_means":"Aviation embarquée et porte-avions ; l'information et la capacité à localiser l'adversaire sont aussi essentielles que les avions.",
        "why":"Les Américains anticipent l'opération japonaise et concentrent leurs forces au bon endroit. Les pertes de porte-avions expérimentés réduisent la capacité offensive japonaise.",
        "human":"Pertes navales et aériennes importantes ; l'initiative stratégique bascule progressivement vers les Alliés.",
      },
      "Seconde bataille d'El-Alamein": {
        "gravity":"Très élevée · tournant de la campagne d'Afrique du Nord",
        "military":"Défense en profondeur, préparation d'artillerie, déminage, percées coordonnées et supériorité logistique alliée.",
        "key_means":"Artillerie, blindés et aviation tactique, soutenus par un ravitaillement allié supérieur.",
        "why":"Les Alliés disposent d'effectifs, de matériel et de réserves plus importants. La défense de l'Axe est progressivement percée et ne peut soutenir une longue campagne.",
        "human":"Pertes militaires lourdes et recul des forces de l'Axe à travers l'Afrique du Nord.",
      },
      "Opération Torch : débarquements alliés en Afrique du Nord": {
        "gravity":"Élevée à très élevée · ouverture d'un nouveau front",
        "military":"Débarquements amphibies coordonnés, sécurisation des ports et progression depuis plusieurs points de la côte.",
        "key_means":"Navires de transport et d'escorte, aviation embarquée, artillerie navale et forces terrestres débarquées.",
        "why":"La coordination alliée, la maîtrise maritime et les accords locaux permettent d'établir rapidement des têtes de pont et de prendre l'Axe en tenaille.",
        "human":"Combats et victimes dans les zones de débarquement ; le contrôle de l'Afrique du Nord change de mains.",
      },
      "Bataille de Stalingrad": {
        "gravity":"Critique · tournant majeur du front oriental",
        "military":"Combat urbain d'attrition, fixation des forces allemandes puis encerclement opérationnel par une contre-offensive soviétique.",
        "key_means":"Artillerie, infanterie, blindés et puissance de feu à grande échelle ; l'encerclement et l'épuisement logistique sont déterminants.",
        "why":"L'Armée rouge attaque les flancs plus vulnérables, encercle la 6e armée et empêche son ravitaillement suffisant. La capitulation transforme le rapport de force.",
        "human":"Pertes humaines et souffrances extrêmes parmi soldats et civils ; ville détruite et crise humanitaire majeure.",
      },
      "Soulèvement du ghetto de Varsovie": {
        "gravity":"Critique · persécution et résistance face au génocide",
        "military":"Résistance urbaine clandestine menée par des groupes très inférieurs en nombre et en moyens face aux forces allemandes.",
        "key_means":"Pas d'arme décisive : armes légères et moyens improvisés face à une force militaire organisée. L'enjeu est la résistance et la survie, non une bataille conventionnelle.",
        "why":"L'insurrection est écrasée par une supériorité militaire écrasante. Sa portée historique tient à la résistance opposée à la liquidation du ghetto.",
        "human":"Des milliers de personnes sont tuées ou déportées ; le ghetto est détruit. Cet événement s'inscrit dans la Shoah.",
      },
      "Débarquement allié en Sicile": {
        "gravity":"Élevée · ouverture de la campagne d'Italie",
        "military":"Opération amphibie et aéroportée, suivie d'une progression terrestre et de la sécurisation des ports et aérodromes.",
        "key_means":"Flotte de débarquement, aviation alliée, artillerie navale et forces terrestres combinées.",
        "why":"La supériorité navale et aérienne alliée facilite le débarquement. La crise politique italienne accélère ensuite la sortie de l'Italie de l'alliance avec l'Allemagne.",
        "human":"Combats, destructions et déplacement de civils ; la campagne d'Italie reste longue après la Sicile.",
      },
      "Jour J : débarquement en Normandie": {
        "gravity":"Critique · ouverture du grand front occidental",
        "military":"Débarquement amphibie massif, opérations aéroportées, tromperie stratégique, logistique maritime puis constitution d'une tête de pont.",
        "key_means":"Flotte, aviation, artillerie navale, blindés et génie militaire ; la maîtrise de la mer et du ciel protège le flux de renforts.",
        "why":"La préparation interalliée, la supériorité aéronavale, la logistique et la capacité à acheminer continuellement hommes et matériel permettent de tenir puis d'élargir la tête de pont.",
        "human":"Combats intenses et destructions dans les villes et villages normands ; les civils subissent bombardements et déplacements.",
      },
      "Débarquement de Provence et libération de Paris": {
        "gravity":"Très élevée · accélération de la libération de la France",
        "military":"Débarquement amphibie dans le sud, progression rapide vers les axes logistiques, coordination avec les forces débarquées en Normandie et la Résistance.",
        "key_means":"Transport maritime, aviation alliée, blindés, artillerie et forces terrestres mobiles.",
        "why":"La pression sur plusieurs axes, la supériorité alliée et l'affaiblissement allemand rendent le maintien de l'occupation de plus en plus difficile.",
        "human":"Combats et représailles, mais aussi soulagement des populations libérées et rétablissement progressif des autorités françaises.",
      },
      "Bataille des Ardennes": {
        "gravity":"Très élevée · dernière grande offensive allemande à l'ouest",
        "military":"Offensive surprise dans un secteur faiblement défendu, exploitation par forces blindées, puis défense alliée et contre-attaques.",
        "key_means":"Blindés, artillerie et aviation ; le manque de carburant et de réserves limite la capacité allemande à prolonger l'offensive.",
        "why":"Les Alliés réorganisent leur défense, résistent autour des points clés et bénéficient d'une supériorité logistique et aérienne croissante.",
        "human":"Pertes militaires importantes et destructions dans les Ardennes ; des civils sont pris au piège des combats.",
      },
      "Libération d'Auschwitz": {
        "gravity":"Catastrophe humaine et génocidaire révélée au monde",
        "military":"Avancée terrestre soviétique sur le front oriental ; les forces allemandes évacuent auparavant de nombreux détenus.",
        "key_means":"Aucun armement ne constitue le fait central : la libération résulte de l'avance militaire soviétique et de l'effondrement progressif du dispositif nazi.",
        "why":"L'entrée des troupes soviétiques révèle les preuves matérielles du système concentrationnaire et du génocide nazi.",
        "human":"Survivants extrêmement affaiblis, victimes innombrables et témoignages qui documentent les crimes nazis.",
      },
      "Bataille de Berlin et chute du régime nazi": {
        "gravity":"Critique · effondrement final du régime nazi",
        "military":"Offensive terrestre soviétique de grande ampleur, encerclement de la capitale et combats urbains.",
        "key_means":"Artillerie, blindés, infanterie et supériorité numérique et matérielle soviétique ; la coordination des fronts et le ravitaillement sont décisifs.",
        "why":"L'Allemagne ne dispose plus des réserves ni de la capacité opérationnelle pour arrêter l'avance soviétique. Berlin est encerclée et prise.",
        "human":"Combats urbains meurtriers, destructions massives et souffrances civiles ; le régime nazi s'effondre.",
      },
      "Capitulation sans condition de l'Allemagne": {
        "gravity":"Fin du conflit européen · conséquence stratégique majeure",
        "military":"Effondrement simultané des fronts allemands, perte des territoires, des infrastructures et de la capacité de commandement.",
        "key_means":"Aucune arme unique : la capitulation découle de la défaite militaire globale, de l'épuisement matériel et de la pression alliée sur plusieurs fronts.",
        "why":"Les armées alliées occidentales et soviétiques occupent le territoire allemand et rendent toute poursuite organisée de la guerre impossible.",
        "human":"Fin des combats en Europe, mais continent dévasté, populations déplacées et génocide révélé.",
      },
      "Bombardements atomiques d'Hiroshima et Nagasaki": {
        "gravity":"Catastrophe humanitaire extrême · usage d'armes nucléaires",
        "military":"Destruction de villes par armes nucléaires ; l'effet militaire, politique et psychologique est sans précédent.",
        "key_means":"Arme nucléaire. Les conséquences dépassent largement les objectifs militaires et touchent massivement les populations civiles.",
        "why":"Les bombardements, l'entrée en guerre soviétique contre le Japon et la situation stratégique japonaise contribuent à la décision de capituler. Leur rôle exact et leur nécessité restent débattus par les historiens.",
        "human":"Destruction massive, brûlures, traumatismes et effets radiologiques durables sur les survivants et les générations suivantes.",
      },
      "L'URSS entre en guerre contre le Japon": {
        "gravity":"Très élevée · effondrement de la position japonaise en Asie continentale",
        "military":"Offensive terrestre coordonnée sur un vaste front, combinant plusieurs axes d'avance et une forte mobilité opérationnelle.",
        "key_means":"Forces terrestres mécanisées, artillerie et aviation ; l'ampleur de l'offensive et la surprise stratégique comptent davantage qu'une arme isolée.",
        "why":"L'armée japonaise en Mandchourie est rapidement débordée. Le Japon perd l'espoir de conserver ses positions continentales ou d'obtenir une médiation soviétique.",
        "human":"Combats, prisonniers, déplacements de population et bouleversement de l'équilibre en Asie orientale.",
      },
      "Capitulation du Japon : fin de la Seconde Guerre mondiale": {
        "gravity":"Fin mondiale du conflit · basculement historique",
        "military":"Capitulation après l'effondrement de la position stratégique japonaise, les bombardements, le blocus et l'entrée en guerre de l'URSS.",
        "key_means":"Aucune arme unique : la combinaison de la puissance navale et aérienne alliée, du blocus, des offensives et des chocs politiques conduit à la décision japonaise.",
        "why":"Le gouvernement japonais accepte la capitulation ; l'acte officiel est signé le 2 septembre 1945. Les causes précises de la décision sont encore discutées.",
        "human":"La guerre prend fin après des pertes humaines massives, des destructions et des déplacements à travers l'Asie et le Pacifique.",
      },
    }

    # Restore the original visual infographic: broad event gadgets connected by a
    # continuous serpentine ribbon. Detailed analysis appears afterwards.
    st.markdown("""
    <div style="padding:18px 22px;border-radius:14px;background:#eef3f8;color:#182230;border:1px solid #d5dee8;margin:10px 0 16px;line-height:1.65;font-size:15px">
    <strong>1937–1945 · Comprendre le déroulement de la Seconde Guerre mondiale</strong><br>
    Parcours visuel en ruban : suis les événements de gauche à droite, puis de droite à gauche sur la rangée suivante.
    Chaque gadget présente la date, le lieu, le contexte et l'impact historique.
    </div>
    """, unsafe_allow_html=True)

    periods = ["Toute la chronologie", "1937–1940 · Déclenchement et expansion", "1941–1942 · Mondialisation et tournants", "1943–1944 · Recul de l'Axe", "1945 · Fin de la guerre"]
    selected_period = st.selectbox("Parcourir la chronologie", periods, key="ww2_timeline_period_visual")
    year_ranges = {
        periods[1]: {"1937","1939","1940"},
        periods[2]: {"1941","1942","1942–43"},
        periods[3]: {"1943","1944","1944–45"},
        periods[4]: {"1945"},
    }
    visible = events if selected_period == periods[0] else [e for e in events if e["year"] in year_ranges[selected_period]]
    chronological_titles = [
        "La guerre sino-japonaise s'intensifie","Pacte germano-soviétique","L'Allemagne envahit la Pologne",
        "Le Royaume-Uni et la France déclarent la guerre","L'Europe occidentale s'effondre","La bataille d'Angleterre",
        "Opération Barbarossa : l'Allemagne attaque l'URSS","Le Japon attaque Pearl Harbor","Bataille de Midway",
        "Seconde bataille d'El-Alamein","Opération Torch : débarquements alliés en Afrique du Nord",
        "Bataille de Stalingrad","Soulèvement du ghetto de Varsovie","Débarquement allié en Sicile",
        "Jour J : débarquement en Normandie","Débarquement de Provence et libération de Paris",
        "Bataille des Ardennes","Libération d'Auschwitz","Bataille de Berlin et chute du régime nazi",
        "Capitulation sans condition de l'Allemagne","Bombardements atomiques d'Hiroshima et Nagasaki",
        "L'URSS entre en guerre contre le Japon","Capitulation du Japon : fin de la Seconde Guerre mondiale",
    ]
    order = {title: index for index, title in enumerate(chronological_titles)}
    visible = sorted(visible, key=lambda event: order.get(event["title"], 999))

    legend = [("#b42318","Expansion de l'Axe / effondrement"),("#2563eb","Tournants militaires"),("#0f766e","Libération / reconquête"),("#7c3aed","Front pacifique"),("#64748b","Diplomatie / contexte")]
    legend_html = "".join(f'<span><i style="background:{color}"></i>{label}</span>' for color,label in legend)
    lanes = [visible[i:i+3] for i in range(0,len(visible),3)]
    lane_html = []
    for lane_index,lane in enumerate(lanes):
        ordered = lane if lane_index % 2 == 0 else list(reversed(lane))
        reverse_class = " reverse" if lane_index % 2 else ""
        cards = []
        for j,event in enumerate(ordered):
            accent = event["color"]
            position = "above" if (j + lane_index) % 2 == 0 else "below"
            number = order.get(event["title"],0)+1
            cards.append(f"""
              <article class="event {position}" style="--accent:{accent}">
                <div class="card">
                  <div class="date">{number:02d} · {html.escape(event['date'])}</div>
                  <div class="place">📍 {html.escape(event['place'])}</div>
                  <span class="kind">{html.escape(event['kind'])}</span>
                  <h3>{html.escape(event['title'])}</h3>
                  <p>{html.escape(event['text'])}</p>
                  <div class="impact"><b>Pourquoi c'est important</b><br>{html.escape(event['impact'])}</div>
                </div>
                <div class="node"></div>
              </article>
            """)
        lane_html.append(f'<section class="lane{reverse_class}" style="--first:{ordered[0]["color"]};--last:{ordered[-1]["color"]}">' + "".join(cards) + '</section>')

    import streamlit.components.v1 as components
    html_doc = f"""
    <!doctype html><html><head><meta charset="utf-8"><style>
    *{{box-sizing:border-box}}
    body{{margin:0;padding:8px 4px 18px;font-family:Arial,Helvetica,sans-serif;color:#202936;background:transparent}}
    .legend{{display:flex;flex-wrap:wrap;gap:9px;margin:4px 2px 20px}}
    .legend span{{display:flex;align-items:center;gap:7px;border:1px solid #94a3b833;border-radius:20px;padding:7px 10px;font-size:12px}}
    .legend i{{width:9px;height:9px;border-radius:50%;display:inline-block}}
    .flow{{display:flex;justify-content:space-between;align-items:center;margin:4px 2px 20px;padding:11px 15px;border-radius:10px;background:#94a3b822;border:1px solid #94a3b844;font-size:12px;font-weight:750}}
    .flow strong{{font-size:15px;letter-spacing:.03em}}
    .lane{{position:relative;display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:22px;min-height:440px;margin:0 0 25px;padding:0 10px}}
    .lane:before{{content:"";position:absolute;left:2%;right:2%;top:50%;height:14px;transform:translateY(-50%);border-radius:20px;background:linear-gradient(90deg,var(--first),var(--last));box-shadow:inset 0 2px 3px #0002,0 3px 7px #0002;z-index:0}}
    .lane:after{{content:"";position:absolute;top:50%;right:-2px;width:30px;height:calc(50% + 24px);border-right:14px solid var(--last);border-bottom:14px solid var(--last);border-bottom-right-radius:28px;z-index:0}}
    .lane.reverse{{direction:rtl}}
    .lane.reverse:after{{right:auto;left:-2px;border-right:0;border-left:14px solid var(--last);border-bottom-right-radius:0;border-bottom-left-radius:28px}}
    .lane:last-child:after{{display:none}}
    .event{{direction:ltr;position:relative;z-index:1;display:grid;grid-template-rows:minmax(0,1fr) 58px minmax(0,1fr);min-width:0}}
    .card{{border:1px solid #94a3b855;border-top:5px solid var(--accent);border-radius:13px;background:#fff;color:#202936;padding:15px 16px;box-shadow:0 4px 14px #172b4d18;min-width:0;align-self:stretch;overflow-wrap:anywhere}}
    .event.above .card{{grid-row:1;margin-bottom:8px}} .event.below .card{{grid-row:3;margin-top:8px}}
    .date{{font-size:16px;font-weight:900;color:var(--accent);line-height:1.3}}
    .place{{font-size:12px;color:#64748b;margin-top:5px;line-height:1.45}}
    .kind{{display:inline-block;background:var(--accent);color:white;padding:5px 8px;border-radius:5px;font-size:10px;font-weight:800;text-transform:uppercase;letter-spacing:.035em;margin:10px 0 7px}}
    h3{{font-size:17px;line-height:1.3;margin:3px 0 9px;color:#1f2937}}
    p{{font-size:13px;line-height:1.55;margin:0 0 10px;color:#334155}}
    .impact{{background:#edf3f8;border-radius:8px;padding:10px 11px;color:#334155;font-size:12px;line-height:1.5}}
    .node{{grid-row:2;align-self:center;justify-self:center;width:48px;height:48px;border-radius:50%;background:#fff;border:5px solid var(--accent);box-shadow:0 3px 10px #0003;z-index:2;position:relative}}
    .node:after{{content:"";position:absolute;inset:12px;border-radius:50%;background:var(--accent)}}
    @media(max-width:850px){{.lane{{gap:12px;min-height:490px;padding:0 3px}}.card{{padding:11px}}h3{{font-size:15px}}p{{font-size:12px}}}}
    @media(max-width:620px){{.lane,.lane.reverse{{display:flex;flex-direction:column;gap:12px;min-height:0;padding:0 0 0 28px;margin-bottom:20px;direction:ltr}}.lane:before{{left:7px;right:auto;top:0;bottom:0;width:8px;height:auto;transform:none;background:linear-gradient(180deg,var(--first),var(--last))}}.lane:after{{display:none}}.event{{display:block;padding-left:9px}}.node{{position:absolute;left:-27px;top:18px;width:28px;height:28px;border-width:4px}}.node:after{{inset:6px}}.card{{padding:14px}}}}
    </style></head><body>
      <div class="legend">{legend_html}</div>
      <div class="flow"><span>1937 · ASIE</span><strong>PARCOURS CHRONOLOGIQUE</strong><span>1945 · CAPITULATION</span></div>
      {''.join(lane_html)}
    </body></html>
    """
    components.html(html_doc, height=max(620, len(lanes)*475+100), scrolling=False)
    st.caption("Repère historique : le 8 mai 1945 marque la fin de la guerre en Europe ; le 2 septembre 1945 marque la fin officielle de la guerre mondiale après la capitulation du Japon.")

    st.divider()
    st.subheader("Dossiers détaillés des événements")
    st.caption("La chronologie graphique reste visible au-dessus. Sélectionne ensuite un événement pour ouvrir son analyse complète.")
    detail_titles = [event["title"] for event in visible]
    selected_title = st.selectbox("Événement à approfondir", detail_titles, key="ww2_detail_event")
    event = next(item for item in visible if item["title"] == selected_title)
    extra = details.get(selected_title, {})
    with st.expander(f"📖 Dossier complet · {selected_title}", expanded=False):
        st.markdown("### Ce qui s'est passé")
        st.write(event["text"])
        st.markdown("### ⚠️ Gravité et ampleur")
        st.write(extra.get("gravity", "Élevée · événement majeur du conflit"))
        st.markdown("### 🧭 Technique et stratégie militaire")
        st.write(extra.get("military", "Analyse historique non détaillée."))
        st.markdown("### ⚔️ Armements et moyens déterminants")
        st.write(extra.get("key_means", "Aucun moyen unique ne peut expliquer l’issue."))
        st.markdown("### 🎯 Pourquoi l'issue de la bataille ou de l'événement")
        st.write(extra.get("why", event["impact"]))
        st.markdown("### 👥 Conséquences humaines et civiles")
        st.write(extra.get("human", "Conséquences humaines majeures pour les populations concernées."))
        st.caption("Les résultats militaires s'expliquent par la combinaison du renseignement, du commandement, de la logistique, du terrain, des effectifs et de plusieurs catégories de moyens. Une arme isolée ne suffit presque jamais à expliquer une victoire.")



def render_critical_alerts_dashboard():
    st.title("🚨 Critical Alerts – Daily Life & Systemic Risks")
    st.markdown(
        "Page d'accueil prioritaire : événements pouvant affecter **banques, paiements, énergie, eau, "
        "télécommunications, santé, transports et infrastructures essentielles**. "
        "Les articles parlant du même incident sont regroupés en une seule fiche."
    )
    c1, c2 = st.columns([1, 5])
    with c1:
        if st.button("↻ Actualiser", use_container_width=True):
            load_critical_alerts.clear()
            st.rerun()
    with c2:
        st.caption("Cache de 5 min · page principale centrée sur les incidents des 96 dernières heures · archives conservées 14 jours · doublons multi-sources regroupés")

    with st.spinner("Analyse des sources et regroupement des événements similaires…"):
        incidents, statuses = load_critical_alerts()

    critical = [x for x in incidents if x["severity"] == "CRITIQUE"]
    high = [x for x in incidents if x["severity"] == "ÉLEVÉ"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Incidents critiques", len(critical))
    c2.metric("Incidents élevés", len(high))
    c3.metric("Incidents uniques", len(incidents))
    c4.metric("Sources actives", sum(v.startswith("OK") for v in statuses.values()))
    if critical:
        st.error("🚨 Au moins un événement est classé CRITIQUE. Vérifie son niveau de confirmation et les conséquences concrètes.")
    elif high:
        st.warning("⚠️ Des événements à vigilance élevée sont remontés.")
    else:
        st.info("Aucun événement classé critique ou élevé dans les flux collectés. Cela ne garantit pas l'absence d'incident.")

    # Family sections prevent unrelated topics and repeated company coverage from
    # being mixed into a single undifferentiated stream.
    family_order = [
        "Banques & paiements", "Énergie & eau", "Télécoms & Internet",
        "Santé & hôpitaux", "Transport & logistique", "Cyber & données",
        "Autres risques essentiels",
    ]
    severity_order = {"CRITIQUE": 0, "ÉLEVÉ": 1, "À SURVEILLER": 2}
    recent_cutoff = datetime.now(timezone.utc) - timedelta(hours=FRONT_PAGE_HOURS)
    older_incidents = []
    for family in family_order:
        family_items = [x for x in incidents if x["category"] == family]
        if not family_items:
            continue
        # New incidents are prioritised on the front page. Older items remain
        # available in the archive instead of being presented as fresh news.
        family_items.sort(key=lambda x: (
            -(x["published"].timestamp() if x["published"] else 0),
            severity_order.get(x["severity"], 9),
        ))
        recent_items = [
            x for x in family_items
            if x["published"] is not None and x["published"] >= recent_cutoff
        ]
        older_incidents.extend(x for x in family_items if x not in recent_items)
        top_items = recent_items[:2]
        if not top_items:
            continue
        st.subheader(f"{family} · {len(top_items)} actualité(s) récente(s)")
        cols = st.columns(2, gap="medium")
        for col, item in zip(cols, top_items):
            with col:
                _render_alert(item)

    if not any(x["published"] is not None and x["published"] >= recent_cutoff for x in incidents):
        st.info("Aucun nouvel incident daté des 96 dernières heures dans les sources suivies. Les incidents plus anciens restent accessibles dans l’archive.")

    with st.expander("Archives récentes · incidents de plus de 96 h (jusqu'à 14 jours)", expanded=False):
        if not older_incidents:
            st.caption("Aucun incident plus ancien à archiver.")
        else:
            for item in older_incidents:
                published = _fmt_date(item["published"])
                st.markdown(f"**{item['severity']} · {item['category']} · {published}** — [{item['title']}]({item['url']})")
                st.caption(f"{item['source']} · {item['confidence']} · {item.get('source_count', 1)} source(s)")
                if item.get("summary"):
                    st.write(item["summary"][:280])

    st.divider()
    st.subheader("🕰️ Seconde Guerre mondiale · Chronologie historique")
    render_ww2_timeline()

    with st.expander("Sources complémentaires et méthode de regroupement", expanded=False):
        for item in incidents:
            if item["source_count"] > 1:
                st.markdown(f"**{item['title']}** — couvert par {item['source_count']} sources")
                for related in item["related_links"]:
                    st.markdown(f"- [{related['source']} : {related['title']}]({related['url']})")
        st.divider()
        for source, status in statuses.items():
            st.write(f"**{source}** — {status}")
        st.caption(
            "Regroupement par famille, pays et similarité du titre/résumé. Le nom d'une entreprise "
            "commun à plusieurs articles ne suffit pas à fusionner deux événements : le sujet doit "
            "également être similaire. Les niveaux de gravité sont des règles de tri, pas une "
            "certification officielle. Les médias sont à corroborer."
        )

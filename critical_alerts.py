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

    st.markdown("""
    <style>
    .ww2-intro{padding:18px 22px;border-radius:14px;background:var(--secondary-background-color);
      border:1px solid rgba(128,128,128,.25);margin:10px 0 16px;line-height:1.65;font-size:15px}
    .ww2-legend{display:flex;flex-wrap:wrap;gap:9px;margin:12px 0 22px}
    .ww2-legend span{font-size:12px;border:1px solid rgba(128,128,128,.25);padding:7px 11px;border-radius:20px}
    .ww2-wrap{width:100%;max-width:100%;margin:0 auto;overflow:visible}
    .ww2-lane{position:relative;display:grid;grid-template-columns:repeat(3,minmax(0,1fr));
      gap:22px;padding:0 10px;margin:0 0 24px;min-height:410px}
    .ww2-lane:before{content:"";position:absolute;left:2%;right:2%;top:50%;height:13px;
      transform:translateY(-50%);border-radius:20px;background:var(--lane-gradient);
      box-shadow:inset 0 2px 3px rgba(0,0,0,.13),0 3px 7px rgba(0,0,0,.10);z-index:0}
    .ww2-lane:after{content:"";position:absolute;right:-2px;top:50%;width:30px;height:calc(50% + 24px);
      border-right:13px solid var(--turn-color);border-bottom:13px solid var(--turn-color);
      border-bottom-right-radius:30px;z-index:0;pointer-events:none}
    .ww2-lane.ww2-reverse{direction:rtl}
    .ww2-lane.ww2-reverse:after{right:auto;left:-2px;border-right:0;border-left:13px solid var(--turn-color);
      border-bottom-right-radius:0;border-bottom-left-radius:30px}
    .ww2-lane.ww2-last:after{display:none}
    .ww2-item{direction:ltr;position:relative;z-index:1;display:grid;
      grid-template-rows:minmax(0,1fr) 54px minmax(0,1fr);min-width:0}
    .ww2-card{align-self:stretch;border:1px solid rgba(128,128,128,.28);
      border-top:5px solid var(--accent);border-radius:13px;padding:15px 16px;
      background:var(--secondary-background-color);box-shadow:0 4px 13px rgba(0,0,0,.07);
      min-width:0;overflow-wrap:anywhere}
    .ww2-item.ww2-above .ww2-card{grid-row:1;margin-bottom:8px}
    .ww2-item.ww2-below .ww2-card{grid-row:3;margin-top:8px}
    .ww2-date{font-size:16px;font-weight:900;color:var(--accent);line-height:1.3}
    .ww2-place{font-size:13px;line-height:1.45;opacity:.82;margin-top:5px}
    .ww2-kind{display:inline-block;font-size:10px;font-weight:850;letter-spacing:.045em;
      text-transform:uppercase;color:white;background:var(--accent);padding:5px 8px;border-radius:5px;margin:10px 0 7px}
    .ww2-card h4{font-size:18px;line-height:1.28;margin:3px 0 9px;color:var(--text-color)}
    .ww2-card p{font-size:14px;line-height:1.58;margin:0 0 10px;color:var(--text-color);opacity:.94}
    .ww2-impact{font-size:13px;line-height:1.52;padding:10px 11px;border-radius:8px;
      background:rgba(128,128,128,.11);color:var(--text-color)}
    .ww2-node{grid-row:2;align-self:center;justify-self:center;position:relative;width:49px;height:49px;
      display:flex;align-items:center;justify-content:center;border-radius:50%;background:var(--background-color);
      border:5px solid var(--accent);box-shadow:0 3px 10px rgba(0,0,0,.18);z-index:2}
    .ww2-node:after{content:"";position:absolute;width:15px;height:15px;border-radius:50%;background:var(--accent)}
    .ww2-flow{display:flex;justify-content:space-between;align-items:center;margin:4px 2px 18px;
      padding:11px 15px;border-radius:10px;background:var(--secondary-background-color);
      border:1px solid rgba(128,128,128,.22);font-size:12px;font-weight:750}
    .ww2-flow strong{font-size:16px;letter-spacing:.02em}
    @media(max-width:900px){
      .ww2-lane{gap:12px;min-height:470px;padding:0 4px}
      .ww2-card{padding:12px}
      .ww2-card h4{font-size:16px}
      .ww2-card p{font-size:13px}
      .ww2-impact{font-size:12px}
    }
    @media(max-width:680px){
      .ww2-lane,.ww2-lane.ww2-reverse{display:flex;flex-direction:column;gap:13px;
        min-height:0;padding:0 0 0 25px;margin-bottom:22px;direction:ltr}
      .ww2-lane:before{left:6px;right:auto;top:0;bottom:0;width:8px;height:auto;transform:none;
        background:linear-gradient(180deg,#60a5fa,#a78bfa,#34d399)}
      .ww2-lane:after{display:none}
      .ww2-item{display:block;padding-left:9px}
      .ww2-node{position:absolute;left:-26px;top:18px;width:28px;height:28px;border-width:4px}
      .ww2-node:after{width:8px;height:8px}
      .ww2-card{margin:0!important;padding:14px}
      .ww2-flow{font-size:11px}
    }
    </style>
    <div class="ww2-intro">
      <strong>1937–1945 · Comprendre le déroulement de la Seconde Guerre mondiale</strong><br>
      Suis le ruban chronologique de gauche à droite, puis de droite à gauche sur la rangée suivante.
      Chaque étape présente une date, un lieu, les faits et leurs conséquences.
      Les cartes sont volontairement plus larges pour permettre une lecture confortable.
    </div>
    <div class="ww2-legend">
      <span>🔴 Expansion de l'Axe / effondrement</span><span>🔵 Tournants militaires</span>
      <span>🟢 Libération / capitulation</span><span>🟣 Guerre du Pacifique</span>
      <span>⚫ Contexte et diplomatie</span>
    </div>
    """, unsafe_allow_html=True)

    periods = ["Toute la chronologie", "1937–1940 · Déclenchement et expansion", "1941–1942 · Mondialisation et tournants", "1943–1944 · Recul de l'Axe", "1945 · Fin de la guerre"]
    selected = st.selectbox("Parcourir la chronologie", periods, key="ww2_timeline_period")
    year_ranges = {
        periods[1]: {"1937","1939","1940"},
        periods[2]: {"1941","1942","1942–43"},
        periods[3]: {"1943","1944","1944–45"},
        periods[4]: {"1945"},
    }
    visible = events if selected == periods[0] else [e for e in events if e["year"] in year_ranges[selected]]

    st.markdown('<div class="ww2-flow"><span>1937 · ASIE</span><strong>PARCOURS CHRONOLOGIQUE</strong><span>1945 · CAPITULATION</span></div>', unsafe_allow_html=True)
    lanes = [visible[i:i+3] for i in range(0, len(visible), 3)]
    lane_html = []
    for lane_index, lane in enumerate(lanes):
        reverse = lane_index % 2 == 1
        ordered = list(reversed(lane)) if reverse else lane
        lane_style = "ww2-lane ww2-reverse" if reverse else "ww2-lane"
        if lane_index == len(lanes)-1:
            lane_style += " ww2-last"
        items_html = []
        for j, event in enumerate(ordered):
            accent = event["color"]
            # Alternate text cards above and below the central track.
            above = (j + lane_index) % 2 == 0
            position = "ww2-above" if above else "ww2-below"
            card_html = f"""
            <div class="ww2-item {position}" style="--accent:{accent}">
              <div class="ww2-card">
                <div class="ww2-date">{html.escape(event['date'])}</div>
                <div class="ww2-place">📍 {html.escape(event['place'])}</div>
                <span class="ww2-kind">{html.escape(event['kind'])}</span>
                <h4>{html.escape(event['title'])}</h4>
                <p>{html.escape(event['text'])}</p>
                <div class="ww2-impact"><strong>Pourquoi c'est important :</strong><br>{html.escape(event['impact'])}</div>
              </div>
              <div class="ww2-node" aria-hidden="true"></div>
            </div>
            """
            items_html.append(card_html)
        # Each lane has its own continuous horizontal segment; the turn connector
        # at the edge visually joins it to the next lane.
        lane_html.append(f'<div class="{lane_style}" style="--lane-gradient:linear-gradient(90deg,{ordered[0]["color"]},{ordered[-1]["color"]});--turn-color:{ordered[-1]["color"]}">' + "".join(items_html) + '</div>')

    st.markdown('<div class="ww2-wrap">' + "".join(lane_html) + '</div>', unsafe_allow_html=True)
    st.caption("Repère historique : le 8 mai 1945 marque la fin de la guerre en Europe ; le 2 septembre 1945 marque la fin officielle de la Seconde Guerre mondiale après la capitulation du Japon.")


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

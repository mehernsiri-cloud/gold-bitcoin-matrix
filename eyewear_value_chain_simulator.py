"""Independent, editable value-chain decision simulator for the eyewear brand."""
from __future__ import annotations

import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


DATA_FILE = os.path.join("data", "eyewear_value_chain_scenarios.json")
CURRENCY = "AED"

STAGES = {
    "1. Business setup & administration": [
        ("Business setup & administration", "UAE jurisdiction and legal form, trade licence, permitted activities, registered address, banking readiness, corporate records and annual renewals"),
    ],
    "2. Market validation & business strategy": [
        ("Market intelligence", "Research, customer interviews, competitor mapping, surveys, landing-page tests"),
        ("Brand strategy & IP", "Naming, positioning, trademark search, brand platform, identity, guidelines, IP rights"),
    ],
    "3. Product strategy, design & development": [
        ("Product portfolio", "Collection architecture, models, colours, SKU plan, pricing architecture"),
        ("Product design & development", "Design, CAD, technical pack, prototypes, materials, fit and sample rounds"),
        ("Brand identity & packaging", "Logo system, visual identity, packaging design, stationery, source files"),
    ],
    "4. Supplier sourcing, compliance & manufacturing": [
        ("Supplier sourcing & contracting", "Factory search, negotiation, MOQ, contract, payment terms, tooling and IP"),
        ("Testing & compliance", "UV/optical testing, lab reports, conformity route, labels, technical file"),
        ("Manufacturing & quality control", "Production, golden sample, inspections, AQL, rework and batch traceability"),
    ],
    "5. Import & inbound logistics": [
        ("Import & inbound logistics", "Freight, insurance, customs, duty, clearance, importer of record, receiving"),
    ],
    "6. Digital commerce & acquisition": [
        ("E-commerce & digital experience", "Shopify build, theme, UX, product pages, payment, analytics, CRO and maintenance"),
        ("Content & social media", "Photography, video, Reels, Stories, carousels, copywriting, publishing and community"),
        ("Paid marketing & acquisition", "Meta/TikTok ads, Google, creators, affiliates, agency management and reporting"),
    ],
    "7. Fulfilment & customer experience": [
        ("Inventory & warehousing", "Storage, stock control, inventory reporting, cycle counts, reorder planning"),
        ("Order fulfilment & delivery", "Pick-pack, packaging, last-mile delivery, tracking, failed delivery and returns transport"),
        ("Customer service & warranty", "Support channels, returns, exchanges, refunds, warranty, replacements and reviews"),
    ],
    "8. Finance, performance & expansion": [
        ("Finance, pricing & performance", "Accounting, bookkeeping, VAT, tax advice, reporting, cash management and FX"),
        ("Retention & international expansion", "CRM, email, loyalty, referrals, GCC expansion, localisation and country setup"),
    ],
}

NODE_DESCRIPTIONS = {
    "Business setup & administration": "Establish the UAE operating entity and make it ready to trade: select the jurisdiction and legal form, confirm licensed activities, secure the trade licence and registered address, prepare corporate records and banking documentation, and plan renewals. Exact costs depend on the selected free zone or mainland route and visa requirements.",
    "Market intelligence": "Understand who will buy, why, at what price and how much demand can be validated before committing stock.",
    "Brand strategy & IP": "Define the brand platform and protect the name, identity and commercial rights.",
    "Product portfolio": "Choose the models, colours and quantities that balance customer choice with inventory risk.",
    "Product design & development": "Translate the product idea into measurable specifications, samples and production-ready files.",
    "Brand identity & packaging": "Assess the Art Director or agency proposal, deliverables, rounds, ownership and total brand investment.",
    "Content & social media": "Build a publishing and production plan by format, frequency, channel and asset cost.",
    "Supplier sourcing & contracting": "Evaluate full-service eyewear partners across two sourcing routes: UAE ready stock for rapid local testing, or custom GLORA production with branded frames and packaging. Compare complete delivered cost, stock availability, customization scope, MOQ, lead time and quality responsibility.",
    "Testing & compliance": "Price the testing and documentation required for the exact products and markets.",
    "Manufacturing & quality control": "Calculate production, tooling, inspection, defect and rework exposure.",
    "Import & inbound logistics": "Calculate the real cost of getting sellable units into the UAE.",
    "E-commerce & digital experience": "Build the complete online presence: website and e-commerce, domain, business email, web-ready digital assets, payment and shipping integrations, analytics, launch testing and ongoing technical support.",
    "Paid marketing & acquisition": "Separate agency fees, media spend, creator fees and performance-based costs.",
    "Inventory & warehousing": "Understand storage, receiving, inventory control and working-capital implications.",
    "Order fulfilment & delivery": "Calculate pick-pack, packaging, carrier, delivery and reverse-logistics costs.",
    "Customer service & warranty": "Price the support model and estimate returns, refunds and warranty cost.",
    "Finance, pricing & performance": "Include accounting, tax, payment, reporting and financial-control services.",
    "Retention & international expansion": "Assess CRM, retention activity and the incremental cost of entering another country.",
}

# Planning baseline for a lean UAE-first online launch. All amounts are illustrative AED estimates,
# not supplier quotations. Fees are scoped to avoid duplicating per-pair / per-order assumptions below.
DEFAULT_SERVICES = {
    "Business setup & administration": [
        ["UAE company formation and trade licence", "UAE free-zone or mainland authority / formation adviser", "Illustrative launch allowance for entity formation, trade licence and initial authority charges. Confirm jurisdiction, permitted activities, flexi-desk or office requirement, establishment card and visa eligibility before commitment; visa costs and add-on activities may be extra.", "One-off", 12000, 10000, 1, 1, 1, "Example"],
        ["Corporate documents and bank-account preparation", "Company formation adviser / UAE bank", "Prepare incorporation documents, shareholder and director records, KYC pack and bank-account application support. Bank approval is not guaranteed and minimum-balance requirements are excluded.", "One-off", 1500, 1000, 1, 1, 1, "Example"],
        ["Licence renewal and registered-address allowance", "UAE authority / registered-address provider", "Annual licence renewal and basic registered-address allowance, shown as a monthly equivalent for planning. Actual renewal package and office requirement depend on jurisdiction.", "Monthly", 900, 750, 1, 12, 1, "Example"],
    ],
    "Market intelligence": [
        ["Market research and demand validation", "UAE market research freelancer / boutique agency", "One-off launch study: 10-15 competitor benchmark, target-customer interviews or survey, price positioning, channel assessment and demand-validation recommendations. Includes a concise findings report; paid media, website build and respondent incentives excluded.", "One-off", 2500, 2000, 1, 1, 1, "Example"],
        ["Market and competitor monitoring", "Market research freelancer / analyst", "Monthly operating service: monitor key UAE eyewear competitors, retail prices, promotions, customer reviews and relevant category trends; provide one short monthly insight report and recommended actions. Large custom studies excluded.", "Monthly", 750, 500, 1, 12, 1, "Example"],
    ],
    "Brand strategy & IP": [
        ["Brand positioning and strategy platform", "UAE brand strategist / independent consultant", "One-off strategy engagement: target audience, customer promise, positioning, value proposition, accessible-premium price logic, brand personality, tone of voice, key messages and a concise brand strategy document. Visual identity design, trademark-agent fees and government filing fees excluded.", "One-off", 4500, 3500, 1, 1, 1, "Example"],
        ["Brand and IP advisory retainer", "UAE brand/IP consultant or trademark agent", "Monthly operating allowance for brand consistency reviews, guidance on commercial use of the name and identity, basic trademark-watch coordination and one scheduled advisory review. Formal legal opinions, enforcement, new filings and official renewal fees excluded.", "Monthly", 600, 400, 1, 12, 1, "Example"],
    ],
    "Product portfolio": [
        ["Collection and SKU architecture", "Product consultant / founder-led", "Define 4-6 launch styles, colourways, hero products and SKU logic", "One-off", 1800, 1200, 1, 1, 1, "Example"],
        ["Pricing and assortment review", "Commercial consultant", "Price ladder, good-better-best mix, opening buy and reorder logic", "One-off", 1200, 900, 1, 1, 1, "Example"],
    ],
    "Product design & development": [
        ["Design and technical pack", "Eyewear product designer", "Design brief, CAD / drawings, dimensions, materials and factory-ready tech pack", "One-off", 4500, 3500, 1, 1, 1, "Example"],
        ["Prototype and sample rounds", "Eyewear factory (sample stage)", "Prototype samples, fit review and up to two refinement rounds; shipping may be extra", "One-off", 2500, 2000, 1, 1, 1, "Example"],
    ],
    "Brand identity & packaging": [
        ["Brand identity system", "UAE branding studio", "Logo suite, typography, colour, visual rules, brand guide and source files", "One-off", 6500, 5000, 1, 1, 1, "Example"],
        ["Packaging design and artwork", "Packaging designer", "Case, cleaning cloth, box, inserts and print-ready artwork", "One-off", 2200, 1800, 1, 1, 1, "Example"],
        ["Packaging samples and setup", "Packaging supplier", "Sample set and print setup; production packaging units excluded", "One-off", 900, 700, 1, 1, 1, "Example"],
    ],
    "Content & social media": [
        ["Social strategy and launch calendar", "Social media freelancer / agency", "Content pillars, channel plan, launch calendar and monthly reporting template", "One-off", 1800, 1400, 1, 1, 1, "Example"],
        ["Content management retainer", "Instagram / TikTok social media manager", "Monthly management of both Instagram and TikTok: content calendar, captions, scheduling and publishing, community moderation and one performance report. Planning baseline: 12 published posts per month across both channels; content production is budgeted separately.", "Monthly", 2200, 1800, 1, 1, 1, "Example"],
        ["Short-form video production", "UAE content creator", "Edited Reels / TikTok clips with captions; 4 videos per month", "Per order", 300, 250, 4, 12, 1, "Example"],
        ["Stories and static creative", "Social media designer", "Story frames and feed creatives; 8 pieces per month", "Per order", 65, 50, 8, 12, 1, "Example"],
        ["Product photography session", "Product photographer", "Launch shoot and edited pack of product / lifestyle images", "One-off", 1800, 1500, 1, 1, 1, "Example"],
        ["UGC creator content", "Micro creator", "Two creator videos with agreed organic usage rights; paid usage to confirm", "Per order", 450, 350, 2, 1, 1, "Example"],
    ],
    "Supplier sourcing & contracting": [
        ["Factory sourcing and negotiation", "Sourcing agent", "Shortlist factories, compare MOQ, materials, terms and negotiate first order", "One-off", 2500, 1800, 1, 1, 1, "Example"],
        ["Supplier audit / onboarding", "Third-party sourcing partner", "Document review, capability checks and supplier onboarding", "One-off", 1200, 900, 1, 1, 1, "Example"],
    ],
    "Testing & compliance": [
        ["Product testing allowance", "Accredited testing laboratory", "Initial UV / optical performance testing for representative sunglasses models; exact test plan to confirm", "One-off", 3500, 2500, 1, 1, 1, "Example"],
        ["Technical documentation and labels", "Product compliance consultant", "Review applicable requirements, product information, warnings and technical file", "One-off", 1800, 1400, 1, 1, 1, "Example"],
    ],
    "Manufacturing & quality control": [
        ["Pre-shipment inspection", "Independent QC inspector", "One inspection visit / batch, workmanship, dimensions, packaging and defect report", "Per order", 900, 700, 1, 1, 1, "Example"],
        ["Production defect / rework reserve", "Internal planning allowance", "Provisional quality reserve; replace with actual defect and supplier recovery data", "% revenue", 1.5, 1.0, 1, 12, 1, "Example"],
    ],
    "Import & inbound logistics": [
        ["Freight and customs coordination", "Freight forwarder / customs broker", "Shipment booking, export documents and UAE import clearance coordination; freight/duty per pair kept in shared assumptions", "One-off", 900, 700, 1, 1, 1, "Example"],
        ["Cargo insurance and receiving admin", "Forwarder / receiving partner", "Shipment insurance administration and inbound discrepancy report", "One-off", 350, 250, 1, 1, 1, "Example"],
    ],
    "E-commerce & digital experience": [
        ["E-commerce store build & launch integrations", "Shopify specialist / e-commerce agency", "One-off delivery: Shopify setup, responsive theme, navigation, product and collection pages, cart, checkout, payment-gateway connection, shipping-label integration, basic analytics, launch testing and handover. Excludes brand identity, product photography and physical delivery charges.", "One-off", 5500, 4500, 1, 1, 1, "Example"],
        ["Web-ready brand asset adaptation", "Graphic / digital designer", "Adapt the approved brand identity into website banners, collection graphics, icons, favicon and reusable web templates. Excludes core logo/brand identity and social content production.", "One-off", 1800, 1400, 1, 1, 1, "Example"],
        ["Domain & business email setup", "Domain registrar / email provider", "Register the domain in the brand owner's name, configure DNS and branded email, authenticate the sender and hand over account access. No recurring renewal included.", "One-off", 500, 400, 1, 1, 1, "Example"],
        ["Platform, essential apps & domain/email renewals", "E-commerce platform / software providers", "Combined monthly allowance for hosted-store subscription, only essential apps, domain renewal and business email. Remove any item already included in the platform plan.", "Monthly", 350, 260, 1, 12, 1, "Example"],
        ["Website maintenance & analytics review", "Shopify support freelancer / founder-led", "Monthly technical health checks, minor fixes, app updates and a short review of traffic, conversion and checkout performance. Excludes new features and paid-campaign management.", "Monthly", 650, 400, 1, 12, 1, "Example"],
        ["Payment processing percentage fee", "Payment service provider (PSP)", "Variable PSP charge on successfully processed online sales. Illustrative rate only; confirm the UAE provider's actual card, international-card and settlement tariffs.", "% revenue", 2.9, 2.5, 1, 12, 1, "Example"],
        ["Payment processing fixed fee", "Payment service provider (PSP)", "Fixed PSP charge per successful paid order, in addition to the percentage fee. Illustrative AED 1 per transaction; confirm actual tariff.", "Per order", 1, 0.75, 45, 12, 1, "Example"],
    ],
    "Paid marketing & acquisition": [
        ["Campaign management", "Performance marketing freelancer / agency", "Meta / TikTok campaign setup, optimisation and monthly reporting; media excluded", "Monthly", 1800, 1400, 1, 12, 1, "Example"],
        ["Paid media budget", "Meta / TikTok / Google", "Test-and-learn media allowance across launch campaigns", "Monthly", 3500, 2500, 1, 12, 1, "Example"],
        ["Influencer / creator fees", "Micro creators", "Two paid creator collaborations per month; product gifting excluded", "Per order", 500, 350, 2, 12, 1, "Example"],
        ["Affiliate commission", "Affiliate partners", "Commission on attributable net sales; validate attribution and payout rules", "% revenue", 5, 4, 1, 12, 1, "Example"],
    ],
    "Inventory & warehousing": [
        ["Monthly storage allowance", "UAE 3PL / small storage provider", "Small launch stock footprint; storage tier and minimum monthly charge to confirm", "Monthly", 500, 350, 1, 12, 1, "Example"],
        ["Inbound receiving and stock setup", "UAE 3PL", "Initial SKU count, barcode / location setup and receiving reconciliation", "One-off", 450, 350, 1, 1, 1, "Example"],
        ["Inventory control support", "UAE 3PL", "Cycle count and monthly inventory report", "Monthly", 180, 130, 1, 12, 1, "Example"],
    ],
    "Order fulfilment & delivery": [
        ["3PL pick-and-pack service", "UAE 3PL", "Pick, pack and dispatch handling fee; carrier delivery charge remains in shared per-order assumption", "Per order", 8, 6, 45, 12, 1, "Example"],
        ["Returns handling", "UAE 3PL", "Inspect, restock and report returned parcels; reverse carrier cost excluded", "Per order", 12, 9, 4, 12, 1, "Example"],
    ],
    "Customer service & warranty": [
        ["Customer support allowance", "Part-time virtual assistant / support partner", "Email, WhatsApp, order questions and basic after-sales support", "Monthly", 650, 450, 1, 12, 1, "Example"],
        ["Warranty and replacement reserve", "Internal planning allowance", "Provisional reserve for replacements and goodwill; calibrate from actual claims", "% revenue", 1, 0.75, 1, 12, 1, "Example"],
    ],
    "Finance, pricing & performance": [
        ["Bookkeeping and monthly reporting", "UAE accounting firm", "Monthly bookkeeping, reconciliations and management summary", "Monthly", 650, 500, 1, 12, 1, "Example"],
        ["VAT and corporate tax support", "UAE tax adviser", "Periodic VAT support and corporate tax compliance allowance; scope depends on entity", "Monthly", 450, 350, 1, 12, 1, "Example"],
    ],
    "Retention & international expansion": [
        ["Email / CRM platform", "CRM software provider", "Email platform and basic automation allowance", "Monthly", 180, 120, 1, 12, 1, "Example"],
        ["Retention campaign execution", "Freelancer / founder-led", "Monthly email campaign, customer segmentation and repeat-purchase review", "Monthly", 350, 250, 1, 12, 1, "Example"],
        ["GCC expansion readiness study", "Market-entry consultant", "One target-market review covering demand, fulfilment, tax and localisation; defer until UAE validation", "One-off", 1800, 1200, 1, 1, 1, "Example"],
    ],
}

def _default_rows(node: str) -> pd.DataFrame:
    rows = DEFAULT_SERVICES.get(node, [
        ["Professional service / deliverable", "Planning assumption", "Describe exactly what is included and excluded", "One-off", 500, 400, 1, 1, 1, "Example"],
        ["Ongoing support / operating fee", "Planning assumption", "Describe scope, response times and outputs", "Monthly", 250, 200, 1, 12, 1, "Example"],
    ])
    frame = pd.DataFrame(rows, columns=[
        "Service / cost item", "Provider", "Deliverable / scope", "Pricing model",
        "Fee (AED)", "Target fee (AED)", "Units / month", "Months", "Quantity", "Quote status"
    ])
    # Seed provisional comparison values at 20% of forecast; these are not real invoices.
    frame["Actual fee (AED)"] = pd.to_numeric(frame["Fee (AED)"], errors="coerce").fillna(0) * 0.20
    frame["Actual provider"] = "Provisional assumption (20% of forecast)"
    return frame

def _load_state():
    # Keep current session values, otherwise restore the persisted scenario.
    if "vc_scenario_data" not in st.session_state:
        try:
            with open(DATA_FILE, "r", encoding="utf-8") as f:
                payload = json.load(f)
            st.session_state["vc_scenario_data"] = payload.get("nodes", payload)
            for key, state_key in [
                ("price", "vc_price"), ("vat", "vc_vat"), ("orders_per_month", "vc_orders"),
                ("pairs_per_year", "vc_pairs"), ("factory", "vc_factory"), ("inbound", "vc_inbound"),
                ("packaging", "vc_pack"), ("fulfilment", "vc_fulfil"), ("cac", "vc_cac"),
                ("payment_fee_pct", "vc_payment"), ("returns_pct", "vc_returns"),
                ("allocation_horizon_months", "vc_horizon"), ("supplier_mode", "vc_supplier_mode"),
                ("supplier_quote", "vc_supplier_quote"), ("supplier_extra_cost", "vc_supplier_extra"),
                ("target_margin", "vc_target_margin")
            ]:
                if key in payload.get("assumptions", {}):
                    st.session_state[state_key] = payload["assumptions"][key]
        except Exception:
            st.session_state["vc_scenario_data"] = {}

    # Upgrade legacy blank/zero placeholder rows to the new illustrative baseline.
    # Preserve any node where the user has entered a provider, a fee, or a different status.
    store = st.session_state["vc_scenario_data"]
    # Replace only the untouched legacy digital-node defaults; preserve any partner-edited data.
    legacy_digital = store.get("E-commerce & digital experience")
    if legacy_digital:
        legacy_frame = pd.DataFrame(legacy_digital)
        legacy_names = {"Shopify store setup", "Apps and platform subscriptions", "Maintenance and conversion optimisation"}
        prior_baseline_names = {
            "Website and e-commerce store build", "Digital art direction and web asset pack",
            "Domain, DNS and business email setup", "Payment gateway onboarding and integration",
            "Shipping carrier / aggregator integration", "Analytics and tracking implementation",
            "E-commerce platform subscription", "Essential website applications",
            "Domain and business email renewals", "Technical maintenance and support",
            "Analytics reporting and optimisation", "Payment processing percentage fee",
            "Payment processing fixed fee", "Website-ready digital asset pack",
            "Payments, shipping, analytics and launch QA", "Analytics and conversion review",
            "E-commerce store build & launch integrations", "Web-ready brand asset adaptation",
            "Domain & business email setup", "Platform, essential apps & domain/email renewals",
            "Website maintenance & analytics review"
        }
        saved_names = set(legacy_frame.get("Service / cost item", []))
        if (saved_names == legacy_names or saved_names.issubset(prior_baseline_names)) and legacy_frame.get("Quote status", pd.Series(dtype=str)).astype(str).eq("Example").all():
            store["E-commerce & digital experience"] = _default_rows("E-commerce & digital experience").to_dict("records")
    for stage_nodes in STAGES.values():
        for node, _ in stage_nodes:
            rows = store.get(node)
            if not rows:
                store[node] = _default_rows(node).to_dict("records")
                continue
            frame = pd.DataFrame(rows)
            fee_values = pd.to_numeric(frame.get("Fee (AED)", pd.Series(dtype=float)), errors="coerce").fillna(0)
            target_values = pd.to_numeric(frame.get("Target fee (AED)", pd.Series(dtype=float)), errors="coerce").fillna(0)
            providers = frame.get("Provider", pd.Series([""] * len(frame))).fillna("").astype(str).str.strip()
            statuses = frame.get("Quote status", pd.Series(["To validate"] * len(frame))).fillna("To validate").astype(str)
            is_legacy_placeholder = (
                len(frame) > 0
                and (fee_values == 0).all()
                and (target_values == 0).all()
                and (providers == "").all()
                and statuses.isin(["To validate", "Example"]).all()
            )
            if is_legacy_placeholder:
                store[node] = _default_rows(node).to_dict("records")
                continue

            # One-time migration: populate blank Actual values from 20% of the
            # corresponding Forecast. Preserve any non-zero user-entered Actual.
            if "Actual fee (AED)" not in frame.columns:
                frame["Actual fee (AED)"] = 0.0
            actual_values = pd.to_numeric(frame["Actual fee (AED)"], errors="coerce").fillna(0)
            missing_actual = actual_values <= 0
            frame.loc[missing_actual, "Actual fee (AED)"] = fee_values.loc[missing_actual] * 0.20
            if "Actual provider" not in frame.columns:
                frame["Actual provider"] = ""
            provider_values = frame["Actual provider"].fillna("").astype(str)
            provider_values.loc[missing_actual] = "Provisional assumption (20% of forecast)"
            frame["Actual provider"] = provider_values
            store[node] = frame.to_dict("records")
    st.session_state["vc_scenario_data"] = store

def _save_state():
    os.makedirs(os.path.dirname(DATA_FILE), exist_ok=True)
    payload = {
        "assumptions": {
            "price": st.session_state.get("vc_price", 249),
            "vat": st.session_state.get("vc_vat", 5),
            "orders_per_month": st.session_state.get("vc_orders", 45),
            "pairs_per_year": st.session_state.get("vc_pairs", 540),
            "factory": st.session_state.get("vc_factory", 55),
            "inbound": st.session_state.get("vc_inbound", 18),
            "packaging": st.session_state.get("vc_pack", 8),
            "fulfilment": st.session_state.get("vc_fulfil", 25),
            "cac": st.session_state.get("vc_cac", 45),
            "payment_fee_pct": st.session_state.get("vc_payment", 2.5),
            "returns_pct": st.session_state.get("vc_returns", 8),
            "allocation_horizon_months": st.session_state.get("vc_horizon", 12),
            "supplier_mode": st.session_state.get("vc_supplier_mode", "UAE Ready Stock"),
            "supplier_quote": st.session_state.get("vc_supplier_quote", 0.0),
            "supplier_extra_cost": st.session_state.get("vc_supplier_extra", 0.0),
            "target_margin": st.session_state.get("vc_target_margin", 15.0),
        },
        "nodes": st.session_state.get("vc_scenario_data", {}),
    }
    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=str)

def _money(v):
    return f"AED {float(v):,.0f}"

def _node_costs(df: pd.DataFrame, monthly_orders: float, monthly_revenue: float):
    totals = {"one_off": 0.0, "monthly": 0.0, "per_order": 0.0, "percent": 0.0}
    if df is None or df.empty:
        return totals
    for _, row in df.iterrows():
        fee = max(0.0, float(row.get("Fee (AED)", 0) or 0))
        units = max(0.0, float(row.get("Units / month", 0) or 0))
        months = max(0.0, float(row.get("Months", 0) or 0))
        qty = max(0.0, float(row.get("Quantity", 1) or 0))
        model = row.get("Pricing model", "One-off")
        if model == "One-off":
            totals["one_off"] += fee * qty
        elif model == "Monthly":
            totals["monthly"] += fee * max(1.0, months)
        elif model == "Per order":
            totals["per_order"] += fee * units * max(1.0, months)
        elif model == "% revenue":
            totals["percent"] += fee / 100.0 * monthly_revenue * max(1.0, months)
    return totals

def render_independent_value_chain_dashboard():
    _load_state()
    st.title("🧩 Eyewear Value Chain Decision Simulator")
    st.caption("Business build sequence, theoretical cost baseline and actual-versus-forecast control · UAE launch")

    # Global business financial snapshot: all value-chain nodes, not only digital and marketing.
    _top_store = st.session_state.get("vc_scenario_data", {})
    _top_price = float(st.session_state.get("vc_price", 249))
    _top_vat = float(st.session_state.get("vc_vat", 5))
    _top_pairs_year = float(st.session_state.get("vc_pairs", 540))
    _top_orders_month = float(st.session_state.get("vc_orders", 45))
    _top_factory = float(st.session_state.get("vc_factory", 55))
    _top_inbound = float(st.session_state.get("vc_inbound", 18))
    _top_pack = float(st.session_state.get("vc_pack", 8))
    _top_delivery = float(st.session_state.get("vc_fulfil", 17))
    _top_returns = float(st.session_state.get("vc_returns", 8))
    _top_horizon = float(st.session_state.get("vc_horizon", 12))
    _top_pairs = max(1.0, _top_pairs_year * _top_horizon / 12)
    _top_net_price = _top_price / (1 + _top_vat / 100) if _top_vat else _top_price
    _top_net_revenue = _top_net_price * _top_pairs * (1 - _top_returns / 100)
    _top_gross_sales = _top_price * _top_pairs
    _top_orders_year = _top_orders_month * 12
    _top_pairs_per_order = _top_pairs_year / max(1.0, _top_orders_year)
    _top_base_cost_per_pair = _top_factory + _top_inbound + _top_pack + _top_delivery / max(1.0, _top_pairs_per_order)
    _top_product_and_selling_cost = _top_base_cost_per_pair * _top_pairs
    _top_monthly_revenue = (_top_net_price * _top_pairs_year / 12)
    _top_oneoff = 0.0
    _top_recurring = 0.0
    _top_chain_variable = 0.0

    for _top_stage, _top_nodes in STAGES.items():
        for _top_node, _ in _top_nodes:
            _top_rows = _top_store.get(_top_node)
            _top_frame = pd.DataFrame(_top_rows) if _top_rows else _default_rows(_top_node)
            _top_cost_frame = _top_frame.copy()
            if not _top_cost_frame.empty and "Actual fee (AED)" in _top_cost_frame.columns:
                _top_forecast = pd.to_numeric(_top_cost_frame["Fee (AED)"], errors="coerce").fillna(0)
                _top_actual = pd.to_numeric(_top_cost_frame["Actual fee (AED)"], errors="coerce").fillna(0)
                _top_cost_frame["Fee (AED)"] = _top_actual.where(_top_actual > 0, _top_forecast)
            if _top_node == "E-commerce & digital experience" and not _top_cost_frame.empty:
                _top_monthly_rows = _top_cost_frame["Pricing model"] == "Monthly"
                _top_cost_frame.loc[_top_monthly_rows, "Months"] = _top_horizon
                if "Service / cost item" in _top_cost_frame.columns:
                    _top_fixed_psp = _top_cost_frame["Service / cost item"] == "Payment processing fixed fee"
                    _top_cost_frame.loc[_top_fixed_psp, "Units / month"] = _top_orders_month
            if _top_node == "Order fulfilment & delivery" and not _top_cost_frame.empty and "Service / cost item" in _top_cost_frame.columns:
                _top_return_rows = _top_cost_frame["Service / cost item"] == "Returns handling"
                _top_cost_frame.loc[_top_return_rows, "Units / month"] = _top_orders_month * _top_returns / 100
                _top_cost_frame.loc[_top_return_rows, "Months"] = _top_horizon
            _top_cost = _node_costs(_top_cost_frame, _top_orders_month, _top_monthly_revenue)
            _top_oneoff += _top_cost["one_off"]
            _top_recurring += _top_cost["monthly"]
            _top_chain_variable += _top_cost["per_order"] + _top_cost["percent"]

    _top_fixed_costs = _top_oneoff + _top_recurring
    _top_variable_costs = _top_product_and_selling_cost + _top_chain_variable
    _top_total_costs = _top_fixed_costs + _top_variable_costs
    _top_operating_result = _top_net_revenue - _top_total_costs
    _top_operating_margin = (_top_operating_result / _top_net_revenue * 100) if _top_net_revenue else 0.0
    _top_monthly_fixed_run_rate = _top_recurring / max(1.0, _top_horizon)
    _top_variable_cost_per_pair = _top_variable_costs / max(1.0, _top_pairs)
    _top_unit_contribution = _top_net_price * (1 - _top_returns / 100) - _top_variable_cost_per_pair
    _top_break_even_pairs = (_top_fixed_costs / _top_unit_contribution) if _top_unit_contribution > 0 else np.inf

    st.markdown("### Global business financial dashboard")
    st.caption(
        f"Full-business projection · {_top_horizon:.0f}-month horizon · all 16 value-chain nodes · "
        "AED · includes product, logistics, fulfilment, digital, marketing, administration and finance"
    )
    _top_cards = [
        ("Gross sales", _money(_top_gross_sales), "Incl. VAT · before refunds", "#DCEBFF", "#2864A5"),
        ("Net revenue", _money(_top_net_revenue), "Excl. VAT · after refund allowance", "#DDF5EA", "#18794E"),
        ("Fixed costs", _money(_top_fixed_costs), "One-off + recurring over horizon", "#F0E7FF", "#7042A6"),
        ("Variable costs", _money(_top_variable_costs), "Product + selling + variable chain", "#FFF0D9", "#A45B08"),
        ("Total costs", _money(_top_total_costs), "Fixed + variable costs", "#FFE4E6", "#B42336"),
        ("Projected P&L", _money(_top_operating_result), "Net revenue − all costs, incl. setup", "#DDF5EA" if _top_operating_result >= 0 else "#FFE4E6", "#18794E" if _top_operating_result >= 0 else "#B42336"),
        ("P&L margin", f"{_top_operating_margin:.1f}%", "Projected result / net revenue", "#E5ECFF", "#4056A1"),
        ("Monthly fixed run rate", _money(_top_monthly_fixed_run_rate), "Recurring fixed costs / month", "#E4F4F7", "#176B78"),
        ("Variable cost / pair", _money(_top_variable_cost_per_pair), "Product + variable operations", "#FFF4D6", "#8A6410"),
        ("Break-even volume", f"{_top_break_even_pairs:,.0f} pairs" if np.isfinite(_top_break_even_pairs) else "Not reached", "Pairs needed to cover fixed costs", "#F1E8F7", "#74458B"),
    ]
    for _top_row_start in (0, 5):
        _top_columns = st.columns(5, gap="small")
        for _top_col, (_top_title, _top_value, _top_note, _top_bg, _top_accent) in zip(_top_columns, _top_cards[_top_row_start:_top_row_start + 5]):
            with _top_col:
                st.markdown(
                    f"""<div style="background:{_top_bg};border-left:4px solid {_top_accent};border-radius:10px;padding:12px 12px 10px;min-height:108px;">
                    <div style="font-size:0.72rem;font-weight:650;color:#526174;line-height:1.2;min-height:28px;">{_top_title}</div>
                    <div style="font-size:1.12rem;font-weight:750;color:#182230;line-height:1.25;margin:3px 0 5px;overflow-wrap:anywhere;">{_top_value}</div>
                    <div style="font-size:0.65rem;color:#596579;line-height:1.25;">{_top_note}</div>
                    </div>""",
                    unsafe_allow_html=True,
                )
    st.caption("Forecast values are used until an Actual fee is entered; Actual values then feed the global cost projection without overwriting Forecast. Baseline figures remain illustrative until replaced by confirmed quotations.")
    st.info("Enter real quotations and measured costs as they arrive. Default rows are examples only. Keep quote status accurate: an indicative proposal is not a confirmed commitment.")

    left_panel, right_panel = st.columns([2.15, 1.25], gap="large")

    with left_panel:
        with st.expander("Scenario assumptions — shared by all value-chain stages", expanded=True):
            a, b, c, d = st.columns(4)
            price = a.number_input("Average selling price incl. VAT (AED / pair)", 30.0, 2000.0, 249.0, 1.0, key="vc_price")
            vat = b.number_input("UAE VAT rate (%)", 0.0, 20.0, 5.0, 0.5, key="vc_vat")
            orders = c.number_input("Expected orders / month", 1, 100000, 45, 1, key="vc_orders")
            pairs = d.number_input("Expected sellable pairs / year", 1, 1000000, 540, 10, key="vc_pairs")
            e, f, g, h = st.columns(4)
            factory = e.number_input("Factory cost / pair (AED)", 0.0, 2000.0, 55.0, 1.0, key="vc_factory")
            inbound = f.number_input("Inbound landed cost excl. factory / pair (AED)", 0.0, 2000.0, 18.0, 1.0, key="vc_inbound")
            pack = g.number_input("Packaging materials / pair (AED)", 0.0, 500.0, 8.0, 1.0, key="vc_pack")
            fulfil = h.number_input("Last-mile delivery cost / order (AED)", 0.0, 1000.0, 17.0, 1.0, key="vc_fulfil")
            i, j, k, l = st.columns(4)
            cac = i.number_input("Target CAC / new customer (AED · KPI only)", 0.0, 2000.0, 45.0, 1.0, key="vc_cac")
            returns = j.number_input("Returned / refunded orders (%)", 0.0, 100.0, 8.0, 0.5, key="vc_returns")
            horizon = k.number_input("Cost allocation horizon (months)", 1, 60, 12, 1, key="vc_horizon")
            l.caption("The allowance estimates orders refunded/returned and the related revenue leakage. Return handling is costed separately in Fulfilment; payment processing is in E-commerce; CAC is KPI-only.")

        net_price = price / (1 + vat / 100) if vat else price
        annual_orders = float(orders) * 12
        annual_pairs = float(pairs)
        annual_revenue = net_price * annual_pairs
        orders_per_pair = annual_orders / max(1.0, annual_pairs)
        pairs_per_order = annual_pairs / max(1.0, annual_orders)
        base_variable = factory + inbound + pack + fulfil * orders_per_pair
        st.caption(
            f"Volume consistency: {annual_orders:,.0f} orders/year · {annual_pairs:,.0f} sellable pairs/year · "
            f"{pairs_per_order:.2f} pairs/order (derived). One order is not assumed to equal one pair."
        )

        # Reserve the first screen position for the cockpit; populate it after editors are processed.
        cockpit_placeholder = st.container()

        # Eight numbered business phases follow the recommended build sequence from legal setup to expansion.
        stage_names = list(STAGES.keys())
        phase_labels = [
            f"PHASE {index:02d}  ·  {stage.split('. ', 1)[1]}"
            for index, stage in enumerate(stage_names, start=1)
        ]
        selected_phase_label = st.selectbox(
            "BUSINESS PHASE NAVIGATION",
            phase_labels,
            index=0,
            key="vc_phase_navigation",
            help="Choose any numbered phase directly. The dropdown replaces the long horizontal tab strip so the first and last phases remain easy to reach."
        )
        selected_stage = stage_names[phase_labels.index(selected_phase_label)]
        all_costs = {}
        content_summary = None

        for stage_index, (stage, nodes) in enumerate(STAGES.items()):
            if stage == selected_stage:
                st.subheader(f"PHASE {stage_index + 1:02d}  ·  {stage.split('. ', 1)[1]}")
                st.caption("Select an activity, review its simplified baseline, then enter forecast and actual figures. Each cost is recorded once in its dedicated phase.")
                node_names = [x[0] for x in nodes]
                selected = st.selectbox("Value-chain node", node_names, key=f"vc_node_select_{stage_index}")
                description = NODE_DESCRIPTIONS[selected]
                st.markdown(f"**Purpose:** {description}")
                st.caption("For each partner proposal, complete the quotation form below. You can add multiple service lines for the same value-chain node.")

                store = st.session_state["vc_scenario_data"]
                if selected not in store:
                    store[selected] = _default_rows(selected).to_dict("records")
                df = pd.DataFrame(store[selected])
                required_cols = list(_default_rows(selected).columns)
                for col in required_cols:
                    if col not in df.columns:
                        if col == "Actual fee (AED)":
                            df[col] = 0.0
                        elif col == "Actual provider":
                            df[col] = ""
                        else:
                            df[col] = _default_rows(selected)[col]
                df = df[required_cols]

                if selected in node_names:
                    st.markdown("### Business activity baseline")
                    st.caption("One simplified theoretical baseline per activity. Actual fields are prefilled at 20% of Forecast as provisional planning assumptions (not paid invoices or confirmed quotes). Replace them with real figures when available. No provider comparison or duplicate cost entry.")

                    forecast_rows = []
                    actual_rows = []
                    for idx, row in df.iterrows():
                        with st.container(border=True):
                            st.markdown(f"**{row['Service / cost item']}**")
                            st.caption(f"Typical provider: {row['Provider']} · {row['Deliverable / scope']}")
                            forecast_col, actual_col = st.columns(2)
                            with forecast_col:
                                forecast_fee = st.number_input(
                                    "Forecast fee / rate (AED or %)",
                                    min_value=0.0, step=50.0,
                                    value=float(df.loc[idx, "Fee (AED)"]),
                                    key=f"vc_forecast_fee_{selected}_{idx}")
                            with actual_col:
                                actual_fee = st.number_input(
                                    "Actual / provisional fee / rate (0 = not entered)",
                                    min_value=0.0, step=50.0,
                                    value=float(df.loc[idx, "Actual fee (AED)"]),
                                    key=f"vc_actual_fee_{selected}_{idx}")
                            quantity_col, units_col, months_col = st.columns(3)
                            with quantity_col:
                                quantity_value = st.number_input(
                                    "Quantity", min_value=0.0, step=1.0,
                                    value=float(df.loc[idx, "Quantity"]),
                                    key=f"vc_quantity_{selected}_{idx}")
                            with units_col:
                                units_value = st.number_input(
                                    "Units / month", min_value=0.0, step=1.0,
                                    value=float(df.loc[idx, "Units / month"]),
                                    key=f"vc_units_{selected}_{idx}")
                            with months_col:
                                months_value = st.number_input(
                                    "Duration (months)", min_value=0.0, step=1.0,
                                    value=float(df.loc[idx, "Months"]),
                                    key=f"vc_months_{selected}_{idx}")
                            actual_provider = st.text_input(
                                "Actual provider (optional)",
                                value=str(df.loc[idx, "Actual provider"] or ""),
                                key=f"vc_actual_provider_{selected}_{idx}")
                            status_options = ["Forecast only", "To validate", "Requested", "Indicative quote",
                                              "Formal quote received", "Negotiating", "Confirmed", "Paid"]
                            current_status = str(df.loc[idx, "Quote status"])
                            status_index = status_options.index(current_status) if current_status in status_options else 0
                            status = st.selectbox(
                                "Progress status", status_options, index=status_index,
                                key=f"vc_status_{selected}_{idx}")
                            df.loc[idx, "Fee (AED)"] = forecast_fee
                            df.loc[idx, "Actual fee (AED)"] = actual_fee
                            df.loc[idx, "Quantity"] = quantity_value
                            df.loc[idx, "Units / month"] = units_value
                            df.loc[idx, "Months"] = months_value
                            df.loc[idx, "Actual provider"] = actual_provider
                            df.loc[idx, "Quote status"] = status

                            forecast_line = df.loc[[idx]].copy()
                            actual_line = forecast_line.copy()
                            actual_line["Fee (AED)"] = actual_fee if actual_fee > 0 else forecast_fee
                            forecast_cost = _node_costs(forecast_line, orders, annual_revenue / 12)
                            actual_cost = _node_costs(actual_line, orders, annual_revenue / 12)
                            forecast_total_line = sum(forecast_cost.values())
                            actual_total_line = sum(actual_cost.values())
                            st.caption(
                                f"Forecast: {_money(forecast_total_line)} · Current estimate: {_money(actual_total_line)} · "
                                f"Variance: {_money(actual_total_line - forecast_total_line)}"
                            )
                            forecast_rows.append(forecast_cost)
                            actual_rows.append(actual_cost)

                    store[selected] = df.to_dict("records")
                    st.session_state["vc_scenario_data"] = store
                    forecast_costs = {key: sum(item[key] for item in forecast_rows) for key in ["one_off", "monthly", "per_order", "percent"]}
                    costs = {key: sum(item[key] for item in actual_rows) for key in ["one_off", "monthly", "per_order", "percent"]}
                    all_costs[selected] = costs

                    forecast_total = sum(forecast_costs.values())
                    current_total = sum(costs.values())
                    variance_total = current_total - forecast_total
                    st.markdown("#### A. Initial investment")
                    st.metric("Forecast one-off", _money(forecast_costs["one_off"]),
                              delta=_money(costs["one_off"] - forecast_costs["one_off"]), delta_color="inverse")
                    st.markdown("#### B. Monthly operation")
                    st.metric("Forecast monthly cost", _money(forecast_costs["monthly"] / max(1, horizon)),
                              delta=_money((costs["monthly"] - forecast_costs["monthly"]) / max(1, horizon)),
                              delta_color="inverse")
                    st.markdown("#### C. Variable costs")
                    forecast_variable = forecast_costs["per_order"] + forecast_costs["percent"]
                    current_variable = costs["per_order"] + costs["percent"]
                    st.metric("Forecast variable / revenue-linked", _money(forecast_variable),
                              delta=_money(current_variable - forecast_variable), delta_color="inverse")
                    st.markdown("#### D. Cost projection")
                    p1, p2 = st.columns(2)
                    p1.metric("Forecast total over horizon", _money(forecast_total))
                    p2.metric("Current total over horizon", _money(current_total),
                              delta=_money(variance_total), delta_color="inverse")
                    st.caption("Formula: one-off fee × quantity; monthly fee × duration; per-order fee × monthly units × duration; percentage fee × projected monthly revenue × duration. PSP fixed fees follow expected monthly orders; returns handling follows the refund/return allowance. Actual fees replace forecasts only when entered.")

                if selected == "Content & social media":
                    st.markdown("#### Publishing frequency & content mix")
                    st.caption("Enter the number of pieces to publish each week. Production costs are captured in the service register above; use this plan to specify the actual content commitment.")
                    plan_key = "content_plan"
                    plan_default = pd.DataFrame([
                        ["Instagram", "Reels / short videos", 2, "Awareness / product demonstration"],
                        ["Instagram", "Stories", 5, "Engagement / offers / behind the scenes"],
                        ["Instagram", "Static posts", 2, "Product / brand storytelling"],
                        ["Instagram", "Carousels", 1, "Education / product details"],
                        ["TikTok", "Short videos", 2, "Reach / discovery"],
                        ["Website", "Product / lifestyle photography sets", 0.25, "Product pages / campaigns"],
                    ], columns=["Channel", "Format", "Pieces / week", "Purpose"])
                    if plan_key not in store:
                        store[plan_key] = plan_default.to_dict("records")
                    plan = pd.DataFrame(store[plan_key])
                    edited_plan = st.data_editor(plan, key="vc_content_plan_editor", use_container_width=True,
                        hide_index=True, num_rows="dynamic",
                        column_config={"Pieces / week": st.column_config.NumberColumn(min_value=0.0, step=0.5)})
                    store[plan_key] = edited_plan.to_dict("records")
                    st.session_state["vc_scenario_data"] = store
                    content_summary = edited_plan.copy()
                    content_summary["Pieces / month"] = content_summary["Pieces / week"] * 4.33
                    st.dataframe(content_summary, use_container_width=True, hide_index=True)

    with right_panel:
        st.markdown("### Value chain cost & profitability cockpit")
        # Roll-up uses the currently entered values across all business nodes, including nodes not opened in this run.
        store = st.session_state["vc_scenario_data"]
        horizon_months = float(horizon)
        node_totals = {}
        for stage, nodes in STAGES.items():
            for node, _ in nodes:
                if node not in store:
                    store[node] = _default_rows(node).to_dict("records")
                node_frame = pd.DataFrame(store[node])
                # Keep the user's forecast fee intact in persistent scenario data.
                # Apply actual fees only to a calculation copy used by the cockpit.
                cost_frame = node_frame.copy()
                if not cost_frame.empty and "Actual fee (AED)" in cost_frame.columns:
                    forecast_fee = pd.to_numeric(cost_frame["Fee (AED)"], errors="coerce").fillna(0)
                    actual_fee = pd.to_numeric(cost_frame["Actual fee (AED)"], errors="coerce").fillna(0)
                    cost_frame["Fee (AED)"] = actual_fee.where(actual_fee > 0, forecast_fee)
                if node == "E-commerce & digital experience" and not node_frame.empty:
                    monthly_rows = node_frame["Pricing model"] == "Monthly"
                    node_frame.loc[monthly_rows, "Months"] = horizon_months
                    cost_frame.loc[monthly_rows, "Months"] = horizon_months
                    if "Service / cost item" in node_frame.columns:
                        fixed_psp = node_frame["Service / cost item"] == "Payment processing fixed fee"
                        node_frame.loc[fixed_psp, "Units / month"] = float(orders)
                        cost_frame.loc[fixed_psp, "Units / month"] = float(orders)
                    store[node] = node_frame.to_dict("records")
                if node == "Order fulfilment & delivery" and not node_frame.empty and "Service / cost item" in node_frame.columns:
                    returned_orders = float(orders) * returns / 100
                    return_rows = node_frame["Service / cost item"] == "Returns handling"
                    node_frame.loc[return_rows, "Units / month"] = returned_orders
                    node_frame.loc[return_rows, "Months"] = horizon_months
                    cost_frame.loc[return_rows, "Units / month"] = returned_orders
                    cost_frame.loc[return_rows, "Months"] = horizon_months
                    store[node] = node_frame.to_dict("records")
                node_totals[node] = _node_costs(cost_frame, orders, annual_revenue / 12)

        total_oneoff = sum(v["one_off"] for v in node_totals.values())
        total_monthly = sum(v["monthly"] for v in node_totals.values())
        total_per_order = sum(v["per_order"] for v in node_totals.values())
        total_percent = sum(v["percent"] for v in node_totals.values())
        horizon_variable = total_per_order + total_percent
        total_chain_horizon = total_oneoff + total_monthly + horizon_variable
        horizon_pairs = max(1.0, annual_pairs * horizon_months / 12)
        chain_cost_per_pair = total_chain_horizon / horizon_pairs
        base_cost_per_pair = base_variable
        fully_loaded_cost = base_cost_per_pair + chain_cost_per_pair
        effective_net_revenue = net_price * (1 - returns / 100)
        contribution = effective_net_revenue - fully_loaded_cost
        contribution_margin = contribution / effective_net_revenue * 100 if effective_net_revenue else 0
        chain_share = chain_cost_per_pair / net_price * 100 if net_price else 0
        estimated_revenue = effective_net_revenue * horizon_pairs
        total_cost = fully_loaded_cost * horizon_pairs
        variable_chain_per_pair = horizon_variable / horizon_pairs
        fixed_chain_cost = total_oneoff + total_monthly
        break_even_unit_contribution = effective_net_revenue - base_cost_per_pair - variable_chain_per_pair
        break_even = fixed_chain_cost / break_even_unit_contribution if break_even_unit_contribution > 0 else np.inf

        st.markdown("#### Supplier Cost Viability Calculator")
        st.caption("Compare D Marjan's UAE ready-stock route with custom GLORA production. The calculator estimates the maximum supplier price per sellable pair while preserving your target operating margin.")
        supplier_modes = ["UAE Ready Stock", "Custom GLORA Production"]
        saved_supplier_mode = st.session_state.get("vc_supplier_mode", "UAE Ready Stock")
        supplier_mode = st.selectbox(
            "Sourcing route",
            supplier_modes,
            index=supplier_modes.index(saved_supplier_mode) if saved_supplier_mode in supplier_modes else 0,
            key="vc_supplier_mode",
        )
        mode_note = (
            "Existing catalogue model already held in Dubai: no international inbound freight to add and supplier indicates same-day order readiness, subject to live stock and cut-off confirmation. Product is not branded with GLORA and does not include GLORA-branded packaging."
            if supplier_mode == "UAE Ready Stock"
            else "Custom GLORA product: use a supplier quote that includes the finished eyewear, agreed logo/customization, branded case and packaging, quality control, and delivery/import to the UAE wherever possible."
        )
        st.info(mode_note)
        supplier_col1, supplier_col2 = st.columns(2)
        with supplier_col1:
            supplier_quote = st.number_input(
                "Supplier quote / pair (AED, excluding extra costs below)",
                min_value=0.0, max_value=3000.0, step=5.0,
                value=float(st.session_state.get("vc_supplier_quote", 0.0)),
                key="vc_supplier_quote",
            )
        with supplier_col2:
            supplier_extra_label = (
                "GLORA packaging / local handling outside quote (AED / pair)"
                if supplier_mode == "UAE Ready Stock"
                else "Costs excluded from custom delivered quote (AED / pair)"
            )
            supplier_extra = st.number_input(
                supplier_extra_label,
                min_value=0.0, max_value=1000.0, step=1.0,
                value=float(st.session_state.get("vc_supplier_extra", 0.0)),
                key="vc_supplier_extra",
                help="Ready stock: include branded packaging, logo application if any, and local handling not included by D Marjan. Custom: include any freight, import, packaging or QC costs excluded from the quote.",
            )
        target_margin = st.number_input(
            "Target operating margin after all modeled costs (%)",
            min_value=0.0, max_value=60.0, value=float(st.session_state.get("vc_target_margin", 15.0)),
            step=1.0, key="vc_target_margin",
        )
        fixed_allocation_per_pair = fixed_chain_cost / max(1.0, horizon_pairs)
        variable_chain_cost_per_pair = horizon_variable / max(1.0, horizon_pairs)
        delivery_cost_per_pair = fulfil / max(1.0, pairs_per_order)
        cac_cost_per_pair = cac / max(1.0, pairs_per_order)
        supplier_cost_ceiling = (
            effective_net_revenue * (1 - target_margin / 100)
            - fixed_allocation_per_pair
            - variable_chain_cost_per_pair
            - delivery_cost_per_pair
            - cac_cost_per_pair
            - supplier_extra
        )
        supplier_quote_result = (
            effective_net_revenue
            - supplier_quote
            - supplier_extra
            - fixed_allocation_per_pair
            - variable_chain_cost_per_pair
            - delivery_cost_per_pair
            - cac_cost_per_pair
        )
        supplier_quote_margin = (
            supplier_quote_result / effective_net_revenue * 100
            if effective_net_revenue > 0 else 0.0
        )
        ceiling_col1, ceiling_col2 = st.columns(2)
        ceiling_col1.metric(
            "Maximum supplier quote / pair",
            _money(max(0.0, supplier_cost_ceiling)),
            help="Maximum supplier price before the separately entered extra cost, at the selected selling price, sales volume, CAC and target margin."
        )
        ceiling_col2.metric(
            "Estimated margin at entered quote",
            f"{supplier_quote_margin:.1f}%" if supplier_quote > 0 else "Enter a quote",
            delta=f"{supplier_quote_margin - target_margin:.1f} pts vs target" if supplier_quote > 0 else None,
            delta_color="normal",
        )
        if supplier_cost_ceiling < 0:
            st.error("The current price, sales volume and operating assumptions do not support the selected target margin even before paying the supplier. Revisit retail price, volume, CAC or fixed costs.")
        elif supplier_quote > 0 and supplier_quote > supplier_cost_ceiling:
            st.warning("The entered supplier quote exceeds the maximum viable price under this scenario. Negotiate, adjust the product/price, or validate a higher sales volume before committing.")
        elif supplier_quote > 0:
            st.success("The entered supplier quote is within the modeled ceiling. This is a scenario result, not a supplier or market validation.")
        st.caption(
            f"Per-pair calculation: net selling revenue after VAT/refund allowance ({_money(effective_net_revenue)}) less fixed-cost allocation ({_money(fixed_allocation_per_pair)}), other variable value-chain costs ({_money(variable_chain_cost_per_pair)}), last-mile delivery ({_money(delivery_cost_per_pair)}), CAC allocation ({_money(cac_cost_per_pair)}), extra sourcing costs ({_money(supplier_extra)}) and target margin ({target_margin:.1f}%). "
            "For UAE ready stock, do not add international inbound freight; add GLORA packaging or local handling only if needed. For custom production, ask D Marjan for a complete delivered-to-UAE quote."
        )

        st.divider()
        st.header("Value chain cost & profitability cockpit")
        st.caption("Roll-up of all 16 nodes. CAC is shown as a target KPI only; acquisition spend, payment processing, pick-pack and delivery are each counted once in their designated cost locations.")
        c1, c2 = st.columns(2)
        c1.metric("Value chain cost / pair", _money(chain_cost_per_pair))
        c2.metric("Fully loaded cost / pair", _money(fully_loaded_cost))
        c3, c4 = st.columns(2)
        c3.metric("Contribution / pair after value chain", _money(contribution), delta=f"{contribution_margin:.1f}% margin")
        c4.metric("Value chain share of net selling price", f"{chain_share:.1f}%")
        c5, c6 = st.columns(2)
        c5.metric("One-off partner commitments", _money(total_oneoff))
        c6.metric("Recurring fees over horizon", _money(total_monthly))
        c7, c8 = st.columns(2)
        c7.metric("Variable / revenue-linked fees", _money(horizon_variable))
        c8.metric("Estimated revenue over horizon", _money(estimated_revenue))
        c9, c10 = st.columns(2)
        c9.metric("Break-even pairs (incl. fixed value-chain costs)", f"{break_even:,.0f}" if np.isfinite(break_even) else "Not reached")
        c10.metric("Expected pairs over horizon", f"{horizon_pairs:,.0f}")
        c11, c12 = st.columns(2)
        c11.metric("Base product + selling cost / pair", _money(base_cost_per_pair))
        c12.metric("Net selling price after VAT", _money(net_price))
        if contribution <= 0:
            st.error("At the current assumptions, the model does not generate positive contribution per pair. Rework pricing, scope, volume or partner costs before committing.")
        elif contribution_margin < 25:
            st.warning("Contribution is positive but below the 25% planning guardrail. Test a lower-cost scope, higher price or stronger volume.")
        else:
            st.success("The current scenario produces positive contribution above the 25% planning guardrail. Validate every quote and actual before approval.")

        st.markdown("#### Value-chain cost composition")
        cost_mix_df = pd.DataFrame({
            "Cost category": ["One-off partner commitments", "Recurring operating fees", "Variable / revenue-linked fees"],
            "Total cost (AED)": [total_oneoff, total_monthly, horizon_variable],
        })
        st.caption("How the estimated value-chain spend is distributed across the planning horizon.")
        _mix_fig = px.bar(cost_mix_df.sort_values("Total cost (AED)", ascending=True),
            x="Total cost (AED)", y="Cost category", orientation="h", text="Total cost (AED)",
            labels={"Total cost (AED)": "Total cost (AED)", "Cost category": ""})
        _mix_fig.update_traces(texttemplate="AED %{x:,.0f}", textposition="outside", cliponaxis=False)
        _mix_fig.update_layout(height=280, margin=dict(l=12, r=90, t=12, b=35), yaxis=dict(automargin=True))
        st.plotly_chart(_mix_fig, use_container_width=True)

        st.markdown("#### Cost per pair by value-chain node")
        breakdown = []
        for node, vals in node_totals.items():
            cost_horizon = vals["one_off"] + vals["monthly"] + vals["per_order"] + vals["percent"]
            breakdown.append({"Value-chain node": node, "Cost over horizon (AED)": cost_horizon,
                              "Cost / pair (AED)": cost_horizon / horizon_pairs})
        breakdown_df = pd.DataFrame(breakdown).sort_values("Cost over horizon (AED)", ascending=False)
        st.dataframe(breakdown_df.style.format({"Cost over horizon (AED)": "{:,.0f}", "Cost / pair (AED)": "{:,.2f}"}),
                     use_container_width=True, hide_index=True)
        st.markdown("#### Visual cost analysis")
        stage_rows = []
        for stage, nodes in STAGES.items():
            stage_cost = 0.0
            for node, _ in nodes:
                vals = node_totals[node]
                stage_cost += vals["one_off"] + vals["monthly"] + vals["per_order"] + vals["percent"]
            stage_rows.append({"Value-chain stage": stage.split(". ", 1)[-1],
                               "Cost over horizon (AED)": stage_cost})
        stage_chart_df = pd.DataFrame(stage_rows)
        node_chart_df = breakdown_df[["Value-chain node", "Cost over horizon (AED)", "Cost / pair (AED)"]]
        st.caption("Total partner and operating cost by major value-chain stage")
        _stage_fig = px.bar(stage_chart_df.sort_values("Cost over horizon (AED)", ascending=True),
            x="Cost over horizon (AED)", y="Value-chain stage", orientation="h",
            text="Cost over horizon (AED)", labels={"Value-chain stage": ""})
        _stage_fig.update_traces(texttemplate="AED %{x:,.0f}", textposition="outside", cliponaxis=False)
        _stage_fig.update_layout(height=max(300, len(stage_chart_df) * 48), margin=dict(l=12, r=90, t=12, b=35), yaxis=dict(automargin=True))
        st.plotly_chart(_stage_fig, use_container_width=True)

        st.caption("Cost per pair by value-chain node")
        _node_fig = px.bar(node_chart_df.sort_values("Cost / pair (AED)", ascending=True),
            x="Cost / pair (AED)", y="Value-chain node", orientation="h",
            text="Cost / pair (AED)", labels={"Value-chain node": ""})
        _node_fig.update_traces(texttemplate="AED %{x:,.2f}", textposition="outside", cliponaxis=False)
        _node_fig.update_layout(height=max(420, len(node_chart_df) * 42), margin=dict(l=12, r=90, t=12, b=35), yaxis=dict(automargin=True))
        st.plotly_chart(_node_fig, use_container_width=True)

        composition_df = pd.DataFrame({
            "Cost component": ["Factory", "Inbound", "Packaging", "Last-mile delivery", "Value-chain partners (incl. PSP fees)"],
            "Cost / pair (AED)": [factory, inbound, pack, fulfil * orders_per_pair, chain_cost_per_pair],
        })
        st.caption("Fully loaded cost composition per sellable pair")
        _composition_fig = px.bar(composition_df.sort_values("Cost / pair (AED)", ascending=True),
            x="Cost / pair (AED)", y="Cost component", orientation="h",
            text="Cost / pair (AED)", labels={"Cost component": ""})
        _composition_fig.update_traces(texttemplate="AED %{x:,.2f}", textposition="outside", cliponaxis=False)
        _composition_fig.update_layout(height=340, margin=dict(l=12, r=90, t=12, b=35), yaxis=dict(automargin=True))
        st.plotly_chart(_composition_fig, use_container_width=True)
        st.markdown("#### Price sensitivity")
        sensitivity = []
        for candidate_price in [price * 0.85, price * 0.9, price, price * 1.05, price * 1.1, price * 1.15]:
            net = candidate_price / (1 + vat / 100) if vat else candidate_price
            contribution_scenario = net * (1 - returns / 100) - fully_loaded_cost
            sensitivity.append({"Retail price incl. VAT (AED)": candidate_price,
                                "Contribution / pair (AED)": contribution_scenario,
                                "Contribution margin (%)": contribution_scenario / net * 100 if net else 0})
        sensitivity_df = pd.DataFrame(sensitivity)
        st.dataframe(sensitivity_df.style.format({"Retail price incl. VAT (AED)": "{:,.0f}",
            "Contribution / pair (AED)": "{:,.2f}", "Contribution margin (%)": "{:.1f}%"}),
            use_container_width=True, hide_index=True)
        st.caption("Contribution per pair at each tested retail price")
        _sensitivity_plot = sensitivity_df.copy()
        _sensitivity_plot["Retail price"] = _sensitivity_plot["Retail price incl. VAT (AED)"].map(lambda value: f"AED {value:,.0f}")
        _sensitivity_fig = px.bar(_sensitivity_plot,
            x="Contribution / pair (AED)", y="Retail price", orientation="h",
            text="Contribution / pair (AED)", labels={"Retail price": ""})
        _sensitivity_fig.update_traces(texttemplate="AED %{x:,.2f}", textposition="outside", cliponaxis=False)
        _sensitivity_fig.add_vline(x=0, line_dash="dash", line_color="#777")
        _sensitivity_fig.update_layout(height=320, margin=dict(l=12, r=90, t=12, b=35), yaxis=dict(automargin=True))
        st.plotly_chart(_sensitivity_fig, use_container_width=True)

    with left_panel:
        with st.expander("Save, restore and transfer your scenario", expanded=False):
            col_a, col_b = st.columns(2)
            with col_a:
                if st.button("Save scenario to dashboard storage", use_container_width=True):
                    try:
                        _save_state()
                        st.success("Scenario saved to the app's local data folder.")
                    except Exception as exc:
                        st.error(f"Could not save scenario: {exc}")
            with col_b:
                export_payload = {"exported_at": datetime.now().isoformat(timespec="seconds"),
                    "assumptions": {"price": price, "vat": vat, "orders_per_month": orders,
                        "pairs_per_year": pairs, "factory": factory, "inbound": inbound, "packaging": pack,
                        "fulfilment": fulfil, "cac": cac,
                        "returns_pct": returns, "allocation_horizon_months": horizon,
                        "supplier_mode": st.session_state.get("vc_supplier_mode", "UAE Ready Stock"),
                        "supplier_quote": st.session_state.get("vc_supplier_quote", 0.0),
                        "supplier_extra_cost": st.session_state.get("vc_supplier_extra", 0.0),
                        "target_margin": st.session_state.get("vc_target_margin", 15.0)},
                    "nodes": store}
                st.download_button("Download scenario JSON", json.dumps(export_payload, indent=2, ensure_ascii=False),
                    file_name="eyewear_value_chain_scenario.json", mime="application/json", use_container_width=True)
            upload = st.file_uploader("Import scenario JSON", type=["json"], key="vc_scenario_upload")
            if upload is not None and st.button("Import uploaded scenario", key="vc_import_btn"):
                try:
                    payload = json.load(upload)
                    st.session_state["vc_scenario_data"] = payload.get("nodes", payload)
                    assumptions = payload.get("assumptions", {})
                    for key, value in [("price", "vc_price"), ("vat", "vc_vat"),
                        ("orders_per_month", "vc_orders"), ("pairs_per_year", "vc_pairs"),
                        ("factory", "vc_factory"), ("inbound", "vc_inbound"), ("packaging", "vc_pack"),
                        ("fulfilment", "vc_fulfil"), ("cac", "vc_cac"), ("payment_fee_pct", "vc_payment"),
                        ("returns_pct", "vc_returns"), ("allocation_horizon_months", "vc_horizon"),
                        ("supplier_mode", "vc_supplier_mode"), ("supplier_quote", "vc_supplier_quote"),
                        ("supplier_extra_cost", "vc_supplier_extra"), ("target_margin", "vc_target_margin")]:
                        if key in assumptions:
                            st.session_state[value] = assumptions[key]
                    _save_state()
                    st.success("Scenario imported. Refreshing the simulator.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Import failed: {exc}")

    st.caption("Important: local app storage may be reset by a hosting rebuild/reboot depending on the host. Download JSON backups regularly. Costs entered here are separate from the main simulator until you intentionally transfer the validated figures.")
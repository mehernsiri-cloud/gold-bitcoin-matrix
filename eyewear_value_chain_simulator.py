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
    "Supplier sourcing & contracting": "Compare sourcing support, factory prices, MOQs, terms and supplier-management fees.",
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
        ["Website and e-commerce store build", "Independent Shopify specialist / web development agency", "One-off website delivery: Shopify setup, responsive theme, navigation, homepage, collection and product templates, cart, checkout, core pages, mobile QA and handover. Excludes brand identity, custom software and product photography.", "One-off", 5500, 4500, 1, 1, 1, "Example"],
        ["Digital art direction and web asset pack", "Separate graphic / digital design studio", "One-off design service: translate the approved brand identity into website banners, collection graphics, icons, favicon, image templates and web-ready assets. Excludes core logo/brand strategy and social-media content production.", "One-off", 1800, 1400, 1, 1, 1, "Example"],
        ["Domain, DNS and business email setup", "Domain registrar / IT or email specialist", "One-off technical setup: domain purchase and ownership, DNS records, branded email configuration, sender authentication and account handover. Annual renewals are budgeted separately.", "One-off", 500, 400, 1, 1, 1, "Example"],
        ["Payment gateway onboarding and integration", "Payment service provider (PSP) / payment integration specialist", "One-off: merchant onboarding support, gateway connection to Shopify, test transactions, settlement configuration and checkout validation. PSP approval, KYC, transaction charges and bank fees are separate.", "One-off", 600, 400, 1, 1, 1, "Example"],
        ["Shipping carrier / aggregator integration", "UAE courier, shipping aggregator or logistics technology partner", "One-off: connect the selected carrier or aggregator, configure UAE zones and shipping rules, test label generation and tracking notifications. Actual pick-pack and delivery charges belong in Order fulfilment & delivery.", "One-off", 700, 500, 1, 1, 1, "Example"],
        ["Analytics and tracking implementation", "Independent analytics / tracking specialist", "One-off: configure GA4, consent-aware tracking, key e-commerce events, advertising pixels where relevant, dashboard basics and test purchase journey. Advertising campaign management is excluded.", "One-off", 900, 700, 1, 1, 1, "Example"],
        ["E-commerce platform subscription", "Shopify / e-commerce platform provider", "Monthly platform subscription for hosted store, checkout and core commerce functions. Confirm current plan, billing currency and monthly versus annual payment.", "Monthly", 150, 120, 1, 12, 1, "Example"],
        ["Essential website applications", "Independent app / software providers", "Monthly allowance for only the required reviews, email capture, SEO basics and integration apps. Remove overlapping functions and avoid installing apps before the need is validated.", "Monthly", 150, 100, 1, 12, 1, "Example"],
        ["Domain and business email renewals", "Domain registrar / business email provider", "Monthly equivalent of annual domain and mailbox renewals. Actual provider may bill annually; do not duplicate if included in another subscription.", "Monthly", 50, 40, 1, 12, 1, "Example"],
        ["Technical maintenance and support", "Separate Shopify maintenance freelancer", "Monthly technical checks, platform/app updates, minor fixes, broken-link checks and a limited support allowance. Major redesigns and new features are excluded.", "Monthly", 350, 250, 1, 12, 1, "Example"],
        ["Analytics reporting and optimisation", "Analytics specialist or founder-led", "Monthly review of traffic, product-page behaviour, checkout abandonment and conversion indicators, with a concise action list. Larger tracking changes and paid-media management excluded.", "Monthly", 300, 200, 1, 12, 1, "Example"],
        ["Payment processing percentage fee", "Payment service provider (PSP)", "Variable planning allowance only: percentage of online sales processed. Illustrative rate 2.9%; actual UAE PSP rate depends on provider, card mix, transaction volume and contract. Verify current proposal.", "% revenue", 2.9, 2.5, 1, 12, 1, "Example"],
        ["Payment processing fixed fee", "Payment service provider (PSP)", "Variable planning allowance: fixed fee per successful transaction, in addition to the percentage fee. Illustrative AED 1 per order; confirm actual PSP tariff.", "Per order", 1, 0.75, 45, 12, 1, "Example"],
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
    frame["Actual fee (AED)"] = 0.0
    frame["Actual provider"] = ""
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
                ("allocation_horizon_months", "vc_horizon")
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
        prior_baseline_names = {"Website and e-commerce store build", "Website-ready digital asset pack", "Domain, business email and DNS setup", "Payments, shipping, analytics and launch QA", "E-commerce platform subscription", "Essential website applications", "Domain and business email renewals", "Technical maintenance and support", "Analytics and conversion review"}
        saved_names = set(legacy_frame.get("Service / cost item", []))
        if (saved_names == legacy_names or saved_names == prior_baseline_names) and legacy_frame.get("Quote status", pd.Series(dtype=str)).astype(str).eq("Example").all():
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

    # Executive revenue-versus-marketing balance, shown before the quotation guidance.
    # Uses the current shared assumptions and saved/default service rows, and refreshes on rerun.
    _top_store = st.session_state.get("vc_scenario_data", {})
    _top_price = float(st.session_state.get("vc_price", 249))
    _top_vat = float(st.session_state.get("vc_vat", 5))
    _top_pairs = float(st.session_state.get("vc_pairs", 540))
    _top_orders = float(st.session_state.get("vc_orders", 45))
    _top_net_price = _top_price / (1 + _top_vat / 100) if _top_vat else _top_price
    _top_annual_net_revenue = _top_net_price * _top_pairs
    _top_monthly_revenue = _top_annual_net_revenue / 12
    _top_horizon = 12
    _top_monthly_operating = 0.0
    for _top_node in ["E-commerce & digital experience", "Content & social media", "Paid marketing & acquisition"]:
        _top_rows = _top_store.get(_top_node)
        _top_df = pd.DataFrame(_top_rows) if _top_rows else _default_rows(_top_node)
        _top_cost = _node_costs(_top_df, _top_orders, _top_monthly_revenue)
        _top_monthly_operating += _top_cost["monthly"] / max(1, float(_top_horizon))
        _top_monthly_operating += _top_cost["per_order"] / max(1, float(_top_horizon))
    _top_annual_marketing_cost = _top_monthly_operating * 12
    _top_monthly_balance = _top_monthly_revenue - _top_monthly_operating
    _top_annual_balance = _top_annual_net_revenue - _top_annual_marketing_cost

    st.markdown("### Revenue vs digital & marketing operating balance")
    st.caption("12-month view · excludes one-off setup, product costs, fulfilment, storage, finance, returns, affiliate commission and payment-processing fees.")
    _bal1, _bal2, _bal3, _bal4 = st.columns(4)
    _bal1.metric("Annual net revenue", _money(_top_annual_net_revenue))
    _bal2.metric("Monthly digital & marketing run rate", _money(_top_monthly_operating))
    _bal3.metric("Annual digital & marketing cost", _money(_top_annual_marketing_cost))
    _bal4.metric("Annual balance", _money(_top_annual_balance), delta=_money(_top_annual_balance), delta_color="normal" if _top_annual_balance >= 0 else "inverse")
    st.caption(f"Monthly balance: {_money(_top_monthly_balance)} · Formula: annual net revenue − (monthly digital & marketing run rate × 12).")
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
                st.caption("Select a value-chain node, enter the supplier proposal line by line, then review the calculated cost and business impact.")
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

                if selected == "E-commerce & digital experience":
                    st.markdown("### Digital brand presence")
                    st.caption("Complete online foundation: website, e-commerce, domain, business email, web assets, integrations and technical launch.")
                    oneoff_items = df[df["Pricing model"] == "One-off"].copy()
                    monthly_items = df[df["Pricing model"] == "Monthly"].copy()
                    variable_items = df[df["Pricing model"].isin(["Per order", "% revenue"])].copy()
                    oneoff_total = sum(float(row["Fee (AED)"]) * float(row["Quantity"]) for _, row in oneoff_items.iterrows())
                    monthly_total = sum(float(row["Fee (AED)"]) * int(horizon) for _, row in monthly_items.iterrows())
                    monthly_run_rate = monthly_total / max(1, int(horizon))

                    st.markdown("#### A. Initial creation")
                    st.metric("Setup investment", _money(oneoff_total))
                    with st.expander("Edit setup services & budgets", expanded=False):
                        st.caption("Illustrative one-off AED estimates. Adjust each service price and target below.")
                        for idx, row in oneoff_items.iterrows():
                            with st.container(border=True):
                                st.markdown(f"**{row['Service / cost item']}**")
                                st.caption(f"{row['Provider']} · {row['Deliverable / scope']}")
                                price_col, target_col = st.columns(2)
                                with price_col:
                                    fee_value = st.number_input(
                                        "Price (AED)", min_value=0.0, step=100.0,
                                        value=float(df.loc[idx, "Fee (AED)"]),
                                        key=f"vc_digital_oneoff_fee_{idx}")
                                with target_col:
                                    target_value = st.number_input(
                                        "Target fee (AED)", min_value=0.0, step=100.0,
                                        value=float(df.loc[idx, "Target fee (AED)"]),
                                        key=f"vc_digital_oneoff_target_{idx}")
                                df.loc[idx, "Fee (AED)"] = fee_value
                                df.loc[idx, "Target fee (AED)"] = target_value
                        oneoff_total = sum(float(df.loc[idx, "Fee (AED)"]) * float(df.loc[idx, "Quantity"]) for idx in oneoff_items.index)

                    st.markdown("#### B. Monthly operation")
                    st.metric("Digital platform run rate", _money(monthly_run_rate))
                    st.caption("This figure covers only the website platform, apps, domain/email, maintenance and analytics. Social media management, content production and paid marketing are shown below and included in the full operating run rate.")
                    with st.expander("Edit monthly services & budgets", expanded=False):
                        st.caption(f"Recurring AED costs · projection horizon: {int(horizon)} months.")
                        for idx, row in monthly_items.iterrows():
                            with st.container(border=True):
                                st.markdown(f"**{row['Service / cost item']}**")
                                st.caption(f"{row['Provider']} · {row['Deliverable / scope']}")
                                price_col, target_col = st.columns(2)
                                with price_col:
                                    fee_value = st.number_input(
                                        "Monthly rate (AED)", min_value=0.0, step=25.0,
                                        value=float(df.loc[idx, "Fee (AED)"]),
                                        key=f"vc_digital_monthly_fee_{idx}")
                                with target_col:
                                    target_value = st.number_input(
                                        "Target rate (AED)", min_value=0.0, step=25.0,
                                        value=float(df.loc[idx, "Target fee (AED)"]),
                                        key=f"vc_digital_monthly_target_{idx}")
                                df.loc[idx, "Fee (AED)"] = fee_value
                                df.loc[idx, "Target fee (AED)"] = target_value
                                df.loc[idx, "Months"] = int(horizon)
                        monthly_total = sum(float(df.loc[idx, "Fee (AED)"]) * int(horizon) for idx in monthly_items.index)
                        monthly_run_rate = monthly_total / max(1, int(horizon))

                        st.divider()
                        st.markdown("##### Social media & digital marketing")
                        st.caption("Instagram and TikTok account activity, content production and paid acquisition. These costs remain recorded in their original value-chain nodes and are counted once in the overall roll-up.")

                        social_node = "Content & social media"
                        marketing_node = "Paid marketing & acquisition"
                        for linked_node in (social_node, marketing_node):
                            if linked_node not in store:
                                store[linked_node] = _default_rows(linked_node).to_dict("records")

                        social_df = pd.DataFrame(store[social_node])
                        marketing_df = pd.DataFrame(store[marketing_node])
                        social_rows = social_df[social_df["Pricing model"].isin(["Monthly", "Per order"])]
                        marketing_rows = marketing_df[marketing_df["Pricing model"].isin(["Monthly", "Per order", "% revenue"])]

                        st.markdown("**Instagram & TikTok — account management and content**")
                        for linked_idx, linked_row in social_rows.iterrows():
                            with st.container(border=True):
                                st.markdown(f"**{linked_row['Service / cost item']}**")
                                st.caption(f"{linked_row['Provider']} · {linked_row['Deliverable / scope']}")
                                fee_col, target_col, units_col = st.columns(3)
                                with fee_col:
                                    social_fee = st.number_input(
                                        "Rate (AED)", min_value=0.0, step=50.0,
                                        value=float(social_df.loc[linked_idx, "Fee (AED)"]),
                                        key=f"vc_linked_social_fee_{linked_idx}")
                                with target_col:
                                    social_target = st.number_input(
                                        "Target rate (AED)", min_value=0.0, step=50.0,
                                        value=float(social_df.loc[linked_idx, "Target fee (AED)"]),
                                        key=f"vc_linked_social_target_{linked_idx}")
                                with units_col:
                                    social_units = st.number_input(
                                        "Units / month", min_value=0.0, step=1.0,
                                        value=float(social_df.loc[linked_idx, "Units / month"]),
                                        key=f"vc_linked_social_units_{linked_idx}")
                                social_df.loc[linked_idx, "Fee (AED)"] = social_fee
                                social_df.loc[linked_idx, "Target fee (AED)"] = social_target
                                social_df.loc[linked_idx, "Units / month"] = social_units
                                social_df.loc[linked_idx, "Months"] = int(horizon)

                        st.markdown("**Paid digital marketing — campaign management, media and creators**")
                        for linked_idx, linked_row in marketing_rows.iterrows():
                            with st.container(border=True):
                                st.markdown(f"**{linked_row['Service / cost item']}**")
                                st.caption(f"{linked_row['Provider']} · {linked_row['Deliverable / scope']}")
                                fee_col, target_col, units_col = st.columns(3)
                                pricing_model = linked_row["Pricing model"]
                                rate_label = "Rate (%)" if pricing_model == "% revenue" else "Rate (AED)"
                                target_label = "Target (%)" if pricing_model == "% revenue" else "Target rate (AED)"
                                with fee_col:
                                    marketing_fee = st.number_input(
                                        rate_label, min_value=0.0, step=0.5 if pricing_model == "% revenue" else 50.0,
                                        value=float(marketing_df.loc[linked_idx, "Fee (AED)"]),
                                        key=f"vc_linked_marketing_fee_{linked_idx}")
                                with target_col:
                                    marketing_target = st.number_input(
                                        target_label, min_value=0.0, step=0.5 if pricing_model == "% revenue" else 50.0,
                                        value=float(marketing_df.loc[linked_idx, "Target fee (AED)"]),
                                        key=f"vc_linked_marketing_target_{linked_idx}")
                                with units_col:
                                    marketing_units = st.number_input(
                                        "Units / month", min_value=0.0, step=1.0,
                                        value=float(marketing_df.loc[linked_idx, "Units / month"]),
                                        key=f"vc_linked_marketing_units_{linked_idx}")
                                marketing_df.loc[linked_idx, "Fee (AED)"] = marketing_fee
                                marketing_df.loc[linked_idx, "Target fee (AED)"] = marketing_target
                                marketing_df.loc[linked_idx, "Units / month"] = marketing_units
                                marketing_df.loc[linked_idx, "Months"] = int(horizon)

                        store[social_node] = social_df.to_dict("records")
                        store[marketing_node] = marketing_df.to_dict("records")
                        st.session_state["vc_scenario_data"] = store

                    # Full operating run rate combines digital fixed fees, social retainers,
                    # monthly campaign/media fees and planned per-piece/per-collaboration costs.
                    social_monthly = 0.0
                    for _, r in social_df.iterrows():
                        model = r.get("Pricing model", "One-off")
                        fee = max(0.0, float(r.get("Fee (AED)", 0) or 0))
                        units = max(0.0, float(r.get("Units / month", 0) or 0))
                        if model == "Monthly":
                            social_monthly += fee
                        elif model == "Per order":
                            social_monthly += fee * units
                    marketing_monthly = 0.0
                    marketing_revenue_rate = 0.0
                    for _, r in marketing_df.iterrows():
                        model = r.get("Pricing model", "One-off")
                        fee = max(0.0, float(r.get("Fee (AED)", 0) or 0))
                        units = max(0.0, float(r.get("Units / month", 0) or 0))
                        if model == "Monthly":
                            marketing_monthly += fee
                        elif model == "Per order":
                            marketing_monthly += fee * units
                        elif model == "% revenue":
                            marketing_revenue_rate += fee
                    full_monthly_run_rate = monthly_run_rate + social_monthly + marketing_monthly
                    st.metric("Full monthly operating run rate", _money(full_monthly_run_rate))
                    st.caption(
                        f"Formula: digital platform AED {monthly_run_rate:,.0f} + Instagram/TikTok and content AED {social_monthly:,.0f} "
                        f"+ paid campaign management, media and creator activity AED {marketing_monthly:,.0f} "
                        f"= AED {full_monthly_run_rate:,.0f} per month. Affiliate commission ({marketing_revenue_rate:g}% of attributable sales) "
                        "and payment-processing fees are variable and excluded from this fixed/planned monthly run rate."
                    )
                    st.markdown("#### C. Transaction-based provider fees")
                    st.caption("These costs vary with sales and order volume. They are shown separately from fixed monthly subscriptions.")
                    variable_total = 0.0
                    for idx, row in variable_items.iterrows():
                        with st.container(border=True):
                            st.markdown(f"**{row['Service / cost item']}**")
                            st.caption(f"{row['Provider']} · {row['Deliverable / scope']}")
                            fee_col, target_col = st.columns(2)
                            fee_value = fee_col.number_input("Fee / rate", min_value=0.0, value=float(row["Fee (AED)"]), step=0.1 if row["Pricing model"] == "% revenue" else 0.25, key=f"vc_digital_variable_fee_{idx}")
                            target_value = target_col.number_input("Target fee / rate", min_value=0.0, value=float(row["Target fee (AED)"]), step=0.1 if row["Pricing model"] == "% revenue" else 0.25, key=f"vc_digital_variable_target_{idx}")
                            df.loc[idx, "Fee (AED)"] = fee_value
                            df.loc[idx, "Target fee (AED)"] = target_value
                            df.loc[idx, "Months"] = int(horizon)
                            if row["Pricing model"] == "Per order":
                                df.loc[idx, "Units / month"] = orders
                                variable_total += fee_value * orders * int(horizon)
                            else:
                                variable_total += fee_value / 100.0 * (annual_revenue / 12) * int(horizon)
                            st.caption("Per order: fee × expected orders/month × months." if row["Pricing model"] == "Per order" else "Percentage: rate × projected monthly revenue × months.")
                    digital_projection = oneoff_total + monthly_total + variable_total
                    st.markdown("#### D. Cost projection")
                    p1, p2, p3, p4 = st.columns(4)
                    p1.metric("Initial creation", _money(oneoff_total))
                    p2.metric("Monthly fixed operation", _money(monthly_run_rate))
                    p3.metric(f"Variable fees over {int(horizon)} months", _money(variable_total))
                    p4.metric(f"Total digital cost over {int(horizon)} months", _money(digital_projection))
                    st.code(f"Initial creation = sum of one-off fees × quantity = {_money(oneoff_total)}\nFixed operation = sum of monthly fees × {int(horizon)} months = {_money(monthly_total)}\nPer-order fees = fee × {orders} expected orders/month × {int(horizon)} months\nPercentage fees = rate × projected monthly revenue × {int(horizon)} months\nTotal projection = initial creation + fixed operation + variable fees = {_money(digital_projection)}", language="text")
                    st.caption("Shipping carrier delivery charges are not included here; they remain under Order fulfilment & delivery to avoid double counting. PSP transaction fees are separate from the gateway integration setup.")
                    store[selected] = df.to_dict("records")
                    st.session_state["vc_scenario_data"] = store
                    costs = _node_costs(df, orders, annual_revenue / 12)
                    all_costs[selected] = costs
                    st.markdown("#### Digital presence cost summary")
                    st.metric("One-off commitment", _money(costs["one_off"]))
                    st.metric("Monthly recurring", _money(costs["monthly"] / max(1, horizon)))
                    st.metric(f"Total over {int(horizon)} months", _money(costs["one_off"] + costs["monthly"] + costs["per_order"] + costs["percent"]))
                else:
                    st.markdown("### Business activity baseline")
                    st.caption("One theoretical baseline per activity. Enter actual figures when you receive a quote, confirm a contract or pay an invoice. No provider comparison is required.")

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
                                    "Actual fee / rate (0 = not entered)",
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
                if not node_frame.empty and "Actual fee (AED)" in node_frame.columns:
                    forecast_fee = pd.to_numeric(node_frame["Fee (AED)"], errors="coerce").fillna(0)
                    actual_fee = pd.to_numeric(node_frame["Actual fee (AED)"], errors="coerce").fillna(0)
                    node_frame["Fee (AED)"] = actual_fee.where(actual_fee > 0, forecast_fee)
                if node == "E-commerce & digital experience" and not node_frame.empty:
                    node_frame.loc[node_frame["Pricing model"] == "Monthly", "Months"] = horizon_months
                    if "Service / cost item" in node_frame.columns:
                        fixed_psp = node_frame["Service / cost item"] == "Payment processing fixed fee"
                        node_frame.loc[fixed_psp, "Units / month"] = float(orders)
                    store[node] = node_frame.to_dict("records")
                if node == "Order fulfilment & delivery" and not node_frame.empty and "Service / cost item" in node_frame.columns:
                    returned_orders = float(orders) * returns / 100
                    return_rows = node_frame["Service / cost item"] == "Returns handling"
                    node_frame.loc[return_rows, "Units / month"] = returned_orders
                    node_frame.loc[return_rows, "Months"] = horizon_months
                    store[node] = node_frame.to_dict("records")
                node_totals[node] = _node_costs(node_frame, orders, annual_revenue / 12)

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
                        "returns_pct": returns, "allocation_horizon_months": horizon},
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
                        ("returns_pct", "vc_returns"), ("allocation_horizon_months", "vc_horizon")]:
                        if key in assumptions:
                            st.session_state[value] = assumptions[key]
                    _save_state()
                    st.success("Scenario imported. Refreshing the simulator.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Import failed: {exc}")

    st.caption("Important: local app storage may be reset by a hosting rebuild/reboot depending on the host. Download JSON backups regularly. Costs entered here are separate from the main simulator until you intentionally transfer the validated figures.")

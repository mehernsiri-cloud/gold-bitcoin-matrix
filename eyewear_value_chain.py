"""Editable value-chain, governance and KPI cockpit for the eyewear simulator."""
from __future__ import annotations

import json
from datetime import date
import numpy as np
import pandas as pd
import streamlit as st


VALUE_CHAIN = [
    ("01", "Market intelligence & customer insight", "Validate demand and identify a profitable UAE customer segment.",
     "Market size and growth; customer profiles; purchasing behaviour; segmentation; competitor pricing and positioning; online vs retail; seasonality; interviews; surveys; landing-page and advertising tests.",
     "Who is the target customer? Why choose us? What price is acceptable? Which category has strongest demand? Is demand sufficient for the first collection?",
     "Qualified demand; conversion rate; CAC; competitor price index; waitlist sign-ups.",
     "Market report; competitor benchmark; interview notes; survey results; campaign tests.",
     "Use sales and customer data to refine models, colours and future collections.",
     "Building the range on assumptions rather than evidence.", "Founder + UAE market partner"),
    ("02", "Brand strategy & intellectual property", "Create a distinctive and protectable international brand.",
     "Positioning; name clearance; trademarks; logo and identity; guidelines; tone of voice; packaging; website/social consistency; domains; copyright and IP ownership.",
     "Is the name clear in target markets/classes? Is it protectable? Does the agency assign agreed IP and source files? Does the identity avoid misleading origin claims?",
     "Trademark clearance status; brand awareness; branded search; direct traffic; brand-asset completeness.",
     "Search reports; trademark records; agency contract; brand guidelines; source files; domain/account ownership.",
     "Reusable campaign templates and consistent localisation.",
     "Paying for creative work without owning the assets or having a distinctive identity.", "Founder + branding agency"),
    ("03", "Product portfolio & assortment", "Build the right range while controlling SKU complexity and stock investment.",
     "Everyday and hybrid/soft-sport families; models and colours; customer/fit; materials and lenses; price architecture; differentiation; SKU rationalisation.",
     "Does each SKU have a clear use case? Are colours justified? Is stock spread too thin? Can components be shared?",
     "Sell-through by SKU; gross margin by SKU; sales by model; inventory ageing; return rate by model.",
     "Assortment plan; SKU master; forecast; sales and stock reports.",
     "Replenish winners, discontinue weak variants, introduce limited editions based on evidence.",
     "Too many models/colours and slow-moving inventory.", "Founder + product development partner"),
    ("04", "Product design & technical specifications", "Deliver the comfort, quality, functionality and appearance promised.",
     "Frame geometry; acetate/TR90/nylon/metal; lens material; UV protection; lens category/VLT; polarisation; optical clarity/distortion; scratch resistance; hinges; weight; fit; heat/sweat resistance; packaging.",
     "Are specifications measurable? Are UV reports model/lens-specific? Does production match the approved sample? Can products withstand UAE conditions?",
     "Sample approval rate; defect rate; product-related returns; test pass rate; comfort feedback.",
     "Technical specifications; BOM; drawings; golden sample; lab reports; inspection reports.",
     "Standardise specifications and reuse proven materials/components.",
     "Marketing claims unsupported by technical evidence.", "Founder + manufacturer + testing specialist"),
    ("05", "Supplier sourcing & contracting", "Secure reliable capacity, quality and competitive commercial terms.",
     "Factory due diligence; OEM/custom; MOQ by model/colour; unit price; tooling; payment terms; lead times; subcontracting; exclusivity; IP; defect remedies; capacity.",
     "Is supplier the manufacturer? What is included in price? Who owns tooling/designs? What happens on defects or delays? Can costs improve at volume?",
     "Actual vs quoted unit cost; supplier OTIF; defect rate; lead-time variance; MOQ exposure.",
     "Quotations; due diligence; manufacturing agreement; PO; specifications; supplier scorecard.",
     "Volume pricing, framework agreements and qualified alternatives.",
     "Single-supplier dependency and weak contractual remedies.", "Founder + sourcing partner"),
    ("06", "Product testing, compliance & assurance", "Ensure products can be legally marketed and claims are evidenced.",
     "UAE conformity route; applicable sunglasses standards; UV/optical testing; labelling; technical file; importer responsibilities; traceability; advertising claims.",
     "Which route applies per SKU? Which documents are required? Are labs competent? Do reports match exact frame/lens combinations? Who is responsible?",
     "Compliance dossier completeness; test pass rate; open compliance issues; traceability coverage.",
     "Lab reports; technical files; conformity documents; labels; batch and import records.",
     "Reusable compliance dossier and standard testing workflow for new models.",
     "Customs delays, non-compliance or unsupported product claims.", "Founder + compliance specialist"),
    ("07", "Manufacturing & quality control", "Produce consistently to approved specification, cost and schedule.",
     "Pre-production sample; golden sample; production plan; materials; in-line QC; final/AQL inspection; packaging; batch traceability; defects and rework.",
     "Does mass production match golden sample? Are materials unchanged? Is independent QC performed? What is defect acceptance and remedy?",
     "First-pass yield; defect rate; production OTIF; rework cost; QC pass rate.",
     "PO; golden sample; inspection plan/report; QC checklist; batch records.",
     "Standard factory procedures, supplier scorecards and demand-led production planning.",
     "Quality deterioration as volume increases.", "Manufacturer + independent QC inspector"),
    ("08", "Import, customs & inbound logistics", "Move goods into the UAE legally and at predictable landed cost.",
     "Incoterms; freight mode; insurance; HS code; origin; customs duty; import VAT; clearance; importer of record; shipping documents; inbound inspection.",
     "What is landed cost per sellable unit? Who clears imports and bears transit risk? Are origin/classification confirmed? Are all costs included?",
     "Landed cost/unit; freight/unit; clearance time; damage rate; actual vs estimated inbound cost.",
     "Commercial invoice; packing list; BL/AWB; customs declaration; freight and insurance invoices.",
     "Consolidate shipments, negotiate freight and align shipment frequency to stock.",
     "Unexpected freight, customs or duty costs eroding margin.", "Founder + forwarder + customs broker"),
    ("09", "Inventory planning & warehousing", "Maintain availability without immobilising excessive cash.",
     "Demand forecast; SKU allocation; reorder points; safety stock; ageing; warehouse/3PL; integrations; stock accuracy; cycle counts; shrinkage and insurance.",
     "Weeks of cover? What needs reorder? Which SKUs are slow? What is each reorder point? Is stock visible in near real time?",
     "Weeks of cover; inventory turnover; stockout rate; inventory accuracy; aged stock percentage.",
     "Inventory ledger; forecast; 3PL agreement; stock reconciliation; reorder plan.",
     "Automated replenishment, ABC analysis and regional stock when justified.",
     "Excess stock investment or lost sales from stockouts.", "Founder + 3PL"),
    ("10", "E-commerce & digital experience", "Convert visitors through a high-quality online buying experience.",
     "Shopify/platform; site structure; mobile; product pages; photography; fit/size guide; specs; reviews; payments; security; privacy/cookies; analytics.",
     "Are benefits and dimensions clear? Is checkout simple? Are preferred payments available? Is analytics reliable?",
     "Conversion; add-to-cart; checkout abandonment; AOV; payment failure; page speed.",
     "Store configuration; analytics; product-page checklist; gateway reports; privacy and terms.",
     "CRO, recommendations, localisation and merchandising improvements.",
     "Paid traffic wasted by a low-converting website.", "Founder + e-commerce agency"),
    ("11", "Marketing & customer acquisition", "Acquire customers profitably and build brand awareness.",
     "Launch; Instagram/TikTok; paid media; influencers/micro-influencers; UGC; SEO; email; content calendar; creative tests; attribution; budget.",
     "Which channels produce profitable customers? What is maximum CAC? Which creatives drive purchases? Are creator sales measurable?",
     "CAC; ROAS; MER; CTR; conversion; email revenue share.",
     "Media plan; campaign reports; creator agreements; invoices; attribution data.",
     "Reuse winning creative, build creator network, automate lifecycle campaigns and grow organic traffic.",
     "High spend without positive contribution after CAC.", "Founder + marketing partner"),
    ("12", "Order fulfilment & delivery", "Deliver the correct product reliably, quickly and competitively.",
     "OMS; warehouse integration; pick/pack; packaging; carriers; tracking; failed delivery; loss/damage; notifications; exceptions.",
     "Dispatch speed? Cost per delivered order? Delivery success? Who owns loss/damage? Does packaging protect product?",
     "Pick accuracy; dispatch time; on-time delivery; shipping cost/order; delivery success; damage rate.",
     "3PL SLA; carrier invoices; order logs; tracking; exception reports.",
     "Automate store-to-3PL orders, negotiate carriers and add regional fulfilment as demand grows.",
     "Poor delivery experience damaging trust.", "3PL + founder oversight"),
    ("13", "Customer service, returns & warranty", "Protect trust while controlling return, refund and replacement costs.",
     "Support channels; response targets; return/exchange/refund; warranty; complaints; replacements; fraud; feedback.",
     "Are policies clear and compliant? Why are products returned? Which SKUs create complaints? Are warranty costs in unit economics?",
     "First response; resolution time; return rate; refund rate; warranty claims; CSAT.",
     "Helpdesk tickets; return reason codes; refund records; warranty register; feedback.",
     "FAQs, self-service returns, standard workflows and product feedback loops.",
     "Returns and refunds eroding margin and reputation.", "Customer service partner + founder"),
    ("14", "Finance, pricing & performance", "Maintain profitability, financial control and sufficient funding.",
     "Pricing; landed cost; gross/contribution margin; fixed costs; VAT/tax; payment fees; marketing; working capital; cash flow; FX; monthly P&L; break-even.",
     "True profit per sale? Contribution after CAC? Cash needed for next PO? Break-even orders? Revenue growth hiding cash losses?",
     "Revenue; gross margin; contribution/order; contribution after CAC; break-even; runway; working capital; forecast vs actual.",
     "Monthly P&L; SKU/channel profitability; cash forecast; tax and bank reconciliations.",
     "Automate reporting, allocate spend by profitability and negotiate terms.",
     "Revenue growth masking poor unit economics or cash shortages.", "Founder + accountant"),
    ("15", "Customer retention & community", "Increase lifetime value and create sustainable organic growth.",
     "Post-purchase; reviews; referrals; email; segmentation; loyalty; collections; community; repeat purchase.",
     "Why buy again? Which customers are valuable? Are customers recommending the brand? Can repeat buyers cost less to acquire?",
     "Repeat purchase; LTV; referral sales; review score; email revenue; satisfaction.",
     "CRM reports; reviews; referral records; customer cohorts; campaign results.",
     "Ambassador network, referrals, early access and personalised campaigns.",
     "Dependence on paid advertising for every sale.", "Founder + CRM/marketing partner"),
    ("16", "International expansion & operating model", "Expand while preserving profitability and operational control.",
     "UAE validation; GCC priorities; local regulations; VAT/duties; shipping/returns; localisation; marketplaces; wholesale/distributors; local fulfilment; partners; country P&L.",
     "Is UAE model repeatable? Which country is next? What incremental costs apply? Local stock or cross-border? Does partner add value? Can brand remain consistent?",
     "Revenue and contribution by country; CAC by country; delivery; compliance readiness; payback.",
     "Country business case; tax/compliance advice; partner contracts; country P&L.",
     "Centralise brand/product/tech/analytics; localise fulfilment and marketing.",
     "Expanding before proving the initial model.", "Founder + local market partner"),
]

CONTROL_ROWS = [
    ("Brand", "Trademark clearance", "Name reviewed in target territories and relevant classes", "Before name selection"),
    ("Brand", "IP ownership", "Written assignment of agreed creative assets and source files", "Every agency contract"),
    ("Product", "Golden sample", "Every SKU approved before bulk production", "Every production batch"),
    ("Product", "UV protection", "Exact-model and lens test evidence", "Before launch"),
    ("Supplier", "Manufacturing contract", "Specs, MOQ, lead time, IP and defect remedies agreed", "Before PO"),
    ("Manufacturing", "Independent QC", "Inspection against approved sample", "Every batch"),
    ("Import", "Landed cost", "All inbound costs calculated per sellable unit", "Every shipment"),
    ("Inventory", "Reorder rules", "SKU reorder point and stock-age monitoring", "Weekly"),
    ("E-commerce", "Product-page accuracy", "Claims and specifications validated", "Before publication"),
    ("Marketing", "CAC ceiling", "Maximum CAC approved from unit economics", "Weekly"),
    ("Fulfilment", "3PL SLA", "Stock accuracy, pick accuracy and dispatch commitments", "Monthly"),
    ("Returns", "Return analysis", "Every return coded with a reason", "Monthly"),
    ("Finance", "SKU P&L", "Profitability measured per SKU and channel", "Monthly"),
    ("Cash", "Working-capital forecast", "Cash forecast reviewed before each major PO", "Before each PO"),
    ("Expansion", "Country entry gate", "Demand, compliance and contribution validated", "Before expansion"),
]

KPI_ROWS = [
    ("Market", "Qualified demand", "Prospects showing genuine purchase intent", "count", "Monthly"),
    ("Assortment", "SKU sell-through", "Units sold / units available", "%", "Weekly"),
    ("Product", "Defect rate", "Confirmed defects / units sold", "%", "Monthly"),
    ("Supplier", "OTIF", "Orders delivered on time and in full / total orders", "%", "Per PO"),
    ("Import", "Landed cost / unit", "Total inbound cost / sellable units", "AED", "Per shipment"),
    ("Inventory", "Weeks of cover", "Available stock / average weekly sales", "weeks", "Weekly"),
    ("E-commerce", "Conversion rate", "Orders / website sessions", "%", "Weekly"),
    ("Sales", "Average order value", "Net sales / orders", "AED", "Weekly"),
    ("Marketing", "CAC", "Acquisition spend / new customers", "AED", "Weekly"),
    ("Marketing", "MER", "Total net revenue / total marketing spend", "x", "Weekly"),
    ("Finance", "Contribution / order", "Net revenue less variable costs per order", "AED", "Monthly"),
    ("Delivery", "On-time delivery", "Orders delivered within promise / delivered orders", "%", "Weekly"),
    ("Returns", "Return rate", "Returned orders / delivered orders", "%", "Monthly"),
    ("Retention", "Repeat purchase rate", "Customers with multiple purchases / customers", "%", "Quarterly"),
    ("Finance", "Cash runway", "Available cash / average monthly cash burn", "months", "Monthly"),
    ("Expansion", "Country contribution", "Revenue less country-specific variable costs", "AED", "Monthly"),
]

ROADMAP = [
    ("1. Validate", "Market research", "UAE market report and competitor analysis", "Target customer and pricing validated"),
    ("1. Validate", "Financial model", "SKU-level profitability model", "Positive contribution scenario"),
    ("1. Validate", "Legal structure", "UAE/French tax and company-structure assessment", "Written specialist recommendation"),
    ("2. Define", "Brand", "Positioning, name clearance and identity", "Brand direction approved"),
    ("2. Define", "Product", "Product specifications and collection", "Product briefs approved"),
    ("3. Prove", "Sampling", "Samples and customer feedback", "Golden samples approved"),
    ("3. Prove", "Compliance", "Product testing and conformity documents", "Compliance path confirmed"),
    ("3. Prove", "Operations", "Website, payments, 3PL and customer service", "Test order completed successfully"),
    ("4. Launch", "Production", "First production batch", "Independent QC passed"),
    ("4. Launch", "Import", "Products received in UAE", "Actual landed cost reconciled"),
    ("4. Launch", "Marketing", "Launch campaign", "Acquisition and conversion measured"),
    ("5. Optimise", "Performance", "30/60/90-day reviews", "Winning SKUs and channels identified"),
    ("6. Scale", "Replenishment", "Reorder successful products", "Stock investment justified"),
    ("6. Scale", "Expansion", "GCC or other market business case", "Positive country economics"),
]

RISK_ROWS = [
    ("Weak customer demand", "Market", 3, 5, "Test demand before major stock commitment"),
    ("Trademark conflict", "Brand", 3, 4, "Search before finalising the name"),
    ("Product compliance failure", "Compliance", 2, 5, "Verify exact-model reports and local requirements"),
    ("Inconsistent product quality", "Manufacturing", 3, 5, "Golden sample and independent QC"),
    ("Slow-moving inventory", "Inventory", 4, 5, "Small first batch and SKU-level forecasting"),
    ("Unexpected landed costs", "Import", 3, 4, "Written all-in freight/customs estimates"),
    ("High customer acquisition cost", "Marketing", 4, 5, "Set CAC ceiling and stop-loss rules"),
    ("High return rate", "Returns", 3, 4, "Fit guides, testing and accurate descriptions"),
    ("Poor 3PL performance", "Fulfilment", 3, 3, "SLA, test orders and monitoring"),
    ("UAE-France tax exposure", "Finance/legal", 2, 5, "Cross-border advice before trading"),
    ("Partner dependency", "Governance", 3, 4, "Founder-owned accounts, contracts and data"),
    ("Premature expansion", "Expansion", 3, 4, "Country-entry business case and approval gate"),
]

PARTNER_ROWS = [
    ("UAE market / operations", "Rareco or selected local partner", "Market validation, operating model, local execution", "Proposal / scope / fees / commissions / deliverables", "Founder retains strategy, budget and approvals"),
    ("Manufacturing", "Factory under evaluation", "Samples, specifications, production, QC evidence", "Quotation / MOQ / lead time / defect remedies / IP", "Founder approves supplier, golden sample and PO"),
    ("Brand & creative", "Art Director under evaluation", "Brand strategy, identity, campaigns and creative files", "Scope / milestones / rights / editable files / revisions", "Founder owns brand assets and accounts"),
    ("E-commerce", "Shopify specialist / agency", "Store build, integrations, analytics and maintenance", "Deliverables / access / subscriptions / handover", "Company owns store, domain, data and payment gateway"),
    ("Logistics / 3PL", "UAE fulfilment provider", "Storage, pick-pack, delivery, returns and stock reporting", "Rate card / SLA / liability / integrations", "Founder approves provider and exceptional charges"),
    ("Marketing", "Agency / creators", "Paid campaigns, content, influencers and reporting", "Retainer / media budget / attribution / usage rights", "Founder approves spend, claims and public brand voice"),
    ("Compliance", "Qualified testing / conformity specialist", "Testing coordination and documentation", "Applicable route / test scope / reports / responsibilities", "Founder controls release-to-market decision"),
    ("Finance & tax", "UAE and French advisers", "Accounting, VAT and cross-border tax advice", "Written scope / assumptions / deadlines / fees", "Founder retains bank and payment approval"),
]


def _initial_tracker(key: str, rows: list[dict]) -> pd.DataFrame:
    if key not in st.session_state:
        st.session_state[key] = pd.DataFrame(rows)
    return st.session_state[key].copy()


def _status_column():
    return st.column_config.SelectboxColumn(
        "Status", options=["Not started", "In progress", "At risk", "Blocked", "Done", "On hold"], required=True
    )


def render_value_chain_module(p: dict, model: dict, monthly: pd.DataFrame,
                              annual: pd.DataFrame, currency: str, display_factor: float):
    st.header("Business Operations & Value Chain")
    st.caption("One control centre for partner discussions, operating evidence, actual performance and live business economics.")
    st.info("Planning values are not actuals. Replace assumptions with written quotations or measured operating data, record the evidence and keep founder approval gates explicit.")

    # Import/export of the editable operating registers makes changes portable across sessions/deployments.
    with st.expander("Save, restore or transfer your operating registers", expanded=False):
        current = {
            "value_chain": st.session_state.get("eyewear_vc_tracker", pd.DataFrame()).to_dict("records"),
            "controls": st.session_state.get("eyewear_control_tracker", pd.DataFrame()).to_dict("records"),
            "kpis": st.session_state.get("eyewear_kpi_tracker", pd.DataFrame()).to_dict("records"),
            "roadmap": st.session_state.get("eyewear_roadmap_tracker", pd.DataFrame()).to_dict("records"),
            "risks": st.session_state.get("eyewear_risk_tracker", pd.DataFrame()).to_dict("records"),
            "partners": st.session_state.get("eyewear_partner_tracker", pd.DataFrame()).to_dict("records"),
        }
        st.download_button("Download operating registers (JSON)", json.dumps(current, indent=2, default=str),
                           file_name="eyewear_operating_registers.json", mime="application/json")
        uploaded = st.file_uploader("Restore registers from JSON backup", type=["json"], key="eyewear_register_import")
        if uploaded is not None and st.button("Restore uploaded registers", key="eyewear_restore_registers"):
            try:
                payload = json.load(uploaded)
                for section, state_key in [
                    ("value_chain", "eyewear_vc_tracker"), ("controls", "eyewear_control_tracker"),
                    ("kpis", "eyewear_kpi_tracker"), ("roadmap", "eyewear_roadmap_tracker"),
                    ("risks", "eyewear_risk_tracker"), ("partners", "eyewear_partner_tracker")
                ]:
                    if isinstance(payload.get(section), list):
                        st.session_state[state_key] = pd.DataFrame(payload[section])
                st.success("Registers restored. Review the imported values and save a new backup.")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not restore this backup: {exc}")

    sections = st.tabs(["Value chain", "Control matrix", "KPI cockpit", "Roadmap & risks", "Partner governance"])

    with sections[0]:
        st.subheader("16 activities from market validation to international expansion")
        st.caption("Update status, owner, partner, next action, due date and evidence after each partner discussion.")
        base_rows = []
        for ident, name, objective, topics, controls, kpis, evidence, scale, risk, owner in VALUE_CHAIN:
            base_rows.append({
                "ID": ident, "Value-chain activity": name, "Status": "Not started",
                "Owner": owner, "Partner / supplier": "", "Next action": "",
                "Due date": "", "Evidence / quote reference": "", "Last update": "",
            })
        tracker = _initial_tracker("eyewear_vc_tracker", base_rows)
        edited = st.data_editor(
            tracker, key="eyewear_vc_editor", use_container_width=True, hide_index=True,
            disabled=["ID", "Value-chain activity"], column_config={
                "Status": _status_column(), "Due date": st.column_config.TextColumn("Due date", help="Use YYYY-MM-DD"),
                "Last update": st.column_config.TextColumn("Last update", help="Date of latest review"),
            }
        )
        st.session_state["eyewear_vc_tracker"] = edited
        done = int((edited["Status"] == "Done").sum()) if "Status" in edited else 0
        at_risk = int(edited["Status"].isin(["At risk", "Blocked"]).sum()) if "Status" in edited else 0
        c1, c2, c3 = st.columns(3)
        c1.metric("Activities completed", f"{done}/16")
        c2.metric("At risk / blocked", at_risk)
        c3.metric("Completion", f"{done / 16 * 100:.0f}%")
        for item in VALUE_CHAIN:
            ident, name, objective, topics, controls, kpis, evidence, scale, risk, owner = item
            with st.expander(f"{ident} · {name}"):
                st.markdown(f"**Objective:** {objective}")
                st.markdown(f"**Topics to manage:** {topics}")
                st.markdown(f"**Key control questions:** {controls}")
                st.markdown(f"**KPIs:** {kpis}")
                st.markdown(f"**Evidence to retain:** {evidence}")
                st.markdown(f"**Scale opportunities:** {scale}")
                st.markdown(f"**Main risk:** {risk}")
                st.caption(f"Suggested owner: {owner}")

    with sections[1]:
        st.subheader("Decision and approval controls")
        control_rows = [{
            "Control area": area, "Control / decision": name, "Minimum standard": standard,
            "Review frequency": freq, "Status": "Not started", "Owner": "Founder",
            "Evidence / document": "", "Next action": "", "Due date": ""
        } for area, name, standard, freq in CONTROL_ROWS]
        controls = _initial_tracker("eyewear_control_tracker", control_rows)
        edited_controls = st.data_editor(
            controls, key="eyewear_control_editor", use_container_width=True, hide_index=True,
            disabled=["Control area", "Control / decision", "Minimum standard", "Review frequency"],
            column_config={"Status": _status_column()}
        )
        st.session_state["eyewear_control_tracker"] = edited_controls
        c1, c2, c3 = st.columns(3)
        c1.metric("Controls completed", f"{(edited_controls['Status'] == 'Done').sum()}/{len(edited_controls)}")
        c2.metric("Blocked controls", int((edited_controls["Status"] == "Blocked").sum()))
        c3.metric("Controls at risk", int((edited_controls["Status"] == "At risk").sum()))
        st.markdown("**Mandatory launch gates**")
        st.markdown("- No major branding or production commitment before market and pricing validation.")
        st.markdown("- No bulk production before sample approval and compliance confirmation.")
        st.markdown("- No launch before website, payment, logistics and returns have been tested.")
        st.markdown("- No major reorder before actual contribution and sell-through are understood.")
        st.markdown("- No international expansion before the UAE model is repeatable.")

    with sections[2]:
        st.subheader("Live simulator economics")
        st.caption("These figures recalculate from the existing Product, Setup, Operations and Tax assumptions above.")
        y1 = annual.iloc[0] if not annual.empty else {}
        metrics = [
            ("Initial cash required", model.get("initial_cash_need", 0) * display_factor, currency),
            ("Landed cost / unit", model.get("landed_cost", 0) * display_factor, currency),
            ("Contribution / order", model.get("contribution_per_order", 0) * display_factor, currency),
            ("Contribution margin", model.get("contribution_margin", 0) * 100, "%"),
            ("Break-even orders / month", model.get("break_even_orders", np.inf), "orders"),
            ("Year 1 operating result", float(y1.get("Operating profit", 0)) * display_factor, currency),
            ("Monthly fixed costs", model.get("monthly_fixed", 0) * display_factor, currency),
            ("Initial stock", p.get("initial_stock_units", 0), "pairs"),
        ]
        cols = st.columns(4)
        for i, (label, value, unit) in enumerate(metrics):
            if unit == "%":
                shown = f"{value:.1f}%"
            elif unit == "orders":
                shown = f"{value:.1f}" if np.isfinite(value) else "Not reached"
            elif unit == "pairs":
                shown = f"{value:,.0f} pairs"
            else:
                shown = f"{unit} {value:,.0f}" if currency == "AED" else f"€{value:,.0f}"
            cols[i % 4].metric(label, shown)
        st.markdown("#### Operational KPI register — enter targets and actuals from partners and live operations")
        kpi_rows = [{
            "Area": area, "KPI": name, "Definition": definition, "Unit": unit,
            "Review": review, "Target": None, "Actual": None, "Source / evidence": "", "Status": "Not started"
        } for area, name, definition, unit, review in KPI_ROWS]
        kpis = _initial_tracker("eyewear_kpi_tracker", kpi_rows)
        edited_kpis = st.data_editor(
            kpis, key="eyewear_kpi_editor", use_container_width=True, hide_index=True,
            disabled=["Area", "KPI", "Definition", "Unit", "Review"],
            column_config={
                "Target": st.column_config.NumberColumn("Target", format="%.2f"),
                "Actual": st.column_config.NumberColumn("Actual", format="%.2f"),
                "Status": _status_column(),
            }
        )
        st.session_state["eyewear_kpi_tracker"] = edited_kpis
        st.caption("The live financial figures above are calculated by the simulator. The operational target/actual register is manually maintained until the relevant sales, warehouse, campaign or service data source is connected.")

    with sections[3]:
        st.subheader("Launch roadmap")
        roadmap_rows = [{
            "Phase": phase, "Workstream": workstream, "Deliverable": deliverable,
            "Exit criteria": exit_criteria, "Status": "Not started", "Owner": "Founder",
            "Due date": "", "Evidence / notes": ""
        } for phase, workstream, deliverable, exit_criteria in ROADMAP]
        roadmap = _initial_tracker("eyewear_roadmap_tracker", roadmap_rows)
        edited_roadmap = st.data_editor(
            roadmap, key="eyewear_roadmap_editor", use_container_width=True, hide_index=True,
            disabled=["Phase", "Workstream", "Deliverable", "Exit criteria"],
            column_config={"Status": _status_column()}
        )
        st.session_state["eyewear_roadmap_tracker"] = edited_roadmap
        st.markdown("#### Risk register")
        risk_rows = [{
            "Risk": risk, "Value-chain area": area, "Probability (1-5)": prob,
            "Impact (1-5)": impact, "Risk score": prob * impact,
            "Mitigation": mitigation, "Owner": "Founder", "Status": "Open", "Early warning / next action": ""
        } for risk, area, prob, impact, mitigation in RISK_ROWS]
        risks = _initial_tracker("eyewear_risk_tracker", risk_rows)
        edited_risks = st.data_editor(
            risks, key="eyewear_risk_editor", use_container_width=True, hide_index=True,
            disabled=["Risk", "Value-chain area", "Risk score", "Mitigation"],
            column_config={
                "Probability (1-5)": st.column_config.NumberColumn(min_value=1, max_value=5, step=1),
                "Impact (1-5)": st.column_config.NumberColumn(min_value=1, max_value=5, step=1),
                "Status": st.column_config.SelectboxColumn("Status", options=["Open", "Mitigating", "Accepted", "Closed"], required=True),
            }
        )
        edited_risks["Risk score"] = edited_risks["Probability (1-5)"] * edited_risks["Impact (1-5)"]
        st.session_state["eyewear_risk_tracker"] = edited_risks
        st.caption("Risk score = probability × impact. Initial scores are planning assessments and should be updated as evidence changes.")
        high = int((edited_risks["Risk score"] >= 15).sum())
        st.metric("High risks (score 15–25)", high)

    with sections[4]:
        st.subheader("Partner and outsourcing governance")
        st.caption("Keep execution with partners where useful, but retain ownership of strategy, IP, customer data, accounts, pricing and financial approvals.")
        partner_rows = [{
            "Workstream": workstream, "Partner / candidate": partner, "Expected scope": scope,
            "Questions / evidence to obtain": questions, "Founder control / approval": control,
            "Proposal received": "No", "Quoted setup fee (AED)": None,
            "Quoted monthly fee (AED)": None, "Commission / variable fee": "",
            "Status": "Not started", "Next discussion / action": "", "Notes": ""
        } for workstream, partner, scope, questions, control in PARTNER_ROWS]
        partners = _initial_tracker("eyewear_partner_tracker", partner_rows)
        edited_partners = st.data_editor(
            partners, key="eyewear_partner_editor", use_container_width=True, hide_index=True,
            disabled=["Workstream", "Expected scope", "Questions / evidence to obtain", "Founder control / approval"],
            column_config={
                "Proposal received": st.column_config.SelectboxColumn("Proposal received", options=["No", "Requested", "Yes"], required=True),
                "Quoted setup fee (AED)": st.column_config.NumberColumn("Setup fee (AED)", min_value=0, step=100),
                "Quoted monthly fee (AED)": st.column_config.NumberColumn("Monthly fee (AED)", min_value=0, step=50),
                "Status": _status_column(),
            }
        )
        st.session_state["eyewear_partner_tracker"] = edited_partners
        st.markdown("**Founder must retain direct ownership/access to:** domain, Shopify, payment gateway, advertising accounts, social accounts, customer database, analytics, brand source files and bank/payment approvals.")
        st.markdown("**Contract checklist:** clear scope and deliverables; transparent fees and commissions; milestones and payment terms; IP assignment; confidentiality and data protection; access to reports; SLAs; termination rights; full handover; no unnecessary partner dependency.")

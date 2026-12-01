"""International expansion and tax strategy simulator.

All tax, customs and logistics values are user-editable planning assumptions.
This module is a decision-support model, not a tax/customs determination.
"""
from __future__ import annotations

import math
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


def _inp(label, key, default, lo=0.0, hi=1_000_000.0, step=1.0, help_text=None):
    return float(st.number_input(label, min_value=float(lo), max_value=float(hi),
                                 value=float(default), step=float(step),
                                 key=f"intl_{key}", help=help_text))


def render_international_expansion_module():
    st.divider()
    st.title("🌏 International Expansion & Tax Strategy")
    st.caption("Baseline: UAE Free Zone company · Asia expansion · one central UAE fulfilment hub")
    st.info(
        "All figures are editable planning assumptions, not legal or tax conclusions. "
        "Free Zone 0% corporate tax is conditional; French tax residence, effective management, "
        "permanent establishment, destination VAT/GST and customs origin require professional review."
    )

    tabs = st.tabs([
        "Strategy & markets", "China → UAE logistics", "Destination economics",
        "Tax scenarios", "Comparative dashboard"
    ])

    with tabs[0]:
        st.subheader("Operating strategy")
        c1, c2, c3 = st.columns(3)
        with c1:
            company_model = st.selectbox(
                "Company structure", ["UAE Free Zone company", "UAE Mainland company",
                                      "French company (comparison only)"],
                index=0, key="intl_company_model"
            )
            hub_model = st.selectbox(
                "Fulfilment architecture", ["One central UAE warehouse",
                    "Direct dispatch from China", "UAE hub + regional warehouses"],
                index=0, key="intl_hub_model"
            )
        with c2:
            region = st.selectbox("Expansion sequence",
                ["UAE first → Asia → Europe", "UAE + Asia in parallel",
                 "Asia first → UAE → Europe"], index=0, key="intl_region_sequence")
            horizon = st.selectbox("Projection horizon", [12, 24, 36, 60],
                                   index=2, key="intl_horizon")
        with c3:
            fx = _inp("AED per EUR", "fx", 4.0, 3.0, 5.0, 0.01)
            orders_month = _inp("Total international orders/month at maturity",
                                "orders_month", 60, 0, 100000, 5)

        st.markdown("#### Markets to model")
        markets = ["UAE", "Singapore", "Hong Kong", "Malaysia", "Thailand",
                   "Indonesia", "Japan", "South Korea", "India", "Other Asia"]
        selected = st.multiselect("Active destination markets", markets,
                                  default=["UAE", "Singapore", "Hong Kong", "Malaysia"],
                                  key="intl_markets")
        st.caption("Market-level taxes, de-minimis thresholds, product rules and delivery rates must be verified before launch.")

        st.markdown("#### Central hub assumptions")
        h1, h2, h3 = st.columns(3)
        with h1:
            warehouse_setup = _inp("Warehouse onboarding / setup (AED)", "wh_setup", 1500, 0, 100000, 100)
            storage_monthly = _inp("UAE storage / month (AED)", "storage", 350, 0, 50000, 25)
        with h2:
            inbound_per_unit = _inp("China → UAE freight & insurance / pair (AED)", "inbound", 5, 0, 1000, 1)
            receiving_per_unit = _inp("Receiving / QC / put-away per pair (AED)", "receiving", 2, 0, 500, 0.5)
        with h3:
            hub_admin_monthly = _inp("Hub admin / compliance / month (AED)", "hub_admin", 250, 0, 50000, 25)
            stock_cover = _inp("Target stock cover (months)", "stock_cover", 2, 0, 12, 0.5)

    with tabs[1]:
        st.subheader("China → UAE inbound and customs assumptions")
        a, b, c = st.columns(3)
        with a:
            factory_value = _inp("Average customs value per pair (AED)", "customs_value", 65, 1, 2000, 1)
            freight_shipment = _inp("Freight per consolidated shipment (AED)", "freight_shipment", 2500, 0, 500000, 100)
            shipment_units = _inp("Pairs per inbound shipment", "shipment_units", 500, 1, 100000, 10)
        with b:
            insurance_pct = _inp("Insurance (% of goods value)", "insurance_pct", 0.5, 0, 20, 0.1)
            broker_fee = _inp("Broker / customs documentation per shipment (AED)", "broker_fee", 800, 0, 50000, 50)
            duty_free_zone = st.checkbox("Goods enter an eligible UAE Free Zone customs procedure",
                                         value=True, key="intl_freezone")
        with c:
            duty_rate = _inp("Illustrative UAE customs duty if released to mainland (%)",
                             "duty_rate", 5, 0, 30, 0.5)
            import_vat = _inp("UAE import VAT cash-flow assumption (%)", "import_vat", 5, 0, 20, 0.5)
            clearance_delay = _inp("Inbound lead time (days)", "clearance_delay", 25, 0, 180, 1)

        insurance_unit = factory_value * insurance_pct / 100
        freight_unit = freight_shipment / max(1.0, shipment_units)
        broker_unit = broker_fee / max(1.0, shipment_units)
        uae_duty_unit = 0.0 if duty_free_zone else (factory_value + freight_unit + insurance_unit) * duty_rate / 100
        inbound_landed = factory_value + freight_unit + insurance_unit + broker_unit + uae_duty_unit + receiving_per_unit
        st.metric("Indicative inbound cost per pair before outbound delivery",
                  f"AED {inbound_landed:,.2f}")
        st.caption("Free-zone treatment is not assumed to erase customs costs on later mainland release or destination-country imports. Confirm the customs procedure, importer of record and tariff classification.")

        st.markdown("#### Inbound cost composition")
        inbound_df = pd.DataFrame({
            "Component": ["Factory value", "Freight allocation", "Insurance", "Broker allocation",
                          "UAE duty (if applicable)", "Receiving / QC"],
            "AED per pair": [factory_value, freight_unit, insurance_unit, broker_unit,
                             uae_duty_unit, receiving_per_unit]
        })
        st.plotly_chart(px.pie(inbound_df, names="Component", values="AED per pair",
                               hole=0.55, title="China-to-UAE cost composition"),
                        use_container_width=True)

    with tabs[2]:
        st.subheader("Destination-level landed and delivered economics")
        st.caption("Enter one row per target country. Defaults are placeholders only; replace them with 3PL and customs quotations.")
        defaults = pd.DataFrame([
            {"Market":"UAE","Orders/month":30,"Average selling price AED":249,"Outbound freight AED":18,
             "Local fulfilment AED":8,"Import duty %":0,"VAT/GST %":5,"Return rate %":8,"Local fixed cost AED/month":0},
            {"Market":"Singapore","Orders/month":10,"Average selling price AED":249,"Outbound freight AED":45,
             "Local fulfilment AED":8,"Import duty %":0,"VAT/GST %":9,"Return rate %":7,"Local fixed cost AED/month":0},
            {"Market":"Hong Kong","Orders/month":8,"Average selling price AED":249,"Outbound freight AED":38,
             "Local fulfilment AED":8,"Import duty %":0,"VAT/GST %":0,"Return rate %":7,"Local fixed cost AED/month":0},
            {"Market":"Malaysia","Orders/month":7,"Average selling price AED":249,"Outbound freight AED":42,
             "Local fulfilment AED":8,"Import duty %":5,"VAT/GST %":10,"Return rate %":8,"Local fixed cost AED/month":0},
        ])
        if "intl_market_inputs" not in st.session_state:
            st.session_state["intl_market_inputs"] = defaults
        edited = st.data_editor(st.session_state["intl_market_inputs"], key="intl_market_editor",
                                use_container_width=True, num_rows="dynamic")
        st.session_state["intl_market_inputs"] = edited
        base_cost = inbound_landed
        rows = []
        for _, r in edited.iterrows():
            qty = max(0.0, float(r["Orders/month"]))
            price = max(0.0, float(r["Average selling price AED"]))
            ship = max(0.0, float(r["Outbound freight AED"]))
            local = max(0.0, float(r["Local fulfilment AED"]))
            duty = max(0.0, float(r["Import duty %"])) / 100
            vat = max(0.0, float(r["VAT/GST %"])) / 100
            returns = min(0.95, max(0.0, float(r["Return rate %"]) / 100))
            # VAT-inclusive price proxy. Destination VAT treatment is simplified and
            # assumes VAT/GST is collected from the customer and excluded from net revenue.
            net_sales = price / (1 + vat) if vat else price
            dest_duty = (base_cost + ship) * duty
            unit_cost = base_cost + dest_duty + ship + local
            contribution = net_sales * (1 - returns) - unit_cost - returns * (ship + local)
            monthly_profit = qty * contribution - max(0.0, float(r["Local fixed cost AED/month"]))
            rows.append({"Market":r["Market"],"Orders/month":qty,"Net sales/order AED":net_sales,
                         "Delivered cost/order AED":unit_cost,"Contribution/order AED":contribution,
                         "Monthly contribution AED":qty*contribution,"Local fixed AED/month":float(r["Local fixed cost AED/month"]),
                         "Monthly result AED":monthly_profit,"VAT/GST assumption %":vat*100})
        dest = pd.DataFrame(rows)
        st.session_state["intl_destination_results"] = dest
        st.dataframe(dest.style.format({c:"{:,.2f}" for c in dest.columns if c!="Market"}),
                     use_container_width=True, hide_index=True)
        if not dest.empty:
            st.plotly_chart(px.bar(dest, x="Market", y="Contribution/order AED",
                                   color="Market", title="Contribution per delivered order by market"),
                            use_container_width=True)
            st.plotly_chart(px.bar(dest, x="Market", y="Monthly result AED",
                                   color="Market", title="Monthly market contribution after local fixed costs"),
                            use_container_width=True)
        st.warning("This is a screening calculator, not a destination tax engine. Importer-of-record, DDP/DDU, customs valuation, origin, thresholds, VAT registration, platform deemed-supplier rules, consumer returns and local compliance are not yet modelled country-by-country.")

    with tabs[3]:
        st.subheader("Company and owner tax scenario comparison")
        st.caption("This section separates corporate tax from the founder's personal tax position. It does not determine where a company is tax resident.")
        x1, x2 = st.columns(2)
        with x1:
            annual_taxable_profit = _inp("Illustrative annual taxable company profit (AED)",
                                         "taxable_profit", 120000, 0, 100000000, 1000)
            qfzp_share = _inp("Share of profit assumed qualifying for UAE Free Zone 0% treatment (%)",
                              "qfzp_share", 70, 0, 100, 5)
            uae_standard_rate = _inp("UAE standard corporate tax rate assumption (%)",
                                     "uae_standard", 9, 0, 30, 0.5)
            uae_threshold = _inp("UAE 0% threshold assumption (AED)", "uae_threshold", 375000, 0, 10000000, 25000)
        with x2:
            france_cit_rate = _inp("French corporate tax comparison rate (%)",
                                   "fr_cit", 25, 0, 50, 0.5)
            founder_distribution = _inp("Annual owner distribution / salary proxy (AED)",
                                        "distribution", 30000, 0, 10000000, 1000)
            founder_tax_reserve = _inp("Illustrative personal tax reserve on distribution (%)",
                                       "personal_reserve", 30, 0, 70, 1,
                                       "Sensitivity only; not a calculation of French income tax or dividend taxation.")
            france_fixed_cost = _inp("Extra annual France compliance / advice cost (AED)",
                                     "france_advice", 6000, 0, 100000, 500)

        qualifying_profit = annual_taxable_profit * qfzp_share / 100
        nonqualifying_profit = annual_taxable_profit - qualifying_profit
        # Simplified UAE standard-tax illustration; UAE CT threshold/rules and QFZP
        # treatment cannot be represented fully by this blended sensitivity.
        uae_tax = nonqualifying_profit * uae_standard_rate / 100
        france_tax = annual_taxable_profit * france_cit_rate / 100
        scenarios = pd.DataFrame([
            {"Scenario":"UAE QFZP sensitivity","Illustrative company tax AED":uae_tax,
             "Additional compliance AED":0,"Notes":"Assumes qualifying share at 0%; non-qualifying share at standard rate. Not a legal computation."},
            {"Scenario":"UAE standard-tax sensitivity","Illustrative company tax AED":max(0,annual_taxable_profit-uae_threshold)*uae_standard_rate/100,
             "Additional compliance AED":0,"Notes":"Simplified threshold illustration; actual taxable income and relief rules differ."},
            {"Scenario":"France corporate-rate comparator","Illustrative company tax AED":france_tax,
             "Additional compliance AED":france_fixed_cost,"Notes":"Rate-only comparator; not a conclusion that a UAE company is taxable in France."},
        ])
        scenarios["Total illustrative burden AED"] = scenarios["Illustrative company tax AED"] + scenarios["Additional compliance AED"]
        st.dataframe(scenarios, use_container_width=True, hide_index=True)
        st.plotly_chart(px.bar(scenarios, x="Scenario", y="Total illustrative burden AED",
                               color="Scenario", title="Illustrative corporate-tax and compliance comparison"),
                        use_container_width=True)
        st.metric("Illustrative personal tax reserve on owner distribution",
                  f"AED {founder_distribution*founder_tax_reserve/100:,.0f}")
        st.warning("Do not use the chart to choose a jurisdiction or file a return. QFZP qualifying income, de-minimis conditions, substance, transfer pricing, audit, permanent establishment, place of effective management, treaty rules and French personal/company taxation require a cross-border tax adviser. Salary and dividends have different treatment and must not be combined into one assumed rate.")

    with tabs[4]:
        st.subheader("Compare the three fulfilment architectures")
        st.caption("Same product and destination assumptions; change the cost inputs to compare equivalent service levels.")
        z1, z2, z3 = st.columns(3)
        with z1:
            china_pick = _inp("China direct pick/pack per order (AED)", "china_pick", 12, 0, 500, 1)
            china_ship = _inp("China direct international delivery/order (AED)", "china_ship", 55, 0, 1000, 1)
        with z2:
            uae_pick = _inp("UAE hub pick/pack + outbound base (AED)", "uae_pick", 26, 0, 500, 1)
            regional_fixed = _inp("Regional warehouse fixed cost/month (AED)", "regional_fixed", 2500, 0, 100000, 100)
        with z3:
            regional_ship = _inp("Regional last-mile/order (AED)", "regional_ship", 12, 0, 500, 1)
            regional_setup = _inp("Regional onboarding/setup (AED)", "regional_setup", 5000, 0, 100000, 250)

        avg_price = float(edited["Average selling price AED"].mean()) if not edited.empty else 249.0
        avg_vat = float(edited["VAT/GST %"].mean())/100 if not edited.empty else 0.05
        avg_returns = float(edited["Return rate %"].mean())/100 if not edited.empty else 0.08
        net_price = avg_price/(1+avg_vat) if avg_vat else avg_price
        volume = max(0.0, orders_month)
        common_product = inbound_landed
        options = [
            {"Model":"Direct China → customer","Per-order logistics AED":china_pick+china_ship,
             "Monthly fixed AED":0,"One-off setup AED":0},
            {"Model":"China → UAE central hub → customer","Per-order logistics AED":uae_pick,
             "Monthly fixed AED":storage_monthly+hub_admin_monthly,
             "One-off setup AED":warehouse_setup},
            {"Model":"UAE hub + regional warehouse","Per-order logistics AED":uae_pick+regional_ship,
             "Monthly fixed AED":storage_monthly+hub_admin_monthly+regional_fixed,
             "One-off setup AED":warehouse_setup+regional_setup},
        ]
        comp = pd.DataFrame(options)
        comp["Contribution before fixed/order AED"] = net_price*(1-avg_returns)-common_product-comp["Per-order logistics AED"]
        comp["Monthly result AED"] = volume*comp["Contribution before fixed/order AED"]-comp["Monthly fixed AED"]
        comp["First-year result after setup AED"] = comp["Monthly result AED"]*12-comp["One-off setup AED"]
        st.dataframe(comp.style.format({c:"{:,.2f}" for c in comp.columns if c!="Model"}),
                     use_container_width=True, hide_index=True)
        fig = go.Figure()
        for col in ["Monthly result AED","First-year result after setup AED"]:
            fig.add_trace(go.Bar(name=col, x=comp["Model"], y=comp[col]))
        fig.update_layout(barmode="group", title="Fulfilment model comparison", height=380,
                          yaxis_title="AED")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Comparison is illustrative and excludes country-specific duty/VAT, remote-area surcharges, payment fees, return-to-origin, customer service, delivery failure, inventory duplication, FX and transit-time differences. Add these to the market-level table before making a decision.")

    st.markdown("#### Decision checklist")
    checklist = pd.DataFrame([
        {"Decision item":"UAE Free Zone activity permits eyewear trading and intended import/re-export","Status":"Unvalidated","Evidence":"Written Free Zone authority confirmation"},
        {"Decision item":"Free-zone customs procedure and mainland release route","Status":"Unvalidated","Evidence":"UAE customs broker / authority"},
        {"Decision item":"China origin, HS code and destination tariff confirmed","Status":"Unvalidated","Evidence":"Classification ruling / broker advice"},
        {"Decision item":"Importer of record and DDP/DDU responsibilities defined","Status":"Unvalidated","Evidence":"3PL / courier contracts"},
        {"Decision item":"Asia destination VAT/GST and product compliance assessed","Status":"Unvalidated","Evidence":"Local tax and regulatory adviser"},
        {"Decision item":"French residence, effective management and PE analysis completed","Status":"Unvalidated","Evidence":"France-UAE cross-border tax opinion"},
        {"Decision item":"UAE QFZP eligibility and substance requirements confirmed","Status":"Unvalidated","Evidence":"UAE corporate tax adviser"},
    ])
    st.data_editor(checklist, key="intl_decision_checklist", use_container_width=True,
                   hide_index=True, disabled=["Decision item","Evidence"],
                   column_config={"Status":st.column_config.SelectboxColumn(
                       "Status", options=["Unvalidated","In progress","Quoted","Verified","Not applicable"], required=True)})
    st.caption("Model outputs are scenario comparisons only. No country-specific customs or tax treatment is pre-certified.")

"""Eyewear brand business-plan simulator.

All inputs are planning assumptions until replaced by supplier quotations,
partner proposals or actual operating data. The model is deliberately
transparent and recalculates on every Streamlit interaction.
"""
from __future__ import annotations

import json
from datetime import datetime
from typing import Dict, Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from international_expansion_strategy import render_international_expansion_module
from eyewear_value_chain import render_value_chain_module


AED_EUR_DEFAULT = 4.0
SCENARIOS = {
    "Conservative": {"monthly_orders": 25, "growth": 0.015, "cac": 60.0, "returns": 0.12},
    "Base case": {"monthly_orders": 45, "growth": 0.04, "cac": 45.0, "returns": 0.08},
    "Optimistic": {"monthly_orders": 70, "growth": 0.06, "cac": 35.0, "returns": 0.05},
}


def _money(value: float, currency: str = "AED") -> str:
    symbol = "€" if currency == "EUR" else "AED "
    return f"{symbol}{value:,.0f}"


def _number(label: str, key: str, default: float, min_value: float = 0,
            max_value: float = 1_000_000, step: float = 1,
            help_text: str | None = None) -> float:
    return float(st.number_input(label, min_value=float(min_value),
                                 max_value=float(max_value), value=float(default),
                                 step=float(step), key=f"eyewear_{key}", help=help_text))


def _build_model(p: Dict[str, float], months: int = 36) -> Dict[str, Any]:
    """Build unit economics, monthly P&L and simplified cash/inventory forecast."""
    vat = max(0.0, p["vat_rate"]) / 100
    discount = max(0.0, p["discount_rate"]) / 100
    returns = min(0.95, max(0.0, p["return_rate"] / 100))
    restockable = min(1.0, max(0.0, p["restockable_return_rate"] / 100))
    defect = min(1.0, max(0.0, p["defect_rate"] / 100))
    duty = max(0.0, p["import_duty"] / 100)
    payment_pct = max(0.0, p["payment_fee_pct"] / 100)
    sales_mix_active = min(1.0, max(0.0, p["active_mix"] / 100))

    price_everyday = p["everyday_price"] * (1 - discount)
    price_active = p["active_price"] * (1 - discount)
    blended_gross_price = price_everyday * (1 - sales_mix_active) + price_active * sales_mix_active
    blended_net_price = blended_gross_price / (1 + vat) if vat else blended_gross_price

    factory_cost = p["everyday_factory_cost"] * (1 - sales_mix_active) + p["active_factory_cost"] * sales_mix_active
    freight = p["inbound_freight_per_unit"]
    duty_cost = (factory_cost + freight) * duty
    clearance_per_unit = p["customs_clearance_per_shipment"] / max(1, p["shipment_units"])
    landed_cost = factory_cost + freight + duty_cost + clearance_per_unit

    return_credit = returns * restockable * landed_cost
    effective_cogs = landed_cost - return_credit
    fulfilment = p["pick_pack_fee"] + p["outbound_delivery"]
    return_cost_expected = returns * (p["return_shipping_cost"] + p["return_handling_fee"])
    defect_cost_expected = defect * (landed_cost + p["replacement_delivery_cost"])
    payment_fee = blended_gross_price * payment_pct
    acquisition_cost = p["cac"]
    contribution = (blended_net_price * (1 - returns) - effective_cogs - fulfilment
                    - return_cost_expected - defect_cost_expected - payment_fee
                    - acquisition_cost - p["packaging_per_order"])
    contribution_margin = contribution / blended_net_price if blended_net_price else 0

    startup_cost = sum(p[k] for k in [
        "company_setup", "brand_identity", "product_development", "samples_testing",
        "trademark_ip", "shopify_setup", "launch_content", "partner_setup",
        "other_prelaunch"
    ])
    initial_inventory_cash = p["initial_stock_units"] * landed_cost
    import_vat_cash_float = max(0.0, p.get("import_vat_cash_float", 0.0))
    initial_cash_need = startup_cost + initial_inventory_cash + p["opening_cash_buffer"] + import_vat_cash_float

    monthly_fixed = sum(p[k] for k in [
        "company_renewal_monthly", "accounting_monthly", "partner_monthly",
        "shopify_apps_monthly", "3pl_storage_monthly", "marketing_fixed_monthly",
        "other_fixed_monthly"
    ])

    monthly_rows = []
    stock_on_hand = p["initial_stock_units"]
    cash = p["opening_cash_buffer"]
    cumulative_profit = -startup_cost
    for month in range(1, months + 1):
        ramp = min(1.0, month / max(1, p["ramp_months"]))
        demand = p["monthly_orders"] * ramp * ((1 + p["monthly_growth"] / 100) ** (month - 1))
        if p["seasonality"] > 0:
            # UAE sunglasses demand is modelled with a user-controlled seasonal swing.
            import math
            demand *= 1 + (p["seasonality"] / 100) * math.sin(2 * math.pi * (month - 3) / 12)
        orders = max(0.0, demand)
        shipped_units = orders
        returned_units = shipped_units * returns
        net_units = shipped_units - returned_units
        gross_sales = shipped_units * blended_gross_price
        refund_value = gross_sales * returns
        revenue_ex_vat = (gross_sales - refund_value) / (1 + vat) if vat else gross_sales - refund_value
        vat_payable = (gross_sales - refund_value) - revenue_ex_vat
        variable_costs = shipped_units * (
            effective_cogs + fulfilment + return_cost_expected + defect_cost_expected
            + payment_fee + acquisition_cost + p["packaging_per_order"]
        )
        gross_contribution = revenue_ex_vat - variable_costs
        fixed_costs = monthly_fixed
        operating_profit = gross_contribution - fixed_costs
        inventory_needed = max(0.0, shipped_units - stock_on_hand)
        replenishment_units = max(0.0, p["reorder_cover_months"] * p["monthly_orders"] - stock_on_hand) if inventory_needed > 0 else 0.0
        # Replenish to the configured cover level when stock is insufficient.
        purchase_units = max(inventory_needed, replenishment_units) if inventory_needed > 0 else 0.0
        purchase_cash = purchase_units * landed_cost
        stock_on_hand = max(0.0, stock_on_hand - shipped_units + returned_units * restockable + purchase_units)
        # Inventory purchases are shown separately in cash flow. Add back COGS
        # embedded in operating profit to avoid charging inventory twice.
        cogs_addback = shipped_units * effective_cogs
        corporate_tax_cash_reserve = max(0.0, operating_profit) * p.get("corporate_tax_rate", 0.0) / 100
        owner_withdrawal = p.get("founder_draw_monthly", 0.0)
        cash += operating_profit + cogs_addback - purchase_cash - corporate_tax_cash_reserve - owner_withdrawal
        cumulative_profit += operating_profit
        monthly_rows.append({
            "Month": month, "Orders": orders, "Gross sales": gross_sales,
            "Refunds": refund_value, "Net revenue ex VAT": revenue_ex_vat,
            "VAT payable (estimate)": vat_payable, "Variable costs": variable_costs,
            "Contribution": gross_contribution, "Fixed costs": fixed_costs,
            "Operating profit": operating_profit, "Stock purchased (units)": purchase_units,
            "Stock purchase cash": purchase_cash, "Closing stock (units)": stock_on_hand,
            "Estimated corporate tax reserve": corporate_tax_cash_reserve,
            "Owner withdrawals": owner_withdrawal,
            "Estimated closing cash": cash, "Cumulative operating profit": cumulative_profit,
        })
    monthly = pd.DataFrame(monthly_rows)
    monthly["Year"] = ((monthly["Month"] - 1) // 12) + 1
    annual = monthly.groupby("Year", as_index=False).agg({
        "Orders": "sum", "Gross sales": "sum", "Refunds": "sum",
        "Net revenue ex VAT": "sum", "VAT payable (estimate)": "sum",
        "Variable costs": "sum", "Contribution": "sum", "Fixed costs": "sum",
        "Operating profit": "sum", "Stock purchase cash": "sum",
        "Estimated corporate tax reserve": "sum", "Owner withdrawals": "sum"
    })
    annual["Startup costs (Year 1)"] = annual["Year"].apply(lambda y: startup_cost if y == 1 else 0)
    annual["Pre-tax result after startup"] = annual["Operating profit"] - annual["Startup costs (Year 1)"]
    break_even = monthly_fixed / contribution if contribution > 0 else np.inf
    return {
        "monthly": monthly, "annual": annual, "startup_cost": startup_cost,
        "initial_inventory_cash": initial_inventory_cash, "initial_cash_need": initial_cash_need,
        "import_vat_cash_float": import_vat_cash_float,
        "monthly_fixed": monthly_fixed, "landed_cost": landed_cost,
        "blended_gross_price": blended_gross_price, "blended_net_price": blended_net_price,
        "contribution_per_order": contribution, "contribution_margin": contribution_margin,
        "break_even_orders": break_even, "factory_cost": factory_cost,
        "freight": freight, "duty_cost": duty_cost, "clearance_per_unit": clearance_per_unit,
        "payment_fee": payment_fee, "return_cost_expected": return_cost_expected,
        "defect_cost_expected": defect_cost_expected, "fulfilment": fulfilment,
    }


def render_eyewear_business_dashboard():
    st.title("🕶️ Eyewear Brand | Business Simulator")
    st.caption("UAE launch · Editable assumptions · Dynamic unit economics, P&L, cash and inventory projections")
    st.info("Planning model only. Every starting value is an unvalidated assumption until replaced by supplier quotations, partner proposals or actual operating data. Results are not accounting or tax advice.")

    # Scenario selection only presets demand-side assumptions; all fields remain editable.
    top1, top2, top3 = st.columns([1.2, 1, 1])
    with top1:
        scenario = st.selectbox("Scenario preset", list(SCENARIOS), index=1, key="eyewear_scenario")
    with top2:
        currency = st.selectbox("Display currency", ["AED", "EUR"], index=0, key="eyewear_currency")
    with top3:
        fx = _number("AED per EUR", "fx", AED_EUR_DEFAULT, 3.0, 5.0, 0.01,
                     "Planning conversion rate. Replace with the rate used by your bank.")
    preset = SCENARIOS[scenario]
    previous_scenario = st.session_state.get("_eyewear_previous_scenario")
    if previous_scenario is not None and previous_scenario != scenario:
        # Preset changes update only the demand assumptions; user-controlled
        # product, cost and compliance inputs are deliberately preserved.
        st.session_state["eyewear_monthly_orders"] = float(preset["monthly_orders"])
        st.session_state["eyewear_growth"] = float(preset["growth"] * 100)
        st.session_state["eyewear_cac"] = float(preset["cac"])
        st.session_state["eyewear_returns"] = float(preset["returns"] * 100)
    st.session_state["_eyewear_previous_scenario"] = scenario

    tabs = st.tabs(["Overview", "Product & pricing", "Setup & launch costs", "Operations & marketing", "Tax & assumptions", "P&L & cash flow", "Value Chain & Operations"])

    # Defaults are intentionally labelled as assumptions, not quotations.
    p: Dict[str, float] = {}
    with tabs[1]:
        st.subheader("Product architecture and selling prices")
        st.caption("Starting collection: 3 everyday models + 1 hybrid Active model, 8 colour variants, 240 units. Adjust after MOQ and sample quotations.")
        c1, c2, c3 = st.columns(3)
        with c1:
            p["everyday_price"] = _number("Everyday retail price (VAT incl.) — AED", "everyday_price", 249, 30, 2000, 1)
            p["everyday_factory_cost"] = _number("Everyday factory cost / pair — AED", "everyday_factory", 55, 1, 1000, 1)
            p["everyday_mix"] = _number("Everyday sales mix (%)", "everyday_mix", 75, 0, 100, 1)
        with c2:
            p["active_price"] = _number("Hybrid Active retail price (VAT incl.) — AED", "active_price", 299, 30, 2500, 1)
            p["active_factory_cost"] = _number("Active factory cost / pair — AED", "active_factory", 75, 1, 1500, 1)
            p["active_mix"] = 100 - p["everyday_mix"]
            st.metric("Active sales mix", f"{p['active_mix']:.0f}%")
        with c3:
            p["discount_rate"] = _number("Average discount (%)", "discount", 0, 0, 80, 1)
            p["initial_stock_units"] = _number("Initial stock (pairs)", "initial_stock", 240, 0, 10000, 10)
            p["shipment_units"] = _number("Units in first import shipment", "shipment_units", 240, 1, 10000, 10)
        p["active_mix"] = 100 - p["everyday_mix"]
        p["inbound_freight_per_unit"] = _number("Inbound freight & insurance / pair — AED", "inbound_freight", 5, 0, 500, 1)
        p["import_duty"] = _number("Import duty assumption (%)", "import_duty", 5, 0, 30, 0.5,
                                   "Confirm tariff classification, origin and applicable customs treatment with a UAE customs broker.")
        p["customs_clearance_per_shipment"] = _number("Customs broker / clearance per shipment — AED", "clearance", 800, 0, 50000, 50)
        p["packaging_per_order"] = _number("Packaging per order — AED", "packaging_order", 8, 0, 200, 1)
        p["import_vat_cash_float"] = _number("Import VAT / tax cash float for first shipment — AED", "import_vat_float", 0, 0, 100000, 100,
                                              "Temporary working-capital estimate only. Confirm import VAT treatment and recoverability with your UAE tax adviser / customs broker.")
        p["vat_rate"] = _number("UAE VAT rate (%)", "vat", 5, 0, 20, 0.5,
                                "Default 5% planning assumption; confirm registration and treatment with a tax adviser.")
        p["return_rate"] = _number("Customer return rate (%)", "returns", 8, 0, 80, 1)
        p["restockable_return_rate"] = _number("Returned units resalable (%)", "restockable", 75, 0, 100, 5)
        p["defect_rate"] = _number("Defect / replacement rate (%)", "defects", 2, 0, 40, 0.5)

        st.markdown("#### Product mix")
        mix_df = pd.DataFrame({"Collection": ["Everyday", "Hybrid Active"], "Sales mix (%)": [p["everyday_mix"], p["active_mix"]]})
        fig = px.pie(mix_df, names="Collection", values="Sales mix (%)", hole=0.62,
                     color_discrete_sequence=["#80B7A2", "#8DA9D6"])
        fig.update_layout(height=260, margin=dict(t=10, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)

    with tabs[2]:
        st.subheader("One-off creation and launch costs")
        st.caption("Enter quotations as they arrive. One-off expenses are separated from recurring overheads.")
        c1, c2, c3 = st.columns(3)
        with c1:
            p["company_setup"] = _number("UAE company formation, licence & initial admin — AED", "company_setup", 12000, 0, 100000, 250)
            p["brand_identity"] = _number("Brand strategy, logo & visual identity — AED", "brand_identity", 7200, 0, 100000, 100)
            p["product_development"] = _number("Product customisation / development — AED", "product_development", 2500, 0, 100000, 100)
            p["samples_testing"] = _number("Samples, lab tests & conformity work — AED", "samples_testing", 7000, 0, 100000, 100)
        with c2:
            p["trademark_ip"] = _number("Trademark, IP & legal contracts — AED", "trademark_ip", 2500, 0, 50000, 100)
            p["shopify_setup"] = _number("Shopify build, theme & integrations — AED", "shopify_setup", 4800, 0, 50000, 100)
            p["launch_content"] = _number("Photography, video & launch assets — AED", "launch_content", 2500, 0, 50000, 100)
            p["partner_setup"] = _number("Partner implementation / project fee — AED", "partner_setup", 8000, 0, 100000, 250)
        with c3:
            p["other_prelaunch"] = _number("Other pre-launch costs — AED", "other_prelaunch", 1000, 0, 100000, 100)
            p["opening_cash_buffer"] = _number("Additional opening cash buffer — AED", "opening_buffer", 8000, 0, 100000, 250)
            p["company_renewal_monthly"] = _number("Annual licence renewal / 12 — AED per month", "renewal_monthly", 1000, 0, 10000, 50)
            p["accounting_monthly"] = _number("Accounting, tax & bookkeeping — AED/month", "accounting_monthly", 500, 0, 10000, 50)

        startup_items = {
            "Company setup": p["company_setup"], "Brand identity": p["brand_identity"],
            "Product development": p["product_development"], "Samples & testing": p["samples_testing"],
            "Trademark & legal": p["trademark_ip"], "Shopify setup": p["shopify_setup"],
            "Launch content": p["launch_content"], "Partner setup": p["partner_setup"],
            "Other pre-launch": p["other_prelaunch"],
        }
        st.plotly_chart(px.bar(pd.DataFrame({"Cost": list(startup_items.keys()), "AED": list(startup_items.values())}),
                               x="Cost", y="AED", title="One-off launch cost breakdown",
                               color="AED", color_continuous_scale="Teal"), use_container_width=True)

    with tabs[3]:
        st.subheader("Sales, customer acquisition and fulfilment")
        c1, c2, c3 = st.columns(3)
        with c1:
            p["monthly_orders"] = _number("Target orders / month at steady state", "monthly_orders", preset["monthly_orders"], 0, 10000, 1)
            p["monthly_growth"] = _number("Monthly demand growth (%)", "growth", preset["growth"] * 100, -20, 50, 0.5)
            p["ramp_months"] = _number("Months to reach steady-state sales", "ramp", 4, 1, 24, 1)
            p["seasonality"] = _number("Seasonality swing (+/- %) ", "seasonality", 15, 0, 80, 1)
        with c2:
            p["cac"] = _number("Customer acquisition cost / order — AED", "cac", preset["cac"], 0, 1000, 1)
            p["payment_fee_pct"] = _number("Payment processing fee (%)", "payment_pct", 2.5, 0, 10, 0.1)
            p["pick_pack_fee"] = _number("3PL pick & pack / order — AED", "pick_pack", 8, 0, 200, 1)
            p["outbound_delivery"] = _number("Last-mile delivery / order — AED", "delivery", 12, 0, 300, 1)
        with c3:
            p["return_shipping_cost"] = _number("Return shipping paid by business — AED", "return_ship", 15, 0, 300, 1)
            p["return_handling_fee"] = _number("Return inspection / handling — AED", "return_handling", 5, 0, 200, 1)
            p["replacement_delivery_cost"] = _number("Replacement delivery cost — AED", "replacement_delivery", 12, 0, 300, 1)
            p["reorder_cover_months"] = _number("Reorder stock cover (months)", "reorder_cover", 2, 0, 12, 0.5)

        st.caption("CAC includes performance advertising / paid media per acquired order. The fixed monthly content/agency retainer below should exclude that paid-media budget to avoid double counting.")
        st.markdown("#### Monthly recurring operating costs")
        c1, c2, c3 = st.columns(3)
        with c1:
            p["partner_monthly"] = _number("Partner / local operator retainer — AED/month", "partner_monthly", 0, 0, 30000, 100)
            p["shopify_apps_monthly"] = _number("Shopify, apps & subscriptions — AED/month", "shopify_monthly", 250, 0, 5000, 25)
        with c2:
            p["3pl_storage_monthly"] = _number("3PL storage / minimum monthly fee — AED", "storage_monthly", 300, 0, 10000, 25)
            p["marketing_fixed_monthly"] = _number("Content / agency retainer (excluding paid ads) — AED/month", "marketing_monthly", 1500, 0, 50000, 100)
        with c3:
            p["other_fixed_monthly"] = _number("Other fixed costs — AED/month", "other_monthly", 300, 0, 20000, 25)
            p["shipment_units"] = p.get("shipment_units", 240)

    with tabs[4]:
        st.subheader("Tax, compliance and planning controls")
        c1, c2 = st.columns(2)
        with c1:
            p["corporate_tax_rate"] = _number("Effective corporate tax assumption (%)", "corp_tax", 9, 0, 30, 0.5,
                                               "Simplified rate applied to positive annual result only. Actual UAE Free Zone eligibility, taxable income and French tax exposure require professional advice.")
            p["founder_draw_monthly"] = _number("Target owner withdrawal / month — AED", "founder_draw", 0, 0, 50000, 100)
            p["planning_horizon"] = st.selectbox("Projection horizon", [12, 24, 36], index=2, key="eyewear_horizon")
        with c2:
            p["personal_tax_reserve"] = _number("Additional personal / cross-border tax reserve (%)", "personal_tax_reserve", 0, 0, 60, 1,
                                                "Sensitivity reserve only, not a French tax calculation.")
            st.markdown("**Important tax boundary**")
            st.warning("The simulator does not determine UAE Free Zone qualifying income, VAT registration, permanent establishment, place of effective management or French tax liability. Obtain UAE and French tax advice before incorporation and distributions.")
            p["company_renewal_monthly"] = p.get("company_renewal_monthly", 1000)
            p["accounting_monthly"] = p.get("accounting_monthly", 500)

    # Fill values that belong to other tabs and keep the full model deterministic.
    defaults = {
        "everyday_price":249, "active_price":299, "everyday_factory_cost":55, "active_factory_cost":75,
        "everyday_mix":75, "active_mix":25, "discount_rate":0, "initial_stock_units":240,
        "shipment_units":240, "inbound_freight_per_unit":5, "import_duty":5,
        "customs_clearance_per_shipment":800, "packaging_per_order":8,
        "import_vat_cash_float":0, "vat_rate":5,
        "return_rate":preset["returns"]*100, "restockable_return_rate":75, "defect_rate":2,
        "company_setup":12000, "brand_identity":7200, "product_development":2500,
        "samples_testing":7000, "trademark_ip":2500, "shopify_setup":4800,
        "launch_content":2500, "partner_setup":8000, "other_prelaunch":1000,
        "opening_cash_buffer":8000, "company_renewal_monthly":1000, "accounting_monthly":500,
        "monthly_orders":preset["monthly_orders"], "monthly_growth":preset["growth"]*100,
        "ramp_months":4, "seasonality":15, "cac":preset["cac"], "payment_fee_pct":2.5,
        "pick_pack_fee":8, "outbound_delivery":12, "return_shipping_cost":15,
        "return_handling_fee":5, "replacement_delivery_cost":12, "reorder_cover_months":2,
        "partner_monthly":0, "shopify_apps_monthly":250, "3pl_storage_monthly":300,
        "marketing_fixed_monthly":1500, "other_fixed_monthly":300,
        "corporate_tax_rate":9, "founder_draw_monthly":0, "personal_tax_reserve":0,
    }
    for k, v in defaults.items():
        p.setdefault(k, v)
    p["monthly_orders"] = p.get("monthly_orders", preset["monthly_orders"])
    horizon = int(p.get("planning_horizon", 36))
    model = _build_model(p, horizon)
    monthly = model["monthly"]
    annual = model["annual"]
    display_factor = 1 / fx if currency == "EUR" else 1
    cur = currency

    # Annual tax and distributions: simplified scenario layer, explicitly not tax advice.
    annual["Estimated corporate tax reserve"] = annual["Operating profit"].clip(lower=0) * p["corporate_tax_rate"] / 100
    annual["After corporate tax reserve"] = annual["Operating profit"] - annual["Estimated corporate tax reserve"]
    annual["Founder withdrawals"] = p["founder_draw_monthly"] * 12
    annual["Potential retained result"] = annual["After corporate tax reserve"] - annual["Founder withdrawals"]
    annual["Additional personal tax reserve"] = annual["Founder withdrawals"] * p["personal_tax_reserve"] / 100
    annual["Illustrative owner cash after reserve"] = annual["Founder withdrawals"] - annual["Additional personal tax reserve"]

    # Top-level dashboard
    with tabs[0]:
        st.subheader("Business snapshot")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Initial cash required", _money(model["initial_cash_need"] * display_factor, cur))
        k2.metric("Contribution / order", _money(model["contribution_per_order"] * display_factor, cur))
        k3.metric("Operating break-even", f"{model['break_even_orders']:.1f} orders/mo" if np.isfinite(model["break_even_orders"]) else "Not reached")
        y1 = annual.iloc[0] if not annual.empty else {}
        k4.metric("Year 1 operating result", _money(float(y1.get("Operating profit", 0)) * display_factor, cur))
        st.caption(f"Scenario: {scenario} · Planning horizon: {horizon} months · FX: {fx:.3f} AED/EUR · All monetary outputs use {cur}.")
        st.markdown("#### Unit economics")
        u1, u2, u3, u4 = st.columns(4)
        u1.metric("Blended selling price", _money(model["blended_gross_price"] * display_factor, cur))
        u2.metric("Landed product cost", _money(model["landed_cost"] * display_factor, cur))
        u3.metric("Contribution margin", f"{model['contribution_margin']*100:.1f}%")
        u4.metric("Monthly fixed costs", _money(model["monthly_fixed"] * display_factor, cur))
        fig = go.Figure()
        fig.add_trace(go.Bar(name="Net revenue", x=annual["Year"], y=annual["Net revenue ex VAT"] * display_factor))
        fig.add_trace(go.Bar(name="Operating costs", x=annual["Year"], y=annual["Variable costs"] * display_factor + annual["Fixed costs"] * display_factor))
        fig.add_trace(go.Scatter(name="Operating profit", x=annual["Year"], y=annual["Operating profit"] * display_factor, mode="lines+markers", yaxis="y2"))
        fig.update_layout(title="Revenue, costs and operating result", barmode="group", height=380,
                          yaxis_title=cur, yaxis2=dict(title=f"Profit ({cur})", overlaying="y", side="right"),
                          legend=dict(orientation="h", y=1.12))
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("#### Profitability by monthly sales volume")
        orders_grid = np.arange(0, max(120, p["monthly_orders"] * 2 + 1), 5)
        sensitivity = pd.DataFrame({
            "Orders per month": orders_grid,
            "Monthly operating result": (orders_grid * model["contribution_per_order"] - model["monthly_fixed"]) * display_factor
        })
        fig2 = px.line(sensitivity, x="Orders per month", y="Monthly operating result",
                       markers=True, title="Monthly operating profit sensitivity")
        fig2.add_hline(y=0, line_dash="dash", line_color="#D97757")
        st.plotly_chart(fig2, use_container_width=True)
        st.markdown("#### Cost structure per order")
        cost_labels = ["Landed product", "Fulfilment & delivery", "Payment", "Customer acquisition",
                       "Returns", "Defect allowance", "Packaging"]
        cost_values = [model["landed_cost"], model["fulfilment"], model["payment_fee"],
                       p["cac"], model["return_cost_expected"], model["defect_cost_expected"],
                       p["packaging_per_order"]]
        fig3 = px.bar(pd.DataFrame({"Cost component": cost_labels, "AED per order": np.array(cost_values) * display_factor}),
                      x="AED per order", y="Cost component", orientation="h",
                      title="Variable cost waterfall components", color="AED per order", color_continuous_scale="Teal")
        st.plotly_chart(fig3, use_container_width=True)

    with tabs[5]:
        st.subheader("Projected P&L and cash flow")
        st.caption("Operating P&L is accrual-style simplified. Stock purchases are shown separately in cash flow; VAT and corporate tax are estimates.")
        plot_monthly = monthly.copy()
        plot_monthly["Net revenue ex VAT"] *= display_factor
        plot_monthly["Operating profit"] *= display_factor
        plot_monthly["Estimated closing cash"] *= display_factor
        plot_monthly["Stock purchase cash"] *= display_factor
        col1, col2 = st.columns(2)
        with col1:
            fig = px.line(plot_monthly, x="Month", y="Net revenue ex VAT", title="Monthly net revenue")
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig = px.bar(plot_monthly, x="Month", y="Operating profit", title="Monthly operating profit")
            fig.add_hline(y=0, line_dash="dash")
            st.plotly_chart(fig, use_container_width=True)
        col3, col4 = st.columns(2)
        with col3:
            fig = px.line(plot_monthly, x="Month", y="Estimated closing cash", title="Indicative closing cash after stock purchases")
            st.plotly_chart(fig, use_container_width=True)
        with col4:
            fig = px.bar(plot_monthly, x="Month", y="Stock purchase cash", title="Inventory replenishment cash")
            st.plotly_chart(fig, use_container_width=True)
        st.markdown("#### Annual profit & loss")
        annual_view = annual.copy()
        money_cols = [c for c in annual_view.columns if c not in ["Year", "Orders"]]
        for col in money_cols:
            annual_view[col] = annual_view[col] * display_factor
        st.dataframe(annual_view.style.format({c: "{:,.0f}" for c in money_cols}).format({"Orders": "{:,.0f}"}), use_container_width=True, hide_index=True)
        st.markdown("#### Monthly operating detail")
        detail_cols = ["Month", "Orders", "Net revenue ex VAT", "Variable costs", "Contribution",
                       "Fixed costs", "Operating profit", "Stock purchased (units)",
                       "Stock purchase cash", "Closing stock (units)", "Estimated corporate tax reserve",
                       "Owner withdrawals", "Estimated closing cash"]
        detail = monthly[detail_cols].copy()
        for col in ["Net revenue ex VAT", "Variable costs", "Contribution", "Fixed costs",
                    "Operating profit", "Stock purchase cash", "Estimated corporate tax reserve",
                    "Owner withdrawals", "Estimated closing cash"]:
            detail[col] *= display_factor
        st.dataframe(detail.style.format({c: "{:,.0f}" for c in detail.columns if c != "Month"}), use_container_width=True, hide_index=True)


    with tabs[6]:
        render_value_chain_module(p, model, monthly, annual, cur, display_factor)

    # Cost and model audit
    st.divider()
    st.subheader("Model audit & decision indicators")
    a, b, c, d = st.columns(4)
    a.metric("One-off launch costs", _money(model["startup_cost"] * display_factor, cur))
    b.metric("Initial inventory cash", _money(model["initial_inventory_cash"] * display_factor, cur))
    c.metric("Monthly fixed overhead", _money(model["monthly_fixed"] * display_factor, cur))
    d.metric("Year 1 sales volume", f"{monthly.loc[monthly['Month'] <= 12, 'Orders'].sum():,.0f} orders")
    st.markdown("#### Assumption register")
    assumption_rows = [
        {"Input group": "Factory costs", "Status": "Unvalidated", "Validation evidence required": "Manufacturer quotation"},
        {"Input group": "Inbound freight, duty & clearance", "Status": "Unvalidated", "Validation evidence required": "Freight forwarder / customs broker"},
        {"Input group": "UAE setup and annual renewal", "Status": "Unvalidated", "Validation evidence required": "Free Zone / licensing authority"},
        {"Input group": "Testing and conformity", "Status": "Unvalidated", "Validation evidence required": "Accredited laboratory / compliance specialist"},
        {"Input group": "3PL storage, pick-pack, delivery and returns", "Status": "Unvalidated", "Validation evidence required": "UAE fulfilment provider"},
        {"Input group": "CAC, conversion and return rate", "Status": "Unvalidated", "Validation evidence required": "Live campaign and order data"},
        {"Input group": "Partner setup and monthly fee", "Status": "Unvalidated", "Validation evidence required": "Signed scope and quotation"},
        {"Input group": "VAT and corporate tax treatment", "Status": "Requires professional confirmation", "Validation evidence required": "UAE tax adviser + French tax adviser"},
    ]
    validation_df = pd.DataFrame(assumption_rows)
    st.caption("Update the status as evidence arrives. The numerical assumptions above remain editable independently.")
    st.data_editor(
        validation_df,
        key="eyewear_validation_register",
        use_container_width=True,
        hide_index=True,
        disabled=["Input group", "Validation evidence required"],
        column_config={
            "Status": st.column_config.SelectboxColumn(
                "Status",
                options=["Unvalidated", "Indicative quote", "Quoted", "Verified", "Actual"],
                required=True,
            )
        },
    )

    # Downloadable editable assumptions and projection outputs.
    export = {k: float(v) for k, v in p.items() if isinstance(v, (int, float, np.integer, np.floating))}
    export_meta = {"scenario_preset": scenario, "currency_display": currency, "aed_per_eur": fx,
                   "exported_at": datetime.now().isoformat(timespec="seconds"), "assumptions": export}
    e1, e2 = st.columns(2)
    with e1:
        st.download_button("⬇️ Download assumptions (JSON)", data=json.dumps(export_meta, indent=2),
                           file_name="eyewear_business_assumptions.json", mime="application/json",
                           use_container_width=True)
    with e2:
        st.download_button("⬇️ Download monthly projection (CSV)", data=monthly.to_csv(index=False).encode("utf-8"),
                           file_name="eyewear_monthly_projection.csv", mime="text/csv",
                           use_container_width=True)

    st.caption("Model limitations: demand ramp and seasonality are scenario inputs, not market forecasts. Cash flow is simplified and excludes receivable/payment settlement timing, VAT settlement timing, financing, inventory write-offs, refunds' processor-specific fee treatment, corporate-tax payment timing and detailed French tax. Replace assumptions with evidence before committing capital.")

    # International expansion and tax strategy: separate, editable scenario module.
    render_international_expansion_module()

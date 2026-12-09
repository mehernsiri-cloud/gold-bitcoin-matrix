"""GLORA roadmap seed and persistent product / P&L workspace."""
from __future__ import annotations

from datetime import date
import pandas as pd
import plotly.express as px
import streamlit as st

TASK_CATALOG = {
"P1": [
("Clarifier la proposition de valeur GLORA","Définir promesse, cible, positionnement accessible-premium et bénéfices différenciants.","Document de positionnement validé",3,"high","Strategy"),
("Définir les segments clients prioritaires UAE","Préciser profils, usages, attentes design, pouvoir d'achat et canaux.","2 à 3 personas documentés",3,"high","Market"),
("Valider le positionnement prix cible","Définir fourchettes de prix public et logique valeur / qualité / marge.","Price ladder validée",2,"high","Pricing"),
("Cartographier les concurrents UAE","Comparer marques, prix, styles, garanties, livraison et avis.","Benchmark concurrentiel",4,"medium","Market"),
("Définir le périmètre du lancement","Confirmer sunglasses first, collection réduite et critères de succès.","Périmètre du lancement validé",1,"high","Strategy"),
("Définir les KPI de pilotage","Fixer ventes, marge, CAC, retours, conversion, cash et temps fondateur.","KPI définis",2,"medium","Finance"),
("Construire le budget de lancement initial","Lister capital, coûts ponctuels, charges récurrentes et réserve.","Budget de référence",3,"critical","Finance"),
("Valider le modèle opérationnel low-touch","Décider ce qui est externalisé : fulfillment, support, contenu, ads, comptabilité.","Operating model et responsabilités",3,"high","Operations"),
],
"P2": [
("Shortlister factories et partenaires UAE","Comparer fabricants, distributeurs, stock disponible, personnalisation et délais.","Shortlist fournisseurs qualifiés",4,"high","Sourcing"),
("Finaliser le cahier des charges produit","Définir formes, matériaux, couleurs, verres, dimensions, logo et finitions.","Product specification pack",5,"high","Product"),
("Demander et suivre les échantillons","Obtenir prix, frais, délais, conditions et références des échantillons.","Échantillons commandés et évalués",2,"high","Sourcing"),
("Évaluer qualité et conformité des échantillons","Contrôler confort, charnières, verres, UV400, finitions et brief.","Grille qualité et décision par modèle",4,"critical","Quality"),
("Comparer MOQ et prix unitaires","Comparer paliers, outillage, personnalisation et conditions de paiement.","Comparatif coûts usine",3,"critical","Pricing"),
("Calculer le coût rendu UAE par modèle","Ajouter transport, assurance, douane, packaging, QC et manutention.","Landed cost par SKU",3,"critical","Pricing"),
("Valider packaging et accessoires GLORA","Définir étui, chiffon, boîte, carte, étiquettes et packaging expédition.","Packaging validé et chiffré",3,"medium","Product"),
("Sélectionner fournisseur principal et backup","Évaluer qualité, fiabilité, communication, capacité et conditions.","Supplier scorecard et choix",3,"critical","Sourcing"),
],
"P3": [
("Choisir la structure juridique UAE adaptée","Comparer zones, licences e-commerce, activités autorisées, visas et coûts.","Comparatif écrit et décision",4,"critical","Legal"),
("Obtenir une validation fiscale France–UAE","Faire confirmer résidence fiscale, direction effective, établissement stable et rémunération.","Avis écrit d'un conseil qualifié",4,"critical","Tax"),
("Valider TVA et obligations UAE","Vérifier seuils, enregistrement, facturation et ventes transfrontalières.","Matrice TVA par marché",3,"high","Tax"),
("Définir le flux bancaire et paiements","Comparer banque, compte multi-devises, PSP, frais et réserves.","Architecture bancaire validée",3,"high","Finance"),
("Budgéter création et renouvellement de société","Enregistrer licence, domiciliation, agent, comptabilité et renouvellement.","Coût total année 1 et récurrent",2,"high","Finance"),
("Préparer contrats fournisseurs et prestataires","Encadrer qualité, propriété intellectuelle, délais, retours et SLA.","Contrats / conditions relus",3,"high","Legal"),
("Définir garantie et politique de retours","Fixer délais, exclusions, défauts, remboursements et conformité consommateur.","Politique SAV validée",2,"high","Legal"),
("Formaliser le plan de trésorerie de lancement","Planifier apports, dépôts fournisseurs, stock, marketing et réserve cash.","Cash plan mensuel",3,"critical","Finance"),
],
"P4": [
("Choisir la plateforme e-commerce","Comparer Shopify et alternatives selon coûts, UAE, paiements et maintenance.","Plateforme sélectionnée",2,"high","E-commerce"),
("Réserver domaine et comptes de marque","Sécuriser domaine, emails professionnels et handles sociaux.","Actifs numériques détenus par GLORA",1,"high","Digital"),
("Construire storefront et navigation","Configurer thème, pages, collection, filtres, panier et mobile-first.","Boutique testable",6,"high","E-commerce"),
("Configurer paiements et devises","Activer moyens UAE, devise principale et contrôles antifraude.","Paiement test validé",3,"critical","Payments"),
("Configurer livraison et retours","Définir zones, tarifs, délais, suivi et intégration 3PL.","Shipping rules testées",3,"high","Logistics"),
("Installer analytics et tracking","Configurer analytics, pixels, consentement et événements e-commerce.","Événements testés",3,"high","Analytics"),
("Configurer CRM et support client","Créer inbox, FAQ, macros, suivi commandes et escalade humaine.","Workflow support opérationnel",3,"medium","Support"),
("Sécuriser accès et conformité web","MFA, gestion des accès, sauvegarde, cookies, privacy et CGV.","Checklist sécurité et conformité",2,"high","Security"),
],
"P5": [
("Finaliser identité visuelle GLORA","Valider logo, typographies, palette, règles d'utilisation et fichiers sources.","Brand guidelines livrées",4,"high","Brand"),
("Finaliser designs de la collection initiale","Verrouiller silhouettes, coloris, verres, dimensions et références SKU.","Collection initiale approuvée",4,"critical","Product"),
("Produire photos packshot des produits","Prévoir vues frontales, profil, détails, porté et visuels e-commerce.","Packshots HD par SKU",4,"high","Content"),
("Produire contenus lifestyle UAE","Créer contenus quotidiens et soft-sport adaptés au marché UAE.","Bibliothèque lifestyle exploitable",5,"high","Content"),
("Rédiger fiches produits et arguments","Préparer descriptions, matériaux, tailles, protection UV et entretien.","Fiches produits relues",3,"high","Content"),
("Préparer contenus réseaux sociaux","Construire calendrier éditorial, formats courts, UGC et templates.","Calendrier et 15 contenus prêts",4,"medium","Marketing"),
("Préparer assets publicitaires","Créer variantes créatives, messages, audiences et landing pages.","Ad creatives prêts",4,"medium","Marketing"),
("Valider droits d'utilisation des contenus","Obtenir cessions de droits, fichiers sources et autorisations modèles.","Droits documentés",1,"high","Legal"),
],
"P6": [
("Sélectionner le 3PL / fulfillment UAE","Comparer stockage, pick-pack, expédition, retours, SLA et frais.","3PL retenu et contrat validé",4,"critical","Logistics"),
("Définir le réapprovisionnement","Fixer stock minimum, lead time, seuil de commande et cash requis.","Reorder policy par SKU",2,"high","Inventory"),
("Mettre en place le contrôle qualité réception","Définir inspection, échantillonnage, défauts et quarantaine.","QC checklist et procédure",2,"high","Quality"),
("Automatiser commandes et notifications","Relier boutique, paiement, 3PL, tracking et emails transactionnels.","Commande test automatisée",4,"high","Automation"),
("Automatiser support client niveau 1","Créer FAQ, réponses standard, tri et escalade vers humain.","Support automatisé avec exceptions",4,"high","Automation"),
("Automatiser reporting ventes et finance","Consolider ventes, dépenses, marges, CAC, retours et stock.","Rapport hebdomadaire automatique",4,"high","Analytics"),
("Définir incidents et retours","Créer procédures colis perdus, défauts, remboursements et chargebacks.","SOP incidents et retours",3,"medium","Operations"),
("Tester le fonctionnement de bout en bout","Simuler achat, paiement, préparation, livraison, retour et remboursement.","Test opérationnel documenté",4,"critical","Operations"),
],
"P7": [
("Préparer le soft launch","Tester boutique et opérations avec trafic et commandes contrôlés.","Soft launch terminé",2,"high","Launch"),
("Valider le parcours client complet","Contrôler mobile, vitesse, paiement, emails, livraison et support.","Go-live checklist validée",2,"critical","Launch"),
("Lancer les campagnes marketing initiales","Déployer budget test, audiences et créas avec plafonds de dépense.","Campagnes actives et tracking vérifié",3,"high","Marketing"),
("Suivre les KPI de lancement","Observer commandes, conversion, CAC, marge, retours et incidents.","Dashboard de lancement renseigné",2,"high","Analytics"),
("Optimiser prix et campagnes sur données réelles","Couper sources non rentables et ajuster offre, prix et créas.","Plan d'optimisation documenté",3,"high","Growth"),
("Analyser retours clients et qualité","Regrouper avis, retours, défauts, demandes et motifs de remboursement.","Rapport voix du client",2,"medium","Quality"),
("Décider réassort ou ajustement de collection","Comparer ventes SKU, stock, marge et cash avant engagement.","Décision réassort documentée",2,"critical","Inventory"),
("Évaluer la charge réelle du fondateur","Mesurer heures/semaine, tâches récurrentes et possibilités d'externalisation.","Plan de réduction de charge",2,"high","Founder time"),
],
}

EXECUTION_MODE_LABELS = {
    "founder_one_off": "À faire par moi · one-off",
    "delegate_expert": "À déléguer · expert / agence",
    "automate": "À automatiser · agents IA / workflows",
    "founder_oversight": "Pilotage ponctuel · décision humaine",
}

def infer_execution_mode(title: str, category: str = "") -> str:
    text = f"{title} {category}".lower()
    if any(k in text for k in ["shoot", "photo", "packshot", "lifestyle", "vidéo", "video", "branding", "brand", "identité visuelle", "logo", "legal", "jurid", "tax", "fiscal", "contrat", "3pl", "fulfillment", "compliance"]):
        return "delegate_expert"
    if any(k in text for k in ["automatis", "notification", "reporting", "crm", "support client niveau 1", "analytics", "kpi de lancement", "contenus réseaux sociaux", "publication"]):
        return "automate"
    if any(k in text for k in ["suivre les kpi", "optimiser", "analyser retours", "réassort", "charge réelle", "incidents et retours"]):
        return "founder_oversight"
    if category in ("Brand", "Content", "Legal", "Tax", "Logistics"):
        return "delegate_expert"
    if category in ("Automation", "Analytics", "Support"):
        return "automate"
    return "founder_one_off"


def ensure_seed_tasks(client, project_id: str, phases: list[dict]) -> int:
    existing = client.table("tasks").select("template_code").eq("project_id", project_id).execute().data or []
    existing_codes = {r.get("template_code") for r in existing if r.get("template_code")}
    phase_by_code = {p.get("code"): p["id"] for p in phases}
    rows = []
    for phase_code, items in TASK_CATALOG.items():
        phase_id = phase_by_code.get(phase_code)
        if not phase_id:
            continue
        for index, item in enumerate(items, start=1):
            code = f"{phase_code}-{index:02d}"
            if code in existing_codes:
                continue
            title, description, deliverable, hours, priority, category = item
            rows.append({
                "project_id": project_id, "phase_id": phase_id, "template_code": code,
                "task_category": category, "title": title, "description": description,
                "objective": description, "deliverable": deliverable,
                "acceptance_criteria": f"Livrable disponible et validé : {deliverable}.",
                "estimated_hours": hours, "priority": priority, "status": "not_started",
                "execution_mode": infer_execution_mode(title, category),
            })
    if rows:
        client.table("tasks").insert(rows).execute()
    return len(rows)

def render_product_finance(client, project_id: str, suppliers: list[dict], expenses: list[dict], subscriptions: list[dict]):
    st.header("Product, Pricing & Business Financials")
    st.caption("Centralise les modèles GLORA, les coûts unitaires, le prix public et un P&L prévisionnel persistant. Les calculs restent dans la devise choisie, sans conversion implicite.")
    products = client.table("product_models").select("*").eq("project_id", project_id).order("created_at", desc=False).execute().data or []
    assumptions_rows = client.table("financial_assumptions").select("*").eq("project_id", project_id).limit(1).execute().data or []
    assumptions = assumptions_rows[0] if assumptions_rows else {}
    currency_options = ["AED"]
    with st.expander("＋ Ajouter / enregistrer un modèle produit", expanded=not bool(products)):
        with st.form("glora_product_model_form", clear_on_submit=True):
            c1,c2,c3 = st.columns(3)
            model_name = c1.text_input("Nom du modèle *", placeholder="Ex. GLORA Sculpted Rectangle")
            sku = c2.text_input("SKU / référence")
            product_type = c3.selectbox("Type", ["Sunglasses", "Optical glasses", "Accessories"])
            c4,c5,c6 = st.columns(3)
            supplier_ids = [""] + [s["id"] for s in suppliers]
            supplier_id = c4.selectbox("Fournisseur", supplier_ids, format_func=lambda x: "Non défini" if not x else next(s["name"] for s in suppliers if s["id"] == x))
            currency = c5.selectbox("Devise du modèle", currency_options, index=0)
            status = c6.selectbox("Statut", ["draft", "sampling", "approved", "production", "active", "discontinued"])
            st.markdown("**Coût unitaire et prix de vente**")
            c1,c2,c3,c4 = st.columns(4)
            factory = c1.number_input("Factory / paire", min_value=0.0, step=1.0)
            inbound = c2.number_input("Transport & import / paire", min_value=0.0, step=1.0)
            packaging = c3.number_input("Packaging / paire", min_value=0.0, step=1.0)
            other = c4.number_input("Autres coûts / paire", min_value=0.0, step=1.0)
            c1,c2,c3,c4 = st.columns(4)
            retail = c1.number_input("Prix public TTC", min_value=0.0, step=5.0)
            moq = c2.number_input("MOQ", min_value=0, step=50)
            units = c3.number_input("Ventes cibles / mois", min_value=0, step=10)
            vat = c4.number_input("TVA (%)", min_value=0.0, max_value=30.0, value=5.0, step=.5)
            c1,c2,c3 = st.columns(3)
            returns = c1.number_input("Retours / remboursements (%)", min_value=0.0, max_value=100.0, value=5.0, step=.5)
            payment = c2.number_input("Frais paiement (%)", min_value=0.0, max_value=30.0, value=2.5, step=.25)
            platform = c3.number_input("Frais plateforme (%)", min_value=0.0, max_value=30.0, value=0.0, step=.25)
            cac = st.number_input("Marketing / CAC par commande", min_value=0.0, step=1.0)
            notes = st.text_area("Notes, inclusions du devis, délais, hypothèses")
            if st.form_submit_button("Enregistrer le modèle", use_container_width=True):
                if model_name.strip():
                    client.table("product_models").insert({
                        "project_id": project_id, "model_name": model_name.strip(), "sku": sku,
                        "product_type": product_type, "supplier_id": supplier_id or None,
                        "currency": currency, "status": status, "factory_unit_cost": factory,
                        "inbound_unit_cost": inbound, "packaging_unit_cost": packaging,
                        "other_unit_cost": other, "retail_price": retail, "moq": int(moq),
                        "target_units_month": int(units), "vat_rate": vat, "returns_rate": returns,
                        "payment_fee_pct": payment, "platform_fee_pct": platform,
                        "marketing_cac": cac, "notes": notes,
                    }).execute()
                    st.success("Modèle produit enregistré dans Supabase.")
                    st.rerun()
                else:
                    st.error("Le nom du modèle est obligatoire.")

    if products:
        st.subheader("Catalogue produit & rentabilité unitaire")
        rows = []
        for p in products:
            landed = sum(float(p.get(k) or 0) for k in ["factory_unit_cost","inbound_unit_cost","packaging_unit_cost","other_unit_cost"])
            price = float(p.get("retail_price") or 0)
            net_price = price / (1 + float(p.get("vat_rate") or 0) / 100) if price else 0
            net_after_returns = net_price * (1 - float(p.get("returns_rate") or 0) / 100)
            selling_fees = net_price * (float(p.get("payment_fee_pct") or 0) + float(p.get("platform_fee_pct") or 0)) / 100
            contribution = net_after_returns - landed - selling_fees - float(p.get("marketing_cac") or 0)
            margin = contribution / net_after_returns * 100 if net_after_returns else 0
            rows.append({"Modèle":p["model_name"],"SKU":p.get("sku") or "—","Statut":p.get("status"),"Devise":p.get("currency"),"Coût rendu":landed,"Prix TTC":price,"Contribution / paire":contribution,"Marge contributive":margin,"MOQ":p.get("moq")})
        st.dataframe(pd.DataFrame(rows).style.format({"Coût rendu":"{:,.2f}","Prix TTC":"{:,.2f}","Contribution / paire":"{:,.2f}","Marge contributive":"{:.1f}%"}), use_container_width=True, hide_index=True)
        chosen = st.selectbox("Analyser un modèle", [p["id"] for p in products], format_func=lambda x: next(p["model_name"] for p in products if p["id"] == x))
        p = next(p for p in products if p["id"] == chosen)
        landed = sum(float(p.get(k) or 0) for k in ["factory_unit_cost","inbound_unit_cost","packaging_unit_cost","other_unit_cost"])
        price = float(p.get("retail_price") or 0)
        net = price / (1 + float(p.get("vat_rate") or 0)/100) if price else 0
        contribution = net * (1-float(p.get("returns_rate") or 0)/100) - landed - net*(float(p.get("payment_fee_pct") or 0)+float(p.get("platform_fee_pct") or 0))/100 - float(p.get("marketing_cac") or 0)
        m1,m2,m3,m4 = st.columns(4)
        m1.metric("Coût rendu / paire", f'{landed:,.2f} {p["currency"]}')
        m2.metric("Prix net HT", f'{net:,.2f} {p["currency"]}')
        m3.metric("Contribution / paire", f'{contribution:,.2f} {p["currency"]}')
        m4.metric("Marge contributive", f'{contribution/(net or 1)*100:.1f}%')
        if contribution <= 0:
            st.error("Ce prix / coût ne génère pas de contribution positive. Revoir prix, coût usine, logistique ou acquisition.")
        elif contribution < net * .25:
            st.warning("Marge contributive inférieure à 25% : marge de sécurité limitée.")
        else:
            st.success("Contribution unitaire positive. Valider les hypothèses avec les devis et ventes réelles.")
        with st.expander("✏️ Modifier les coûts, le prix ou le statut de ce modèle"):
            with st.form("glora_edit_product_model_form"):
                c1,c2,c3 = st.columns(3)
                edit_name = c1.text_input("Nom du modèle", value=p.get("model_name") or "")
                edit_sku = c2.text_input("SKU", value=p.get("sku") or "")
                edit_status = c3.selectbox("Statut", ["draft","sampling","approved","production","active","discontinued"], index=["draft","sampling","approved","production","active","discontinued"].index(p.get("status","draft")) if p.get("status","draft") in ["draft","sampling","approved","production","active","discontinued"] else 0)
                c1,c2,c3,c4 = st.columns(4)
                edit_factory = c1.number_input("Factory / paire", min_value=0.0, value=float(p.get("factory_unit_cost") or 0), step=1.0)
                edit_inbound = c2.number_input("Transport & import / paire", min_value=0.0, value=float(p.get("inbound_unit_cost") or 0), step=1.0)
                edit_packaging = c3.number_input("Packaging / paire", min_value=0.0, value=float(p.get("packaging_unit_cost") or 0), step=1.0)
                edit_other = c4.number_input("Autres coûts / paire", min_value=0.0, value=float(p.get("other_unit_cost") or 0), step=1.0)
                c1,c2,c3,c4 = st.columns(4)
                edit_retail = c1.number_input("Prix public TTC", min_value=0.0, value=float(p.get("retail_price") or 0), step=5.0)
                edit_moq = c2.number_input("MOQ", min_value=0, value=int(p.get("moq") or 0), step=50)
                edit_units = c3.number_input("Ventes cibles / mois", min_value=0, value=int(p.get("target_units_month") or 0), step=10)
                edit_vat = c4.number_input("TVA (%)", min_value=0.0, max_value=30.0, value=float(p.get("vat_rate") or 0), step=.5)
                c1,c2,c3,c4 = st.columns(4)
                edit_returns = c1.number_input("Retours (%)", min_value=0.0, max_value=100.0, value=float(p.get("returns_rate") or 0), step=.5)
                edit_payment = c2.number_input("Frais paiement (%)", min_value=0.0, max_value=30.0, value=float(p.get("payment_fee_pct") or 0), step=.25)
                edit_platform = c3.number_input("Frais plateforme (%)", min_value=0.0, max_value=30.0, value=float(p.get("platform_fee_pct") or 0), step=.25)
                edit_cac = c4.number_input("CAC / commande", min_value=0.0, value=float(p.get("marketing_cac") or 0), step=1.0)
                edit_notes = st.text_area("Notes", value=p.get("notes") or "")
                if st.form_submit_button("💾 Mettre à jour ce modèle", use_container_width=True):
                    client.table("product_models").update({
                        "model_name":edit_name.strip(),"sku":edit_sku,"status":edit_status,
                        "factory_unit_cost":edit_factory,"inbound_unit_cost":edit_inbound,
                        "packaging_unit_cost":edit_packaging,"other_unit_cost":edit_other,
                        "retail_price":edit_retail,"moq":int(edit_moq),"target_units_month":int(edit_units),
                        "vat_rate":edit_vat,"returns_rate":edit_returns,"payment_fee_pct":edit_payment,
                        "platform_fee_pct":edit_platform,"marketing_cac":edit_cac,"notes":edit_notes,
                    }).eq("id",p["id"]).execute()
                    st.success("Modèle mis à jour dans Supabase.")
                    st.rerun()
    else:
        st.info("Ajoute tes premiers modèles et prix usine pour commencer la comparaison de rentabilité.")

    st.divider()
    st.subheader("P&L prévisionnel & break-even")
    st.caption("Hypothèses modifiables et sauvegardées dans Supabase. Les dépenses et abonnements saisis dans les autres onglets restent disponibles comme références de coûts.")
    with st.form("glora_financial_assumptions_form"):
        c1,c2,c3 = st.columns(3)
        currency = c1.selectbox("Devise du P&L", currency_options, index=currency_options.index(assumptions.get("currency","AED")) if assumptions.get("currency") in currency_options else 0)
        monthly_units = c2.number_input("Ventes prévues / mois", min_value=0, value=int(assumptions.get("monthly_units",100)), step=10)
        months = c3.number_input("Horizon (mois)", min_value=3, max_value=36, value=int(assumptions.get("forecast_months",12)), step=1)
        c1,c2,c3 = st.columns(3)
        price = c1.number_input("Prix moyen TTC", min_value=0.0, value=float(assumptions.get("average_retail_price",0)), step=5.0)
        landed = c2.number_input("Coût rendu moyen / paire", min_value=0.0, value=float(assumptions.get("average_landed_cost",0)), step=1.0)
        fixed = c3.number_input("Autres charges fixes / mois (hors abonnements)", min_value=0.0, value=float(assumptions.get("monthly_fixed_costs",0)), step=50.0)
        c1,c2,c3 = st.columns(3)
        launch_costs = c1.number_input("Autres coûts de lancement (hors dépenses saisies)", min_value=0.0, value=float(assumptions.get("launch_setup_costs",0)), step=100.0)
        opening_cash = c2.number_input("Trésorerie initiale disponible", min_value=0.0, value=float(assumptions.get("opening_cash",0)), step=500.0)
        vat = c3.number_input("TVA moyenne (%)", min_value=0.0, max_value=30.0, value=float(assumptions.get("vat_rate",5)), step=.5)
        c1,c2,c3,c4 = st.columns(4)
        returns = c1.number_input("Retours (%)", min_value=0.0, max_value=100.0, value=float(assumptions.get("returns_rate",5)), step=.5)
        payment = c2.number_input("Frais paiement (%)", min_value=0.0, max_value=30.0, value=float(assumptions.get("payment_fee_pct",2.5)), step=.25)
        platform = c3.number_input("Frais plateforme (%)", min_value=0.0, max_value=30.0, value=float(assumptions.get("platform_fee_pct",0)), step=.25)
        cac = c4.number_input("Marketing / CAC par commande", min_value=0.0, value=float(assumptions.get("marketing_cac",0)), step=1.0)
        notes = st.text_area("Hypothèses et commentaires", value=assumptions.get("notes") or "")
        if st.form_submit_button("💾 Sauvegarder les hypothèses P&L", use_container_width=True):
            payload = {"project_id":project_id,"currency":currency,"monthly_units":int(monthly_units),
                "forecast_months":int(months),"average_retail_price":price,"average_landed_cost":landed,
                "monthly_fixed_costs":fixed,"launch_setup_costs":launch_costs,"opening_cash":opening_cash,
                "vat_rate":vat,"returns_rate":returns,"payment_fee_pct":payment,"platform_fee_pct":platform,"marketing_cac":cac,"notes":notes}
            if assumptions.get("id"):
                client.table("financial_assumptions").update(payload).eq("id",assumptions["id"]).execute()
            else:
                client.table("financial_assumptions").insert(payload).execute()
            st.success("Hypothèses sauvegardées dans Supabase.")
            st.rerun()

    if assumptions:
        a = assumptions
        price = float(a.get("average_retail_price") or 0)
        vat = float(a.get("vat_rate") or 0)
        net = price/(1+vat/100) if price else 0
        units = int(a.get("monthly_units") or 0)
        landed = float(a.get("average_landed_cost") or 0)
        returns = float(a.get("returns_rate") or 0)
        variable = landed + net*(float(a.get("payment_fee_pct") or 0)+float(a.get("platform_fee_pct") or 0))/100 + float(a.get("marketing_cac") or 0)
        net_revenue_per_unit = net*(1-returns/100)
        contribution = net_revenue_per_unit-variable
        cur = a.get("currency","AED")
        subscription_monthly = sum(
            float(x.get("amount") or 0) / (12 if x.get("billing_frequency") == "yearly" else 3 if x.get("billing_frequency") == "quarterly" else 1)
            for x in subscriptions
            if x.get("status") == "active" and x.get("currency") == cur and x.get("billing_frequency") in ("monthly","quarterly","yearly")
        )
        recorded_oneoff = sum(float(x.get("amount") or 0) for x in expenses if x.get("expense_type") == "one_time" and x.get("currency") == cur)
        fixed = float(a.get("monthly_fixed_costs") or 0) + subscription_monthly
        monthly_contribution = contribution*units
        monthly_ebitda = monthly_contribution-fixed
        break_even = fixed/contribution if contribution>0 else None
        launch = float(a.get("launch_setup_costs") or 0) + recorded_oneoff
        opening_cash = float(a.get("opening_cash") or 0)
        horizon = int(a.get("forecast_months") or 12)
        m1,m2,m3,m4 = st.columns(4)
        m1.metric("CA mensuel TTC", f"{price*units:,.0f} {cur}")
        m2.metric("Contribution / mois", f"{monthly_contribution:,.0f} {cur}", f"{contribution:,.2f} / paire")
        m3.metric("Résultat opérationnel mensuel", f"{monthly_ebitda:,.0f} {cur}")
        m4.metric("Break-even", f"{break_even:,.0f} paires/mois" if break_even is not None else "Non atteint")
        s1,s2,s3 = st.columns(3)
        s1.metric("Abonnements actifs intégrés / mois", f"{subscription_monthly:,.0f} {cur}")
        s2.metric("Dépenses ponctuelles intégrées", f"{recorded_oneoff:,.0f} {cur}")
        s3.metric("Charges fixes totales / mois", f"{fixed:,.0f} {cur}")
        if contribution <= 0:
            st.error("Chaque vente détruit de la valeur dans ce scénario. Ajuster le prix, les coûts ou le CAC.")
        elif monthly_ebitda < 0:
            st.warning("Le volume prévu ne couvre pas encore les charges fixes.")
        else:
            st.success("Le scénario couvre les charges fixes avant coûts de lancement et impôts.")
        monthly_rows=[]
        cash=opening_cash-launch
        for month in range(1,horizon+1):
            revenue=price*units
            operating=monthly_ebitda
            cash += operating
            monthly_rows.append({"Mois":f"M{month}","Chiffre d'affaires TTC":revenue,"Résultat opérationnel":operating,"Trésorerie estimée":cash})
        forecast=pd.DataFrame(monthly_rows)
        st.plotly_chart(px.line(forecast,x="Mois",y=["Chiffre d'affaires TTC","Résultat opérationnel","Trésorerie estimée"],markers=True,title="Projection financière mensuelle"),use_container_width=True)
        st.dataframe(forecast.style.format({"Chiffre d'affaires TTC":"{:,.0f}","Résultat opérationnel":"{:,.0f}","Trésorerie estimée":"{:,.0f}"}),use_container_width=True,hide_index=True)
        st.caption("Le P&L intègre automatiquement les abonnements actifs et dépenses ponctuelles déjà enregistrés dans la même devise. Les autres charges fixes et coûts de lancement se saisissent ici. Modèle indicatif : hors impôt sur les sociétés, frais financiers, variations de stock, délais d'encaissement et amortissements.")

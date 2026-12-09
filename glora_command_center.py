"""GLORA Command Center — persistent project cockpit powered by Supabase."""
from __future__ import annotations

from datetime import date, datetime
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from supabase import create_client
from glora_business_modules import TASK_CATALOG, ensure_seed_tasks, render_product_finance, infer_execution_mode, EXECUTION_MODE_LABELS

PROJECT_SLUG = "glora"
PHASE_COLORS = ["#6C63FF", "#20BFA9", "#F5A623", "#E76F8A", "#4299E1", "#8B5CF6", "#16A085"]
STATUS_LABELS = {
    "not_started": "À démarrer", "in_progress": "En cours", "waiting": "En attente",
    "blocked": "Bloqué", "completed": "Terminé", "cancelled": "Annulé",
    "received": "Reçu", "requested": "Demandé", "under_review": "À analyser",
    "negotiating": "Négociation", "accepted": "Accepté", "rejected": "Refusé",
    "expired": "Expiré", "active": "Actif", "paused": "En pause",
    "to_decide": "À décider", "decided": "Décidé", "revisited": "À revoir",
}

def _client():
    try:
        cfg = st.secrets
        url = cfg.get("SUPABASE_URL", "")
        key = cfg.get("SUPABASE_SECRET_KEY", "") or cfg.get("SUPABASE_SERVICE_ROLE_KEY", "")
        if not url or not key:
            return None, "Configuration manquante : ajoute SUPABASE_URL et SUPABASE_SECRET_KEY dans Streamlit Secrets."
        return create_client(str(url), str(key)), None
    except Exception as exc:
        return None, f"Connexion Supabase indisponible : {exc}"

def _rows(client, table: str, project_id: str | None = None, order: str = "created_at"):
    q = client.table(table).select("*")
    if project_id:
        q = q.eq("project_id", project_id)
    try:
        result = q.order(order, desc=True).execute()
        return result.data or []
    except Exception as exc:
        st.warning(f"Lecture {table} : {exc}")
        return []

def _money(value: Any, currency: str = "AED") -> str:
    try:
        return f"{float(value):,.0f} {currency}"
    except (TypeError, ValueError):
        return "—"

def _inject_style():
    st.markdown("""
    <style>
    .block-container{width:100%;max-width:none;padding-top:1.35rem;padding-bottom:2rem;padding-left:clamp(1rem,2.2vw,2.25rem);padding-right:clamp(1rem,2.2vw,2.25rem)}
    [data-testid="stMetric"]{background:linear-gradient(135deg,#fff 0%,#f4f7ff 100%);border:1px solid #e8eaf5;padding:13px 15px;border-radius:15px;box-shadow:0 3px 12px rgba(37,45,90,.045)}
    [data-testid="stMetricLabel"]{font-size:.78rem;color:#69728a}
    [data-testid="stMetricValue"]{font-size:1.45rem;font-weight:750;color:#202744}
    div[data-testid="stTabs"] button{font-weight:650}
    .glora-hero{padding:21px 24px;border-radius:20px;background:linear-gradient(110deg,#28234f 0%,#5147a7 48%,#20a995 100%);color:white;margin-bottom:16px}
    .glora-hero h2{color:white;margin:0;font-size:1.65rem}
    .glora-hero p{color:#e8eaff;margin:.35rem 0 0 0}
    .phase-card{padding:13px 15px;border-radius:14px;background:#fff;border:1px solid #e9ebf4;margin-bottom:8px}
    .small-muted{font-size:.82rem;color:#737b90}
    </style>
    """, unsafe_allow_html=True)

def _progress(df: pd.DataFrame) -> float:
    if df.empty:
        return 0.0
    done = (df["status"] == "completed").sum()
    return float(done / len(df) * 100)

def _quote_score(q: dict, supplier: dict | None = None) -> tuple[int, dict]:
    """Indicative score based on information explicitly recorded in a quote."""
    scope=(q.get("scope") or "").lower()
    assumptions=(q.get("assumptions") or "").lower()
    notes=(q.get("notes") or "").lower()
    txt=" ".join([scope,assumptions,notes])
    completeness=min(20,5+(7 if len(scope)>100 else 3 if scope else 0)+(5 if assumptions else 0)+(3 if notes else 0))
    clarity=min(20,5+sum(3 for w in ["included","includes","pcs","unit","product","shopify","logo","design","production","campaign","content","sample","mold","moule"] if w in txt))
    price=8 if q.get("amount") is not None else 0
    if q.get("quote_type") in ("unit_price","recurring") or q.get("billing_frequency") in ("per_unit","monthly","per_order"): price+=7
    if any(w in txt for w in ["excluding","excluded","not included","extra","additional","exclu","non inclus","supplément"]): price+=5
    price=min(20,price)
    delivery=min(15,5+sum(3 for w in ["day","week","lead time","delivery","délai","jours","semaine","roadmap","support","sla"] if w in txt))
    terms=min(15,5+sum(2 for w in ["payment","deposit","balance","refund","cancel","cancellation","ownership","rights","warranty","paiement","acompte","rembours"] if w in txt))
    fit=min(10,5+sum(1 for w in ["eyewear","sunglasses","glasses","lunettes","uae","shopify","fulfillment","e-commerce"] if w in txt))
    d={"Clarté du périmètre":(clarity,20),"Complétude du devis":(completeness,20),"Lisibilité du prix":(price,20),"Délais & exécution":(delivery,15),"Conditions commerciales":(terms,15),"Adéquation GLORA":(fit,10)}
    return sum(v[0] for v in d.values()),d


def render_glora_command_center():
    _inject_style()
    st.markdown('<div class="glora-hero"><h2>GLORA · Business Command Center</h2><p>One cockpit to plan, decide, track costs and protect your founder time.</p></div>', unsafe_allow_html=True)
    client, error = _client()
    if error:
        st.error(error)
        st.info("Ajoute les secrets dans Streamlit Cloud → Manage app → Settings → Secrets. La clé secrète reste côté serveur, jamais dans GitHub.")
        st.code('SUPABASE_URL = "https://YOUR_PROJECT.supabase.co"\nSUPABASE_SECRET_KEY = "sb_secret_..."', language="toml")
        return

    projects = client.table("projects").select("*").eq("slug", PROJECT_SLUG).limit(1).execute().data or []
    if not projects:
        st.error("Projet GLORA introuvable dans Supabase. Vérifie le seed du projet.")
        return
    project = projects[0]
    pid = project["id"]
    phases = _rows(client, "phases", pid, "position")
    phases = sorted(phases, key=lambda x: x.get("position", 0))
    seeded_tasks = ensure_seed_tasks(client, pid, phases)
    if seeded_tasks:
        st.success(f"Catalogue GLORA initialisé : {seeded_tasks} tâches prédéfinies ajoutées à la base de données.")
    tasks = _rows(client, "tasks", pid)
    suppliers = _rows(client, "suppliers", pid)
    quotes = _rows(client, "supplier_quotes", pid)
    expenses = _rows(client, "expenses", pid, "expense_date")
    subscriptions = _rows(client, "subscriptions", pid)
    time_entries = _rows(client, "time_entries", pid, "entry_date")
    decisions = _rows(client, "decisions", pid)
    ideas = _rows(client, "ideas", pid)

    task_df = pd.DataFrame(tasks)
    quote_df = pd.DataFrame(quotes)
    expense_df = pd.DataFrame(expenses)
    time_df = pd.DataFrame(time_entries)
    subscription_df = pd.DataFrame(subscriptions)
    phase_df = pd.DataFrame(phases)

    total_tasks = len(tasks)
    completed = sum(1 for t in tasks if t.get("status") == "completed")
    overdue = sum(1 for t in tasks if t.get("due_date") and t.get("due_date") < date.today().isoformat() and t.get("status") not in ("completed", "cancelled"))
    hours = sum(float(x.get("duration_minutes") or 0) for x in time_entries) / 60
    oneoff = sum(float(x.get("amount") or 0) for x in expenses if x.get("expense_type") == "one_time" and x.get("currency") == "AED")
    monthly_subs = sum(float(x.get("amount") or 0) / (12 if x.get("billing_frequency") == "yearly" else 3 if x.get("billing_frequency") == "quarterly" else 1 if x.get("billing_frequency") == "monthly" else 1) for x in subscriptions if x.get("status") == "active" and x.get("currency") == "AED")
    quote_received = sum(1 for x in quotes if x.get("status") in ("received", "under_review", "negotiating", "accepted"))
    progress = _progress(task_df)

    st.caption(f"Workspace · {project.get('name','GLORA')} · {len(phases)} phases · Supabase connected")
    k = st.columns(5)
    k[0].metric("Roadmap progress", f"{progress:.0f}%", f"{completed}/{total_tasks} tâches")
    k[1].metric("Prestataires", len(suppliers), f"{quote_received} devis reçus / suivis")
    k[2].metric("Dépenses ponctuelles", _money(oneoff))
    k[3].metric("Charges mensuelles", _money(monthly_subs))
    k[4].metric("Temps investi", f"{hours:.1f} h", f"{overdue} tâche(s) en retard" if overdue else "Aucun retard détecté")

    tabs = st.tabs(["✨ Vue d'ensemble", "🗺️ Roadmap 7 phases", "✅ Tâches & temps", "🤝 Devis & prestataires", "💸 Finance", "🧠 Décisions & idées", "🕶️ Product & P&L", "⚙️ Mode opératoire"])

    with tabs[0]:
        left, right = st.columns([1.35, 1])
        with left:
            st.subheader("Avancement des 7 phases")
            if phases:
                for i, phase in enumerate(phases):
                    phase_tasks = [t for t in tasks if t.get("phase_id") == phase["id"]]
                    pct = _progress(pd.DataFrame(phase_tasks))
                    color = PHASE_COLORS[i % len(PHASE_COLORS)]
                    label = STATUS_LABELS.get(phase.get("status"), phase.get("status", "À démarrer"))
                    st.markdown(f'<div class="phase-card"><div style="display:flex;justify-content:space-between;gap:12px"><b style="color:{color}">{i+1:02d} · {phase["name"]}</b><span class="small-muted">{label} · {pct:.0f}%</span></div></div>', unsafe_allow_html=True)
                    st.progress(int(pct))
            else:
                st.info("Les phases de lancement apparaîtront ici.")
        with right:
            st.subheader("Répartition des tâches")
            if tasks:
                counts = task_df["status"].value_counts().rename_axis("Statut").reset_index(name="Nombre")
                counts["Statut"] = counts["Statut"].map(lambda x: STATUS_LABELS.get(x, x))
                fig = px.pie(counts, names="Statut", values="Nombre", hole=.68,
                             color_discrete_sequence=["#20BFA9","#6C63FF","#F5A623","#E76F8A","#4299E1","#B9C1D5"])
                fig.update_layout(height=280, margin=dict(t=10,b=10,l=5,r=5), showlegend=True)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Aucune tâche enregistrée. Commence par alimenter la roadmap.")
            st.subheader("À surveiller")
            st.metric("Décisions en attente", sum(1 for x in decisions if x.get("status") == "to_decide"))
            st.metric("Devis à comparer", sum(1 for x in quotes if x.get("status") in ("received", "under_review", "negotiating")))
            st.metric("Idées capturées", len(ideas))
        st.subheader("Prochaines tâches prioritaires")
        upcoming = [t for t in tasks if t.get("status") not in ("completed", "cancelled")]
        upcoming.sort(key=lambda t: ({"critical":0,"high":1,"medium":2,"low":3}.get(t.get("priority"),2), t.get("due_date") or "9999"))
        if upcoming:
            st.dataframe(pd.DataFrame([{"Tâche":t.get("title"),"Phase":next((p["name"] for p in phases if p["id"]==t.get("phase_id")),"—"),"Priorité":t.get("priority"),"Statut":STATUS_LABELS.get(t.get("status"),t.get("status")),"Échéance":t.get("due_date") or "—"} for t in upcoming[:8]]), use_container_width=True, hide_index=True)
        else:
            st.info("Aucune tâche prioritaire pour le moment.")

    with tabs[1]:
        st.subheader("Roadmap de lancement · les 7 étapes")
        st.caption("Structure initiale du lancement GLORA. Les dates, statuts et tâches seront affinés à mesure que tu reçois les offres.")
        for i, phase in enumerate(phases):
            phase_tasks = [t for t in tasks if t.get("phase_id") == phase["id"]]
            pct = _progress(pd.DataFrame(phase_tasks))
            with st.container(border=True):
                a, b = st.columns([4,1])
                a.markdown(f"**{i+1}. {phase['name']}**")
                a.caption(phase.get("description") or "")
                b.metric("Progression", f"{pct:.0f}%")
                st.progress(int(pct))
                if phase_tasks:
                    detail_rows = [{
                        "Tâche": t.get("title"),
                        "Catégorie": t.get("task_category") or "—",
                        "Objectif": t.get("objective") or t.get("description") or "—",
                        "Livrable attendu": t.get("deliverable") or "—",
                        "Critère de validation": t.get("acceptance_criteria") or "—",
                        "Priorité": t.get("priority"),
                        "Statut": STATUS_LABELS.get(t.get("status"), t.get("status")),
                        "Temps estimé (h)": t.get("estimated_hours"),
                        "Échéance": t.get("due_date") or "—",
                    } for t in phase_tasks]
                    st.dataframe(pd.DataFrame(detail_rows), use_container_width=True, hide_index=True)
                with st.expander("Modifier la phase"):
                    with st.form(f"phase_{phase['id']}"):
                        phase_status = st.selectbox("Statut", ["not_started","in_progress","completed","blocked"], index=["not_started","in_progress","completed","blocked"].index(phase.get("status","not_started")))
                        start = st.date_input("Date de début", value=date.fromisoformat(phase["start_date"]) if phase.get("start_date") else None, key=f"ps_{phase['id']}")
                        target = st.date_input("Date cible", value=date.fromisoformat(phase["target_date"]) if phase.get("target_date") else None, key=f"pt_{phase['id']}")
                        if st.form_submit_button("Enregistrer la phase"):
                            client.table("phases").update({"status":phase_status,"start_date":start.isoformat() if start else None,"target_date":target.isoformat() if target else None}).eq("id",phase["id"]).execute()
                            st.success("Phase mise à jour."); st.rerun()

        st.markdown("#### Ajouter une tâche à une phase")
        phase_id = st.selectbox("Phase", options=[p["id"] for p in phases], format_func=lambda x: next(p["name"] for p in phases if p["id"]==x), key="roadmap_new_task_phase")
        phase_code = next((p.get("code") for p in phases if p["id"] == phase_id), None)
        templates = TASK_CATALOG.get(phase_code, [])
        template_labels = ["— Choisir une tâche prédéfinie —"] + [item[0] for item in templates] + ["＋ Autre tâche personnalisée"]
        selected_template = st.selectbox("Tâche proposée pour cette phase", template_labels, key="roadmap_new_task_template")
        template = next((item for item in templates if item[0] == selected_template), None)
        custom_task = selected_template == "＋ Autre tâche personnalisée"
        with st.form("new_glora_task", clear_on_submit=True):
            title = st.text_input("Intitulé personnalisé *", placeholder="Saisir une tâche complémentaire") if custom_task else selected_template if template else ""
            c1,c2,c3 = st.columns(3)
            priority = c1.selectbox("Priorité",["low","medium","high","critical"],index=["low","medium","high","critical"].index(template[4]) if template else 2)
            status = c2.selectbox("Statut",["not_started","in_progress","waiting","blocked","completed"])
            due = c3.date_input("Échéance",value=None)
            description = st.text_area("Description / résultat attendu", value=template[1] if template else "")
            estimated = st.number_input("Temps estimé (heures)", min_value=0.0, value=float(template[3]) if template else 0.0, step=.5)
            if st.form_submit_button("＋ Ajouter la tâche", use_container_width=True):
                if title.strip():
                    payload = {"project_id":pid,"phase_id":phase_id,"title":title.strip(),"description":description,"priority":priority,"status":status,"due_date":due.isoformat() if due else None,"estimated_hours":estimated,"execution_mode":infer_execution_mode(title, template[5] if template else "")}
                    if template:
                        template_index = templates.index(template) + 1
                        payload.update({"template_code":f"{phase_code}-{template_index:02d}","task_category":template[5],"objective":template[1],"deliverable":template[2],"acceptance_criteria":f"Livrable disponible et validé : {template[2]}."})
                    existing_template = next((t for t in tasks if template and t.get("template_code") == payload.get("template_code")), None)
                    if existing_template:
                        client.table("tasks").update({"description":description,"objective":payload.get("objective",description),"deliverable":payload.get("deliverable"),"acceptance_criteria":payload.get("acceptance_criteria"),"priority":priority,"status":status,"estimated_hours":estimated,"due_date":due.isoformat() if due else None,"execution_mode":infer_execution_mode(title, template[5] if template else "")}).eq("id",existing_template["id"]).execute()
                        st.success("Tâche prédéfinie déjà présente : ses informations ont été mises à jour, sans créer de doublon.")
                    else:
                        client.table("tasks").insert(payload).execute()
                        st.success("Tâche ajoutée à la roadmap.")
                    st.rerun()
                else: st.error("Choisis une tâche prédéfinie ou saisis un intitulé personnalisé.")

    with tabs[2]:
        st.subheader("Tâches, charge de travail et temps fondateur")
        with st.expander("＋ Nouvelle tâche", expanded=False):
            phase_id = st.selectbox("Phase associée", [p["id"] for p in phases], format_func=lambda x: next(p["name"] for p in phases if p["id"]==x), key="tasks_tab_new_phase")
            phase_code = next((p.get("code") for p in phases if p["id"] == phase_id), None)
            templates = TASK_CATALOG.get(phase_code, [])
            template_labels = ["— Choisir une tâche prédéfinie —"] + [item[0] for item in templates] + ["＋ Autre tâche personnalisée"]
            selected_template = st.selectbox("Catalogue de tâches pour cette phase", template_labels, key="tasks_tab_new_template")
            template = next((item for item in templates if item[0] == selected_template), None)
            custom_task = selected_template == "＋ Autre tâche personnalisée"
            with st.form("task_add_detail", clear_on_submit=True):
                title = st.text_input("Intitulé personnalisé *", placeholder="Saisir une tâche complémentaire") if custom_task else selected_template if template else ""
                c1,c2,c3 = st.columns(3)
                priority = c1.selectbox("Priorité",["low","medium","high","critical"],index=["low","medium","high","critical"].index(template[4]) if template else 2)
                estimated = c2.number_input("Temps estimé (heures)",min_value=0.0,value=float(template[3]) if template else 0.0,step=.5)
                due = c3.date_input("Date cible",value=None,key="task_detail_due")
                desc = st.text_area("Description, objectif et livrable",value=template[1] if template else "")
                if st.form_submit_button("Enregistrer la tâche"):
                    if title.strip():
                        payload = {"project_id":pid,"phase_id":phase_id,"title":title.strip(),"description":desc,"priority":priority,"estimated_hours":estimated,"due_date":due.isoformat() if due else None,"execution_mode":infer_execution_mode(title, template[5] if template else "")}
                        if template:
                            template_index = templates.index(template) + 1
                            payload.update({"template_code":f"{phase_code}-{template_index:02d}","task_category":template[5],"objective":template[1],"deliverable":template[2],"acceptance_criteria":f"Livrable disponible et validé : {template[2]}."})
                        existing_template = next((t for t in tasks if template and t.get("template_code") == payload.get("template_code")), None)
                        if existing_template:
                            client.table("tasks").update({"description":desc,"objective":payload.get("objective",desc),"deliverable":payload.get("deliverable"),"acceptance_criteria":payload.get("acceptance_criteria"),"priority":priority,"estimated_hours":estimated,"due_date":due.isoformat() if due else None,"execution_mode":infer_execution_mode(title, template[5] if template else "")}).eq("id",existing_template["id"]).execute()
                            st.success("Tâche prédéfinie déjà présente : ses informations ont été mises à jour, sans créer de doublon.")
                        else:
                            client.table("tasks").insert(payload).execute()
                            st.success("Tâche ajoutée à la roadmap.")
                        st.rerun()
                    else:
                        st.error("Choisis une tâche prédéfinie ou saisis un intitulé personnalisé.")
        if tasks:
            task_view = pd.DataFrame([{"Tâche":t.get("title"),"Phase":next((p["name"] for p in phases if p["id"]==t.get("phase_id")),"—"),"Priorité":t.get("priority"),"Statut":STATUS_LABELS.get(t.get("status"),t.get("status")),"Heures prévues":t.get("estimated_hours"),"Échéance":t.get("due_date")} for t in tasks])
            st.dataframe(task_view,use_container_width=True,hide_index=True)
            with st.expander("Mettre à jour un statut"):
                selected = st.selectbox("Tâche", [t["id"] for t in tasks], format_func=lambda x: next(t["title"] for t in tasks if t["id"]==x))
                new_status = st.selectbox("Nouveau statut",["not_started","in_progress","waiting","blocked","completed","cancelled"])
                if st.button("Mettre à jour le statut"):
                    client.table("tasks").update({"status":new_status,"completed_at":datetime.now().isoformat() if new_status=="completed" else None}).eq("id",selected).execute()
                    st.success("Statut actualisé."); st.rerun()
        st.markdown("#### Saisir du temps passé")
        with st.form("time_entry_form", clear_on_submit=True):
            activity = st.text_input("Activité *",placeholder="Ex. Analyse du devis factory")
            task_options = [""] + [t["id"] for t in tasks]
            task_id = st.selectbox("Tâche liée (facultatif)",task_options,format_func=lambda x: "Aucune" if not x else next(t["title"] for t in tasks if t["id"]==x))
            c1,c2 = st.columns(2)
            duration = c1.number_input("Durée (minutes)",min_value=1,value=60,step=15)
            entry_date = c2.date_input("Date",value=date.today())
            if st.form_submit_button("＋ Enregistrer le temps"):
                if activity.strip():
                    client.table("time_entries").insert({"project_id":pid,"task_id":task_id or None,"activity":activity.strip(),"duration_minutes":int(duration),"entry_date":entry_date.isoformat()}).execute()
                    st.success("Temps enregistré."); st.rerun()
        if time_entries:
            td = pd.DataFrame(time_entries)
            td["entry_date"] = pd.to_datetime(td["entry_date"],errors="coerce")
            td["heures"] = td["duration_minutes"].astype(float)/60
            chart = td.groupby(td["entry_date"].dt.to_period("W").astype(str),as_index=False)["heures"].sum()
            fig=px.bar(chart,x="entry_date",y="heures",title="Temps investi par semaine",color="heures",color_continuous_scale=["#B8B4FF","#6C63FF"])
            fig.update_layout(height=280,showlegend=False)
            st.plotly_chart(fig,use_container_width=True)

    with tabs[3]:
        st.subheader("Factory, marketing agencies & providers")
        st.caption("Centralise les offres reçues. Distingue les coûts ponctuels, récurrents, unitaires et les commissions.")
        with st.expander("＋ Ajouter un prestataire",expanded=False):
            with st.form("supplier_form",clear_on_submit=True):
                name=st.text_input("Nom du prestataire / factory *")
                c1,c2=st.columns(2)
                category=c1.selectbox("Catégorie",["Factory / fabricant","Marketing & contenu","Branding / design","Logistique / 3PL","E-commerce / Shopify","Juridique / comptabilité","Partenaire UAE","Autre"])
                country=c2.text_input("Pays",value="China")
                contact=st.text_input("Contact / interlocuteur")
                email=st.text_input("Email")
                website=st.text_input("Site web")
                notes=st.text_area("Notes")
                if st.form_submit_button("Enregistrer le prestataire"):
                    if name.strip():
                        client.table("suppliers").insert({"project_id":pid,"name":name.strip(),"service_category":category,"country":country,"contact_name":contact,"email":email,"website":website,"notes":notes}).execute()
                        st.success("Prestataire ajouté."); st.rerun()
                    else: st.error("Indique un nom.")
        with st.expander("＋ Enregistrer un devis / pricing",expanded=True):
            with st.form("quote_form",clear_on_submit=True):
                title=st.text_input("Intitulé du devis *",placeholder="Ex. DM-027 · 500 pcs · personnalisation")
                supplier_options=[""]+[s["id"] for s in suppliers]
                supplier_id=st.selectbox("Prestataire",supplier_options,format_func=lambda x:"Sélectionner…" if not x else next(s["name"] for s in suppliers if s["id"]==x))
                c1,c2,c3=st.columns(3)
                amount=c1.number_input("Montant",min_value=0.0,step=50.0)
                currency=c2.selectbox("Devise",["AED"])
                quote_type=c3.selectbox("Nature",["one_time","recurring","unit_price","commission","other"])
                c4,c5=st.columns(2)
                frequency=c4.selectbox("Facturation",["one_time","monthly","quarterly","yearly","per_order","per_unit","other"])
                quote_status=c5.selectbox("Statut",["received","under_review","negotiating","accepted","rejected"])
                scope=st.text_area("Périmètre inclus / quantité / MOQ")
                notes=st.text_area("Conditions, délais, exclusions et remarques")
                if st.form_submit_button("＋ Enregistrer le devis",use_container_width=True):
                    if title.strip():
                        client.table("supplier_quotes").insert({"project_id":pid,"supplier_id":supplier_id or None,"title":title.strip(),"amount":amount,"currency":currency,"quote_type":quote_type,"billing_frequency":frequency,"status":quote_status,"scope":scope,"notes":notes,"received_date":date.today().isoformat()}).execute()
                        st.success("Devis enregistré."); st.rerun()
                    else: st.error("L'intitulé du devis est obligatoire.")
        if quotes:
            st.markdown("#### Coût annuel par offre · décomposition négociable")
            st.caption("Coûts annualisés sur 12 mois au tarif communiqué. Les tarifs « à partir de » restent indicatifs; aucune ventilation non fournie par le prestataire n’est inventée.")
            try:
                component_rows = client.table("supplier_quote_components").select("*").eq("project_id", pid).execute().data or []
            except Exception as exc:
                component_rows = []
                st.warning(f"Impossible de charger le détail des composants : {exc}")
            annual_rows = []
            for q in quotes:
                sup = next((s.get("name") for s in suppliers if s["id"] == q.get("supplier_id")), "—")
                parts = [x for x in component_rows if x.get("quote_id") == q.get("id") and x.get("included", True)]
                oneoff_total = sum(float(x.get("amount") or 0) for x in parts if x.get("billing_frequency") == "one_time")
                monthly_total = sum(float(x.get("amount") or 0) for x in parts if x.get("billing_frequency") == "monthly")
                annual_recurring = monthly_total * 12
                priced_parts_for_cost = [x for x in parts if x.get("amount") is not None and float(x.get("amount") or 0) > 0]
                if priced_parts_for_cost:
                    annual_rows.append({"Prestataire":sup,"Offre":q.get("title"),"One-off":oneoff_total,"Récurrent / mois":monthly_total,"Récurrent / an":annual_recurring,"Année 1":oneoff_total+annual_recurring,"Devise":"AED"})
                elif q.get("amount") is not None:
                    freq=q.get("billing_frequency")
                    oneoff=float(q.get("amount") or 0) if freq in (None,"one_time") else 0
                    monthly=float(q.get("amount") or 0) if freq=="monthly" else 0
                    annual_rows.append({"Prestataire":sup,"Offre":q.get("title"),"One-off":oneoff,"Récurrent / mois":monthly,"Récurrent / an":monthly*12,"Année 1":oneoff+monthly*12,"Devise":q.get("currency","AED")})
            if annual_rows:
                annual_df=pd.DataFrame(annual_rows)
                st.dataframe(annual_df.style.format({"One-off":"{:,.0f}","Récurrent / mois":"{:,.0f}","Récurrent / an":"{:,.0f}","Année 1":"{:,.0f}"}),use_container_width=True,hide_index=True)

            st.markdown("#### Composition visuelle de tous les devis")
            st.caption("Un camembert est généré automatiquement pour chaque offre. Les montants connus sont ventilés par composant ; les prestations incluses sans prix individuel sont listées à côté et ne sont jamais réparties artificiellement.")
            for start in range(0, len(quotes), 2):
                chart_cols = st.columns(2)
                for col, q in zip(chart_cols, quotes[start:start+2]):
                    with col:
                        sup_name = next((s.get("name") for s in suppliers if s["id"] == q.get("supplier_id")), "Prestataire non renseigné")
                        parts = [x for x in component_rows if x.get("quote_id") == q.get("id") and x.get("included", True)]
                        priced_parts = [x for x in parts if x.get("amount") is not None and float(x.get("amount") or 0) > 0]
                        unpriced_parts = [x for x in parts if x.get("amount") is None or float(x.get("amount") or 0) <= 0]
                        st.markdown(f"**{sup_name} · {q.get('title','Offre')}**")
                        component_sum = sum(float(x.get("amount") or 0) for x in priced_parts)
                        quote_total = float(q.get("amount") or 0) if q.get("amount") is not None else None
                        is_single_global_price = len(priced_parts) == 1 and quote_total is not None and abs(component_sum - quote_total) < 0.01
                        if priced_parts and not is_single_global_price:
                            pie_df = pd.DataFrame([{"Composant": x.get("component_name") or "Composant", "Montant": float(x.get("amount"))} for x in priced_parts])
                            pie = px.pie(pie_df, names="Composant", values="Montant", hole=0.42, title="Répartition des montants connus")
                            pie.update_traces(textposition="inside", texttemplate="%{percent}")
                            pie.update_layout(height=310, margin=dict(l=8,r=8,t=48,b=8), legend_title_text="")
                            st.plotly_chart(pie, use_container_width=True, key=f"quote_pie_{q.get('id')}")
                            st.caption("Total ventilé : {:,.0f} AED · fréquence : {}".format(component_sum, ", ".join(sorted(set(x.get("billing_frequency","non précisée") for x in priced_parts)))))
                        elif q.get("amount") is not None and float(q.get("amount") or 0) > 0:
                            total = float(q.get("amount") or 0)
                            fallback_df = pd.DataFrame([{"Composant": "Prix global communiqué (non ventilé)", "Montant": total}])
                            pie = px.pie(fallback_df, names="Composant", values="Montant", hole=0.42, title="Prix global – détail non communiqué")
                            pie.update_traces(textposition="inside", texttemplate="%{value:,.0f} AED")
                            pie.update_layout(height=310, margin=dict(l=8,r=8,t=48,b=8), showlegend=False)
                            st.plotly_chart(pie, use_container_width=True, key=f"quote_pie_{q.get('id')}")
                            st.caption("Le prestataire n'a pas fourni de ventilation tarifaire par composant.")
                        else:
                            st.info("Aucun montant exploitable pour générer le camembert.")
                        if unpriced_parts:
                            st.caption("Inclus mais non chiffré individuellement :")
                            for part in unpriced_parts:
                                st.write("• " + str(part.get("component_name") or "Composant non nommé"))
                        if not parts and q.get("scope"):
                            st.caption("Périmètre déclaré : " + str(q.get("scope"))[:260])

            with st.expander("＋ Ajouter un composant à un devis", expanded=False):
                quote_choices = [q["id"] for q in quotes]
                with st.form("supplier_quote_component_form", clear_on_submit=True):
                    component_quote_id = st.selectbox("Devis concerné", quote_choices, format_func=lambda x: next((q.get("title","Offre") for q in quotes if q["id"]==x), "Offre"))
                    component_name = st.text_input("Nom du composant *", placeholder="Ex. Shooting lifestyle")
                    component_scope = st.text_area("Livrables / périmètre inclus")
                    cc1, cc2, cc3 = st.columns(3)
                    component_has_price = cc1.checkbox("Prix individuel connu", value=True)
                    component_amount = cc2.number_input("Montant (AED)", min_value=0.0, step=100.0)
                    component_frequency = cc3.selectbox("Fréquence", ["one_time","monthly","quarterly","yearly","per_order","per_unit","other"])
                    cc4, cc5 = st.columns(2)
                    component_priority = cc4.selectbox("Position GLORA", ["delegate","negotiate","automate","remove","founder_one_off"])
                    component_target = cc5.number_input("Prix cible (AED, facultatif)", min_value=0.0, step=100.0)
                    component_target_notes = st.text_input("Demande / cible de négociation")
                    if st.form_submit_button("Enregistrer le composant", use_container_width=True):
                        if not component_name.strip():
                            st.error("Indique le nom du composant.")
                        else:
                            payload = {"project_id":pid,"quote_id":component_quote_id,"component_name":component_name.strip(),"component_group":"service","amount":component_amount if component_has_price else None,"currency":"AED","billing_frequency":component_frequency,"scope":component_scope,"negotiation_priority":component_priority,"target_amount":component_target if component_target > 0 else None,"target_notes":component_target_notes,"included":True}
                            client.table("supplier_quote_components").insert(payload).execute()
                            st.success("Composant ajouté au devis. Le graphique sera recalculé.")
                            st.rerun()

            offer_ids=[q["id"] for q in quotes]
            chosen_component_quote=st.selectbox("Consulter le détail d’une offre",[q["id"] for q in quotes],format_func=lambda x:next((q.get("title","Offre") for q in quotes if q["id"]==x),"Offre"),key="quote_component_detail")
            chosen_quote=next(q for q in quotes if q["id"]==chosen_component_quote)
            chosen_parts=[x for x in component_rows if x.get("quote_id")==chosen_component_quote]
            if chosen_parts:
                st.markdown(f"**{next((s.get('name') for s in suppliers if s['id']==chosen_quote.get('supplier_id')),'Prestataire')} · {chosen_quote.get('title')}**")
                part_df=pd.DataFrame([{"Composant":x.get("component_name"),"Prix (AED)":x.get("amount"),"Fréquence":x.get("billing_frequency"),"Périmètre inclus":x.get("scope"),"Position GLORA":x.get("negotiation_priority"),"Prix cible (AED)":x.get("target_amount"),"Cible / demande de négociation":x.get("target_notes")} for x in chosen_parts])
                st.dataframe(part_df,use_container_width=True,hide_index=True)
            else:
                st.info("Aucun détail par composant n’est encore saisi pour cette offre. Ajoute les composants connus via le formulaire ci-dessus.")
            st.markdown("#### Score d'intérêt par devis")
            st.caption("Score indicatif calculé à partir des informations documentées dans chaque offre. Il mesure la clarté, la complétude et les conditions disponibles — pas la qualité réelle du prestataire. Les prix ne sont comparés qu'à périmètre comparable.")
            score_rows=[]
            for q in quotes:
                sup=next((s for s in suppliers if s["id"]==q.get("supplier_id")),{})
                score,_=_quote_score(q,sup)
                score_rows.append({"Prestation / devis":q.get("title"),"Prestataire":sup.get("name","—"),"Catégorie":sup.get("service_category") or "À classer","Score /100":score,"Qualité des informations":"Documenté" if score>=70 else "Partiel" if score>=50 else "Insuffisant","Statut":STATUS_LABELS.get(q.get("status"),q.get("status"))})
            score_df=pd.DataFrame(score_rows).sort_values(["Score /100","Prestataire"],ascending=[False,True])
            st.dataframe(score_df.style.background_gradient(subset=["Score /100"],cmap="RdYlGn",vmin=0,vmax=100),use_container_width=True,hide_index=True)
            selected_id=st.selectbox("Détail du score d'une prestation",[q["id"] for q in quotes],format_func=lambda x:next((q.get("title") or "Devis" for q in quotes if q["id"]==x),"Devis"),key="quote_score_detail")
            selected=next(q for q in quotes if q["id"]==selected_id)
            selected_supplier=next((s for s in suppliers if s["id"]==selected.get("supplier_id")),{})
            score,breakdown=_quote_score(selected,selected_supplier)
            st.markdown(f"**{selected_supplier.get('name','Prestataire non renseigné')} · {score}/100**")
            cols=st.columns(3)
            for i,(criterion,(points,maximum)) in enumerate(breakdown.items()):
                cols[i%3].metric(criterion,f"{points}/{maximum}")
            st.caption("Calcul automatique basé sur le contenu enregistré du devis. Le score évoluera avec les informations ajoutées ; il ne remplace pas un test d'échantillon ni une vérification opérationnelle.")
            st.markdown("#### Liste des devis")
            qrows=[]
            for q in quotes:
                sup=next((s["name"] for s in suppliers if s["id"]==q.get("supplier_id")),"—")
                score,_=_quote_score(q)
                qrows.append({"Offre":q.get("title"),"Prestataire":sup,"Score /100":score,"Type":q.get("quote_type"),"Montant (AED)":q.get("amount"),"Statut":STATUS_LABELS.get(q.get("status"),q.get("status")),"Reçu le":q.get("received_date")})
            st.dataframe(pd.DataFrame(qrows),use_container_width=True,hide_index=True)
            numeric=[q for q in quotes if q.get("amount") is not None]
            if numeric:
                chart=pd.DataFrame([{"Devis":q["title"],"Montant":float(q["amount"]),"Devise":q["currency"]} for q in numeric])
                chart["Libellé"]=chart["Devis"]+" · "+chart["Devise"]
                fig=px.bar(chart,x="Montant",y="Libellé",orientation="h",color="Devise",title="Montants des offres (périmètres potentiellement différents)")
                fig.update_layout(height=max(260,45*len(chart)))
                st.plotly_chart(fig,use_container_width=True)
        else:
            st.info("Aucun devis enregistré. Tu pourras saisir ici les premiers tarifs reçus de la factory et des agences marketing.")

    with tabs[4]:
        st.subheader("Budget, dépenses et abonnements")
        budget=float(project.get("initial_budget") or 0)
        spent=sum(float(x.get("amount") or 0) for x in expenses if x.get("currency")=="AED")
        recurring=sum(float(x.get("amount") or 0) / (12 if x.get("billing_frequency")=="yearly" else 3 if x.get("billing_frequency")=="quarterly" else 1) for x in subscriptions if x.get("currency")=="AED" and x.get("status")=="active" and x.get("billing_frequency") in ("monthly","quarterly","yearly"))
        a,b,c=st.columns(3)
        a.metric("Budget initial",_money(budget))
        b.metric("Dépenses enregistrées",_money(spent),f"{spent/budget*100:.0f}% consommé" if budget else None)
        c.metric("Solde indicatif",_money(budget-spent))
        if budget:
            fig=go.Figure(go.Indicator(mode="gauge+number",value=min(100,spent/budget*100),title={"text":"Consommation du budget"},gauge={"axis":{"range":[0,100]},"bar":{"color":"#6C63FF"},"steps":[{"range":[0,60],"color":"#D9F5ED"},{"range":[60,85],"color":"#FFF0CC"},{"range":[85,100],"color":"#FFE0E7"}]}))
            fig.update_layout(height=230,margin=dict(t=35,b=10,l=20,r=20))
            st.plotly_chart(fig,use_container_width=True)
        with st.expander("＋ Ajouter une dépense",expanded=False):
            with st.form("expense_form",clear_on_submit=True):
                title=st.text_input("Dépense *")
                c1,c2,c3=st.columns(3)
                amount=c1.number_input("Montant",min_value=0.0,step=25.0)
                currency=c2.selectbox("Devise",["AED"])
                typ=c3.selectbox("Type",["one_time","recurring","variable"])
                category=st.text_input("Catégorie",placeholder="Échantillons, branding, juridique…")
                exp_date=st.date_input("Date",value=date.today())
                notes=st.text_area("Notes")
                if st.form_submit_button("Enregistrer la dépense"):
                    if title.strip():
                        client.table("expenses").insert({"project_id":pid,"title":title.strip(),"amount":amount,"currency":currency,"expense_type":typ,"category":category,"expense_date":exp_date.isoformat(),"notes":notes}).execute()
                        st.success("Dépense ajoutée."); st.rerun()
        with st.expander("＋ Ajouter un abonnement / coût récurrent",expanded=False):
            with st.form("subscription_form",clear_on_submit=True):
                name=st.text_input("Service *")
                c1,c2,c3=st.columns(3)
                amount=c1.number_input("Montant",min_value=0.0,step=10.0,key="sub_amount")
                currency=c2.selectbox("Devise",["AED"])
                frequency=c3.selectbox("Fréquence",["monthly","quarterly","yearly"])
                if st.form_submit_button("Enregistrer l'abonnement"):
                    if name.strip():
                        client.table("subscriptions").insert({"project_id":pid,"service_name":name.strip(),"amount":amount,"currency":currency,"billing_frequency":frequency}).execute()
                        st.success("Abonnement ajouté."); st.rerun()
        if expenses:
            st.markdown("#### Dépenses enregistrées")
            st.dataframe(pd.DataFrame([{"Dépense":x.get("title"),"Catégorie":x.get("category"),"Type":x.get("expense_type"),"Montant":x.get("amount"),"Devise":x.get("currency"),"Date":x.get("expense_date")} for x in expenses]),use_container_width=True,hide_index=True)
        if subscriptions:
            st.markdown("#### Charges récurrentes")
            st.dataframe(pd.DataFrame([{"Service":x.get("service_name"),"Catégorie":x.get("category") or "—","Montant":x.get("amount"),"Devise":x.get("currency"),"Fréquence":x.get("billing_frequency"),"Statut":x.get("status")} for x in subscriptions]),use_container_width=True,hide_index=True)

        st.divider()
        render_product_finance(client, pid, suppliers, expenses, subscriptions)

    with tabs[5]:
        st.subheader("Décisions structurantes & idées")
        with st.expander("＋ Ajouter une décision",expanded=False):
            with st.form("decision_form",clear_on_submit=True):
                title=st.text_input("Décision à prendre *")
                context=st.text_area("Contexte / options")
                rationale=st.text_area("Critères de décision")
                if st.form_submit_button("Enregistrer la décision") and title.strip():
                    client.table("decisions").insert({"project_id":pid,"title":title.strip(),"context":context,"rationale":rationale}).execute()
                    st.success("Décision ajoutée."); st.rerun()
        with st.expander("＋ Capturer une idée",expanded=False):
            with st.form("idea_form",clear_on_submit=True):
                title=st.text_input("Idée *",key="idea_title")
                category=st.selectbox("Catégorie",["Produit","Marketing","Opérations","Automatisation","Expansion","Autre"])
                description=st.text_area("Description",key="idea_description")
                if st.form_submit_button("Capturer l'idée") and title.strip():
                    client.table("ideas").insert({"project_id":pid,"title":title.strip(),"category":category,"description":description}).execute()
                    st.success("Idée capturée."); st.rerun()
        if decisions:
            st.markdown("#### Décisions")
            st.dataframe(pd.DataFrame([{"Sujet":x.get("title"),"Statut":STATUS_LABELS.get(x.get("status"),x.get("status")),"Décision":x.get("decision") or "À compléter"} for x in decisions]),use_container_width=True,hide_index=True)
        if ideas:
            st.markdown("#### Backlog d'idées")
            st.dataframe(pd.DataFrame([{"Idée":x.get("title"),"Catégorie":x.get("category"),"Statut":x.get("status")} for x in ideas]),use_container_width=True,hide_index=True)

    with tabs[6]:
        render_product_finance(client, pid, suppliers, expenses, subscriptions)

    with tabs[7]:
        st.subheader("Operating model · qui fait quoi ?")
        st.caption("Principe GLORA : tu gardes les décisions et les tâches ponctuelles ; les experts créent les éléments à forte valeur ajoutée ; les agents et workflows prennent le relais sur les opérations répétitives.")
        mode_order = ["founder_one_off", "delegate_expert", "automate", "founder_oversight"]
        for mode in mode_order:
            items = [t for t in tasks if (t.get("execution_mode") or infer_execution_mode(t.get("title",""),t.get("task_category",""))) == mode]
            st.metric(EXECUTION_MODE_LABELS[mode], len(items))
            if items:
                st.dataframe(pd.DataFrame([{
                    "Tâche":t.get("title"),
                    "Phase":next((p.get("name") for p in phases if p["id"]==t.get("phase_id")),"—"),
                    "Catégorie":t.get("task_category") or "—",
                    "Statut":STATUS_LABELS.get(t.get("status"),t.get("status")),
                } for t in items]),use_container_width=True,hide_index=True)
        st.divider()
        st.markdown("#### Ajuster le mode d'exécution d'une tâche")
        if tasks:
            selected_task_id = st.selectbox("Tâche", [t["id"] for t in tasks], format_func=lambda x: next(t.get("title","Tâche") for t in tasks if t["id"]==x), key="execution_mode_task")
            selected_task = next(t for t in tasks if t["id"]==selected_task_id)
            current_mode = selected_task.get("execution_mode") or infer_execution_mode(selected_task.get("title",""),selected_task.get("task_category",""))
            with st.form("execution_mode_update"):
                new_mode = st.selectbox("Responsabilité", mode_order, index=mode_order.index(current_mode) if current_mode in mode_order else 0, format_func=lambda x: EXECUTION_MODE_LABELS[x])
                if st.form_submit_button("Enregistrer le mode d'exécution"):
                    client.table("tasks").update({"execution_mode":new_mode}).eq("id",selected_task_id).execute()
                    st.success("Mode d'exécution mis à jour.")
                    st.rerun()
        st.info("Shopify peut être construit et maintenu par toi après une configuration initiale. Branding, direction artistique, shooting et production vidéo sont à déléguer. La publication, les déclinaisons de contenus et le reporting peuvent ensuite être automatisés après validation humaine.")


    st.caption("GLORA OS · Devise de pilotage unique : AED. Les offres reçues en devise étrangère sont converties en AED avec le taux et la date documentés, tout en conservant le montant d’origine.")

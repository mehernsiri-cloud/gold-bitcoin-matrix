"""GLORA Design Studio — dedicated product and art-direction workspace."""
from __future__ import annotations

import json
import os
from pathlib import Path
import streamlit as st

DATA_DIR = Path("data")
STATE_FILE = DATA_DIR / "glora_design_studio.json"
IMAGE_DIR = DATA_DIR / "glora_design_images"

# Keep the original on-disk folders stable when customer-facing model names change.
MODEL_IMAGE_DIRS = {
    "01": "model_01_retro_rectangular",
    "02": "model_02_oval",
    "04": "model_04_bold_tortoise",
    "06": "model_06_olivine",
}

MODELS = [
    {
        "id": "01",
        "name": "COASTLINE",
        "family": "COASTLINE",
        "subtitle": "A confident everyday icon",
        "universe": "Coastal freedom and relaxed confidence. A black retro-rectangular silhouette with warm amber lenses, designed for sunlit escapes, travel and everyday movement.",
        "customer": "Style-conscious women and men, roughly 20–35, looking for an easy daily statement.",
        "design_dna": "Defined horizontal lines · compact proportions · polished acetate look · understated attitude",
        "palette": "Gloss black frame / warm amber-orange lenses",
        "materials": "Acetate-look frame to validate; compare acetate against premium injected alternatives. Check hinge feel and temple comfort.",
        "lenses": "Reference appearance: warm amber-orange tint. Confirm actual lens tint, UV protection and lens category with the supplier.",
        "price": "349–399",
        "story": "Open horizons. Everyday freedom.",
        "supplier_questions": "Which exact SKU is shown? What is the frame material and thickness? Can we compare black, espresso and tortoise? What lens category and UV test documentation are available?",
        "status": "Reference selected",
        "image": "glora_model_01.jpg",
    },
    {
        "id": "02",
        "name": "MUSE",
        "family": "MUSE",
        "subtitle": "A softer fashion silhouette",
        "universe": "Soft, feminine and quietly distinctive. A refined oval silhouette in deep burgundy with translucent mauve-rose lenses; effortless elegance for everyday moments.",
        "customer": "Fashion-forward customers who want a more distinctive silhouette for weekends and city looks.",
        "design_dna": "Soft oval geometry · slim-to-medium rim · balanced bridge · discreet detailing",
        "palette": "Deep burgundy-plum frame / translucent mauve-rose lenses",
        "materials": "Compare polished acetate and high-quality acetate alternatives; inspect edge finishing, nose fit and hinge construction.",
        "lenses": "Reference appearance: translucent mauve/rose-pink tint. Confirm UV protection, visible light transmission and category.",
        "price": "349–399",
        "story": "Quiet elegance, naturally expressed.",
        "supplier_questions": "Is the lens shape available in several colours? Can the frame be produced without visible temple branding? What are the exact dimensions and fit range?",
        "status": "Reference selected",
        "image": "glora_model_02.jpg",
    },
    {
        "id": "03",
        "name": "Tortoise Square",
        "family": "THE MODERN CLASSIC",
        "subtitle": "A warm everyday statement",
        "universe": "A familiar square silhouette softened by rounded corners and rich tortoise patterning. It should feel versatile, warm and premium without relying on a visible logo.",
        "customer": "Customers seeking one dependable pair that feels more considered than a basic black frame.",
        "design_dna": "Soft-square shape · warm tortoise pattern · medium visual weight · timeless proportions",
        "palette": "Classic havana / honey tortoise / dark amber / black",
        "materials": "Prioritise a convincing tortoise finish, consistent pattern placement, smooth edges and robust hinges.",
        "lenses": "Warm brown or neutral smoke. Verify UV performance and optical quality for each lens option.",
        "price": "349–399",
        "story": "The familiar shape, made more interesting.",
        "supplier_questions": "Can you show the actual tortoise pattern in daylight? Is the pattern consistent between units? Please provide material specification, dimensions and close-up hinge photos.",
        "status": "Reference selected",
        "image": "glora_model_03.jpg",
    },
    {
        "id": "04",
        "name": "SOLSTICE",
        "family": "SOLSTICE",
        "subtitle": "Sculptural and expressive",
        "universe": "A bold sculptural silhouette with a dark espresso frame and pale warm-yellow lenses. An expressive editorial piece designed to stand out through shape, contrast and attitude; do not imply a tortoiseshell pattern.",
        "customer": "Customers who treat eyewear as a key styling accessory and are comfortable with a stronger frame.",
        "design_dna": "Sculptural volume · curved lines · rich tortoise depth · confident proportions",
        "palette": "Dark espresso / near-black frame / pale warm-yellow lenses",
        "materials": "Material quality is especially important here: inspect weight, thickness, polish, hinge reinforcement and comfort over longer wear.",
        "lenses": "Reference appearance: pale warm-yellow tint. Verify UV protection and lens category; tint alone is not proof of protection.",
        "price": "499–599",
        "story": "A distinctive shape. An unmistakable attitude.",
        "supplier_questions": "What is the weight per frame? How are the thick temples reinforced? Can you supply macro photos of the finish, hinges and lens seating? What is the MOQ by colour?",
        "status": "Reference selected",
        "image": "glora_model_04.jpg",
    },
    {
        "id": "06",
        "name": "OLIVINE",
        "family": "THE CITY EDIT",
        "subtitle": "Understated Mediterranean elegance",
        "universe": "A refined urban-natural identity rooted in Mediterranean architecture, olive-toned light and quiet confidence. Contemporary city settings, warm stone, soft shadows and restrained styling. The model should feel distinctive without being loud.",
        "customer": "Style-conscious women and men who prefer understated, versatile eyewear with a subtle colour signature.",
        "design_dna": "Retro rectangular silhouette · softly rounded corners · balanced everyday proportions · understated presence",
        "palette": "Soft olive-grey translucent lenses / frame colour and material to be confirmed from dedicated product photographs and supplier sample",
        "materials": "Commercial model selected by founder based on campaign reference. Confirm exact frame material, colour, dimensions, weight, hinge construction and fit against the physical supplier sample before production.",
        "lenses": "Reference appearance: light translucent warm-grey / soft olive tint, approximately 25–35% visual tint as a creative estimate only. Confirm UV protection, visible light transmission and lens category with supplier documentation.",
        "price": "349–399",
        "story": "Naturally out of the ordinary.",
        "supplier_questions": "Please identify the exact frame SKU shown in the approved OLIVINE reference. Confirm frame colour/material, lens tint and VLT, UV400 test documentation, dimensions, weight, available colourways, MOQ and sample availability. Provide front, three-quarter, side and hinge close-up photographs.",
        "status": "Selected for commercialisation · supplier SKU validation pending",
        "image": "glora_model_06.jpg",
    },
    {
        "id": "05",
        "name": "Soft Sport",
        "family": "THE OFF-DUTY EDIT",
        "subtitle": "Sport influence, everyday attitude",
        "universe": "A wrap-inspired silhouette translated into a lifestyle frame. It should feel active and contemporary, but not like specialist performance eyewear.",
        "customer": "Customers with an active urban lifestyle who want a practical, modern look for driving, travel and weekends.",
        "design_dna": "Wrap influence · curved lens line · secure fit · soft-sport styling",
        "palette": "Black / warm brown / smoke crystal / muted olive",
        "materials": "Check frame flexibility, fit stability, temple comfort, lens retention and durability. Avoid unsupported performance claims.",
        "lenses": "Neutral smoke or brown. Confirm UV protection, lens category and whether polarised options are available.",
        "price": "349–399",
        "story": "Ready for movement, designed for everyday life.",
        "supplier_questions": "Is this designed as fashion eyewear or certified sports eyewear? What are the lens specifications? How does it fit different face widths? Can you provide side-profile and on-face videos?",
        "status": "Reference selected",
        "image": "glora_model_05.jpg",
    },
]

FIELDS = [
    ("universe", "Design universe", "textarea"),
    ("customer", "Target customer", "textarea"),
    ("design_dna", "Design DNA", "textarea"),
    ("palette", "Colour palette", "text"),
    ("materials", "Materials & construction", "textarea"),
    ("lenses", "Lens direction & validation", "textarea"),
    ("price", "Target retail price (AED)", "text"),
    ("story", "Product story / key message", "text"),
    ("supplier_questions", "Questions for D Marjan", "textarea"),
    ("status", "Development status", "text"),
]

def _load_state():
    DATA_DIR.mkdir(exist_ok=True)
    if STATE_FILE.exists():
        try:
            raw = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            saved = raw.get("models", {})
            result = {}
            for model in MODELS:
                item = dict(model)
                item.update(saved.get(model["id"], {}))
                # Keep the approved customer-facing collection names canonical even
                # when an older local state file still contains legacy labels.
                canonical = {
                    "01": ("COASTLINE", "COASTLINE"),
                    "02": ("MUSE", "MUSE"),
                    "04": ("SOLSTICE", "SOLSTICE"),
                    "06": ("OLIVINE", "THE CITY EDIT"),
                }
                if model["id"] in canonical:
                    item["name"], item["family"] = canonical[model["id"]]
                result[model["id"]] = item
            return result
        except Exception:
            pass
    return {m["id"]: dict(m) for m in MODELS}

def _save_state(data):
    DATA_DIR.mkdir(exist_ok=True)
    STATE_FILE.write_text(
        json.dumps({"brand": "GLORA", "models": data}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

def _load_generated_media(limit: int = 12):
    """Load recent private GLORA images as bytes for reliable Streamlit rendering."""
    try:
        from supabase import create_client
        cfg = st.secrets
        supabase_url = str(cfg.get("SUPABASE_URL", "")).strip()
        supabase_key = str(cfg.get("SUPABASE_SECRET_KEY", "") or cfg.get("SUPABASE_SERVICE_ROLE_KEY", "")).strip()
        if not supabase_url or not supabase_key:
            return [], "Supabase secrets are not configured in this Streamlit app."
        client = create_client(supabase_url, supabase_key)
        response = (
            client.table("glora_media_assets")
            .select("id,asset_type,status,prompt,model,storage_bucket,storage_path,file_size_bytes,width,height,created_at,generation_metadata,reference_assets")
            .eq("project_id", "76ef8a4d-fe79-4cee-bca1-add13d164989")
            .eq("status", "stored")
            .order("created_at", desc=True)
            .limit(limit)
            .execute()
        )
        assets = response.data or []
        for asset in assets:
            try:
                bucket = asset.get("storage_bucket") or "glora-generated-media"
                # Download private media through the authenticated Supabase SDK.
                media_data = client.storage.from_(bucket).download(asset["storage_path"])
                if not media_data:
                    raise ValueError("Supabase returned an empty media file.")
                asset["media_bytes"] = bytes(media_data)
                asset["media_error"] = None
            except Exception as exc:
                asset["media_bytes"] = None
                asset["media_error"] = str(exc)
        return assets, None
    except Exception as exc:
        return [], str(exc)


def _render_generated_media_gallery():
    st.markdown("---")
    st.subheader("Generated concepts · Supabase gallery")
    st.caption("Generated GLORA images and videos stay in private Supabase Storage and are loaded directly into this gallery; no media files are copied into GitHub.")
    assets, error = _load_generated_media()
    if error:
        st.info("La galerie Supabase sera disponible dès que les secrets SUPABASE_URL et SUPABASE_SECRET_KEY seront configurés dans Streamlit Cloud.")
        with st.expander("Détail technique"):
            st.code(error)
        return
    if not assets:
        st.info("Aucune image générée n'est encore enregistrée pour GLORA.")
        return

    st.caption(f"{len(assets)} média(s) récent(s) · images et vidéos chargées depuis Supabase · triées de la plus récente à la plus ancienne.")
    for start in range(0, len(assets), 3):
        cols = st.columns(3, gap="large")
        for col, asset in zip(cols, assets[start:start + 3]):
            with col:
                media_type = asset.get("asset_type") or "image"
                media_bytes = asset.get("media_bytes")
                if media_bytes:
                    if media_type == "video":
                        st.video(media_bytes)
                        download_name = f"glora-{asset.get('id', 'reel')}.mp4"
                        download_mime = "video/mp4"
                        download_label = "Télécharger la vidéo"
                    else:
                        st.image(media_bytes, use_column_width=True)
                        download_name = f"glora-{asset.get('id', 'concept')}.png"
                        download_mime = "image/png"
                        download_label = "Télécharger l'image"
                    st.markdown(f"**{asset.get('model') or 'Modèle non renseigné'}**")
                    created = str(asset.get("created_at") or "").replace("T", " ")
                    st.caption(f"{created[:19]} · {asset.get('width') or '?'} × {asset.get('height') or '?'} px")
                    size = asset.get("file_size_bytes")
                    if size:
                        st.caption(f"{size / 1024:.0f} KB")
                    st.download_button(
                        download_label,
                        data=media_bytes,
                        file_name=download_name,
                        mime=download_mime,
                        key=f"glora_download_{asset.get('id')}",
                        use_container_width=True,
                    )
                else:
                    st.warning("Aperçu temporairement indisponible pour ce média.")
                    if asset.get("media_error"):
                        with st.expander("Détail du problème de média"):
                            st.code(asset["media_error"])
                prompt = asset.get("prompt") or ""
                with st.expander("Voir le prompt et les détails"):
                    st.write(prompt or "Aucun prompt enregistré.")
                    refs = asset.get("reference_assets")
                    if refs:
                        st.json(refs)
                    metadata = asset.get("generation_metadata")
                    if metadata:
                        st.json(metadata)


def render_glora_design_studio():
    st.markdown("""
    <style>
    .glora-hero {background:linear-gradient(120deg,#f6eee7 0%,#e9eee9 52%,#eee9f2 100%);
      padding:26px 30px;border-radius:18px;margin:4px 0 18px 0;}
    .glora-kicker {font-size:11px;letter-spacing:2.5px;text-transform:uppercase;color:#766b62;font-weight:700;}
    .glora-title {font-family:Georgia,serif;font-size:36px;line-height:1.12;color:#252321;margin:8px 0;}
    .glora-sub {font-size:14px;color:#625d57;max-width:760px;}
    .glora-chip {display:inline-block;background:#ffffffb8;border:1px solid #ddd4ca;border-radius:30px;
      padding:5px 11px;margin:5px 5px 0 0;font-size:11px;color:#514b45;}
    .glora-card {background:#faf8f5;border:1px solid #e8e1d8;border-radius:14px;padding:14px 16px;margin-bottom:8px;}
    .glora-number {font-size:11px;letter-spacing:2px;color:#897c70;font-weight:700;}
    .glora-model {font-family:Georgia,serif;font-size:23px;color:#272522;margin:2px 0;}
    .glora-muted {font-size:12px;color:#77716b;}
    </style>
    """, unsafe_allow_html=True)

    state = _load_state()
    st.markdown("""
    <div class="glora-hero">
      <div class="glora-kicker">GLORA · Product & Creative Direction</div>
      <div class="glora-title">The Design Studio</div>
      <div class="glora-sub">Six product territories. Six distinct design universes. One coherent brand language:
      contemporary fashion eyewear, understated branding and a product-led identity.</div>
      <span class="glora-chip">UAE first</span><span class="glora-chip">Contemporary fashion</span>
      <span class="glora-chip">Discreet branding</span><span class="glora-chip">Product-first launch</span>
    </div>
    """, unsafe_allow_html=True)

    _render_generated_media_gallery()

    st.subheader("Collection overview")
    cols = st.columns(6)
    for col, model in zip(cols, MODELS):
        col.metric(f"MODEL {model['id']}", state[model["id"]]["name"])
        col.caption(model["family"])
    st.caption("The proposed prices are working hypotheses, not confirmed market prices or supplier quotations. They can be edited model by model.")

    st.markdown("---")
    st.subheader("Explore each design universe")
    st.caption("Open a model to refine its creative direction, record D Marjan feedback, build a multi-photo reference gallery and track development.")

    for model in MODELS:
        mid = model["id"]
        item = state[mid]
        image_path = IMAGE_DIR / item.get("image", model["image"])
        with st.expander(f"MODEL {mid}  ·  {item['name']}  —  {item.get('subtitle','')}", expanded=(mid == "01")):
            left, right = st.columns([1, 1.65], gap="large")
            with left:
                model_image_dir = IMAGE_DIR / MODEL_IMAGE_DIRS.get(mid, f"model_{mid}_{item['name'].lower().replace(' ', '_')}")
                model_image_dir.mkdir(parents=True, exist_ok=True)
                uploaded_files = st.file_uploader(
                    f"Add photos · Model {mid}", type=["jpg", "jpeg", "png", "webp"],
                    accept_multiple_files=True, key=f"glora_images_{mid}",
                    help="Select several angles or lifestyle photos for this model."
                )
                if uploaded_files:
                    for uploaded in uploaded_files:
                        safe_name = Path(uploaded.name).name
                        target = model_image_dir / safe_name
                        image_bytes = uploaded.getvalue()
                        if not target.exists() or target.read_bytes() != image_bytes:
                            target.write_bytes(image_bytes)
                    st.success(f"{len(uploaded_files)} photo(s) received for Model {mid}.")
                gallery_files = sorted(
                    [p for p in model_image_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}],
                    key=lambda p: p.name.lower()
                )
                # Keep compatibility with images uploaded through the previous single-image field.
                legacy_image = IMAGE_DIR / item.get("image", model["image"])
                if not gallery_files and legacy_image.exists():
                    gallery_files = [legacy_image]
                selected_key = f"glora_selected_image_{mid}"
                available_names = [p.name for p in gallery_files]
                if gallery_files:
                    current_name = st.session_state.get(selected_key, available_names[0])
                    if current_name not in available_names:
                        current_name = available_names[0]
                    selected_path = next(p for p in gallery_files if p.name == current_name)
                    st.image(str(selected_path), width=520)
                    st.caption(f"{gallery_files.index(selected_path) + 1} / {len(gallery_files)} · {selected_path.name}")
                    if len(gallery_files) > 1:
                        st.caption("Select a thumbnail to change the main image")
                        thumb_cols = st.columns(min(len(gallery_files), 4))
                        for idx, photo in enumerate(gallery_files):
                            with thumb_cols[idx % len(thumb_cols)]:
                                st.image(str(photo), width=120)
                                if st.button(
                                    f"View {idx + 1}", key=f"glora_thumb_{mid}_{idx}",
                                    type="primary" if photo.name == current_name else "secondary",
                                    use_container_width=True
                                ):
                                    st.session_state[selected_key] = photo.name
                                    st.rerun()
                else:
                    st.markdown(f"""
                    <div class="glora-card" style="min-height:210px;display:flex;flex-direction:column;justify-content:center;text-align:center;">
                      <div class="glora-number">REFERENCE {mid}</div>
                      <div class="glora-model">{item['name']}</div>
                      <div class="glora-muted">Add the original reference photos above</div>
                    </div>
                    """, unsafe_allow_html=True)
                st.caption(f"Gallery folder: data/glora_design_images/model_{mid}_{item['name'].lower().replace(' ', '_')}/")
            with right:
                st.markdown(f"<div class='glora-number'>{item['family']}</div><div class='glora-model'>{item['name']}</div><div class='glora-muted'>{item['subtitle']}</div>", unsafe_allow_html=True)
                st.markdown("**Creative direction**")
                st.write(item["universe"])
                st.markdown("**Design DNA**")
                st.write(item["design_dna"])
                st.markdown("**Suggested product story**")
                st.write(item["story"])
                st.markdown("**Working price corridor**")
                st.write(f"AED {item['price']}")
            st.markdown("---")
            edit_cols = st.columns(2)
            for index, (field, label, kind) in enumerate(FIELDS):
                with edit_cols[index % 2]:
                    if kind == "textarea":
                        item[field] = st.text_area(label, value=str(item.get(field, "")), key=f"glora_{mid}_{field}", height=100)
                    else:
                        item[field] = st.text_input(label, value=str(item.get(field, "")), key=f"glora_{mid}_{field}")
            if st.button(f"Save Model {mid}", key=f"glora_save_{mid}", type="primary"):
                state[mid] = item
                _save_state(state)
                st.success(f"Model {mid} saved to the design studio.")
            state[mid] = item

    st.markdown("---")
    st.subheader("Brand-wide design rules")
    st.markdown("""
    - **OLIVINE product lock:** the founder-selected campaign reference defines the intended retro-rectangular direction and light translucent olive-grey lens appearance. Do not infer frame colour, material or technical lens compliance until the supplier sample is confirmed.\n    - **No visible logo requirement:** the frame should be desirable through its shape, colour, material and finish. GLORA identity lives primarily in the case, box, cloth, website and visual language.
    - **Cohesive collection:** every model should feel like part of the same contemporary fashion brand, even when silhouettes differ.
    - **Quality before decoration:** validate fit, hinges, finish, weight and lens documentation before committing to stock.
    - **Small first selection:** shortlist five real D Marjan SKUs, sample them, then choose the strongest two or three for a controlled first test.
    """)
    st.info("Each model now supports a multi-photo gallery. Upload several original photos in the matching model panel; they are stored in that model’s own folder and displayed as a large main image with selectable thumbnails. Hosting rebuilds may reset local files, so keep a local backup of your originals.")

    if st.button("Save all design changes", type="primary", use_container_width=True):
        _save_state(state)
        st.success("All six design briefs saved.")

    st.download_button(
        "Export GLORA design briefs (JSON)",
        data=json.dumps({"brand": "GLORA", "models": state}, ensure_ascii=False, indent=2),
        file_name="glora_design_briefs.json",
        mime="application/json",
        use_container_width=True,
    )

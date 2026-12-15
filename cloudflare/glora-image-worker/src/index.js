// GLORA Worker: production image generation and Supabase persistence.
// Free FFmpeg still-to-Reel workflow is triggered separately; paid AI video adapters remain disabled.
// Daily three-model campaign generation and seven-day creative rotation are orchestrated by GitHub Actions.
// End-to-end generation validation is gated by the [generate-test] commit marker in GitHub Actions.
// Retry test run after allowing edge propagation of the temporary CI secret.
// Campaign retest: lifestyle references drive art direction; product reference preserves frame geometry.
const DEFAULT_MODEL = "@cf/black-forest-labs/flux-2-klein-9b";
const VIDEO_MODEL = "alibaba/hh1.1-i2v";
const AGNES_VIDEO_MODEL = "agnes-video-2.5-flash";
const VIDEO_PRICE_PER_SECOND_720P_USD = 0.14;
const VIDEO_CLIP_SECONDS = 5;
const PROJECT_ID = "76ef8a4d-fe79-4cee-bca1-add13d164989";
const BUCKET = "glora-generated-media";
const MAX_PROMPT_LENGTH = 6000;
const MAX_INPUT_IMAGE_BYTES = 2_000_000;
const MAX_DAILY_IMAGE_GENERATIONS = 4;

const REFERENCE_CATALOG_URL = "https://raw.githubusercontent.com/mehernsiri-cloud/gold-bitcoin-matrix/main/glora_assets/reference_catalog.json";
const ALLOWED_REFERENCE_ROOTS = ["glora_assets/art_direction/", "data/glora_design_images/"];

const PRODUCT_MODELS = {
  retro_rectangular: {
    collection: "COASTLINE",
    product: "COASTLINE",
    label: "COASTLINE",
    visual_lock: "Reference appearance: glossy deep-black rectangular frame with softened rectangular lens corners and warm amber/orange tinted lenses. Match the reference pixels exactly; do not shift frame or lens hue, saturation, transparency or darkness.",
  },
  oval: {
    collection: "MUSE",
    product: "MUSE",
    label: "MUSE",
    visual_lock: "Reference appearance: deep burgundy/plum oval frame with translucent mauve/rose-pink tinted lenses. Match the reference pixels exactly; do not shift frame or lens hue, saturation, transparency or darkness.",
  },
  bold_tortoise: {
    collection: "SOLSTICE",
    product: "SOLSTICE",
    label: "SOLSTICE",
    visual_lock: "Match the exact dark espresso/near-black frame and pale warm-yellow lenses visible in the supplied product references. Do not invent or add a tortoiseshell pattern that is not visible in the references, and do not change lens tint.",
  },
};

const REFERENCE_PROFILES = {
  product_geometry: {
    label: "Product geometry — maximum fidelity",
    instructions: "NON-NEGOTIABLE PRODUCT LOCK. The supplied GLORA product photographs are the sole source of truth for the sunglasses. Reproduce the same physical product, not a similar design. Preserve exact frame silhouette, lens outline and aspect ratio, bridge shape and width, rim thickness, end pieces, hinge position, temple width/curve/length, scale and all visible details. Preserve the exact frame colour, material appearance, gloss level, translucency and lens colour, tint, transparency and reflectivity from the product photographs. Do not recolour, stylise, beautify, modernise, simplify, exaggerate, add decoration or invent branding. Do not let lighting, skin tone, wardrobe, environment or colour grading alter the perceived product colours. Remove or ignore all third-party brand marks, logos, wordmarks, watermarks and interface elements visible in source screenshots; render the eyewear clean and unbranded. Keep the glasses large, sharp, unobstructed and physically plausible. If a trade-off is necessary, simplify the scene and preserve the product.",
  },
  lifestyle_campaign: {
    label: "Lifestyle campaign — product locked",
    instructions: "NON-NEGOTIABLE PRODUCT LOCK — THE PRODUCT REFERENCES OVERRIDE ALL OTHER INPUTS. Reproduce the exact GLORA sunglasses shown in the product photographs. Preserve frame shape, lens shape, dimensions, bridge, rim thickness, temples, hinges, frame colour, material appearance, gloss, lens colour, tint and transparency exactly. Do not reinterpret or recolour the glasses. Lifestyle mood is described by the user prompt only; product-reference images are the only image inputs. Remove or ignore all third-party brand marks, logos, wordmarks, watermarks and interface elements visible in source screenshots; render clean, unbranded eyewear. Keep the glasses prominent, sharp, unobstructed and correctly fitted. Avoid reflections or shadows that make the lens tint or frame colour appear different. Do not copy a reference person's identity or reproduce a reference photograph. HUMAN REALISM IS NON-NEGOTIABLE: use anatomically plausible adult human subjects with natural facial proportions, realistic eyes, nose, mouth, ears, jaw and head-to-body scale; natural neck, shoulders, torso, arms, hands, legs and joints; believable posture and weight distribution. Keep the body fully coherent and proportionate. No warped, elongated, duplicated, fused or missing limbs; no distorted torso, shoulders, hands, fingers, face or skull; no mannequin-like anatomy, doll-like faces, plastic skin or uncanny facial features. Use a natural candid pose and a camera perspective that does not distort the body or face. If a pose or crop risks anatomical errors, choose a simpler relaxed pose and composition. If needed, use a simpler background rather than compromise product fidelity or human realism.",
  },
};

function referenceUrl(path) {
  const clean = String(path || "").replace(/^\/+/, "");
  if (!clean || clean.split("/").includes("..") || !ALLOWED_REFERENCE_ROOTS.some(root => clean.startsWith(root))) {
    throw new Error("Reference path is outside the approved GLORA asset folders.");
  }
  return `https://raw.githubusercontent.com/mehernsiri-cloud/gold-bitcoin-matrix/main/${clean.split("/").map(encodeURIComponent).join("/")}`;
}

async function loadReferenceImages(profileId, productModelId) {
  const profile = REFERENCE_PROFILES[profileId];
  const productModel = PRODUCT_MODELS[productModelId];
  if (!profile) throw new Error("Unknown GLORA reference profile.");
  if (!productModel) throw new Error("Unknown GLORA product model.");

  const catalogResponse = await fetch(REFERENCE_CATALOG_URL, { cf: { cacheTtl: 300, cacheEverything: true } });
  if (!catalogResponse.ok) throw new Error(`Could not load GLORA reference catalogue: HTTP ${catalogResponse.status}`);
  const catalog = await catalogResponse.json();
  if (!catalog || !Array.isArray(catalog.references)) throw new Error("GLORA reference catalogue has an invalid structure.");

  const eligible = catalog.references.filter(item =>
    item &&
    ["candidate", "approved"].includes(item.status) &&
    item.related_collection === productModel.collection &&
    item.related_product_model === productModel.product &&
    Array.isArray(item.intended_use) &&
    typeof item.path === "string"
  );

  const productRefs = eligible
    .filter(item => item.category === "product_reference" && item.intended_use.includes("product_visual_generation"))
    .sort((a, b) => {
      const rank = item => item.intended_use.includes("front_view") ? 0
        : item.intended_use.includes("three_quarter_view") ? 1
        : item.intended_use.includes("side_view") ? 2
        : item.intended_use.includes("detail_view") ? 3 : 4;
      return rank(a) - rank(b);
    });

  if (!productRefs.length) throw new Error(`No product references found for ${productModel.label}.`);

  // All four available input slots are reserved for product-specific references.
  // Lifestyle mood is described in the prompt and never displaces geometry evidence.
  const selected = productRefs.slice(0, 4);

  if (selected.length > 4) throw new Error("GLORA catalogue selection exceeds the four-reference model limit.");

  const images = await Promise.all(selected.map(async item => {
    // Two Retro source views are mobile-page screenshots. Center-crop them to the
    // eyewear area so browser chrome, pagination and page controls are not sent to FLUX.
    const isRetroScreenshot = ["product_retro_front", "product_retro_three_quarter"].includes(item.id);
    const imageTransform = isRetroScreenshot
      ? { width: 768, height: 768, fit: "cover", format: "jpeg", quality: 92 }
      : { width: 768, height: 768, fit: "scale-down", format: "jpeg", quality: 92 };
    const response = await fetch(referenceUrl(item.path), {
      cf: {
        cacheTtl: 3600,
        cacheEverything: true,
        image: imageTransform,
      },
    });
    if (!response.ok) throw new Error(`Could not load GLORA reference ${item.id}: HTTP ${response.status}`);
    const contentType = (response.headers.get("content-type") || item.file_type || "image/jpeg").split(";")[0].toLowerCase();
    if (!contentType.startsWith("image/")) throw new Error(`GLORA reference ${item.id} is not an image.`);
    const buffer = await response.arrayBuffer();
    if (buffer.byteLength === 0 || buffer.byteLength > MAX_INPUT_IMAGE_BYTES) {
      throw new Error(`GLORA reference ${item.id} has an invalid size.`);
    }
    return {
      id: item.id,
      label: item.id,
      path: item.path,
      category: item.category,
      intended_use: item.intended_use,
      bytes: new Uint8Array(buffer),
      mime_type: contentType,
    };
  }));

  return {
    profile: { ...profile, label: `${productModel.label} — ${profile.label}`, instructions: `${productModel.visual_lock} ${profile.instructions}` },
    images,
    catalog_version: catalog.schema_version || null,
    collection: productModel.collection,
    product_model: productModel.product,
  };
}

function json(data, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      "content-type": "application/json; charset=utf-8",
      "cache-control": "no-store",
      "access-control-allow-origin": "*",
      "access-control-allow-methods": "GET, POST, OPTIONS",
      "access-control-allow-headers": "authorization, content-type, x-glora-studio-password",
    },
  });
}

function decodeBase64(value) {
  const clean = value.includes(",") ? value.slice(value.indexOf(",") + 1) : value;
  const binary = atob(clean);
  if (binary.length > MAX_INPUT_IMAGE_BYTES) {
    throw new Error("Each reference image must be no larger than 2 MB.");
  }
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return bytes;
}

function studioPage() {
  return new Response(`<!doctype html><html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>GLORA Image Studio</title>
  <style>body{font:15px system-ui;background:#f4f5f7;color:#20242b;margin:0;padding:24px}main{max-width:720px;margin:32px auto;background:white;padding:28px;border-radius:16px}label{display:block;font-weight:600;margin:18px 0 8px}input,textarea,select{box-sizing:border-box;width:100%;padding:12px;border:1px solid #ccd1d9;border-radius:8px;font:inherit}textarea{min-height:170px}button{margin-top:20px;padding:13px 18px;background:#20242b;color:white;border:0;border-radius:8px;font-weight:600}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f2f3f5;padding:12px;border-radius:8px}</style>
  <main><h1>GLORA Image Studio</h1><p>Génère un concept avec FLUX. Le fichier sera enregistré dans Supabase Storage. Aucun aperçu n'est affiché ici.</p>
  <form id="f"><label>Mot de passe Studio</label><input id="pw" type="password" autocomplete="current-password" required>
  <label>Type de création</label><select id="rp"><option value="product_geometry">Photo produit — fidélité à la monture</option><option value="lifestyle_campaign">Campagne lifestyle — porté / éditorial</option></select>
  <label>Description de l'image</label><textarea id="p" required>GLORA COASTLINE campaign photograph. Show an adult model wearing the exact GLORA Retro Rectangular sunglasses. PRODUCT IS THE PRIORITY: preserve the rectangular shape and proportions from the product references; glossy deep BLACK acetate frame with a BOLD substantial rim; LIGHT TRANSLUCENT ORANGE / AMBER lenses with the model's eyes clearly visible. Do not make the frame olive, beige, tortoiseshell, thin, oversized, round or oval. Do not make the lenses grey, olive, brown, dark, opaque or mirrored. Lifestyle reference is for the urban setting, styling, natural warm light and editorial atmosphere only. Real European/Mediterranean city street, layered environmental background, natural skin texture, refined contemporary fashion campaign, photorealistic, no text, no watermark, no invented logo.</textarea>
  <p><strong>Modèle actif :</strong> FLUX.2 Klein 9B · <strong>Références :</strong> chargées automatiquement depuis la bibliothèque GLORA.</p>
  <label>Format</label><select id="s"><option value="1024">1024 × 1024</option><option value="768">768 × 768</option></select><button id="b">Générer et enregistrer</button></form>
  <h3>Résultat</h3><pre id="r">En attente.</pre><p><small>Le mot de passe n'est pas conservé par cette page.</small></p></main>
  <script>document.getElementById('f').onsubmit=async e=>{e.preventDefault();let b=document.getElementById('b'),r=document.getElementById('r'),s=+document.getElementById('s').value;b.disabled=true;r.textContent='Génération en cours…';try{let x=await fetch('/generate',{method:'POST',headers:{'content-type':'application/json','x-glora-studio-password':document.getElementById('pw').value},body:JSON.stringify({prompt:document.getElementById('p').value,width:s,height:s,reference_profile:document.getElementById('rp').value})});r.textContent=JSON.stringify(await x.json(),null,2)}catch(e){r.textContent=e.message}finally{b.disabled=false}}</script></html>`, {headers:{"content-type":"text/html; charset=utf-8","cache-control":"no-store","x-content-type-options":"nosniff","referrer-policy":"no-referrer"}});
}

async function supabaseRequest(env, path, options = {}) {
  const base = env.SUPABASE_URL.replace(/\/$/, "");
  return fetch(`${base}${path}`, {
    ...options,
    headers: {
      apikey: env.SUPABASE_SECRET_KEY,
      authorization: `Bearer ${env.SUPABASE_SECRET_KEY}`,
      ...(options.headers || {}),
    },
  });
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);

    if (request.method === "OPTIONS") {
      return new Response(null, {
        status: 204,
        headers: {
          "access-control-allow-origin": "*",
          "access-control-allow-methods": "GET, POST, OPTIONS",
          "access-control-allow-headers": "authorization, content-type",
          "access-control-max-age": "86400",
        },
      });
    }

    if (url.pathname === "/studio" && request.method === "GET") return studioPage();

    if (url.pathname === "/health" && request.method === "GET") {
      return json({
        ok: true,
        service: "glora-image-worker",
        model: DEFAULT_MODEL,
        supported_product_models: Object.keys(PRODUCT_MODELS),
        max_reference_images: 4,
        reference_selection: "product-only; up to four model-specific product references; no lifestyle image displaces product evidence",
        storage_configured: Boolean(env.SUPABASE_URL && env.SUPABASE_SECRET_KEY),
        video_ai: { provider: "Cloudflare Workers AI", model: VIDEO_MODEL, enabled: env.GLORA_VIDEO_AI_ENABLED === "true", requires_paid_usage: true, resolution: "720P", duration_seconds: VIDEO_CLIP_SECONDS, estimated_cost_usd: VIDEO_PRICE_PER_SECOND_720P_USD * VIDEO_CLIP_SECONDS },
        agnes_video: { provider: "Agnes AI", model: AGNES_VIDEO_MODEL, adapter_deployed: true, enabled: env.AGNES_VIDEO_ENABLED === "true" && env.AGNES_VIDEO_FREE_CONFIRMED === "true" && Boolean(env.AGNES_API_KEY), requires_manual_free_price_confirmation: true, promotional_price_usd_per_second: 0, resolution: "720P", duration_seconds: 5 },
        minimax_h3_video: { provider: "MiniMax", model: "MiniMax-H3", adapter_deployed: true, enabled: env.MINIMAX_H3_ENABLED === "true" && env.MINIMAX_H3_BILLING_CONFIRMED === "true" && Boolean(env.MINIMAX_H3_API_KEY), requires_manual_billing_approval: true, default_resolution: "768P", default_duration_seconds: 5, estimated_cost_usd_per_second: 0.08, max_duration_seconds: 6 },
      });
    }

    const authHeader = request.headers.get("authorization") || "";
    const ciAuthorized = Boolean(
      (env.GLORA_CI_TOKEN && authHeader === `Bearer ${env.GLORA_CI_TOKEN}`) ||
      (env.GLORA_API_TOKEN && authHeader === `Bearer ${env.GLORA_API_TOKEN}`)
    );

    if (url.pathname === "/latest-image" && request.method === "GET") {
      if (!ciAuthorized) return json({ error: "Unauthorized" }, 401);
      const latest = await supabaseRequest(
        env,
        `/rest/v1/glora_media_assets?project_id=eq.${PROJECT_ID}&asset_type=eq.image&status=eq.stored&order=created_at.desc&limit=1&select=id,storage_bucket,storage_path,width,height,created_at`
      );
      if (!latest.ok) return json({ error: "Could not retrieve the latest GLORA image." }, 502);
      const rows = await latest.json();
      if (!Array.isArray(rows) || !rows.length || rows[0].storage_bucket !== BUCKET) {
        return json({ error: "No stored GLORA source image was found." }, 404);
      }
      return json({ ok: true, asset: rows[0] });
    }

    // Mint short-lived Supabase signed URLs for the three approved UAE pilot teasers only.
    // The bucket remains private; Metricool receives only a 1-hour, read-only object URL.
    if (url.pathname === "/metricool-media" && request.method === "GET") {
      // Public endpoint is intentionally limited to the three campaign images approved for Instagram.
      // It cannot enumerate or access any other private object; each returned URL expires after one hour.
      if (!env.SUPABASE_URL || !env.SUPABASE_SECRET_KEY) return json({ error: "Supabase storage is not configured." }, 503);
      const allowedAssetIds = new Set([
        "6b11ba2a-390a-4580-8eb4-2c6fd2af9a72",
        "a04f7e2c-92ec-427b-a6e4-ced1f486a6fe",
        "493a931c-5550-4f1f-92d1-650a5404b862",
        "3585aa27-5914-490f-b3d5-28e46cdc6284",
        "5678b110-4aaf-4511-bb57-ff76cb29abce",
      ]);
      const ids = (url.searchParams.get("asset_ids") || "").split(",").filter(Boolean);
      if (ids.length !== 3 || new Set(ids).size !== 3 || ids.some(id => !allowedAssetIds.has(id))) {
        return json({ error: "Only the three approved GLORA UAE pilot image assets are allowed." }, 400);
      }
      const lookup = await supabaseRequest(env,
        `/rest/v1/glora_media_assets?id=in.(${ids.join(",")})&project_id=eq.${PROJECT_ID}&asset_type=eq.image&status=eq.stored&select=id,storage_bucket,storage_path,content_type`
      );
      if (!lookup.ok) return json({ error: "Could not validate GLORA campaign media." }, 502);
      const rows = await lookup.json();
      if (!Array.isArray(rows) || rows.length !== 3 || rows.some(row => row.storage_bucket !== BUCKET)) {
        return json({ error: "One or more approved campaign images were not found in the private GLORA bucket." }, 404);
      }
      const media = [];
      for (const id of ids) {
        const row = rows.find(item => item.id === id);
        const signed = await supabaseRequest(env, `/storage/v1/object/sign/${BUCKET}/${row.storage_path}`, {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({ expiresIn: 3600 }),
        });
        if (!signed.ok) return json({ error: "Could not create a temporary media link." }, 502);
        const data = await signed.json();
        const signedPath = data.signedURL || data.signedUrl;
        if (typeof signedPath !== "string" || !signedPath) return json({ error: "Supabase returned no signed media URL." }, 502);
        media.push({ asset_id: id, url: new URL(signedPath, env.SUPABASE_URL).toString(), content_type: row.content_type || "image/png", expires_in_seconds: 3600 });
      }
      return json({ ok: true, expires_in_seconds: 3600, media });
    }

    // Public delivery is restricted to the three approved campaign images only.
    // These are intended for public Instagram publication; no other private asset is addressable.
    if (url.pathname === "/campaign-media" && ["GET", "HEAD"].includes(request.method)) {
      const assetId = url.searchParams.get("id") || "";
      const allowedAssetIds = new Set([
        "6b11ba2a-390a-4580-8eb4-2c6fd2af9a72",
        "a04f7e2c-92ec-427b-a6e4-ced1f486a6fe",
        "493a931c-5550-4f1f-92d1-650a5404b862",
        "3585aa27-5914-490f-b3d5-28e46cdc6284",
        "5678b110-4aaf-4511-bb57-ff76cb29abce",
      ]);
      if (!allowedAssetIds.has(assetId)) return json({ error: "Campaign asset not found." }, 404);
      if (!env.SUPABASE_URL || !env.SUPABASE_SECRET_KEY) return json({ error: "Supabase storage is not configured." }, 503);
      const lookup = await supabaseRequest(env,
        `/rest/v1/glora_media_assets?id=eq.${assetId}&project_id=eq.${PROJECT_ID}&asset_type=eq.image&status=eq.stored&limit=1&select=id,storage_bucket,storage_path,content_type`
      );
      if (!lookup.ok) return json({ error: "Could not retrieve campaign media metadata." }, 502);
      const rows = await lookup.json();
      if (!Array.isArray(rows) || rows.length !== 1 || rows[0].storage_bucket !== BUCKET) return json({ error: "Campaign asset not found." }, 404);
      const download = await supabaseRequest(env, `/storage/v1/object/${BUCKET}/${rows[0].storage_path}`);
      if (!download.ok) return json({ error: "Could not retrieve campaign image." }, 502);
      const headers = {
        "content-type": rows[0].content_type || "image/png",
        "content-length": download.headers.get("content-length") || undefined,
        "cache-control": "public, max-age=3600",
        "x-content-type-options": "nosniff",
      };
      if (request.method === "HEAD") return new Response(null, { headers });
      return new Response(await download.arrayBuffer(), { headers });
    }

    if (url.pathname === "/asset" && request.method === "GET") {
      if (!ciAuthorized) return json({ error: "Unauthorized" }, 401);
      const assetId = url.searchParams.get("id") || "";
      if (!/^[0-9a-f-]{36}$/i.test(assetId)) return json({ error: "A valid asset id is required." }, 400);
      const lookup = await supabaseRequest(
        env,
        `/rest/v1/glora_media_assets?id=eq.${assetId}&project_id=eq.${PROJECT_ID}&asset_type=eq.image&status=eq.stored&limit=1&select=id,project_id,storage_bucket,storage_path,content_type`
      );
      if (!lookup.ok) return json({ error: "Could not retrieve the source image metadata." }, 502);
      const rows = await lookup.json();
      if (!Array.isArray(rows) || !rows.length || rows[0].storage_bucket !== BUCKET) {
        return json({ error: "Source image not found." }, 404);
      }
      const download = await supabaseRequest(env, `/storage/v1/object/${BUCKET}/${rows[0].storage_path}`);
      if (!download.ok) return json({ error: "Could not download the source image." }, 502);
      return new Response(await download.arrayBuffer(), {
        headers: {
          "content-type": rows[0].content_type || "image/png",
          "cache-control": "no-store",
          "x-glora-source-asset-id": rows[0].id,
        },
      });
    }


    if (url.pathname === "/generate-video" && request.method === "POST") {
      const auth = request.headers.get("authorization") || "";
      const studioPassword = request.headers.get("x-glora-studio-password") || "";
      const authorized =
        (env.GLORA_API_TOKEN && auth === `Bearer ${env.GLORA_API_TOKEN}`) ||
        (env.GLORA_CI_TOKEN && auth === `Bearer ${env.GLORA_CI_TOKEN}`) ||
        (env.GLORA_STUDIO_PASSWORD && studioPassword === env.GLORA_STUDIO_PASSWORD);
      if (!authorized) return json({ error: "Unauthorized" }, 401);

      // Paid model: fail closed until the owner explicitly enables it.
      if (env.GLORA_VIDEO_AI_ENABLED !== "true") {
        return json({
          error: "AI video generation is disabled to prevent unexpected charges.",
          provider: "Cloudflare Workers AI",
          model: VIDEO_MODEL,
          resolution: "720P",
          duration_seconds: VIDEO_CLIP_SECONDS,
          estimated_cost_usd: VIDEO_PRICE_PER_SECOND_720P_USD * VIDEO_CLIP_SECONDS,
        }, 403);
      }
      if (!env.AI || !env.SUPABASE_URL || !env.SUPABASE_SECRET_KEY) {
        return json({ error: "Cloudflare AI or Supabase storage is not configured." }, 503);
      }

      let input;
      try { input = await request.json(); }
      catch { return json({ error: "Expected a JSON request body." }, 400); }
      const sourceAssetId = typeof input.source_asset_id === "string" ? input.source_asset_id : "";
      if (!/^[0-9a-f-]{36}$/i.test(sourceAssetId)) return json({ error: "A valid source_asset_id is required." }, 400);
      const prompt = typeof input.prompt === "string" && input.prompt.trim()
        ? input.prompt.trim()
        : "Premium GLORA COASTLINE campaign film. Preserve the exact eyewear design and frame geometry from the source image. Subtle natural model movement, gentle camera push-in, warm Mediterranean late-afternoon light, sophisticated urban editorial atmosphere. Keep the glasses sharp, clearly visible and unchanged; no morphing, no redesign, no text, no watermark.";
      if (prompt.length > 2500) return json({ error: "prompt must not exceed 2500 characters." }, 400);

      try {
        const lookup = await supabaseRequest(env,
          `/rest/v1/glora_media_assets?id=eq.${sourceAssetId}&project_id=eq.${PROJECT_ID}&asset_type=eq.image&status=eq.stored&limit=1&select=id,storage_bucket,storage_path`
        );
        if (!lookup.ok) return json({ error: "Could not validate the source image." }, 502);
        const rows = await lookup.json();
        if (!Array.isArray(rows) || !rows.length || rows[0].storage_bucket !== BUCKET) {
          return json({ error: "Source image not found in GLORA storage." }, 404);
        }

        // Short-lived signed URL keeps the Supabase bucket private.
        const signedResponse = await supabaseRequest(env,
          `/storage/v1/object/sign/${BUCKET}/${rows[0].storage_path}`,
          { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ expiresIn: 600 }) }
        );
        if (!signedResponse.ok) return json({ error: "Could not create a temporary private image URL." }, 502);
        const signed = await signedResponse.json();
        const signedPath = signed.signedURL || signed.signedUrl;
        if (typeof signedPath !== "string" || !signedPath) return json({ error: "Supabase did not return a signed image URL." }, 502);

        const generated = await env.AI.run(VIDEO_MODEL, {
          image: new URL(signedPath, env.SUPABASE_URL).toString(),
          prompt,
          resolution: "720P",
          duration: VIDEO_CLIP_SECONDS,
          watermark: false,
        });
        const videoUrl = generated?.result?.video || generated?.video;
        if (typeof videoUrl !== "string" || !videoUrl.startsWith("https://")) {
          return json({ error: "Video model returned no downloadable video.", provider_state: generated?.state || "unknown" }, 502);
        }

        // Provider URLs expire; copy the result to private Supabase Storage immediately.
        const videoResponse = await fetch(videoUrl);
        if (!videoResponse.ok) return json({ error: "Could not download the generated video." }, 502);
        const providerType = (videoResponse.headers.get("content-type") || "").split(";")[0].toLowerCase();
        if (providerType && !["video/mp4", "application/octet-stream"].includes(providerType)) {
          return json({ error: "Unsupported video content type.", content_type: providerType }, 415);
        }
        const bytes = new Uint8Array(await videoResponse.arrayBuffer());
        if (!bytes.byteLength || bytes.byteLength > 20 * 1024 * 1024) return json({ error: "Generated video exceeds the 20 MB storage limit." }, 413);

        const assetId = crypto.randomUUID();
        const now = new Date();
        const storagePath = `generated/${now.getUTCFullYear()}/${String(now.getUTCMonth() + 1).padStart(2, "0")}/${assetId}.mp4`;
        const upload = await supabaseRequest(env, `/storage/v1/object/${BUCKET}/${storagePath}`, {
          method: "POST",
          headers: { "content-type": "video/mp4", "x-upsert": "false" },
          body: bytes,
        });
        if (!upload.ok) return json({ error: "Generated video could not be saved to Supabase Storage.", detail: (await upload.text()).slice(0, 800) }, 502);

        const cost = VIDEO_PRICE_PER_SECOND_720P_USD * VIDEO_CLIP_SECONDS;
        const metadata = {
          id: assetId, project_id: PROJECT_ID, asset_type: "video", status: "stored",
          prompt, model: VIDEO_MODEL, storage_bucket: BUCKET, storage_path: storagePath,
          content_type: "video/mp4", file_size_bytes: bytes.byteLength, width: 1280, height: 720,
          reference_assets: [{ id: sourceAssetId, source: "supabase_glora_media_assets", storage_path: rows[0].storage_path, category: "source_image" }],
          generation_metadata: { requested_at: now.toISOString(), provider: "Cloudflare Workers AI", resolution: "720P", duration_seconds: VIDEO_CLIP_SECONDS, estimated_cost_usd: cost, source_asset_id: sourceAssetId },
        };
        const saved = await supabaseRequest(env, "/rest/v1/glora_media_assets", {
          method: "POST", headers: { "content-type": "application/json", "prefer": "return=representation" }, body: JSON.stringify(metadata),
        });
        if (!saved.ok) {
          const detail = (await saved.text()).slice(0, 800);
          await supabaseRequest(env, `/storage/v1/object/${BUCKET}/${storagePath}`, { method: "DELETE" });
          return json({ error: "Video metadata save failed; uploaded object was rolled back.", detail }, 502);
        }
        return json({ ok: true, status: "stored", asset_id: assetId, source_asset_id: sourceAssetId, model: VIDEO_MODEL, storage_bucket: BUCKET, storage_path: storagePath, file_size_bytes: bytes.byteLength, width: 1280, height: 720, duration_seconds: VIDEO_CLIP_SECONDS, estimated_cost_usd: cost });
      } catch (error) {
        return json({ error: "AI video generation or storage failed.", detail: String(error?.message || error) }, 502);
      }
    }


    // MiniMax H3: official hosted API adapter. Locked by default; no generation without explicit billing approval.
    if (url.pathname === "/minimax-h3-video" && request.method === "POST") {
      const auth = request.headers.get("authorization") || "";
      const studioPassword = request.headers.get("x-glora-studio-password") || "";
      const authorized =
        (env.GLORA_API_TOKEN && auth === `Bearer ${env.GLORA_API_TOKEN}`) ||
        (env.GLORA_CI_TOKEN && auth === `Bearer ${env.GLORA_CI_TOKEN}`) ||
        (env.GLORA_STUDIO_PASSWORD && studioPassword === env.GLORA_STUDIO_PASSWORD);
      if (!authorized) return json({ error: "Unauthorized" }, 401);
      if (env.MINIMAX_H3_ENABLED !== "true" || env.MINIMAX_H3_BILLING_CONFIRMED !== "true") {
        return json({
          error: "MiniMax H3 is locked. Confirm API account balance and billing before enabling generation.",
          provider: "MiniMax",
          model: "MiniMax-H3",
          resolution: "768P",
          default_duration_seconds: 5,
          estimated_cost_usd_per_second: 0.08,
          requires_manual_billing_approval: true,
        }, 403);
      }
      if (!env.MINIMAX_H3_API_KEY) return json({ error: "MINIMAX_H3_API_KEY secret is missing from Cloudflare Worker." }, 503);
      if (!env.SUPABASE_URL || !env.SUPABASE_SECRET_KEY) return json({ error: "Supabase storage is not configured." }, 503);

      let input;
      try { input = await request.json(); } catch { return json({ error: "Expected a JSON request body." }, 400); }
      const sourceAssetId = typeof input.source_asset_id === "string" ? input.source_asset_id : "";
      if (!/^[0-9a-f-]{36}$/i.test(sourceAssetId)) return json({ error: "A valid source_asset_id is required." }, 400);
      const duration = Number.isInteger(input.duration_seconds) ? input.duration_seconds : 5;
      if (duration < 4 || duration > 6) return json({ error: "For the initial controlled rollout, duration_seconds must be between 4 and 6." }, 400);
      const prompt = typeof input.prompt === "string" && input.prompt.trim()
        ? input.prompt.trim()
        : "Create a premium GLORA COASTLINE fashion film from the supplied first frame. Preserve the exact sunglasses design, frame geometry, dimensions, material and lens color throughout. Subtle natural model movement, gentle cinematic camera push-in, warm Mediterranean late-afternoon light and refined contemporary urban editorial atmosphere. Keep the glasses sharp, clearly visible and unchanged; no morphing, no redesign, no text, no watermark.";
      if (prompt.length > 2500) return json({ error: "prompt must not exceed 2500 characters." }, 400);

      try {
        const lookup = await supabaseRequest(env,
          `/rest/v1/glora_media_assets?id=eq.${sourceAssetId}&project_id=eq.${PROJECT_ID}&asset_type=eq.image&status=eq.stored&limit=1&select=id,storage_bucket,storage_path`
        );
        if (!lookup.ok) return json({ error: "Could not validate the source image." }, 502);
        const rows = await lookup.json();
        if (!Array.isArray(rows) || !rows.length || rows[0].storage_bucket !== BUCKET) {
          return json({ error: "Source image not found in GLORA storage." }, 404);
        }

        const signedResponse = await supabaseRequest(env,
          `/storage/v1/object/sign/${BUCKET}/${rows[0].storage_path}`,
          { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ expiresIn: 1800 }) }
        );
        if (!signedResponse.ok) return json({ error: "Could not create a temporary private image URL." }, 502);
        const signed = await signedResponse.json();
        const signedPath = signed.signedURL || signed.signedUrl;
        if (typeof signedPath !== "string" || !signedPath) return json({ error: "Supabase did not return a signed image URL." }, 502);
        const firstFrameUrl = new URL(signedPath, env.SUPABASE_URL).toString();

        const createResponse = await fetch("https://api.minimax.io/v2/video_generation", {
          method: "POST",
          headers: { "authorization": `Bearer ${env.MINIMAX_H3_API_KEY}`, "content-type": "application/json" },
          body: JSON.stringify({
            model: "MiniMax-H3",
            content: [
              { type: "text", text: prompt },
              { type: "image_url", image_url: { url: firstFrameUrl }, role: "first_frame" },
            ],
            resolution: "768P",
            duration,
            ratio: "adaptive",
          }),
        });
        const createText = await createResponse.text();
        let created;
        try { created = JSON.parse(createText); } catch { created = null; }
        if (!createResponse.ok) {
          return json({ error: "MiniMax rejected the H3 video request.", provider_status: createResponse.status, detail: createText.slice(0, 1000) }, createResponse.status === 402 ? 402 : 502);
        }
        const taskId = created?.task_id;
        if (typeof taskId !== "string" || !taskId) return json({ error: "MiniMax returned no task_id.", provider_response: created }, 502);
        return json({
          ok: true, status: "queued", provider: "MiniMax", model: "MiniMax-H3",
          task_id: taskId, source_asset_id: sourceAssetId, duration_seconds: duration,
          resolution: "768P", estimated_cost_usd: Number((duration * 0.08).toFixed(4)),
          billing_note: "Estimated output cost; verify actual usage in MiniMax API Usage.",
        }, 202);
      } catch (error) {
        return json({ error: "MiniMax H3 task creation failed.", detail: String(error?.message || error) }, 502);
      }
    }

    // Poll MiniMax H3 task and save the completed MP4 to the private GLORA bucket.
    if (url.pathname === "/minimax-h3-video-status" && request.method === "GET") {
      const auth = request.headers.get("authorization") || "";
      const studioPassword = request.headers.get("x-glora-studio-password") || "";
      const authorized =
        (env.GLORA_API_TOKEN && auth === `Bearer ${env.GLORA_API_TOKEN}`) ||
        (env.GLORA_CI_TOKEN && auth === `Bearer ${env.GLORA_CI_TOKEN}`) ||
        (env.GLORA_STUDIO_PASSWORD && studioPassword === env.GLORA_STUDIO_PASSWORD);
      if (!authorized) return json({ error: "Unauthorized" }, 401);
      if (!env.MINIMAX_H3_API_KEY || !env.SUPABASE_URL || !env.SUPABASE_SECRET_KEY) {
        return json({ error: "MiniMax H3 or Supabase secrets are not configured." }, 503);
      }
      const taskId = url.searchParams.get("task_id") || "";
      const sourceAssetId = url.searchParams.get("source_asset_id") || "";
      if (!/^[0-9]{6,32}$/.test(taskId) || !/^[0-9a-f-]{36}$/i.test(sourceAssetId)) {
        return json({ error: "Valid task_id and source_asset_id parameters are required." }, 400);
      }
      try {
        const poll = await fetch(`https://api.minimax.io/v2/query/video_generation/${encodeURIComponent(taskId)}`, {
          headers: { "authorization": `Bearer ${env.MINIMAX_H3_API_KEY}` },
        });
        const pollText = await poll.text();
        let result;
        try { result = JSON.parse(pollText); } catch { result = null; }
        if (!poll.ok) return json({ error: "MiniMax task lookup failed.", provider_status: poll.status, detail: pollText.slice(0, 800) }, 502);
        const task = result?.task || result;
        const status = String(task?.status || "unknown").toLowerCase();
        if (status !== "succeeded" && status !== "success" && status !== "completed") {
          if (status === "failed" || status === "cancelled" || status === "error") {
            return json({ ok: false, status, error: task?.error?.message || task?.message || "MiniMax video generation failed." }, 502);
          }
          return json({ ok: true, status, task_id: taskId });
        }
        const videoUrl = task?.content?.url || task?.video_url;
        if (typeof videoUrl !== "string") return json({ error: "MiniMax completed the task but returned no video URL." }, 502);
        const parsedVideoUrl = new URL(videoUrl);
        if (parsedVideoUrl.protocol !== "https:" || parsedVideoUrl.username || parsedVideoUrl.password) {
          return json({ error: "MiniMax returned an invalid video URL." }, 502);
        }

        const sourceLookup = await supabaseRequest(env,
          `/rest/v1/glora_media_assets?id=eq.${sourceAssetId}&project_id=eq.${PROJECT_ID}&asset_type=eq.image&status=eq.stored&limit=1&select=id,storage_path`
        );
        if (!sourceLookup.ok) return json({ error: "Could not validate the source image." }, 502);
        const sourceRows = await sourceLookup.json();
        if (!Array.isArray(sourceRows) || !sourceRows.length) return json({ error: "Source image not found." }, 404);

        const videoResponse = await fetch(parsedVideoUrl.toString());
        if (!videoResponse.ok) return json({ error: "Could not download the completed MiniMax video." }, 502);
        const contentType = (videoResponse.headers.get("content-type") || "").split(";")[0].toLowerCase();
        if (contentType && !["video/mp4", "application/octet-stream"].includes(contentType)) {
          return json({ error: "MiniMax returned an unsupported content type.", content_type: contentType }, 415);
        }
        const bytes = new Uint8Array(await videoResponse.arrayBuffer());
        if (!bytes.byteLength || bytes.byteLength > 20 * 1024 * 1024) {
          return json({ error: "Generated video exceeds Supabase's 20 MB limit." }, 413);
        }

        const assetId = crypto.randomUUID();
        const now = new Date();
        const storagePath = `generated/${now.getUTCFullYear()}/${String(now.getUTCMonth() + 1).padStart(2, "0")}/${assetId}.mp4`;
        const upload = await supabaseRequest(env, `/storage/v1/object/${BUCKET}/${storagePath}`, {
          method: "POST", headers: { "content-type": "video/mp4", "x-upsert": "false" }, body: bytes,
        });
        if (!upload.ok) return json({ error: "MiniMax video could not be saved to Supabase Storage.", detail: (await upload.text()).slice(0, 800) }, 502);

        const duration = Number.isInteger(task?.duration) ? task.duration : 5;
        const cost = Number((duration * 0.08).toFixed(4));
        const metadata = {
          id: assetId, project_id: PROJECT_ID, asset_type: "video", status: "stored",
          prompt: "GLORA COASTLINE — MiniMax H3 image-to-video generation.",
          model: "MiniMax-H3", storage_bucket: BUCKET, storage_path: storagePath,
          content_type: "video/mp4", file_size_bytes: bytes.byteLength, width: null, height: null,
          reference_assets: [{ id: sourceAssetId, source: "supabase_glora_media_assets", storage_path: sourceRows[0].storage_path, category: "source_image" }],
          generation_metadata: {
            provider: "MiniMax", requested_at: now.toISOString(), source_asset_id: sourceAssetId,
            minimax_task_id: taskId, resolution: task?.resolution || "768P",
            duration_seconds: duration, estimated_cost_usd: cost, currency: "USD",
            pricing_basis: "MiniMax official H3 768P rate: $0.08/output second; first 5 input images per task free.",
          },
        };
        const saved = await supabaseRequest(env, "/rest/v1/glora_media_assets", {
          method: "POST", headers: { "content-type": "application/json", "prefer": "return=representation" }, body: JSON.stringify(metadata),
        });
        if (!saved.ok) {
          const detail = (await saved.text()).slice(0, 800);
          await supabaseRequest(env, `/storage/v1/object/${BUCKET}/${storagePath}`, { method: "DELETE" });
          return json({ error: "MiniMax video metadata save failed; uploaded object was rolled back.", detail }, 502);
        }
        return json({
          ok: true, status: "stored", asset_id: assetId, source_asset_id: sourceAssetId,
          provider: "MiniMax", model: "MiniMax-H3", storage_bucket: BUCKET,
          storage_path: storagePath, file_size_bytes: bytes.byteLength,
          duration_seconds: duration, resolution: task?.resolution || "768P", estimated_cost_usd: cost,
        });
      } catch (error) {
        return json({ error: "MiniMax task status or storage failed.", detail: String(error?.message || error) }, 502);
      }
    }

    // Agnes Video 2.5 Flash: promotional free tier, but fail closed unless explicitly enabled.
    if (url.pathname === "/agnes-video" && request.method === "POST") {
      const auth = request.headers.get("authorization") || "";
      const studioPassword = request.headers.get("x-glora-studio-password") || "";
      const authorized =
        (env.GLORA_API_TOKEN && auth === `Bearer ${env.GLORA_API_TOKEN}`) ||
        (env.GLORA_CI_TOKEN && auth === `Bearer ${env.GLORA_CI_TOKEN}`) ||
        (env.GLORA_STUDIO_PASSWORD && studioPassword === env.GLORA_STUDIO_PASSWORD);
      if (!authorized) return json({ error: "Unauthorized" }, 401);
      if (env.AGNES_VIDEO_ENABLED !== "true" || env.AGNES_VIDEO_FREE_CONFIRMED !== "true") {
        return json({
          error: "Agnes video is locked. Enable it only after confirming the current account pricing is still $0.",
          provider: "Agnes AI",
          model: AGNES_VIDEO_MODEL,
          promotional_price_usd_per_second: 0,
          requires_manual_free_price_confirmation: true,
        }, 403);
      }
      if (!env.AGNES_API_KEY) return json({ error: "AGNES_API_KEY secret is missing from Cloudflare Worker." }, 503);
      if (!env.SUPABASE_URL || !env.SUPABASE_SECRET_KEY) return json({ error: "Supabase storage is not configured." }, 503);
      let input;
      try { input = await request.json(); } catch { return json({ error: "Expected a JSON request body." }, 400); }
      const sourceAssetId = typeof input.source_asset_id === "string" ? input.source_asset_id : "";
      if (!/^[0-9a-f-]{36}$/i.test(sourceAssetId)) return json({ error: "A valid source_asset_id is required." }, 400);
      const prompt = typeof input.prompt === "string" && input.prompt.trim()
        ? input.prompt.trim()
        : "Create a premium 5-second GLORA COASTLINE fashion film from the supplied first frame. Preserve the exact sunglasses frame shape, dimensions, material and lens color without redesign or morphing. Use subtle natural model movement and a gentle cinematic camera push-in, warm Mediterranean daylight and refined contemporary urban editorial atmosphere. Keep the glasses sharp and clearly visible. No text, no watermark.";
      if (prompt.length > 2500) return json({ error: "prompt must not exceed 2500 characters." }, 400);
      try {
        const lookup = await supabaseRequest(env,
          `/rest/v1/glora_media_assets?id=eq.${sourceAssetId}&project_id=eq.${PROJECT_ID}&asset_type=eq.image&status=eq.stored&limit=1&select=id,storage_bucket,storage_path`
        );
        if (!lookup.ok) return json({ error: "Could not validate the source image." }, 502);
        const rows = await lookup.json();
        if (!Array.isArray(rows) || !rows.length || rows[0].storage_bucket !== BUCKET) return json({ error: "Source image not found in GLORA storage." }, 404);

        const signedResponse = await supabaseRequest(env,
          `/storage/v1/object/sign/${BUCKET}/${rows[0].storage_path}`,
          { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ expiresIn: 1800 }) }
        );
        if (!signedResponse.ok) return json({ error: "Could not create a temporary private image URL." }, 502);
        const signed = await signedResponse.json();
        const signedPath = signed.signedURL || signed.signedUrl;
        if (typeof signedPath !== "string" || !signedPath) return json({ error: "Supabase did not return a signed image URL." }, 502);
        const firstFrameUrl = new URL(signedPath, env.SUPABASE_URL).toString();

        const createResponse = await fetch("https://apihub.agnes-ai.com/v1/videos", {
          method: "POST",
          headers: { "authorization": `Bearer ${env.AGNES_API_KEY}`, "content-type": "application/json" },
          body: JSON.stringify({
            model: AGNES_VIDEO_MODEL,
            prompt,
            mode: "keyframe",
            first_frame: firstFrameUrl,
            seconds: "5",
            size: "720P",
            n: 1,
          }),
        });
        const createText = await createResponse.text();
        let created;
        try { created = JSON.parse(createText); } catch { created = null; }
        if (!createResponse.ok) {
          return json({ error: "Agnes rejected the video request.", provider_status: createResponse.status, detail: createText.slice(0, 1000) }, 502);
        }
        const videoId = created?.video_id || created?.id;
        if (typeof videoId !== "string" || !videoId) return json({ error: "Agnes returned no video_id.", provider_response: created }, 502);
        return json({
          ok: true,
          status: created.status || "queued",
          provider: "Agnes AI",
          model: AGNES_VIDEO_MODEL,
          video_id: videoId,
          source_asset_id: sourceAssetId,
          duration_seconds: 5,
          resolution: "720P",
          estimated_cost_usd: 0,
          note: "Promotional $0 price; confirm it remains active in the Agnes account before each activation.",
        }, 202);
      } catch (error) {
        return json({ error: "Agnes video task creation failed.", detail: String(error?.message || error) }, 502);
      }
    }

    // Poll an Agnes task and persist its completed MP4 in the private GLORA bucket.
    if (url.pathname === "/agnes-video-status" && request.method === "GET") {
      const auth = request.headers.get("authorization") || "";
      const studioPassword = request.headers.get("x-glora-studio-password") || "";
      const authorized =
        (env.GLORA_API_TOKEN && auth === `Bearer ${env.GLORA_API_TOKEN}`) ||
        (env.GLORA_CI_TOKEN && auth === `Bearer ${env.GLORA_CI_TOKEN}`) ||
        (env.GLORA_STUDIO_PASSWORD && studioPassword === env.GLORA_STUDIO_PASSWORD);
      if (!authorized) return json({ error: "Unauthorized" }, 401);
      if (!env.AGNES_API_KEY || !env.SUPABASE_URL || !env.SUPABASE_SECRET_KEY) return json({ error: "Agnes or Supabase secrets are not configured." }, 503);
      const videoId = url.searchParams.get("video_id") || "";
      const sourceAssetId = url.searchParams.get("source_asset_id") || "";
      if (!videoId || videoId.length > 256 || !/^[0-9a-f-]{36}$/i.test(sourceAssetId)) return json({ error: "Valid video_id and source_asset_id parameters are required." }, 400);
      try {
        const pollUrl = new URL("https://apihub.agnes-ai.com/agnesapi");
        pollUrl.searchParams.set("video_id", videoId);
        pollUrl.searchParams.set("model_name", AGNES_VIDEO_MODEL);
        const poll = await fetch(pollUrl, { headers: { "authorization": `Bearer ${env.AGNES_API_KEY}` } });
        const pollText = await poll.text();
        let state;
        try { state = JSON.parse(pollText); } catch { state = null; }
        if (!poll.ok) return json({ error: "Agnes status lookup failed.", provider_status: poll.status, detail: pollText.slice(0, 800) }, 502);
        const status = String(state?.status || "unknown").toLowerCase();
        if (status !== "completed" && status !== "succeeded" && status !== "success") {
          if (status === "failed" || status === "error") return json({ ok: false, status, error: state?.error || state?.message || "Agnes video generation failed." }, 502);
          return json({ ok: true, status, progress: state?.progress ?? null, video_id: videoId });
        }
        const videoUrl = state?.url || state?.metadata?.url;
        if (typeof videoUrl !== "string") return json({ error: "Agnes marked the task complete but returned no video URL." }, 502);
        const parsedVideoUrl = new URL(videoUrl);
        if (parsedVideoUrl.protocol !== "https:" || parsedVideoUrl.username || parsedVideoUrl.password) return json({ error: "Agnes returned an invalid video URL." }, 502);

        const sourceLookup = await supabaseRequest(env,
          `/rest/v1/glora_media_assets?id=eq.${sourceAssetId}&project_id=eq.${PROJECT_ID}&asset_type=eq.image&status=eq.stored&limit=1&select=id,storage_path`
        );
        if (!sourceLookup.ok) return json({ error: "Could not validate the source image." }, 502);
        const sourceRows = await sourceLookup.json();
        if (!Array.isArray(sourceRows) || !sourceRows.length) return json({ error: "Source image not found." }, 404);

        const videoResponse = await fetch(parsedVideoUrl.toString());
        if (!videoResponse.ok) return json({ error: "Could not download the completed Agnes video." }, 502);
        const type = (videoResponse.headers.get("content-type") || "").split(";")[0].toLowerCase();
        if (type && !["video/mp4", "application/octet-stream"].includes(type)) return json({ error: "Agnes returned an unsupported content type.", content_type: type }, 415);
        const bytes = new Uint8Array(await videoResponse.arrayBuffer());
        if (!bytes.byteLength || bytes.byteLength > 20 * 1024 * 1024) return json({ error: "Generated video exceeds Supabase's 20 MB limit." }, 413);

        const assetId = crypto.randomUUID();
        const now = new Date();
        const storagePath = `generated/${now.getUTCFullYear()}/${String(now.getUTCMonth() + 1).padStart(2, "0")}/${assetId}.mp4`;
        const upload = await supabaseRequest(env, `/storage/v1/object/${BUCKET}/${storagePath}`, {
          method: "POST", headers: { "content-type": "video/mp4", "x-upsert": "false" }, body: bytes,
        });
        if (!upload.ok) return json({ error: "Agnes video could not be saved to Supabase Storage.", detail: (await upload.text()).slice(0, 800) }, 502);
        const metadata = {
          id: assetId, project_id: PROJECT_ID, asset_type: "video", status: "stored",
          prompt: "GLORA COASTLINE — Agnes Video 2.5 Flash image-to-video generation.",
          model: AGNES_VIDEO_MODEL, storage_bucket: BUCKET, storage_path: storagePath,
          content_type: "video/mp4", file_size_bytes: bytes.byteLength, width: 1280, height: 720,
          reference_assets: [{ id: sourceAssetId, source: "supabase_glora_media_assets", storage_path: sourceRows[0].storage_path, category: "source_image" }],
          generation_metadata: { provider: "Agnes AI", requested_at: now.toISOString(), source_asset_id: sourceAssetId, agnes_video_id: videoId, resolution: "720P", duration_seconds: 5, promotional_cost_usd: 0, pricing_note: "Limited-time promotional price; verify in Agnes console." },
        };
        const saved = await supabaseRequest(env, "/rest/v1/glora_media_assets", {
          method: "POST", headers: { "content-type": "application/json", "prefer": "return=representation" }, body: JSON.stringify(metadata),
        });
        if (!saved.ok) {
          const detail = (await saved.text()).slice(0, 800);
          await supabaseRequest(env, `/storage/v1/object/${BUCKET}/${storagePath}`, { method: "DELETE" });
          return json({ error: "Video metadata save failed; uploaded object was rolled back.", detail }, 502);
        }
        return json({ ok: true, status: "stored", asset_id: assetId, source_asset_id: sourceAssetId, provider: "Agnes AI", model: AGNES_VIDEO_MODEL, storage_bucket: BUCKET, storage_path: storagePath, file_size_bytes: bytes.byteLength, width: 1280, height: 720, duration_seconds: 5, estimated_cost_usd: 0 });
      } catch (error) {
        return json({ error: "Agnes video status or storage failed.", detail: String(error?.message || error) }, 502);
      }
    }

    if (url.pathname === "/video" && request.method === "POST") {
      if (!ciAuthorized) return json({ error: "Unauthorized" }, 401);
      if (!env.SUPABASE_URL || !env.SUPABASE_SECRET_KEY) return json({ error: "Supabase storage is not configured." }, 503);
      const sourceAssetId = url.searchParams.get("source_asset_id") || "";
      if (!/^[0-9a-f-]{36}$/i.test(sourceAssetId)) return json({ error: "A valid source_asset_id is required." }, 400);
      const sourceLookup = await supabaseRequest(
        env,
        `/rest/v1/glora_media_assets?id=eq.${sourceAssetId}&project_id=eq.${PROJECT_ID}&asset_type=eq.image&status=eq.stored&limit=1&select=id,project_id,storage_path`
      );
      if (!sourceLookup.ok) return json({ error: "Could not validate the source image." }, 502);
      const sourceRows = await sourceLookup.json();
      if (!Array.isArray(sourceRows) || !sourceRows.length) return json({ error: "Source image does not exist." }, 404);
      const contentType = (request.headers.get("content-type") || "").split(";")[0].toLowerCase();
      if (contentType !== "video/mp4") return json({ error: "Only video/mp4 uploads are accepted." }, 415);
      const videoBytes = new Uint8Array(await request.arrayBuffer());
      if (!videoBytes.byteLength || videoBytes.byteLength > 20 * 1024 * 1024) {
        return json({ error: "Video must be between 1 byte and 20 MB." }, 413);
      }
      const assetId = crypto.randomUUID();
      const now = new Date();
      const storagePath = `generated/${now.getUTCFullYear()}/${String(now.getUTCMonth() + 1).padStart(2, "0")}/${assetId}.mp4`;
      const upload = await supabaseRequest(env, `/storage/v1/object/${BUCKET}/${storagePath}`, {
        method: "POST",
        headers: { "content-type": "video/mp4", "x-upsert": "false" },
        body: videoBytes,
      });
      if (!upload.ok) return json({ error: "Video could not be uploaded to Supabase Storage.", detail: (await upload.text()).slice(0, 800) }, 502);
      const metadata = {
        id: assetId,
        project_id: PROJECT_ID,
        asset_type: "video",
        status: "stored",
        prompt: "GLORA first Instagram Reel montage: vertical 9:16 Ken Burns camera movement, blurred ambient background, GLORA / COASTLINE typography; created from an existing approved campaign image without AI video generation.",
        model: "ffmpeg-ken-burns",
        storage_bucket: BUCKET,
        storage_path: storagePath,
        content_type: "video/mp4",
        file_size_bytes: videoBytes.byteLength,
        width: 1080,
        height: 1920,
        reference_assets: [{ id: sourceAssetId, source: "supabase_glora_media_assets", storage_path: sourceRows[0].storage_path, category: "source_image" }],
        generation_metadata: {
          provider: "GitHub Actions + FFmpeg",
          requested_at: now.toISOString(),
          source_asset_id: sourceAssetId,
          duration_seconds: 8,
          fps: 25,
          format: "9:16",
          audio: "none",
          animation: "slow_centered_zoom_with_blurred_background",
        },
      };
      const saved = await supabaseRequest(env, "/rest/v1/glora_media_assets", {
        method: "POST",
        headers: { "content-type": "application/json", "prefer": "return=representation" },
        body: JSON.stringify(metadata),
      });
      if (!saved.ok) {
        const detail = (await saved.text()).slice(0, 800);
        await supabaseRequest(env, `/storage/v1/object/${BUCKET}/${storagePath}`, { method: "DELETE" });
        return json({ error: "Video uploaded but metadata persistence failed; object was rolled back.", detail }, 502);
      }
      return json({ ok: true, status: "stored", asset_id: assetId, source_asset_id: sourceAssetId, storage_bucket: BUCKET, storage_path: storagePath, file_size_bytes: videoBytes.byteLength, width: 1080, height: 1920, duration_seconds: 8 });
    }

    if (url.pathname !== "/generate" || request.method !== "POST") {
      return json({ error: "Not found" }, 404);
    }

    if (!env.GLORA_API_TOKEN) {
      return json({ error: "Worker is not configured: GLORA_API_TOKEN secret is missing." }, 503);
    }

    const auth = request.headers.get("authorization") || "";
    const studioPassword = request.headers.get("x-glora-studio-password") || "";
    const apiAuthorized = Boolean((env.GLORA_API_TOKEN && auth === `Bearer ${env.GLORA_API_TOKEN}`) || (env.GLORA_CI_TOKEN && auth === `Bearer ${env.GLORA_CI_TOKEN}`));
    const studioAuthorized = Boolean(env.GLORA_STUDIO_PASSWORD && studioPassword === env.GLORA_STUDIO_PASSWORD);
    if (!apiAuthorized && !studioAuthorized) return json({ error: "Unauthorized" }, 401);

    if (!env.AI) {
      return json({ error: "Workers AI binding AI is missing." }, 503);
    }

    if (!env.SUPABASE_URL || !env.SUPABASE_SECRET_KEY) {
      return json({ error: "Supabase storage is not configured. Add SUPABASE_URL and SUPABASE_SECRET_KEY as Worker secrets." }, 503);
    }

    let input;
    try {
      input = await request.json();
    } catch {
      return json({ error: "Expected a JSON request body." }, 400);
    }

    const prompt = typeof input.prompt === "string" ? input.prompt.trim() : "";
    if (!prompt || prompt.length > MAX_PROMPT_LENGTH) {
      return json({ error: `prompt is required and must be at most ${MAX_PROMPT_LENGTH} characters.` }, 400);
    }

    const width = Number.isInteger(input.width) ? input.width : 1024;
    const height = Number.isInteger(input.height) ? input.height : 1024;
    if (width < 256 || width > 1920 || height < 256 || height > 1920) {
      return json({ error: "width and height must each be between 256 and 1920." }, 400);
    }

    const refs = Array.isArray(input.reference_images) ? input.reference_images : [];
    if (refs.length > 4) {
      return json({ error: "A maximum of 4 reference images is supported." }, 400);
    }
    const referenceProfileId = typeof input.reference_profile === "string" ? input.reference_profile : "product_geometry";
    const productModelId = typeof input.product_model === "string" ? input.product_model : "retro_rectangular";
    if (!PRODUCT_MODELS[productModelId]) {
      return json({ error: "product_model must be retro_rectangular, oval or bold_tortoise." }, 400);
    }

    try {
      // Keep the 9B model within a conservative daily budget on the Workers AI free allocation.
      const utcDayStart = new Date();
      utcDayStart.setUTCHours(0, 0, 0, 0);
      const usageResponse = await supabaseRequest(
        env,
        `/rest/v1/glora_media_assets?project_id=eq.${PROJECT_ID}&asset_type=eq.image&status=eq.stored&created_at=gte.${encodeURIComponent(utcDayStart.toISOString())}&select=id`
      );
      if (!usageResponse.ok) {
        return json({ error: "Could not verify today's GLORA image-generation allowance; generation is paused to protect the quota." }, 503);
      }
      const usageRows = await usageResponse.json();
      if (!Array.isArray(usageRows)) {
        return json({ error: "Daily image-generation usage returned an invalid response; generation is paused." }, 503);
      }
      if (usageRows.length >= MAX_DAILY_IMAGE_GENERATIONS) {
        return json({
          error: "Daily GLORA image-generation limit reached. The allowance resets at 00:00 UTC.",
          daily_limit: MAX_DAILY_IMAGE_GENERATIONS,
          used_today: usageRows.length,
          reset_at: new Date(utcDayStart.getTime() + 24 * 60 * 60 * 1000).toISOString(),
        }, 429);
      }

      const loadedReferences = await loadReferenceImages(referenceProfileId, productModelId);
      const allReferences = [...loadedReferences.images, ...refs];
      if (allReferences.length > 4) {
        return json({ error: "A maximum of 4 reference images is supported, including GLORA library references." }, 400);
      }
      const generationPrompt = `${prompt}\n\nGLORA CREATIVE CONTROL — ${loadedReferences.profile.label}. ${loadedReferences.profile.instructions}`;

      const form = new FormData();
      form.append("prompt", generationPrompt);
      form.append("width", String(width));
      form.append("height", String(height));

      for (let i = 0; i < loadedReferences.images.length; i++) {
        const ref = loadedReferences.images[i];
        form.append(`input_image_${i}`, new Blob([ref.bytes], { type: ref.mime_type }), `glora-reference-${ref.id}.jpg`);
      }

      for (let i = 0; i < refs.length; i++) {
        const ref = refs[i];
        if (!ref || typeof ref.base64 !== "string") {
          return json({ error: `reference_images[${i}] must contain a base64 string.` }, 400);
        }
        const bytes = decodeBase64(ref.base64);
        const mime = typeof ref.mime_type === "string" && ref.mime_type.startsWith("image/")
          ? ref.mime_type
          : "image/jpeg";
        form.append(`input_image_${i + loadedReferences.images.length}`, new Blob([bytes], { type: mime }), `reference-${i}`);
      }

      const serialized = new Response(form);
      const result = await env.AI.run(DEFAULT_MODEL, {
        multipart: {
          body: serialized.body,
          contentType: serialized.headers.get("content-type"),
        },
      });

      if (!result || typeof result.image !== "string") {
        return json({ error: "The image model returned an unexpected response." }, 502);
      }

      const binary = atob(result.image);
      const output = new Uint8Array(binary.length);
      for (let i = 0; i < binary.length; i++) output[i] = binary.charCodeAt(i);

      const assetId = crypto.randomUUID();
      const now = new Date();
      const storagePath = `generated/${now.getUTCFullYear()}/${String(now.getUTCMonth() + 1).padStart(2, "0")}/${assetId}.png`;

      const upload = await supabaseRequest(
        env,
        `/storage/v1/object/${BUCKET}/${storagePath}`,
        {
          method: "POST",
          headers: {
            "content-type": "image/png",
            "x-upsert": "false",
          },
          body: output,
        }
      );

      if (!upload.ok) {
        const detail = (await upload.text()).slice(0, 1000);
        return json({ error: "Generated image could not be saved to Supabase Storage.", detail }, 502);
      }

      const metadata = {
        id: assetId,
        project_id: PROJECT_ID,
        asset_type: "image",
        status: "stored",
        prompt: generationPrompt,
        model: DEFAULT_MODEL,
        storage_bucket: BUCKET,
        storage_path: storagePath,
        content_type: "image/png",
        file_size_bytes: output.byteLength,
        width,
        height,
        reference_assets: [
          ...loadedReferences.images.map((ref, index) => ({
            index,
            id: ref.id,
            label: ref.label,
            source: "github_glora_reference_catalog",
            path: ref.path,
            category: ref.category,
            intended_use: ref.intended_use,
            mime_type: ref.mime_type,
          })),
          ...refs.map((ref, index) => ({
            index: index + loadedReferences.images.length,
            label: typeof ref.label === "string" ? ref.label.slice(0, 160) : null,
            mime_type: typeof ref.mime_type === "string" ? ref.mime_type : "image/jpeg",
          })),
        ],
        generation_metadata: {
          requested_at: now.toISOString(),
          provider: "Cloudflare Workers AI",
          reference_profile: referenceProfileId,
          reference_catalog_version: loadedReferences.catalog_version,
          reference_collection: loadedReferences.collection,
          reference_product_model: loadedReferences.product_model,
          product_model_id: productModelId,
          reference_count: allReferences.length,
        },
      };

      const saved = await supabaseRequest(env, "/rest/v1/glora_media_assets", {
        method: "POST",
        headers: {
          "content-type": "application/json",
          "prefer": "return=representation",
        },
        body: JSON.stringify(metadata),
      });

      if (!saved.ok) {
        const detail = (await saved.text()).slice(0, 1000);
        await supabaseRequest(
          env,
          `/storage/v1/object/${BUCKET}/${storagePath}`,
          { method: "DELETE" }
        );
        return json({ error: "Image was generated but its metadata could not be saved; the uploaded file was rolled back.", detail }, 502);
      }

      return json({
        ok: true,
        asset_id: assetId,
        status: "stored",
        model: DEFAULT_MODEL,
        storage_bucket: BUCKET,
        storage_path: storagePath,
        file_size_bytes: output.byteLength,
        width,
        height,
        product_model: productModelId,
        reference_count: allReferences.length,
        reference_assets: loadedReferences.images.map(ref => ({ id: ref.id, path: ref.path, category: ref.category })),
      });
    } catch (error) {
      return json({ error: "Image generation or storage failed.", detail: String(error?.message || error) }, 502);
    }
  },
};

// First GLORA Reel montage pipeline trigger [create-video].

// GLORA daily generation workflow trigger: [generate-test]

// GLORA retry trigger after shell continuation fix [generate-test]

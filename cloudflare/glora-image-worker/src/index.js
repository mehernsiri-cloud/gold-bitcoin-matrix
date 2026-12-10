const DEFAULT_MODEL = "@cf/black-forest-labs/flux-2-klein-4b";
const ALLOWED_MODELS = new Set([DEFAULT_MODEL, "@cf/black-forest-labs/flux-2-klein-9b"]);
const PROJECT_ID = "76ef8a4d-fe79-4cee-bca1-add13d164989";
const BUCKET = "glora-generated-media";
const MAX_PROMPT_LENGTH = 6000;
const MAX_INPUT_IMAGE_BYTES = 2_000_000;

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
  <label>Description de l'image</label><textarea id="p" required>A photorealistic premium studio product photograph of a single pair of contemporary black acetate sunglasses, soft-sport lifestyle design, refined comfortable proportions, subtle sculptural temples, high-quality dark lenses, understated luxury, three-quarter front view, isolated on a warm light grey seamless background, soft professional lighting, crisp realistic material details, no logo, no text, no watermark.</textarea>
  <label>Modèle IA</label><select id="m"><option value="@cf/black-forest-labs/flux-2-klein-4b">FLUX.2 Klein 4B — rapide (référence)</option><option value="@cf/black-forest-labs/flux-2-klein-9b">FLUX.2 Klein 9B — qualité à tester</option></select>
  <label>Format</label><select id="s"><option value="1024">1024 × 1024</option><option value="768">768 × 768</option></select><button id="b">Générer et enregistrer</button></form>
  <h3>Résultat</h3><pre id="r">En attente.</pre><p><small>Le mot de passe n'est pas conservé par cette page.</small></p></main>
  <script>document.getElementById('f').onsubmit=async e=>{e.preventDefault();let b=document.getElementById('b'),r=document.getElementById('r'),s=+document.getElementById('s').value;b.disabled=true;r.textContent='Génération en cours…';try{let x=await fetch('/generate',{method:'POST',headers:{'content-type':'application/json','x-glora-studio-password':document.getElementById('pw').value},body:JSON.stringify({prompt:document.getElementById('p').value,width:s,height:s,model:document.getElementById('m').value})});r.textContent=JSON.stringify(await x.json(),null,2)}catch(e){r.textContent=e.message}finally{b.disabled=false}}</script></html>`, {headers:{"content-type":"text/html; charset=utf-8","cache-control":"no-store","x-content-type-options":"nosniff","referrer-policy":"no-referrer"}});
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
        storage_configured: Boolean(env.SUPABASE_URL && env.SUPABASE_SECRET_KEY),
      });
    }

    if (url.pathname !== "/generate" || request.method !== "POST") {
      return json({ error: "Not found" }, 404);
    }

    if (!env.GLORA_API_TOKEN) {
      return json({ error: "Worker is not configured: GLORA_API_TOKEN secret is missing." }, 503);
    }

    const auth = request.headers.get("authorization") || "";
    const studioPassword = request.headers.get("x-glora-studio-password") || "";
    const apiAuthorized = Boolean(env.GLORA_API_TOKEN && auth === `Bearer ${env.GLORA_API_TOKEN}`);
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

    const model = typeof input.model === "string" && ALLOWED_MODELS.has(input.model) ? input.model : DEFAULT_MODEL;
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

    try {
      const form = new FormData();
      form.append("prompt", prompt);
      form.append("width", String(width));
      form.append("height", String(height));

      for (let i = 0; i < refs.length; i++) {
        const ref = refs[i];
        if (!ref || typeof ref.base64 !== "string") {
          return json({ error: `reference_images[${i}] must contain a base64 string.` }, 400);
        }
        const bytes = decodeBase64(ref.base64);
        const mime = typeof ref.mime_type === "string" && ref.mime_type.startsWith("image/")
          ? ref.mime_type
          : "image/jpeg";
        form.append(`input_image_${i}`, new Blob([bytes], { type: mime }), `reference-${i}`);
      }

      const serialized = new Response(form);
      const result = await env.AI.run(model, {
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
        prompt,
        model: DEFAULT_MODEL,
        storage_bucket: BUCKET,
        storage_path: storagePath,
        content_type: "image/png",
        file_size_bytes: output.byteLength,
        width,
        height,
        reference_assets: refs.map((ref, index) => ({
          index,
          label: typeof ref.label === "string" ? ref.label.slice(0, 160) : null,
          mime_type: typeof ref.mime_type === "string" ? ref.mime_type : "image/jpeg",
        })),
        generation_metadata: {
          requested_at: now.toISOString(),
          provider: "Cloudflare Workers AI",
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
      });
    } catch (error) {
      return json({ error: "Image generation or storage failed.", detail: String(error?.message || error) }, 502);
    }
  },
};

const MODEL = "@cf/black-forest-labs/flux-2-klein-4b";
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
      "access-control-allow-headers": "authorization, content-type",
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

    if (url.pathname === "/health" && request.method === "GET") {
      return json({ ok: true, service: "glora-image-worker", model: MODEL });
    }

    if (url.pathname !== "/generate" || request.method !== "POST") {
      return json({ error: "Not found" }, 404);
    }

    if (!env.GLORA_API_TOKEN) {
      return json({ error: "Worker is not configured: GLORA_API_TOKEN secret is missing." }, 503);
    }

    const auth = request.headers.get("authorization") || "";
    if (auth !== `Bearer ${env.GLORA_API_TOKEN}`) {
      return json({ error: "Unauthorized" }, 401);
    }

    if (!env.AI) {
      return json({ error: "Workers AI binding AI is missing." }, 503);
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
      const result = await env.AI.run(MODEL, {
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

      return new Response(output, {
        status: 200,
        headers: {
          "content-type": "image/png",
          "content-length": String(output.byteLength),
          "cache-control": "no-store",
          "x-glora-model": MODEL,
          "access-control-allow-origin": "*",
        },
      });
    } catch (error) {
      return json({ error: "Image generation failed.", detail: String(error?.message || error) }, 502);
    }
  },
};

# GLORA — UAE creative test / still-image production brief

Status: READY_FOR_CLOUDFLARE_IMAGE_GENERATION — pending visual confirmation of THE OBJECT reference  
Created: 2026-12-11  
Purpose: prepare one campaign still per concept for the first UAE Instagram test. This document is a production brief, not evidence that any product is manufactured or available for sale.

## Test design

Three distinct product concepts are tested. This is a combined product-concept / audience / positioning test, not a controlled A/B test of a single creative variable.

- Audience: UAE, 20–35, English-first.
- Exact test prices (USD): THE CITY EDIT — Retro Rectangular: **$99**; THE SOFT STATEMENT — Oval: **$120**; THE OBJECT — Bold Tortoise: **$120**.
- Deliverable per concept: one Instagram Feed still, portrait 4:5 (target 1080 × 1350).
- Each still will later become the first frame of its matching 6-second vertical Reel (9:16).
- Use each model's exact price consistently in its caption, landing-page/waitlist test and any other campaign copy. Do not use the former broad USD 75–120 price range.
- Do not add a visible price to the image; price belongs in the caption/landing-page test so the visual remains premium and uncluttered.
- Do not generate GLORA lettering/logo inside the image. Add brand typography in post-production to avoid misspellings.
- No AI-generated text in the image.
- Do not claim UV rating, polarized lenses, material, durability, fit, certification or availability unless independently verified.
- These are clearly labelled concept visuals. Do not present them as finished stock or supplier-approved products.

## Product geometry and colour — mandatory

Use the actual product-reference images as the source of truth for geometry AND colour. Preserve silhouette, lens shape, bridge, rim thickness, temple width, hinge position, proportions, frame hue/material/gloss, lens hue/tint/transparency and visible reflections. Do not redesign, embellish, simplify, recolour or substitute the frame. Lifestyle references guide mood and composition only; they must never override product geometry or colour.

## 1. THE CITY EDIT — Retro Rectangular

- Target: men.
- Exact test price: **USD 99**.
- Product refs: `product_retro_front`, `product_retro_three_quarter`, `product_retro_side`, `product_retro_detail`.
- Observed reference colours: glossy deep-black frame; warm amber/orange lenses. Preserve the exact tone and lens transparency from the source images.
- Lifestyle refs: all seven `lifestyle_*` entries associated with THE CITY EDIT.
- Positioning: urban, contemporary, understated confidence.
- Visual: premium candid editorial portrait of a stylish man aged 25–32 in a modern Dubai urban setting; warm late-afternoon light, architectural lines, restrained neutral wardrobe, natural expression. Sunglasses clearly visible and in sharp focus. Frame must match the Retro Rectangular references exactly.
- Composition: subject occupies the right or central third with clean negative space; crop-safe for 4:5 feed.
- Campaign line for later typesetting: “Your city. Your style.”
- Avoid: cliché luxury props, supercars, exaggerated fashion posing, overly futuristic architecture, visible logos, text, watermarks.

## 2. THE SOFT STATEMENT — Oval

- Target: women.
- Exact test price: **USD 120**.
- Product refs: `product_oval_front`, `product_oval_three_quarter`.
- Observed reference colours: deep burgundy/plum frame; translucent mauve/rose-pink lenses. Preserve the exact tone and lens transparency from the source images.
- Positioning: subtle, sophisticated, effortless femininity.
- Visual: premium natural-light editorial portrait of a stylish woman aged 23–32; soft warm daylight, calm contemporary UAE setting, refined minimal styling, natural skin texture and expression. Oval sunglasses clearly visible and in sharp focus. Frame must match the Oval references exactly.
- Composition: close or medium close-up, flattering but authentic; calm background and crop-safe 4:5.
- Campaign line for later typesetting: “Quiet style. Strong presence.”
- Avoid: beauty-filter skin, heavy makeup, bridal cues, exaggerated luxury signals, visible logos, text, watermarks.

## 3. THE OBJECT — Bold Tortoise

- Target: women.
- Exact test price: **USD 120**.
- Product refs: `product_bold_tortoise_front`, `product_bold_tortoise_three_quarter`, `product_bold_tortoise_side`, `product_bold_tortoise_detail`.
- Observed reference colours: dark espresso/near-black frame; pale warm-yellow lenses.
- **Reference mismatch to resolve:** despite the model name “Bold Tortoise”, the current reference images do not clearly show a tortoiseshell pattern; they appear predominantly dark and uniform. Do not invent a tortoise pattern. Keep this model out of generation until the founder confirms that these are the intended references or supplies the correct tortoise-colour reference.
- Positioning: bold, creative, fashion-forward statement accessory.
- Visual: high-end fashion editorial portrait of a confident woman aged 24–34; graphic but tasteful light/shadow, contemporary art/design environment, strong clean styling. The sunglasses are the hero and must match the current product references exactly; do not add a tortoiseshell pattern that is not visible in the source.
- Composition: distinctive but not theatrical; sunglasses prominent; crop-safe 4:5.
- Campaign line for later typesetting: “Not just an accessory.”
- Avoid: costume styling, exaggerated oversized redesign, altered tortoise pattern, visible logos, text, watermarks.

## Shared image-generation constraints

1. Use Cloudflare Workers AI FLUX 2 Klein 9B for still images; never call MiniMax for this phase.
2. Send the maximum useful number of matching product references (up to the model's four-image limit); never sacrifice a product reference for a lifestyle image; lifestyle mood is described in text.
3. Use the actual product-reference images as image inputs, not merely textual descriptions or filenames.
4. Use lifestyle references only as art-direction inspiration.
5. Generate one candidate per model initially. No batches or alternate variations.
6. If frame geometry is visibly inconsistent with the source, reject the candidate; do not spend another generation until the prompt/reference setup is corrected.
7. Keep the eyewear unobstructed, with both lenses and bridge readable. No hair, hands or reflections covering the frame.
8. Photorealistic commercial fashion photography; natural anatomy, realistic hands/ears, realistic lens reflections and skin texture.
9. No brand logo, typography, captions, price or CTA baked into the image. These will be applied in a deterministic post-production step.
10. Export master at 4:5, highest practical resolution. Create a separate 9:16 crop only after approval for Reel first-frame use.

## Matching Reel direction (for later production)

Each 6-second Reel uses its approved still as the first frame. Motion should be subtle and preserve the glasses: gentle camera push-in or slight subject movement, no frame morphing, no lens-shape changes, no cuts that alter product appearance. Add typography, logo, sound and CTA in post-production. No AI video generation until the stills have been reviewed and the user explicitly approves paid generation.

## Review checklist

- [ ] Frame silhouette matches product references.
- [ ] Lens shape, bridge, rims and temples remain faithful.
- [ ] Correct target audience and campaign mood.
- [ ] Sunglasses are clearly visible and unobstructed.
- [ ] Premium but credible UAE context.
- [ ] No invented technical claims, text, logo or watermark.
- [ ] Concept status is disclosed in caption/landing page.
- [ ] Exact model-specific price is consistent in caption and landing-page test.
- [ ] Still approved before any paid video generation.

## Measurement reminder

Measure image and Reel results separately. Record reach, impressions, saves, shares, profile visits, follows, link clicks, video views and average watch time where available. Low reach is inconclusive. Attention metrics indicate creative interest; commercial demand requires a subsequent transparent landing-page / waitlist / qualified-intent test at the exact model-specific price.

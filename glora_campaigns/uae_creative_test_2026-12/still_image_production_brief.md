# GLORA — UAE creative test / still-image production brief

Status: CREATIVE_DIRECTION_REVISED — founder feedback incorporated: distinct summer worlds, unique poses and stronger photographic detail; awaiting approval before regeneration  
Created: 2026-12-11  
Purpose: prepare one campaign still per concept for the first UAE Instagram test. This document is a production brief, not evidence that any product is manufactured or available for sale.

## Test design

Three distinct product concepts are tested. This is a combined product-concept / audience / positioning test, not a controlled A/B test of a single creative variable.

- Audience: UAE, 20–35, English-first.
- Exact test prices (USD): THE CITY EDIT — Retro Rectangular: **$99**; THE SOFT STATEMENT — Oval: **$120**; THE OBJECT — Bold Tortoise: **$120**.
- Deliverable per concept: one Instagram Feed still, portrait 4:5. Generate at the highest stable native detail supported by FLUX 2 Klein 9B; target 1024 × 1280 for this pass, then upscale only if needed for final delivery. Do not generate square masters for the feed test.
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
- Positioning: summer freedom, contemporary masculine style, travel and sun; relaxed confidence rather than corporate city dressing.
- Visual: premium sun-drenched summer fashion editorial of a stylish man aged 25–32 in an exotic-but-credible coastal setting: Mediterranean/UAE shoreline, warm stone, turquoise sea glimpses, sunlit terrace or coastal road, subtle wind and natural movement. Light summer linen or refined resort-casual wardrobe, warm direct sunlight with controlled highlights, rich environmental depth and tactile detail. It must feel like a real summer escape for a 20–35 UAE audience, not a business district or office campaign. Sunglasses are the hero, large enough to inspect, tack-sharp and faithful to the Retro Rectangular references.
- Composition: cinematic medium close-up or three-quarter portrait with a layered coastal background; subject and glasses in crisp focus, natural depth of field, crop-safe for 4:5 feed and future 9:16 motion crop.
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
- **Founder confirmation:** the current references are approved for THE OBJECT. They show a predominantly dark, uniform espresso/near-black frame with pale warm-yellow lenses. Preserve this appearance exactly; do not invent or add a tortoiseshell pattern.
- Positioning: bold, creative, fashion-forward summer statement; expressive, sensual and adventurous without becoming inaccessible luxury advertising.
- Visual: high-end sunlit exotic-summer editorial portrait of a confident woman aged 24–34 in a refined tropical/coastal escape: lush palms or sculptural greenery, sun-warmed natural textures, a striking pool or sea colour in the distance, bright sunlight and beautiful natural shadow. Modern resort styling with a confident creative edge; rich but tasteful colour, premium editorial detail, believable skin texture and a strong sense of place. Clearly different from the urban/corporate Oval campaign and from THE CITY EDIT coastal menswear story. The sunglasses are the hero and must match the current product references exactly; do not add a tortoiseshell pattern that is not visible in the source.
- Composition: fashion-editorial close or medium portrait with environmental context, visually layered background, glasses prominent and tack-sharp; crop-safe 4:5 and future 9:16 motion crop.
- Campaign line for later typesetting: “Not just an accessory.”
- Avoid: costume styling, exaggerated oversized redesign, altered tortoise pattern, visible logos, text, watermarks.

## Revised creative direction after first founder review

The founder rated the first three-image set 6/10 because all three shared a similar urban/Dubai/corporate atmosphere. Keep THE SOFT STATEMENT — Oval in its existing calm contemporary UAE lifestyle direction. Rebuild THE CITY EDIT and THE OBJECT with clearly differentiated summer/sun/exotic lifestyle worlds as specified above. The three campaigns must not look like the same location, lighting setup or wardrobe with different eyewear. Product geometry and colour remain absolutely locked; only scene, styling, pose, light and environment change.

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
10. Generate a portrait 4:5 master at 1024 × 1280 (or the highest stable native 4:5 size the model accepts); do not use 1024 × 1024 for the feed master. Preserve fine detail in skin, fabric, hair, background textures, frame edges and lens surfaces. Avoid artificial sharpening, plastic skin, oversaturated HDR, excessive blur and fake bokeh.
11. Compose with enough environmental detail and spatial depth to support image-to-video animation: visible foreground/midground/background separation, natural light cues, plausible wind or movement cues in hair/fabric/foliage, and room around the subject. Keep the glasses and face stable, prominent and unobstructed. Do not make the image busy.
12. Create a separate 9:16 crop only after approval for Reel first-frame use.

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


## Founder review — avoid the repeated AI portrait pattern

The founder also observed that the first three images reused nearly the same head angle, gaze direction and portrait posture, making the set look obviously AI-generated. This must be corrected in the next generation.

Each model gets a deliberately different photographic direction; do not reuse the same pose, camera axis, gaze or framing across the three outputs:

- **THE CITY EDIT — Retro Rectangular:** candid movement, male subject walking slowly along a sunlit coastal promenade or terrace; torso angled away from camera, head turned naturally toward the sea/horizon, gaze off-camera. Three-quarter-to-profile energy, captured mid-moment rather than a static catalogue pose. Keep both lenses readable.
- **THE SOFT STATEMENT — Oval:** retain the calm contemporary UAE lifestyle, but use a composed near-frontal portrait with direct, relaxed eye contact, shoulders softly angled, intimate natural-light framing. This is the quiet, composed image in the set.
- **THE OBJECT — Bold Tortoise:** distinctly editorial resort moment; seated or leaning against a sun-warmed architectural surface, body angled, head turned in the opposite direction from THE CITY EDIT, gaze slightly downward or past camera. Use a more dynamic crop and stronger environmental context; avoid another centred head-and-shoulders portrait. Both lenses and the full frame remain clearly visible.

Do not force exaggerated or anatomically awkward poses. Natural variation is more important than dramatic posing. Vary camera height, camera distance, subject placement and negative space as well as head direction. Do not duplicate the same face orientation across the campaign set.

## Detail and image-to-video readiness

Prioritise high-frequency, believable photographic detail without sacrificing product fidelity: natural skin pores and fine texture, individual hair strands, fabric weave and folds, realistic jewellery only where understated, tactile stone/wood/foliage textures, nuanced sunlight and shadow, realistic lens reflections, and clearly separated foreground, subject and background. Keep the glasses and face in the sharp focus plane. Avoid over-smoothing, plastic skin, fake bokeh, excessive HDR, painterly textures and artificial sharpening.

Compose each still as a credible frame from a premium fashion film: enough space around the subject, environmental layers and plausible motion cues (hair, linen, leaves, light) for later image-to-video animation. The three images must have distinct pose, gaze, camera angle and scene identity. The product remains unchanged and is always the visual hero.

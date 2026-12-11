# GLORA Instagram publishing architecture

## Operating principle

ChatGPT is the command interface. The founder gives instructions in natural language; the assistant prepares content, updates the content records, checks assets and status, and (once an Instagram publishing connector is connected and authorized) manages the publishing workflow. Streamlit is the read-only/control dashboard, not a place where the founder has to manually launch agents or paste prompts.

## System boundaries

- **GitHub**: versioned editorial rules, campaign briefs, caption templates, publishing workflow documentation and integration code.
- **Supabase Storage**: original and transformed media files. Keep generated photos/videos in the private `glora-generated-media` bucket.
- **Supabase Database**: campaign, post, approval, publishing status and metrics history. Posts reference media by `media_asset_id`; never duplicate media binaries in the database.
- **Metricool (preferred first publishing connector)**: scheduling/publishing workflow and social performance data after the user connects the GLORA Instagram professional account. Connection is not yet active. No account credentials or tokens are stored in GitHub.
- **Instagram/Meta**: final destination. Use an Instagram Business or Creator account with the required Meta/Page linkage for the chosen publishing connector.

## Data lifecycle

1. **Asset intake** — register an image/video in `glora_media_assets`, preserve its immutable asset ID and source path.
2. **Content draft** — create one `glora_social_posts` row per publication. Multiple posts can point to the same product model; each new creative is a new post/version, not an overwrite.
3. **Preflight** — verify file availability, aspect ratio, format, caption, exact indicative test price, product-model mapping and accuracy of all product/availability claims.
4. **Founder approval** — status remains `draft` or `ready_for_review` until explicit approval. Approval is required before external publication.
5. **Scheduling** — after connector setup, create a scheduled item in the publishing provider and persist provider ID and scheduled time. No auto-publish while connector setup or approval is incomplete.
6. **Publication** — record provider response, Instagram media ID, permalink, timestamp and any error. Use an idempotency key to prevent duplicate posts on retries.
7. **Measurement** — append dated snapshots to `glora_social_metrics_snapshots`; never overwrite earlier measurements.
8. **Learning loop** — compare results by model, creative version and format. Keep each product model's history so new photos/Reels can be tested against earlier versions.

## Database objects

- `glora_social_campaigns`: campaign-level objective, market, audience and status.
- `glora_social_posts`: one record per planned or published Instagram item, linked to one media asset and one product model.
- `glora_social_metrics_snapshots`: append-only time series of post performance.
- Existing `glora_media_assets`: media inventory and storage metadata.

All three new social tables have RLS enabled, and API access is revoked from `anon` and `authenticated`; service-role backend access only. Do not expose service-role credentials to Streamlit browser code.

## Publication safeguards

- Organic only for the initial test; no ads or boosts.
- A founder approval is required for every first publication. A later policy can allow recurring approved templates, but not silently publish new creatives.
- Initial posts are collection-launch teasers: use “Coming soon”, “Discover the new collection” and “Be first to know”. Do not describe the eyewear as a concept or prototype in customer-facing captions.
- Do not display prices in the first teaser posts. Keep planned USD 99 / USD 120 price points internal until the price-reveal phase.
- Do not say that pre-orders are open or accept payment until supplier, production slot, delivery window, shipping/returns/refund terms and applicable UAE consumer requirements are verified. A later phase may reveal prices and open genuine pre-orders once fulfilment is ready.
- Do not claim UV protection, polarisation, materials, certification, durability or availability unless verified.
- Keep the original media asset unchanged. Produce platform-specific derivatives as separate assets.
- The current pilot masters are 1024 × 1024. Before Feed publication, create a 4:5 export (recommended 1080 × 1350) using a crop/pad workflow that does not stretch or distort the subject. Check glasses and face remain fully visible.
- Reels are not part of this first publication batch; wait until video generation or a suitable approved video asset is available.
- Retry failures only after checking provider state; use idempotency keys to avoid duplicates.

## Pilot sequence

1. THE CITY EDIT — Retro Rectangular — indicative test price USD 99.
2. THE SOFT STATEMENT — Oval — indicative test price USD 120.
3. THE OBJECT — Bold Tortoise — indicative test price USD 120.

Recommended cadence: one feed post every 72 hours, organic, at a consistent UAE local-time window. This is a practical test cadence, not a claim that one posting time is optimal. Use provider/Instagram analytics to refine timing after the first cycle.

## Initial success measures

Capture raw values and snapshots at approximately 24h, 72h and 7d after publication where available:

- Reach and impressions
- Likes, comments, saves and shares
- Profile visits and follows attributed to the post where available
- Link clicks (once a landing page is active)
- For future Reels: views, average watch time and retention/completion where available

Do not call low reach a product rejection. Separate creative attention from commercial demand. After the teaser cycle, use a launch landing page or early-access list to measure qualified demand. Test the final price before opening genuine pre-orders.

## Current implementation state

- Supabase schema migration applied.
- Three pilot feed-image drafts seeded and linked to the three latest stored model assets. Captions now use collection-launch teaser language; public price is hidden and planned prices remain internal.
- Metricool plugin suggested; the user must connect the account before any real scheduling or publishing.
- No posts published or scheduled; no Instagram account credentials stored.
- No paid generation or ad spend authorized.

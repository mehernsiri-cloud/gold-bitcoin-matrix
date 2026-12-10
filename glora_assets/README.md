# GLORA Reference Library

This folder contains a small, curated library of permanent visual references used by GLORA's design workflow and future AI agents.

## What belongs here
- A limited number of high-value reference images (JPG, JPEG, PNG or WebP).
- Brand identity and art-direction rules.
- Product reference images selected by the founder.
- The catalogue in `reference_catalog.json`, which describes each reference and how it should be used.

## What does not belong here
- AI-generated campaign outputs, videos or large production files. Those belong in Supabase Storage.
- Unreviewed bulk image collections.
- Supplier images presented as confirmed GLORA products before technical validation.

## Folder conventions
- `brand_identity/references/`: logo, packaging, typography and brand-world references.
- `art_direction/<universe>/`: photography, lighting, composition and styling references.
- `product_references/<collection>/<model>/`: product shape, proportions, details and colour references.

## Adding a reference
1. Upload the image to the relevant folder in this repository.
2. Add an entry to `reference_catalog.json` with its exact repository path.
3. Set `status` to `approved` only after founder review.
4. Keep the image filename stable; update the catalogue if it changes.

Agents must read the catalogue first and retrieve only references relevant to the current task. They must respect each entry's intended use and must not treat inspiration images as proof of manufacturability.

## Storage rule
GitHub is the curated reference library. Supabase Storage is the destination for generated deliverables and larger media. Supabase Database will hold generated-asset metadata and workflow status.

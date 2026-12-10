"""Read and validate GLORA's visual reference library from public GitHub assets.

This module performs no image generation and incurs no model/API charges.
It is safe to run in GitHub Actions or the Streamlit server runtime.
"""
from __future__ import annotations

import json
import sys
from typing import Any
from urllib.parse import quote

import requests

OWNER = "mehernsiri-cloud"
REPOSITORY = "gold-bitcoin-matrix"
DEFAULT_BRANCH = "main"
CATALOG_PATH = "glora_assets/reference_catalog.json"
RAW_BASE = f"https://raw.githubusercontent.com/{OWNER}/{REPOSITORY}"


def raw_github_url(path: str, branch: str = DEFAULT_BRANCH) -> str:
    """Return a public raw URL for a repository asset."""
    clean_path = str(path or "").lstrip("/")
    if not clean_path or ".." in clean_path.split("/"):
        raise ValueError("Invalid repository asset path")
    return f"{RAW_BASE}/{quote(branch, safe='')}/{quote(clean_path, safe='/')}"


def load_reference_catalog(
    branch: str = DEFAULT_BRANCH, timeout: int = 20
) -> dict[str, Any]:
    """Load the JSON catalogue directly from GitHub."""
    url = raw_github_url(CATALOG_PATH, branch)
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or not isinstance(payload.get("references"), list):
        raise ValueError("GLORA reference catalogue has an invalid structure")
    return payload


def select_references(
    catalog: dict[str, Any],
    collection: str = "THE CITY EDIT",
    product_model: str = "Retro Rectangular",
    categories: tuple[str, ...] = ("product_reference", "art_direction"),
    statuses: tuple[str, ...] = ("candidate", "approved"),
) -> list[dict[str, Any]]:
    """Select references for one product without mixing geometry and inspiration."""
    selected = []
    for item in catalog.get("references", []):
        if item.get("category") not in categories:
            continue
        if item.get("status") not in statuses:
            continue
        if item.get("related_collection") != collection:
            continue
        if item.get("related_product_model") != product_model:
            continue
        entry = dict(item)
        entry["url"] = raw_github_url(item["path"])
        selected.append(entry)
    return selected


def _check_image_url(item: dict[str, Any], timeout: int) -> dict[str, Any]:
    url = item["url"]
    response = None
    try:
        response = requests.get(
            url,
            headers={"Range": "bytes=0-31"},
            stream=True,
            timeout=timeout,
        )
        response.raise_for_status()
        first_bytes = response.raw.read(16)
        content_type = (response.headers.get("Content-Type") or "").split(";")[0].lower()
        is_jpeg = first_bytes.startswith(b"\xff\xd8\xff")
        is_png = first_bytes.startswith(b"\x89PNG\r\n\x1a\n")
        valid_signature = is_jpeg or is_png
        return {
            "id": item.get("id"),
            "path": item.get("path"),
            "http_status": response.status_code,
            "content_type": content_type,
            "signature_valid": valid_signature,
            "status": "ok" if valid_signature and content_type.startswith("image/") else "invalid_image",
        }
    except Exception as exc:
        return {
            "id": item.get("id"),
            "path": item.get("path"),
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        if response is not None:
            response.close()


def validate_reference_access(
    references: list[dict[str, Any]], timeout: int = 20
) -> dict[str, Any]:
    """Check that the selected reference images are fetchable as image files."""
    results = [_check_image_url(item, timeout) for item in references]
    failures = [item for item in results if item["status"] != "ok"]
    return {
        "total": len(results),
        "passed": len(results) - len(failures),
        "failed": len(failures),
        "results": results,
    }


def run_reference_check() -> dict[str, Any]:
    catalog = load_reference_catalog()
    references = select_references(catalog)
    report = validate_reference_access(references)
    report["catalog_version"] = catalog.get("schema_version")
    report["catalog_count"] = len(catalog.get("references", []))
    report["selected_count"] = len(references)
    return report


if __name__ == "__main__":
    try:
        result = run_reference_check()
        print(json.dumps(result, indent=2, ensure_ascii=False))
        sys.exit(0 if result["failed"] == 0 and result["total"] > 0 else 1)
    except Exception as exc:
        print(json.dumps({"status": "error", "error": f"{type(exc).__name__}: {exc}"}, indent=2))
        sys.exit(1)

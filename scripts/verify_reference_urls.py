"""Automated HTTP liveness & reachability check for the 42 pending benchmark reference URLs.

IMPORTANT: This script checks HTTP reachability, redirects, status codes, and page titles
ONLY — it does NOT constitute human factual verification of benchmark gold answers!
Never bypasses CAPTCHAs, bot checks, or access controls.
"""

from __future__ import annotations

import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSHEET = REPO_ROOT / "data/benchmarks/test/test_v1_1_AI_reference_review.csv"
OUT_JSON = REPO_ROOT / "experiments/artifacts/phase11b_reference_url_check.json"

TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)


def _extract_title(html: str) -> str:
    m = TITLE_RE.search(html[:40000])
    if not m:
        return ""
    return re.sub(r"\s+", " ", m.group(1)).strip()[:160]


def _check_one(client: httpx.Client, url: str) -> dict[str, object]:
    url = url.strip()
    try:
        resp = client.get(url, follow_redirects=True, timeout=15.0)
        ctype = resp.headers.get("content-type", "")
        title = _extract_title(resp.text) if "html" in ctype.lower() else ""
        low = (resp.text[:8000] if "html" in ctype.lower() else "").lower()
        bot_hint = any(
            tok in low
            for tok in ("verify you are human", "captcha", "cloudflare", "access denied", "attention required")
        )
        if resp.status_code == 200 and not bot_hint:
            status_label = "reachable_http_200"
        elif resp.status_code in {401, 403, 429} or bot_hint:
            status_label = "blocked_or_bot_gated"
        else:
            status_label = f"http_{resp.status_code}"
        return {
            "url": url,
            "http_status": resp.status_code,
            "final_url": str(resp.url),
            "content_type": ctype[:80],
            "page_title": title,
            "bot_or_access_gate_detected": bot_hint,
            "automated_status": status_label,
            "human_fact_verified": False,
        }
    except Exception as exc:
        return {
            "url": url,
            "http_status": None,
            "final_url": None,
            "content_type": "",
            "page_title": "",
            "bot_or_access_gate_detected": False,
            "automated_status": f"network_error: {type(exc).__name__}",
            "error": str(exc)[:180],
            "human_fact_verified": False,
        }


def main() -> None:
    rows = list(csv.DictReader(WORKSHEET.open(encoding="utf-8-sig")))
    pending = [r for r in rows if r["verification_flag"] == "pending_live_url_verification_and_human_signoff"]
    headers = {
        "User-Agent": "TrustRAG-LinkChecker/1.0 (academic reproducibility audit; non-commercial)",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    }
    results = []
    with httpx.Client(headers=headers) as client:
        for r in pending:
            qid = r["\ufeffbase_question_id"] if "\ufeffbase_question_id" in r else r["base_question_id"]
            raw_urls = [u.strip() for u in r["ai_reference_url"].split("|") if u.strip()]
            checked = [_check_one(client, u) for u in raw_urls]
            all_ok = all(c["automated_status"] == "reachable_http_200" for c in checked)
            any_ok = any(c["automated_status"] == "reachable_http_200" for c in checked)
            summary = "all_reachable_200" if all_ok else ("partial_reachable_200" if any_ok else checked[0]["automated_status"])
            results.append(
                {
                    "base_question_id": qid,
                    "gold_answer": r["gold_answer"],
                    "verification_method": "automated_http_reachability_check_ONLY",
                    "human_fact_verified": False,
                    "overall_url_status": summary,
                    "urls": checked,
                }
            )
            print(f"{qid}: {summary} ({len(checked)} url(s))")

    from collections import Counter

    counts = Counter(x["overall_url_status"] for x in results)
    payload = {
        "schema_version": "phase11b_reference_url_check_v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "verification_scope": (
            "Automated HTTP reachability check ONLY for the 42 previously pending benchmark "
            "reference URLs. Does NOT verify factual correctness of passages or replace human sign-off."
        ),
        "human_fact_verified": False,
        "previously_search_verified_count": len(rows) - len(pending),
        "checked_pending_count": len(results),
        "status_counts": dict(counts),
        "results": results,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("\nSummary:", dict(counts))
    print("Wrote", OUT_JSON)


if __name__ == "__main__":
    main()

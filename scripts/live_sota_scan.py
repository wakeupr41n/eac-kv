#!/usr/bin/env python3
"""Run a live arXiv/OpenReview SOTA boundary scan for the EAC project."""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path


ARXIV_QUERIES = {
    "exact_edit_aligned_kv": 'all:"edit-aligned" AND (all:"KV cache" OR all:"key-value cache" OR all:"KV-cache")',
    "exact_eac_terms": 'all:"Edit-Aligned Capacity Curve" OR all:"EAC-guided" OR all:"KV-Need" OR all:"KV Need"',
    "exact_same_edit_heldout_kv": '(all:"same-edit" OR all:"same edit" OR all:"single-edit" OR all:"single edit") AND all:"heldout" AND (all:"KV cache" OR all:"key-value cache" OR all:"KV-cache")',
    "exact_matched_saving_kv": '(all:"matched saving" OR all:"matched budget" OR all:"equal-saving" OR all:"same budget") AND (all:"KV cache" OR all:"key-value cache" OR all:"KV-cache")',
    "exact_capacity_curve_kv": '(all:"capacity curve" OR all:"capacity diagnostic" OR all:"KV capacity") AND (all:"KV cache" OR all:"key-value cache" OR all:"KV-cache")',
    "local_to_global_policy_kv": '(all:"local-to-global" OR all:"local to global" OR all:"local intervention" OR all:"local edit") AND (all:"policy" OR all:"allocation" OR all:"budget") AND (all:"KV cache" OR all:"key-value cache" OR all:"KV-cache")',
    "offline_calibrated_allocation_kv": '(all:"offline" OR all:"calibration" OR all:"profiling" OR all:"pilot") AND (all:"allocation" OR all:"budget" OR all:"policy" OR all:"routing") AND (all:"KV cache" OR all:"key-value cache" OR all:"KV-cache")',
    "pilot_difficulty_local_kv": '(all:"pilot" OR all:"difficulty" OR all:"sensitivity" OR all:"local") AND (all:"compression" OR all:"diagnostic" OR all:"probe") AND (all:"KV cache" OR all:"key-value cache" OR all:"KV-cache")',
    "output_perturbation_kv": '(all:"output perturbation" OR all:"perturbation" OR all:"reconstruction" OR all:"activation drift" OR all:"KL") AND (all:"KV cache" OR all:"key-value cache" OR all:"KV-cache")',
    "rank_mla_conversion_kv": '(all:"rank allocation" OR all:"low-rank" OR all:"MLA" OR all:"latent attention" OR all:"conversion" OR all:"GQA-to-MLA") AND (all:"GQA" OR all:"KV cache" OR all:"key-value cache" OR all:"KV-cache")',
    "cross_layer_reuse_kv": '(all:"cross-layer" OR all:"depth-wise" OR all:"layer-wise" OR all:"YOCO") AND (all:"reuse" OR all:"sharing" OR all:"fusion" OR all:"parameter sharing") AND (all:"KV cache" OR all:"key-value cache" OR all:"KV-cache")',
    "reasoning_longbench_kv": '(all:"reasoning" OR all:"AIME" OR all:"MATH" OR all:"LongBench" OR all:"RULER" OR all:"InfiniteBench") AND (all:"KV cache" OR all:"key-value cache" OR all:"KV-cache") AND (all:"budget" OR all:"allocation" OR all:"compression" OR all:"eviction" OR all:"retention")',
    "precision_multiaxis_kv": '(all:"precision" OR all:"quantization" OR all:"rate-distortion" OR all:"multi-axis" OR all:"bit allocation") AND (all:"KV cache" OR all:"key-value cache" OR all:"KV-cache") AND (all:"allocation" OR all:"budget" OR all:"compression")',
    "venue_oral_pressure_kv": '(all:"KV cache" OR all:"key-value cache" OR all:"KV-cache") AND (all:"oral" OR all:"spotlight" OR all:"ICLR" OR all:"NeurIPS" OR all:"ICML" OR all:"AAAI")',
}

OPENREVIEW_TERMS = [
    "edit aligned KV cache",
    "Edit-Aligned Capacity Curve",
    "matched saving KV cache",
    "local-to-global KV cache allocation",
    "KV cache allocation",
    "KV cache budget",
    "KV cache compression",
    "KV cache diagnostic",
    "KV cache perturbation",
    "output perturbation KV cache",
    "low-rank KV cache",
    "GQA MLA conversion",
    "cross-layer KV cache",
    "reasoning KV cache",
    "head-wise KV cache",
]

SCORE_TERMS = {
    "oral": 10,
    "spotlight": 10,
    "iclr": 8,
    "neurips": 8,
    "icml": 8,
    "aaai": 8,
    "allocation": 6,
    "budget": 6,
    "calibration": 6,
    "pilot": 6,
    "difficulty": 6,
    "perturbation": 6,
    "rank allocation": 7,
    "mla": 6,
    "conversion": 6,
    "cross-layer": 6,
    "reasoning": 5,
    "quantization": 5,
    "rate-distortion": 6,
    "kv cache": 3,
}

OPENREVIEW_REQUIRED_TITLE_TERMS = [
    "kv",
    "cache",
    "gqa",
    "mqa",
    "mla",
    "latent attention",
    "key-value",
    "key value",
    "low-rank attention",
]

DIRECT_FILES = [
    "arxiv_exact_edit_aligned_kv.xml",
    "arxiv_exact_eac_terms.xml",
    "arxiv_exact_same_edit_heldout_kv.xml",
    "arxiv_exact_matched_saving_kv.xml",
    "arxiv_exact_capacity_curve_kv.xml",
    "arxiv_local_to_global_policy_kv.xml",
]


def _fetch(url: str, path: Path, *, sleep_seconds: float, log: list[dict]) -> bytes:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "late-reasoning-sota-scan"})
        with urllib.request.urlopen(req, timeout=45) as response:
            data = response.read()
            status = getattr(response, "status", None)
        path.write_bytes(data)
        log.append({"ok": True, "url": url, "path": str(path), "bytes": len(data), "status": status})
    except Exception as exc:  # noqa: BLE001
        data = b""
        path.write_text(json.dumps({"error": repr(exc), "url": url}, indent=2), encoding="utf-8")
        log.append({"ok": False, "url": url, "path": str(path), "error": repr(exc)})
    time.sleep(sleep_seconds)
    return data


def _arxiv_url(query: str, max_results: int) -> str:
    return "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(
        {
            "search_query": query,
            "start": 0,
            "max_results": max_results,
            "sortBy": "lastUpdatedDate",
            "sortOrder": "descending",
        }
    )


def _one_line(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _parse_arxiv(out_dir: Path) -> tuple[dict, dict]:
    ns = {"a": "http://www.w3.org/2005/Atom", "opensearch": "http://a9.com/-/spec/opensearch/1.1/"}
    counts: dict[str, dict] = {}
    entries: dict[str, dict] = {}
    for path in sorted(out_dir.glob("arxiv_*.xml")):
        try:
            root = ET.fromstring(path.read_bytes())
        except Exception:  # noqa: BLE001
            continue
        total = int(root.findtext("opensearch:totalResults", default="0", namespaces=ns) or 0)
        returned = len(root.findall("a:entry", ns))
        counts[path.name] = {"total": total, "returned": returned}
        for entry in root.findall("a:entry", ns):
            arxiv_id = entry.findtext("a:id", "", ns).rsplit("/", 1)[-1]
            record = entries.setdefault(
                arxiv_id,
                {
                    "id": arxiv_id,
                    "url": f"https://arxiv.org/abs/{arxiv_id}",
                    "title": _one_line(entry.findtext("a:title", "", ns)),
                    "summary": _one_line(entry.findtext("a:summary", "", ns)),
                    "updated": entry.findtext("a:updated", "", ns),
                    "comment": "",
                    "sources": [],
                },
            )
            for child in entry:
                if child.tag.endswith("comment"):
                    record["comment"] = child.text or ""
            record["sources"].append(path.name)
    for record in entries.values():
        text = f"{record['title']} {record['summary']} {record['comment']}".lower()
        record["score"] = len(record["sources"]) * 4 + sum(weight for term, weight in SCORE_TERMS.items() if term in text)
    return counts, entries


def _value(content_value) -> str:
    if isinstance(content_value, dict):
        return str(content_value.get("value") or content_value.get("text") or "")
    return str(content_value or "")


def _parse_openreview(out_dir: Path) -> list[dict]:
    hits: list[dict] = []
    seen = set()
    for path in sorted(out_dir.glob("openreview_*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        for note in payload.get("notes", []):
            content = note.get("content") or {}
            title = _one_line(_value(content.get("title")))
            if len(title) < 8:
                continue
            title_lower = title.lower()
            if not any(token in title_lower for token in OPENREVIEW_REQUIRED_TITLE_TERMS):
                continue
            key = (note.get("forum") or note.get("id"), title)
            if key in seen:
                continue
            seen.add(key)
            hits.append(
                {
                    "id": note.get("id"),
                    "forum": note.get("forum"),
                    "title": title,
                    "venue": _value(content.get("venue")) or _value(content.get("venueid")),
                    "invitation": note.get("invitation") or "",
                    "source": path.name,
                }
            )
    return hits


def _write_markdown(out_dir: Path, round_name: str, summary: dict) -> None:
    direct = summary["direct_collision_totals"]
    priority = summary["priority_entries"][:20]
    openreview = summary["openreview_title_hits"][:25]
    lines = [
        f"# {round_name} Live SOTA Boundary Check",
        "",
        "This scan targets exact EAC-style collisions and close reviewer-grade neighbors in KV allocation, diagnostics, rank/MLA conversion, depth reuse, reasoning budgets, and precision/rate-distortion.",
        "",
        "## Counts",
    ]
    for name, count in sorted(summary["counts"].items()):
        lines.append(f"- `{name}`: total `{count['total']}`, returned `{count['returned']}`")
    lines.extend(["", f"Unique arXiv entries parsed: `{summary['unique_arxiv_entries']}`", "", "## Direct Collision Check"])
    for name, count in direct.items():
        lines.append(f"- `{name}`: total `{count.get('total')}`, returned `{count.get('returned')}`")
    lines.extend(["", "## Highest-Pressure arXiv Entries"])
    for entry in priority:
        short = entry["summary"][:520].replace("|", "/")
        lines.append(
            f"- score {entry['score']}: [{entry['title']}]({entry['url']}) (`{entry['id']}`, updated {entry['updated']}) | "
            f"sources `{', '.join(entry['sources'])}` | {short}"
        )
    lines.extend(["", "## OpenReview / Venue-Facing Pressure"])
    for hit in openreview:
        venue = hit.get("venue") or hit.get("invitation") or ""
        lines.append(f"- `{venue}` | `{hit.get('forum') or hit.get('id')}` | {hit['title']} | source `{hit['source']}`")
    lines.extend(
        [
            "",
            "## Claim Implication",
            "- Exact EAC naming and same-edit heldout wording should be separated from broader matched-budget, capacity-diagnostic, and local-to-global wording.",
            "- Broader neighboring work blocks first-diagnostic, first-allocator, first-capacity-curve, first-matched-budget, token-eviction SOTA, trained-conversion, precision, serving, and compression-system claims.",
            "- The safe claim remains edit-family/endpoint-aligned local edits predicting heldout simultaneous equal-saving full-policy degradation for concrete edit families.",
        ]
    )
    (out_dir / f"{round_name.lower()}_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_scan(*, out_dir: Path, round_name: str, max_results: int) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    fetch_log: list[dict] = []
    for name, query in ARXIV_QUERIES.items():
        _fetch(_arxiv_url(query, max_results), out_dir / f"arxiv_{name}.xml", sleep_seconds=0.45, log=fetch_log)
    for term in OPENREVIEW_TERMS:
        safe = re.sub(r"[^a-zA-Z0-9]+", "_", term.strip().lower()).strip("_")
        url = "https://api2.openreview.net/notes/search?" + urllib.parse.urlencode({"term": term, "limit": 75})
        _fetch(url, out_dir / f"openreview_{safe}.json", sleep_seconds=0.15, log=fetch_log)
    counts, entries = _parse_arxiv(out_dir)
    openreview_hits = _parse_openreview(out_dir)
    priority = sorted(entries.values(), key=lambda row: (row["score"], row["updated"]), reverse=True)
    summary = {
        "created_local": datetime.now(timezone.utc).isoformat(),
        "round": round_name,
        "fetch_log": fetch_log,
        "counts": counts,
        "unique_arxiv_entries": len(entries),
        "direct_collision_totals": {name: counts.get(name, {"total": None, "returned": None}) for name in DIRECT_FILES},
        "priority_entries": priority[:35],
        "openreview_title_hits": openreview_hits[:35],
    }
    (out_dir / f"{round_name.lower()}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_markdown(out_dir, round_name, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", required=True, help="Round label, e.g. Round89")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--max-results", type=int, default=100)
    args = parser.parse_args()
    summary = run_scan(out_dir=args.out_dir, round_name=args.round, max_results=args.max_results)
    print(json.dumps({"round": summary["round"], "unique_arxiv_entries": summary["unique_arxiv_entries"], "direct_collision_totals": summary["direct_collision_totals"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

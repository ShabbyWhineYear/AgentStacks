#!/usr/bin/env python3
"""PageIndex-Inspired Sidecar TOC Tree Builder for `raw/` PDF & EPUB Textbooks (`raw_tree_index.py`).

Generates compact `<book>.tree.json` sidecars beside every PDF/EPUB in `raw/` (whitelisted in `.gitignore`
just like `.receipt.json` so lightweight TOC maps sync across machines without syncing 5 GB binaries):

  1. EPUB Fast Path (0-token, stdlib zipfile+XML): extracts EPUB3 `nav.xhtml` or EPUB2 `toc.ncx` hierarchy.
  2. PDF Embedded Outline Fast Path (0-token, pypdf): extracts native `/Outlines` bookmark tree + exact
     1-indexed `[startPage, endPage]` spans.
  3. PageIndex Unbookmarked PDF Path (0-token text-layer TOC + Page Offset Verification):
     - Scans first `toc_check_pages` (default 20) pages to locate printed Table of Contents lines.
     - Cross-checks parsed chapter titles against physical pages to infer and verify `pageOffset = physical - printed`.
     - Flags pure scanned/image-only art books (`needsVisionToc: true`) so `/study` or a multimodal `d3-mini`
       endpoint can visually inspect ONLY the first ~15 pages instead of scanning a 400-page book.
"""

from __future__ import annotations

import argparse
import json
import posixpath
import re
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

from wiki_core import find_repo_root, now_iso, write_json_if_changed

_TOC_LINE_RE = re.compile(
    r"^\s*(?P<title>(?:Chapter|CHAPTER|Part|PART|Section|Appendix|Unit|第[0-9一二三四五六七八九十百]+[章节篇部分]|[0-9]+(?:\.[0-9]+)*|[A-Z]\.[0-9]+)?[^\n]{2,110}?)"
    r"(?:\s*[\.·…\-_]{2,}\s*|\s{2,})(?P<page>[0-9]{1,4})\s*$"
)
_TOC_HEADER_RE = re.compile(r"(?:table\s+of\s+contents|\bcontents\b|目\s*录)", re.IGNORECASE)


def _count_nodes(nodes: list[dict[str, Any]]) -> int:
    return sum(1 + _count_nodes(n.get("children", [])) for n in nodes)


def _assign_node_ids(nodes: list[dict[str, Any]], counter: list[int] | None = None) -> None:
    if counter is None:
        counter = [0]
    for n in nodes:
        counter[0] += 1
        n["nodeId"] = f"T{counter[0]:03d}"
        if n.get("children"):
            _assign_node_ids(n["children"], counter)


def _fill_end_pages(nodes: list[dict[str, Any]], total_pages: int) -> None:
    """Compute non-overlapping `[startPage, endPage]` spans from sibling start pages."""
    for i, n in enumerate(nodes):
        sp = n.get("startPage")
        if sp is None:
            continue
        nxt_sp = None
        for j in range(i + 1, len(nodes)):
            if nodes[j].get("startPage") is not None:
                nxt_sp = nodes[j]["startPage"]
                break
        ep = max(sp, nxt_sp - 1) if nxt_sp is not None else max(sp, total_pages)
        n["endPage"] = min(total_pages, ep) if total_pages > 0 else ep
        if n.get("children"):
            _fill_end_pages(n["children"], n["endPage"])


def extract_epub_tree(epub_path: Path, repo_root: Path) -> dict[str, Any]:
    """Zero-dependency stdlib EPUB TOC extractor (`nav.xhtml` or `toc.ncx`)."""
    rel = str(epub_path.relative_to(repo_root))
    nodes: list[dict[str, Any]] = []
    method = "epub_none"
    spine_count = 0

    try:
        with zipfile.ZipFile(epub_path, "r") as zf:
            names = set(zf.namelist())
            opf_path = ""
            if "META-INF/container.xml" in names:
                c_root = ET.fromstring(zf.read("META-INF/container.xml"))
                for elem in c_root.iter():
                    if elem.tag.endswith("rootfile") and elem.attrib.get("full-path"):
                        opf_path = elem.attrib["full-path"]
                        break
            opf_dir = posixpath.dirname(opf_path) if opf_path else ""
            ncx_href = ""
            nav_href = ""
            if opf_path and opf_path in names:
                o_root = ET.fromstring(zf.read(opf_path))
                for elem in o_root.iter():
                    tag = elem.tag.split("}")[-1]
                    if tag == "item":
                        href = elem.attrib.get("href", "")
                        props = elem.attrib.get("properties", "")
                        mtype = elem.attrib.get("media-type", "")
                        if "nav" in props.split() and not nav_href:
                            nav_href = posixpath.normpath(posixpath.join(opf_dir, href))
                        if mtype == "application/x-dtbncx+xml" or href.lower().endswith(".ncx"):
                            ncx_href = posixpath.normpath(posixpath.join(opf_dir, href))
                    elif tag == "itemref":
                        spine_count += 1

            # Prefer EPUB2 NCX (usually cleanest nested TOC), fall back to EPUB3 nav.xhtml
            if ncx_href and ncx_href in names:
                ncx_root = ET.fromstring(zf.read(ncx_href))

                def _parse_navpoint(np_el: ET.Element, depth: int = 1) -> dict[str, Any] | None:
                    title = ""
                    href = ""
                    children: list[dict[str, Any]] = []
                    for ch in np_el:
                        t = ch.tag.split("}")[-1]
                        if t == "navLabel":
                            title = "".join(ch.itertext()).strip()
                        elif t == "content":
                            href = ch.attrib.get("src", "")
                        elif t == "navPoint" and depth < 4:
                            sub = _parse_navpoint(ch, depth + 1)
                            if sub:
                                children.append(sub)
                    if not title:
                        return None
                    item: dict[str, Any] = {"title": re.sub(r"\s+", " ", title)[:160], "href": href}
                    if children:
                        item["children"] = children
                    return item

                for el in ncx_root.iter():
                    if el.tag.split("}")[-1] == "navMap":
                        for ch in el:
                            if ch.tag.split("}")[-1] == "navPoint":
                                parsed = _parse_navpoint(ch, 1)
                                if parsed:
                                    nodes.append(parsed)
                        break
                if nodes:
                    method = "epub_ncx"

            if not nodes and nav_href and nav_href in names:
                raw_nav = zf.read(nav_href).decode("utf-8", errors="replace")
                # Lightweight regex fallback for XHTML nav links
                for m in re.finditer(r'<a[^>]+href=["\']([^"\']+)["\'][^>]*>(.*?)</a>', raw_nav, re.S | re.I):
                    t_clean = re.sub(r"<[^>]+>", "", m.group(2))
                    t_clean = re.sub(r"\s+", " ", t_clean).strip()
                    if t_clean and len(t_clean) <= 160:
                        nodes.append({"title": t_clean, "href": m.group(1)})
                        if len(nodes) >= 160:
                            break
                if nodes:
                    method = "epub_nav"
    except Exception as exc:
        method = f"epub_error:{type(exc).__name__}"

    _assign_node_ids(nodes)
    return {
        "schemaVersion": 1,
        "format": "epub",
        "sourcePath": rel,
        "totalPages": spine_count,
        "pageOffset": 0,
        "extractionMethod": method,
        "needsVisionToc": False,
        "nodeCount": _count_nodes(nodes),
        "generatedAt": now_iso(),
        "nodes": nodes,
    }


def _detect_text_toc_and_offset(reader: Any, total_pages: int, toc_check_pages: int = 20) -> tuple[list[dict[str, Any]], int, bool]:
    """PageIndex-style text-layer TOC detection & printed-vs-physical page offset verification."""
    scan_n = min(total_pages, toc_check_pages)
    toc_entries: list[tuple[str, int]] = []
    text_chars_seen = 0
    in_toc_window = False

    for p_idx in range(scan_n):
        try:
            txt = reader.pages[p_idx].extract_text() or ""
        except Exception:
            txt = ""
        text_chars_seen += len(txt.strip())
        if not txt.strip():
            continue
        lines = txt.splitlines()
        page_matches: list[tuple[str, int]] = []
        if _TOC_HEADER_RE.search(txt[:800]):
            in_toc_window = True
        for ln in lines:
            m = _TOC_LINE_RE.match(ln)
            if not m:
                continue
            title = re.sub(r"\s+", " ", m.group("title")).strip(" .·…-_")
            pg = int(m.group("page"))
            if len(title) < 3 or pg < 1 or pg > total_pages + 20:
                continue
            # Filter false-positive copyright years / ISBN fragments
            if 1900 <= pg <= 2099 and total_pages < 1800:
                continue
            page_matches.append((title[:140], pg))
        if len(page_matches) >= 3 or (in_toc_window and page_matches):
            toc_entries.extend(page_matches)
            in_toc_window = True
        elif in_toc_window and toc_entries and not page_matches:
            # Passed the end of the TOC pages
            if len(toc_entries) >= 5:
                break

    if len(toc_entries) < 4:
        needs_vision = text_chars_seen < 600
        return [], 0, needs_vision

    # Deduplicate monotonic/valid entries & estimate Page Offset by checking printed vs physical page headings
    cleaned: list[tuple[str, int]] = []
    seen_t: set[tuple[str, int]] = set()
    for t, pg in toc_entries[:180]:
        key = (t.lower(), pg)
        if key not in seen_t:
            seen_t.add(key)
            cleaned.append((t, pg))

    # Verify page offset against physical pages for up to 5 anchor entries
    probes = [e for e in cleaned if e[1] >= 1 and len(e[0]) >= 6][:6]
    best_offset = 0
    best_hits = 0
    page_text_cache: dict[int, str] = {}

    def _get_page_low(phys_1idx: int) -> str:
        if phys_1idx < 1 or phys_1idx > total_pages:
            return ""
        if phys_1idx not in page_text_cache:
            try:
                page_text_cache[phys_1idx] = (reader.pages[phys_1idx - 1].extract_text() or "")[:900].lower()
            except Exception:
                page_text_cache[phys_1idx] = ""
        return page_text_cache[phys_1idx]

    if probes:
        # Try offset 0 first, then common preface offsets 1..28 and -2..-1
        for off in [0, *range(1, 29), -1, -2]:
            hits = 0
            for title, printed_pg in probes:
                phys = printed_pg + off
                txt_low = _get_page_low(phys)
                if not txt_low:
                    continue
                # Match longest meaningful word/substring from TOC title
                words = [w for w in re.findall(r"[a-z]{4,}|[\u4e00-\u9fff]{2,}", title.lower()) if w not in ("chapter", "part", "section")]
                if words and sum(1 for w in words[:4] if w in txt_low) >= max(1, min(2, len(words[:4]))):
                    hits += 1
            if hits > best_hits:
                best_hits = hits
                best_offset = off
            if best_hits >= min(4, len(probes)):
                break

    nodes: list[dict[str, Any]] = []
    for title, printed_pg in cleaned:
        phys_pg = max(1, min(total_pages, printed_pg + best_offset))
        nodes.append({"title": title, "printedPage": printed_pg, "startPage": phys_pg})
    _fill_end_pages(nodes, total_pages)
    _assign_node_ids(nodes)
    return nodes, best_offset, False


def extract_pdf_tree(pdf_path: Path, repo_root: Path, toc_check_pages: int = 20) -> dict[str, Any]:
    """Extract hierarchical TOC tree from a PDF via native `/Outlines` or PageIndex text-TOC + offset verifier."""
    import logging
    from pypdf import PdfReader

    logging.getLogger("pypdf").setLevel(logging.ERROR)

    rel = str(pdf_path.relative_to(repo_root))
    nodes: list[dict[str, Any]] = []
    total_pages = 0
    page_offset = 0
    method = "pdf_none"
    needs_vision = False

    try:
        reader = PdfReader(str(pdf_path), strict=False)
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception:
                pass
        total_pages = len(reader.pages)

        # Fast path 1: Native embedded PDF /Outlines
        try:
            raw_outline = reader.outline
        except Exception:
            raw_outline = []

        if raw_outline:
            def _walk_outline(items: list[Any], depth: int = 1) -> list[dict[str, Any]]:
                out_list: list[dict[str, Any]] = []
                for it in items:
                    if isinstance(it, list):
                        if out_list and depth < 4:
                            out_list[-1].setdefault("children", []).extend(_walk_outline(it, depth + 1))
                        elif depth < 4:
                            out_list.extend(_walk_outline(it, depth + 1))
                    else:
                        title = str(getattr(it, "title", "") or (it.get("/Title", "") if isinstance(it, dict) else "")).strip()
                        title = re.sub(r"\s+", " ", title)[:160]
                        if not title:
                            continue
                        try:
                            pno = reader.get_destination_page_number(it)
                            sp = int(pno) + 1 if pno is not None and pno >= 0 else None
                        except Exception:
                            sp = None
                        node: dict[str, Any] = {"title": title}
                        if sp is not None:
                            node["startPage"] = sp
                        out_list.append(node)
                return out_list

            nodes = _walk_outline(raw_outline)
            if nodes:
                _fill_end_pages(nodes, total_pages)
                _assign_node_ids(nodes)
                method = "pdf_outlines"

        # Path 2: PageIndex text-layer TOC detection + Page Offset verification
        if not nodes:
            nodes, page_offset, scanned_hint = _detect_text_toc_and_offset(reader, total_pages, toc_check_pages=toc_check_pages)
            if nodes:
                method = "pdf_text_toc_verified"
            else:
                needs_vision = True
                method = "needs_vision_toc" if scanned_hint else "no_toc_detected"
    except Exception as exc:
        method = f"pdf_error:{type(exc).__name__}"
        needs_vision = True

    out: dict[str, Any] = {
        "schemaVersion": 1,
        "format": "pdf",
        "sourcePath": rel,
        "totalPages": total_pages,
        "pageOffset": page_offset,
        "extractionMethod": method,
        "needsVisionToc": needs_vision,
        "nodeCount": _count_nodes(nodes),
        "generatedAt": now_iso(),
        "nodes": nodes,
    }
    if needs_vision and total_pages > 0:
        out["tocCandidatePages"] = [1, min(15, total_pages)]
    return out


def build_all_raw_trees(repo_root: Path, *, force: bool = False, only_filter: str | None = None) -> dict[str, Any]:
    raw_root = repo_root / "raw"
    books = sorted(
        p for p in raw_root.rglob("*")
        if p.is_file() and p.suffix.lower() in (".pdf", ".epub")
    ) if raw_root.is_dir() else []
    if only_filter:
        f_low = only_filter.lower()
        books = [p for p in books if f_low in str(p.relative_to(repo_root)).lower()]

    stats: dict[str, int] = {
        "total": len(books),
        "skipped": 0,
        "pdf_outlines": 0,
        "pdf_text_toc_verified": 0,
        "epub": 0,
        "needs_vision_toc": 0,
        "errors": 0,
    }
    t0 = time.perf_counter()
    for p in books:
        sidecar = p.with_name(p.name + ".tree.json")
        if sidecar.is_file() and not force:
            try:
                old = json.loads(sidecar.read_text(encoding="utf-8"))
                m = str(old.get("extractionMethod", ""))
                stats["skipped"] += 1
                if m == "pdf_outlines":
                    stats["pdf_outlines"] += 1
                elif m == "pdf_text_toc_verified":
                    stats["pdf_text_toc_verified"] += 1
                elif m.startswith("epub_"):
                    stats["epub"] += 1
                elif old.get("needsVisionToc"):
                    stats["needs_vision_toc"] += 1
                continue
            except Exception:
                pass

        if p.suffix.lower() == ".epub":
            tree = extract_epub_tree(p, repo_root)
            stats["epub"] += 1
        else:
            tree = extract_pdf_tree(p, repo_root)
            m = tree["extractionMethod"]
            if m == "pdf_outlines":
                stats["pdf_outlines"] += 1
            elif m == "pdf_text_toc_verified":
                stats["pdf_text_toc_verified"] += 1
            elif tree.get("needsVisionToc"):
                stats["needs_vision_toc"] += 1
            else:
                stats["errors"] += 1

        write_json_if_changed(sidecar, tree, volatile_keys=("generatedAt",))

    stats["elapsedSeconds"] = round(time.perf_counter() - t0, 2)
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description="Build PageIndex TOC trees (`<book>.tree.json`) for raw/ PDF & EPUB books")
    ap.add_argument("--root", type=Path, default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_b = sub.add_parser("build", help="Generate/update `<book>.tree.json` sidecars for raw/ books")
    p_b.add_argument("--force", action="store_true", help="Re-extract even if sidecar already exists")
    p_b.add_argument("--filter", type=str, default=None, help="Only process books whose path contains this substring")
    sub.add_parser("audit", help="Summarize coverage of raw/**/*.tree.json sidecars")
    args = ap.parse_args()
    repo_root = find_repo_root(args.root)

    if args.cmd == "build":
        st = build_all_raw_trees(repo_root, force=args.force, only_filter=args.filter)
        print(
            f"📚 Built raw PageIndex trees in {st['elapsedSeconds']}s: total={st['total']} "
            f"(pdf_outlines={st['pdf_outlines']}, pdf_text_toc={st['pdf_text_toc_verified']}, "
            f"epub={st['epub']}, needs_vision_toc={st['needs_vision_toc']}, skipped={st['skipped']})"
        )
        return 0
    if args.cmd == "audit":
        trees = sorted((repo_root / "raw").rglob("*.tree.json"))
        by_m: dict[str, int] = {}
        total_nodes = 0
        vision_list = []
        for tp in trees:
            d = json.loads(tp.read_text(encoding="utf-8"))
            m = d.get("extractionMethod", "?")
            by_m[m] = by_m.get(m, 0) + 1
            total_nodes += int(d.get("nodeCount", 0))
            if d.get("needsVisionToc"):
                vision_list.append(d.get("sourcePath", str(tp)))
        print(f"📚 Raw PageIndex Audit: {len(trees)} books indexed, {total_nodes} total TOC nodes | breakdown={by_m}")
        if vision_list:
            print(f"   Needs Vision TOC ({len(vision_list)} books, sample 10):")
            for v in vision_list[:10]:
                print(f"     - `{v}`")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

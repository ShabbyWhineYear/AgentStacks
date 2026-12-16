#!/usr/bin/env python3
"""Sandboxed regression tests for AgentStacks v4.2 SQLite FTS5 v6 incremental upsert,
indexed SQL BFS (`path` & `subgraph`), and `stacks-t3x` release installer helpers.
"""

from __future__ import annotations

import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from wiki_core import WikiPageInfo  # noqa: E402
from wiki_fts import (  # noqa: E402
    _supports_contentless_delete,
    graph_impact_subgraph,
    graph_shortest_path,
    query_fts_cards_and_sections,
    rebuild_sqlite_fts,
)
from wiki_t3x import _parse_sha256sums, _parse_tcp_addr, _release_asset_url, _rpc_call, get_t3x_paths  # noqa: E402


def _make_page(
    root: Path,
    page_id: str,
    title: str,
    domain: str,
    body: str,
    *,
    tier: str = "foundations",
    depends_on: list[str] | None = None,
    body_hash: str = "h1",
) -> WikiPageInfo:
    rel = f"{tier}/{domain}/01_craft_playbooks/{page_id}.md"
    p = root / "wiki" / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(f"---\nid: {page_id}\ntitle: {title}\n---\n\n{body}\n", encoding="utf-8")
    return WikiPageInfo(
        page_id=page_id,
        title=title,
        tier=tier,
        domain=domain,
        subdir="01_craft_playbooks",
        page_type="craft-card",
        rel_path=rel,
        abs_path=p,
        abstraction_level=1,
        epistemic_status="canonical",
        description=f"Rules for {title}",
        positive_description=f"Rules for {title}",
        negative_scope="",
        tags=[domain, page_id],
        aliases=[],
        depends_on=depends_on or [],
        patterns=[f"Pattern for {title}"],
        constraints=[],
        scripts=[],
        frontmatter={"id": page_id, "title": title},
        clean_body=body,
        body_hash=body_hash,
    )


class TestV42ScaleAndFts(unittest.TestCase):
    def test_incremental_sqlite_fts_upsert_delete_and_indexed_bfs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "wiki").mkdir()
            p1 = _make_page(root, "va-color-law", "Color Contrast Law", "visual_aesthetics", "## Core\nChroma value contrast 45%.")
            p2 = _make_page(
                root,
                "ase-pixel-palette",
                "Pixel Palette Craft",
                "aseprite_pixel",
                "## Hue Shift\nShift shadow hue toward cool purple.",
                tier="tools_craft",
                depends_on=["va-color-law"],
            )
            p3 = _make_page(
                root,
                "game-pipeline",
                "2D Game Pipeline",
                "2d_game_production",
                "## Export\nExport spritesheet atlas.",
                tier="workflows",
                depends_on=["ase-pixel-palette"],
            )
            deps = {
                "va-color-law": [],
                "ase-pixel-palette": ["va-color-law"],
                "game-pipeline": ["ase-pixel-palette"],
            }

            s1 = rebuild_sqlite_fts(root, [p1, p2, p3], {}, deps, {}, {})
            self.assertEqual(s1["mode"], "full")
            self.assertEqual(s1["cards"], 3)

            # Second run with no changes must take incremental fast path when SQLite >= 3.43
            s2 = rebuild_sqlite_fts(root, [p1, p2, p3], {}, deps, {}, {})
            if _supports_contentless_delete():
                self.assertEqual(s2["mode"], "incremental")
                self.assertEqual(s2["changedCards"], 0)
                self.assertEqual(s2["deletedCards"], 0)

            # Indexed SQL BFS shortest path (2 hops: game-pipeline -> ase-pixel-palette -> va-color-law)
            sp = graph_shortest_path(root, "game-pipeline", "va-color-law", max_hops=4)
            self.assertTrue(sp["found"])
            self.assertEqual(sp["hops"], 2)
            self.assertEqual(sp["nodes"], ["game-pipeline", "ase-pixel-palette", "va-color-law"])

            # Indexed SQL BFS impact subgraph
            sub = graph_impact_subgraph(root, "ase-pixel-palette", hops=1)
            self.assertEqual([x["node"] for x in sub["upstreamPrereqs"]], ["va-color-law"])
            self.assertEqual([x["node"] for x in sub["downstreamImpacted"]], ["game-pipeline"])

            # Incremental edit 1 card + delete 1 card
            p2.clean_body = "## Hue Shift\nUniqueMarkerTokenV42Test shadow hue ramp."
            p2.body_hash = "h2-edited"
            deps_after = {"va-color-law": [], "ase-pixel-palette": ["va-color-law"]}
            s3 = rebuild_sqlite_fts(root, [p1, p2], {}, deps_after, {}, {})
            self.assertEqual(s3["cards"], 2)
            if _supports_contentless_delete():
                self.assertEqual(s3["mode"], "incremental")
                self.assertEqual(s3["changedCards"], 1)
                self.assertEqual(s3["deletedCards"], 1)

            hits = query_fts_cards_and_sections(root, "UniqueMarkerTokenV42Test")
            self.assertEqual([c["id"] for c in hits["cards"]], ["ase-pixel-palette"])
            conn = sqlite3.connect(str(root / "wiki" / ".search-index.sqlite"))
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM cards WHERE id='game-pipeline'").fetchone()[0], 0)
            conn.close()

    def test_t3x_release_url_and_checksum_parser(self) -> None:
        self.assertEqual(
            _release_asset_url("", "latest", "modelscope", "", "jasper-600m-prod.t3x"),
            "https://modelscope.cn/models/ljynhhzw/stacks-t3x/resolve/master/jasper-600m-prod.t3x",
        )
        self.assertEqual(
            _release_asset_url("ShabbyWhineYear/AgentStacks", "v4.2.0", "github", "", "jasper-600m-prod.t3x"),
            "https://github.com/ShabbyWhineYear/AgentStacks/releases/download/v4.2.0/jasper-600m-prod.t3x",
        )
        self.assertEqual(
            _release_asset_url("", "latest", "github", "", "SHA256SUMS.txt"),
            "https://github.com/ShabbyWhineYear/AgentStacks/releases/latest/download/SHA256SUMS.txt",
        )
        parsed = _parse_sha256sums("a" * 64 + "  dist/jasper-600m-prod.t3x\n# comment\n" + "b" * 64 + " *d3-mini-text-prod.t3x\n")
        self.assertEqual(parsed["jasper-600m-prod.t3x"], "a" * 64)
        self.assertEqual(parsed["d3-mini-text-prod.t3x"], "b" * 64)

    def test_t3x_cross_platform_tcp_endpoint_and_paths(self) -> None:
        import json
        import os
        import socket
        import threading

        self.assertEqual(_parse_tcp_addr("tcp://127.0.0.1:18739"), ("127.0.0.1", 18739))
        self.assertEqual(_parse_tcp_addr("127.0.0.1:9999"), ("127.0.0.1", 9999))
        self.assertIsNone(_parse_tcp_addr(r"C:\Users\t\AppData\Local\Temp\agentstacks.sock"))
        self.assertIsNone(_parse_tcp_addr("/tmp/agentstacks.sock"))

        with tempfile.TemporaryDirectory() as td:
            p = get_t3x_paths(Path(td))
            self.assertEqual(p["binary"].name, "t3x.exe" if os.name == "nt" else "t3x")
            self.assertEqual(p["socket"].parent.resolve(), Path(tempfile.gettempdir()).resolve())

            # Live loopback TCP JSON-RPC round-trip (used natively on Windows and via tcp:// on all OSes)
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.bind(("127.0.0.1", 0))
            srv.listen(1)
            port = srv.getsockname()[1]

            def _serve_one() -> None:
                conn, _ = srv.accept()
                with conn:
                    req = json.loads(conn.recv(4096).decode("utf-8"))
                    resp = {"ok": True, "echo": req.get("op")}
                    conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
                srv.close()

            th = threading.Thread(target=_serve_one, daemon=True)
            th.start()
            got = _rpc_call(f"tcp://127.0.0.1:{port}", {"op": "health"}, timeout=5.0)
            th.join(timeout=5.0)
            self.assertTrue(got["ok"])
            self.assertEqual(got["echo"], "health")


if __name__ == "__main__":
    unittest.main()

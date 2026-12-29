"""SPEC.md §5.2 (v1.13): a run of link reference definitions is one block.

The tree tier pins the §5.2 segmentation of every tool that has one, so the
CommonMark mode is held to it here. The core runner (`test_conformance.py`) never
reads that tier: its vectors differ from blank-line segmentation on purpose.
"""

from __future__ import annotations

import json
from itertools import count
from pathlib import Path

import pytest

import markstay as M
from markstay import lint as L

TREE = Path(__file__).resolve().parents[1] / "conformance" / "tree"
VECTORS = [
    vector
    for path in sorted(TREE.glob("*.json"))
    for vector in json.loads(path.read_text(encoding="utf-8"))["vectors"]
]


def shape(blocks):
    return [
        {"content": b.content, "index": b.index, "ids": [m.id for m in b.markers],
         "line": b.line, "orphan": b.index == -1}
        for b in blocks
    ]


def test_the_tree_tier_was_collected():
    assert len(VECTORS) == 27


@pytest.mark.parametrize("v", VECTORS, ids=lambda v: v["name"])
def test_blank_line_mode_gives_the_pinned_blocks(v):
    assert shape(M.parse_document(v["doc"])) == v["stringBlocks"]


@pytest.mark.parametrize("v", VECTORS, ids=lambda v: v["name"])
def test_commonmark_mode_gives_the_pinned_blocks(v):
    pytest.importorskip("markdown_it")
    assert shape(M.parse_document(v["doc"], mode="commonmark")) == v["treeBlocks"]
    same = v["treeBlocks"] == v["stringBlocks"]
    assert v["relation"] == ("agrees" if same else "diverges")
    assert L.in_agreement_subset(v["doc"]) is same


@pytest.mark.parametrize("mode", ["blank-line", "commonmark"])
def test_stamp_writes_one_stay_after_a_run_and_restamp_keeps_it(mode):
    pytest.importorskip("markdown_it")
    ids = count(1)
    md = "Prose [a].\n\n[a]: /u\n[b]: /v\n  'title'\n[a]: /w\n\nMore.\n"
    stamped = M.stamp(md, new_id=lambda: f"n{next(ids)}", mode=mode)
    assert [m["id"] for m in stamped.minted] == ["n1", "n2", "n3"]
    lines = stamped.text.split("\n")
    assert lines[3:7] == ["[a]: /u", "[b]: /v", "  'title'", "[a]: /w"]
    assert lines[7].startswith("<!-- stay:n2 hash=sha256:")
    for reader in ("blank-line", "commonmark"):
        blocks, findings = M.lint_document(stamped.text, mode=reader)
        assert [[m.id for m in b.markers] for b in blocks] == [["n1"], ["n2"], ["n3"]]
        assert findings == []
    assert M.stamp(stamped.text, mode=mode).text == stamped.text


def test_a_marker_inside_a_run_is_rehashed_over_all_of_it():
    pytest.importorskip("markdown_it")
    md = "[a]: /u\n<!-- stay:d hash=sha256:000000000000 -->\n[b]: /v\n"
    written = {M.restamp(md, mode=mode).text for mode in ("blank-line", "commonmark")}
    digest = M.body_hash("[a]: /u\n\n[b]: /v", 12)
    assert written == {md.replace("000000000000", digest)}
    assert M.stamp(md, mode="commonmark").minted == []

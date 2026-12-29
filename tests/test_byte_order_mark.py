"""SPEC.md §5.7 (v1.13): one leading byte-order mark is not part of the document.

The corpus vectors reach the rule through whole documents, so they cannot see a
public helper that reads the mark wrongly. The direct tests below do that, and the
rest checks the rule's own claim: one mark in front of a document that does not
already open with one changes nothing but the output's first character. Most of
what can go wrong is a second strip, which only a document opening with two marks
shows.
"""

from __future__ import annotations

import json
from itertools import count
from pathlib import Path

import pytest

import markstay as M
from markstay import history as H
from markstay import lint as L

CORPUS = Path(__file__).resolve().parents[1] / "conformance"
MARK = "\ufeff"
MODES = ("blank-line", "commonmark")


def corpus_documents() -> list[str]:
    """Every document in the shared corpus that does not itself open with the mark."""
    fields = {"doc", "text", "input", "before", "after", "document"}
    out: dict[str, None] = {}
    for path in sorted(CORPUS.glob("*/*.json")):
        for vector in json.loads(path.read_text(encoding="utf-8"))["vectors"]:
            for holder in (vector, *vector.get("entries", [])):
                for field in fields & holder.keys():
                    if isinstance(holder[field], str):
                        out[holder[field]] = None
    return [doc for doc in out if not doc.startswith(MARK)]


def shape(blocks, mark=""):
    """Everything a block says about itself. A column on line 1 counts the mark."""
    return [
        (
            b.content, L.body_hash(b.content), b.line, b.index,
            [
                (m.id, m.hash, m.subhash, m.raw, m.line, m.malformed,
                 m.column - (len(mark) if m.line == 1 else 0))
                for m in b.markers
            ],
            [
                (c.content, c.kind, c.line, c.ordinal, c.marker_line,
                 [(m.id, m.line, m.column - (len(mark) if m.line == 1 else 0))
                  for m in c.markers])
                for c in b.children
            ],
        )
        for b in blocks
    ]


def ids():
    seq = count()
    return lambda: f"new{next(seq)}"


DOCS = corpus_documents()


def test_the_corpus_was_collected():
    assert len(DOCS) > 450


@pytest.mark.parametrize("child_blocks", [False, True])
@pytest.mark.parametrize("mode", MODES)
def test_readers_ignore_one_mark(mode, child_blocks):
    if mode == "commonmark":
        pytest.importorskip("markdown_it")
    kw = {"mode": mode, "child_blocks": child_blocks}
    for doc in DOCS:
        want, found = M.lint_document(doc, **kw)
        got, marked = M.lint_document(MARK + doc, **kw)
        assert shape(got, MARK) == shape(want), doc
        assert marked == found, doc
        assert shape(M.parse_document(MARK + doc, **kw), MARK) == shape(want), doc
        for before, after in ((doc, MARK + doc), (MARK + doc, doc)):
            assert M.lint_diff(before, after, **kw) == M.lint_diff(doc, doc, **kw), doc
        assert L.in_agreement_subset(MARK + doc) == L.in_agreement_subset(doc), doc
        assert M.fence_state(MARK + doc) == M.fence_state(doc), doc
        assert M.build_anchors(MARK + doc, mode) == M.build_anchors(doc, mode), doc


@pytest.mark.parametrize("child_blocks", [False, True])
@pytest.mark.parametrize("mode", MODES)
def test_writers_keep_one_mark_and_add_none(mode, child_blocks):
    if mode == "commonmark":
        pytest.importorskip("markdown_it")
    kw = {"mode": mode, "child_blocks": child_blocks}
    for doc in DOCS:
        for write in (
            lambda md: M.stamp(md, new_id=ids(), **kw),
            lambda md: M.restamp(md, add_missing=True, **kw),
            lambda md: M.repair_duplicates(md, new_id=ids(), **kw),
        ):
            plain, marked = write(doc), write(MARK + doc)
            assert not plain.text.startswith(MARK), doc
            assert marked.text == MARK + plain.text, doc
            plain.text = marked.text
            assert marked == plain, doc


def test_a_refused_write_returns_the_marked_input_byte_for_byte():
    md = "| a |\r\n|---|\r\n| b |\r\n<!-- stay:t hash=sha256:000000000000 -->\r\n"
    result = M.stamp(MARK + md, child_blocks=True)
    assert result.refused == "container-drift"
    assert result.text == MARK + md


def test_a_second_mark_is_text_to_every_writer():
    """Each writer parses, and some parse again: a public call on the way would take
    the second mark for the document's own."""
    table = "| a |\n|---|\n| b |\n"
    out = M.stamp(MARK + MARK + "```\n\n" + table, new_id=ids(), child_blocks=True)
    assert out.text.startswith(MARK + MARK + "```\n<!-- stay:")
    assert [m["line"] for m in out.minted] == [1, 5, 5]
    (first, second) = M.parse_document(out.text, child_blocks=True)
    assert first.content == MARK + "```"
    assert M.body_hash(first.content, 12) == first.markers[0].hash
    assert M.restamp(out.text, child_blocks=True).text == out.text
    assert M.repair_duplicates(out.text, child_blocks=True).text == out.text


def quoted_and_live(text):
    """The ids `find_markers` puts inside and outside `code_lines` over one raw text."""
    code = M.code_lines(text)
    inside, outside = [], []
    for marker in M.find_markers(text):
        (outside if M.lint.marker_outside_code(marker, code) else inside).append(marker.id)
    return inside, outside


def test_public_code_lines_reads_a_fence_on_line_1_behind_one_mark():
    fence = "```\n<!-- stay:shown -->\n```\n\nBody.\n"
    assert M.code_lines(fence) == {1, 2, 3}
    assert M.code_lines(MARK + fence) == {1, 2, 3}
    # Behind two marks line 1 is text, so the closing line opens a fence instead.
    assert M.code_lines(MARK + MARK + fence) == {3, 4, 5, 6}


def test_public_code_lines_columns_index_the_text_it_was_given():
    line = "See `<!-- stay:shown -->` and ``x`` <!-- stay:live -->\nThen `y`.\n"
    for mark in ("", MARK, MARK + MARK):
        text = mark + line
        spans = M.code_lines(text).spans
        lines = text.split("\n")
        assert [lines[0][a:b] for a, b in spans[1]] == ["<!-- stay:shown -->", "x"]
        assert [lines[1][a:b] for a, b in spans[2]] == ["y"]
        shown = M.find_markers(text)[0]
        assert spans[1][0] == (shown.column, shown.column + len(shown.raw))
        assert quoted_and_live(text) == (["shown"], ["live"])
        # A caller may also judge the parser's markers by the same mask.
        (block,) = M.parse_document(text)
        assert [m.column for m in block.markers] == [text.index("<!-- stay:live")]


def test_public_code_lines_sees_an_html_block_behind_one_mark():
    md = "<pre>\n\n`<!-- stay:live -->`\n"
    assert M.code_lines(md).spans == M.code_lines(MARK + md).spans == {}
    assert M.code_lines(MARK + MARK + md).spans == {3: [(1, 19)]}


def test_public_fence_state_reads_a_fence_on_line_1_behind_one_mark():
    fence = "```\nx\n```\n\nBody.\n"
    assert M.fence_state(fence) == M.fence_state(MARK + fence) == ({1, 2, 3}, {1, 2})
    # Behind two marks line 1 is text, so the closing line opens a fence instead.
    assert M.fence_state(MARK + MARK + fence) == ({3, 4, 5, 6}, {3, 4, 5, 6})


# Behind two marks line 1 is text, so the last line of the fence opens one to the end
# of the document, and the `<pre>` opens nothing.
@pytest.mark.parametrize(
    "head, behind_two",
    [
        ("", 2),
        ("---\ntitle: t\n---\n\n", 2),
        ("```\n## shown\n```\n\n", 1),
        ("<pre>\n\n## shown\n</pre>\n\n", 3),
    ],
)
@pytest.mark.parametrize("mode", MODES)
def test_history_sections_parse_as_the_whole_does(mode, head, behind_two):
    if mode == "commonmark":
        pytest.importorskip("markdown_it")
    body = head + "First.\n<!-- stay:a -->\n\n## Two\n\nSecond.\n<!-- stay:b -->\n"
    for text in (body, MARK + body, MARK + MARK + body):
        parts = H.sections(text)
        assert len(parts) == (behind_two if text.startswith(MARK + MARK) else 2)
        whole = H.occurrences(text, mode)
        cut = {}
        for at, part in parts:
            for mid, found in H.occurrences(part, mode).items():
                cut.setdefault(mid, []).extend(
                    H.Occurrence(o.element, o.body, o.line + at) for o in found
                )
        assert cut == whole

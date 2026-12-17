"""Adopting a hand-written stay, then stamping, in one commit or in two.

The fixture is a tracker with one hand-written block stay on an open list item
and nothing else stamped. The adoption rewrites that stay in place as the item's
child stay (SPEC.md §16, v1.10: only the marker's text changes, it gains
``subhash``). The stamp under test is ``M.stamp`` with ``child_blocks=True``
unless a test says otherwise: a block stay on each block and a child stay on
each list item.

Each commit is read twice, at default flags, and the two readings must agree:
``check_entries`` on one modified file, and ``lint_document`` on the staged text
plus ``lint_diff`` from the baseline.

They pin both halves of what that reading reports:

- Adopting alone is one commit with ``ADOPTED_ID`` (warn) and no error.
  Child-stamping in a second commit reports no warning or error, because the id
  is a child stay in that commit's baseline and stays one.
- Adopting and child-stamping in the same commit reads ``DROPPED_ID``, and the
  spec intends it. The adoption test is lexical and needs the marker-stripped
  source of the block the segmenter selects to be byte-identical. A child stamp
  leaves each new item marker's separator space behind in either segmenter, so
  the list is no longer the same block and nothing says the id stayed on the
  item it names.

A stamp without child stays shows that the block is whatever the segmenter
selects: the list stay's own line is part of the list block under blank-line
segmentation, so the drop holds there, and outside it under the CommonMark tree,
so the adoption survives there.
"""

from __future__ import annotations

import re
from itertools import count

import pytest

import markstay as M

ITEM = "- [ ] `human:owner` Narrow the open proposal to its reviewed foundation."

BASE = f"""# Product direction

## Actions

- [x] Thread 1: gave the stance in a request-changes review.
- [ ] `agent` Re-sequence the two plans after the proposal. Gate: merged or closed
  **Waits**: item:narrow
{ITEM} <!-- stay:narrow -->
- [ ] Thread 8: decide whether to carve out the foundation half. Gate: call.
"""

# The adoption rewrites the marker in place and nothing else: the subhash is the
# item's own child-body digest (§8), as a child stamp would mint it.
SUBHASH = M.body_hash(M.child_body(ITEM + "\n"))[:12]
ADOPTED = BASE.replace(
    "<!-- stay:narrow -->", f"<!-- stay:narrow subhash=sha256:{SUBHASH} -->"
)

MODES = ["blank-line", "commonmark"]


def _commonmark_or_skip(mode: str) -> None:
    if mode == "commonmark":
        pytest.importorskip("markdown_it")


def _stamp(md: str, mode: str, child_blocks: bool = True) -> str:
    seq = count()
    return M.stamp(
        md, new_id=lambda: f"n{next(seq)}", mode=mode, child_blocks=child_blocks
    ).text


def _findings(baseline: str, staged: str, mode: str) -> list[tuple[str, str, str | None]]:
    """The non-info findings for one modified file at default flags:
    ``check_entries``, and ``lint_document`` on the staged text plus ``lint_diff``
    from the baseline, which must agree."""
    _, own = M.lint_document(staged, mode=mode)
    direct = list(own) + M.lint_diff(baseline, staged, mode=mode)
    staged_check = M.check_entries(
        [M.CommitEntry("M", "doc.md", "doc.md", baseline, staged)], mode=mode
    )
    via_check = [f for _, findings in staged_check.reports for f in findings]

    def shown(findings):
        return sorted((f.level, f.code, f.id) for f in findings if f.level != "info")

    assert shown(direct) == shown(via_check)
    return shown(direct)


@pytest.mark.parametrize("mode", MODES)
def test_fixture_is_a_lone_hand_stay_and_the_adoption_matches_a_child_stamp(mode):
    _commonmark_or_skip(mode)
    assert _findings(BASE, BASE, mode) == []
    # The digest the adoption writes is the one a child stamp mints on that item.
    unmarked = BASE.replace(" <!-- stay:narrow -->", "")
    minted = re.search(
        re.escape(ITEM) + r" <!-- stay:n\d+ subhash=sha256:([0-9a-f]+) -->\n",
        _stamp(unmarked, mode),
    )
    assert minted is not None
    assert minted.group(1) == SUBHASH
    # Only the marker's text changed.
    assert M.strip_markers(ADOPTED) == M.strip_markers(BASE)


@pytest.mark.parametrize("mode", MODES)
def test_adoption_alone_warns_adopted_id_and_has_no_error(mode):
    _commonmark_or_skip(mode)
    assert _findings(BASE, ADOPTED, mode) == [("warn", "ADOPTED_ID", "narrow")]


@pytest.mark.parametrize("mode", MODES)
def test_stamping_after_the_adoption_commit_is_clean_and_keeps_the_id(mode):
    _commonmark_or_skip(mode)
    stamped = _stamp(ADOPTED, mode)
    # The stamp leaves the adopted marker as it is and mints nothing over it.
    assert stamped.count("stay:narrow") == 1
    assert f"{ITEM} <!-- stay:narrow subhash=sha256:{SUBHASH} -->\n" in stamped
    assert _findings(ADOPTED, stamped, mode) == []


@pytest.mark.parametrize("mode", MODES)
def test_adopting_and_stamping_in_one_commit_reads_as_a_drop(mode):
    _commonmark_or_skip(mode)
    stamped = _stamp(ADOPTED, mode)
    assert _findings(BASE, stamped, mode) == [("error", "DROPPED_ID", "narrow")]
    # The same edit split at the adoption is clean on both sides, so the drop is
    # the order, not the stamp.
    assert not any(level == "error" for level, _, _ in _findings(BASE, ADOPTED, mode))
    assert _findings(ADOPTED, stamped, mode) == []


@pytest.mark.parametrize(
    "mode, expected",
    [
        ("blank-line", [("error", "DROPPED_ID", "narrow")]),
        ("commonmark", [("warn", "ADOPTED_ID", "narrow")]),
    ],
)
def test_a_block_only_stamp_in_the_same_commit_follows_the_segmenter(mode, expected):
    _commonmark_or_skip(mode)
    stamped = _stamp(ADOPTED, mode, child_blocks=False)
    assert "subhash" not in stamped.replace(f"subhash=sha256:{SUBHASH}", "")
    # The list stay sits on the line right after the last item in both modes;
    # only which block that line belongs to differs.
    assert re.search(r"Gate: call\.\n<!-- stay:n\d+ hash=sha256:[0-9a-f]+ -->\n", stamped)
    assert _findings(BASE, stamped, mode) == expected

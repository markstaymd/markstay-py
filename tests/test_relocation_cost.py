"""Work bound for SPEC.md §11's relocation scan (v1.11).

The shape: N kept ids, each block rewritten in a vocabulary the old text does
not share (so clause 1 holds for every id and the window is always scanned),
and RUN unmarked blocks of the old vocabulary and length typed directly above
each marker (so every window holds RUN free blocks, none scoring 0.8). A
document-wide scan would score every drifted id against all N * RUN free
blocks; the window scores each against its own RUN. The documents come from a
fixed LCG, the same in all four cores' tests, so the shape is identical.

Runs under pytest. The canonical twin is linter/test_relocation_cost.py.
"""

import importlib
import random
import time
from unittest import mock

L = importlib.import_module("markstay.lint")

WORDS = (
    "apple orchard fence river stone market window lantern harbor meadow "
    "copper silver ledger anchor thistle bramble cedar willow quarry summit "
    "garden basket candle mirror saddle kettle needle pebble ribbon timber"
).split()
OTHER = (
    "zebra quokka yak vulture jaguar ibex hyena gnu ferret dingo "
    "koala lemur mink narwhal ocelot puma quail raven sloth tapir"
).split()
RUN = 2


def relocation_docs(n: int, run: int = RUN) -> tuple[str, str]:
    """Before and after documents for N kept ids, RUN free blocks per window."""
    x = n

    def para(words):
        nonlocal x
        out = []
        for _ in range(30):
            x = (x * 1103515245 + 12345) & 0x7FFFFFFF
            out.append(words[(x >> 16) % len(words)])
        s = " ".join(out)
        return s[0].upper() + s[1:] + "."

    ids = [f"i{k:05d}" for k in range(n)]
    before = "".join(f"{para(WORDS)}\n<!-- stay:{i} -->\n\n" for i in ids)
    after = "".join(
        "".join(f"{para(WORDS)}\n\n" for _ in range(run))
        + f"{para(OTHER)}\n<!-- stay:{i} -->\n\n"
        for i in ids
    )
    return before, after


def scored_pairs(n: int) -> tuple[int, list]:
    """Body-score calls made by one lint_diff over the shape, and its findings."""
    before, after = relocation_docs(n)
    calls = 0
    real = L.body_score_norm

    def counted(q, c):
        nonlocal calls
        calls += 1
        return real(q, c)

    L.body_score_norm = counted
    try:
        findings = L.lint_diff(before, after)
    finally:
        L.body_score_norm = real
    return calls, findings


def test_window_scan_is_linear_in_the_free_blocks():
    for n in (100, 200, 400):
        calls, findings = scored_pairs(n)
        assert [f.code for f in findings] == ["HASH_DRIFT"] * n, n
        # One clause-1 score per id, then one per free block in its window.
        assert calls == n * (1 + RUN), (n, calls)


def test_window_scan_wall_time_roughly_doubles():
    def best(n):
        before, after = relocation_docs(n)
        out = float("inf")
        for _ in range(3):
            t = time.perf_counter()
            L.lint_diff(before, after)
            out = min(out, time.perf_counter() - t)
        return out

    small, large = best(200), best(400)
    # Linear doubles, quadratic quadruples; 3.0 leaves room for a loaded machine.
    assert large / small < 3.0, (small, large)


# A list is one block, so a one-item edit to a long one is the shape that made
# the quadratic ratio expensive: minutes for 145,000 characters.
LONG = 145_000


def long_list_docs(edited: tuple[float, ...]) -> tuple[str, str]:
    """A list of LONG characters, with the item at each given fraction edited."""
    r = random.Random(3)
    items, size = [], 0
    while size < LONG:
        items.append("- [ ] " + " ".join(r.choice(WORDS) for _ in range(30)))
        size += len(items[-1]) + 1
    after = list(items)
    for f in edited:
        after[int(len(items) * f)] += " zebra quokka yak"

    def doc(lines):
        return (
            "Intro.\n<!-- stay:intro001 -->\n\n"
            + "\n".join(lines)
            + "\n<!-- stay:list0001 -->\n"
        )

    return doc(items), doc(after)


def test_an_edit_to_a_long_list_never_computes_the_ratio():
    def refuse(q, c):
        raise AssertionError(f"ratio computed over {len(q)} and {len(c)} characters")

    # One edit off the middle is settled by the shared prefix or suffix. An edit
    # at the middle, or two spread out, leaves no run of half the list; there the
    # absence of a candidate above settles it.
    for edited in ((0.8,), (0.5,), (0.33, 0.67)):
        before, after = long_list_docs(edited)
        t = time.process_time()
        with mock.patch.object(L, "body_score_norm", refuse):
            findings = L.lint_diff(before, after)
        assert time.process_time() - t < 2.0, edited
        assert [f.code for f in findings] == ["HASH_DRIFT"], edited


def test_the_length_check_adds_no_scan_a_short_body_does_not_pay_for():
    n = 300
    calls = 0
    real = L._score_ceiling

    def counted(q, c):
        nonlocal calls
        calls += 1
        return real(q, c)

    # Every id piled on one block that clause 1 settles, under n free blocks.
    before = "".join(f"abcdef\n<!-- stay:id{i} -->\n\n" for i in range(n))
    after = "x\n\n" * n + "zabcdey\n"
    after += "".join(f"<!-- stay:id{i} -->\n" for i in range(n))
    with mock.patch.object(L, "_score_ceiling", counted):
        findings = L.lint_diff(before, after)
    assert [f.code for f in findings] == ["HASH_DRIFT"] * n
    assert calls == n  # clause 1 alone

    # Two copies nearest the block end the scan before the run above them.
    calls = 0
    old = "a" * 5_000
    after = "x\n\n" * n + f"{old}\n\n{old}\n\nz\n<!-- stay:id0 -->\n"
    with mock.patch.object(L, "_score_ceiling", counted):
        findings = L.lint_diff(f"{old}\n<!-- stay:id0 -->\n", after)
    assert [f.code for f in findings] == ["HASH_DRIFT"]
    assert calls == 4  # the length check stops at one, then clause 1, then two


def random_pairs(n: int):
    """Normalized bodies a few edits apart, over alphabets small enough to give
    the matcher repeats and ties, and with one character outside the BMP."""
    r = random.Random(7)
    for _ in range(n):
        al = "ab\U0001f600cdefgh"[: r.choice([1, 2, 3, 8])]

        def run(lo, hi):
            return "".join(r.choice(al) for _ in range(r.randint(lo, hi)))

        a = b = run(1, 60)
        for _ in range(r.randint(0, 4)):
            x = r.randint(0, len(b))
            b = b[:x] + run(0, 12) + b[min(len(b), x + r.randint(0, 12)) :]
        yield a, b


def test_the_bounds_hold_and_never_change_the_answer():
    sides = {(t, side): 0 for t in (0.5, 0.8) for side in (True, False)}
    for q, c in random_pairs(20_000):
        score = L.body_score_norm(q, c)
        assert L._score_floor(q, c) <= score <= L._score_ceiling(q, c), (q, c)
        for t in (0.5, 0.8):
            assert L._score_reaches(q, c, t) == (score >= t), (q, c, t)
            sides[t, score >= t] += 1
    assert min(sides.values()) > 500, sides


def test_scores_at_and_beside_the_thresholds():
    for q, c, t, score in (
        ("aabb", "aacc", 0.5, 0.5),  # floor exactly at the threshold
        ("aabbx", "aacc", 0.5, 4 / 9),
        ("aabbb", "aabccc", 0.5, 6 / 11),
        ("xaay", "zaaw", 0.5, 0.5),  # at the threshold, and the floor is 0
        ("aaaab", "aaaac", 0.8, 0.8),
        ("aaaabb", "aaaac", 0.8, 8 / 11),
        ("aaaaaaaa", "aaaaa", 0.8, 10 / 13),
        ("aaaaaa", "aaaa", 0.8, 0.8),  # ceiling exactly at the threshold
    ):
        assert L.body_score_norm(q, c) == score, (q, c)
        assert L._score_reaches(q, c, t) == (score >= t), (q, c)


def plain_moved_off(old, block, window):
    """SPEC.md §11's three clauses as written, every score computed in full."""
    q, c = L._match_normalize(old), L._match_normalize(block.content)
    if L.body_score_norm(q, c) >= L.RELOCATED_BELOW or c in q:
        return False
    above = window.candidates(block, old)
    return sum(L.body_score_norm(q, f) >= L.RELOCATED_AT for f in above) == 1


def test_verdicts_match_the_rule_computed_in_full():
    r = random.Random(11)

    def body(words, n):
        return " ".join(r.choice(words) for _ in range(n))

    def tweak(s):
        w = s.split(" ")
        for _ in range(r.choice([0, 1, 1, 2, 4, 8])):
            w[r.randrange(len(w))] = r.choice(OTHER)
        return " ".join(w)

    cases = []
    for _ in range(1_500):
        bodies = [body(WORDS, r.randint(3, 14)) for _ in range(3)]
        before = "".join(f"{s}\n<!-- stay:id{k} -->\n\n" for k, s in enumerate(bodies))
        after = ""
        for k, s in enumerate(bodies):
            for _ in range(r.choice([0, 1, 1, 2])):
                after += tweak(r.choice([s, s, s, r.choice(bodies)])) + "\n\n"
            now = r.choice([tweak(s), body(OTHER, r.randint(1, 14)), s])
            after += f"{now}\n<!-- stay:id{k} -->\n\n"
        cases.append((before, after))

    def run():
        return [[(f.code, f.id) for f in L.lint_diff(b, a)] for b, a in cases]

    got = run()
    with mock.patch.object(L, "_moved_off", plain_moved_off):
        assert got == run()
    codes = [code for case in got for code, _ in case]
    assert codes.count("RELOCATED_ID") > 100 and codes.count("HASH_DRIFT") > 100

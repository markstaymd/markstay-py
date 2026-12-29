"""``markstay history``: one stay's text, commit by commit, on throwaway repositories."""

from __future__ import annotations

import os
import random
import re
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from markstay import body_hash  # noqa: E402
from markstay import history as H  # noqa: E402
from markstay.cli import main  # noqa: E402

MARK = "<!-- stay:aaaa1111 -->"
SUB = "<!-- stay:aaaa1111 subhash=sha256:000000000000 -->"
RULED = "Direction (Kim, 2026-01-02): keep the owner."


def block(text):
    return f"{text}\n{MARK}\n"


def item(text, box=" "):
    return f"- [{box}] {text} {SUB}\n"


def row(*cells):
    return "| a | b |\n| --- | --- |\n| " + " | ".join(cells) + f" {SUB} |\n"


@pytest.fixture(autouse=True)
def _plain_git(monkeypatch, tmp_path_factory):
    home = tmp_path_factory.mktemp("home")
    for who in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{who}_NAME", "t")
        monkeypatch.setenv(f"GIT_{who}_EMAIL", "t@example.invalid")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(home / "none"))
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", str(home / "none"))


class Repo:
    def __init__(self, root: Path):
        self.root = root
        self.git("init", "-q", "-b", "main")

    def git(self, *args):
        res = subprocess.run(["git", *args], cwd=self.root, capture_output=True, check=True)
        return res.stdout.decode().strip()

    def write(self, files):
        for name, text in files.items():
            path = self.root / name
            if text is None:
                path.unlink()
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")

    def commit(self, files=()):
        self.write(dict(files))
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", "x")
        return self.git("rev-parse", "HEAD")

    def run(self, capsys, *args, name="a.md", mid="aaaa1111"):
        code = main(["history", str(self.root / name), mid, *args])
        got = capsys.readouterr()
        return code, got.out, got.err

    def events(self, name="a.md", mode="blank-line", mid="aaaa1111"):
        return H.history(str(self.root / name), mid, mode).events


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    return Repo(root)


def kinds(events):
    return [e.kind for e in events]


def texts(events):
    return [e.body for e in events if e.kind == "version"]


# --- what an id can name -----------------------------------------------------------------


@pytest.mark.parametrize("mark", [MARK, "<!-- stay:aaaa1111 hash=sha256:123456789abc -->"])
def test_history_block(repo, capsys, mark):
    one = repo.commit({"a.md": f"# T\n\nold text\n{mark}\n"})
    repo.commit({"a.md": f"# T\n\nold text\n{mark}\n\nunrelated\n"})
    two = repo.commit({"a.md": f"# T\n\nnew text\n{mark}\n\nunrelated\n"})
    events = repo.events()
    assert texts(events) == ["old text", "new text"]
    assert [e.commit for e in events] == [one, two]
    code, out, _ = repo.run(capsys)
    assert code == 0
    assert body_hash("old text", 12) in out and "-1 +1 words" in out
    assert "first version, a block in a.md" in out


def test_history_list_item(repo, capsys):
    pytest.importorskip("markdown_it")
    repo.commit({"a.md": "- other\n\n" + item("ship it")})
    repo.commit({"a.md": "- other, edited\n\n" + item("ship it now")})
    events = repo.events(mode="commonmark")
    assert texts(events) == ["[ ] ship it", "[ ] ship it now"]
    assert repo.run(capsys, "--commonmark")[0] == 0


def test_history_table_row(repo):
    repo.commit({"a.md": row("x", "y")})
    repo.commit({"a.md": row("x", "z")})
    events = repo.events()
    assert texts(events) == ["x|y", "x|z"]
    assert {e.element for e in events} == {"row"}


def test_history_unaddressable(repo, capsys):
    pytest.importorskip("markdown_it")
    loose = "- other\n\n" + item("ship it")
    repo.commit({"a.md": loose})
    code, out, err = repo.run(capsys)
    assert (code, out) == (2, "")
    assert "a.md line 3" in err and "--commonmark can" in err
    # In the past it is an event, and the version after it says so.
    repo.commit({"a.md": item("ship it")})
    events = repo.events()
    assert kinds(events) == ["unaddressable", "back", "version"]
    assert events[-1].skipped == 1


def test_history_unaddressable_in_identical_files(repo, capsys):
    pytest.importorskip("markdown_it")
    text = "- other\n\n" + item("ship it")
    repo.commit({"a.md": text, "b.md": text})
    assert all("--commonmark can" in repo.run(capsys, name=n)[2] for n in ("a.md", "b.md"))


def test_history_kind_change(repo, capsys):
    repo.commit({"a.md": "- one\n- two\n" + MARK + "\n"})
    repo.commit({"a.md": "- one\n- two " + SUB + "\n"})
    events = repo.events()
    assert kinds(events) == ["version", "element", "version"]
    assert events[1].detail == "now a list item, was a block"
    out = repo.run(capsys, "--from", events[0].hash)[1]
    assert "--- before\n- one\n- two\n+++ after\ntwo" in out


# --- which file ---------------------------------------------------------------------------


def test_history_rename(repo, capsys):
    repo.commit({"a.md": block("text")})
    repo.git("mv", "a.md", "b.md")
    moved = repo.commit()
    for name in ("a.md", "b.md"):
        events = repo.events(name)
        assert kinds(events) == ["version", "moved"]
        assert (events[1].commit, events[1].detail) == (moved, "moved to b.md")
    assert repo.run(capsys)[1].startswith("b.md  stay:aaaa1111")


@pytest.mark.parametrize("asked", ["a.md", "z/b.md"])
def test_history_move_same_commit(repo, asked):
    repo.commit({"a.md": "keep\n\n" + block("text"), "z/b.md": "other\n"})
    repo.commit({"a.md": "keep\n", "z/b.md": "other\n\n" + block("text, edited")})
    events = repo.events(asked)
    assert kinds(events) == ["version", "moved", "version"]
    assert texts(events) == ["text", "text, edited"]


@pytest.mark.parametrize("asked", ["a.md", "b.md"])
def test_history_copy_then_remove(repo, asked):
    repo.commit({"a.md": "keep\n\n" + block("text")})
    repo.commit({"b.md": block("text")})
    repo.commit({"a.md": "keep\n"})
    repo.commit({"b.md": block("text two")})
    events = repo.events(asked)
    assert kinds(events) == ["version", "moved", "version"]


def test_history_diverged_copies(repo):
    repo.commit({"a.md": block("text")})
    repo.commit({"b.md": block("text")})
    repo.commit({"a.md": block("text, edited in the source")})
    repo.commit({"a.md": None})
    # Asked for the source, its own edit is shown and the copy is named.
    events = repo.events("a.md")
    assert texts(events) == ["text", "text, edited in the source", "text"]
    assert [e.detail for e in events if e.kind == "other-text"] == [
        "b.md has other text under this id"
    ]
    # Asked for the copy, the text never changed, and the source is named.
    events = repo.events("b.md")
    assert texts(events) == ["text"]
    assert "a.md has other text under this id" in [e.detail for e in events]


def test_history_several_files(repo, capsys):
    repo.commit({"a.md": "nothing here\n", "b.md": block("text"), "c.md": block("text")})
    code, _, err = repo.run(capsys)
    assert code == 2 and "in several files now (b.md, c.md)" in err
    repo.commit({"b.md": None, "c.md": None, "d.md": block("text")})
    assert kinds(repo.events()) == ["several", "back", "version"]


def test_history_only_ever_in_several_files(repo, capsys):
    repo.commit({"a.md": "x\n", "b.md": block("text"), "c.md": block("text")})
    repo.commit({"b.md": None, "c.md": None})
    code, _, err = repo.run(capsys)
    assert code == 2 and "only ever in several files at once (b.md, c.md)" in err


def test_history_several_files_before_a_gap(repo):
    """What holds the id after a gap says nothing about which copy to follow before it."""
    repo.commit({"a.md": "x\n", "b.md": block("one"), "c.md": block("two")})
    repo.commit({"b.md": block(f"one {RULED}")})
    repo.commit({"b.md": None, "c.md": None})
    repo.commit({"b.md": block(f"one {RULED}")})
    h = H.history(str(repo.root / "a.md"), "aaaa1111")
    assert kinds(h.events) == ["several", "gone", "back", "version"]
    assert H.since(h, RULED) == (3, False)


def test_history_duplicate_id(repo, capsys):
    repo.commit({"a.md": "## T\n\n" + block("one")})
    repo.commit({"a.md": "## T\n\n" + block("one") + "\n## U\n\n" + block("two")})
    code, _, err = repo.run(capsys)
    assert code == 2 and "lines 3, 8" in err and "markstay repair" in err
    repo.commit({"a.md": "## T\n\n" + block("three")})
    events = repo.events()
    assert kinds(events) == ["version", "twice", "back", "version"]
    assert events[-1].skipped == 1


# --- naming a version by hash --------------------------------------------------------------


def test_history_unknown_hash(repo, capsys):
    repo.commit({"a.md": block("one")})
    code, out, err = repo.run(capsys, "--from", "abcdef")
    assert (code, out) == (2, "") and "squashed" in err
    assert "is not a hash" in repo.run(capsys, "--from", "xyz")[2]


def test_history_ambiguous_hash(repo, capsys):
    by_first = {}
    for i in range(17):  # more texts than first digits, so two must share one
        by_first.setdefault(body_hash(f"t{i}")[0], []).append(f"t{i}")
        repo.commit({"a.md": block(f"t{i}")})
    digit, pair = next((d, t) for d, t in by_first.items() if len(t) > 1)
    code, _, err = repo.run(capsys, "--from", digit)
    assert code == 2 and all(body_hash(t, 12) in err for t in pair)
    full = "SHA256:" + body_hash(pair[0]).upper()
    assert repo.run(capsys, "--from", full)[0] == 0


def test_history_reverted(repo, capsys):
    repo.commit({"a.md": block("one")})
    repo.commit({"a.md": block("two")})
    repo.commit({"a.md": block("one")})
    one = body_hash("one", 12)
    out = repo.run(capsys, "--from", one, "--to", one)[1]
    assert body_hash("two", 12) in out
    assert "No difference. It changed in between, see the list." in out


def test_history_wrong_order(repo, capsys):
    repo.commit({"a.md": block("one")})
    repo.commit({"a.md": block("two")})
    args = ("--from", body_hash("two", 12), "--to", body_hash("one", 12))
    code, _, err = repo.run(capsys, *args)
    assert code == 2 and "swap them" in err


# --- naming a version by its words -----------------------------------------------------------


def test_history_since(repo, capsys):
    """The commit that adds a ruling often edits the item too, so the two are apart."""
    repo.commit({"a.md": item("owner Ann, due May")})
    ruled = repo.commit({"a.md": item(f"owner Bob, due May. {RULED}")})
    repo.commit({"a.md": item(f"owner Bob, due June. {RULED}")})
    repo.commit({"a.md": item(f"owner Bob, due June. {RULED} Note: built.", "x")})
    code, out, _ = repo.run(capsys, "--since", "Direction  (Kim,\n2026-01-02)")
    assert code == 0
    listing, added, then = re.split(r"\n== .*\n", out)
    assert "== in the commit that added it" in out and "== since then" in out
    assert ruled[:9] in listing and "first version" not in listing
    assert "[-Ann-]{+Bob+}" in added and "June" not in added
    assert "[-May-]{+June+}" in then and "Bob+}" not in then
    assert "[-[ ]-]{+[x]+}" in then and "{+Note: built.+}" in then


def test_history_since_not_found(repo, capsys):
    repo.commit({"a.md": block("text") + "\nelsewhere entirely\n"})
    assert "it is elsewhere in a.md" in repo.run(capsys, "--since", "elsewhere entirely")[2]
    code, _, err = repo.run(capsys, "--since", "no such words")
    assert code == 2 and "has that text" in err
    assert repo.run(capsys, "--since", " ")[0] == 2
    repo.commit({"b.md": block(f"text {RULED}")})
    assert "but b.md had it" in repo.run(capsys, "--since", RULED)[2]


def test_history_since_first_version(repo, capsys):
    repo.commit({"a.md": f"text {RULED}\n"})
    repo.commit({"a.md": block(f"text {RULED}")})
    code, out, _ = repo.run(capsys, "--since", RULED)
    assert code == 0 and "may be older than the id" in out
    assert "in the commit that added it" not in out and "No difference." in out


def test_history_since_text_gone(repo, capsys):
    repo.commit({"a.md": block("text")})
    repo.commit({"a.md": block(f"text {RULED}")})
    repo.commit({"a.md": block("text again")})
    out = repo.run(capsys, "--since", RULED)[1]
    assert "as first written, is no longer there" in out
    assert "text [-Direction (Kim, 2026-01-02): keep the owner.-]{+again+}" in out


def test_history_since_after_unreadable(repo, capsys):
    """The ruling lands while the item is nested and has no address. The next readable
    version also changes the owner, which must not be credited to the ruling."""
    pytest.importorskip("markdown_it")
    repo.commit({"a.md": item("owner Ann.")})
    repo.commit({"a.md": "- parent\n  " + item(f"owner Ann. {RULED}")})
    repo.commit({"a.md": item(f"owner Bob. {RULED}")})
    code, out, _ = repo.run(capsys, "--commonmark", "--since", RULED)
    assert code == 0 and "in the commit that added it" not in out
    assert "== edits up to here, the text may be older" in out
    assert "on nothing this segmenter can address" in out
    assert "could not be read just before" in out


# --- where history starts and stops ------------------------------------------------------------


def test_history_removed(repo, capsys):
    repo.commit({"a.md": "keep\n\n" + block("one")})
    gone = repo.commit({"a.md": "keep\n"})
    events = repo.events()
    assert (events[-1].kind, events[-1].commit) == ("removed", gone)
    assert repo.run(capsys, "--from", body_hash("one", 12))[0] == 0


def test_history_removed_on_disk(repo):
    repo.commit({"a.md": block("one")})
    repo.write({"a.md": None})
    last = repo.events()[-1]
    assert (last.kind, last.commit) == ("removed", H.UNCOMMITTED)


def test_history_gap(repo):
    repo.commit({"a.md": "keep\n\n" + block("one")})
    repo.commit({"a.md": "keep\n"})
    repo.commit({"a.md": "keep\n\n" + block("two")})
    events = repo.events()
    assert kinds(events) == ["version", "gone", "back", "version"]
    assert (events[-1].removed, events[-1].added, events[-1].skipped) == (1, 1, 1)


def test_history_no_such_id(repo, capsys):
    repo.commit({"a.md": f"`{MARK}` quoted\n\ntext\n<!-- stay:aaaa11112222 -->\n"})
    code, _, err = repo.run(capsys)
    assert code == 2 and "has or had the id" in err
    assert "not a stay id" in repo.run(capsys, mid="a b")[2]
    assert "no such file" in repo.run(capsys, name="typo.md", mid="aaaa11112222")[2]
    assert repo.run(capsys, mid="stay:aaaa11112222")[0] == 0


def test_history_outside_git(repo, tmp_path, capsys):
    repo.write({"a.md": block("text")})
    assert "no commits yet" in repo.run(capsys)[2]
    loose = tmp_path / "loose.md"
    loose.write_text(block("text"))
    assert main(["history", str(loose), "aaaa1111"]) == 2
    assert "not in a git repository" in capsys.readouterr().err
    assert "not a Markdown file" in repo.run(capsys, name="a.txt")[2]
    (tmp_path / "loop.md").symlink_to(tmp_path / "loop.md")
    assert main(["history", str(tmp_path / "loop.md"), "aaaa1111"]) == 2


def test_history_only_on_disk(repo, capsys):
    repo.commit({"z.md": "other\n"})
    repo.write({"a.md": block("text")})
    code, out, _ = repo.run(capsys)
    assert code == 0 and "uncommitted" in out
    assert kinds(repo.events()) == ["version"]


def test_history_uncommitted(repo):
    repo.commit({"a.md": block("one")})
    repo.write({"a.md": block("two")})
    assert [e.commit for e in repo.events()][-1] == H.UNCOMMITTED
    # A move into a file git does not track yet.
    repo.write({"a.md": None, "new.md": block("two")})
    events = repo.events()
    assert kinds(events) == ["version", "moved", "version"]
    assert (events[-1].path, events[-1].commit) == ("new.md", H.UNCOMMITTED)


def test_history_shallow(repo, tmp_path, capsys):
    repo.commit({"a.md": block("one")})
    repo.commit({"a.md": block(f"one {RULED}")})
    repo.commit({"a.md": block(f"two {RULED}")})
    clone = tmp_path / "clone"
    subprocess.run(
        ["git", "clone", "-q", "--depth", "2", f"file://{repo.root}", str(clone)], check=True
    )
    assert main(["history", str(clone / "a.md"), "aaaa1111", "--since", RULED]) == 0
    out = capsys.readouterr().out
    assert "shallow clone" in out and "in the commit that added it" not in out
    assert "may be older than the id" in out


def test_history_merge(repo):
    repo.commit({"a.md": block("one")})
    repo.git("checkout", "-q", "-b", "side")
    repo.commit({"a.md": block("two")})
    repo.commit({"a.md": block("three")})
    repo.git("mv", "a.md", "b.md")
    repo.commit()
    repo.git("checkout", "-q", "main")
    repo.commit({"z.md": "other\n"})
    repo.git("merge", "-q", "--no-ff", "-m", "m", "side")
    events = repo.events("b.md")
    assert texts(events) == ["one", "three"]
    assert events[-1].commit == repo.git("rev-parse", "HEAD")


# --- showing the change ---------------------------------------------------------------------------


def test_history_large_jump(repo, capsys):
    old, new = "alpha beta gamma delta", "12345 67890 13579 24680"
    repo.commit({"a.md": block(old)})
    repo.commit({"a.md": block(new)})
    out = repo.run(capsys, "--from", body_hash(old, 12))[1]
    assert out.count("similar: heavy rewrite") == 2
    assert f"--- before\n{old}\n+++ after\n{new}" in out
    # Ends the same, or alike, with the jump in between.
    repo.commit({"a.md": block(old)})
    out = repo.run(capsys, "--from", body_hash(old, 12))[1]
    assert "!! a step in between was a heavy rewrite" in out and "No difference." in out
    repo.commit({"a.md": block(old + " more")})
    out = repo.run(capsys, "--from", body_hash(old, 12))[1]
    assert "!! a step in between was a heavy rewrite" in out and "{+more+}" in out


def test_history_repeated_words_are_not_a_jump(repo):
    """difflib's default heuristic scores this one-word edit 0.0."""
    repo.commit({"a.md": block("word " * 100 + "end")})
    repo.commit({"a.md": block("x " + "word " * 100 + "end")})
    assert repo.events()[-1].similarity is None


def test_history_shared_punctuation_does_not_hide_a_jump(repo):
    repo.commit({"a.md": block("aaaaaaaaaa, bbbbbbbbbb.")})
    repo.commit({"a.md": block("1111111111, 2222222222.")})
    assert repo.events()[-1].similarity < 0.2


def test_history_growth_is_not_a_jump(repo, capsys):
    repo.commit({"a.md": block("ship it")})
    repo.commit({"a.md": block(f"ship it {RULED * 5}")})
    assert repo.events()[-1].similarity is None
    assert "ship it {+Direction" in repo.run(capsys, "--from", body_hash("ship it", 12))[1]


def test_history_whitespace_only(repo, capsys):
    repo.commit({"a.md": block("one two three")})
    repo.commit({"a.md": block("one  two\nthree")})
    out = repo.run(capsys, "--from", body_hash("one two three", 12))[1]
    assert "punctuation or whitespace" in out
    assert "one[-\\s-]{+\\s\\s+}two[-\\s-]{+\\n+}three" in out
    # Outside the hash (SPEC.md §8), so no version.
    repo.write({"a.md": "one  two  \r\nthree\r\n" + MARK + "\n"})
    assert len(texts(repo.events())) == 2


def test_history_word_diff_shortens_long_runs():
    words = [f"w{i}" for i in range(60)]
    a, b = " ".join(words), " ".join(words[:30] + ["NEW"] + words[30:])
    want = "... w24 w25 w26 w27 w28 w29 {+NEW+} w30 w31 w32 w33 w34 w35 ..."
    assert H.word_diff(a, b) == want
    assert H.word_diff("a b c", "a b c") == "a b c"


def test_history_word_diff_shows_whitespace_beside_a_changed_word():
    assert H.word_diff("one two end", "one\nthree end") == "one[- two-]{+\nthree+} end"
    assert H.word_diff("one two", "one\nNEW two") == "one{+\nNEW+} two"
    assert H.word_diff("one two", "one NEW two") == "one {+NEW+} two"
    assert H.word_diff("one", "one\u00a0") == "one{+\u00a0+}"


def test_history_word_diff_loses_nothing():
    """Reading only one side of the marks gives that side's text back, spaces included.
    The one space before a mark belongs to what the mark adds or removes."""
    rng = random.Random(7)

    def text():
        words = [rng.choice(["a", "b", "c", ".", "[x]"]) for _ in range(rng.randrange(1, 9))]
        return "".join(w + rng.choice([" ", " ", "  ", "\n"]) for w in words).strip()

    def read(diff, keep):
        out = ""
        for m in re.finditer(r"( ?)(?:\[-(.*?)-\])?(?:\{\+(.*?)\+\})?|.", diff, re.S):
            space, sides = m.group(1), {"-": m.group(2), "+": m.group(3)}
            if sides["-"] is None and sides["+"] is None:
                out += m.group(0)
            elif sides[keep] is not None:
                out += space + sides[keep].replace("\\s", " ").replace("\\n", "\n")
        return out

    for _ in range(2000):
        a, b = text(), text()
        diff = H.word_diff(a, b, context=99)
        assert (read(diff, "-"), read(diff, "+")) == (a, b), (a, b, diff)


def test_history_terminal_controls_are_drawn(repo, capsys):
    repo.commit({"a.md": block("safe")})
    repo.commit({"a.md": block("safe \x1b[2J")})
    out = repo.run(capsys, "--from", body_hash("safe", 12))[1]
    assert "\x1b" not in out and "\\x1b" in out
    code, _, err = repo.run(capsys, name="\x1b[2J.txt")
    assert code == 2 and "\x1b" not in err


# --- git's own settings -------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["café.md", "[a].md", "a b.md"])
def test_history_git_settings(repo, name):
    repo.git("config", "log.showRoot", "false")
    repo.git("config", "log.follow", "true")
    repo.git("config", "log.showSignature", "true")
    repo.git("config", "color.ui", "always")
    repo.git("config", "diff.shout.textconv", "tr a-z A-Z <")
    repo.commit({name: block("one"), ".gitattributes": "*.md diff=shout\n", "a.md": "x\n"})
    repo.commit({name: block("two")})
    assert texts(repo.events(name)) == ["one", "two"]
    assert texts(repo.events("a.md")) == ["one", "two"]


@pytest.mark.skipif(sys.platform != "linux", reason="needs a filesystem that takes any bytes")
def test_history_git_settings_undecodable_name(repo):
    raw = os.path.join(os.fsencode(repo.root), b"\xff.md")
    for text in ("one", "two"):
        with open(raw, "wb") as f:
            f.write(block(text).encode())
        repo.commit({"a.md": "x\n"})
    events = repo.events("a.md")
    assert texts(events) == ["one", "two"] and events[0].path == "\\xff.md"


def test_history_through_a_symlink(repo, tmp_path):
    repo.commit({"docs/a.md": block("one")})
    link = tmp_path / "link.md"
    link.symlink_to(repo.root / "docs" / "a.md")
    assert texts(H.history(str(link), "aaaa1111").events) == ["one"]


def test_history_writes_nothing(repo, capsys):
    repo.commit({"a.md": block("one")})
    repo.commit({"a.md": block(f"two {RULED}")})
    repo.write({"a.md": block(f"three {RULED}"), "new.md": "x\n"})

    def snapshot():
        return {
            str(p): (p.stat().st_mtime_ns, p.read_bytes())
            for p in sorted(repo.root.rglob("*"))
            if p.is_file()
        }

    before = snapshot()
    assert repo.run(capsys, "--since", RULED)[0] == 0
    assert snapshot() == before


def test_history_options_that_do_not_combine(repo, capsys):
    for args in (("--since", "x", "--from", "ab"), ("--to", "ab")):
        with pytest.raises(SystemExit) as stop:
            repo.run(capsys, *args)
        assert stop.value.code == 2


def _status(repo):
    index = repo.root / ".git" / "index"
    return index.read_bytes(), index.stat().st_mtime_ns


@pytest.mark.parametrize("flag", ["--assume-unchanged", "--skip-worktree"])
def test_history_sees_edits_the_index_hides(repo, flag):
    repo.commit({"a.md": block("one")})
    repo.git("update-index", flag, "a.md")
    repo.write({"a.md": block("two")})
    assert texts(repo.events()) == ["one", "two"]


def test_history_runs_no_filter_and_leaves_the_index(repo, tmp_path):
    repo.commit({"a.md": block("one"), ".gitattributes": "*.md filter=audit\n"})
    ran = tmp_path / "ran"
    for step in ("clean", "smudge", "process"):
        repo.git("config", f"filter.audit.{step}", f"touch '{ran}'; cat")
    os.utime(repo.root / "a.md", (1, 1))  # stale stat data, which a git diff would refresh
    before = _status(repo)
    assert kinds(repo.events()) == ["version"]
    repo.write({"a.md": block("two")})
    assert texts(repo.events()) == ["one", "two"]
    assert not ran.exists() and _status(repo) == before


def test_history_does_not_leave_the_repository(repo, tmp_path):
    repo.commit({"dir/a.md": block("one"), "b.md": "x\n"})
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "a.md").write_text(block("not in the repository"))
    (repo.root / "dir" / "a.md").unlink()
    (repo.root / "dir").rmdir()
    (repo.root / "dir").symlink_to(outside)
    events = repo.events("b.md")
    assert texts(events) == ["one"] and events[-1].kind == "removed"


def test_history_crlf_checkout_is_not_an_edit(repo):
    repo.commit({"a.md": block("one")})
    (repo.root / "a.md").write_bytes(block("one").replace("\n", "\r\n").encode())
    assert {e.commit for e in repo.events()} == {repo.git("rev-parse", "HEAD")}


# --- cutting a document into sections ----------------------------------------------------------------

CUTS = {
    "plain": ("# T\n\n## A\n\nx\n\n## B\n\ny\n", 3),
    "frontmatter": ("---\na: b\n## c: d\n---\n\n## A\n\nx\n", 2),
    "no blank line": ("text\n## A\n\nx\n", 1),
    "fence": ("```\n\n## A\n\n```\n\n## B\n\nx\n", 2),
    "unclosed fence": ("```\n\n## A\n", 1),
    "comment": ("<!--\n\n## A\n\n-->\n\n## B\n\nx\n", 2),
    "script": ("<script></b>\n\n## A\n\n</script>\n\n## B\n\nx\n", 2),
    "html in a list item": (f"- <script>\n\n## A\n\ntext `{MARK}`\n", 1),
    "html that a blank line ends": ("<div>\ny\n\n## A\n\nx\n", 2),
    "marker across lines": (
        'x {/* stay:bbbb2222 quote="\n\n## A\n\n- y" */}\n\n## B\n\nz\n',
        1,
    ),
    "close inside a value": ('x\n{/* stay:bbbb2222 quote="*/}\n\n## A\n" */}\n\n## B\n', 1),
}


@pytest.mark.parametrize("mode", ["blank-line", "commonmark"])
@pytest.mark.parametrize("name", CUTS)
def test_history_sections_parse_as_the_whole(name, mode):
    if mode == "commonmark":
        pytest.importorskip("markdown_it")
    text, count = CUTS[name]
    text = re.sub(r"(?m)^([xyz])$", rf"- \1 {SUB}", text)
    parts = H.sections(text)
    assert len(parts) == count
    joined = [
        H.Occurrence(o.element, o.body, o.line + at)
        for at, part in parts
        for o in H.occurrences(part, mode).get("aaaa1111", [])
    ]
    assert joined == H.occurrences(text, mode).get("aaaa1111", [])


def test_history_worker_processes_agree(monkeypatch, repo):
    for text in ("one", "two", "three"):
        repo.commit({"a.md": f"## A\n\n{block(text)}\n## B\n\nother {text}\n"})
    alone = repo.events()
    monkeypatch.setattr(H, "_POOL_CHARS", 0)
    assert repo.events() == alone and len(alone) == 3

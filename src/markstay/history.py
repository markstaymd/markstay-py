"""What one stay's text said, commit by commit (``markstay history``).

A marker keeps one hash and ``restamp`` overwrites it, so a document never holds its
own past. Git does, and a stay id is enough to read it back: this module finds every
Markdown file that ever carried the id, reads the text under it at each commit, and
returns the result as a stream of events. It writes nothing.

Three choices carry the correctness:

* **The id is the evidence, not the filename.** Files are found by searching history
  for the id, so a rename, a move to another file and a copy followed by a removal are
  all the same case, and git's similarity-based rename detection is not used.
* **A stretch that cannot be read is an event, never a silent gap.** An id used twice,
  or a marker the segmenter gives no owner, has no version. The version after it is
  marked, so a caller does not credit it to the wrong commit.
* **Only whole ``##`` sections are parsed.** Reading each distinct section once makes a
  long history affordable, and a heading after a blank line ends every block before
  it, so a section parses as it does in its file. Where that is in doubt
  (:func:`sections`), the file is not cut.

Merges are read along the first parent: a side branch's edits are one step, at the merge.
"""

from __future__ import annotations

import difflib
import os
import re
import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from . import lint as L
from .quote import normalize
from .staged import is_markdown

HASH_LENGTH = 12
JUMP = 0.5  # a step less alike than this may be flagged, and not shown as a word diff
UNCOMMITTED = "uncommitted"

_ID = re.compile(r"[A-Za-z0-9_-]+")
_MARKER = re.compile(r"(<!--|\{/\*)\s*stay:")
# The whitespace §8 trims, then a task checkbox, a word, or any other character: a
# no-break space is hashed text, so it is a token and not a gap.
_TOKEN = re.compile(r"([ \t\n\r\f\v]*)(\[[ xX]\]|\w+|[^\w \t\n\r\f\v])")
_POOL_CHARS = 2_000_000  # below this, starting worker processes costs more than it saves
_POOL_MAX = 8  # a lookup is one question, not a reason to take over the machine


class HistoryError(Exception):
    """The question has no answer here; the message says why."""


@dataclass(frozen=True)
class Occurrence:
    """One place a document carries the id."""

    element: str | None  # 'block' | 'list' | 'row'; None when nothing owns the marker
    body: str
    line: int  # of the element, or of the marker when nothing owns it


@dataclass
class Event:
    """One line of an element's history.

    ``kind`` is ``version`` for a text the id named, and otherwise one of ``moved``,
    ``element``, ``other-text``, ``gone``, ``twice``, ``several``, ``unaddressable``,
    ``back`` or ``removed``."""

    kind: str
    commit: str
    date: str
    path: str = ""
    detail: str = ""
    # versions only
    hash: str = ""
    body: str = ""
    element: str = ""
    first: bool = False
    removed: int = 0
    added: int = 0
    similarity: float | None = None  # to the version before, when the step is a jump
    skipped: int = 0  # commits just before this one where the id could not be read


@dataclass
class History:
    id: str
    path: str  # the file that holds the id now, or held it last
    events: list[Event] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    others: list[tuple[str, str]] = field(default_factory=list)  # (path, text) not followed
    current: str = ""  # the whole of the file at `path`

    @property
    def versions(self) -> list[Event]:
        return [e for e in self.events if e.kind == "version"]


# --- git ----------------------------------------------------------------------------

# Settings that would change an answer, or run a program the repository names.
_CONFIG = "-c log.follow=false -c log.showSignature=false -c core.fsmonitor=false".split()
_ENV = {"GIT_OPTIONAL_LOCKS": "0"}  # git may otherwise refresh the index in passing
_LOG = (
    "log --first-parent --diff-merges=first-parent --root --no-renames --raw --no-abbrev"
    " --no-textconv --no-ext-diff --no-color --reverse -z --format=%x01%H%x20%cs"
).split()


def _git(repo: str, *args, ok=(0,)) -> bytes:
    res = subprocess.run(
        ["git", *_CONFIG, *args],
        cwd=repo,
        env={**os.environ, **_ENV},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if res.returncode not in ok:
        why = res.stderr.decode("utf-8", "replace").strip()
        raise HistoryError(f"git failed: {why}")
    return res.stdout


def _log(repo: str, *args, literal: bool = False):
    """``(commit, date, {path: blob or None})`` oldest first. Paths stay bytes."""
    pre = ("--literal-pathspecs",) if literal else ()
    fields = iter(_git(repo, *pre, *_LOG, *args).split(b"\0"))
    out: list[tuple[str, str, dict[bytes, str | None]]] = []
    for item in fields:
        item = item.lstrip(b"\n")
        if item.startswith(b"\x01"):
            commit, date = item[1:].decode("ascii").split()
            out.append((commit, date, {}))
        elif item.startswith(b":"):
            _, mode, _, blob, _ = item.decode("ascii").split()
            # Only a regular file holds Markdown: a symlink's blob is a path.
            out[-1][2][next(fields)] = blob if mode.startswith("100") else None
    return out


def _blobs(repo: str, shas: list[str]):
    """The text of each blob, through one ``git cat-file`` process."""
    if not shas:
        return
    with subprocess.Popen(
        ["git", "cat-file", "--batch"],
        cwd=repo,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as proc:
        assert proc.stdin and proc.stdout
        for sha in shas:
            proc.stdin.write(sha.encode("ascii") + b"\n")
            proc.stdin.flush()
            head = proc.stdout.readline().split()
            if len(head) != 3:
                raise HistoryError(f"git cannot read object {sha}")
            data = proc.stdout.read(int(head[2]))
            proc.stdout.read(1)
            yield sha, data.decode("utf-8", "replace")


def plain(text: str) -> str:
    """Text from a repository with terminal control characters made visible."""
    return "".join(c if c.isprintable() or c in "\n\t" else ascii(c)[1:-1] for c in text)


def _show(path: bytes) -> str:
    """A path fit to print on one line, undecodable bytes escaped."""
    return "".join(
        c if c.isprintable() else ascii(c)[1:-1]
        for c in path.decode("utf-8", "backslashreplace")
    )


# --- reading one document -------------------------------------------------------------


def _uncuttable(text: str) -> bool:
    """Whether a marker might hold a heading: one that does not close on its own line,
    or whose apparent close sits inside a quoted value."""
    for m in _MARKER.finditer(text):
        end = text.find("\n", m.end())
        line = text[m.end() : end if end >= 0 else len(text)]
        body, closed, _ = line.partition("-->" if m.group(1) == "<!--" else "*/}")
        if not closed or body.count('"') % 2:
            return True
    return False


def sections(md: str) -> list[tuple[int, str]]:
    """``(lines before it, text)`` for each part of ``md``, cut before every ``##``
    heading at the left margin that follows a blank line. Such a heading ends any block
    before it, so the parts parse as the whole does.

    Not cut: inside frontmatter, a fence or an HTML block, and nowhere at all in a
    document where a marker may span lines.

    A leading byte-order mark is read as SPEC.md §5.7 has it and handed back on the
    first part, because each part is parsed as a document of its own."""
    mark, text = L._split_byte_order_mark(md)
    text = L._blank_frontmatter(text.replace("\r\n", "\n").replace("\r", "\n"))
    if "\n## " not in text or _uncuttable(text):
        return [(0, mark + text)]
    lines = text.split("\n")
    inside, _ = L._fence_state(text)
    out, start = [], 0
    # The HTML state the parser keeps for §3.5, by the same steps: it must be clear at
    # a cut, because a section is parsed as if nothing were open before it.
    html, pending = False, []
    for i, line in enumerate(lines):
        opens = ends = None
        if "<" in line:
            content = line
            while (prefix := L._SPAN_CONTAINER_RE.match(content)) and prefix.end():
                content = content[prefix.end() :]
            content = content.lstrip(" \t")
            opens = content.startswith("<")
            ends = next((e for o, e in L._SPAN_HTML_BLOCKS if opens and o.match(content)), None)
        unmet = [ends] if ends and not ends.search(line) else []
        if html:
            pending = [e for e in pending + unmet if not e.search(line)]
            html = bool(pending or line.strip(" \t"))
        elif i + 1 in inside:
            continue
        elif opens:
            html, pending = True, unmet
        elif line.startswith("## ") and i > start and not lines[i - 1].strip(" \t"):
            out.append((start, "\n".join(lines[start:i])))
            start = i
    out.append((start, "\n".join(lines[start:])))
    return [(0, mark + out[0][1]), *out[1:]]


def occurrences(text: str, mode: str) -> dict[str, list[Occurrence]]:
    """Every id in ``text`` with each place that carries it."""
    out: dict[str, list[Occurrence]] = {}

    def add(marker, element, body, line):
        if marker.id and not marker.malformed:
            out.setdefault(marker.id, []).append(Occurrence(element, body, line))

    for block in L.parse_document(text, mode=mode, child_blocks=True):
        for mk in block.markers:
            # §16: a marker carrying `subhash` is never the stay of its container.
            if mk.has_subhash or block.index < 0:
                add(mk, None, "", mk.line)
            else:
                add(mk, "block", block.content, block.line)
        for child in block.children:
            for mk in child.markers:
                add(mk, child.kind, child.content, child.line)
    return out


def _cut_for(job: tuple[str, str]) -> list[tuple[int, str]]:
    md, needle = job
    return [part for part in sections(md) if needle in part[1]]


def _parse_for(job: tuple[str, str, str]) -> list[Occurrence]:
    text, mode, mid = job
    return occurrences(text, mode).get(mid, [])


def _read_all(texts: list[str], mid: str, mode: str) -> list[list[Occurrence]]:
    """The id's occurrences in each text, each distinct section parsed once."""
    needle = f"stay:{mid}"
    pool = None
    workers = min(_POOL_MAX, os.cpu_count() or 1)
    if sum(map(len, texts)) > _POOL_CHARS and workers > 1:
        pool = ProcessPoolExecutor(workers)

    def run(work, jobs):
        return list(pool.map(work, jobs, chunksize=2) if pool else map(work, jobs))

    try:
        cuts = run(_cut_for, [(t, needle) for t in texts])
        # Longest first, so that no worker is left with a long one at the end.
        distinct = sorted({s for cut in cuts for _, s in cut}, key=len, reverse=True)
        found = dict(zip(distinct, run(_parse_for, [(s, mode, mid) for s in distinct])))
    finally:
        if pool:
            pool.shutdown()
    return [
        [Occurrence(o.element, o.body, o.line + at) for at, s in cut for o in found[s]]
        for cut in cuts
    ]


# --- the walk ---------------------------------------------------------------------------


@dataclass
class _State:
    """Who holds the id after one commit, and which file is followed there."""

    commit: str
    date: str
    holders: dict[bytes, list[Occurrence]]
    path: bytes = b""  # empty when no file is followed
    status: str = "gone"  # or 'ok' | 'several' | 'twice' | 'unaddressable'


def _choose(states: list[_State], asked: bytes) -> None:
    """Pick the one file followed at each commit, newest first: the file asked for, else
    the file followed at the commit after, else the only one that holds the id."""
    later = b""
    for st in reversed(states):
        if asked in st.holders:
            st.path = asked
        elif later in st.holders:
            st.path = later
        elif len(st.holders) == 1:
            st.path = next(iter(st.holders))
        else:
            st.status = "several" if st.holders else "gone"
            later = b""  # nothing older follows from what lies past this stretch
            continue
        later = st.path
        found = st.holders[st.path]
        if len(found) > 1:
            st.status = "twice"
        else:
            st.status = "ok" if found[0].element else "unaddressable"


_ELEMENTS = {"block": "a block", "list": "a list item", "row": "a table row"}


def _unreadable(st: _State) -> str:
    if st.status == "gone":
        return "gone"
    if st.status == "twice":
        at = ", ".join(str(o.line) for o in st.holders[st.path])
        return f"id used twice in {_show(st.path)}, lines {at}"
    if st.status == "several":
        return "in several files: " + ", ".join(sorted(map(_show, st.holders)))
    return "on nothing this segmenter can address"


def _events(states: list[_State]) -> list[Event]:
    out: list[Event] = []
    last: Event | None = None  # the last version
    path = b""
    status, skipped, named = "gone", 0, set()
    for st in states:

        def emit(kind, detail):
            out.append(Event(kind, st.commit, st.date, _show(st.path or path), detail))

        if st.path and path and st.path != path:
            emit("moved", f"moved to {_show(st.path)}")
        path = st.path or path
        before, status = status, st.status
        if status != "ok":
            skipped += bool(out) or status != "gone"
            if status != before:
                emit(status, _unreadable(st))
            continue
        if before != "ok" and out:
            emit("back", "back" if before == "gone" else "readable again")

        now = st.holders[st.path][0]
        element, digest = now.element or "", L.body_hash(now.body)
        if last and element != last.element:
            emit("element", f"now {_ELEMENTS[element]}, was {_ELEMENTS[last.element]}")
        if last is None or (digest, element) != (last.hash, last.element):
            version = Event("version", st.commit, st.date, _show(st.path))
            version.hash, version.body, version.element = digest, now.body, element
            version.first, version.skipped = last is None, skipped
            if last:
                version.removed, version.added = word_changes(last.body, now.body)
                version.similarity = _jump(last.body, now.body)
            out.append(version)
            last = version
        skipped = 0

        differ = {
            p
            for p, o in st.holders.items()
            if p != st.path and o[0].element and L.body_hash(o[0].body) != digest
        }
        for p in sorted(differ - named):
            emit("other-text", f"{_show(p)} has other text under this id")
        named = differ
    if out and out[-1].kind == "gone":
        out[-1].kind = out[-1].detail = "removed"
    return out


def _locate(file: str) -> tuple[str, bytes]:
    """The repository that holds ``file`` (through symlinks) and its path there."""
    try:
        full = Path(file).resolve()
    except (OSError, RuntimeError, ValueError) as exc:  # a symlink loop, a bad name
        raise HistoryError(f"{file}: {exc}") from None
    if full.is_dir():
        raise HistoryError(f"{file}: is a directory")
    if not is_markdown(full.name):
        raise HistoryError(f"{file}: not a Markdown file")
    here = full.parent
    while not here.is_dir():
        here = here.parent
    quiet = dict(cwd=here, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        res = subprocess.run(["git", "rev-parse", "--show-toplevel"], **quiet)
    except FileNotFoundError:
        raise HistoryError("git is not installed") from None
    if res.returncode:
        raise HistoryError(f"{file}: not in a git repository")
    if subprocess.run(["git", "rev-parse", "--verify", "-q", "HEAD"], **quiet).returncode:
        raise HistoryError(f"{file}: its repository has no commits yet")
    top = os.fsdecode(res.stdout.rstrip(b"\n"))
    rel = os.path.relpath(full, os.path.realpath(top))
    return top, os.fsencode(rel.replace(os.sep, "/"))


def _on_disk(repo: str, path: bytes) -> str | None:
    """The file as it is now, or None. Read directly: asking git which files changed
    runs the filters a repository configures, and trusts index flags that hide edits."""
    top = os.path.realpath(os.fsencode(repo))
    full = os.path.join(top, path)
    # A symlink, at the end or on the way, is not the file git tracks here and may lead
    # out of the repository.
    if os.path.realpath(full) != os.path.normpath(full) or not os.path.isfile(full):
        return None
    try:
        with open(full, "rb") as f:
            return f.read().decode("utf-8", "replace")
    except OSError as exc:
        raise HistoryError(f"cannot read {_show(path)}: {exc.strerror}") from None


def _lf(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _names(raw: bytes) -> set[bytes]:
    return {p for p in raw.split(b"\0") if p and is_markdown(os.fsdecode(p))}


def history(file: str, mid: str, mode: str = "blank-line") -> History:
    """Every version of the element that ``mid`` names, oldest first, with the events
    between them. ``file`` says which repository, and which file to prefer when
    several hold the id. Raises :class:`HistoryError` when there is no answer."""
    mid = mid[len("stay:") :] if mid.startswith("stay:") else mid
    if not _ID.fullmatch(mid):
        raise HistoryError(f"{mid!r} is not a stay id")
    repo, asked = _locate(file)
    needle = f"stay:{mid}"

    # Files that ever held the id. `stay:abc` also finds `stay:abcdef`; the parser decides.
    globs = ("*.md", "*.markdown")
    hits = _log(repo, f"-S{needle}", "HEAD", "--", *globs)
    paths = {p for _, _, ch in hits for p in ch if is_markdown(os.fsdecode(p))}
    grep = "grep -lz --untracked --no-color --no-recurse-submodules -F -e".split()
    on_disk = _names(_git(repo, *grep, needle, "--", *globs, ok=(0, 1)))
    names = [os.fsdecode(p) for p in sorted(paths | on_disk | {asked})]

    commits = _log(repo, "HEAD", "--", *names, literal=True)
    if _on_disk(repo, asked) is None and not any(asked in ch for _, _, ch in commits):
        raise HistoryError(f"{file}: no such file, on disk or in history")
    tree: dict[bytes, str] = {}  # HEAD
    for _, _, changes in commits:
        tree.update(changes)
    tree = {p: sha for p, sha in tree.items() if sha}

    # Each text once: a committed one under its blob, one on disk under its path.
    texts: dict[object, str] = {}
    whole: dict[bytes, str] = {}  # each file as it is now
    shas = sorted({s for _, _, ch in commits for s in ch.values() if s})
    for sha, text in _blobs(repo, shas):
        if needle in text:
            texts[sha] = text
        whole.update({p: text for p, at in tree.items() if at == sha})
    edited = []
    for path in sorted(whole.keys() | on_disk | {asked}):
        text = _on_disk(repo, path)
        if path in whole and text is not None and _lf(text) == _lf(whole[path]):
            continue
        whole.pop(path, None)
        if text is not None:
            texts[path] = whole[path] = text
        edited.append(path)
    keys = list(texts)
    found = dict(zip(keys, _read_all([texts[k] for k in keys], mid, mode)))

    states: list[_State] = []
    held: dict[bytes, list[Occurrence]] = {}
    if edited:
        commits.append((UNCOMMITTED, "", {p: p for p in edited}))
    for commit, date, changes in commits:
        for path, key in changes.items():
            held.pop(path, None)
            if found.get(key):
                held[path] = found[key]
        states.append(_State(commit, date, dict(held)))
    _choose(states, asked)

    events = _events(states)
    if not events:
        raise HistoryError(f"no Markdown file in this repository has or had the id {mid}")
    newest = states[-1]
    if newest.status not in ("ok", "gone"):
        raise HistoryError(_why_unreadable(newest, mid, mode, whole))
    last = next((st.path for st in reversed(states) if st.path), b"")
    if not last:
        where = ", ".join(sorted({_show(p) for st in states for p in st.holders}))
        raise HistoryError(f"{mid} was only ever in several files at once ({where}): name one of them")
    others = {
        (_show(p), o.body): None
        for st in states
        for p, places in st.holders.items()
        for o in places
        if p != st.path and o.element
    }
    result = History(mid, _show(last), events, [], list(others), whole.get(last, ""))
    if _git(repo, "rev-parse", "--is-shallow-repository").strip() == b"true":
        lines = _git(repo, "log", "--first-parent", "--format=%h %cs", "HEAD").split(b"\n")
        oldest = [ln for ln in lines if ln][-1].decode("ascii")
        result.notes.append(
            f"shallow clone: its history starts at {oldest}, and nothing older can be seen"
        )
    return result


def _why_unreadable(st: _State, mid: str, mode: str, whole: dict[bytes, str]) -> str:
    """The id is there now, but names no single text."""
    if st.status == "several":
        where = ", ".join(sorted(map(_show, st.holders)))
        return f"{mid} is in several files now ({where}): name one of them"
    if st.status == "twice":
        hint = "`markstay repair` mints a fresh id for the copy"
        return f"{mid}: {_unreadable(st)}. {hint}"
    where = f"{_show(st.path)} line {st.holders[st.path][0].line}"
    hint = ""
    if mode != "commonmark":
        try:
            hit = _read_all([whole[st.path]], mid, "commonmark")[0]
        except ImportError:
            hint = "; --commonmark may, and needs: pip install 'markstay[commonmark]'"
        else:
            if len(hit) == 1 and hit[0].element:
                hint = "; --commonmark can"
    return f"{mid} at {where} is {_unreadable(st)}{hint}"


# --- choosing versions ----------------------------------------------------------------


def _squash(text: str) -> str:
    return " ".join(text.split())


def since(h: History, text: str) -> tuple[int, bool]:
    """Where ``text`` first appears: the version's place in ``h.events``, and whether
    that is certain. It is not when the id could not be read just before."""
    want = _squash(text)
    if not want:
        raise HistoryError("--since needs some text")
    for i, e in enumerate(h.events):
        if e.kind == "version" and want in _squash(e.body):
            return i, not e.skipped
    where = next((p for p, body in h.others if want in _squash(body)), None)
    if where:
        raise HistoryError(
            f"no version followed here has that text, but {where} had it under {h.id}"
        )
    if want in _squash(h.current):
        raise HistoryError(f"no version of {h.id} has that text; it is elsewhere in {h.path}")
    raise HistoryError(f"no version of {h.id} has that text")


def by_hash(h: History, digest: str, last: bool = False) -> int:
    """The place in ``h.events`` of the first (or last) version with this hash."""
    want = digest.lower()
    want = want[len("sha256:") :] if want.startswith("sha256:") else want
    if not re.fullmatch(r"[0-9a-f]{1,64}", want):
        raise HistoryError(f"{digest!r} is not a hash")
    hits = [
        i for i, e in enumerate(h.events) if e.kind == "version" and e.hash.startswith(want)
    ]
    if not hits:
        raise HistoryError(
            f"no version of {h.id} has the hash {digest}: it may have been edited again"
            " before the commit, squashed away, or be older than a shallow clone"
        )
    distinct = {h.events[i].hash for i in hits}
    if len(distinct) > 1:
        names = ", ".join(sorted(x[:HASH_LENGTH] for x in distinct))
        raise HistoryError(f"{digest} fits more than one version: {names}")
    return hits[-1 if last else 0]


# --- comparing two texts ----------------------------------------------------------------


def _words(text: str) -> list[str]:
    return [t for t in _tokens(text)[0] if t[0].isalnum()]


def _jump(a: str, b: str) -> float | None:
    """The similarity of two texts when it is under :data:`JUMP`, else None.

    A text that mostly grew or shrank is not a jump, however low it scores: when at
    least half the words of the shorter one are still there in order, a word diff
    reads well and the marker is plainly on the same text."""
    x, y = _words(a), _words(b)
    kept = sum(j - i for tag, i, j, _, _ in _opcodes(x, y) if tag == "equal")
    if 0 < min(len(x), len(y)) <= 2 * kept:
        return None
    pair = normalize(a), normalize(b)
    ratio = difflib.SequenceMatcher(None, *pair, autojunk=False).ratio()
    return ratio if ratio < JUMP else None


def _tokens(text: str) -> tuple[list[str], list[str]]:
    """The tokens of a text, and the whitespace before each. Nothing is lost for a text
    with no trailing ASCII whitespace, which a hashed body never has."""
    pairs = _TOKEN.findall(text)
    return [t for _, t in pairs], [s for s, _ in pairs]


def _opcodes(a: list[str], b: list[str]) -> list[tuple[str, int, int, int, int]]:
    """Edits between two token lists, as difflib gives them. Equal ends are set aside
    first: the matcher is quadratic in the words two long texts have in common."""
    n = min(len(a), len(b))
    head = next((i for i in range(n) if a[i] != b[i]), n)
    tail = next((i for i in range(n - head) if a[-1 - i] != b[-1 - i]), n - head)
    x, y = len(a) - tail, len(b) - tail
    middle = difflib.SequenceMatcher(None, a[head:x], b[head:y], autojunk=False)
    ops = [["equal", 0, head, 0, head]]
    ops += [[t, i + head, j + head, k + head, m + head] for t, i, j, k, m in middle.get_opcodes()]
    ops += [["equal", x, len(a), y, len(b)]]
    # "it{+. Done+}." says the same as "it. {+Done.+}", and the second reads better.
    for before, op, after in zip(ops, ops[1:], ops[2:]):
        tag, i, j, k, m = op
        words, first, last = (b, k, m) if tag == "insert" else (a, i, j)
        if (
            tag in ("insert", "delete")
            and before[0] == after[0] == "equal"
            and after[2] > after[1]
            and not words[first][0].isalnum()
            and words[first] == words[last]
        ):
            before[2], before[4] = before[2] + 1, before[4] + 1
            op[1:] = [i + 1, j + 1, k + 1, m + 1]
            after[1], after[3] = after[1] + 1, after[3] + 1
    return [tuple(op) for op in ops]


def word_changes(a: str, b: str) -> tuple[int, int]:
    """How many words an edit removed and added."""
    x, y = _tokens(a)[0], _tokens(b)[0]
    gone = new = 0
    for tag, i, j, k, m in _opcodes(x, y):
        if tag != "equal":
            gone += sum(t[0].isalnum() for t in x[i:j])
            new += sum(t[0].isalnum() for t in y[k:m])
    return gone, new


def _visible(space: str) -> str:
    named = {" ": "\\s", "\n": "\\n", "\t": "\\t"}
    return "".join(named.get(c, ascii(c)[1:-1]) for c in space)


def word_diff(a: str, b: str, context: int = 6) -> str:
    """``b`` with ``[-gone-]`` and ``{+new+}`` marked by word, and long unchanged runs
    shortened to ``...``. Whitespace that changed between two kept words is drawn as
    ``\\s``, ``\\n`` and ``\\t``."""
    (old, old_space), (new, new_space) = _tokens(a), _tokens(b)
    parts: list[tuple[bool, str]] = []  # (changed, text)

    def piece(words, spaces, i, j):
        """The space before a run of tokens, and the run."""
        rest = "".join(s + w for s, w in zip(spaces[i + 1 : j], words[i + 1 : j]))
        return spaces[i], words[i] + rest

    for tag, i, j, k, m in _opcodes(old, new):
        if tag == "equal":
            for x, y in zip(range(i, j), range(k, m)):
                if old_space[x] == new_space[y]:
                    parts.append((False, new_space[y] + new[y]))
                else:
                    was, now = _visible(old_space[x]), _visible(new_space[y])
                    parts.append((True, f"[-{was}-]" * bool(was) + f"{{+{now}+}}" * bool(now)))
                    parts.append((False, new[y]))
            continue
        lead, gone = piece(old, old_space, i, j) if j > i else ("", "")
        space, came = piece(new, new_space, k, m) if m > k else ("", "")
        # One space goes before the marks, where it reads best. Any other goes inside.
        before = lead if gone else space
        if before != " " or (gone and came and lead != space):
            gone, came, before = lead + gone, space + came, ""
        marks = f"[-{gone}-]" * bool(gone) + f"{{+{came}+}}" * bool(came)
        parts.append((True, before + marks))

    out, i = "", 0
    while i < len(parts):
        if parts[i][0]:
            out += parts[i][1]
            i += 1
            continue
        j = i
        while j < len(parts) and not parts[j][0]:
            j += 1
        run = [t for _, t in parts[i:j]]
        left = [] if i == 0 else run[:context]
        right = [] if j == len(parts) else run[-context:]
        if len(run) > len(left) + len(right) + context:
            run = [*left, " ...", *right]
        out += "".join(run)
        i = j
    return out.strip(" \n")


def compare(h: History, start: int, end: int) -> str:
    """The change from one version to a later one, ready to print."""
    a, b = h.events[start], h.events[end]
    steps = [e for e in h.events[start + 1 : end + 1] if e.kind == "version"]
    flag = ""
    if any(e.similarity is not None for e in steps):
        flag = "!! a step in between was a heavy rewrite, or the marker was on other text\n"
    if a.hash == b.hash and a.element == b.element:
        return flag + "No difference." + " It changed in between, see the list." * bool(steps)
    low = _jump(a.body, b.body)
    if low is not None:
        why = f"!! {low:.2f} similar: heavy rewrite, or the marker is on other text"
    elif a.element != b.element:
        why = f"!! {_ELEMENTS[a.element]} before, {_ELEMENTS[b.element]} after"
    else:
        return flag + word_diff(a.body, b.body)
    return "\n".join([why, "--- before", a.body, "+++ after", b.body])


# --- printing -----------------------------------------------------------------------------


def render_event(e: Event) -> str:
    commit = e.commit if e.commit == UNCOMMITTED else e.commit[:9]
    when = f"{commit:<11}  {e.date:<10}"
    if e.kind != "version":
        return f"{'':<{HASH_LENGTH}}  {when}  {e.detail}"
    if e.first:
        what = f"first version, {_ELEMENTS[e.element]} in {e.path}"
    elif e.removed or e.added:
        what = f"-{e.removed} +{e.added} words"
    else:
        what = "punctuation or whitespace"
    if e.skipped:
        what += f", across {e.skipped} commit{'s' * (e.skipped > 1)} not compared"
    if e.similarity is not None:
        what += f"  !! {e.similarity:.2f} similar: heavy rewrite, or the marker is on other text"
    return f"{e.hash[:HASH_LENGTH]}  {when}  {what}"


def report(h: History, *, since_text=None, from_hash=None, to_hash=None) -> str:
    """The whole answer: the list, then the diffs that were asked for."""
    versions = [i for i, e in enumerate(h.events) if e.kind == "version"]
    if not versions:
        raise HistoryError(f"{h.id} was never on anything this segmenter can address")
    begin, end, stop = 0, versions[-1], len(h.events)
    diffs: list[tuple[str, int, int]] = []
    notes = list(h.notes)
    if since_text is not None:
        start, sure = since(h, since_text)
        before = [i for i in versions if i < start]
        if sure:
            begin = start
            # A move or a change of element in the same commit belongs to this step.
            while begin and h.events[begin - 1].commit == h.events[start].commit:
                begin -= 1
        else:
            begin = before[-1] + 1 if before else 0
            notes.append(
                "the id could not be read just before that text was found, so the text may"
                " be older than the version shown with it"
            )
        if before:
            title = (
                "in the commit that added it" if sure else "edits up to here, the text may be older"
            )
            diffs.append((title, before[-1], start))
        elif sure:
            notes.append(
                "that text is in the first version with this id: it may be older than the id,"
                " and edits before that cannot be seen"
            )
        diffs.append(("since then", start, end))
        if _squash(since_text) not in _squash(h.events[end].body):
            notes.append("that text, as first written, is no longer there")
    elif from_hash is not None:
        begin = by_hash(h, from_hash)
        if to_hash is not None:
            end = by_hash(h, to_hash, last=True)
            stop = end + 1
        if begin > end:
            raise HistoryError(f"--from {from_hash} is newer than --to {to_hash}: swap them")
        diffs.append(("what changed", begin, end))

    out = [f"{h.path}  stay:{h.id}", *(f"note: {n}" for n in notes), ""]
    out += map(render_event, h.events[begin:stop])
    for title, i, j in diffs:
        a, b = h.events[i].hash[:HASH_LENGTH], h.events[j].hash[:HASH_LENGTH]
        out += ["", f"== {title} ({a} to {b})", compare(h, i, j)]
    return plain("\n".join(out))

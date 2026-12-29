"""markstay reference linter (parser-free core).

Checks that markstay markers in a Markdown document are well-formed and, given a
baseline version, that no ids were silently dropped, duplicated, or relocated by
an edit. This is the post-edit safety net the marker-survival eval showed is
mandatory: a regenerating agent that is not told about markstay strips nearly
every marker, so silent loss has to become a caught error rather than a quiet
break of every downstream reference.

Scope: the canonical HTML-comment marker

    <!-- stay:ID [hash=sha256:HEX] [k=v ...] -->

and the MDX profile

    {/* stay:ID [hash=sha256:HEX] [k=v ...] */}

(SPEC.md §3). Markers attach to the block immediately above them (after-block
placement, SPEC.md §5). A chunk that is *only* markers attaches to the previous
content block; a marker with no preceding block is an orphan.

Hash normalization is SPEC.md §8. ``normalize_body`` implements that rule, and
the linter always compares at the precision recorded in the marker, so it never
reports drift merely because a freshly computed hash is longer than a short
stored one.

What it does NOT do: detect block split/merge relocations where content only
partially moved. Exact-content marker swaps are caught (RELOCATED_ID), and so is
an id moved off its block when its old text survives on one free block directly
above it (SPEC.md §11, v1.11, `_moved_off`); partial relocation is the domain of
the attachment resolver (quote/selector recovery), not this deterministic linter.
"""

from __future__ import annotations

import bisect
import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace

from .quote import body_score_norm, normalize as _match_normalize

# --- marker grammar -------------------------------------------------------

# Compatibility regexes for callers that imported them before v1.6. Discovery,
# stripping, and rewriting use the strict host-first scanner below.
HTML_MARKER = re.compile(r"<!--\s*(?P<body>stay:.*?)\s*-->", re.DOTALL)
MDX_MARKER = re.compile(r"\{/\*\s*(?P<body>stay:.*?)\s*\*/\}", re.DOTALL)
COMBINED_MARKER = re.compile(
    r"<!--\s*(?P<html>stay:.*?)\s*-->|\{/\*\s*(?P<mdx>stay:.*?)\s*\*/\}", re.DOTALL
)

_MARKER_OPEN_RE = re.compile(r"<!--|\{/\*")
_MARKER_ID_RE = re.compile(r"[A-Za-z0-9_-]+")
_MARKER_KEY_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")
_MARKER_HASH_RE = re.compile(r"sha256:([0-9A-Fa-f]+)")

LEVELS = {"error": 0, "warn": 1, "info": 2}


# --- data model -----------------------------------------------------------


@dataclass(frozen=True)
class _MarkerAttributeSpan:
    """One scanner-approved attribute with offsets relative to ``Marker.raw``."""

    key: str
    value: str
    quoted: bool
    start: int
    end: int
    key_start: int
    value_start: int
    value_end: int


@dataclass
class Marker:
    id: str | None
    hash: str | None
    raw: str
    syntax: str  # 'html' | 'mdx'
    line: int
    malformed: bool = False
    subhash: str | None = None
    # §16 routes on exact parsed key presence, not on digest validity.
    has_subhash: bool = False
    # 0-based column of the opener in its LF-normalized line, which §3.5's
    # span mask reads. Positional, so off the marker projection and equality.
    column: int = field(default=0, repr=False, compare=False)
    # Private scanner-retained spans used by writer surgery. They deliberately
    # stay off the language-neutral marker projection.
    _id_span: tuple[int, int] | None = field(default=None, repr=False, compare=False)
    _attribute_spans: tuple[_MarkerAttributeSpan, ...] = field(
        default_factory=tuple, repr=False, compare=False
    )


@dataclass
class Block:
    content: str  # marker(s) removed, normalized for display only
    markers: list = field(default_factory=list)
    line: int = 0  # 1-based start line of the content
    index: int = -1  # content-block index; -1 means an orphan marker chunk
    children: list = field(default_factory=list)


@dataclass
class ChildBlock:
    """Experimental direct list-item or table-row child of a container block.

    ``content`` is the source slice with stay markers and the syntactic list
    prefix removed. ``ordinal`` is evidence only, never identity.
    """

    content: str
    markers: list = field(default_factory=list)
    line: int = 0
    index: int = -1
    ordinal: int = 0
    parent_index: int = -1
    marker_line: int = 0  # preferred source line for inline child stamping
    kind: str = "list"  # ``list`` (§5.5) or ``row`` (§5.6)


@dataclass
class Finding:
    level: str  # 'error' | 'warn' | 'info'
    code: str
    message: str
    id: str | None = None
    line: int | None = None

    def to_dict(self):
        return {k: v for k, v in self.__dict__.items() if v is not None}


# --- hashing (SPEC.md §8) -------------------------------------------------


def normalize_body(text: str) -> str:
    """Normalization for hashing (SPEC.md §8): LF endings, per-line trailing
    ASCII whitespace stripped, leading/trailing blank lines dropped. Markers are
    excluded upstream (they are stripped before a block's content is hashed).

    The trailing-whitespace set is ASCII (space, tab, form feed, vertical tab),
    not Python's Unicode ``str.rstrip()``, so a second implementation reproduces
    the hash exactly without an ICU table (SPEC.md §8)."""
    t = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [ln.rstrip(" \t\f\v") for ln in t.split("\n")]
    while lines and lines[0] == "":
        lines.pop(0)
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines)


def body_hash(text: str, length: int | None = None) -> str:
    h = hashlib.sha256(normalize_body(text).encode("utf-8")).hexdigest()
    return h[:length] if length else h


# --- parsing --------------------------------------------------------------


@dataclass
class _MarkerRecord:
    start: int
    end: int
    marker: Marker


def _normalize_lf_with_raw_boundaries(text: str) -> tuple[str, list[int]]:
    """Normalize line endings and map normalized boundaries to raw offsets."""
    normalized: list[str] = []
    raw_boundaries = [0]
    pos = 0
    while pos < len(text):
        if text[pos] == "\r":
            pos += 2 if pos + 1 < len(text) and text[pos + 1] == "\n" else 1
            normalized.append("\n")
        else:
            normalized.append(text[pos])
            pos += 1
        raw_boundaries.append(pos)
    return "".join(normalized), raw_boundaries


def _parse_marker_body(
    body: str, syntax: str
) -> tuple[str, int, int, list[_MarkerAttributeSpan]] | None:
    """Parse one complete normalized-LF §4 marker body."""
    if not body.startswith("stay:"):
        return None
    pos = len("stay:")
    id_match = _MARKER_ID_RE.match(body, pos)
    if id_match is None:
        return None
    marker_id = id_match.group(0)
    id_start = id_match.start()
    pos = id_match.end()
    id_end = pos
    if pos < len(body) and body[pos] not in " \t":
        return None

    attributes: list[_MarkerAttributeSpan] = []
    while pos < len(body):
        separator_start = pos
        while pos < len(body) and body[pos] in " \t":
            pos += 1
        if pos == len(body):
            break
        if pos == separator_start:
            return None
        key_match = _MARKER_KEY_RE.match(body, pos)
        if key_match is None:
            return None
        key = key_match.group(0)
        key_start = key_match.start()
        pos = key_match.end()
        if pos == len(body) or body[pos] != "=":
            return None
        pos += 1
        if pos == len(body):
            return None

        quoted = body[pos] == '"'
        if quoted:
            pos += 1
            value_start = pos
            value: list[str] = []
            while pos < len(body) and body[pos] != '"':
                char = body[pos]
                if char == "\\":
                    if pos + 1 == len(body) or body[pos + 1] not in '\\"':
                        return None
                    value.extend((char, body[pos + 1]))
                    pos += 2
                    continue
                codepoint = ord(char)
                if char != "\n" and not (0x20 <= codepoint <= 0x7E):
                    return None
                value.append(char)
                pos += 1
            if pos == len(body):
                return None
            value_end = pos
            pos += 1
            attribute_value = "".join(value)
        else:
            value_start = pos
            while pos < len(body) and body[pos] not in " \t":
                codepoint = ord(body[pos])
                if body[pos] == '"' or not (0x21 <= codepoint <= 0x7E):
                    return None
                pos += 1
            if pos == value_start:
                return None
            value_end = pos
            attribute_value = body[value_start:pos]
        attributes.append(
            _MarkerAttributeSpan(
                key=key,
                value=attribute_value,
                quoted=quoted,
                start=separator_start,
                end=pos,
                key_start=key_start,
                value_start=value_start,
                value_end=value_end,
            )
        )
    return marker_id, id_start, id_end, attributes


def _forward_finder(text: str, needle: str) -> Callable[[int], int]:
    """``text.find(needle, query)``, reusing the last answer while it still holds.

    Every marker searches forward for each host closer, and a closer that is far
    away or absent would otherwise be rescanned to the end of the text per marker.
    """
    searched_from = len(text) + 1
    at = -1

    def find(query: int) -> int:
        nonlocal searched_from, at
        if query < searched_from or query > at >= 0:
            searched_from = query
            at = text.find(needle, query)
        return at

    return find


def _marker_body_validator(text: str) -> Callable[[int, int], bool]:
    """Memoize §4 suffix validity for candidates sharing a host closer.

    The nine states distinguish id, separator, key, value start, bare value,
    quoted value, escape and post-quote positions (plus the initial id start).
    A state/position is visited at most once per closer. Each host's closer
    advances through disjoint intervals, giving O(len(text)) validation work.
    Attribute extraction and raw copies happen only for emitted records, whose
    total size can itself be quadratic for valid nested markers.
    """
    cached_end = -1
    cache: dict[int, bool] = {}

    def validate(start: int, end: int) -> bool:
        nonlocal cached_end
        if end != cached_end:
            cache.clear()
            cached_end = end
        pos, state = start, 0
        path: list[int] = []
        while pos < end:
            slot = pos * 9 + state
            known = cache.get(slot)
            if known is not None:
                valid = known
                break
            path.append(slot)
            char = text[pos]
            alpha = "A" <= char <= "Z" or "a" <= char <= "z"
            id_char = alpha or "0" <= char <= "9" or char in "_-"
            wsp = char in " \t"
            printable = "!" <= char <= "~" and char != '"'
            if state == 0:  # first id character
                state = 1 if id_char else -1
            elif state == 1:  # id
                state = 1 if id_char else 2 if wsp else -1
            elif state == 2:  # attribute separator (or trailing WSP)
                state = 2 if wsp else 3 if alpha else -1
            elif state == 3:  # key
                state = 3 if id_char else 4 if char == "=" else -1
            elif state == 4:  # first value character
                state = 6 if char == '"' else 5 if printable else -1
            elif state == 5:  # bare value
                state = 2 if wsp else 5 if printable else -1
            elif state == 6:  # quoted value, where LF is legal
                if char == '"':
                    state = 8
                elif char == "\\":
                    state = 7
                else:
                    state = 6 if char == "\n" or " " <= char <= "~" else -1
            elif state == 7:  # quoted escape
                state = 6 if char in '\\"' else -1
            else:  # a closing quote must be followed by WSP or the host close
                state = 2 if wsp else -1
            if state < 0:
                valid = False
                break
            pos += 1
        else:
            valid = state in (1, 2, 5, 8)
        for slot in path:
            cache[slot] = valid
        return valid

    return validate


def _malformed_key_first(body: str, start: int = 0, end: int | None = None) -> bool:
    """Check the required diagnostic without copying an overlapping body."""
    if end is None:
        end = len(body)
    if not body.startswith("stay:", start, end):
        return False
    key = _MARKER_KEY_RE.match(body, start + len("stay:"), end)
    return key is not None and key.end() < end and body[key.end()] == "="


def _scan_marker_records(text: str, line_offset: int = 0) -> list[_MarkerRecord]:
    """Discover complete §4 markers using each host comment's first closer.

    Every opener is considered independently, so a rejected opener cannot swallow
    a later valid marker. Recognition uses normalized LF; offsets and ``raw`` map
    back to the caller's exact source serialization.
    """
    normalized, raw_boundaries = _normalize_lf_with_raw_boundaries(text)
    records: list[_MarkerRecord] = []
    # Openers arrive in source order, so the line count advances with them.
    newlines = 0
    counted_to = 0
    find_close = {
        closer: _forward_finder(normalized, closer) for closer in ("-->", "--!>", "*/")
    }
    validate_body = {
        syntax: _marker_body_validator(normalized) for syntax in ("html", "mdx")
    }
    for opener in _MARKER_OPEN_RE.finditer(normalized):
        syntax = "html" if opener.group(0) == "<!--" else "mdx"
        pos = opener.end()
        while pos < len(normalized) and normalized[pos] in " \t":
            pos += 1
        if not normalized.startswith("stay:", pos):
            continue

        body_start = pos
        search_start = pos + len("stay:")
        if syntax == "html":
            closers = [
                (at, closer)
                for closer in ("-->", "--!>")
                if (at := find_close[closer](search_start)) >= 0
            ]
            if not closers:
                continue
            close_start, closer = min(closers, key=lambda item: item[0])
            host_valid = closer == "-->"
            normalized_end = close_start + len(closer)
        else:
            close_start = find_close["*/"](search_start)
            if close_start < 0:
                continue
            host_valid = normalized.startswith("}", close_start + 2)
            normalized_end = close_start + (3 if host_valid else 2)

        body_valid = host_valid and validate_body[syntax](search_start, close_start)
        # Check the one mandatory diagnostic without copying a rejected suffix.
        malformed = not body_valid and _malformed_key_first(
            normalized, body_start, close_start
        )
        if not body_valid and not malformed:
            continue
        parsed = (
            _parse_marker_body(normalized[body_start:close_start], syntax)
            if body_valid else None
        )
        if parsed is None and not malformed:
            continue

        attributes = parsed[3] if parsed is not None else []
        block_hash = None
        child_hash = None
        for attribute in attributes:
            digest = (
                None if attribute.quoted else _MARKER_HASH_RE.fullmatch(attribute.value)
            )
            if attribute.key == "hash" and digest is not None and block_hash is None:
                block_hash = digest.group(1).lower()
            if attribute.key == "subhash" and digest is not None and child_hash is None:
                child_hash = digest.group(1).lower()

        newlines += normalized.count("\n", counted_to, opener.start())
        counted_to = opener.start()
        raw_start = raw_boundaries[opener.start()]
        raw_end = raw_boundaries[normalized_end]

        def raw_relative(body_offset: int) -> int:
            return raw_boundaries[body_start + body_offset] - raw_start

        raw_attributes = tuple(
            replace(
                attribute,
                start=raw_relative(attribute.start),
                end=raw_relative(attribute.end),
                key_start=raw_relative(attribute.key_start),
                value_start=raw_relative(attribute.value_start),
                value_end=raw_relative(attribute.value_end),
            )
            for attribute in attributes
        )
        records.append(
            _MarkerRecord(
                raw_start,
                raw_end,
                Marker(
                    id=parsed[0] if parsed is not None else None,
                    hash=block_hash,
                    subhash=child_hash,
                    has_subhash=any(
                        attribute.key == "subhash" for attribute in attributes
                    ),
                    raw=text[raw_start:raw_end],
                    syntax=syntax,
                    line=line_offset + (newlines + 1),
                    column=opener.start()
                    - (normalized.rfind("\n", 0, opener.start()) + 1),
                    malformed=malformed,
                    _id_span=(
                        (
                            raw_relative(parsed[1]),
                            raw_relative(parsed[2]),
                        )
                        if parsed is not None
                        else None
                    ),
                    _attribute_spans=raw_attributes,
                ),
            )
        )
    records.sort(key=lambda record: (record.start, record.end))
    return records


def find_markers(text: str, line_offset: int = 0) -> list[Marker]:
    """All markstay markers in ``text``, ordered by position. ``line_offset`` is
    the 0-based line index where ``text`` begins in the full document.

    A raw grammar-level primitive, and deliberately code-blind: it answers "is
    this a well-formed marker" for a string with no document around it, which is
    what the conformance corpus needs. SPEC.md §3.3 (a marker inside a fenced
    code block is content) is a *document*-level rule and cannot be applied here,
    because this function is handed chunks and a chunk that begins inside a fence
    carries no opener. Callers that segment a whole document filter the result
    against :func:`code_lines`."""
    return [record.marker for record in _scan_marker_records(text, line_offset)]


def strip_markers(text: str) -> str:
    """Remove every marker-shaped string. A raw grammar-level primitive: it is
    code-blind, so a caller that must honour SPEC.md §3.3 passes a document-level
    mask to :func:`strip_markers_outside_code` instead."""
    records = [
        record for record in _scan_marker_records(text) if not record.marker.malformed
    ]
    return _strip_record_ranges(text, records)


def _merged_record_ranges(
    records: list[_MarkerRecord], start: int = 0, end: int | None = None
) -> list[tuple[int, int]]:
    """Merged record ranges, optionally clipped to one source slice."""
    limit = (
        max((record.end for record in records), default=start) if end is None else end
    )
    spans: list[tuple[int, int]] = []
    for record in records:
        left = max(start, record.start)
        right = min(limit, record.end)
        if left >= right:
            continue
        if spans and left < spans[-1][1]:
            spans[-1] = (spans[-1][0], max(spans[-1][1], right))
        else:
            spans.append((left, right))
    return spans


def _strip_record_ranges(
    text: str,
    records: list[_MarkerRecord],
    *,
    source_start: int = 0,
) -> str:
    """Remove record spans from a source slice without reparsing that slice."""
    source_end = source_start + len(text)
    spans = _merged_record_ranges(records, source_start, source_end)
    if not spans:
        return text
    out: list[str] = []
    previous = source_start
    for start, end in spans:
        out.append(text[previous - source_start : start - source_start])
        previous = end
    out.append(text[previous - source_start :])
    return "".join(out)


class _MarkerRangeIndex:
    """Merge once, then strip only the ranges intersecting each source slice."""

    def __init__(self, records: list[_MarkerRecord]) -> None:
        self.ranges = _merged_record_ranges(records)
        self.ends = [end for _, end in self.ranges]

    def strip(self, text: str, *, source_start: int = 0) -> str:
        limit = source_start + len(text)
        index = bisect.bisect_right(self.ends, source_start)
        out: list[str] = []
        previous = source_start
        while index < len(self.ranges):
            start, end = self.ranges[index]
            if start >= limit:
                break
            start, end = max(start, source_start), min(end, limit)
            out.append(text[previous - source_start : start - source_start])
            previous = end
            index += 1
        if not out:
            return text
        out.append(text[previous - source_start :])
        return "".join(out)


# --- a leading byte-order mark (SPEC.md §5.7, v1.13) -----------------------

_BYTE_ORDER_MARK = "\ufeff"


def _split_byte_order_mark(text: str) -> tuple[str, str]:
    """``(mark, rest)``: the one U+FEFF that opens a document, or ``""``, and the
    document without it (SPEC.md §5.7).

    Called once per document, by the function that was handed it: the public ones, and
    :func:`_adoption_view`, which takes a document too.
    Everything below takes ``rest`` and reads a U+FEFF at its start as the ordinary
    text it then is, so a document opening with two marks loses one. Nothing below may
    call back up to a function that splits, which would set the second mark aside."""
    if text.startswith(_BYTE_ORDER_MARK):
        return text[:1], text[1:]
    return "", text


# --- fenced code blocks (SPEC.md §3.3, v1.5) ------------------------------

# An opening fence may carry an info string; a *closing* fence may not, and a
# backtick fence's info string may not contain a backtick (CommonMark 4.5).
_FENCE_OPEN_RE = re.compile(r"^ {0,3}(?P<run>`{3,}|~{3,})(?P<info>.*)$")
_FENCE_CLOSE_RE = re.compile(r"^ {0,3}(?P<run>`{3,}|~{3,})[ \t]*$")


def fence_state(text: str) -> tuple[set[int], set[int]]:
    """Fence geometry for one document (SPEC.md §3.3, v1.5): the 1-based line
    numbers that lie inside a fenced code block, and the 1-based line numbers a
    fence is still open *after*.

    The second set is what the write path needs and it is not derivable from the
    first: a marker appended after line L lands on a new line inside the fence
    exactly when a fence is open at the end of L, and an unclosed fence runs to
    the end of the document, where there is no later line to test.

    Recognition is line-based and deliberately narrow, so both segmenters (§5)
    and every tool agree on it without a block parser:

    * the scan runs on LF-split lines, so a CRLF document and its LF twin give
      the same answer (§8);
    * an opening fence has at most three leading **spaces** and then three or
      more backticks or tildes. A tab is not one of the three: CommonMark
      expands it to the next four-column stop, which needs a column model this
      rule deliberately does not have. A backtick fence's info string may not
      contain a backtick;
    * it closes at the first later line with at most three leading spaces that
      is a run of the **same** character, **at least as long** as the opener,
      followed by nothing but spaces and tabs. A longer opener is what lets a
      fence contain a shorter one, and the whitespace set is named rather than
      left to "whitespace" because three implementations picking three sets is
      the way this rule fails quietly;
    * an unclosed fence runs to the end of the document.

    The fence lines themselves are inside the block, deliberately rather than as
    an edge case: a marker-shaped string can sit in an opening fence's info
    string, where before §3.3 it was read as a marker and bound to whatever block
    preceded it.

    ``text`` is a document: a leading byte-order mark is set aside first (SPEC.md
    §5.7), so it does not hide a fence on line 1. A caller passing a slice whose
    own first character is U+FEFF has it set aside too, though inside the document
    it was text."""
    return _fence_state(_split_byte_order_mark(text)[1])


def _fence_state(text: str) -> tuple[set[int], set[int]]:
    """:func:`fence_state` for text whose byte-order mark is already set aside."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    inside: set[int] = set()
    open_after: set[int] = set()
    fence: str | None = None
    for num, line in enumerate(lines, 1):
        if fence is None:
            opener = _FENCE_OPEN_RE.match(line)
            if opener is None or (
                opener.group("run")[0] == "`" and "`" in opener.group("info")
            ):
                continue
            fence = opener.group("run")
            inside.add(num)
            open_after.add(num)
            continue
        inside.add(num)
        closer = _FENCE_CLOSE_RE.match(line)
        if (
            closer
            and closer.group("run")[0] == fence[0]
            and len(closer.group("run")) >= len(fence)
        ):
            fence = None
        else:
            open_after.add(num)
    return inside, open_after


# --- closed inline code spans (SPEC.md §3.5, v1.12) -------------------------

_BACKTICK_RUN_RE = re.compile(r"`+")
_RAW_HTML_ATTRIBUTE = "{=html}"
# What a link destination, title or reference label must not hold for §3.5 to pass
# over it: anything that can open a title, nest, escape or reach a span or a tag.
_LINK_UNSAFE = frozenset("`<{([\\\"'")
# A container prefix in front of a line's content: a blockquote `>` or a list
# marker. Stripped repeatedly, so `> - <div>` reads as starting with `<`.
_SPAN_CONTAINER_RE = re.compile(r"[ \t]*(?:>[ \t]?|[-+*][ \t]+|[0-9]{1,9}[.)][ \t]+)")
# CommonMark's HTML block types 1 to 5, the ones that run on across blank lines,
# each with its end condition. Any other line whose content starts with `<` is
# treated as types 6 and 7 are, running to the next blank line.
_SPAN_HTML_BLOCKS = (
    (
        # Any of the four names not continued by a tag-name character: CommonMark
        # wants a space, tab, `>` or line end there, and markdown-it-py accepts any
        # Unicode whitespace, so recognising more than either is the safe side.
        # markdown-it-py also folds case by Unicode, under which U+017F matches `s`
        # and U+0130 and U+0131 match `i`; those are spelled out, so every
        # implementation matches the same strings without a Unicode case table.
        re.compile(
            "<(?:[s\u017f]cr[i\u0130\u0131]pt|pre|[s\u017f]tyle|textarea)(?![A-Za-z0-9-])",
            re.IGNORECASE | re.ASCII,
        ),
        re.compile(r"</(?:script|pre|style|textarea)>", re.IGNORECASE | re.ASCII),
    ),
    (re.compile(r"<!--"), re.compile(r"-->")),
    (re.compile(r"<\?"), re.compile(r"\?>")),
    (re.compile(r"<![A-Za-z]"), re.compile(r">")),
    (re.compile(r"<!\[CDATA\["), re.compile(r"\]\]>")),
)


class CodeMask(set):
    """The code mask for one document. As a set it holds the 1-based line numbers
    inside a fenced code block (SPEC.md §3.3), which is the question every
    ``line in code`` test asks, so those seams are unchanged. ``spans`` adds the
    closed inline code spans §3.5 makes content: 1-based line number to the
    ``[start, end)`` columns of each span's content, in LF-normalized text. Only
    the marker test reads it.

    Truthiness counts both halves, because ``if not code`` is how callers skip
    the mask, and a document with no fence can still have a span to honour."""

    def __init__(self, lines=(), spans: dict[int, list[tuple[int, int]]] | None = None):
        super().__init__(lines)
        self.spans: dict[int, list[tuple[int, int]]] = spans or {}

    def __bool__(self) -> bool:
        return len(self) > 0 or bool(self.spans)

    def __eq__(self, other: object) -> bool:
        # Two masks are equal only if their spans are, so a test comparing two
        # masks sees a span regression too. Against a plain set, as the fence
        # tests compare, only the fence half can be compared.
        if isinstance(other, CodeMask):
            return set.__eq__(self, other) and self.spans == other.spans
        return set.__eq__(self, other)

    def __ne__(self, other: object) -> bool:
        equal = self.__eq__(other)
        return equal if equal is NotImplemented else not equal

    __hash__ = None  # type: ignore[assignment]  # mutable, as a set is


def _inline_code_spans(text: str, fence: set[int]) -> dict[int, list[tuple[int, int]]]:
    """The closed inline code spans whose content SPEC.md §3.5 makes content.

    A left-to-right scan of each line, over stretches of lines that are neither
    blank nor inside a §3.3 fence, since a code span crosses neither. A backtick
    run opens a span that the next run of the same length on the same line
    closes, and the scan resumes after the closer. Wherever the scan meets
    something CommonMark could read before a backtick, it stops for the rest of
    the stretch, and the spans it already closed stand:

    * a run with no closer on its line, which CommonMark may close from a later
      line, re-pairing everything after it;
    * a ``<`` outside a span and outside a marker-shaped string, which can open
      an HTML tag or an autolink, and those outrank a code span by opening first
      (CommonMark 6.1), across lines for a tag;
    * a ``{`` there, which opens an MDX expression, an MDX comment included, whose
      backticks are no delimiters to an MDX parser;
    * a ``]`` there followed by ``(``, ``[`` or ``:``, where a link or image
      destination, a title, a reference label or a link reference definition
      consumes raw text, backticks included, before any span is looked for,
      unless the part up to the first ``)`` or ``]`` closes before the next run
      and holds none of ``_LINK_UNSAFE``, so an ordinary link is passed over;
    * a ``[`` there with no ``]`` after it before the next run, a link label
      still open, which markdown-it-py scans ahead in a way that can leave a span
      unclosed where CommonMark closes it;
    * a backtick run inside a marker-shaped string, as an opener, a closer or
      anything between them, which is a delimiter or not depending on whether a
      renderer accepts that string as a comment, and on which renderer;
    * a backtick run directly behind a backslash, which CommonMark escapes;
    * a line whose content, after any `>` or list-marker prefix, starts with
      ``<``: an HTML block, which has no inline content at all. Types 1 to 5 run
      to their end condition, across blank lines, and the rest to a blank line.
      The scan resumes only after a blank line, even past an end condition,
      because a block inside a list item ends with the item, and the line holding
      the end condition is then paragraph text that runs on into the next. For
      the same reason every type 1 to 5 opener met while a block is open is
      tracked as well: the container may have ended and a new block begun.

    A span whose content holds a ``|`` stops the scan as well, because GFM splits
    a table row's cells before any inline scan, so neither it nor any pairing
    after it is one a renderer makes. A span followed by ``{=html}`` is left
    live, since pandoc's raw-inline syntax declares its content HTML. That is the shape pandoc's native writer gives a trailing
    marker, kept visible as a marker rather than lost.

    Every rule here can only leave a marker live, never mask one CommonMark
    reads as a comment. A conforming writer puts a marker last on its line, so
    no closer follows it there."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    if "`" not in normalized:
        return {}
    records = _scan_marker_records(normalized)
    shaped = _merged_record_ranges(records)
    shaped_starts = [start for start, _ in shaped]
    # What `opens_before` may pass over unread: an HTML-form string whose body
    # holds nothing that could open a construct if a renderer declined it as a
    # comment. An MDX-form string is ordinary text to CommonMark, so a `<` or
    # `[` in its quoted value is live there; it is read like any other text, and
    # its own `{` stops the scan.
    skippable = _merged_record_ranges(
        [
            record
            for record in records
            if record.marker.syntax == "html"
            and not any(c in "<[]{" for c in normalized[record.start + 4 : record.end - 3])
            and "--" not in normalized[record.start + 4 : record.end - 3]
        ]
    )
    skippable_starts = [start for start, _ in skippable]

    def shaped_at(at: int) -> tuple[int, int] | None:
        index = bisect.bisect_right(shaped_starts, at) - 1
        if index >= 0 and at < shaped[index][1]:
            return shaped[index]
        return None

    def skippable_at(at: int) -> tuple[int, int] | None:
        index = bisect.bisect_right(skippable_starts, at) - 1
        if index >= 0 and at < skippable[index][1]:
            return skippable[index]
        return None

    def opens_before(line: str, start: int, left: int, right: int) -> bool:
        """Whether line[left:right] holds, outside every marker-shaped string, a
        character that can start a construct CommonMark or MDX reads before a
        backtick: `<` (a tag or an autolink), `{` (an MDX expression), or a `]`
        followed by `(`, `[` or `:` (a link or image destination, a reference
        label, a link reference definition)."""
        at = left
        while at < right:
            found = skippable_at(start + at)
            if found is not None:
                at = found[1] - start
                continue
            char = line[at]
            if char == "]" and line[at + 1 : at + 2] in ("(", "["):
                # A destination or label holding none of these characters, closed
                # before the next run, consumes nothing a span could need, so an
                # ordinary link is passed over rather than stopping the scan.
                close = line.find(")" if line[at + 1] == "(" else "]", at + 2, right)
                if close >= 0 and not any(c in _LINK_UNSAFE for c in line[at + 2 : close]):
                    # Past a destination's `)`, but back ON a label's closing `]`,
                    # which may itself open a destination: `[a][b](`)`.
                    at = close + 1 if line[at + 1] == "(" else close
                    continue
            if char in "<{" or (char == "]" and line[at + 1 : at + 2] in ("(", "[", ":")):
                return True
            if char == "[":
                # A link label left open past the next run. markdown-it-py scans
                # such a label ahead and can leave a span unclosed that
                # CommonMark closes, so a comment after it stays live there. A
                # label counts as closed only by a `]` with no `[` or backslash
                # before it, since a nested or escaped bracket closes nothing.
                close = line.find("]", at + 1, right)
                if close < 0 or any(c in "[\\" for c in line[at + 1 : close]):
                    return True
            at += 1
        return False

    spans: dict[int, list[tuple[int, int]]] = {}
    scanning = True
    html_open = False  # inside what may be an HTML block
    pending: list[re.Pattern] = []  # end conditions of types 1 to 5 still unmet
    offset = 0
    for number, line in enumerate(normalized.split("\n"), 1):
        start = offset
        offset += len(line) + 1
        blank = line.strip(" \t") == ""
        content = line
        while (prefix := _SPAN_CONTAINER_RE.match(content)) and prefix.end() > 0:
            content = content[prefix.end():]
        content = content.lstrip(" \t")
        opener = (
            next((close for open_, close in _SPAN_HTML_BLOCKS if open_.match(content)), None)
            if content.startswith("<")
            else None
        )
        if html_open:
            # A container can end under an open block and a new block start
            # after it, so every opener met here is tracked too. The scan
            # resumes only once every end condition seen has been met and a
            # blank line follows.
            if opener is not None and not opener.search(line):
                pending.append(opener)
            pending = [end for end in pending if not end.search(line)]
            if blank and not pending:
                html_open = False
                scanning = True
            continue
        if number in fence or blank:
            scanning = True
            continue
        if content.startswith("<"):
            html_open = True
            pending = [opener] if opener is not None and not opener.search(line) else []
            continue
        if not scanning:
            continue
        runs = [(m.start(), m.end()) for m in _BACKTICK_RUN_RE.finditer(line)]
        found: list[tuple[int, int]] = []
        pos = 0
        i = 0
        while i < len(runs):
            left, right = runs[i]
            if (
                opens_before(line, start, pos, left)
                or shaped_at(start + left) is not None
                or (left > 0 and line[left - 1] == "\\")
            ):
                scanning = False
                break
            width = right - left
            j = i + 1
            while j < len(runs) and runs[j][1] - runs[j][0] != width:
                j += 1
            if j == len(runs) or any(
                shaped_at(start + runs[k][0]) is not None for k in range(i + 1, j + 1)
            ):
                # No closer on this line, or a run up to and including the closer
                # sits inside a marker-shaped string. CommonMark pairs the latter,
                # but markdown-it-py does not always: scanning a link label it
                # skips the comment and will not close a span inside it later.
                scanning = False
                break
            close_left, close_right = runs[j]
            if "|" in line[right:close_left]:
                # GFM splits a table row's cells before any inline scan, so a pair
                # of runs in different cells is no span, and pairing the runs
                # after it would follow a split this scan cannot see.
                scanning = False
                break
            if not line.startswith(_RAW_HTML_ATTRIBUTE, close_right):
                found.append((right, close_left))
            pos = close_right
            i = j + 1
        else:
            if opens_before(line, start, pos, len(line)):
                scanning = False
        if found:
            spans[number] = found
    return spans


def code_lines(text: str) -> "CodeMask":
    """The 1-based line numbers inside a fenced code block (SPEC.md §3.3), as a
    :class:`CodeMask` that also carries the closed inline code spans of §3.5.
    Text in either is content: a marker-shaped string there identifies no block,
    is hashed with the body (§8), and does not make its block stamped.

    ``text`` is a document: a leading byte-order mark is set aside first (SPEC.md
    §5.7). Columns still index ``text`` as it was passed, so on line 1 they count
    the mark, as :func:`find_markers` over the same text does."""
    mark, text = _split_byte_order_mark(text)
    code = _code_lines(text)
    if mark and 1 in code.spans:
        code.spans[1] = [(start + 1, end + 1) for start, end in code.spans[1]]
    return code


def _code_lines(text: str) -> "CodeMask":
    """:func:`code_lines` for text whose byte-order mark is already set aside."""
    fence = _fence_state(text)[0]
    return CodeMask(fence, _inline_code_spans(text, fence))


def marker_outside_code(marker: Marker, code: set[int] | None) -> bool:
    """Whether SPEC.md §3.3's fenced-code mask leaves ``marker`` active.

    §3.3 judges a marker by the line it *opens* on, which is the only line a
    reader can see it start on; the grammar is DOTALL, so one marker can span
    lines and close inside a fence it opened outside. Every path that separates
    active markers from marker-shaped content asks here, so the reading is one
    decision rather than a copy of the same expression at each seam."""
    if not code:
        return True
    if marker.line in code:
        return False
    spans = getattr(code, "spans", None)
    return not spans or not any(
        start <= marker.column < end for start, end in spans.get(marker.line, ())
    )


def strip_markers_outside_code(text: str, code: set[int], line_offset: int = 0) -> str:
    """Remove markers from ``text``, leaving marker-shaped strings inside a fenced
    code block in place (SPEC.md §3.3: they are content, and §8 hashes them with
    the body). ``line_offset`` is the 0-based line index at which ``text`` begins
    in the document ``code`` was computed over.

    A marker is judged by the line it *opens* on, which is the only line a reader
    can see it start on; the grammar is DOTALL, so one can span lines."""
    records = [
        record
        for record in _scan_marker_records(text, line_offset)
        if not record.marker.malformed and marker_outside_code(record.marker, code)
    ]
    return _strip_record_ranges(text, records)


def rewrite_markers(text: str, transform, code: set[int] | None = None) -> str:
    """Rewrite markers in place, in document order, without disturbing
    surrounding text. ``transform(marker)`` receives a :class:`Marker` whose
    ``line`` is its 1-based document line, and returns a replacement string, or
    ``None`` to leave the marker unchanged. The write helpers (restamp,
    repair_duplicates) build on this so marker edits reuse the one canonical
    grammar instead of re-deriving it.

    ``code`` is the SPEC.md §3.3 mask for ``text`` (1-based line numbers inside a
    fenced code block). Matches opening on one of those lines are left byte-for-
    byte alone: they are an example, not a marker, and rewriting one is how a
    restamp overwrites a document's illustrative ``hash=`` values."""

    # Malformed diagnostic candidates and marker-shaped text opening in fenced
    # code are not active records. Filter them before overlap detection so they
    # cannot suppress an independently recognized valid marker (§4).
    records = [
        record
        for record in _scan_marker_records(text)
        if not record.marker.malformed and marker_outside_code(record.marker, code)
    ]
    overlapping = {
        index
        for index, record in enumerate(records)
        if any(
            other_index != index
            and record.start < other.end
            and other.start < record.end
            for other_index, other in enumerate(records)
        )
    }

    out: list[str] = []
    previous = 0
    for index, record in enumerate(records):
        # Independently recognized overlapping markers cannot both be rewritten
        # in one source slice. Leaving both raw is the only non-destructive result.
        if index in overlapping or record.start < previous:
            continue
        out.append(text[previous : record.start])
        marker = record.marker
        replacement = transform(marker)
        out.append(marker.raw if replacement is None else replacement)
        previous = record.end
    out.append(text[previous:])
    return "".join(out)


_FRONTMATTER_OPEN_RE = re.compile(r"^---[ \t]*$")
_FRONTMATTER_CLOSE_RE = re.compile(r"^(?:---|\.\.\.)[ \t]*$")
# One payload line that could only be YAML, never Markdown prose: a mapping key or
# a list item. Used to tell real frontmatter from a leading thematic break that
# happens to be followed by another one. A YAML comment (`# ...`) is deliberately
# NOT accepted: it is byte-identical to an ATX heading, so accepting it lets
# `---` / `# Heading` / `---` be read as frontmatter and silently destroys the
# heading. Comment-only frontmatter therefore is not skipped, which is the safe
# direction to be wrong in.
#
# `[^\x00-\x20\x7f]` is "not an ASCII control character and not a space", written
# out rather than as `\S`. Whitespace is ASCII-pinned here exactly as it is for
# hashing (§8) and matching (§9), because Python, ECMAScript and Rust each define
# Unicode whitespace differently: U+001C is whitespace to Python only, U+0085 to
# Python and Rust only, U+00A0 to Python and ECMAScript only, U+FEFF to ECMAScript
# only. A `\S` here therefore makes four conforming implementations skip different
# spans, which for a rule that DELETES a span from the document is the one kind of
# divergence that loses data.
_YAMLISH_LINE_RE = re.compile(
    r"^[ \t]*(?:-[ \t]+[^\x00-\x20\x7f]|[^\x00-\x20\x7f:#][^:]*:(?:[ \t]|$))"
)


def _blank_frontmatter(text: str) -> str:
    """Blank a leading YAML frontmatter block so neither segmenter sees it as
    content (SPEC.md §5).

    Frontmatter is document metadata, not a block: it carries no prose to identify,
    and hashing it makes a metadata edit (``status: draft`` -> ``status: done``)
    drift a content hash. It also has to be removed *before* segmentation rather
    than filtered after, because the two segmenters disagree about what it is: the
    baseline reads the whole fenced span as one block, while CommonMark reads the
    opening ``---`` as a thematic break and the closing one as a setext underline,
    turning the metadata into an H2. Leaving it in puts a document that is inside
    §5.4's agreement subset outside the set the two segmenters actually agree on.

    Recognition is deliberately conservative, because ``---`` is also a thematic
    break and a setext underline, so a loose rule silently eats real content. All
    four must hold:

    1. line 1 is exactly ``---``;
    2. a later line is exactly ``---`` or ``...`` (the closing fence). Without one
       the opener is an ordinary thematic break;
    3. the payload between the fences is non-empty and contains **no blank line**.
       This is what stops ``---`` / blank / ``Intro.`` / blank / ``---`` (two
       thematic breaks around a paragraph) from being read as frontmatter that
       swallows the paragraph;
    4. at least one payload line is unambiguously YAML (a ``key:`` or a ``- item``).
       This is what stops ``---`` / ``Title`` / ``---`` (a thematic break followed
       by a setext heading) from being read as frontmatter. A YAML comment does not
       count, because ``# x`` is also an ATX heading and accepting it would swallow
       ``---`` / ``# Heading`` / ``---``.

    Conditions 3 and 4 confine the ambiguity rather than removing it. Any blank-free
    payload that reads as YAML is *also* ordinary Markdown: `---` / `- Keep this` /
    `---` is a list between two thematic breaks, `---` / `title: v` / `---` is a
    setext heading under one. Both satisfy all four conditions and their content *is*
    excluded. Frontmatter wins, the same call every mainstream site generator makes.
    A document that fails any of the four conditions falls through to ordinary
    Markdown. For a reader the worst case is that frontmatter is not skipped (a
    hash-drift warning) rather than content being silently discarded. For a writer
    it is worse, and one shape is refused rather than written: a span that fails
    condition 3 only for a blank line while condition 4 holds is still YAML to every
    tool that reads frontmatter, and a marker stamped into it breaks that YAML. See
    :func:`frontmatter_write_refusal`, which leaves this function, and so
    recognition, unchanged.

    Lines are replaced one-for-one with empty lines, so every line number the caller
    reports is unchanged. ``text`` has its byte-order mark set aside already (§5.7), so
    line 1 is the document's first line of text."""
    lines = text.split("\n")
    if not lines or not _FRONTMATTER_OPEN_RE.match(lines[0]):
        return text
    for i in range(1, len(lines)):
        if _FRONTMATTER_CLOSE_RE.match(lines[i]):
            payload = lines[1:i]
            if not payload or any(ln.strip(" \t\f\v") == "" for ln in payload):
                return text
            if not any(_YAMLISH_LINE_RE.match(ln) for ln in payload):
                return text
            return "\n".join([""] * (i + 1) + lines[i + 1 :])
    return text


def frontmatter_write_refusal(text: str) -> int | None:
    """The last line of a leading span a writer must not write into (SPEC.md §5.3,
    v1.11), or ``None``. ``text`` is LF-normalized, with a leading byte-order mark already
    set aside (§5.7).

    The span is one :func:`_blank_frontmatter` rejects, so readers segment it as
    ordinary Markdown, and rejects **only** on condition 3 for a blank line: line 1
    opens, the first later ``---`` or ``...`` line closes, the payload between them
    holds a blank line, and at least one payload line is YAML-ish (condition 4).
    That is the shape of real YAML with a blank line in it, which a static site
    generator, a skill loader or an issue-template reader still parses as
    frontmatter, and a marker stamped on lines 1 to *n* breaks it there. The
    writer's half of the rule is therefore a refusal, in the manner of §3.4: no
    marker is inserted on lines 1 to *n*, and a block that starts on those lines
    gets no minted stay. Refreshing a marker already in the span is not an
    insertion.

    This reads the same three patterns as :func:`_blank_frontmatter` and nothing
    reads its answer back: recognition, segmentation and every reader are
    unchanged, and only ``stamp`` consults it. It fails safe in one direction on
    purpose. Prose that looks like a key (``Note: this.``) between two thematic
    breaks with blank lines around it is refused and stays unstamped, which costs a
    stay and breaks nothing.

    Returns the 1-based line number of the closing fence, *n*."""
    lines = text.split("\n")
    if not lines or not _FRONTMATTER_OPEN_RE.match(lines[0]):
        return None
    for i in range(1, len(lines)):
        if _FRONTMATTER_CLOSE_RE.match(lines[i]):
            payload = lines[1:i]
            if not any(ln.strip(" \t\f\v") == "" for ln in payload):
                return None
            if not any(_YAMLISH_LINE_RE.match(ln) for ln in payload):
                return None
            return i + 1
    return None


def segment_blank_line(text: str) -> list[tuple[int, str]]:
    """Baseline segmenter (SPEC.md §5): a block is a maximal run of non-blank
    lines bounded by blank lines or the document edges. Dependency-free. Returns
    (start_line_1based, chunk_text) spans in document order.

    ``text`` is LF-normalized, with a leading byte-order mark set aside (§5.7) and
    frontmatter blanked (§5.3). A U+FEFF at its start is text here."""
    chunks: list[tuple[int, str]] = []
    cur, start = [], None
    for idx, ln in enumerate(text.split("\n")):
        if ln.strip(" \t\f\v") == "":  # blank = only ASCII whitespace (SPEC.md §5)
            if cur:
                chunks.append((start, "\n".join(cur)))
                cur, start = [], None
        else:
            if not cur:
                start = idx + 1
            cur.append(ln)
    if cur:
        chunks.append((start, "\n".join(cur)))
    return chunks


def _definition_runs(
    text: str, nodes: list[tuple[int, int]], env: dict
) -> list[tuple[int, int]]:
    """The definition runs of one parsed document (SPEC.md §5.2, v1.13), as 0-based
    ``[start, end)`` line spans in document order.

    A CommonMark parser consumes a link reference definition and emits no node for it,
    but it is content. A run is a maximal sequence of top-level definitions in which each
    starts on the line after the one before ends, or has only marker lines in between.

    ``nodes`` are the spans of the top-level nodes, in document order, and ``env`` is the
    environment of the same parse. The parser files a definition whose label is already
    taken under ``duplicate_refs``, and one inside a container beside the rest, so the
    first are read as well and the second, which a node covers, are left out."""
    found = [*env.get("references", {}).values(), *env.get("duplicate_refs", ())]
    starts = [start for start, _ in nodes]
    marker_lines: set[int] | None = None
    runs: list[tuple[int, int]] = []
    for start, end in sorted(tuple(definition["map"]) for definition in found):
        above = bisect.bisect_right(starts, start) - 1
        if above >= 0 and start < nodes[above][1]:
            continue
        joins = bool(runs) and start == runs[-1][1]
        if runs and not joins:
            if marker_lines is None:
                marker_lines = _content_lines(text)[1]
            joins = all(line in marker_lines for line in range(runs[-1][1], start))
        if joins:
            runs[-1] = (runs[-1][0], end)
        else:
            runs.append((start, end))
    return runs


def _commonmark_blocks(text: str) -> list[tuple[int, int]]:
    """The §5.2 blocks of ``text`` before markers fold in, as 0-based ``[start, end)``
    line spans in document order: the top-level nodes of the CommonMark tree, with each
    definition run as one block and the nodes of the markers inside a run gone into it."""
    from markdown_it import MarkdownIt  # lazy: optional extra, see SPEC.md §5.2

    env: dict = {}
    # Top-level block tokens carry a source line `map`; container openers (nesting=1)
    # span the whole container, self-contained tokens (nesting=0) span themselves. Skip
    # close tokens (nesting<0) and nested children (level>0) so each block contributes
    # exactly one span. The `commonmark` preset already enables HTML blocks, which §5.4
    # needs and which passing `html` again would only appear to add.
    nodes = [
        (token.map[0], token.map[1])
        for token in MarkdownIt("commonmark").parse(text, env)
        if token.level == 0 and token.nesting >= 0 and token.map is not None
    ]
    runs = _definition_runs(text, nodes, env)
    if not runs:
        return nodes
    starts = [start for start, _ in runs]

    def inside_a_run(node: tuple[int, int]) -> bool:
        above = bisect.bisect_right(starts, node[0]) - 1
        return above >= 0 and node[0] < runs[above][1]

    return sorted([node for node in nodes if not inside_a_run(node)] + runs)


def segment_commonmark(text: str) -> list[tuple[int, str]]:
    """CommonMark-tree segmenter (SPEC.md §5.2, v1.1): a block is a node of the
    CommonMark block tree, so a loose list, a fence with internal blank lines, or
    a blockquote with internal blank lines is one span regardless of the blank
    lines inside it. A run of link reference definitions, for which the tree has no
    node, is a block too (v1.13). A marker on its own line is its own (html_block)
    span, which the caller folds into the preceding content block exactly as it folds
    a blank-line marker-only chunk, so the attach layer above is identical.

    markdown-it-py is imported lazily so the default blank-line path keeps the
    core dependency-free; CommonMark mode is the optional ``commonmark`` extra.

    ``text`` is what the blank-line segmenter takes, a U+FEFF at its start being text."""
    lines = text.split("\n")
    return [
        (start + 1, "\n".join(lines[start:end]))
        for start, end in _commonmark_blocks(text)
    ]


_LIST_PREFIX_RE = re.compile(
    r"^(?P<indent> {0,3})(?P<marker>(?:[*+-]|[0-9]{1,9}[.)]))(?P<gap>[ \t]+)(?=\S)"
)
_THEMATIC_RE = re.compile(
    r"^ {0,3}(?:(?:\*[ \t]*){3,}|(?:-[ \t]*){3,}|(?:_[ \t]*){3,})$"
)
_UNSAFE_ITEM_BODY_RE = re.compile(
    r"^(?:#{1,6}(?:[ \t]|$)|>|```|~~~|(?:[*+-]|[0-9]{1,9}[.)])[ \t]+)"
)


@dataclass
class _ChildSpan:
    start_line: int
    end_line: int
    text: str
    marker_line: int
    excluded_lines: set[int] = field(default_factory=set)
    kind: str = "list"


def child_body(
    text: str,
    code: set[int] | None = None,
    line_offset: int = 0,
    kind: str = "list",
    markers_already_stripped: bool = False,
) -> str:
    """Return a list item's or table row's hash body.

    Stay markers are cut first, then the first line's indentation, list marker,
    and following syntactic gap are removed. The rest of the source slice stays
    byte-for-byte subject to normal §8 normalization, including nested content.

    ``code`` is the SPEC.md §3.3 mask for the document ``text`` was sliced from,
    and ``line_offset`` the 0-based line index at which the slice begins. Without
    them the cut is code-blind, which lets a fenced example inside a list item be
    removed from the child's body while the container holding the same fence keeps
    it: one document, two §8 answers. Only the CommonMark child profile can reach
    that shape, since the dependency-free profile refuses any item carrying a
    fence, but the parameter is threaded from both.
    """
    if kind == "row":
        # §3.5: a marker quoted in a cell's code span is content. It stays an
        # opaque token for finding cell boundaries, like every marker-shaped
        # string, and stays in the cell text, so the row hashes over it.
        content = (
            {
                (record.start, record.end)
                for record in _scan_marker_records(text, line_offset)
                if not record.marker.malformed
                and not marker_outside_code(record.marker, code)
            }
            if code
            else set()
        )
        cells = _row_cells(text, content)
        if cells is None:
            return ""
        return "|".join(
            cell.replace("\\", "\\\\").replace("|", "\\|") for cell in cells
        )
    if kind != "list":
        raise ValueError(f"unknown child kind: {kind!r}")

    clean = text
    if not markers_already_stripped:
        clean = (
            strip_markers(text)
            if not code
            else strip_markers_outside_code(text, code, line_offset)
        )
    lines = clean.split("\n")
    if lines:
        match = _LIST_PREFIX_RE.match(lines[0])
        if match:
            prefix = match.group(0)
            width = 0
            for char in prefix:
                width = width + 1 if char != "\t" else width + (4 - width % 4)
            lines[0] = lines[0][len(prefix) :]
            for i in range(1, len(lines)):
                col = 0
                cut = 0
                for cut, char in enumerate(lines[i], 1):
                    if char == " ":
                        col += 1
                    elif char == "\t":
                        col += 4 - col % 4
                    else:
                        cut = 0
                        break
                    if col >= width:
                        break
                if col == width:
                    lines[i] = lines[i][cut:]
    return "\n".join(lines).strip(" \t\n\r\f\v")


_DELIMITER_CELL_RE = re.compile(r"^:?-+:?$")


def _line_marker_spans(line: str) -> list[tuple[int, int]]:
    return [
        (record.start, record.end)
        for record in _scan_marker_records(line)
        if not record.marker.malformed
    ]


def _spans_overlap(spans: list[tuple[int, int]]) -> bool:
    return any(
        start < previous_end for (_, previous_end), (start, _) in zip(spans, spans[1:])
    )


def _remove_spans(text: str, spans: list[tuple[int, int]]) -> str:
    out: list[str] = []
    previous = 0
    for start, end in spans:
        out.append(text[previous:start])
        previous = end
    out.append(text[previous:])
    return "".join(out)


def _row_cells(
    line: str, content: set[tuple[int, int]] | frozenset = frozenset()
) -> list[str] | None:
    """Return §5.6 cells after fixing boundaries around opaque marker tokens.

    ``content`` holds the ``(start, end)`` offsets in ``line`` of marker-shaped
    strings that §3.3 or §3.5 makes content: they still bound no cell, and they are
    kept in the cell text rather than removed."""
    leading_spaces = len(line) - len(line.lstrip(" "))
    if leading_spaces > 3:
        return None
    working = line[leading_spaces:].rstrip(" \t\f\v")
    if not working:
        return None
    spans = _line_marker_spans(working)
    if _spans_overlap(spans):
        return None

    delimiters: list[int] = []
    backslashes = 0
    pos = 0
    span_index = 0
    while pos < len(working):
        if span_index < len(spans) and pos == spans[span_index][0]:
            pos = spans[span_index][1]
            span_index += 1
            backslashes = 0
            continue
        char = working[pos]
        if char == "\\":
            backslashes += 1
            pos += 1
            continue
        if char == "|" and backslashes % 2 == 0:
            delimiters.append(pos)
        backslashes = 0
        pos += 1
    if len(delimiters) < 2 or delimiters[0] != 0 or delimiters[-1] != len(working) - 1:
        return None

    cells: list[str] = []
    for start, end in zip(delimiters, delimiters[1:]):
        cell_spans = [
            (
                max(marker_start, start + 1) - (start + 1),
                min(marker_end, end) - (start + 1),
            )
            for marker_start, marker_end in spans
            if start < marker_start and marker_end <= end
            and (marker_start + leading_spaces, marker_end + leading_spaces) not in content
        ]
        cell = _remove_spans(working[start + 1 : end], cell_spans)
        cells.append(cell.strip(" \t\f\v"))
    return cells


def _marker_only_line(line: str) -> bool:
    spans = _line_marker_spans(line)
    return (
        bool(spans)
        and not _spans_overlap(spans)
        and _remove_spans(line, spans).strip(" \t\f\v") == ""
    )


def _row_refused_marker_lines(text: str, code: set[int]) -> set[int]:
    records = [
        record
        for record in _scan_marker_records(text)
        if not record.marker.malformed and marker_outside_code(record.marker, code)
    ]
    starts = _line_starts(text)
    refused: set[int] = set()
    furthest_end = 0
    covered_line = 0
    for index, record in enumerate(records):
        first = bisect.bisect_right(starts, record.start)
        last = bisect.bisect_right(starts, max(record.start, record.end - 1))
        # Sorted starts make overlap with any earlier span a prefix-maximum
        # query, and overlap with any later span a next-start query.
        overlaps = record.start < furthest_end or (
            index + 1 < len(records) and records[index + 1].start < record.end
        )
        if first != last or overlaps:
            # First lines are ordered too: emit each refused line only once,
            # even when many overlapping multiline markers cover the same lines.
            refused.update(range(max(first, covered_line + 1), last + 1))
            covered_line = max(covered_line, last)
        furthest_end = max(furthest_end, record.end)
    return refused


@dataclass
class _TableCandidate:
    header_line: int
    end_line: int
    rows: list[_ChildSpan]


def _table_candidates(
    text: str, code: set[int], provenance: set[int] | None = None
) -> list[_TableCandidate]:
    """Complete document-level §5.6 scan before selected-container filtering."""
    lines = text.split("\n")
    refused_marker_lines = _row_refused_marker_lines(text, code)
    candidates: list[_TableCandidate] = []
    i = 0
    while i + 1 < len(lines):
        header = (
            None
            if i + 1 in code or i + 1 in refused_marker_lines
            else _row_cells(lines[i])
        )
        delimiter = (
            None
            if i + 2 in code or i + 2 in refused_marker_lines
            else _row_cells(lines[i + 1])
        )
        delimiter_shaped = (
            delimiter is not None
            and bool(delimiter)
            and all(_DELIMITER_CELL_RE.fullmatch(cell) for cell in delimiter)
        )
        if provenance is not None and header is not None and delimiter_shaped:
            provenance.update((i + 1, i + 2))
        if (
            header is None
            or delimiter is None
            or bool(_line_marker_spans(lines[i + 1]))
            or "\f" in lines[i + 1]
            or "\v" in lines[i + 1]
            or len(header) != len(delimiter)
            or not delimiter_shaped
        ):
            i += 1
            continue

        rows: list[_ChildSpan] = []
        refused = False
        j = i + 2
        while j < len(lines):
            line_number = j + 1
            line = lines[j]
            if line_number in code or line_number in refused_marker_lines:
                if provenance is not None:
                    provenance.add(line_number)
                refused = True
                j += 1
                continue
            if line.strip(" \t\f\v") == "" or _marker_only_line(line):
                break
            if provenance is not None:
                provenance.add(line_number)
            cells = _row_cells(line)
            if cells is None:
                refused = True
            else:
                rows.append(
                    _ChildSpan(
                        line_number,
                        line_number,
                        line,
                        line_number,
                        kind="row",
                    )
                )
            j += 1
        if not refused:
            candidates.append(_TableCandidate(i + 1, max(i + 2, j), rows))
        if j >= len(lines):
            break
        i = j + 1
    return candidates


def _table_spans_by_container(
    text: str, chunks: list[tuple[int, str]], code: set[int]
) -> dict[int, list[_ChildSpan]]:
    """Map accepted candidates to §5 blocks, then enforce one per container."""
    candidates_by_start: dict[int, list[_TableCandidate]] = {}
    for candidate in _table_candidates(text, code):
        for start, chunk in chunks:
            end = start + len(chunk.split("\n")) - 1
            if start <= candidate.header_line and candidate.end_line <= end:
                candidates_by_start.setdefault(start, []).append(candidate)
                break
    return {
        start: candidates[0].rows
        for start, candidates in candidates_by_start.items()
        if len(candidates) == 1
    }


def _restricted_child_spans(chunk: str, start: int) -> list[_ChildSpan]:
    """Dependency-free, fail-closed child profile.

    Only flat, tight lists whose items contain one paragraph are accepted. A
    continuation must use the item's exact content indentation; lazy lines,
    tabs, nested blocks, fences, and other ambiguous constructs fail closed. A
    final run of marker-only lines is allowed for the parent stay.
    """

    lines = chunk.split("\n")
    items: list[tuple[int, int, str]] = []
    item_start: int | None = None
    item_lines: list[str] = []
    content_indent = 0
    saw_parent_marker = False
    signature: tuple[tuple[str, str], str] | None = None
    for off, raw in enumerate(lines):
        clean = strip_markers(raw).strip(" \t\r\f\v")
        markers = find_markers(raw, line_offset=start + off - 1)
        if clean == "" and markers:
            # A marker-only line indented to the open item's content column is
            # that item's, not the container's: §5.5 lets a child stay take a
            # line of its own rather than share the item's last one. Only the
            # container's own indentation ends the list.
            indent = len(raw) - len(raw.lstrip(" "))
            if item_start is not None and content_indent and indent >= content_indent:
                item_lines.append(raw)
                continue
            saw_parent_marker = True
            continue
        if saw_parent_marker or _THEMATIC_RE.match(strip_markers(raw)):
            return []
        m = _LIST_PREFIX_RE.match(strip_markers(raw))
        if m:
            prefix = m.group(0)
            body = strip_markers(raw)[len(prefix) :]
            if "\t" in prefix or _UNSAFE_ITEM_BODY_RE.match(body):
                return []
            if item_start is not None:
                items.append((item_start, off - 1, "\n".join(item_lines)))
            marker = m.group("marker")
            kind = (
                ("ordered", marker[-1]) if marker[0].isdigit() else ("bullet", marker)
            )
            # The marker's own indentation is part of the signature, not just the
            # kind: `_LIST_PREFIX_RE` allows up to three leading spaces, so an
            # indented `  - Nested` matches as happily as a top-level one and
            # would be emitted as a *sibling* of the item that contains it. That
            # is a child block SPEC.md §5.5 says does not exist (nested content
            # belongs to its ancestor's body), and it would also shift every
            # later ordinal, so the two segmenters would disagree about which
            # item a child stay addresses.
            current = (kind, m.group("indent"))
            if signature is None:
                signature = current
            elif signature != current:
                return []
            item_start, item_lines, content_indent = off, [raw], len(prefix)
            continue
        clean_raw = strip_markers(raw)
        indent = " " * content_indent
        if (
            item_start is None
            or not clean_raw.startswith(indent)
            or clean_raw[len(indent) :].startswith(" ")
            or _UNSAFE_ITEM_BODY_RE.match(clean_raw[len(indent) :])
        ):
            return []
        item_lines.append(raw)
    if not items:
        if item_start is None:
            return []
    if item_start is not None:
        items.append(
            (item_start, item_start + len(item_lines) - 1, "\n".join(item_lines))
        )
    return [
        _ChildSpan(start + first, start + last, raw, start + last)
        for first, last, raw in items
    ]


def _commonmark_child_spans(chunk: str, start: int) -> list[_ChildSpan]:
    from markdown_it import MarkdownIt

    tokens = MarkdownIt("commonmark").parse(chunk)
    roots = [
        t
        for t in tokens
        if t.level == 0
        and t.nesting == 1
        and t.map is not None
        and t.type in ("bullet_list_open", "ordered_list_open")
    ]
    if len(roots) != 1:
        return []
    raw_lines = chunk.split("\n")
    root = roots[0]
    spans: list[_ChildSpan] = []
    for t in tokens:
        if t.type != "list_item_open" or t.level != 1 or t.map is None:
            continue
        s, e = t.map
        # A nested list item's range overlaps its direct ancestor. Excluding
        # those lines prevents a depth-2 subhash from binding to the depth-1
        # child while nesting remains experimental.
        excluded: set[int] = set()
        for nested in tokens:
            if (
                nested.type == "list_item_open"
                and nested.level > 1
                and nested.map is not None
                and s <= nested.map[0] < nested.map[1] <= e
            ):
                excluded.update(range(start + nested.map[0], start + nested.map[1]))
        marker_line = 0
        paragraph_ends = [
            x.map[1]
            for x in tokens
            if (
                x.type == "paragraph_open"
                and x.level == 2
                and x.map is not None
                and s <= x.map[0] < x.map[1] <= e
            )
        ]
        if paragraph_ends:
            marker_line = start + paragraph_ends[-1] - 1
        spans.append(
            _ChildSpan(
                start + s,
                start + e - 1,
                "\n".join(raw_lines[s:e]),
                marker_line,
                excluded,
            )
        )
    # Be strict about the direct structural relationship: the root list must
    # own every emitted item and contain at least one.
    return spans if root.map and spans else []


def segment_child_items(chunk: str, start_line: int, mode: str) -> list[_ChildSpan]:
    """Experimental direct-list-item segmentation used by ``child_blocks``.

    CommonMark mode follows ``listItem`` source maps. Blank-line mode exposes a
    named restricted subset and emits no children when any boundary is unclear.
    """

    if mode == "commonmark":
        return _commonmark_child_spans(chunk, start_line)
    if mode == "blank-line":
        return _restricted_child_spans(chunk, start_line)
    raise ValueError(f"unknown parse mode: {mode!r} (use 'blank-line' or 'commonmark')")


def _line_starts(text: str) -> list[int]:
    starts = [0]
    starts.extend(match.end() for match in re.finditer("\n", text))
    return starts


def _document_marker_records(md: str, text: str) -> list[_MarkerRecord]:
    """Records over normalized, frontmatter-blanked ``text`` with raw source bytes.

    Segmentation is LF-normalized, but marker preservation is not. Pairing the
    normalized records with the same host-first scan over the original document
    lets blocks retain CRLF or CR inside ``Marker.raw`` without giving discovery a
    second grammar.
    """
    normalized = md.replace("\r\n", "\n").replace("\r", "\n")
    normalized_lines = normalized.split("\n")
    blanked_lines = text.split("\n")
    frontmatter_lines = {
        line
        for line, (source, blanked) in enumerate(
            zip(normalized_lines, blanked_lines), 1
        )
        if source != blanked
    }
    raw_records = [
        record
        for record in _scan_marker_records(md)
        if record.marker.line not in frontmatter_lines
    ]
    normalized_records = _scan_marker_records(text)

    def facts(record: _MarkerRecord) -> tuple:
        marker = record.marker
        return (
            marker.line,
            marker.syntax,
            marker.id,
            marker.hash,
            marker.subhash,
            marker.has_subhash,
            marker.malformed,
        )

    if [facts(record) for record in raw_records] != [
        facts(record) for record in normalized_records
    ]:
        # This should only be reachable if frontmatter blanking changes a marker
        # whose opener is outside the excluded span. Failing closed keeps parsing
        # useful while refusing to associate the wrong raw serialization.
        return normalized_records
    return [
        _MarkerRecord(
            normalized_record.start,
            normalized_record.end,
            replace(
                normalized_record.marker,
                raw=raw_record.marker.raw,
                _id_span=raw_record.marker._id_span,
                _attribute_spans=raw_record.marker._attribute_spans,
            ),
        )
        for normalized_record, raw_record in zip(normalized_records, raw_records)
    ]


def _record_line_bounds(
    line_starts: list[int], record: _MarkerRecord
) -> tuple[int, int]:
    """Inclusive source lines occupied by one complete marker record."""
    return (
        record.marker.line,
        bisect.bisect_right(line_starts, max(record.start, record.end - 1)),
    )


def _record_belongs_to_child(
    line_starts: list[int], record: _MarkerRecord, span: _ChildSpan
) -> bool:
    first, last = _record_line_bounds(line_starts, record)
    return (
        span.start_line <= first
        and last <= span.end_line
        and not any(line in span.excluded_lines for line in range(first, last + 1))
    )


def _child_marker_owners(
    line_starts: list[int], records: list[_MarkerRecord], spans: list[_ChildSpan]
) -> list[list[Marker]]:
    """Index disjoint direct items and disjoint rows, giving rows first refusal."""
    by_kind: dict[str, list[tuple[int, int]]] = {"row": [], "list": []}
    for index, span in enumerate(spans):
        by_kind[span.kind].append((span.start_line, index))
    owners: list[list[Marker]] = [[] for _ in spans]
    for record in records:
        if not record.marker.has_subhash:
            continue
        # Each kind is ordered and non-overlapping. Only the last span starting
        # at or before the marker can contain it; complete bounds and nested-item
        # exclusions still decide ownership. Rows win over enclosing list items.
        for kind in ("row", "list"):
            candidates = by_kind[kind]
            position = bisect.bisect_right(
                candidates, (record.marker.line, len(spans))
            ) - 1
            if position < 0:
                continue
            index = candidates[position][1]
            if _record_belongs_to_child(line_starts, record, spans[index]):
                owners[index].append(record.marker)
                break
    return owners


def parse_document(
    md: str, mode: str = "blank-line", child_blocks: bool = False
) -> list[Block]:
    """Parse into content blocks with their attached markers.

    ``mode='blank-line'`` (default, dependency-free) splits on blank lines
    (SPEC.md §5). ``mode='commonmark'`` (v1.1, needs markdown-it-py) splits on
    the CommonMark block tree so loose lists and blank-line-containing fences
    attach as one block (SPEC.md §5.2). The two agree on every document in
    SPEC.md §5.4's agreement subset. In both modes a
    leading YAML frontmatter block is metadata rather than content and is skipped
    before segmentation (see :func:`_blank_frontmatter`, without which frontmatter
    is a counterexample to that agreement), and a chunk that is only markers
    attaches to the previous content block.

    One leading byte-order mark is no part of the document (SPEC.md §5.7): no
    block's content holds it. A marker's ``column`` on line 1 does count it, since
    that column indexes the caller's line."""
    mark, text = _split_byte_order_mark(md)
    return _in_caller_columns(_parse_document(text, mode, child_blocks), mark)


def _in_caller_columns(blocks: list[Block], mark: str) -> list[Block]:
    """``blocks`` with each line 1 marker's column counting the ``mark`` set aside."""
    if mark:
        for block in blocks:
            for owner in (block, *block.children):
                for marker in owner.markers:
                    if marker.line == 1:
                        marker.column += len(mark)
    return blocks


def _parse_document(md: str, mode: str, child_blocks: bool = False) -> list[Block]:
    """:func:`parse_document` for text whose byte-order mark is already set aside."""
    text = _blank_frontmatter(md.replace("\r\n", "\n").replace("\r", "\n"))
    # SPEC.md §3.3: text inside a fenced code block is content. The rule is
    # computed once over the whole document and threaded, on the
    # :func:`_blank_frontmatter` precedent, because neither segmenter has a
    # concept of a fence and :func:`find_markers` is handed chunks. Blanking
    # preserves line numbers, so this mask indexes the caller's text too.
    code = _code_lines(text)
    if mode == "commonmark":
        chunks = segment_commonmark(text)
    elif mode == "blank-line":
        chunks = segment_blank_line(text)
    else:
        raise ValueError(
            f"unknown parse mode: {mode!r} (use 'blank-line' or 'commonmark')"
        )

    document_records = _document_marker_records(md, text)
    active_records = [
        record for record in document_records if marker_outside_code(record.marker, code)
    ]
    removable_records = [
        record for record in active_records if not record.marker.malformed
    ]
    line_starts = _line_starts(text)
    active_starts = [record.start for record in active_records]
    strip_index = _MarkerRangeIndex(removable_records)

    child_spans: dict[int, list[_ChildSpan]] = {}
    if child_blocks:
        for start, chunk in chunks:
            child_spans[start] = segment_child_items(chunk, start, mode)
        if mode == "blank-line":
            # A loose list arrives as consecutive list-shaped chunks separated
            # only by blank lines. Neither chunk may emit children in the
            # dependency-free profile because CommonMark joins them into one
            # container. Fail closed for the whole run.
            run: list[int] = []
            for start, _ in chunks + [(-1, "")]:
                if start >= 0 and child_spans.get(start):
                    run.append(start)
                    continue
                if len(run) > 1:
                    for loose_start in run:
                        child_spans[loose_start] = []
                run = []
        table_spans = _table_spans_by_container(text, chunks, code)
        for start, spans in table_spans.items():
            # Row ownership wins when a table sits inside a direct list item.
            # The child kinds keep separate ordinals and sibling scopes.
            child_spans.setdefault(start, []).extend(spans)
        for spans in child_spans.values():
            spans.sort(
                key=lambda span: (span.start_line, 0 if span.kind == "row" else 1)
            )

    blocks: list[Block] = []
    cidx = 0
    child_idx = 0
    for start, chunk in chunks:
        chunk_start = line_starts[start - 1]
        chunk_end = chunk_start + len(chunk)
        chunk_records = active_records[
            bisect.bisect_left(active_starts, chunk_start) :
            bisect.bisect_left(active_starts, chunk_end)
        ]
        markers = [record.marker for record in chunk_records]
        content = strip_index.strip(chunk, source_start=chunk_start).strip(
            " \t\n\r\f\v"
        )  # ASCII strip (SPEC.md §5/§8)
        if content == "":
            # marker-only chunk: attach to the previous content block if any
            if blocks and blocks[-1].index >= 0:
                blocks[-1].markers.extend(markers)
            else:
                blocks.append(Block(content="", markers=markers, line=start, index=-1))
        else:
            children: list[ChildBlock] = []
            child_marker_ids: set[int] = set()
            if child_blocks:
                ordinals: dict[str, int] = {}
                spans = child_spans.get(start, [])
                owners = _child_marker_owners(line_starts, chunk_records, spans)
                for span, owned in zip(spans, owners):
                    ordinals[span.kind] = ordinals.get(span.kind, 0) + 1
                    child_marker_ids.update(id(mk) for mk in owned)
                    span_text = span.text
                    if span.kind == "list":
                        # Full-document clipping prevents boundary-crossing
                        # markers leaving dangling halves in list child hashes.
                        # Rows keep the opaque marker tokens while fixing pipe
                        # boundaries, since a token breaks a backslash run.
                        span_text = strip_index.strip(
                            span_text,
                            source_start=line_starts[span.start_line - 1],
                        )
                    children.append(
                        ChildBlock(
                            content=child_body(
                                span_text,
                                code,
                                span.start_line - 1,
                                span.kind,
                                markers_already_stripped=span.kind == "list",
                            ),
                            markers=owned,
                            line=span.start_line,
                            index=child_idx,
                            ordinal=ordinals[span.kind],
                            parent_index=cidx,
                            marker_line=span.marker_line,
                            kind=span.kind,
                        )
                    )
                    child_idx += 1
            parent_markers = [mk for mk in markers if id(mk) not in child_marker_ids]
            blocks.append(
                Block(
                    content=content,
                    markers=parent_markers,
                    line=start,
                    index=cidx,
                    children=children,
                )
            )
            cidx += 1
    return blocks


# --- checks ---------------------------------------------------------------


def _mask_markers(text: str) -> str:
    """``text`` with every active marker span replaced by spaces, in place.

    SPEC.md §5.4 excludes marker spans from both sides of its comparison. Spaces
    rather than deletion, so the bytes around a marker stay where they were and a
    line that is nothing but marker text is recognisable by being blank here while
    it was not blank in the source.

    Either host form, and a marker carrying evidence counts: §5.4 asks which lines
    are content, and a marker is not content whatever it carries. §3.4's
    writer-side mask is a different question, "can these bytes capture the marker I
    am about to write", and is narrower for that reason: there a marker's own
    quoted evidence is reachable from outside it, so only a plain one is masked.
    §3.3 binds both: a marker-shaped string inside a fenced code block is content.
    """
    code = _code_lines(_blank_frontmatter(text))
    out = list(text)
    for record in _scan_marker_records(text):
        if record.marker.malformed:
            # Diagnostic records have no marker identity; both segmenters keep
            # their source as content, so §5.4 must keep it too.
            continue
        if not marker_outside_code(record.marker, code):
            continue
        closer = "-->" if record.marker.syntax == "html" else "*/}"
        if not record.marker.raw.endswith(closer):
            # Not a closed host comment for a CommonMark renderer, whatever an
            # HTML parser does with `--!>`. It is text, and it stays text here.
            continue
        for at in range(record.start, min(record.end, len(out))):
            # Every byte but the line endings, which stay where they are: a
            # marker may span lines (§4 admits normalized LF inside a quoted
            # value), and masking its LF away would merge the lines around it and
            # change the very line accounting this exists to feed.
            if out[at] != "\n":
                out[at] = " "
    return "".join(out)


def _content_lines(text: str) -> tuple[set[int], set[int]]:
    """0-based (content lines, marker-only lines) for §5.4's comparison.

    A line whose marker spans are all of it is **transparent**: §5.4 counts it as
    neither content nor a boundary. Blanking it instead would manufacture a run
    boundary the baseline segmenter never sees, which certifies
    ``foo`` / marker / ``bar`` as agreeing when the two segmenters give one block
    and two; deleting it would join the runs each side of it.
    """
    masked = _mask_markers(text).split("\n")
    source = text.split("\n")
    content, transparent = set(), set()
    after_content = False
    for i, line in enumerate(source):
        # §5's blank line is ASCII-only, and so is this. A bare `.strip()` folds
        # U+00A0 in with the spaces, so a line holding one reads as blank here and
        # as content to both segmenters, and the comparison then certifies a
        # document whose blocks differ.
        if masked[i].strip(" \t\f\v"):
            content.add(i)
            after_content = True
        elif line.strip(" \t\f\v"):
            # A marker-only line is transparent only where it FOLLOWS content in
            # its run. One that begins a run is where the two profiles part
            # company: `A.` / blank / marker / `B.` gives the marker to `B.`
            # under §5.1, because the run starts at the marker line, and to `A.`
            # under §5.2, because an html_block folds into the block before it.
            # Counting such a line as content is what makes the comparison see
            # that, and it is why this is not simply "exclude marker spans".
            if after_content:
                transparent.add(i)
            else:
                content.add(i)
                after_content = True
        else:
            after_content = False
    return content, transparent


def _nonblank_runs(text: str) -> list[frozenset]:
    """Maximal runs of content lines, as sets of 0-based line numbers.

    Sets rather than spans, because a transparent line inside a run is a hole in
    it: the run continues across the line without covering it, and a node that
    covers the same lines has the same hole.
    """
    content, transparent = _content_lines(text)
    runs: list[frozenset] = []
    current: set[int] = set()
    for i in range(len(text.split("\n"))):
        if i in transparent:
            continue
        if i in content:
            current.add(i)
        elif current:
            runs.append(frozenset(current))
            current = set()
    if current:
        runs.append(frozenset(current))
    return runs


def _top_level_nodes(text: str) -> list[frozenset]:
    """The §5.2 blocks, as sets of the content lines they cover: the top-level
    CommonMark nodes, and each run of link reference definitions as one (v1.13).

    Parsed from the source rather than from the masked copy, so the node structure
    is the one a CommonMark reader sees; the marker lines are then taken out of
    each node's line set, and a node made only of marker text (a marker-only line
    is its own `html_block`) drops out entirely.
    """
    content, _ = _content_lines(text)
    nodes = []
    for start, end in _commonmark_blocks(text):
        covered = frozenset(i for i in range(start, end) if i in content)
        if covered:
            nodes.append(covered)
    return nodes


def in_agreement_subset(md: str) -> bool | None:
    """SPEC.md §5.4: do the two segmenters draw the same block boundaries here?

    ``None`` when the CommonMark parser is not installed, which is the answer a
    dependency-free tool has to give: the condition is a statement about a parse,
    and §5.4 says checking it needs the parser. Frontmatter (§5.3) is excluded and
    marker spans are transparent on both sides.

    One-directional by design (§13): outside the subset a §5.1 write is more
    likely to change what a document shows, while inside it the measurement is a
    better bet rather than a guarantee (§3.4).
    """
    return _in_agreement_subset(_split_byte_order_mark(md)[1])


def _in_agreement_subset(md: str) -> bool | None:
    """:func:`in_agreement_subset` for text whose byte-order mark is already set aside."""
    import importlib.util

    if importlib.util.find_spec("markdown_it") is None:
        return None
    text = _blank_frontmatter(md.replace("\r\n", "\n").replace("\r", "\n"))
    # By first line: frozensets order by inclusion, so a bare sort leaves two disjoint
    # sets wherever they arrived.
    return sorted(_nonblank_runs(text), key=min) == sorted(
        _top_level_nodes(text), key=min
    )


def lint_document(
    md: str, mode: str = "blank-line", child_blocks: bool = False
) -> tuple[list[Block], list[Finding]]:
    """Well-formedness and intra-document invariants for a single file."""
    mark, md = _split_byte_order_mark(md)
    blocks = _parse_document(md, mode, child_blocks)
    findings: list[Finding] = []
    seen: dict[str, int] = {}

    # Lexical diagnostics are one source-ordered pass before attachment. Child
    # ownership can reorder markers (row ownership beats an enclosing list item),
    # but it must not reorder MALFORMED or which duplicate occurrence is first.
    lexical_text = _blank_frontmatter(md.replace("\r\n", "\n").replace("\r", "\n"))
    lexical_code = _code_lines(lexical_text)
    table_scan_lines: set[int] = set()
    _table_candidates(lexical_text, lexical_code, table_scan_lines)
    for record in _document_marker_records(md, lexical_text):
        mk = record.marker
        if not marker_outside_code(mk, lexical_code):
            continue
        if mk.malformed:
            findings.append(
                Finding(
                    "error",
                    "MALFORMED_MARKER",
                    f"marker has no parseable id: {mk.raw!r}",
                    line=mk.line,
                )
            )
            continue
        if mk.id in seen:
            findings.append(
                Finding(
                    "error",
                    "DUPLICATE_ID",
                    f"id {mk.id} appears more than once (first at line {seen[mk.id]})",
                    id=mk.id,
                    line=mk.line,
                )
            )
        else:
            seen[mk.id] = mk.line

    def check_marker(mk: Marker, body: str, orphan: bool = False, child: bool = False):
        if mk.malformed:
            return
        if orphan:
            findings.append(
                Finding(
                    "error",
                    "ORPHAN_MARKER",
                    f"marker {mk.id} has no preceding block to attach to",
                    id=mk.id,
                    line=mk.line,
                )
            )
            # An orphan has no body to attribute or hash. Exact `subhash`
            # presence excludes containing-block attribution (§16), but does
            # not waive the required orphan diagnostic (§5).
            return
        if mk.has_subhash and not child:
            return
        # §16: exact `subhash` key presence prevents every block-level
        # attribution even when the value is not a usable digest. Lexical
        # malformed/duplicate checks above remain unconditional.
        stored = mk.subhash if child else mk.hash
        if stored and (child or body):
            now = body_hash(body, len(stored))
            if now != stored:
                key = "subhash" if child else "hash"
                findings.append(
                    Finding(
                        "warn",
                        "HASH_DRIFT",
                        f"id {mk.id}: stored {key}=sha256:{stored} != current "
                        f"sha256:{now} (content edited since the hash was written)",
                        id=mk.id,
                        line=mk.line,
                    )
                )

    for b in blocks:
        orphan = b.index == -1
        for mk in b.markers:
            check_marker(mk, b.content, orphan=orphan)
        if child_blocks and b.index >= 0:
            # SPEC.md §5.5: a `subhash` marker that no child block owns addresses
            # nothing. It reaches here from an item nested inside another item,
            # which v1.3 does not address, and it is not the container's stay
            # either. Reporting it is the SHOULD in §5.5: silence is
            # indistinguishable from a marker that resolved.
            for mk in b.markers:
                if mk.has_subhash and mk.id and not mk.malformed:
                    if mk.line in table_scan_lines:
                        target = "table row"
                        why = "the complete §5.6 scan did not accept this as a body row"
                    else:
                        target = "list item"
                        why = (
                            "nested items are not child blocks in v1.3"
                            if any(child.kind == "list" for child in b.children)
                            else "this segmenter emitted no list child blocks for the block"
                        )
                    findings.append(
                        Finding(
                            "warn",
                            "CHILD_UNADDRESSED",
                            f"child id {mk.id} addresses no {target} ({why})",
                            id=mk.id,
                            line=mk.line,
                        )
                    )
            has_parent = any(
                mk.id and not mk.malformed and not mk.has_subhash for mk in b.markers
            )
            for child in b.children:
                for mk in child.markers:
                    check_marker(mk, child.content, child=True)
                    if not has_parent and mk.id and not mk.malformed:
                        findings.append(
                            Finding(
                                "warn",
                                "ORPHAN_CHILD",
                                f"child id {mk.id} has no stayed parent container",
                                id=mk.id,
                                line=mk.line,
                            )
                        )
    # SPEC.md §13: a linter that implements §5.2 already carries the parser this
    # question needs, so it SHOULD say when the two segmenters would draw
    # different block boundaries here. One-directional and therefore `info`: a
    # document outside the subset is one a §5.1 write is more likely to change
    # (159 of 1343 measured, against 0 of 1074 inside it), while being inside is
    # a better bet rather than a promise (§3.4). Silent when the parser is absent,
    # because then the tool is not one §13 is talking about.
    if _in_agreement_subset(md) is False:
        findings.append(
            Finding(
                "info",
                "OUTSIDE_SUBSET",
                "the two segmenters of §5 draw different block boundaries here "
                "(§5.4); a §5.1 write is more likely to change what this document "
                "shows, and §5.4 lists the two shapes and the fix",
            )
        )
    return _in_caller_columns(blocks, mark), findings


def _id_index(blocks: list[Block]) -> dict[str, list[Block]]:
    out: dict[str, list[Block]] = {}
    for b in blocks:
        if b.index < 0:
            continue
        for mk in b.markers:
            if mk.id and not mk.malformed and not mk.has_subhash:
                out.setdefault(mk.id, []).append(b)
    return out


def _stay_marker_ids(blocks: list[Block]) -> list[tuple[str, bool]]:
    """Every well-formed attached marker as ``(id, has_subhash)``, in document
    order, whether it sits on a block or on one of its child blocks.

    Lexical rather than attached-stay semantics: it answers "does any marker
    still carry this id", which is the §16 v1.9 drop check for a child stay and
    needs no §5.5 or §5.6 segmentation. Orphan chunks are included: an orphan
    marker still carries its id, and the single-document lint reports the
    position as ORPHAN_MARKER."""
    out: list[tuple[str, bool]] = []
    for b in blocks:
        markers = list(b.markers)
        for child in b.children:
            markers.extend(child.markers)
        for mk in markers:
            if mk.id and not mk.malformed:
                out.append((mk.id, mk.has_subhash))
    return out


def _child_id_index(blocks: list[Block]) -> dict[str, list[ChildBlock]]:
    out: dict[str, list[ChildBlock]] = {}
    for b in blocks:
        if b.index < 0:
            continue
        for child in b.children:
            for mk in child.markers:
                if mk.id and not mk.malformed:
                    out.setdefault(mk.id, []).append(child)
    return out


# --- within-collection items (SPEC.md §5.1): the opt-in COLLECTION_SHRANK check --
# A stay binds a whole block, so a table is one stay and a list is one stay. A row
# or bullet dropped from inside that block leaves the stay in place and only drifts
# the block hash (a non-blocking warning). When lint_diff is asked to check
# collections, it counts the table data-rows + list bullets a kept block carries
# before vs after and reports a blocking COLLECTION_SHRANK when that count falls, so
# a silently pruned row/bullet is caught the way a dropped block already is.

_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
_ROW_SEP_RE = re.compile(r"^\s*\|[\s:|-]+\|\s*$")  # the |---|:--| divider row
_BULLET_RE = re.compile(r"^\s*[-*+]\s+\S")


def _item_count(content: str) -> int:
    """Count the table data-rows + list bullets in a block's content. The table
    header (the line directly above a ``|---|`` divider) and the divider itself are
    excluded; what remains is the within-collection data an edit can prune. Markers
    are already stripped from ``Block.content``, so a per-item marker line never
    counts."""
    lines = content.split("\n")
    n = len(lines)
    count = 0
    for i, ln in enumerate(lines):
        if _ROW_RE.match(ln):
            if _ROW_SEP_RE.match(ln):
                continue
            if i + 1 < n and _ROW_SEP_RE.match(lines[i + 1]):
                continue  # header row sits directly above the divider
            if ln.strip().strip("|").strip():
                count += 1
        elif _BULLET_RE.match(ln):
            count += 1
    return count


# SPEC.md §16 (v1.10): the line shapes the in-place adoption test reads. Each is
# lexical and ASCII-pinned, so the four implementations agree byte for byte.
_ADOPT_ATX_RE = re.compile(r"^ {0,3}#{1,6}(?:[ \t]|$)")
_ADOPT_OPENER_RE = re.compile(r"^ {0,3}(?:[-+*]|[0-9]{1,9}[.)])(?:[ \t]|$)")
_ADOPT_LEAD_RE = re.compile(r"^[ \t]*(?:>|<|\||```|~~~)")
_ADOPT_EMPTY_ITEM_RE = re.compile(r"^[ \t]*(?:[-+*]|[0-9]{1,9}[.)])[ \t]*$")
_ADOPT_HEADING_RE = re.compile(
    r"^[ \t]*(?:(?:[-+*]|[0-9]{1,9}[.)])(?:[ \t]+|$))*#{1,6}(?:[ \t]|$)"
)
# The HTML blocks that run on across blank lines (CommonMark types 1 to 5).
_ADOPT_HTML_RE = re.compile(r"^[ \t]*(?:<!--|<\?|<![A-Za-z]|<!\[CDATA\[)")
_ADOPT_HTML_TAG_RE = re.compile(
    r"^[ \t]*<(?:script|pre|style|textarea)(?:[ \t>]|$)", re.IGNORECASE | re.ASCII
)


@dataclass
class _AdoptionCarrier:
    subhash: bool
    block: int  # index into the view's blocks: (body unique, stripped source)
    offset: int  # the marker's position in the block's marker-stripped source
    eligible: bool  # every per-document condition of the rule holds


def _adoption_view(md: str, mode: str, ids: set[str]) -> tuple[
    dict[str, int],
    dict[str, list[_AdoptionCarrier]],
    list[tuple[bool, str]],
]:
    """One document's half of the §16 (v1.10) in-place adoption test: how many
    markers carry each id, the carrier facts for each marker of ``ids`` inside
    a content block, and the blocks those carriers sit in: whether no other
    content block shares the block's normalized body, and its stripped source. Carriers are built for ``ids`` alone and
    share their block's stripped source, so the cost stays linear in the
    document however many markers it holds or adopts."""
    _, md = _split_byte_order_mark(md)
    text = _blank_frontmatter(md.replace("\r\n", "\n").replace("\r", "\n"))
    code = _code_lines(text)
    chunks = (
        segment_commonmark(text) if mode == "commonmark" else segment_blank_line(text)
    )
    records = [
        record
        for record in _document_marker_records(md, text)
        if marker_outside_code(record.marker, code) and not record.marker.malformed
    ]
    counts: dict[str, int] = {}
    for record in records:
        if record.marker.id:
            counts[record.marker.id] = counts.get(record.marker.id, 0) + 1

    doc_lines = text.split("\n")
    starts = _line_starts(text)
    # Each line's records (by index), so a strip reads the few markers near it
    # rather than every marker in the document.
    by_line: dict[int, list[int]] = {}
    for k, record in enumerate(records):
        first = bisect.bisect_right(starts, record.start)
        last = bisect.bisect_right(starts, max(record.start, record.end - 1))
        for n in range(first, last + 1):
            by_line.setdefault(n, []).append(k)

    def on(n: int) -> list[_MarkerRecord]:
        return [records[k] for k in by_line.get(n, [])]

    html_first: int | None = None  # first line opening a run-on HTML block
    for n, line in enumerate(doc_lines, 1):
        if n in code:
            continue
        line = _strip_record_ranges(line, on(n), source_start=starts[n - 1])
        if _ADOPT_HTML_RE.match(line) or _ADOPT_HTML_TAG_RE.match(line):
            html_first = n
            break

    carriers: dict[str, list[_AdoptionCarrier]] = {}
    bodies: dict[str, int] = {}
    blocks: list[tuple[str, str]] = []  # (normalized body, stripped source)
    for start, chunk in chunks:
        chunk_start = starts[start - 1]
        chunk_end = chunk_start + len(chunk)
        lines = chunk.split("\n")
        near = [
            records[k]
            for k in sorted(
                {
                    k
                    for n in range(start, start + len(lines))
                    for k in by_line.get(n, [])
                }
            )
        ]
        stripped = _strip_record_ranges(chunk, near, source_start=chunk_start)
        if stripped.strip(" \t\n\r\f\v") == "":
            continue  # a marker-only chunk is not a block
        body = normalize_body(stripped)
        bodies[body] = bodies.get(body, 0) + 1
        inside = [r for r in near if chunk_start <= r.start < chunk_end]
        wanted = [r for r in inside if r.marker.id in ids]
        if not wanted:
            continue
        clean = [
            _strip_record_ranges(
                line, on(start + i), source_start=starts[start - 1 + i]
            )
            for i, line in enumerate(lines)
        ]
        single = not any("\n" in text[r.start : r.end] for r in inside)
        opening = 0
        if _ADOPT_ATX_RE.match(lines[0]):
            # Skip lines holding nothing but markers and (§5's ASCII) whitespace.
            opening = 1
            while opening < len(lines) and clean[opening].strip(" \t\f\v") == "":
                opening += 1
        opens = (
            opening < len(lines)
            and bool(_ADOPT_OPENER_RE.match(lines[opening]))
            and not _THEMATIC_RE.match(lines[opening])
        )
        # The first row past the opening line each line test refuses: a marker
        # is eligible only above both.
        led = next(
            (
                i
                for i in range(opening + 1, len(lines))
                if _THEMATIC_RE.match(lines[i]) or _ADOPT_LEAD_RE.match(lines[i])
            ),
            len(lines),
        )
        bare = next(
            (
                i
                for i in range(opening, len(lines))
                if _ADOPT_EMPTY_ITEM_RE.match(clean[i])
                or _ADOPT_HEADING_RE.match(clean[i])
            ),
            len(lines),
        )
        # Where each marker lands in `stripped`: its offset in the chunk less
        # the marker characters removed before it.
        spans = _merged_record_ranges(near, chunk_start, chunk_end)
        span_starts = [left for left, _ in spans]
        removed = [0]
        for left, right in spans:
            removed.append(removed[-1] + right - left)
        blocks.append((body, stripped))
        for record in wanted:
            row = bisect.bisect_right(starts, record.start) - start  # 0-based in chunk
            k = bisect.bisect_left(span_starts, record.start)
            gone = removed[k] - (max(0, spans[k - 1][1] - record.start) if k else 0)
            eligible = (
                single
                and opens
                and opening <= row < min(led, bare)
                and clean[row].strip(" \t") != ""
                and (html_first is None or html_first >= start + row)
            )
            carriers.setdefault(record.marker.id, []).append(
                _AdoptionCarrier(
                    subhash=record.marker.has_subhash,
                    block=len(blocks) - 1,
                    offset=record.start - chunk_start - gone,
                    eligible=eligible,
                )
            )
    # Whether each carrier's block body is unique, settled once per block.
    return counts, carriers, [(bodies[body] == 1, src) for body, src in blocks]


def _adopted_ids(before_md: str, after_md: str, mode: str, ids) -> set[str]:
    """The ids among ``ids`` whose block stay was rewritten in place as a child
    stay (SPEC.md §16, v1.10): one plain marker before and one `subhash` marker
    after, in the same place in an unchanged list block that no other block
    duplicates. Lexical, so it needs no §5.5 segmentation and binds every
    linter; what it reads as the block is whatever this segmenter selects."""
    ids = set(ids)
    b_counts, b_carriers, b_blocks = _adoption_view(before_md, mode, ids)
    a_counts, a_carriers, a_blocks = _adoption_view(after_md, mode, ids)
    same: dict[tuple[int, int], bool] = {}  # block pair -> unchanged, once each
    out: set[str] = set()
    for mid in ids:
        if b_counts.get(mid) != 1 or a_counts.get(mid) != 1:
            continue
        b, a = b_carriers.get(mid, []), a_carriers.get(mid, [])
        if len(b) != 1 or len(a) != 1:
            continue
        b, a = b[0], a[0]
        pair = (b.block, a.block)
        if pair not in same:
            same[pair] = b_blocks[b.block][1] == a_blocks[a.block][1]
        if (
            not b.subhash
            and a.subhash
            and b.eligible
            and a.eligible
            and same[pair]
            and b.offset == a.offset
            and b_blocks[b.block][0]
            and a_blocks[a.block][0]
        ):
            out.add(mid)
    return out


# SPEC.md §11 (v1.11): a kept id has moved off its block when its current block
# scores under RELOCATED_BELOW against its old text and exactly one block in the
# run of free blocks directly above it scores RELOCATED_AT or more against that
# text. A block is free when it carries no block stay id present in both
# documents.
RELOCATED_BELOW = 0.5
RELOCATED_AT = 0.8


class _Window:
    """The after-edit content blocks, each marked free or owned. A block carrying
    a kept id is that id's, so it is never another id's surviving text, and it
    ends the window above any block below it. Every block stay id on an
    after-edit content block is in the after index, so "present in both"
    reduces to "present in the baseline". Bodies are hashed and normalized on
    first use."""

    def __init__(self, before_blocks: list[Block], after_blocks: list[Block]):
        baseline = set(_id_index(before_blocks))
        self.blocks = [b for b in after_blocks if b.index >= 0]
        self.at = {id(b): i for i, b in enumerate(self.blocks)}
        self.owned = [
            any(
                mk.id in baseline
                for mk in b.markers
                if mk.id and not mk.malformed and not mk.has_subhash
            )
            for b in self.blocks
        ]
        # How many free blocks sit directly above each block.
        self.run = [0] * len(self.blocks)
        for i in range(1, len(self.blocks)):
            self.run[i] = 0 if self.owned[i - 1] else self.run[i - 1] + 1
        # How many baseline content blocks have each body hash.
        self.before_hashes: dict[str, int] = {}
        for b in before_blocks:
            if b.index >= 0 and b.content:
                h = body_hash(b.content)
                self.before_hashes[h] = self.before_hashes.get(h, 0) + 1
        self.hashes: dict[int, str] = {}
        self.norms: dict[int, str] = {}

    def candidates(self, block: Block, old: str):
        """Normalized bodies of the free blocks directly above ``block``, nearest
        first, up to the nearest block carrying a kept id, leaving out any block
        unchanged from a baseline block other than the one ``old`` names: that
        block was there before the edit, so the edit did not strand it."""
        own = body_hash(old)
        i = self.at[id(block)] - 1
        while i >= 0 and not self.owned[i]:
            if self.blocks[i].content:
                if i not in self.hashes:
                    self.hashes[i] = body_hash(self.blocks[i].content)
                h = self.hashes[i]
                if self.before_hashes.get(h, 0) - (h == own) <= 0:
                    if i not in self.norms:
                        self.norms[i] = _match_normalize(self.blocks[i].content)
                    yield self.norms[i]
            i -= 1

    def rules_out(self, block: Block, old: str, q: str, c: str) -> bool:
        """Whether the lengths alone show that no candidate scores RELOCATED_AT
        against ``q``. A run of more blocks than the two bodies have characters
        is not looked over, so ids piled on one block do not each walk a long run;
        False then, as when undecided. Each body is normalized once for all ids."""
        if self.run[self.at[id(block)]] > len(q) + len(c):
            return False
        return not any(
            _score_ceiling(q, f) >= RELOCATED_AT for f in self.candidates(block, old)
        )


def _score_floor(q: str, c: str) -> float:
    """A lower bound on the body score, in linear time. The matcher takes the
    longest common run first, and that run is at least as long as the common
    prefix or the common suffix, so M in 2*M/T is at least either one."""
    if not q or not c:
        return 0.0
    n = min(len(q), len(c))
    pre = next((i for i in range(n) if q[i] != c[i]), n)
    suf = next((i for i in range(n) if q[-1 - i] != c[-1 - i]), n)
    return 2.0 * max(pre, suf) / (len(q) + len(c))


def _score_ceiling(q: str, c: str) -> float:
    """An upper bound on the body score from the lengths alone: M is at most the
    shorter body, and the containment floor (shorter over longer) is never above
    2 * shorter / (shorter + longer)."""
    if not q or not c:
        return 0.0
    return 2.0 * min(len(q), len(c)) / (len(q) + len(c))


def _score_reaches(q: str, c: str, threshold: float) -> bool:
    """Whether the body score is ``threshold`` or more. The ratio is quadratic in
    the body length, so it is computed only when neither bound settles it."""
    if _score_ceiling(q, c) < threshold:
        return False
    return _score_floor(q, c) >= threshold or body_score_norm(q, c) >= threshold


def _moved_off(old: str, block: Block, window: _Window) -> bool:
    """SPEC.md §11's relocation test for a kept id whose block changed: (1) its
    current block scores under RELOCATED_BELOW against the old text, by §9's body
    score without context; (2) exactly one candidate in the run of free blocks
    directly above the current block scores RELOCATED_AT or more against the old
    text, where a block unchanged from another baseline block is not a candidate;
    (3) the current block's normalized text is not inside the old text, so typing
    a blank line into a paragraph (the marker stays on a short tail) is drift,
    not relocation. The window is the shape the rule names, a block inserted
    between another block and its trailing marker. Each free block sits in the
    run above at most one block, so the scan costs at most the free blocks times
    the most kept ids any one block carries: linear while ids sit one to a block,
    and quadratic when an edit piles every marker onto one block. All three
    clauses must hold, so the linear checks run first: an ordinary edit to a long
    list is settled without computing the quadratic ratio."""
    q, c = _match_normalize(old), _match_normalize(block.content)
    if _score_floor(q, c) >= RELOCATED_BELOW or c in q:
        return False
    if window.rules_out(block, old, q, c) or _score_reaches(q, c, RELOCATED_BELOW):
        return False
    hits = 0
    for f in window.candidates(block, old):
        if _score_reaches(q, f, RELOCATED_AT):
            hits += 1
            if hits > 1:
                return False
    return hits == 1


def lint_diff(
    before_md: str,
    after_md: str,
    mode: str = "blank-line",
    check_collections: bool = False,
    child_blocks: bool = False,
) -> list[Finding]:
    """Regeneration diff: what an edit did to the ids. Catches the AI-rewrite
    failure mode (dropped markers) plus duplication and relocation: an exact
    swap, or an id moved off its block (v1.11).

    With ``check_collections=True`` it additionally reports a blocking
    COLLECTION_SHRANK when a kept stay's block lost table rows or list bullets
    (SPEC.md §5.1: a stay binds the whole table/list, so a pruned row/bullet is
    otherwise only a non-blocking hash drift). Off by default, so existing callers
    and the conformance corpus are unaffected."""
    before_blocks = parse_document(before_md, mode=mode, child_blocks=child_blocks)
    after_blocks = parse_document(after_md, mode=mode, child_blocks=child_blocks)
    before = {
        mid: blks[0] for mid, blks in _id_index(before_blocks).items() if len(blks) == 1
    }
    after = _id_index(after_blocks)
    # Every baseline marker by id, whatever it sits on: whether it is a child's.
    before_markers = _stay_marker_ids(before_blocks)
    carriers: dict[str, list[bool]] = {}
    for mid, child in before_markers:
        carriers.setdefault(mid, []).append(child)
    # The same after the edit: what still carries an id no block stay does.
    still: dict[str, list[bool]] = {}
    for mid, child in _stay_marker_ids(after_blocks):
        still.setdefault(mid, []).append(child)
    findings: list[Finding] = []

    gone = [mid for mid in before if mid not in after]
    # SPEC.md §16 (v1.10): a block stay rewritten in place as its list item's
    # child stay is kept, and said so: the test is lexical, so a shape it
    # misjudges is printed rather than passed in silence.
    adopted = _adopted_ids(before_md, after_md, mode, gone) if gone else set()
    for mid in gone:
        if mid in adopted:
            findings.append(
                Finding(
                    "warn",
                    "ADOPTED_ID",
                    f"id {mid} was rewritten in place as a child stay and is kept; "
                    f"check it sits on the list item it names",
                    id=mid,
                )
            )
        else:
            # A child or an orphan marker is not a block stay, so the id is
            # dropped either way, and the message says what still carries it.
            on = still.get(mid, [])
            if not on:
                message = (
                    f"id {mid} was in the baseline but is gone after the edit "
                    f"(silent loss)"
                )
            else:
                if len(on) > 1:
                    what = f"{len(on)} markers carry it, none of them a block stay"
                elif on[0]:
                    what = "only a child marker carries it"
                else:
                    what = "only a marker attached to no block carries it"
                message = (
                    f"id {mid} was a block stay in the baseline, but after the "
                    f"edit {what}"
                )
            findings.append(Finding("error", "DROPPED_ID", message, id=mid))


    for mid, blks in after.items():
        if len(blks) > 1:
            findings.append(
                Finding(
                    "error",
                    "DUPLICATED_ID",
                    f"id {mid} appears {len(blks)} times after the edit "
                    f"(copy without re-mint, or a regeneration collision)",
                    id=mid,
                )
            )

    for mid in after:
        if mid not in before:
            # An id the baseline duplicates is not tested (SPEC.md §11), and one
            # it carried only on a child or an orphan marker has no baseline
            # block to test against, so both land here and the message says why.
            on = carriers.get(mid, [])
            if not on:
                message = f"id {mid} is new (not in the baseline)"
            else:
                if len(on) > 1:
                    why = f"is duplicated in the baseline (carried {len(on)} times)"
                elif on[0]:
                    why = "was on a child marker in the baseline"
                else:
                    why = "was on a marker attached to no block in the baseline"
                message = f"id {mid} {why}, so it is not checked for drift or relocation"
            findings.append(Finding("info", "NEW_ID", message, id=mid))

    # content-keyed before index, for exact-swap relocation detection
    before_by_content = {}
    for mid, b in before.items():
        if b.content:
            before_by_content.setdefault(body_hash(b.content), mid)
    window = _Window(before_blocks, after_blocks)

    for mid, blks in after.items():
        if mid not in before or len(blks) != 1:
            continue
        a, b0 = blks[0], before[mid]
        if not a.content or not b0.content:
            continue
        if body_hash(a.content) == body_hash(b0.content):
            continue  # unchanged
        moved_from = before_by_content.get(body_hash(a.content))
        if moved_from and moved_from != mid:
            findings.append(
                Finding(
                    "error",
                    "RELOCATED_ID",
                    f"id {mid} now sits on content that previously carried id "
                    f"{moved_from} (markers look swapped or relocated)",
                    id=mid,
                )
            )
        elif _moved_off(b0.content, a, window):
            findings.append(
                Finding(
                    "error",
                    "RELOCATED_ID",
                    f"id {mid} now sits on different content, and its old text "
                    f"survives on another block that carries no kept id "
                    f"(a block inserted above its marker?)",
                    id=mid,
                )
            )
        else:
            findings.append(
                Finding(
                    "warn",
                    "HASH_DRIFT",
                    f"id {mid}: content changed between versions (edited in place)",
                    id=mid,
                )
            )

    if check_collections:
        for mid, blks in after.items():
            if mid not in before or len(blks) != 1:
                continue
            n0 = _item_count(before[mid].content)
            n1 = _item_count(blks[0].content)
            if n0 > 0 and n1 < n0:
                findings.append(
                    Finding(
                        "error",
                        "COLLECTION_SHRANK",
                        f"id {mid}: collection shrank from {n0} to {n1} items "
                        f"(a table row or list bullet was dropped from inside the block)",
                        id=mid,
                    )
                )

    if child_blocks:
        # Imported lazily to avoid a module cycle: resolve owns the experimental
        # child recovery ladder and already depends on this parser.
        from .resolve import build_child_anchors, resolve_children

        before_children = _child_id_index(before_blocks)
        after_children = _child_id_index(after_blocks)
        anchors = build_child_anchors(before_md, mode=mode)
        resolved = resolve_children(anchors, after_md, mode=mode)
        for mid, children in before_children.items():
            if len(children) != 1:
                continue
            result = resolved.get(mid)
            if result is None or result.method == "detached":
                findings.append(
                    Finding(
                        "error",
                        "CHILD_DROPPED",
                        f"child id {mid} could not be recovered after the edit "
                        + (
                            "(a marker still carries it, but not on a child block)"
                            if mid in still
                            else "(the item was dropped or its remaining evidence "
                            "is ambiguous)"
                        ),
                        id=mid,
                    )
                )
        for mid, children in after_children.items():
            if len(children) > 1:
                findings.append(
                    Finding(
                        "error",
                        "DUPLICATED_ID",
                        f"child id {mid} appears {len(children)} times after the edit",
                        id=mid,
                    )
                )
            elif mid not in before_children:
                findings.append(
                    Finding(
                        "info",
                        "NEW_ID",
                        f"child id {mid} was in the baseline, but not on a child "
                        f"block, so it is new as a child stay"
                        if mid in carriers
                        else f"child id {mid} is new (not in the baseline)",
                        id=mid,
                    )
                )

    # SPEC.md §16 (v1.9): a child stay is a stay, so its loss is reported too,
    # under its own code so the reader rule holds (a `subhash` marker is never
    # reported as its container's stay, which is what DROPPED_ID would say). The
    # test is lexical and needs no child segmentation: the id sat on exactly one
    # marker in the baseline, that marker carried `subhash`, and no marker of any
    # kind carries it after the edit. Under child identity CHILD_DROPPED already
    # names an id whose item is gone too, so the id is reported once.
    already = {f.id for f in findings if f.code == "CHILD_DROPPED"}
    for mid, child in before_markers:
        if (
            child
            and len(carriers[mid]) == 1
            and mid not in still
            and mid not in already
        ):
            findings.append(
                Finding(
                    "error",
                    "DROPPED_CHILD_ID",
                    f"child id {mid} was in the baseline but no marker carries it "
                    f"after the edit (silent loss)",
                    id=mid,
                )
            )
    return findings


# --- reporting ------------------------------------------------------------


def sort_findings(findings: list[Finding]) -> list[Finding]:
    return sorted(findings, key=lambda f: (LEVELS.get(f.level, 9), f.line or 0, f.code))


def has_errors(findings: list[Finding]) -> bool:
    return any(f.level == "error" for f in findings)

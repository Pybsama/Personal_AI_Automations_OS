"""The ADR index lock: every record on disk has a row, every row names a
record, and the two sentences that summarise the line are the live sets.

The index in ``docs/adr/README.md`` is the ADR system's front door: a reader
trusts it to be the complete list of decisions taken. That trust rots silently
in both directions, and the repository has now been bitten by one of them
(issue #263): six records -- 0057 through 0062 -- landed in ``docs/adr/`` with
substantive bodies, while the index jumped from 0056 straight to 0063. Nothing
noticed. A file that exists without a row is invisible from the index; a row
that links a file that does not exist is a promise the reader cannot redeem.
The first failure is not covered by the markdown-link lock (it checks
destinations, not orphans), and the second is covered only for the fifteen
sanctioned index-only rows it allowlists.

This file is the lock for all three directions:

* **(a) every record on disk has a row** -- not just a number that matches,
  but a row that links exactly that file, so a mislinked or duplicated row is
  the same defect as a missing one;
* **(b) every row links a record that exists** -- the target is a bare name
  inside ``docs/adr/`` whose number agrees with the row's label, and it is a
  file on disk, with one sanctioned exception: the index-only rows
  (:data:`paa.docsgraph.INDEX_ONLY_ADR_FILES`, the same shared list the
  markdown-link lock allowlists), whose bodies are documented as still to be
  written. A sanctioned name that grows a body is reported too -- the row
  stops being index-only the moment the file exists;
* **(c) the two range sentences in ``docs/README.md`` are the live sets** --
  section C's entry for the index and section E's known-gaps bullet are a
  reader's first map of the ADR system, and both rotted silently through two
  generations of records (issue #376): the prose still said 0028-0035 while
  the index and the tree had already reached 0064. Prose drift is invisible
  to every check above -- the sentences are neither links nor rows -- so the
  expected prose is derived from the same corpus the other two directions
  read, and the next record that lands without the sentences being
  regenerated fails the build.

It is a lock, not a report: it runs in the suite, so the next record that
lands without a row -- or the next row that links a missing file -- fails the
build instead of waiting for the next reader to trip over it. The self-tests
at the bottom build a synthetic tree with both failure modes in it and replay
the stale sentence of issue #376 against a corpus two generations on, and
turn the lock red on each, so the lock cannot quietly become a no-op.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import pytest

# The sanctioned index-only set is shared data from the citation graph
# (:mod:`paa.docsgraph`) -- the same list the markdown-link lock allowlists --
# so this lock and that one can never disagree about which missing bodies are
# sanctioned. The import is under the local name this lock was written against
# so the self-test can pin it to a controlled set for its duration.
from paa.docsgraph import ADR_INDEX_DOCUMENT as ADR_INDEX
from paa.docsgraph import INDEX_ONLY_ADR_FILES as SANCTIONED_INDEX_ONLY

#: The repository root, derived from this file's own location; the suite runs
#: from wherever pytest was started.
REPO_ROOT = Path(__file__).resolve().parents[2]
ADR_DIR = REPO_ROOT / "docs" / "adr"

#: The document whose two prose-range sentences describe the index and the
#: tree: section C's entry for the ADR index and section E's known-gaps
#: bullet. Both are claims about exactly the corpus this file reads.
README_INDEX_DOCUMENT = REPO_ROOT / "docs" / "README.md"

#: The en dash between the ends of a range, as the two sentences and the
#: index document's own prose write it. Kept as an escape because the
#: ambiguous-unicode lint (RUF001) reads a literal dash as a hyphen typo;
#: the documents themselves keep the real dash, and this is how the lock
#: writes one without tripping the rule built to catch typos.
_EN_DASH = "\u2013"

#: How each unclaimed number is described in the two range sentences. The
#: index document draws the distinction itself -- 0027 is *reserved* for a
#: decision not yet taken, 0048-0049 are *unassigned* -- and the words are
#: editorial, so the lock does not guess them: a gap without a word is a
#: defect that names the human decision the sentence cannot make alone.
_GAP_WORDS: dict[str, str] = {
    "0027": "reserved",
    "0048": "unassigned",
    "0049": "unassigned",
}

#: An index row's leading cell: ``| [0057](0057-repository-policy-file.md) |``.
#: The pipe anchors the match to table rows, so the reservation note's
#: ``[0024](...)`` link and the class table cannot be mistaken for rows.
_ROW = re.compile(r"^\|\s*\[(?P<number>\d{4})\]\((?P<target>[^)\s]+)\)")


class Row(NamedTuple):
    """One index row: the ADR number, the link target, and the line it sits on."""

    number: str
    target: str
    line: int


def _index_rows(text: str) -> list[Row]:
    """Extract every ADR row from the index document's text."""
    rows: list[Row] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if (match := _ROW.match(line)) is not None:
            rows.append(Row(match.group("number"), match.group("target"), number))
    return rows


def _record_files(adr_dir: Path = ADR_DIR) -> list[str]:
    """Every numbered record on disk, sorted -- ``README.md`` is not one."""
    return sorted(path.name for path in adr_dir.glob("[0-9][0-9][0-9][0-9]-*.md"))


def _file_defect(name: str, rows: list[Row]) -> str | None:
    """The defect for one record on disk, if any.

    A record needs exactly one row whose number is the record's and whose
    link targets the record's own file: no row, two rows, or a row that links
    a different file all leave the reader unable to reach the record from
    the index.
    """
    number = name[:4]
    matching = [row for row in rows if row.number == number]
    if not matching:
        return f"no index row for ADR-{number} (the failure mode of issue #263)"
    if len(matching) > 1:
        return f"{len(matching)} index rows for ADR-{number}"
    if matching[0].target != name:
        return f"the row for ADR-{number} links {matching[0].target!r}, not {name!r}"
    return None


def _row_defect(row: Row, adr_dir: Path = ADR_DIR) -> str | None:
    """The defect for one index row, if any.

    A row must link a bare file in ``docs/adr/`` whose number agrees with the
    row's label, and that file must exist -- unless the name is a sanctioned
    index-only body, in which case the file must *not* exist yet, because the
    row's claim is precisely that the body is still to be written.
    """
    if "/" in row.target:
        return f"links {row.target!r} out of docs/adr/ -- a row links its own directory"
    if not row.target.startswith(f"{row.number}-"):
        return (
            f"links {row.target!r}: the row's number and the file's number disagree"
        )
    if row.target in SANCTIONED_INDEX_ONLY:
        if (adr_dir / row.target).exists():
            return (
                f"{row.target} is sanctioned index-only, but a body exists -- "
                "retire the sanction and re-describe the row"
            )
        return None
    if not (adr_dir / row.target).is_file():
        return (
            f"links {row.target!r}, which does not exist in docs/adr/ and is "
            "not a sanctioned index-only body"
        )
    return None


def _range_prose(numbers: Sequence[str], final: str = ", ") -> str:
    """Render ascending ADR numbers as the range prose the sentences use.

    Consecutive numbers fold into ``0001-0026`` spans joined by the
    documents' en dash; the last span joins with ``final``, so one corpus
    renders as ``0001-0026, 0028-0047, 0050-0064`` in section C's entry and
    as ``0001-0026, 0028-0047 and 0050-0064`` in section E's bullet -- the
    two shapes the documents already write.
    """
    values = sorted(int(number) for number in numbers)
    spans: list[str] = []
    start = 0
    while start < len(values):
        end = start
        while end + 1 < len(values) and values[end + 1] == values[end] + 1:
            end += 1
        if values[start] == values[end]:
            spans.append(f"{values[start]:04d}")
        else:
            spans.append(f"{values[start]:04d}{_EN_DASH}{values[end]:04d}")
        start = end + 1
    if len(spans) > 1 and final != ", ":
        return f"{', '.join(spans[:-1])}{final}{spans[-1]}"
    return ", ".join(spans)


def _gap_numbers(indexed: Sequence[str], bodies: Sequence[str]) -> list[str]:
    """The holes in the number line: unclaimed numbers between its ends.

    An index row or an on-disk record speaks for a number; the two sentences
    describe the line from the first spoken-for number to the last, and a
    number in between that neither claims is a gap both must name.
    """
    spoken = set(indexed) | set(bodies)
    if not spoken:
        return []
    values = [int(number) for number in spoken]
    return [
        f"{number:04d}"
        for number in range(min(values), max(values) + 1)
        if f"{number:04d}" not in spoken
    ]


def _gap_clause(gaps: Sequence[str]) -> str:
    """Render the unclaimed numbers as ``0027 reserved, 0048-0049 unassigned``.

    Consecutive gaps that share their classification fold into one span, the
    way the index document and both sentences write them. A gap the map does
    not classify is reported rather than guessed: whether a hole is
    *reserved* for a decision not yet taken or merely *unassigned* is a
    human call the lock must not make on the sentence's behalf.
    """
    unclassified = [number for number in gaps if number not in _GAP_WORDS]
    assert not unclassified, (
        f"classify the new number gap(s) {', '.join(unclassified)} in _GAP_WORDS "
        "and in both docs/README.md range sentences"
    )
    parts: list[str] = []
    values = [int(number) for number in gaps]
    start = 0
    while start < len(values):
        end = start
        word = _GAP_WORDS[f"{values[start]:04d}"]
        while (
            end + 1 < len(values)
            and values[end + 1] == values[end] + 1
            and _GAP_WORDS[f"{values[end + 1]:04d}"] == word
        ):
            end += 1
        if values[start] == values[end]:
            span = f"{values[start]:04d}"
        else:
            span = f"{values[start]:04d}{_EN_DASH}{values[end]:04d}"
        parts.append(f"{span} {word}")
        start = end + 1
    return ", ".join(parts)


def _readme_range_lines() -> tuple[str, str]:
    """Section C's ADR-index entry and section E's known-gaps bullet.

    Each is found by the one phrase unique to it, so a bullet reworded past
    its anchor is a defect the lock reports rather than a line it silently
    stops checking.
    """
    lines = _README_TEXT.splitlines()
    entry = [line for line in lines if "ADR index (" in line]
    bullet = [line for line in lines if "indexes ADRs" in line]
    assert len(entry) == 1, f"expected one 'ADR index (' line, found {len(entry)}"
    assert len(bullet) == 1, f"expected one 'indexes ADRs' line, found {len(bullet)}"
    return entry[0], bullet[0]


def _sentence_defects(
    section: str, line: str, indexed: str, bodies: str, clause: str, spoken: set[str]
) -> list[str]:
    """The range-sentence defects in one line, against the derived prose.

    The three prose claims -- indexed ranges, body ranges, gap clause -- must
    appear verbatim, so a corpus that moved on leaves the old prose behind;
    and every four-digit number the line names must be a number the corpus
    knows, so no stale number can linger beside ranges that were fixed.
    """
    defects: list[str] = []
    if indexed not in line:
        defects.append(f"{section}: the indexed ranges are not {indexed!r}")
    if bodies not in line:
        defects.append(f"{section}: the body ranges are not {bodies!r}")
    if clause not in line:
        defects.append(f"{section}: the gap clause is not {clause!r}")
    for token in re.findall(r"\b\d{4}\b", line):
        if token not in spoken:
            defects.append(f"{section}: {token} is no row, record or gap")
    return defects


#: The live corpus, read once at collection so the parametrizations below are
#: the real tree, the same way the gitignore-hygiene lock parameterizes the
#: patterns it asserts over.
_INDEX_TEXT = (REPO_ROOT / ADR_INDEX).read_text(encoding="utf-8")
_ROWS = _index_rows(_INDEX_TEXT)
_FILES = _record_files()

#: The corpus direction (c) adds to the two above: the numbers the index
#: speaks for, the numbers a record on disk speaks for, and the prose document
#: that summarises both for a reader.
_INDEXED_NUMBERS = [row.number for row in _ROWS]
_BODY_NUMBERS = [name[:4] for name in _FILES]
_README_TEXT = README_INDEX_DOCUMENT.read_text(encoding="utf-8")


@pytest.mark.parametrize("name", _FILES)
def test_every_record_on_disk_has_exactly_one_row(name: str) -> None:
    """Direction (a): a file under docs/adr/ is reachable from the index."""
    defect = _file_defect(name, _ROWS)
    assert defect is None, f"docs/adr/{name}: {defect}"


@pytest.mark.parametrize("index", range(len(_ROWS)), ids=[r.number for r in _ROWS])
def test_every_row_links_a_record_that_exists(index: int) -> None:
    """Direction (b): an index row's link is a file, or a sanctioned body."""
    row = _ROWS[index]
    defect = _row_defect(row)
    assert defect is None, f"{ADR_INDEX}:{row.line}: ADR-{row.number} {defect}"


def test_the_readme_range_sentences_are_the_live_sets() -> None:
    """Direction (c): docs/README.md's two range sentences are the live sets.

    The two sentences are a reader's first map of the ADR system, and both
    rotted silently through two generations of records (issue #376): the
    prose still said 0028-0035 while the index and the tree had already
    reached 0064. The expected prose is derived from the corpus the other
    two directions read -- index rows for the indexed ranges, the directory
    for the body ranges, the holes between them for the gap clause -- and
    required verbatim, so the sentences cannot fall a generation behind the
    tree again without the build going red.
    """
    entry, bullet = _readme_range_lines()
    gaps = _gap_numbers(_INDEXED_NUMBERS, _BODY_NUMBERS)
    clause = _gap_clause(gaps)
    spoken = set(_INDEXED_NUMBERS) | set(_BODY_NUMBERS) | set(gaps)
    defects = [
        *_sentence_defects(
            "section C",
            entry,
            _range_prose(_INDEXED_NUMBERS),
            _range_prose(_BODY_NUMBERS),
            clause,
            spoken,
        ),
        *_sentence_defects(
            "section E",
            bullet,
            _range_prose(_INDEXED_NUMBERS, final=" and "),
            _range_prose(_BODY_NUMBERS, final=" and "),
            clause,
            spoken,
        ),
    ]
    assert not defects, "docs/README.md range sentences drifted:\n" + "\n".join(
        defects
    )


def test_the_lock_is_not_vacuous() -> None:
    """The lock reads a real index and a real tree, in number order.

    A lock that found nothing would pass. This pins the corpus shape the two
    directions depend on: many rows, many files, one row per number, rows in
    ascending number order, the six records the stale index missed (issue
    #263) now present, and the newest record on disk -- so a change to the
    extraction or the tree cannot quietly turn the lock into a no-op.
    """
    assert len(_ROWS) > 50, f"the lock found only {len(_ROWS)} rows"
    assert len(_FILES) > 40, f"the lock found only {len(_FILES)} records"
    numbers = [row.number for row in _ROWS]
    assert numbers == sorted(numbers), "the index rows are out of number order"
    assert len(numbers) == len(set(numbers)), "an ADR number has two rows"
    for number in ("0057", "0058", "0059", "0060", "0061", "0062"):
        assert number in numbers, f"ADR-{number} lost its row again"
    assert "0064-compose-defaults-embeddings-image.md" in _FILES


def test_the_lock_catches_both_failure_classes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A synthetic tree with both failure modes in it turns the lock red.

    Mirrors the other locks' self-tests: build the shape of a small ADR
    directory and break it three ways -- a record on disk with no row (the
    0057 of issue #263), a row that links a file that does not exist and is
    not sanctioned, and a row whose label and file number disagree -- and
    prove the healthy pair and the sanctioned index-only row are the only
    ones not reported. The sanctioned set is pinned to a controlled name for
    the duration so the self-test cannot depend on the live corpus shrinking.
    """
    monkeypatch.setattr(
        sys.modules[__name__],
        "SANCTIONED_INDEX_ONLY",
        frozenset({"0016-friction-score-denominator.md"}),
    )
    adr_dir = tmp_path / "docs" / "adr"
    adr_dir.mkdir(parents=True)
    (adr_dir / "0008-idempotency-key-with-attempt.md").write_text(
        "# ADR-0008\n", encoding="utf-8"
    )
    (adr_dir / "0057-repository-policy-file.md").write_text(
        "# ADR-0057\n", encoding="utf-8"
    )
    rows = _index_rows(
        "| ADR | Title | Class |\n"
        "|---|---|---|\n"
        "| [0008](0008-idempotency-key-with-attempt.md) | t | Correctness |\n"
        "| [0016](0016-friction-score-denominator.md) | t | Correctness |\n"
        "| [0063](0063-signal-session-column.md) | t | Direction |\n"
        "| [0065](0064-compose-defaults-embeddings-image.md) | t | Direction |\n",
    )
    assert len(rows) == 4, rows
    # Direction (a): the unindexed record is reported, the indexed one is not.
    files = _record_files(adr_dir)
    assert files == [
        "0008-idempotency-key-with-attempt.md",
        "0057-repository-policy-file.md",
    ]
    unindexed = {name: _file_defect(name, rows) for name in files}
    assert unindexed["0057-repository-policy-file.md"] is not None
    assert "ADR-0057" in unindexed["0057-repository-policy-file.md"]
    assert unindexed["0008-idempotency-key-with-attempt.md"] is None
    # Direction (b): the dangling row and the misnumbered row are reported;
    # the sanctioned index-only row and the healthy row are not.
    defects = {row.number: _row_defect(row, adr_dir) for row in rows}
    assert "does not exist" in defects["0063"]
    assert "number disagree" in defects["0065"]
    assert defects["0016"] is None
    assert defects["0008"] is None


def test_the_range_lock_catches_drift() -> None:
    """The stale sentence of issue #376, against a corpus two generations on.

    Direction (c) is only worth having if it fails. This replays the exact
    failure it was written for: a corpus whose index reaches 0026/0047/0064
    and whose bodies reach 0064, and the sentence the stale document
    actually shipped -- ranges two generations smaller and a gap clause that
    predates 0048-0049. The formatter, the gap derivation and the defect
    assembly are the ones the live test runs, pointed at that corpus, so the
    lock provably goes red on the drift it exists to catch -- and stays green
    on prose that matches.
    """
    indexed = [f"{number:04d}" for number in range(1, 27)]
    indexed += [f"{number:04d}" for number in range(28, 48)]
    indexed += [f"{number:04d}" for number in range(50, 65)]
    bodies = ["0008", "0010", "0015"]
    bodies += [f"{number:04d}" for number in range(19, 27)]
    bodies += [f"{number:04d}" for number in range(28, 48)]
    bodies += [f"{number:04d}" for number in range(50, 65)]
    gaps = _gap_numbers(indexed, bodies)
    assert gaps == ["0027", "0048", "0049"]
    # The folding is the prose the documents write: spans, singles, the
    # section-specific last separator, and the classified gap clause.
    assert _range_prose(indexed) == (
        f"0001{_EN_DASH}0026, 0028{_EN_DASH}0047, 0050{_EN_DASH}0064"
    )
    assert _range_prose(bodies, final=" and ") == (
        f"0008, 0010, 0015, 0019{_EN_DASH}0026, 0028{_EN_DASH}0047"
        f" and 0050{_EN_DASH}0064"
    )
    assert _gap_clause(gaps) == f"0027 reserved, 0048{_EN_DASH}0049 unassigned"
    # The stale sentence: ranges two generations behind, the gap clause
    # missing the newer holes, and every number still a known one -- the
    # exact shape that shipped in docs/README.md before this lock.
    stale = (
        f"ADR index (0001{_EN_DASH}0018 and 0019{_EN_DASH}0026, 0028{_EN_DASH}0035; "
        f"0027 reserved); bodies on disk: 0008, 0010, 0015, 0019{_EN_DASH}0026, "
        f"0028{_EN_DASH}0035."
    )
    spoken = set(indexed) | set(bodies) | set(gaps)
    defects = _sentence_defects(
        "section C",
        stale,
        _range_prose(indexed),
        _range_prose(bodies),
        _gap_clause(gaps),
        spoken,
    )
    assert len(defects) == 3, defects
    assert "the indexed ranges are not" in defects[0]
    assert "the body ranges are not" in defects[1]
    assert "the gap clause is not" in defects[2]
    # The fresh sentence -- the one the regenerated document ships -- has no
    # defect against the corpus it summarises.
    fresh = (
        f"ADR index (0001{_EN_DASH}0026, 0028{_EN_DASH}0047, 0050{_EN_DASH}0064; "
        f"0027 reserved, 0048{_EN_DASH}0049 unassigned); bodies on disk: 0008, "
        f"0010, 0015, 0019{_EN_DASH}0026, 0028{_EN_DASH}0047, 0050{_EN_DASH}0064."
    )
    assert _sentence_defects(
        "section C", fresh, _range_prose(indexed), _range_prose(bodies), _gap_clause(gaps), spoken
    ) == []
    # A number no row, record or gap claims is a defect even in fresh prose,
    # so a stale number cannot linger beside ranges that were fixed.
    assert _sentence_defects(
        "section E",
        "indexes ADRs 0001 and 0099",
        "0001",
        "0001",
        "0001",
        {"0001"},
    ) == ["section E: 0099 is no row, record or gap"]

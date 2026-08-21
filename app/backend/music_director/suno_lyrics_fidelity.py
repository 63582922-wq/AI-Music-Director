"""Deterministic fidelity checks for provider-aligned sung lyrics.

This module answers one narrow question: did the timestamped lyric sequence
contain the approved lyric lines, with the same occurrence counts and in the
same order?  It deliberately does not score musical quality, pronunciation,
or provider-specific confidence values.

Provider alignment may split one approved line into several entries.  To avoid
false failures from that transport detail, alignment entry boundaries are
removed before exact normalized lyric-line occurrences are recovered.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import re
from typing import Iterable, Literal, Mapping, TypeAlias
import unicodedata


ALGORITHM = "exact-normalized-line-occurrence-lcs-v1"
MAX_APPROVED_CHARACTERS = 20_000
MAX_APPROVED_LINES = 512
MAX_ALIGNED_SEGMENTS = 4_000
MAX_SEGMENT_CHARACTERS = 2_000
MAX_ACTUAL_CHARACTERS = 50_000
MAX_EVIDENCE_SEQUENCE = 32
MAX_UNEXPECTED_FRAGMENTS = 8
MAX_UNEXPECTED_FRAGMENT_CHARACTERS = 80

Verdict: TypeAlias = Literal["MATCHED", "DEVIATED"]

_SECTION_KEYWORD = re.compile(
    r"^(?:"
    r"intro|verse|pre[\s_-]?chorus|chorus|refrain|hook|bridge|"
    r"interlude|solo|outro|instrumental(?:\s+break)?|spoken|rap|"
    r"前奏|主歌|预副歌|副歌|钩子|桥段|间奏|独奏|尾声|尾奏|器乐段|说唱|口白"
    r")"
    r"(?:\s*(?:\d+|[ivx]+|一|二|三|四|五|六|七|八|九|十|final|reprise))?"
    r"\s*[:：]?$",
    re.IGNORECASE,
)
_LEADING_WRAPPED_TAG = re.compile(
    r"^\s*(?:\[(?P<square>[^\]\n]{1,80})\]|【(?P<cjk>[^】\n]{1,80})】)\s*"
)


class LyricsFidelityInputError(ValueError):
    """The supplied evidence cannot be compared safely within fixed bounds."""


@dataclass(frozen=True)
class TimestampedLyricSegment:
    """Minimal typed form of one provider timestamped lyric entry."""

    word: str


@dataclass(frozen=True)
class LyricOccurrenceDelta:
    """Auditable occurrence-count difference for one approved lyric line."""

    lyric: str
    normalized: str
    expected_count: int
    actual_count: int
    difference: int


@dataclass(frozen=True)
class ReorderEvidence:
    """Evidence that recognized approved lines appeared out of order."""

    detected: bool
    matched_ignoring_order: int
    matched_in_order: int
    out_of_order_occurrences: int
    detected_sequence: tuple[str, ...]
    sequence_truncated: bool


@dataclass(frozen=True)
class LyricsFidelityResult:
    """Exact, reproducible comparison result suitable for persistence."""

    verdict: Verdict
    algorithm: str
    approved_occurrences: int
    detected_occurrences: int
    matched_occurrences: int
    matched_coverage: float
    ordered_matched_occurrences: int
    order_coverage: float
    missing_occurrences: tuple[LyricOccurrenceDelta, ...]
    extra_repeats: tuple[LyricOccurrenceDelta, ...]
    reorder_evidence: ReorderEvidence
    unexpected_normalized_characters: int
    unexpected_fragments: tuple[str, ...]
    approved_normalized_sha256: str
    actual_normalized_sha256: str
    evidence_boundary: str

    @property
    def status(self) -> Verdict:
        """Compatibility name for persistence models that call this a status."""

        return self.verdict

    @property
    def requested_lines(self) -> int:
        return self.approved_occurrences

    @property
    def actual_lines(self) -> int:
        return self.detected_occurrences

    @property
    def ordered_match_count(self) -> int:
        return self.ordered_matched_occurrences

    @property
    def coverage(self) -> float:
        """Conservative fidelity coverage: exact occurrences in correct order."""

        return self.order_coverage

    @property
    def missing_count(self) -> int:
        return sum(item.difference for item in self.missing_occurrences)

    @property
    def extra_count(self) -> int:
        return sum(item.difference for item in self.extra_repeats)

    @property
    def reordered_count(self) -> int:
        return self.reorder_evidence.out_of_order_occurrences

    @property
    def issues(self) -> tuple[str, ...]:
        """Stable machine-readable reasons for a ``DEVIATED`` verdict."""

        issues: list[str] = []
        if self.missing_count:
            issues.append("missing_approved_lyric_occurrences")
        if self.extra_count:
            issues.append("extra_repeated_lyric_occurrences")
        if self.reordered_count:
            issues.append("approved_lyric_occurrences_reordered")
        if self.unexpected_normalized_characters:
            issues.append("unapproved_sung_content_detected")
        return tuple(issues)


AlignedSegmentInput: TypeAlias = (
    str | Mapping[str, object] | TimestampedLyricSegment
)


def _looks_like_structure_label(value: str) -> bool:
    return bool(_SECTION_KEYWORD.fullmatch(value.strip()))


def _remove_structure_markup(line: str) -> str:
    """Remove a standalone or leading bracketed section tag from one line."""

    value = line.strip()
    wrapped = _LEADING_WRAPPED_TAG.match(value)
    if wrapped is not None:
        label = next(item for item in wrapped.groupdict().values() if item is not None)
        if _looks_like_structure_label(label):
            return value[wrapped.end() :].strip()
    if _looks_like_structure_label(value):
        return ""
    return value


def normalize_lyric_text(value: str) -> str:
    """Return case-insensitive letters/numbers, without punctuation or spacing."""

    normalized = unicodedata.normalize("NFKC", value).casefold()
    return "".join(
        character
        for character in normalized
        if unicodedata.category(character)[:1] in {"L", "N"}
    )


def _approved_lines(approved_lyrics: str) -> tuple[tuple[str, str], ...]:
    if not isinstance(approved_lyrics, str):
        raise LyricsFidelityInputError("approved lyrics must be text")
    if len(approved_lyrics) > MAX_APPROVED_CHARACTERS:
        raise LyricsFidelityInputError(
            f"approved lyrics exceed {MAX_APPROVED_CHARACTERS} characters"
        )

    result: list[tuple[str, str]] = []
    for raw_line in approved_lyrics.splitlines():
        display = _remove_structure_markup(raw_line)
        normalized = normalize_lyric_text(display)
        if not normalized:
            continue
        result.append((display, normalized))
        if len(result) > MAX_APPROVED_LINES:
            raise LyricsFidelityInputError(
                f"approved lyrics exceed {MAX_APPROVED_LINES} lyric lines"
            )
    if not result:
        raise LyricsFidelityInputError("approved lyrics contain no lyric text")
    return tuple(result)


def _segment_text(segment: AlignedSegmentInput, index: int) -> str:
    if isinstance(segment, str):
        return segment
    if isinstance(segment, TimestampedLyricSegment):
        return segment.word
    if isinstance(segment, Mapping):
        value = segment.get("word")
        if isinstance(value, str):
            return value
        raise LyricsFidelityInputError(
            f"aligned segment {index} must contain a text 'word' field"
        )
    raise LyricsFidelityInputError(
        f"aligned segment {index} must be text, a mapping, or TimestampedLyricSegment"
    )


def _actual_text(aligned_segments: Iterable[AlignedSegmentInput]) -> str:
    if isinstance(aligned_segments, (str, bytes)):
        raise LyricsFidelityInputError("aligned segments must be an iterable of entries")

    normalized_parts: list[str] = []
    normalized_length = 0
    for index, segment in enumerate(aligned_segments):
        if index >= MAX_ALIGNED_SEGMENTS:
            raise LyricsFidelityInputError(
                f"aligned lyrics exceed {MAX_ALIGNED_SEGMENTS} segments"
            )
        text = _segment_text(segment, index)
        if len(text) > MAX_SEGMENT_CHARACTERS:
            raise LyricsFidelityInputError(
                f"aligned segment {index} exceeds {MAX_SEGMENT_CHARACTERS} characters"
            )
        # A provider entry may contain a section label and lyric on separate
        # lines.  Treat each physical line independently before concatenating.
        for raw_line in text.splitlines() or (text,):
            normalized = normalize_lyric_text(_remove_structure_markup(raw_line))
            if not normalized:
                continue
            normalized_length += len(normalized)
            if normalized_length > MAX_ACTUAL_CHARACTERS:
                raise LyricsFidelityInputError(
                    f"aligned lyrics exceed {MAX_ACTUAL_CHARACTERS} normalized characters"
                )
            normalized_parts.append(normalized)
    return "".join(normalized_parts)


def _recover_occurrences(
    actual: str,
    approved_normalized_lines: tuple[str, ...],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Recover exact approved lines and unmatched chunks from provider text."""

    by_first_character: dict[str, list[tuple[str, int]]] = {}
    for first_index, line in enumerate(dict.fromkeys(approved_normalized_lines)):
        by_first_character.setdefault(line[0], []).append((line, first_index))
    for candidates in by_first_character.values():
        candidates.sort(key=lambda item: (-len(item[0]), item[1]))

    detected: list[str] = []
    unexpected: list[str] = []
    pending_unexpected: list[str] = []

    def flush_unexpected() -> None:
        if not pending_unexpected:
            return
        unexpected.append("".join(pending_unexpected))
        pending_unexpected.clear()

    cursor = 0
    while cursor < len(actual):
        match: str | None = None
        for candidate, _first_index in by_first_character.get(actual[cursor], ()):
            if actual.startswith(candidate, cursor):
                match = candidate
                break
        if match is None:
            pending_unexpected.append(actual[cursor])
            cursor += 1
            continue
        flush_unexpected()
        detected.append(match)
        cursor += len(match)
    flush_unexpected()
    return tuple(detected), tuple(unexpected)


def _lcs_length(left: tuple[str, ...], right: tuple[str, ...]) -> int:
    """Return exact longest-common-subsequence length using bounded memory."""

    if len(right) > len(left):
        left, right = right, left
    previous = [0] * (len(right) + 1)
    for left_value in left:
        current = [0]
        for index, right_value in enumerate(right, start=1):
            if left_value == right_value:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(current[-1], previous[index]))
        previous = current
    return previous[-1]


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def evaluate_lyrics_fidelity(
    approved_lyrics: str,
    aligned_segments: Iterable[AlignedSegmentInput],
) -> LyricsFidelityResult:
    """Compare approved lyrics with a provider's timestamp-aligned lyric text.

    ``matched_coverage`` ignores order but preserves line occurrence counts.
    ``order_coverage`` is the line-occurrence LCS coverage.  A ``MATCHED``
    verdict requires exact counts, exact order, and no additional normalized
    sung content.
    """

    approved = _approved_lines(approved_lyrics)
    expected_sequence = tuple(normalized for _display, normalized in approved)
    actual = _actual_text(aligned_segments)
    detected_sequence, unexpected_chunks = _recover_occurrences(
        actual,
        expected_sequence,
    )

    expected_counts = Counter(expected_sequence)
    actual_counts = Counter(detected_sequence)
    matched_occurrences = sum(
        min(expected_count, actual_counts[normalized])
        for normalized, expected_count in expected_counts.items()
    )
    ordered_matched_occurrences = _lcs_length(expected_sequence, detected_sequence)
    approved_occurrences = len(expected_sequence)

    display_by_normalized: dict[str, str] = {}
    for display, normalized in approved:
        display_by_normalized.setdefault(normalized, display)

    missing: list[LyricOccurrenceDelta] = []
    extras: list[LyricOccurrenceDelta] = []
    for normalized in dict.fromkeys(expected_sequence):
        expected_count = expected_counts[normalized]
        actual_count = actual_counts[normalized]
        if expected_count > actual_count:
            missing.append(
                LyricOccurrenceDelta(
                    lyric=display_by_normalized[normalized],
                    normalized=normalized,
                    expected_count=expected_count,
                    actual_count=actual_count,
                    difference=expected_count - actual_count,
                )
            )
        elif actual_count > expected_count:
            extras.append(
                LyricOccurrenceDelta(
                    lyric=display_by_normalized[normalized],
                    normalized=normalized,
                    expected_count=expected_count,
                    actual_count=actual_count,
                    difference=actual_count - expected_count,
                )
            )

    out_of_order_occurrences = max(
        matched_occurrences - ordered_matched_occurrences,
        0,
    )
    detected_display_sequence = tuple(
        display_by_normalized[normalized]
        for normalized in detected_sequence[:MAX_EVIDENCE_SEQUENCE]
    )
    unexpected_characters = sum(len(fragment) for fragment in unexpected_chunks)
    unexpected_fragments = tuple(
        fragment[:MAX_UNEXPECTED_FRAGMENT_CHARACTERS]
        for fragment in unexpected_chunks[:MAX_UNEXPECTED_FRAGMENTS]
    )

    exact = (
        matched_occurrences == approved_occurrences
        and ordered_matched_occurrences == approved_occurrences
        and len(detected_sequence) == approved_occurrences
        and unexpected_characters == 0
    )
    return LyricsFidelityResult(
        verdict="MATCHED" if exact else "DEVIATED",
        algorithm=ALGORITHM,
        approved_occurrences=approved_occurrences,
        detected_occurrences=len(detected_sequence),
        matched_occurrences=matched_occurrences,
        matched_coverage=matched_occurrences / approved_occurrences,
        ordered_matched_occurrences=ordered_matched_occurrences,
        order_coverage=ordered_matched_occurrences / approved_occurrences,
        missing_occurrences=tuple(missing),
        extra_repeats=tuple(extras),
        reorder_evidence=ReorderEvidence(
            detected=out_of_order_occurrences > 0,
            matched_ignoring_order=matched_occurrences,
            matched_in_order=ordered_matched_occurrences,
            out_of_order_occurrences=out_of_order_occurrences,
            detected_sequence=detected_display_sequence,
            sequence_truncated=len(detected_sequence) > MAX_EVIDENCE_SEQUENCE,
        ),
        unexpected_normalized_characters=unexpected_characters,
        unexpected_fragments=unexpected_fragments,
        approved_normalized_sha256=_sha256("\n".join(expected_sequence)),
        actual_normalized_sha256=_sha256(actual),
        evidence_boundary=(
            "Exact normalized text and occurrence-order comparison only; "
            "does not assess pronunciation, musical quality, aesthetics, or provider scores."
        ),
    )


def compare_suno_lyrics(
    approved_text: str,
    actual_segments: Iterable[AlignedSegmentInput],
) -> LyricsFidelityResult:
    """Provider-named facade used by the Suno integration layer."""

    return evaluate_lyrics_fidelity(approved_text, actual_segments)

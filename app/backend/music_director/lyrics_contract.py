"""Deterministic contract for user-supplied lyrics.

``lyrics_seed`` is intentionally a friendly free-text field.  In practice it may
contain a title, section labels, separators, and an author's note in addition to
the words that should actually be sung.  This module turns that text into one
canonical, provider-independent contract before any Agent is allowed to edit it.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import re
from typing import Iterable


_WRAPPED_SECTION = re.compile(
    r"^(?:\[(?P<square>[^\]\n]{1,40})\]|【(?P<cjk>[^】\n]{1,40})】)$"
)
_PLAIN_SECTION = re.compile(
    r"^(?:"
    r"(?:(?:final|rap)\s+)?"
    r"(?:intro|verse|pre[\s_-]?chorus|chorus|refrain|hook|bridge|interlude|solo|outro|instrumental|spoken)"
    r"(?:\s*(?:\d+|[ivx]+|final|reprise))?"
    r"|(?:前奏|主歌|预副歌|副歌|钩子|桥段|间奏|独奏|尾声|尾奏|器乐段|说唱|口白)"
    r"(?:[一二三四五六七八九十0-9]*)"
    r")\s*[:：]?$",
    re.IGNORECASE,
)
_NOTE_START = re.compile(r"^(?:注|备注|说明|创作说明|编者按|note)\s*[:：]", re.IGNORECASE)
_SEPARATOR = re.compile(r"^[\-—–_=·•]{2,}.*[\-—–_=·•]{2,}$")
_LEADING_CONTEXT = re.compile(r"^[\-—–]{1,3}[^\-—–\s].+")
_MARKED_TITLE = re.compile(r"^(?:《[^》\n]{1,120}》|「[^」\n]{1,120}」|『[^』\n]{1,120}』)$")
_PROVIDER_ROLE_PREFIX = re.compile(
    r"^\s*(?P<label>男(?:声|生)?|女(?:声|生)?|男性|女性|male|female|m|f)"
    r"\s*[:：]\s*(?P<text>.*)$",
    re.IGNORECASE,
)
_LYRIC_EDIT_MARKER = re.compile(
    r'^(?:“(?P<cjk_double>[^“”\n]{3,500})”|'
    r'「(?P<cjk_corner>[^「」\n]{3,500})」|'
    r'『(?P<cjk_white>[^『』\n]{3,500})』|'
    r'"(?P<ascii>[^"]{3,500})")$'
)


@dataclass(frozen=True)
class ParsedLyricStanza:
    name: str
    lines: tuple[str, ...]


@dataclass(frozen=True)
class ParsedLyricsSeed:
    stanzas: tuple[ParsedLyricStanza, ...]
    lyric_lines: tuple[str, ...]
    is_complete: bool
    raw_sha256_source: str
    title_lines: tuple[str, ...] = ()
    section_labels: tuple[str, ...] = ()
    separator_lines: tuple[str, ...] = ()
    note_lines: tuple[str, ...] = ()
    context_lines: tuple[str, ...] = ()

    @property
    def expected_origin(self) -> str:
        if not self.lyric_lines:
            return "agent_original"
        # A source is not made "complete" by crossing a house-style stanza or
        # line threshold.  If the sung text contains only supplied lines its
        # provenance is user_provided; additions are evaluated against the
        # actual output by lyric_contract_failures.
        return "user_provided"


@dataclass(frozen=True)
class ProviderLyricLine:
    """One source lyric line after provider-safe performance-label handling.

    A speaker label is useful direction for a vocalist, but it is not lyric
    content.  The source line remains unchanged elsewhere; this value is only
    used while compiling a provider payload.
    """

    source: str
    text: str
    role: str | None = None


def lyric_edit_marker_text(line: str) -> str | None:
    """Return the instruction from a standalone quoted lyric edit marker."""

    match = _LYRIC_EDIT_MARKER.fullmatch(line.strip())
    if match is None:
        return None
    return next(value.strip() for value in match.groupdict().values() if value)


def lyric_edit_directives(template: str) -> tuple[str, ...]:
    """Validate and extract local lyric edit instructions from a template."""

    directives = tuple(
        directive
        for line in template.splitlines()
        if (directive := lyric_edit_marker_text(line)) is not None
    )
    if not directives:
        raise ValueError(
            "lyrics_edit_template must contain at least one standalone quoted instruction line"
        )
    return directives


def normalize_provider_lyric_line(line: str) -> ProviderLyricLine:
    """Remove a conservative, line-leading speaker label from provider text.

    This deliberately does not touch ordinary lyric colons (for example
    ``月光：照进窗台``), and it only recognizes labels that are unambiguous
    vocal directions.  Role semantics are returned separately for prompt/style
    compilation.
    """

    source = line.strip()
    match = _PROVIDER_ROLE_PREFIX.match(source)
    if match is None:
        return ProviderLyricLine(source=source, text=source)
    label = match.group("label").casefold()
    role = "male" if label in {"男", "男声", "男生", "男性", "male", "m"} else "female"
    return ProviderLyricLine(
        source=source,
        text=match.group("text").strip(),
        role=role,
    )


def provider_lyric_lines(lines: Iterable[str]) -> tuple[str, ...]:
    """Return non-empty lyric words suitable for a music provider payload."""

    return tuple(
        parsed.text
        for line in lines
        if (parsed := normalize_provider_lyric_line(line)).text
    )


def provider_vocal_roles(lines: Iterable[str]) -> tuple[str, ...]:
    """Return stable, de-duplicated role names found in source lyric lines."""

    roles: list[str] = []
    for line in lines:
        role = normalize_provider_lyric_line(line).role
        if role is not None and role not in roles:
            roles.append(role)
    return tuple(roles)


def provider_vocal_role_instruction(lines: Iterable[str]) -> str | None:
    """Compile role labels into a performance instruction, never lyric text."""

    roles = provider_vocal_roles(lines)
    if roles == ("male", "female") or roles == ("female", "male"):
        return "alternate male and female lead vocals by the source line roles; never sing role labels"
    if roles == ("male",):
        return "use a male lead vocal; never sing the source role label"
    if roles == ("female",):
        return "use a female lead vocal; never sing the source role label"
    return None


def _normalized_label(value: str) -> str:
    return re.sub(r"[\s_-]+", " ", value.strip().rstrip(":：")).casefold()


def _section_name(line: str, allowed_section_labels: set[str] | None = None) -> str | None:
    stripped = line.strip()
    wrapped = _WRAPPED_SECTION.fullmatch(stripped)
    if wrapped:
        value = next(value.strip() for value in wrapped.groupdict().values() if value)
        if _PLAIN_SECTION.fullmatch(value) or (
            allowed_section_labels is not None
            and _normalized_label(value) in allowed_section_labels
        ):
            return value
        return None
    if _PLAIN_SECTION.fullmatch(stripped):
        return stripped.rstrip(":：").strip()
    return None


def _is_metadata_line(line: str) -> bool:
    stripped = line.strip()
    return bool(_NOTE_START.match(stripped) or _SEPARATOR.fullmatch(stripped))


def _title_key(value: str) -> str:
    return re.sub(
        r"\s+",
        "",
        value.strip().strip("《》「」『』【】[]()（）\"'“”‘’"),
    ).casefold()


def _is_title_line(line: str, project_title: str | None) -> bool:
    if _MARKED_TITLE.fullmatch(line.strip()):
        return True
    return bool(project_title and _title_key(line) == _title_key(project_title))


def parse_lyrics_seed(
    seed: str,
    *,
    project_title: str | None = None,
    allowed_section_labels: Iterable[str] | None = None,
) -> ParsedLyricsSeed:
    """Extract sung lines and stanzas without treating labels or notes as lyrics.

    Explicit section labels take precedence.  When the user supplies plain text
    without labels, blank-line-separated paragraphs remain usable as stanzas.
    """

    raw_lines = seed.splitlines()
    allowed_labels = (
        {_normalized_label(label) for label in allowed_section_labels}
        if allowed_section_labels is not None
        else None
    )
    has_explicit_sections = any(
        _section_name(line, allowed_labels) is not None for line in raw_lines
    )
    stanzas: list[ParsedLyricStanza] = []
    title_lines: list[str] = []
    section_labels: list[str] = []
    separator_lines: list[str] = []
    note_lines: list[str] = []
    context_lines: list[str] = []

    if has_explicit_sections:
        current_name: str | None = None
        current_lines: list[str] = []
        note_mode = False

        def flush() -> None:
            nonlocal current_lines
            if current_name is not None and current_lines:
                stanzas.append(ParsedLyricStanza(current_name, tuple(current_lines)))
            current_lines = []

        for raw_line in raw_lines:
            line = raw_line.strip()
            if not line:
                continue
            section = _section_name(line, allowed_labels)
            if section is not None:
                flush()
                current_name = section
                section_labels.append(line)
                note_mode = False
                continue
            if _NOTE_START.match(line):
                flush()
                note_mode = True
                note_lines.append(line)
                continue
            if note_mode:
                note_lines.append(line)
                continue
            if _SEPARATOR.fullmatch(line):
                separator_lines.append(line)
                continue
            if current_name is None and _is_title_line(line, project_title):
                title_lines.append(line)
                continue
            if current_name is None and _LEADING_CONTEXT.match(line):
                context_lines.append(line)
                continue
            if current_name is None:
                current_name = "Unlabeled Opening"
            current_lines.append(line)
        flush()
    else:
        current_lines: list[str] = []
        note_mode = False

        def flush_plain() -> None:
            nonlocal current_lines
            if current_lines:
                stanzas.append(
                    ParsedLyricStanza(
                        name=f"User Stanza {len(stanzas) + 1}",
                        lines=tuple(current_lines),
                    )
                )
            current_lines = []

        for raw_line in raw_lines:
            line = raw_line.strip()
            if not line:
                flush_plain()
                continue
            if _NOTE_START.match(line):
                flush_plain()
                note_mode = True
                note_lines.append(line)
                continue
            if note_mode:
                note_lines.append(line)
                continue
            if _SEPARATOR.fullmatch(line):
                flush_plain()
                separator_lines.append(line)
                continue
            if not stanzas and not current_lines and _is_title_line(line, project_title):
                title_lines.append(line)
                continue
            if not stanzas and not current_lines and title_lines and _LEADING_CONTEXT.match(line):
                context_lines.append(line)
                continue
            current_lines.append(line)
        flush_plain()

    lyric_lines = tuple(line for stanza in stanzas for line in stanza.lines)
    return ParsedLyricsSeed(
        stanzas=tuple(stanzas),
        lyric_lines=lyric_lines,
        # Legacy field name retained for persisted/API compatibility.  It now
        # means that the parser found at least one actual sung line, not that a
        # fixed pop-song form or minimum line count was satisfied.
        is_complete=bool(lyric_lines),
        raw_sha256_source=hashlib.sha256(seed.encode("utf-8")).hexdigest(),
        title_lines=tuple(title_lines),
        section_labels=tuple(section_labels),
        separator_lines=tuple(separator_lines),
        note_lines=tuple(note_lines),
        context_lines=tuple(context_lines),
    )


def normalized_lyric_lines(lines: Iterable[str]) -> tuple[str, ...]:
    return tuple(line.strip() for line in lines if line.strip())


def lyric_contract_failures(
    parsed: ParsedLyricsSeed,
    actual_lines: Iterable[str],
    *,
    actual_origin: str,
) -> list[str]:
    """Return stable failure codes for a SongPlan or provider lyric payload."""

    actual = normalized_lyric_lines(actual_lines)
    expected = parsed.lyric_lines
    failures: list[str] = []

    expected_counts = Counter(expected)
    actual_counts = Counter(actual)
    if any(actual_counts[line] < count for line, count in expected_counts.items()):
        failures.append("supplied_lyric_line_not_preserved")

    cursor = 0
    for line in actual:
        if cursor < len(expected) and line == expected[cursor]:
            cursor += 1
    if cursor != len(expected) and "supplied_lyric_line_not_preserved" not in failures:
        failures.append("supplied_lyric_order_changed")

    if not expected:
        expected_origin = "agent_original"
    elif all(line in expected_counts for line in actual):
        expected_origin = "user_provided"
    else:
        expected_origin = "mixed"
    if actual_origin != expected_origin:
        failures.append("lyrics_seed_origin_mismatch")
    return failures

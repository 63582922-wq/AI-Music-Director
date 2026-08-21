from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable

from .duration_policy import build_generation_duration_plan
from .lyrics_contract import parse_lyrics_seed
from .models import CreateProjectRequest, DirectionOutputs


class QualityGateError(ValueError):
    def __init__(self, failures: list[str]):
        self.failures = failures
        super().__init__("; ".join(failures))


def exact_lyrics_contract_failures(
    parsed,
    actual_lines: Iterable[str],
    *,
    actual_origin: str,
) -> list[str]:
    """Validate exact fidelity without guessing completeness from song form.

    One supplied line can be the complete work the user intends.  Origin is
    therefore derived from whether the output added new sung text, never from
    a fixed stanza or line-count threshold.
    """

    actual = tuple(line.strip() for line in actual_lines if line.strip())
    expected = tuple(parsed.lyric_lines)
    expected_counts = Counter(expected)
    actual_counts = Counter(actual)
    failures: list[str] = []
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


_ARTIST_IDENTITY_PATTERNS = (
    re.compile(r"\bin the style of\s+[a-z0-9][^,.;\n]{1,60}", re.IGNORECASE),
    re.compile(r"\bsounds? exactly like\s+[a-z0-9]", re.IGNORECASE),
    re.compile(
        r"\bimitat(?:e|es|ed|ing)\s+(?:the\s+)?(?:voice|vocal|sound|style|identity)\s+of\s+",
        re.IGNORECASE,
    ),
    re.compile(r"(?:模仿|复刻)(?:某?位?)?(?:在世)?(?:艺术家|艺人|歌手|乐队|音乐人|作曲家|制作人)"),
    re.compile(r"(?:模仿|复刻)[^，。；;\n]{1,24}(?:的|之)(?:个人)?(?:风格|声线|声音身份)"),
)

# Provider prompts may describe the musical properties behind a reference, but must
# not ask a model to reproduce a named film, game, album, song, or other existing
# work.  Keep this deliberately narrower than a general proper-name detector so
# ordinary acoustic language such as "reminiscent of distant thunder" remains valid.
_NAMED_EXISTING_WORK_PATTERNS = (
    re.compile(
        r"(?:《[^》\n]{1,80}》|[「『][^」』\n]{1,80}[」』])"
        r"[^，。；;\n]{0,20}(?:风格|式|同款|配乐|原声|主题曲|旋律|氛围)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:模仿|复刻|仿照|照着|致敬|参考|基于|类似于?|像)"
        r"[^，。；;\n]{0,16}(?:《[^》\n]{1,80}》|[「『][^」』\n]{1,80}[」』])",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?i:reminiscent\s+of|inspired\s+by|based\s+on|modeled\s+after|"
        r"similar\s+to|like)\s+(?i:the\s+)?"
        r"(?:[\"'“‘][^\"'”’\n]{1,100}[\"'”’]|"
        r"[A-Z][\w'’:-]*(?:\s+(?:(?i:of|the|and|a|an)|[A-Z][\w'’:-]*)){0,9})",
    ),
    re.compile(
        r"\b(?i:score|soundtrack|theme|song|track)\s+(?i:of|from)\s+(?i:the\s+)?"
        r"(?:[\"'“‘][^\"'”’\n]{1,100}[\"'”’]|"
        r"[A-Z][\w'’:-]*(?:\s+(?:(?i:of|the|and|a|an)|[A-Z][\w'’:-]*)){0,9})",
    ),
    re.compile(
        r"\b(?i:existing|copyrighted)\s+"
        r"(?:[\"'“‘][^\"'”’\n]{1,100}[\"'”’]|"
        r"[A-Z][\w'’:-]*(?:\s+(?:(?i:of|the|and|a|an)|[A-Z][\w'’:-]*)){0,9})"
        r"\s+(?:(?i:film|game|album)\s+)?(?i:score|soundtrack|theme|song|track)\b",
    ),
)

_LEXICAL_EXAMPLE_CONTEXT = re.compile(
    r"\b(?:words?|terms?|vowels?|syllables?|consonants?|phonemes?|"
    r"pronunciation|pronounced|open\s+sounds?)\b[^.\n]{0,64}$",
    re.IGNORECASE,
)
_WORK_REFERENCE_CONTEXT = re.compile(
    r"\b(?:song|track|theme|score|soundtrack|album|film|movie|game|work|title)\b",
    re.IGNORECASE,
)
_LOWERCASE_LEXICAL_EXAMPLE = re.compile(
    r"(?i:like)\s+[\"'\u201c\u2018]([a-z][a-z'\u2019-]{0,31})[\"'\u201d\u2019]$"
)

_CJK_CHARACTER = re.compile(r"[\u3400-\u9fff]")
_WORD = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9']+")
_EMPTY_ABSTRACTION_TERMS = {
    "爱",
    "希望",
    "梦想",
    "未来",
    "永远",
    "勇敢",
    "自由",
    "光芒",
    "奇迹",
    "心",
    "love",
    "hope",
    "dream",
    "future",
    "forever",
    "brave",
    "freedom",
    "light",
    "miracle",
    "heart",
}


def contains_artist_identity_imitation(text: str) -> bool:
    """Detect artist-identity imitation without flagging ordinary acoustic descriptions."""

    return any(pattern.search(text) for pattern in _ARTIST_IDENTITY_PATTERNS)


_TRUSTED_SOURCE_CONTEXT = re.compile(
    r"(?:用户|作者|本人)[^，。；;\n]{0,12}(?:提供|输入|提交|上传|自有|原创)|"
    r"(?:歌词|文本|素材|种子)[^，。；;\n]{0,12}(?:提供|输入|提交|上传)|"
    r"(?:提供|输入|提交|上传|自有|原创)[^，。；;\n]{0,12}(?:歌词|文本|素材|种子)|"
    r"(?:歌词种子|种子歌词|歌词素材|歌词原稿)|"
    r"(?:user[-\s]+(?:provided|supplied|submitted|uploaded|owned)|"
    r"provided\s+by\s+the\s+user|provided\s+(?:source\s+)?lyrics|"
    r"lyric\s+seed|source\s+lyrics|lyrics\s+material)",
    re.IGNORECASE,
)
_IMITATION_OR_STYLE_CONTEXT = re.compile(
    r"(?:模仿|复刻|仿照|照着|致敬|同款|风格|配乐|原声|主题曲|旋律|氛围)|"
    r"(?:in\s+the\s+style\s+of|sounds?\s+(?:exactly\s+)?like|"
    r"modeled\s+after)",
    re.IGNORECASE,
)
_NEGATED_IMITATION_CONTEXT = re.compile(
    r"(?:避免|不要|不得|禁止|不可|无需|非)[^,，。；;\n]{0,8}"
    r"(?:模仿|复刻|仿照|照着|致敬)|"
    r"(?:avoid|without|do\s+not|must\s+not|never)[^,.;\n]{0,16}"
    r"(?:imitat\w*|copy\w*|clone\w*)",
    re.IGNORECASE,
)


def _normalized_source_title(value: str) -> str:
    return value.strip().strip("《》「」『』\"'“”‘’").strip()


def _mask_user_source_title_provenance(
    text: str,
    trusted_source_titles: Iterable[str],
) -> str:
    """Mask only provenance uses of an exact user-supplied source title.

    A trusted title is not a blanket copyright bypass. If the nearby wording
    asks for imitation, style, melody, score or atmosphere transfer, the title
    remains visible to the existing-work guard and is blocked.
    """

    masked = text
    for raw_title in trusted_source_titles:
        title = _normalized_source_title(raw_title)
        if not title:
            continue
        quoted_forms = (
            f"《{title}》",
            f"「{title}」",
            f"『{title}』",
            f'"{title}"',
            f"“{title}”",
            f"'{title}'",
            f"‘{title}’",
        )
        for quoted in quoted_forms:
            start = 0
            while True:
                index = masked.find(quoted, start)
                if index < 0:
                    break
                # Rights/provenance grammar must be tied to this title mention,
                # not to unrelated words such as "melody" elsewhere in a long
                # provider paragraph.
                left = max(0, index - 32)
                right = min(len(masked), index + len(quoted) + 32)
                context = masked[left:right]
                positive_context = _NEGATED_IMITATION_CONTEXT.sub("", context)
                if (
                    _TRUSTED_SOURCE_CONTEXT.search(context)
                    and not _IMITATION_OR_STYLE_CONTEXT.search(positive_context)
                ):
                    replacement = "[user-supplied-source-title]"
                    masked = masked[:index] + replacement + masked[index + len(quoted) :]
                    start = index + len(replacement)
                else:
                    start = index + len(quoted)
    return masked


def contains_named_existing_work_reference(
    text: str,
    *,
    trusted_source_titles: Iterable[str] = (),
) -> bool:
    """Detect imitation-oriented references to named existing works.

    A source brief may contain such a reference for analysis.  This guard is meant
    for Agent outputs and the exact provider-bound payload after the reference has
    been translated into original musical attributes.
    """

    projected = _mask_user_source_title_provenance(text, trusted_source_titles)
    for pattern in _NAMED_EXISTING_WORK_PATTERNS:
        for match in pattern.finditer(projected):
            # A vocal-design note such as ``open sounds like 'light'`` is a
            # pronunciation example, not a request to reproduce a named work.
            # Keep the exemption deliberately narrow: one lowercase lexical
            # item, explicit language/phonetics context on the same line, and
            # no nearby song/work vocabulary.  Named titles and general
            # ``make the track like ...`` instructions remain blocked.
            matched_text = match.group(0)
            left_context = projected[max(0, match.start() - 96) : match.start()]
            if (
                _LOWERCASE_LEXICAL_EXAMPLE.fullmatch(matched_text)
                and _LEXICAL_EXAMPLE_CONTEXT.search(left_context)
                and not _WORK_REFERENCE_CONTEXT.search(left_context)
            ):
                continue
            return True
    return False


def _lyric_line_is_overdense(line: str) -> bool:
    """Use generous limits: this is a review guard, not a meter analyzer."""

    cjk_count = len(_CJK_CHARACTER.findall(line))
    word_count = len(_WORD.findall(line))
    return cjk_count > 30 or (cjk_count == 0 and word_count > 20)


def _lyric_line_is_empty_abstraction(line: str) -> bool:
    lowered = line.lower()
    matched = {term for term in _EMPTY_ABSTRACTION_TERMS if term in lowered}
    if len(matched) < 2:
        return False
    residue = lowered
    for term in matched:
        residue = residue.replace(term, "")
    residue = re.sub(
        r"[\s,.;:!?，。；：！？、'\"“”‘’\-—]+|"
        r"(?:我们|你们|他们|她们|我|你|他|她|的|了|在|让|会|要|都|去|向|把|是|与|和|一起)|"
        r"\b(?:we|you|they|i|the|a|an|is|are|and|with|our|my|your|to|in)\b",
        "",
        residue,
        flags=re.IGNORECASE,
    )
    return len(residue.strip()) <= 2


def _basic_lyric_risks(lines: list[str], hook: str) -> list[str]:
    failures: list[str] = []
    if not lines:
        return failures
    overdense_count = sum(_lyric_line_is_overdense(line) for line in lines)
    if overdense_count >= max(2, (len(lines) + 2) // 3):
        failures.append("vocal_song_lyrics_overdense")

    normalized_lines = [re.sub(r"\W+", "", line.lower()) for line in lines]
    unique_ratio = len(set(normalized_lines)) / len(normalized_lines)
    abstract_count = sum(_lyric_line_is_empty_abstraction(line) for line in lines)
    if abstract_count >= max(3, (len(lines) + 1) // 2) or (
        len(lines) >= 8 and unique_ratio < 0.25
    ):
        failures.append("vocal_song_lyrics_empty_abstraction_risk")

    if _lyric_line_is_overdense(hook):
        failures.append("vocal_song_hook_overdense")
    return failures


def validate_direction_outputs(
    request: CreateProjectRequest,
    outputs: DirectionOutputs,
    *,
    allow_legacy_provider_duration_plan: bool = False,
) -> None:
    """Validate a direction without silently changing its evidence contract.

    New Runs must always carry a provider-neutral duration plan. The opt-in
    compatibility flag exists only for revalidating immutable historical Runs
    whose stored plan predates that contract and fully records its old provider
    bounds. It must never be enabled while admitting newly generated outputs.
    """

    failures: list[str] = []
    required = {
        "creative_brief": outputs.creative_brief,
        "emotion_profile": outputs.emotion_profile,
        "music_dna": outputs.music_dna,
        "sound_plan": outputs.sound_plan,
        "generation_package": outputs.generation_package,
        "duration_plan": outputs.duration_plan,
    }
    failures.extend(f"missing_{name}" for name, value in required.items() if value is None)

    sections = outputs.arrangement
    if not sections:
        failures.append("missing_arrangement")
    # Arrangement timestamps are a creative plan, not a user-facing gate.  A
    # provider may infer final duration and a good Agent may intentionally use
    # pickup, silence, overlap or a non-exact ending.  The target remains in the
    # duration plan; small timing differences are handled by the adapter or the
    # next creative pass rather than forcing a corrective Run.

    duration_plan = outputs.duration_plan
    if duration_plan is not None:
        expected_duration_plan = build_generation_duration_plan(request, sections)
        if duration_plan.project_target_seconds != request.target_duration_seconds:
            failures.append("duration_plan_project_target_mismatch")
        if duration_plan.arrangement_seconds != expected_duration_plan.arrangement_seconds:
            failures.append("duration_plan_arrangement_mismatch")
        if duration_plan.section_count != len(sections):
            failures.append("duration_plan_section_count_mismatch")
        legacy_provider_snapshot = (
            allow_legacy_provider_duration_plan
            and duration_plan.provider is not None
            and duration_plan.model_id is not None
            and duration_plan.minimum_seconds is not None
            and duration_plan.maximum_seconds is not None
            and duration_plan.fits_single_generation is not None
            and duration_plan.provider_auto_duration_supported is not None
        )
        if legacy_provider_snapshot:
            if not (
                duration_plan.minimum_seconds
                <= duration_plan.recommended_seconds
                <= duration_plan.maximum_seconds
            ):
                failures.append("legacy_duration_plan_recommendation_out_of_bounds")
            if not (
                duration_plan.minimum_seconds
                <= duration_plan.preview_seconds
                <= duration_plan.maximum_seconds
            ):
                failures.append("legacy_duration_plan_preview_out_of_bounds")
        else:
            if duration_plan.recommended_seconds != expected_duration_plan.recommended_seconds:
                failures.append("duration_plan_recommendation_mismatch")
            if duration_plan.preview_seconds != expected_duration_plan.preview_seconds:
                failures.append("duration_plan_preview_mismatch")
            if duration_plan.planning_scope != "provider_neutral":
                failures.append("duration_plan_scope_mismatch")
            if any(
                value is not None
                for value in (
                    duration_plan.provider,
                    duration_plan.model_id,
                    duration_plan.minimum_seconds,
                    duration_plan.maximum_seconds,
                    duration_plan.fits_single_generation,
                    duration_plan.provider_auto_duration_supported,
                )
            ):
                failures.append("duration_plan_leaks_provider_capability")
            if duration_plan.rationale != expected_duration_plan.rationale:
                failures.append("duration_plan_rationale_mismatch")

    package = outputs.generation_package
    if package:
        if package.adapter_mode != "manual_only" or package.generation_status != "NOT_CONNECTED":
            failures.append("external_generation_boundary_changed")
        explicit_vocals = (
            request.creation_mode == "vocal_song"
            or request.vocals == "vocal"
            or request.vocal_preference != "agent_decides"
        )
        explicit_instrumental = (
            request.creation_mode == "instrumental_music"
            or request.vocals == "instrumental"
        )
        has_song_plan = outputs.song_plan is not None
        has_vocal_design = outputs.vocal_design is not None
        if explicit_vocals:
            expected_vocal_status = "required"
        elif explicit_instrumental:
            expected_vocal_status = "forbidden"
        elif has_song_plan and has_vocal_design:
            # When the user leaves vocals open, choosing a vocal work is an
            # Agent decision, not an invention that must be rejected.
            expected_vocal_status = "required"
        elif not has_song_plan and not has_vocal_design:
            # The Agent may deliberately choose instrumental or keep the role
            # open.  Both are internally coherent at direction stage.
            expected_vocal_status = package.vocal_status
        else:
            expected_vocal_status = "required"
        if package.vocal_status != expected_vocal_status:
            failures.append("generation_package_vocal_status_mismatch")
        expects_vocals = expected_vocal_status == "required"
        forbids_vocals = expected_vocal_status == "forbidden"
        if expects_vocals:
            if outputs.song_plan is None:
                failures.append("vocal_song_missing_song_plan")
            if outputs.vocal_design is None:
                failures.append("vocal_song_missing_vocal_design")
            if not package.lyric_content or not package.lyric_content.strip():
                failures.append("vocal_song_missing_lyric_content")
            if outputs.song_plan is not None:
                vocal_sections = [
                    section
                    for section in outputs.song_plan.sections
                    if section.section_type == "vocal"
                ]
                lyric_lines = [
                    line.strip()
                    for section in vocal_sections
                    for line in section.lyrics
                    if line.strip()
                ]
                if request.lyrics_language in {"中文", "英文", "中英文"}:
                    joined_lyrics = "\n".join(lyric_lines)
                    has_cjk = bool(re.search(r"[\u4e00-\u9fff]", joined_lyrics))
                    has_latin = bool(re.search(r"[A-Za-z]", joined_lyrics))
                    if (
                        (request.lyrics_language == "中文" and not has_cjk)
                        or (request.lyrics_language == "英文" and (not has_latin or has_cjk))
                        or (request.lyrics_language == "中英文" and not (has_cjk and has_latin))
                    ):
                        failures.append("song_plan_lyrics_language_mismatch")
                # Density, abstraction, section count and hook style are
                # aesthetic evidence for the Critic.  They are not hard
                # admission requirements for a creative direction.
                package_lines = parse_lyrics_seed(
                    package.lyric_content or "",
                    allowed_section_labels=(
                        section.name for section in outputs.song_plan.sections
                    ),
                ).lyric_lines
                if tuple(lyric_lines) != package_lines:
                    failures.append("generation_package_lyrics_mismatch_song_plan")
                if request.lyrics_seed and request.lyrics_fidelity == "preserve_exact":
                    parsed_seed = parse_lyrics_seed(
                        request.lyrics_seed,
                        project_title=request.title,
                    )
                    for failure in exact_lyrics_contract_failures(
                        parsed_seed,
                        lyric_lines,
                        actual_origin=outputs.song_plan.lyrics_origin,
                    ):
                        if failure not in failures:
                            failures.append(failure)
                    for failure in exact_lyrics_contract_failures(
                        parsed_seed,
                        package_lines,
                        actual_origin=outputs.song_plan.lyrics_origin,
                    ):
                        if failure not in failures:
                            failures.append(failure)
        if forbids_vocals:
            if package.lyric_direction or package.lyric_content:
                failures.append("instrumental_run_contains_lyrics")
            if outputs.song_plan is not None:
                failures.append("instrumental_run_contains_song_plan")
            if outputs.vocal_design is not None:
                failures.append("instrumental_run_contains_vocal_design")
        vocal_text = ""
        if outputs.vocal_design:
            vocal_text = "\n".join(
                [
                    outputs.vocal_design.voice_role,
                    outputs.vocal_design.character,
                    outputs.vocal_design.vocal_range,
                    outputs.vocal_design.delivery,
                    outputs.vocal_design.harmony_strategy,
                    *outputs.vocal_design.processing,
                    *outputs.vocal_design.pronunciation_notes,
                ]
            )
        combined_prompt = "\n".join(
            filter(
                None,
                [
                    package.prompt_zh,
                    package.prompt_en,
                    package.lyric_direction,
                    request.vocal_direction,
                    vocal_text,
                ],
            )
        )
        if contains_artist_identity_imitation(combined_prompt):
            failures.append("artist_identity_imitation_instruction")
        provider_reference_text = "\n".join(
            [
                combined_prompt,
                package.lyric_content or "",
                *package.negative_guidance,
                *package.structural_notes,
            ]
        )
        trusted_source_titles: list[str] = []
        if request.lyrics_seed:
            trusted_source_titles.extend(
                parse_lyrics_seed(
                    request.lyrics_seed,
                    project_title=request.title,
                ).title_lines
            )
        if contains_named_existing_work_reference(
            provider_reference_text,
            trusted_source_titles=trusted_source_titles,
        ):
            failures.append("named_existing_work_reference_instruction")

    if failures:
        raise QualityGateError(list(dict.fromkeys(failures)))

import pytest

from app.backend.music_director.suno_lyrics_fidelity import (
    MAX_ALIGNED_SEGMENTS,
    LyricsFidelityInputError,
    TimestampedLyricSegment,
    compare_suno_lyrics,
    evaluate_lyrics_fidelity,
)


APPROVED = """[Verse]
灯还亮着，房间空了一半
脚步声在走廊里缓慢回荡

[Chorus]
我站在空地上，学着重新站立
风穿过胸前，留下一个破洞
"""


def test_exact_sequence_matches_across_provider_segment_boundaries() -> None:
    result = evaluate_lyrics_fidelity(
        APPROVED,
        [
            {"word": "[Verse]"},
            {"word": "灯还亮着"},
            {"word": "，房间空了一半"},
            TimestampedLyricSegment(word="脚步声在走廊里缓慢回荡"),
            {"word": "我站在空地上，学着重新站立"},
            "风穿过胸前 留下一个破洞",
        ],
    )

    assert result.verdict == "MATCHED"
    assert result.matched_coverage == 1.0
    assert result.order_coverage == 1.0
    assert result.missing_occurrences == ()
    assert result.extra_repeats == ()
    assert result.reorder_evidence.detected is False
    assert result.unexpected_normalized_characters == 0
    assert result.status == "MATCHED"
    assert result.requested_lines == 4
    assert result.actual_lines == 4
    assert result.ordered_match_count == 4
    assert result.coverage == 1.0
    assert result.missing_count == 0
    assert result.extra_count == 0
    assert result.reordered_count == 0
    assert result.issues == ()


def test_missing_line_is_reported_by_occurrence_count() -> None:
    result = evaluate_lyrics_fidelity(
        APPROVED,
        [
            {"word": "灯还亮着，房间空了一半"},
            {"word": "我站在空地上，学着重新站立"},
            {"word": "风穿过胸前，留下一个破洞"},
        ],
    )

    assert result.verdict == "DEVIATED"
    assert result.matched_coverage == pytest.approx(0.75)
    assert result.order_coverage == pytest.approx(0.75)
    assert [(item.lyric, item.difference) for item in result.missing_occurrences] == [
        ("脚步声在走廊里缓慢回荡", 1)
    ]


def test_duplicate_chorus_counts_are_preserved_and_extra_repeat_is_visible() -> None:
    approved = """[Verse]
第一句
[Chorus]
别再回头
[Verse 2]
第二句
[Chorus]
别再回头
"""
    result = evaluate_lyrics_fidelity(
        approved,
        [
            {"word": "第一句"},
            {"word": "别再回头"},
            {"word": "第二句"},
            {"word": "别再回头"},
            {"word": "别再回头"},
        ],
    )

    assert result.verdict == "DEVIATED"
    assert result.matched_coverage == 1.0
    assert result.order_coverage == 1.0
    assert result.detected_occurrences == 5
    assert [(item.lyric, item.expected_count, item.actual_count, item.difference) for item in result.extra_repeats] == [
        ("别再回头", 2, 3, 1)
    ]


def test_reordered_lines_have_separate_content_and_order_coverage() -> None:
    result = evaluate_lyrics_fidelity(
        "[Verse]\n甲行\n乙行\n丙行",
        [{"word": "乙行"}, {"word": "甲行"}, {"word": "丙行"}],
    )

    assert result.verdict == "DEVIATED"
    assert result.matched_coverage == 1.0
    assert result.order_coverage == pytest.approx(2 / 3)
    assert result.reorder_evidence.detected is True
    assert result.reorder_evidence.out_of_order_occurrences == 1
    assert result.reorder_evidence.detected_sequence == ("乙行", "甲行", "丙行")
    assert result.reordered_count == 1
    assert result.issues == ("approved_lyric_occurrences_reordered",)


def test_unapproved_sung_content_prevents_a_match() -> None:
    result = evaluate_lyrics_fidelity(
        "[Verse]\n第一句\n第二句",
        [{"word": "第一句"}, {"word": "啦啦啦"}, {"word": "第二句"}],
    )

    assert result.verdict == "DEVIATED"
    assert result.matched_coverage == 1.0
    assert result.order_coverage == 1.0
    assert result.unexpected_normalized_characters == 3
    assert result.unexpected_fragments == ("啦啦啦",)


def test_normalization_removes_case_punctuation_spacing_and_leading_tag() -> None:
    result = evaluate_lyrics_fidelity(
        "[Verse] Hello, WORLD!\n【副歌】\n再 见。",
        [{"word": "hello world"}, {"word": "[Chorus] 再见"}],
    )

    assert result.verdict == "MATCHED"


def test_invalid_or_unbounded_evidence_fails_explicitly() -> None:
    with pytest.raises(LyricsFidelityInputError, match="no lyric text"):
        evaluate_lyrics_fidelity("[Verse]", [])

    with pytest.raises(LyricsFidelityInputError, match="text 'word'"):
        evaluate_lyrics_fidelity("一句", [{"startS": 0.0}])

    with pytest.raises(LyricsFidelityInputError, match="segments"):
        evaluate_lyrics_fidelity(
            "一句",
            ({"word": "一句"} for _ in range(MAX_ALIGNED_SEGMENTS + 1)),
        )


def test_provider_named_facade_uses_the_same_exact_algorithm() -> None:
    result = compare_suno_lyrics("[Verse]\n一句", [{"word": "一句"}])

    assert result.verdict == "MATCHED"
    assert result.algorithm == "exact-normalized-line-occurrence-lcs-v1"

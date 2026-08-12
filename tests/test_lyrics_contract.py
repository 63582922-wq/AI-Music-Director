from app.backend.music_director.lyrics_contract import (
    lyric_contract_failures,
    parse_lyrics_seed,
    provider_lyric_lines,
    provider_vocal_role_instruction,
)


def test_complete_lyrics_exclude_title_labels_separators_and_author_note() -> None:
    seed = """辞君帖》
——拟古风送别词

【主歌一】
三月柳絮未成雪 阶前苔色新
你折半枝青玉 系我旧衣襟

【副歌】
我辞江湖去 君向何处停
风起时 满城飞絮皆是故人名

【主歌二】
曾共剪烛听夜雨 砚池浮星子
笑说长安花事 不过十载迟

【副歌】
我辞江湖去 君向何处停
风起时 满城飞絮皆是故人名

——终——

注：标题、韵脚和创作说明都不是演唱歌词。
"""

    parsed = parse_lyrics_seed(seed, project_title="辞君帖")

    assert parsed.is_complete is True
    assert [stanza.name for stanza in parsed.stanzas] == ["主歌一", "副歌", "主歌二", "副歌"]
    assert parsed.lyric_lines == (
        "三月柳絮未成雪 阶前苔色新",
        "你折半枝青玉 系我旧衣襟",
        "我辞江湖去 君向何处停",
        "风起时 满城飞絮皆是故人名",
        "曾共剪烛听夜雨 砚池浮星子",
        "笑说长安花事 不过十载迟",
        "我辞江湖去 君向何处停",
        "风起时 满城飞絮皆是故人名",
    )
    assert "辞君帖》" not in parsed.lyric_lines
    assert all(not line.startswith("注：") for line in parsed.lyric_lines)
    assert parsed.title_lines == ("辞君帖》",)
    assert parsed.context_lines == ("——拟古风送别词",)
    assert len(parsed.section_labels) == 4
    assert parsed.separator_lines == ("——终——",)
    assert parsed.note_lines == ("注：标题、韵脚和创作说明都不是演唱歌词。",)


def test_complete_lyrics_require_exact_order_duplicates_and_no_agent_additions() -> None:
    parsed = parse_lyrics_seed(
        "【主歌】\n甲\n乙\n丙\n\n【副歌】\n丁\n戊\n丁\n\n【桥段】\n己\n庚\n辛"
    )

    assert lyric_contract_failures(
        parsed,
        parsed.lyric_lines,
        actual_origin="user_provided",
    ) == []
    assert lyric_contract_failures(
        parsed,
        (*parsed.lyric_lines, "模型擅自新增"),
        actual_origin="mixed",
    ) == []
    assert lyric_contract_failures(
        parsed,
        (*parsed.lyric_lines, "模型擅自新增"),
        actual_origin="user_provided",
    ) == ["lyrics_seed_origin_mismatch"]
    assert "supplied_lyric_line_not_preserved" in lyric_contract_failures(
        parsed,
        parsed.lyric_lines[:-1],
        actual_origin="user_provided",
    )
    reordered = list(parsed.lyric_lines)
    reordered[0], reordered[1] = reordered[1], reordered[0]
    assert lyric_contract_failures(
        parsed,
        reordered,
        actual_origin="user_provided",
    ) == ["supplied_lyric_order_changed"]


def test_short_seed_has_no_minimum_stanza_or_line_gate_and_preserves_order() -> None:
    parsed = parse_lyrics_seed("第一句\n第二句")

    assert parsed.is_complete is True
    assert lyric_contract_failures(
        parsed,
        ["原创开场", "第一句", "原创过渡", "第二句", "原创结尾"],
        actual_origin="mixed",
    ) == []
    assert lyric_contract_failures(
        parsed,
        ["第二句", "第一句", "原创结尾"],
        actual_origin="mixed",
    ) == ["supplied_lyric_order_changed"]


def test_speaker_labels_become_vocal_direction_and_are_not_sung() -> None:
    source_lines = ("男：别回头", "女: 我还在这里", "月光：照进窗台")

    assert provider_lyric_lines(source_lines) == (
        "别回头",
        "我还在这里",
        "月光：照进窗台",
    )
    assert provider_vocal_role_instruction(source_lines) == (
        "alternate male and female lead vocals by the source line roles; "
        "never sing role labels"
    )


def test_unlabeled_opening_before_first_section_remains_a_lyric() -> None:
    parsed = parse_lyrics_seed("这是真正第一句\n【副歌】\n这是副歌第一句")

    assert [stanza.name for stanza in parsed.stanzas] == ["Unlabeled Opening", "副歌"]
    assert parsed.lyric_lines == ("这是真正第一句", "这是副歌第一句")


def test_quoted_line_inside_section_cannot_hide_as_a_section_label() -> None:
    parsed = parse_lyrics_seed("【主歌】\n第一句\n「请别走」\n第三句")

    assert parsed.lyric_lines == ("第一句", "「请别走」", "第三句")
    assert parsed.section_labels == ("【主歌】",)


def test_marked_title_is_not_sung_when_plain_lyrics_have_no_section_labels() -> None:
    parsed = parse_lyrics_seed("《标题》\n第一句\n第二句")

    assert parsed.title_lines == ("《标题》",)
    assert parsed.lyric_lines == ("第一句", "第二句")


def test_title_and_note_only_are_not_promoted_to_fake_lyrics() -> None:
    parsed = parse_lyrics_seed("《标题》\n注：这里只是创作说明")

    assert parsed.title_lines == ("《标题》",)
    assert parsed.note_lines == ("注：这里只是创作说明",)
    assert parsed.lyric_lines == ()
    assert parsed.expected_origin == "agent_original"

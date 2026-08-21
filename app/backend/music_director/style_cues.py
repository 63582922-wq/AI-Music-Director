"""A small, explainable vocabulary for user-selected music style cues.

The catalogue intentionally describes listening outcomes and musical mechanisms,
not artists or works to imitate.  A selected cue is an explicit creative anchor:
it must remain visible in the plan and provider handoff, while explicit user
facts, rights boundaries, and the chosen creation mode still take precedence.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StyleCue:
    label: str
    family: str
    listening_goal: str
    musical_mechanisms: tuple[str, ...]
    avoid: str


_CUES: tuple[StyleCue, ...] = (
    StyleCue("华语叙事流行", "音乐语言", "清楚叙事、可记住的副歌与自然中文咬字", ("主歌保留口语叙事空间", "副歌以短句 Hook 集中记忆点", "节奏与和声服务歌词推进"), "不要把每段都写成泛化的大情绪。"),
    StyleCue("都市 R&B", "音乐语言", "松弛、亲密而有身体律动", ("用切分鼓组和弹性低频推动", "和声保留七和弦或色彩音但不堆砌", "人声留出呼吸、停顿与真假声层次"), "不要把律动压成模板化慢拍或模糊咬字。"),
    StyleCue("独立民谣", "音乐语言", "亲近、质朴，重视具体叙事与留白", ("以原声乐器或克制电声建立质感", "旋律以自然语句长度生长", "编曲逐段加入而不是全程铺满"), "不要把朴素误写成空泛、伤感的意象堆叠。"),
    StyleCue("乐队摇滚", "音乐语言", "明确推进、段落反差和释放", ("鼓与贝斯建立持续推进", "吉他或合成器在副歌抬升密度", "至少一次回撤后再释放"), "不要只有持续高能，没有段落呼吸。"),
    StyleCue("爵士灵感", "音乐语言", "有弹性、细腻的和声色彩与即兴感", ("使用有功能的扩展和弦或替代和声", "节奏保留 swing、反拍或轻微错位", "让独奏或回应句承担局部变化"), "不要用标签替代具体和声与节奏设计。"),
    StyleCue("国风意象", "音乐语言", "克制的东方旋律感与现代制作并存", ("选择少量五声音阶或传统音色作为动机", "以现代节拍和低频保持当代感", "让音色进入有段落职责"), "不要把古风符号堆成刻板装饰。"),
    StyleCue("嘻哈律动", "音乐语言", "鲜明节奏语言、低频重心与有弹性的说唱/演唱切换", ("鼓点与低频形成清晰 groove", "给 flow 或节奏型留出停顿", "用少量动机让副歌可以回归"), "不要把每一句都塞满，或用无意义的口号替代叙事。"),
    StyleCue("灵魂 / Neo-Soul", "音乐语言", "温暖的人声细节、细腻和声与松弛律动", ("使用有功能的色彩和声", "在鼓贝斯里保留微小的律动偏移", "用主唱、和声或回应句建立亲密感"), "不要把和声复杂度当作情感本身。"),
    StyleCue("电子氛围", "制作质感", "空间、纹理和渐变推动情绪", ("用合成器层次、滤波或空间尾音建立景深", "通过密度与频谱而不只靠音量做推进", "保留一个可辨识的动机"), "不要停留在没有方向的铺底。"),
    StyleCue("舞曲脉冲", "制作质感", "清晰节拍、张力积累与释放", ("建立稳定律动骨架", "用滤波、断拍或留白制造预期", "在回归段给出可感知的能量释放"), "不要把每个段落都维持同一强度。"),
    StyleCue("Lo-fi 卧室感", "制作质感", "近距离、温暖、略带颗粒的私密感", ("选择柔化鼓组和近场音色", "保留低动态细节与环境感", "让旋律或歌词仍保持清晰"), "不要用噪声和模糊感掩盖作品缺少内容。"),
    StyleCue("电影叙事", "叙事功能", "画面感、动机回归和镜头式转场", ("用一个主题动机连接段落", "在场景转换处改变音色、密度或和声位置", "为对白或画面留出空间"), "不要在没有叙事依据时强行做宏大配乐。"),
    StyleCue("游戏氛围", "叙事功能", "可循环、可分层、能服务状态变化", ("设计可独立循环的核心动机", "用层次增减表达状态而非只改音量", "避免结尾过度封闭"), "不要把游戏音乐一律做成战斗配乐。"),
    StyleCue("纯器乐留白", "聆听方式", "用旋律、音色与空间代替人声叙述", ("建立可复现的主旋律或节奏动机", "让音色层次承担情绪变化", "在段落间保留呼吸"), "不要因为没有歌词就失去发展和记忆点。"),
    StyleCue("原声质感", "制作质感", "自然乐器、近场细节与有呼吸的演奏感", ("选择原声吉他、钢琴、弦乐或手打乐器的清晰角色", "保留拨弦、踏板或呼吸等恰当细节", "让编曲以进入和退出而非堆叠推进"), "不要把原声质感做成没有动态的背景。"),
    StyleCue("复古合成器", "制作质感", "模拟合成器的色彩、脉冲与带年代感的空间", ("用稳定的 synth bass 或 arpeggio 建立脉冲", "选择有限的主音色形成身份", "用滤波和层次变化推进段落"), "不要同时堆叠过多复古音色而失去旋律重点。"),
    StyleCue("管弦张力", "制作质感", "层次推进、宽广空间与明确的情绪重心", ("让弦乐、铜管或打击乐各自承担段落职责", "以音域和织体扩张制造张力", "在关键处留出回撤再释放"), "不要无依据地一直宏大。"),
    StyleCue("极简制作", "制作质感", "少量材料、清晰重点与可感知的留白", ("限定核心乐器和动机数量", "用细微音色或节奏变化保持发展", "将留白作为结构动作"), "不要把极简误做成内容不足。"),
    StyleCue("克制叙述", "动态与情绪", "不说破的情绪、低声量的细节与延迟释放", ("主歌保持近距离和较低密度", "让关键句留出停顿", "只在必要处抬升音域或和声"), "不要用大词或过度爆发替代情绪。"),
    StyleCue("渐进推进", "动态与情绪", "层次逐步加深，情绪在时间中累积", ("每次回归增加一个可辨识的声音或和声变化", "通过密度、音域或律动逐层推进", "在最终高点前安排一次回撤"), "不要只靠音量线性变大。"),
    StyleCue("明亮上扬", "动态与情绪", "向上旋律、开放和声与舒展的情绪出口", ("在关键段使用上行旋律或更开阔的和声", "让高频与空间在副歌逐步打开", "保留可唱的短句 Hook"), "不要把明亮做成励志口号。"),
    StyleCue("暗色张力", "动态与情绪", "低重心、悬置感与不完全解决的情绪", ("选择低音区或悬置和声作为重心", "在节奏中保留不稳定的空隙", "让解决延后到有意义的段落"), "不要只用阴沉音色而没有叙事推进。"),
    StyleCue("爆发释放", "动态与情绪", "明确压抑、回撤与后续高点的对照", ("先用留白或降密度建立预期", "高点同时改变节奏、和声或音域中的至少两项", "回归 Hook 时给予新的演唱或配器层"), "不要从开头到结尾都维持最大能量。"),
)

# Existing projects keep their labels.  These aliases make their old choices
# receive a concrete contract without rewriting user-owned source data.
_ALIASES = {
    "华语流行": "华语叙事流行",
    "R&B": "都市 R&B",
    "独立民谣": "独立民谣",
    "摇滚": "乐队摇滚",
    "爵士": "爵士灵感",
    "古风": "国风意象",
    "电子氛围": "电子氛围",
    "Lo-fi": "Lo-fi 卧室感",
    "电影配乐": "电影叙事",
    "游戏配乐": "游戏氛围",
    "纯器乐": "纯器乐留白",
}

_BY_LABEL = {cue.label: cue for cue in _CUES}


def style_cue_catalogue() -> tuple[StyleCue, ...]:
    return _CUES


def resolve_style_cue(label: str) -> StyleCue | None:
    return _BY_LABEL.get(_ALIASES.get(label.strip(), label.strip()))


def describe_style_cue(label: str) -> str:
    """Return an auditable creative-anchor contract for the Agent."""

    cue = resolve_style_cue(label)
    if cue is None:
        return (
            f"用户选择了开放风格锚点“{label}”。必须先解释它在当前作品中的可听含义，"
            "再把它落到节奏、和声、音色或动态；不得把标签本身当作完成的音乐设计。"
        )
    mechanisms = "；".join(cue.musical_mechanisms)
    return (
        f"用户选择的明确创作锚点“{cue.label}”（{cue.family}）必须在创作方案中有可追溯的可听落点："
        f"希望听到{cue.listening_goal}。可执行音乐机制：{mechanisms}。"
        f"避免：{cue.avoid} 允许为了与其他锚点协同而调整实现方式，"
        "但不得静默忽略；如与用户事实、权利边界或作品类型冲突，以后者为准并说明冲突。"
    )

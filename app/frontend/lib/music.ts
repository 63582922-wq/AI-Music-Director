import type { CreationMode, VocalMode } from "@/lib/types";

export const CREATION_MODES: Array<{
  id: CreationMode;
  label: string;
  description: string;
  defaultIntent: string;
}> = [
  {
    id: "undecided",
    label: "开放创作",
    description: "先探索材料与方向，不预设作品类型",
    defaultIntent: "自由音乐创作",
  },
  {
    id: "vocal_song",
    label: "人声歌曲",
    description: "完整歌词、曲式、演唱与制作方向",
    defaultIntent: "创作一首完整人声歌曲",
  },
  {
    id: "instrumental_music",
    label: "器乐作品",
    description: "以旋律、和声、律动与音色推进",
    defaultIntent: "创作一首独立器乐作品",
  },
  {
    id: "screen_score",
    label: "影视配乐",
    description: "服务画面、叙事、同步与对白空间",
    defaultIntent: "影视或视频配乐",
  },
  {
    id: "game_score",
    label: "游戏音乐",
    description: "循环、状态层与交互式转场规划",
    defaultIntent: "游戏场景或交互音乐",
  },
  {
    id: "functional_music",
    label: "功能音乐",
    description: "专注、睡眠、冥想、运动或空间使用",
    defaultIntent: "功能性聆听音乐",
  },
  {
    id: "remix_arrangement",
    label: "Remix / 改编",
    description: "保留核心，重构曲式、节奏或声音身份",
    defaultIntent: "Remix 或重新编曲",
  },
  {
    id: "experimental_sound",
    label: "实验声音",
    description: "以材料、噪声、空间与结构实验为核心",
    defaultIntent: "实验声音作品",
  },
];

export const CREATION_MODE_LABELS = Object.fromEntries(
  CREATION_MODES.map((mode) => [mode.id, mode.label]),
) as Record<CreationMode, string>;

export const VOCAL_MODE_LABELS: Record<VocalMode, string> = {
  vocal: "包含主唱 / 人声",
  instrumental: "纯器乐 / 无主唱",
  undecided: "尚未决定",
};

/**
 * A small creative vocabulary, grouped by the choice the listener is making.
 * The backend mirrors these labels into an explainable music-mechanism contract.
 */
export type StyleCueListeningSummary = {
  rhythm: string | null;
  instrumentation: string | null;
  vocal: string | null;
  dynamics: string | null;
  avoid: string;
};

type StyleCue = {
  label: string;
  hint: string;
  listening: StyleCueListeningSummary;
};

type StyleCueGroup = {
  id: string;
  label: string;
  cues: readonly StyleCue[];
};

function listening(
  summary: Partial<Omit<StyleCueListeningSummary, "avoid">> &
    Pick<StyleCueListeningSummary, "avoid">,
): StyleCueListeningSummary {
  return {
    rhythm: null,
    instrumentation: null,
    vocal: null,
    dynamics: null,
    ...summary,
  };
}

export const STYLE_CUE_GROUPS = [
  {
    id: "music_language",
    label: "音乐语言",
    cues: [
      {
        label: "华语叙事流行",
        hint: "清楚叙事与可记住的副歌",
        listening: listening({
          rhythm: "节奏与和声服务歌词推进",
          vocal: "自然中文咬字，主歌保留口语空间",
          dynamics: "副歌用短句 Hook 集中记忆点",
          avoid: "避免每段都停留在泛化的大情绪",
        }),
      },
      {
        label: "都市 R&B",
        hint: "松弛律动、亲密人声与和声色彩",
        listening: listening({
          rhythm: "切分鼓组与弹性低频推动",
          vocal: "保留呼吸、停顿与真假声层次",
          dynamics: "松弛、亲密，不把段落压成同一种慢拍",
          avoid: "避免模板化慢拍或用模糊咬字代替律动",
        }),
      },
      {
        label: "独立民谣",
        hint: "具体叙事、原声质感与留白",
        listening: listening({
          instrumentation: "原声乐器或克制电声建立质感",
          vocal: "旋律按自然语句长度生长",
          dynamics: "编曲逐段加入，不全程铺满",
          avoid: "避免把朴素写成空泛伤感的意象堆叠",
        }),
      },
      {
        label: "乐队摇滚",
        hint: "推进、反差与释放",
        listening: listening({
          rhythm: "鼓与贝斯建立持续推进",
          instrumentation: "吉他或合成器在副歌抬升密度",
          dynamics: "至少一次回撤后再释放",
          avoid: "避免全程高能、没有段落呼吸",
        }),
      },
      {
        label: "爵士灵感",
        hint: "弹性节奏与细腻和声",
        listening: listening({
          rhythm: "保留 swing、反拍或轻微错位",
          instrumentation: "独奏或回应句承担局部变化",
          dynamics: "用有功能的扩展和弦形成细腻变化",
          avoid: "避免只贴爵士标签而没有具体节奏与和声设计",
        }),
      },
      {
        label: "国风意象",
        hint: "东方旋律感与现代制作",
        listening: listening({
          rhythm: "现代节拍和低频保持当代感",
          instrumentation: "少量传统音色承担明确段落职责",
          dynamics: "五声音阶或东方动机在段落中发展",
          avoid: "避免把古风符号堆成刻板装饰",
        }),
      },
      {
        label: "嘻哈律动",
        hint: "节奏语言、flow 与低频重心",
        listening: listening({
          rhythm: "鼓点与低频形成清晰 groove，并给 flow 留停顿",
          vocal: "说唱或演唱围绕节奏型切换",
          dynamics: "少量动机让副歌可以回归",
          avoid: "避免每句塞满或用无意义口号代替叙事",
        }),
      },
      {
        label: "灵魂 / Neo-Soul",
        hint: "温暖和声与细腻律动",
        listening: listening({
          rhythm: "鼓与贝斯保留细微律动偏移",
          vocal: "主唱、和声或回应句建立亲密感",
          dynamics: "色彩和声服务情绪而不炫技",
          avoid: "避免把和声复杂度当作情感本身",
        }),
      },
    ],
  },
  {
    id: "production_texture",
    label: "制作与动态",
    cues: [
      {
        label: "电子氛围",
        hint: "空间、纹理与渐变",
        listening: listening({
          instrumentation: "合成器层次、滤波与空间尾音建立景深",
          dynamics: "用密度和频谱渐变推进，而不只放大音量",
          avoid: "避免停留在没有方向的铺底",
        }),
      },
      {
        label: "舞曲脉冲",
        hint: "节拍、积累与释放",
        listening: listening({
          rhythm: "稳定律动骨架保持清晰节拍",
          instrumentation: "滤波、断拍或留白制造预期",
          dynamics: "回归段给出可感知的能量释放",
          avoid: "避免每个段落都维持同一强度",
        }),
      },
      {
        label: "Lo-fi 卧室感",
        hint: "近距离、温暖、略有颗粒",
        listening: listening({
          rhythm: "柔化鼓组，保留低动态细节",
          instrumentation: "近场、温暖且略带颗粒的音色",
          dynamics: "旋律或歌词仍保持清晰",
          avoid: "避免用噪声和模糊感掩盖内容不足",
        }),
      },
      {
        label: "纯器乐留白",
        hint: "用动机与音色代替叙述",
        listening: listening({
          rhythm: "建立可复现的节奏或旋律动机",
          instrumentation: "让音色层次承担情绪变化",
          vocal: "不使用主唱，以旋律和空间代替人声叙述",
          dynamics: "段落之间保留呼吸",
          avoid: "避免因没有歌词而失去发展和记忆点",
        }),
      },
      {
        label: "原声质感",
        hint: "自然乐器与近场细节",
        listening: listening({
          instrumentation: "原声吉他、钢琴、弦乐或手打乐器承担清晰角色",
          vocal: "保留恰当的拨弦、踏板或呼吸细节",
          dynamics: "靠乐器进入和退出推进，不靠持续堆叠",
          avoid: "避免把原声质感做成没有动态的背景",
        }),
      },
      {
        label: "复古合成器",
        hint: "模拟合成器的色彩与脉冲",
        listening: listening({
          rhythm: "synth bass 或琶音建立稳定脉冲",
          instrumentation: "有限的主音色形成声音身份",
          dynamics: "通过滤波和层次变化推进段落",
          avoid: "避免堆叠过多复古音色而失去旋律重点",
        }),
      },
      {
        label: "管弦张力",
        hint: "层次推进与宽广空间",
        listening: listening({
          instrumentation: "弦乐、铜管或打击乐各自承担段落职责",
          dynamics: "音域与织体扩张，并在关键处回撤后释放",
          avoid: "避免没有叙事依据地持续宏大",
        }),
      },
      {
        label: "极简制作",
        hint: "少量材料、清晰重点与留白",
        listening: listening({
          rhythm: "用细微节奏变化维持发展",
          instrumentation: "限定核心乐器与动机数量",
          dynamics: "把留白作为结构动作",
          avoid: "避免把极简误做成内容不足",
        }),
      },
    ],
  },
  {
    id: "movement_emotion",
    label: "动态与情绪",
    cues: [
      {
        label: "克制叙述",
        hint: "低声量、细节与不说破",
        listening: listening({
          vocal: "关键句留停顿，不用大词代替情绪",
          dynamics: "主歌近距离、低密度，只在必要处抬升",
          avoid: "避免用过度爆发替代情绪细节",
        }),
      },
      {
        label: "渐进推进",
        hint: "层次逐步加深，不急于爆发",
        listening: listening({
          rhythm: "律动随段落逐层增加，而非突然切换",
          instrumentation: "每次回归增加一个可辨识声音或和声变化",
          dynamics: "密度和音域逐层推进，最终高点前先回撤",
          avoid: "避免只靠音量线性变大",
        }),
      },
      {
        label: "明亮上扬",
        hint: "向上旋律与开放和声",
        listening: listening({
          instrumentation: "高频和空间在副歌逐步打开",
          vocal: "保留可唱的短句 Hook",
          dynamics: "关键段使用上行旋律或更开阔的和声",
          avoid: "避免把明亮写成励志口号",
        }),
      },
      {
        label: "暗色张力",
        hint: "低重心、悬置与不稳定感",
        listening: listening({
          rhythm: "节奏保留不稳定的空隙",
          instrumentation: "低音区或悬置和声成为重心",
          dynamics: "延后解决到有意义的段落",
          avoid: "避免只有阴沉音色而没有叙事推进",
        }),
      },
      {
        label: "爆发释放",
        hint: "明确回撤后再进入高点",
        listening: listening({
          rhythm: "高点同时改变节奏、和声或音域中的至少两项",
          instrumentation: "Hook 回归时加入新的配器层",
          vocal: "高点可加入新的演唱层次",
          dynamics: "先留白或降密度，再形成明确高点",
          avoid: "避免从开头到结尾都维持最大能量",
        }),
      },
    ],
  },
] satisfies readonly StyleCueGroup[];

export const STAGE_PURPOSES: Record<string, string> = {
  "Creative Analyst": "澄清创作理由、表达功能与不可妥协条件",
  "Music Director": "建立情绪参数、音乐语言与 Music DNA",
  Songwriter: "形成完整歌曲结构、核心 Hook 与分段歌词",
  Composer: "把方向展开为连续曲式与可听音乐动作",
  "Vocal Designer": "设计音域、唱法、和声、咬字与处理策略",
  "Sound Designer": "设计声音层次、空间、动态与制作边界",
  "Prompt Engineer": "整理可追溯的双语生成交接包",
  Critic: "按创作类型独立审阅风险与下一步",
};

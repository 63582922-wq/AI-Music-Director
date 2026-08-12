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
export const STYLE_CUE_GROUPS = [
  {
    id: "music_language",
    label: "音乐语言",
    cues: [
      { label: "华语叙事流行", hint: "清楚叙事与可记住的副歌" },
      { label: "都市 R&B", hint: "松弛律动、亲密人声与和声色彩" },
      { label: "独立民谣", hint: "具体叙事、原声质感与留白" },
      { label: "乐队摇滚", hint: "推进、反差与释放" },
      { label: "爵士灵感", hint: "弹性节奏与细腻和声" },
      { label: "国风意象", hint: "东方旋律感与现代制作" },
      { label: "嘻哈律动", hint: "节奏语言、flow 与低频重心" },
      { label: "灵魂 / Neo-Soul", hint: "温暖和声与细腻律动" },
    ],
  },
  {
    id: "production_texture",
    label: "制作与动态",
    cues: [
      { label: "电子氛围", hint: "空间、纹理与渐变" },
      { label: "舞曲脉冲", hint: "节拍、积累与释放" },
      { label: "Lo-fi 卧室感", hint: "近距离、温暖、略有颗粒" },
      { label: "纯器乐留白", hint: "用动机与音色代替叙述" },
      { label: "原声质感", hint: "自然乐器与近场细节" },
      { label: "复古合成器", hint: "模拟合成器的色彩与脉冲" },
      { label: "管弦张力", hint: "层次推进与宽广空间" },
      { label: "极简制作", hint: "少量材料、清晰重点与留白" },
    ],
  },
  {
    id: "movement_emotion",
    label: "动态与情绪",
    cues: [
      { label: "克制叙述", hint: "低声量、细节与不说破" },
      { label: "渐进推进", hint: "层次逐步加深，不急于爆发" },
      { label: "明亮上扬", hint: "向上旋律与开放和声" },
      { label: "暗色张力", hint: "低重心、悬置与不稳定感" },
      { label: "爆发释放", hint: "明确回撤后再进入高点" },
    ],
  },
] as const;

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

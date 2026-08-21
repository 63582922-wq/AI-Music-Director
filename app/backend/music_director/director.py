from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from .duration_policy import build_generation_duration_plan
from .lyrics_contract import parse_lyrics_seed
from .style_cues import resolve_style_cue
from .models import (
    AgentTraceStep,
    ArrangementSection,
    CreateProjectRequest,
    CreativeBrief,
    CreativeSourceAsset,
    Critique,
    CreativeWorkOrder,
    DirectionOutputs,
    DirectionRun,
    EmotionProfile,
    GenerationPackage,
    LyricExpressionStrategy,
    LyricSection,
    MusicDNA,
    RunUsage,
    SongPlan,
    SoundPlan,
    TaskGraphNode,
    VocalDesign,
)
from .work_order import build_task_graph, build_work_order, planned_stage_names, work_order_sha256


ENGINE_NAME = "transparent-heuristic-baseline"
ENGINE_VERSION = "heuristic-v3-style-anchors"


SIGNALS: dict[str, tuple[str, ...]] = {
    "lonely": ("孤独", "独自", "疏离", "空无", "lonely", "solitude"),
    "future": ("未来", "算法", "机械", "科技", "人工智能", "future", "algorithm", "machine"),
    "vast": ("宏大", "巨大", "宇宙", "海洋", "无边", "辽阔", "vast", "ocean", "cosmic"),
    "hope": ("希望", "微光", "信号", "重生", "温暖", "hope", "signal", "warm"),
    "ancient": ("古老", "壁画", "宗教", "仪式", "文明", "ancient", "ritual"),
    "urban": ("城市", "地铁", "工业", "信息", "建筑", "city", "urban", "industrial"),
    "dream": ("梦", "梦境", "漂浮", "潜意识", "dream", "floating"),
    "urgent": ("追逐", "紧迫", "爆发", "冲突", "失控", "urgent", "chase"),
    "quiet": ("安静", "克制", "呼吸", "微弱", "静止", "quiet", "restrained"),
}


class HeuristicMusicEngine:
    """A deterministic baseline that exercises domain contracts without an LLM.

    The output is a proposal for human review, not a claim of musical expertise.
    """

    def direct(
        self,
        project_id: str,
        request: CreateProjectRequest,
        run_id: str | None = None,
        source_revision: int = 1,
        source_assets: list[CreativeSourceAsset] | None = None,
        task_graph: list[TaskGraphNode] | None = None,
        work_order: CreativeWorkOrder | None = None,
    ) -> DirectionRun:
        now = datetime.now(timezone.utc)
        frozen_sources = source_assets or []
        task_graph = task_graph or build_task_graph(request, frozen_sources)
        work_order = work_order or build_work_order(
            request,
            frozen_sources,
            source_revision=source_revision,
            engine="heuristic",
            model=None,
            task_graph=task_graph,
            created_at=now,
        )
        work_order_hash = work_order_sha256(work_order)
        signal_names = self._detect_signals(request, frozen_sources)
        brief = self._creative_brief(request, signal_names, frozen_sources)
        emotion = self._emotion_profile(signal_names)
        dna = self._music_dna(request, signal_names, emotion)
        arrangement = self._arrangement(request, emotion, dna)
        duration_plan = build_generation_duration_plan(request, arrangement)
        song_plan = (
            self._song_plan(request, brief, signal_names, emotion, dna, arrangement)
            if self.uses_vocals(request)
            else None
        )
        vocal_design = self._vocal_design(request, signal_names) if self.uses_vocals(request) else None
        sound_plan = self._sound_plan(request, signal_names, dna)
        package = self._generation_package(request, brief, emotion, dna, arrangement, song_plan)
        critique = self._critique(request, signal_names, brief, emotion, dna)
        trace = self._trace(
            now,
            request,
            brief,
            emotion,
            dna,
            song_plan,
            arrangement,
            vocal_design,
            sound_plan,
            package,
            critique,
        )

        return DirectionRun(
            id=run_id or str(uuid4()),
            project_id=project_id,
            source_revision=source_revision,
            engine="heuristic",
            engine_version=ENGINE_VERSION,
            status="SUCCEEDED",
            current_stage="human_review",
            planned_stages=planned_stage_names(task_graph),
            task_graph=task_graph,
            work_order=work_order,
            work_order_sha256=work_order_hash,
            budget_policy=work_order.budget_boundary,
            source_snapshot=request.model_copy(deep=True),
            source_asset_snapshot=[asset.model_copy(deep=True) for asset in frozen_sources],
            outputs=DirectionOutputs(
                creative_brief=brief,
                emotion_profile=emotion,
                music_dna=dna,
                song_plan=song_plan,
                arrangement=arrangement,
                vocal_design=vocal_design,
                sound_plan=sound_plan,
                generation_package=package,
                duration_plan=duration_plan,
                critique=critique,
            ),
            trace=trace,
            usage=RunUsage(latency_ms=0),
            created_at=now,
            started_at=now,
            completed_at=now,
        )

    @staticmethod
    def uses_vocals(request: CreateProjectRequest) -> bool:
        return bool(
            request.creation_mode == "vocal_song"
            or request.vocals == "vocal"
            or request.lyrics_seed
            or request.vocal_direction
            or request.vocal_preference != "agent_decides"
        )

    @classmethod
    def vocal_status(cls, request: CreateProjectRequest) -> str:
        if cls.uses_vocals(request):
            return "required"
        if request.creation_mode == "instrumental_music" or request.vocals == "instrumental":
            return "forbidden"
        return "undecided"

    @classmethod
    def planned_stages(cls, request: CreateProjectRequest) -> list[str]:
        return planned_stage_names(build_task_graph(request))

    def _detect_signals(
        self,
        request: CreateProjectRequest,
        source_assets: list[CreativeSourceAsset],
    ) -> list[str]:
        source_text = [
            value
            for asset in source_assets
            for value in (
                asset.user_note,
                asset.extracted_text,
                asset.semantic_analysis.content if asset.semantic_analysis else None,
            )
            if value
        ]
        text = " ".join(
            [request.inspiration, request.intent, *request.keywords, *source_text]
        ).lower()
        matches = [name for name, terms in SIGNALS.items() if any(term in text for term in terms)]
        return matches or ["open"]

    def _creative_brief(
        self,
        request: CreateProjectRequest,
        signals: list[str],
        source_assets: list[CreativeSourceAsset],
    ) -> CreativeBrief:
        keyword_labels = {
            "lonely": "孤独",
            "future": "未来性",
            "vast": "宏大空间",
            "hope": "微弱希望",
            "ancient": "古老文明",
            "urban": "工业城市",
            "dream": "梦境",
            "urgent": "失控张力",
            "quiet": "克制",
            "open": "开放探索",
        }
        keywords = [keyword_labels[name] for name in signals]
        keywords.extend(k for k in request.keywords if k not in keywords)
        keywords = keywords[:8]

        theme = " × ".join(keywords[:3])
        starting_point = request.inspiration[:72] or f"{len(source_assets)} 份创意来源"
        narrative = (
            f"从“{starting_point}”出发，不把输入直接翻译成曲风标签；让音乐材料逐步形成关系，"
            "在发展中暴露核心冲突，并用与创作类型一致的方式完成或保留余韵。"
        )
        emotional_thesis = self._emotional_thesis(signals)
        non_negotiables = [
            f"始终服务于“{request.intent}”而不是展示生成模型能力",
            f"保留“{keywords[0]}”作为第一情绪锚点",
        ]
        if "hope" in signals and "lonely" in signals:
            non_negotiables.append("希望必须微弱且迟到，不能过早转为明亮励志")

        open_questions = [
            "这首作品最重要的记忆点应该来自旋律、歌词、律动、音色还是结构？",
            "结尾应该停在未解决，还是给出一次克制的释放？",
        ]
        if request.creation_mode == "vocal_song":
            open_questions[0] = "副歌钩子更应该由一句歌词承担，还是由旋律轮廓承担？"
        elif request.creation_mode == "screen_score":
            open_questions[0] = "音乐与画面/对白共同存在时，哪一处需要主动退让？"
        elif request.creation_mode == "functional_music":
            open_questions[0] = "连续聆听时，允许多大的变化密度而不破坏使用目标？"
        elif request.creation_mode == "remix_arrangement":
            open_questions[0] = "哪些原作元素必须保留？当前只有文字说明，尚未分析参考音频。"

        if any(asset.analysis_status == "NEEDS_MULTIMODAL_ANALYSIS" for asset in source_assets):
            open_questions.append("待视觉分析素材真正呈现了什么？当前不能从文件名或尺寸推断其内容。")

        creative_freedoms = [
            "允许主动改变曲式、和声、节奏、配器和时长，只要偏离能带来可解释的表达收益",
            "开放解释的素材只提供火花，不要求逐项翻译成音乐参数",
        ]
        assumptions_to_challenge = [
            "第一眼的类型联想是否真的是最有生命力的方向",
            "作品是否必须用增加层数和响度来制造推进",
        ]

        return CreativeBrief(
            theme=theme,
            narrative=narrative,
            emotional_thesis=emotional_thesis,
            keywords=keywords,
            non_negotiables=non_negotiables,
            open_questions=open_questions,
            creative_freedoms=creative_freedoms,
            assumptions_to_challenge=assumptions_to_challenge,
        )

    def _emotion_profile(self, signals: list[str]) -> EmotionProfile:
        axes = {"valence": 0.48, "energy": 0.45, "tension": 0.5, "space": 0.58, "warmth": 0.42}
        deltas: dict[str, dict[str, float]] = {
            "lonely": {"valence": -0.22, "energy": -0.12, "space": 0.22, "warmth": -0.08},
            "future": {"valence": -0.04, "tension": 0.12, "space": 0.08, "warmth": -0.16},
            "vast": {"energy": 0.09, "tension": 0.05, "space": 0.24},
            "hope": {"valence": 0.2, "warmth": 0.25, "tension": -0.05},
            "ancient": {"energy": -0.04, "space": 0.11, "warmth": 0.06},
            "urban": {"energy": 0.12, "tension": 0.13, "warmth": -0.08},
            "dream": {"energy": -0.08, "tension": -0.07, "space": 0.15},
            "urgent": {"energy": 0.3, "tension": 0.3, "space": -0.05},
            "quiet": {"energy": -0.2, "tension": -0.06, "warmth": 0.05},
            "open": {},
        }
        for signal in signals:
            for axis, delta in deltas[signal].items():
                axes[axis] += delta
        axes = {name: round(max(0.05, min(0.95, value)), 2) for name, value in axes.items()}

        labels = {
            "lonely": "孤独",
            "future": "冷静未来",
            "vast": "广阔",
            "hope": "希望",
            "ancient": "仪式感",
            "urban": "工业摩擦",
            "dream": "悬浮",
            "urgent": "紧迫",
            "quiet": "克制",
            "open": "未定向",
        }
        dominant = [labels[name] for name in signals[:4]]
        central_conflict = self._central_conflict(signals)
        rationale = [f"检测到“{labels[name]}”语义信号" for name in signals if name != "open"]
        if not rationale:
            rationale = ["没有检测到稳定语义信号，采用中性探索基线"]

        return EmotionProfile(
            **axes,
            dominant=dominant,
            central_conflict=central_conflict,
            rationale=rationale,
        )

    def _music_dna(
        self,
        request: CreateProjectRequest,
        signals: list[str],
        emotion: EmotionProfile,
    ) -> MusicDNA:
        mode_genres = {
            "vocal_song": "Alternative Pop / Minimal Electronic",
            "instrumental_music": "Contemporary Instrumental / Electronic",
            "screen_score": "Cinematic Score / Experimental Electronic",
            "game_score": "Adaptive Electronic / Hybrid Score",
            "functional_music": "Minimal Functional Electronic",
            "remix_arrangement": "Open Arrangement Study / Electronic",
            "experimental_sound": "Experimental Electroacoustic",
            "undecided": "Open-form Contemporary Music",
        }
        genre = mode_genres[request.creation_mode]
        if "ancient" in signals and ("future" in signals or "urban" in signals):
            genre += " with ritual-acoustic tension"

        # A selected style cue is user-owned input, not decoration.  Preserve
        # the mode-derived baseline while making every new heuristic decision
        # observably depend on the canonical cue (or a bounded custom label).
        style_anchors: list[tuple[str, str, str]] = []
        for raw_label in request.style_tags:
            cue = resolve_style_cue(raw_label)
            label = cue.label if cue is not None else " ".join(raw_label.split())[:80]
            if not label or any(existing[0] == label for existing in style_anchors):
                continue
            listening_goal = (
                cue.listening_goal
                if cue is not None
                else f"把开放线索“{label}”解释为可听的节奏、和声、音色与动态决策"
            )
            primary_mechanism = (
                cue.musical_mechanisms[0]
                if cue is not None
                else "在主要动机、质感或段落转折中保留一个可识别的落点"
            )
            style_anchors.append((label, listening_goal, primary_mechanism))
        if style_anchors:
            genre += " / User style anchors: " + " + ".join(
                label for label, _goal, _mechanism in style_anchors
            )

        bpm = round(50 + emotion.energy * 34)
        if "urgent" in signals:
            bpm += 18
        key_mode = "D minor" if emotion.valence < 0.4 else "A Dorian" if emotion.valence < 0.63 else "E major(add2)"

        texture = ["层次清晰、不过度铺满", "保留可辨认的近景触感"]
        palettes = {
            "vocal_song": ["characterful lead vocal", "electric bass", "restrained drum kit", "warm poly synth"],
            "instrumental_music": ["prepared keys", "electric bass", "hybrid percussion", "modular synth"],
            "screen_score": ["felt piano", "low analog synth", "processed field texture"],
            "game_score": ["pulse synth", "hybrid percussion", "state-layered harmonic bed"],
            "functional_music": ["soft pulse", "slow harmonic bed", "low-detail acoustic texture"],
            "remix_arrangement": ["source motif placeholder", "new rhythm section", "contrast texture"],
            "experimental_sound": ["prepared object", "granular texture", "unstable resonator"],
            "undecided": ["primary melodic voice", "rhythm anchor", "contrast texture"],
        }
        instruments = palettes[request.creation_mode].copy()
        if "vast" in signals:
            texture.append("远景谐波层缓慢展开")
            instruments.append("restrained harmonic ensemble")
        if "urban" in signals or "future" in signals:
            texture.append("碎片化数字噪声作为节奏影子")
            instruments.append("granular percussion")
        if "ancient" in signals:
            instruments.extend(["low frame drum", "breathy ritual texture"])
        if "hope" in signals:
            instruments.append("single warm harmonic voice")
        texture.extend(
            f"用户风格锚点“{label}”：{goal}；{mechanism}"
            for label, goal, mechanism in style_anchors
        )

        dynamic_arc = {
            "vocal_song": "建立语气 → 主歌靠近 → 副歌钩子打开 → 桥段换义 → 收束",
            "game_score": "稳定底层 → 可叠加升级 → 峰值层 → 可循环回落",
            "functional_music": "进入 → 稳态维持 → 微幅提神 → 无突变离场",
            "remix_arrangement": "识别原核 → 重构节奏/和声 → 对照释放 → 回看原核",
            "experimental_sound": "材料显影 → 断裂 → 密度峰值 → 残留",
        }.get(request.creation_mode, "建立材料 → 展开关系 → 形成对照 → 回落或完成")
        if style_anchors:
            dynamic_arc += "；以用户风格锚点“" + " + ".join(
                label for label, _goal, _mechanism in style_anchors
            ) + "”调整推进与释放"
        mix_perspective = {
            "required": "主唱保持语义清晰，伴奏围绕人声留出频谱与动态空间",
            "forbidden": "近景保留触感，中景承担音乐关系，远景只在必要转折打开",
            "undecided": "人声角色未决；保持中心频谱与编制可调整，不能把当前配器视为纯器乐定案",
        }[self.vocal_status(request)]

        return MusicDNA(
            genre=genre,
            bpm=bpm,
            key_mode=key_mode,
            meter="4/4 with displaced accents",
            texture=texture,
            instrumentation=self._unique(instruments)[:7],
            dynamic_arc=dynamic_arc,
            mix_perspective=mix_perspective,
        )

    def _arrangement(
        self,
        request: CreateProjectRequest,
        emotion: EmotionProfile,
        dna: MusicDNA,
    ) -> list[ArrangementSection]:
        duration = request.target_duration_seconds
        base = emotion.energy
        common = {
            "instrumental_music": [
                ("Opening Gesture", "建立主材料", base - 0.18, ["主音动机第一次出现", "节奏锚点保持克制"]),
                ("Development", "改变主材料的和声或节奏关系", base + 0.08, ["动机发生一次可辨认变形", "增加对位或反向节奏"]),
                ("Contrast", "用新材料重新解释主材料", base + 0.25, ["打开对照音区", "避免只靠增加响度"]),
                ("Return", "回收核心材料并完成或保留问题", base - 0.1, ["主材料以改变后的形态回归", "撤去非必要声部"]),
            ],
            "screen_score": [
                ("Cue Opening", "建立场景的听觉尺度", base - 0.2, ["用一个近景声源建立触感", "不抢占潜在对白频段"]),
                ("Narrative Turn", "让音乐关系响应叙事变化", base + 0.08, ["主题材料开始互相影响", "保留同步点前后的空间"]),
                ("Conflict Field", "暴露核心冲突", base + 0.28, ["谐波层打开一次", "低频不给冲突段持续灌满"]),
                ("Afterimage", "退出画面并留下余韵", base - 0.16, ["撤走节奏骨架", "保留一个可辨认声源"]),
            ],
            "game_score": [
                ("Base State", "建立可循环的基础状态", base - 0.12, ["结尾能无缝回到开头", "主循环不制造不可逆终止式"]),
                ("Layer A", "增加可独立开关的推进层", base + 0.05, ["加入节奏层", "保留基础和声身份"]),
                ("High State", "支持高强度游戏状态", base + 0.26, ["增加密度而非改变全部材料", "预留向下切换出口"]),
                ("Return Tail", "回到基础状态或形成循环尾", base - 0.05, ["逐层撤离", "尾部与开头音色兼容"]),
            ],
            "functional_music": [
                ("Arrival", "平滑进入使用状态", base - 0.18, ["避免突发瞬态", "建立低认知负担的脉冲"]),
                ("Steady Bed", "维持目标状态", base - 0.08, ["只做微小音色变化", "控制重复疲劳"]),
                ("Gentle Lift", "提供有限度的新鲜感", base + 0.04, ["改变一个层次而非整体", "不制造戏剧性峰值"]),
                ("Release", "无突变地离场", base - 0.2, ["逐步减少密度", "避免明确惊醒式终止"]),
            ],
            "remix_arrangement": [
                ("Recognition", "声明需要保留的原作核心", base - 0.1, ["以文字描述占位原作动机", "标记尚未分析参考音频"]),
                ("Reframe", "改变节奏、和声或音色语境", base + 0.08, ["只改变一组主要变量", "保持核心可识别性"]),
                ("Transformation", "展示最强的新旧对照", base + 0.26, ["完成主要重构", "避免无来源地声称提取 stems"]),
                ("Reprise", "让原核与新语境重新相遇", base - 0.05, ["回收核心", "明确下一轮需要真实参考音频"]),
            ],
            "experimental_sound": [
                ("Material", "让声音材料本身显影", base - 0.15, ["暴露声源触感", "保留不稳定边缘"]),
                ("Fracture", "破坏材料的连续性", base + 0.1, ["改变粒度或时间尺度", "使用沉默作为结构"]),
                ("Density", "形成密度或空间峰值", base + 0.28, ["堆叠不同尺度", "避免通用冲击音"]),
                ("Residue", "只留下变换后的残余", base - 0.18, ["撤去中心节拍", "保留材料证据"]),
            ],
            "undecided": [
                ("Statement", "提出核心音乐材料", base - 0.12, ["建立一个可辨认动机", "不预设影视语境"]),
                ("Development", "展开材料之间的关系", base + 0.08, ["改变节奏或和声", "保留创作模式开放性"]),
                ("Contrast", "形成一次明确对照", base + 0.22, ["引入对照材料", "避免类型化套路"]),
                ("Resolution", "完成或保留核心问题", base - 0.1, ["回收主材料", "把类型判断交给人工审阅"]),
            ],
        }
        if self.uses_vocals(request):
            specs = [
                ("Intro", "建立歌曲语气与节奏身份", base - 0.16, ["用简短动机预示钩子", "为第一句人声留出入口"]),
                ("Verse", "用具体细节建立叙述视角", base - 0.05, ["主唱靠前且伴奏克制", "旋律保持可理解的语句长度"]),
                ("Chorus", "第一次完整释放核心钩子", base + 0.24, ["旋律轮廓打开", "用和声或节奏强化核心句"]),
                ("Bridge", "改变视角并制造再听需求", base + 0.08, ["改变和声重心", "减少已熟悉的伴奏层"]),
                ("Final Chorus", "让钩子带着新含义回归", base + 0.3, ["增加和声或对唱层", "保持主歌词清晰"]),
                ("Outro", "留下歌曲的最后记忆点", base - 0.18, ["撤去节奏密度", "保留核心句或旋律残影"]),
            ]
        else:
            specs = common[request.creation_mode]
        boundaries = [round(duration * index / len(specs)) for index in range(len(specs) + 1)]
        return [
            ArrangementSection(
                name=name,
                start_seconds=boundaries[index],
                end_seconds=boundaries[index + 1],
                narrative_function=function,
                energy=round(max(0.05, min(0.95, energy)), 2),
                sound_actions=actions,
            )
            for index, (name, function, energy, actions) in enumerate(specs)
        ]

    @staticmethod
    def _lyric_expression_strategy(
        request: CreateProjectRequest,
        emotion: EmotionProfile,
        dna: MusicDNA,
        arrangement: list[ArrangementSection],
    ) -> LyricExpressionStrategy:
        """Choose diction from the work's function instead of an artistic-writing default."""

        evidence = " ".join(
            [
                request.creation_mode,
                request.intent,
                request.inspiration,
                *request.keywords,
                dna.genre,
                emotion.central_conflict,
                *(section.name for section in arrangement),
                *(section.narrative_function for section in arrangement),
            ]
        ).lower()
        direct_terms = (
            "广告",
            "品牌",
            "口号",
            "应援",
            "庆典",
            "派对",
            "婚礼",
            "儿童",
            "教学",
            "宣传",
            "commercial",
            "brand",
            "anthem",
            "party",
            "wedding",
            "kids",
            "educational",
        )
        narrative_terms = (
            "故事",
            "叙事",
            "人物",
            "旅程",
            "回忆",
            "章节",
            "剧情",
            "民谣",
            "story",
            "narrative",
            "character",
            "journey",
            "memoir",
            "folk",
        )
        conversational_terms = (
            "说唱",
            "口语",
            "对白",
            "对话",
            "告白",
            "日记",
            "聊天",
            "嘻哈",
            "rap",
            "hip hop",
            "spoken",
            "conversation",
            "diary",
            "confession",
        )
        poetic_terms = (
            "诗",
            "意象",
            "古风",
            "梦境",
            "寓言",
            "神话",
            "诗意",
            "poetic",
            "imagery",
            "myth",
            "dream",
        )

        matched_basis = "未检测到要求单一表达法的强信号"
        if any(term in evidence for term in direct_terms):
            mode = "direct"
            matched_basis = "意图包含需要快速理解、记忆或共同参与的功能信号"
        elif any(term in evidence for term in narrative_terms):
            mode = "narrative"
            matched_basis = "题材包含人物、事件或时间推进信号"
        elif any(term in evidence for term in conversational_terms):
            mode = "conversational"
            matched_basis = "题材要求口语节奏、对白感或近距离交流"
        elif any(term in evidence for term in poetic_terms):
            mode = "poetic"
            matched_basis = "题材明确要求诗性、意象或寓言式表达"
        else:
            mode = "hybrid"
            matched_basis = "没有理由强制文艺或纯白话，采用具体叙述与有限意象并置"

        parameters = {
            "poetic": [0.38, 0.82, 0.24, 0.42],
            "conversational": [0.72, 0.28, 0.88, 0.30],
            "direct": [0.90, 0.22, 0.66, 0.55],
            "narrative": [0.66, 0.58, 0.48, 0.38],
            "hybrid": [0.62, 0.55, 0.56, 0.45],
        }
        directness, imagery_density, colloquiality, rhyme_priority = parameters[mode]
        if dna.bpm >= 110:
            directness += 0.06
            imagery_density -= 0.05
            rhyme_priority += 0.08
            tempo_effect = "较快 BPM 要求更短句、更清楚的重音和更低的信息拥挤度"
        elif dna.bpm <= 72:
            directness -= 0.03
            imagery_density += 0.05
            tempo_effect = "较慢 BPM 容许留白和少量展开，但仍需保持一口气可唱"
        else:
            tempo_effect = "中速 BPM 允许叙述与钩子清晰度保持平衡"

        hook_strategies = {
            "poetic": "用一个可复述的核心意象承担钩子；句法保持简单，不用连续隐喻掩盖主题。",
            "conversational": "让钩子像一句会被真实说出口的话；依靠语气和节奏复现，而不是华丽押韵。",
            "direct": "在首次副歌直接说出核心诉求；关键词短、重音清楚，并允许听众一次听懂。",
            "narrative": "让钩子成为故事每次推进后意义发生变化的同一句话。",
            "hybrid": "钩子直接表达核心关系，主歌用少量具体意象提供独特性，避免抽象词堆叠。",
        }
        listener_functions = {
            "poetic": "听众功能：通过可感知意象进入情绪，而不是接收口号。",
            "conversational": "听众功能：像在被当面诉说，优先自然语流和可信口吻。",
            "direct": "听众功能：快速理解并记住核心信息，副歌承担第一遍传播。",
            "narrative": "听众功能：跟随人物或事件变化，副歌负责重新解释前文。",
            "hybrid": "听众功能：兼顾第一次听懂与重复聆听的细节发现。",
        }
        section_names = "、".join(section.name for section in arrangement)
        rationale = [
            f"创作模式={request.creation_mode}，意图={request.intent}；{matched_basis}。",
            f"MusicDNA={dna.genre}，{dna.bpm} BPM；{tempo_effect}。",
            f"情绪冲突={emotion.central_conflict}；默认采用贴近当事人的叙事距离，除非题材要求讲述完整事件。",
            f"段落为{section_names}，表达密度应随段落功能变化，不能所有段落同样文艺或同样直白。",
            listener_functions[mode],
        ]
        if request.lyrics_seed:
            rationale.append("用户歌词必须原样保留；本策略只约束补写内容与演唱组织，不擅自润色原句。")

        return LyricExpressionStrategy(
            mode=mode,
            directness=round(max(0.0, min(1.0, directness)), 2),
            imagery_density=round(max(0.0, min(1.0, imagery_density)), 2),
            colloquiality=round(max(0.0, min(1.0, colloquiality)), 2),
            rhyme_priority=round(max(0.0, min(1.0, rhyme_priority)), 2),
            rationale=rationale,
            hook_strategy=hook_strategies[mode],
        )

    def _song_plan(
        self,
        request: CreateProjectRequest,
        brief: CreativeBrief,
        signals: list[str],
        emotion: EmotionProfile,
        dna: MusicDNA,
        arrangement: list[ArrangementSection],
    ) -> SongPlan:
        language_choice = request.lyrics_language.strip()
        use_english = any(token in language_choice.lower() for token in ("english", "英文", "英语"))
        use_bilingual = language_choice == "中英文"
        anchor = brief.keywords[0]
        lyric_strategy = self._lyric_expression_strategy(request, emotion, dna, arrangement)
        parsed_seed = (
            parse_lyrics_seed(request.lyrics_seed, project_title=request.title)
            if request.lyrics_seed
            else None
        )
        if parsed_seed is not None and parsed_seed.lyric_lines:
            seed_lines = list(parsed_seed.lyric_lines)
            hook = seed_lines[0]
            if parsed_seed.is_complete:
                sections = [
                    LyricSection(
                        name=stanza.name,
                        purpose="原样保留用户提供的完整歌词段落；结构与可唱性待人工确认",
                        lyrics=list(stanza.lines),
                        vocal_delivery="按用户原文自然语流试唱，暂不擅自改词",
                    )
                    for stanza in parsed_seed.stanzas
                ]
                lyrics_origin = "user_provided"
            else:
                lyrics_origin = "mixed"
                seed_section = LyricSection(
                    name="User Seed",
                    purpose="逐行原样保留用户提供的歌词种子；其余段落由规则基线补全",
                    lyrics=seed_lines,
                    vocal_delivery="先按原文自然语流试唱，不改写用户句子",
                )
                if use_english:
                    sections = [
                        seed_section,
                        LyricSection(
                            name="Verse",
                            purpose="Build a concrete situation around the supplied seed",
                            lyrics=["The room keeps changing names around me", "Every light arrives a little late", "I hold the quiet frequency between us", "So the smallest answer has a place"],
                            vocal_delivery="Close and restrained; leave breath at each line ending",
                        ),
                        LyricSection(
                            name="Chorus",
                            purpose="Return to the exact supplied hook and widen its meaning",
                            lyrics=[hook, "Not a promise, not a perfect answer", hook, "Just enough to know the signal stays"],
                            vocal_delivery="Open the range without shouting; keep the supplied hook fully intelligible",
                        ),
                        LyricSection(
                            name="Bridge",
                            purpose="Shift the point of view before the final return",
                            lyrics=["Maybe hope is only recognition", "Maybe distance teaches us a shape", "If I lose the map I made from noise", "Leave the smallest tone for me to trace"],
                            vocal_delivery="Relax the pulse, then rebuild melodic focus",
                        ),
                        LyricSection(
                            name="Final Chorus",
                            purpose="Return to the supplied hook with a changed emotional meaning",
                            lyrics=[hook, "I do not need the dark to disappear", hook, "I only need to know the signal stays"],
                            vocal_delivery="Keep the lead clear; remove most accompaniment on the final line",
                        ),
                    ]
                else:
                    sections = [
                        seed_section,
                        LyricSection(
                            name="Verse",
                            purpose="围绕歌词种子建立具体处境",
                            lyrics=["房间在身后换了名字", "每一盏灯都迟到一秒", "我把沉默留在同一频率", "等最小的回答有处停靠"],
                            vocal_delivery="近距离、少修饰，句尾保留呼吸",
                        ),
                        LyricSection(
                            name="Chorus",
                            purpose="原样回收用户核心句并扩展其含义",
                            lyrics=[hook, "不是答案，也不是预告", hook, "只够让我知道信号还在"],
                            vocal_delivery="音区打开但不喊，确保用户原句完整可懂",
                        ),
                        LyricSection(
                            name="Bridge",
                            purpose="改变视角，为最后一次回归赋予新含义",
                            lyrics=["也许希望只是认出彼此", "也许距离让轮廓变清楚", "如果噪声拿走所有地图", "请留下一颗音让我追逐"],
                            vocal_delivery="节奏放松，随后逐步恢复旋律重心",
                        ),
                        LyricSection(
                            name="Final Chorus",
                            purpose="带着改变后的理解回到用户核心句",
                            lyrics=[hook, "不必让黑暗全部退场", hook, "我只需要知道信号还在"],
                            vocal_delivery="主唱清晰，最后一句撤去大部分伴奏",
                        ),
                    ]
        elif use_bilingual:
            hook = f"我还在等你 / I still wait for the sign"
            lyrics_origin = "agent_original"
            sections = [
                LyricSection(name="Verse", purpose="用中文建立具体处境", lyrics=["下班的地铁又停在原地", "我把没说完的话折进衣袋", "窗外的雨擦过旧招牌", "今晚只剩脚步替我回答"], vocal_delivery="近距离、自然中文咬字，句尾留呼吸"),
                LyricSection(name="Chorus", purpose="用双语短句回收核心 Hook", lyrics=[hook, "不是告别 / not a perfect goodbye", hook, "让我知道你也听见", "I still hear the sign"], vocal_delivery="副歌打开音区；中英文切换清晰而不抢拍"),
                LyricSection(name="Bridge", purpose="用英文短段改变视角后回归", lyrics=["Maybe distance changes shape", "But it cannot erase the trace", "我不再追问答案", "只把灯留给归来"], vocal_delivery="先接近独白，再恢复旋律"),
                LyricSection(name="Final Chorus", purpose="双语 Hook 带着新的含义回归", lyrics=[hook, "我会向前 / I will carry on", hook, "仍然听见那束光"], vocal_delivery="主唱清晰，最后一句收束配器"),
            ]
        elif use_english:
            hook = f"I can still find a signal inside the {anchor}"
            lyrics_origin = "agent_original"
            sections = [
                LyricSection(
                    name="Verse",
                    purpose="建立第一人称处境与一个具体细节",
                    lyrics=[
                        "The room keeps changing names around me",
                        "Every light arrives a little late",
                        "I keep one quiet frequency between us",
                        "Something small refuses to erase",
                    ],
                    vocal_delivery="近距离、少修饰，句尾保留呼吸",
                ),
                LyricSection(
                    name="Chorus",
                    purpose="完整提出核心钩子",
                    lyrics=[hook, "Not a promise, not a perfect answer", hook, "Just enough to know I am awake"],
                    vocal_delivery="音区打开但不喊，核心句第二次出现时加入和声",
                ),
                LyricSection(
                    name="Bridge",
                    purpose="改变视角，让希望不再等同于答案",
                    lyrics=["Maybe hope is only recognition", "Maybe distance teaches us a shape", "If I lose the map I made from noise", "Leave the smallest tone for me to trace"],
                    vocal_delivery="节奏放松，前两句接近独白，后两句逐步恢复旋律",
                ),
                LyricSection(
                    name="Final Chorus",
                    purpose="让核心句带着新的理解回归",
                    lyrics=[hook, "I do not need the dark to disappear", hook, "I only need to know that you are near"],
                    vocal_delivery="主唱清晰，最后一句撤去大部分伴奏",
                ),
            ]
        else:
            hook = f"我仍在{anchor}里辨认那束信号"
            lyrics_origin = "agent_original"
            sections = [
                LyricSection(
                    name="Verse",
                    purpose="建立第一人称处境与一个具体细节",
                    lyrics=["房间在身后换了名字", "每一盏灯都迟到一秒", "我把沉默调成一个频率", "留给还没有消失的坐标"],
                    vocal_delivery="近距离、少修饰，句尾保留呼吸",
                ),
                LyricSection(
                    name="Chorus",
                    purpose="完整提出核心钩子",
                    lyrics=[hook, "不是答案，也不是预告", hook, "只够让我知道我还醒着"],
                    vocal_delivery="音区打开但不喊，核心句第二次出现时加入和声",
                ),
                LyricSection(
                    name="Bridge",
                    purpose="改变视角，让希望不再等同于答案",
                    lyrics=["也许希望只是认出彼此", "也许距离让轮廓变得清楚", "如果噪声拿走所有地图", "请留下一颗音让我追逐"],
                    vocal_delivery="节奏放松，前两句接近独白，后两句逐步恢复旋律",
                ),
                LyricSection(
                    name="Final Chorus",
                    purpose="让核心句带着新的理解回归",
                    lyrics=[hook, "不必让黑暗全部退场", hook, "我只需要知道你在回响"],
                    vocal_delivery="主唱清晰，最后一句撤去大部分伴奏",
                ),
            ]
        return SongPlan(
            working_title=request.title,
            language="中英文" if use_bilingual else "English" if use_english else "中文",
            lyrics_origin=lyrics_origin,
            perspective="第一人称；向一个未确认是否存在的对象说话",
            core_hook=hook,
            structure=[section.name for section in sections],
            sections=sections,
            melodic_strategy="主歌以窄音域语句建立亲密感；副歌用上行后停留的轮廓承载核心句",
            lyrical_arc="从寻找具体信号，转向接受不完整但可辨认的连接",
            writing_notes=[
                (
                    "用户提供的歌词已原样保留；不足完整歌曲的部分由规则基线补全，来源标记为 mixed"
                    if lyrics_origin == "mixed"
                    else "这是规则基线生成或整理的可审阅草案，需要人工逐句改写与试唱"
                ),
                f"语言设置来自项目字段：{request.lyrics_language}",
                f"检测到的语义信号：{', '.join(signals)}",
                f"歌词表达策略：{lyric_strategy.mode}；{lyric_strategy.hook_strategy}",
            ],
            avoid=["空泛励志口号", "为了押韵牺牲语义", "模仿具体歌曲的标志性句式"],
            lyric_expression_strategy=lyric_strategy,
        )

    @staticmethod
    def _vocal_design(request: CreateProjectRequest, signals: list[str]) -> VocalDesign:
        delivery = "克制、近讲近唱，副歌增加支撑但不转为高声嘶吼"
        if "urgent" in signals:
            delivery = "主歌保持紧促咬字，副歌拉长元音形成对照，不以持续高音替代张力"
        role, character, vocal_range, harmony = {
            "male_lead": (
                "原创男声主唱；末段可增加不具身份指向的和声层",
                "亲密、清晰、带少量不确定感的原创男声；不指向任何现实歌手",
                "中低音区起步，副歌上移但保持可持续演唱",
                "副歌第二遍加入三度/八度稀疏和声，桥段撤去和声",
            ),
            "female_lead": (
                "原创女声主唱；末段可增加不具身份指向的和声层",
                "亲密、清晰、带少量不确定感的原创女声；不指向任何现实歌手",
                "中音区起步，副歌上移但避免高音炫技",
                "副歌第二遍加入稀疏和声，桥段回到单一女声主唱",
            ),
            "duet": (
                "原创男女对唱；以段落/回应句分配，不把角色标签唱进歌词",
                "一位克制男声与一位清晰女声形成对话；均不指向任何现实歌手",
                "两位主唱在舒适中音区对话，副歌汇合但不互相遮蔽",
                "主歌以轮唱或回应句区分，副歌谨慎叠合，桥段留一位主唱独白",
            ),
        }.get(
            request.vocal_preference,
            (
                "单一主唱；末段可增加不具身份指向的和声层",
                "亲密、清晰、带少量不确定感；不指向任何现实歌手",
                "中低音区起步，副歌上移但保持可持续演唱",
                "副歌第二遍加入三度/八度稀疏和声，桥段撤去和声",
            ),
        )
        return VocalDesign(
            voice_role=role,
            character=character,
            vocal_range=vocal_range,
            delivery=delivery,
            harmony_strategy=harmony,
            processing=["轻度压缩", "短房间混响", "关键词尾部可用低电平 delay"],
            pronunciation_notes=[f"按{request.lyrics_language}自然语流处理", "核心钩子优先保证辅音与语义清晰"],
            avoid=["现实歌手声线模仿", "全程厚重和声", "为了情绪牺牲歌词可懂度"],
        )

    def _generation_package(
        self,
        request: CreateProjectRequest,
        brief: CreativeBrief,
        emotion: EmotionProfile,
        dna: MusicDNA,
        arrangement: list[ArrangementSection],
        song_plan: SongPlan | None,
    ) -> GenerationPackage:
        structure_zh = "；".join(
            f"{section.start_seconds}-{section.end_seconds}秒 {section.name}：{section.narrative_function}"
            for section in arrangement
        )
        vocal_status = self.vocal_status(request)
        vocal_zh = {
            "required": "包含原创主唱歌曲与明确歌词；",
            "forbidden": "纯器乐，不加入歌词或主唱；",
            "undecided": "人声角色未决，进入真实生成前必须由用户确认；当前提案不得被视为纯器乐或人声歌曲定案；",
        }[vocal_status]
        prompt_zh = (
            f"创作类型：{request.creation_mode}；{vocal_zh}{dna.genre}，{dna.bpm} BPM，{dna.key_mode}。主题：{brief.theme}。"
            f"情绪冲突：{emotion.central_conflict}。音色：{'、'.join(dna.texture)}。"
            f"乐器：{'、'.join(dna.instrumentation)}。结构：{structure_zh}。"
            f"动态：{dna.dynamic_arc}。混音视角：{dna.mix_perspective}。"
        )
        vocal_en = {
            "required": "Original vocal song with the supplied complete lyrics. ",
            "forbidden": "Instrumental; no lead vocal or lyrics. ",
            "undecided": "Vocal role remains undecided and must be confirmed before real generation; do not lock this proposal as instrumental or vocal. ",
        }[vocal_status]
        prompt_en = (
            f"Creation mode: {request.creation_mode}. {vocal_en}{dna.genre}, {dna.bpm} BPM, {dna.key_mode}; "
            f"{brief.emotional_thesis}. "
            f"Textural palette: {', '.join(dna.instrumentation)}. "
            f"Form and dynamics: {dna.dynamic_arc}. Preserve clear foreground detail and avoid using constant loudness "
            "escalation as a substitute for musical development."
        )
        lyric_direction = None
        lyric_content = None
        if song_plan:
            lyric_direction = (
                f"{song_plan.language}；{song_plan.perspective}；核心钩子“{song_plan.core_hook}”；"
                f"{song_plan.melodic_strategy}"
            )
            lyric_content = "\n\n".join(
                f"[{section.name}]\n" + "\n".join(section.lyrics)
                for section in song_plan.sections
            )

        return GenerationPackage(
            vocal_status=vocal_status,
            prompt_zh=prompt_zh,
            prompt_en=prompt_en,
            negative_guidance=[
                "避免套用与创作类型无关的通用影视配乐弧线",
                "避免从头到尾铺满所有声部",
                "避免把主题直接翻译成廉价的类型化音效",
                "避免未经批准模仿具体在世艺术家的声音身份",
            ],
            structural_notes=[f"目标时长 {request.target_duration_seconds} 秒", f"人声决策 {vocal_status}", *[s.name for s in arrangement]],
            lyric_direction=lyric_direction,
            lyric_content=lyric_content,
            provenance_note=(
                f"由 transparent-heuristic-baseline/{ENGINE_VERSION} 生成；仅是可审阅创作提案，"
                "尚未经过音乐专家、LLM 或真实音频结果验证；未提交任何外部平台。"
            ),
        )

    def _sound_plan(self, request: CreateProjectRequest, signals: list[str], dna: MusicDNA) -> SoundPlan:
        vocal_status = self.vocal_status(request)
        foreground = [dna.instrumentation[0], "one tactile identity-defining detail"]
        midground = [dna.instrumentation[1], "restrained motif or rhythm fragments"]
        background = ["slow harmonic air", "rare distant reflections"]
        if self.uses_vocals(request):
            foreground = ["clear lead vocal", dna.instrumentation[1]]
            midground = ["rhythm section", "sparse harmonic support", "occasional backing vocal"]
        if "urban" in signals or "future" in signals:
            foreground.append("granular mechanical fragments")
        if "ancient" in signals:
            midground.append("low ritual resonance")
        if "vast" in signals:
            background.append("wide string harmonics used only at the turning point")
        return SoundPlan(
            foreground=self._unique(foreground),
            midground=self._unique(midground),
            background=self._unique(background),
            spatial_strategy={
                "required": "主唱保持近与清晰，伴奏按前中后层次退让，远景效果不遮挡歌词",
                "forbidden": "前景保持清晰与可辨认，中景承担音乐关系，远景只在必要转折打开",
                "undecided": "人声角色未决；暂时保留中心与中频调整空间，不把当前声音层次锁为纯器乐方案",
            }[vocal_status],
            dynamic_strategy="通过声部进入与撤离制造弧线，不用持续增响替代发展",
            mix_notes=[
                dna.mix_perspective,
                {
                    "required": "低频和中频给主唱留出中心空间",
                    "forbidden": "低频避免持续堆叠，保留动态余量",
                    "undecided": "人声与歌词尚未决定；保留频谱、编制与段落入口的调整余量",
                }[vocal_status],
                "结尾按所选曲式撤走非必要声部并保留一个可辨认记忆点",
            ],
            avoid=["全程宽立体声", "持续低频轰鸣", "每个转折都使用冲击音"],
        )

    def _critique(
        self,
        request: CreateProjectRequest,
        signals: list[str],
        brief: CreativeBrief,
        emotion: EmotionProfile,
        dna: MusicDNA,
    ) -> Critique:
        specificity = min(88, 58 + len(signals) * 6 + len(request.keywords) * 2)
        consistency = 82 if (emotion.energy < 0.7 or dna.bpm < 95) else 70
        differentiation = 74 if len(dna.texture) >= 3 else 62
        overall = round((specificity + consistency + differentiation + 68) / 4)
        risks = [
            "当前结论来自规则 baseline，不能替代音乐专业判断或成品试听",
            f"{request.creation_mode} 的类型适配来自规则映射，仍需人工确认是否符合真正创作目标",
            "没有真实音频，无法评价旋律、和声、音色质量、混音和可听性",
        ]
        if self.uses_vocals(request):
            risks.append("歌词与人声设计尚未试唱，无法评价可唱性、咬字、音域和真实演唱效果")
        elif self.vocal_status(request) == "undecided":
            risks.append("人声与歌词角色仍未决定，当前提案不能直接当作纯器乐生成包")
        if request.creation_mode == "remix_arrangement":
            risks.append("当前没有参考音频输入，不能评价原作结构、stems、调性、速度或可变换空间")
        if signals == ["open"]:
            risks.insert(0, "输入中缺少稳定语义信号，建议先补充场景、冲突和不希望出现的方向")
        return Critique(
            overall_score=overall,
            dimensions={
                "specificity": specificity,
                "internal_consistency": consistency,
                "differentiation_potential": differentiation,
                "evidence_strength": 42,
            },
            strengths=[
                f"主题锚点“{brief.keywords[0]}”贯穿 Brief、Music DNA 和结构",
                "动态变化由叙事段落承担，而不是只写抽象形容词",
                "生成包明确写出禁止项和来源边界",
            ],
            risks=risks,
            next_actions=[
                "用户先修改/确认创作类型、核心记忆点和不可妥协项",
                *( ["逐句审阅歌词并进行人工试唱，确认音域与措辞"] if self.uses_vocals(request) else [] ),
                "用一个合法模型候选与规则 baseline 做盲选，而不是直接覆盖",
                "进入真实生成前先锁定时长、人声方案、模型能力与预算",
            ],
            human_review_questions=[
                "哪一个声音元素最能代表这次作品，而不是代表某种曲风？",
                "当前曲式与创作类型是否一致，还是被规则 baseline 带偏？",
                (
                    "哪一句歌词最值得保留，哪一句最像占位文字？"
                    if self.uses_vocals(request)
                    else (
                        "这件作品需要人声、无主唱，还是继续保持未决？"
                        if self.vocal_status(request) == "undecided"
                        else "如果只能保留一个音乐材料，应该保留旋律、律动、和声还是音色？"
                    )
                ),
            ],
        )

    def _trace(
        self,
        now: datetime,
        request: CreateProjectRequest,
        brief: CreativeBrief,
        emotion: EmotionProfile,
        dna: MusicDNA,
        song_plan: SongPlan | None,
        arrangement: list[ArrangementSection],
        vocal_design: VocalDesign | None,
        sound_plan: SoundPlan,
        package: GenerationPackage,
        critique: Critique,
    ) -> list[AgentTraceStep]:
        specs = [
            ("Creative Analyst", "SUCCEEDED", request.inspiration[:100], brief.theme),
            ("Music Director", "SUCCEEDED", emotion.central_conflict, f"{dna.genre} / {dna.bpm} BPM"),
        ]
        if song_plan:
            specs.append(
                ("Songwriter", "SUCCEEDED", song_plan.perspective, f"{len(song_plan.sections)} lyric sections")
            )
        specs.append(("Composer", "SUCCEEDED", dna.dynamic_arc, f"{len(arrangement)} sections"))
        if vocal_design:
            specs.append(
                ("Vocal Designer", "SUCCEEDED", vocal_design.character, vocal_design.delivery)
            )
        specs.extend([
            ("Sound Designer", "SUCCEEDED", dna.mix_perspective, sound_plan.spatial_strategy),
            ("Prompt Engineer", "SUCCEEDED", f"{len(arrangement)} sections", package.adapter_mode),
            ("Critic", "NEEDS_REVIEW", package.provenance_note, f"score={critique.overall_score}"),
        ])
        return [
            AgentTraceStep(
                sequence=index,
                name=name,
                stage_key=name.lower().replace(" ", "_"),
                engine=ENGINE_NAME,
                engine_version=ENGINE_VERSION,
                status=status,
                input_summary=input_summary,
                output_summary=output_summary,
                started_at=now,
                completed_at=now,
            )
            for index, (name, status, input_summary, output_summary) in enumerate(specs, start=1)
        ]

    @staticmethod
    def _unique(items: list[str]) -> list[str]:
        return list(dict.fromkeys(items))

    @staticmethod
    def _emotional_thesis(signals: list[str]) -> str:
        if "lonely" in signals and "hope" in signals:
            return "希望不是孤独的反面，而是孤独中仍然能够被辨认的一条微弱信号"
        if "ancient" in signals and ("future" in signals or "urban" in signals):
            return "古老秩序与工业/算法系统同时存在，彼此不能完全翻译"
        if "vast" in signals and "quiet" in signals:
            return "宏大来自尺度和留白，而不是音量"
        return "让表面意象退后，由声音逐步揭示其中尚未解决的关系"

    @staticmethod
    def _central_conflict(signals: list[str]) -> str:
        if "lonely" in signals and "hope" in signals:
            return "疏离感与迟到的温暖信号"
        if "ancient" in signals and ("future" in signals or "urban" in signals):
            return "古老文明的时间尺度与工业/算法的即时性"
        if "vast" in signals and "quiet" in signals:
            return "巨大尺度与极低动作密度"
        if "urgent" in signals:
            return "控制与失控之间不断缩短的距离"
        return "具体画面与尚未命名的内在情绪"

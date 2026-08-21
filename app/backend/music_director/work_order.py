"""Deterministic work-order, rubric, task-graph, and request-budget planning."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Iterable
from typing import Literal

from .models import (
    AgentRunBudgetPolicy,
    AgentRunBudgetPolicyV2,
    CreateProjectRequest,
    CreativeContract,
    CreativeSourceAsset,
    CreativeWorkOrder,
    CreativeWorkOrderV2,
    RunEngine,
    TaskGraphNode,
    WorkAcceptanceCriterion,
    WorkAcceptanceRubric,
    WorkOrderConstraint,
    WorkOrderEvidence,
    WorkOrderPreference,
    WorkOrderProviderBoundary,
)
from .style_cues import describe_style_cue
from .lyrics_contract import parse_lyrics_seed


# Creative language-model work has no user-facing character/token quota. This value
# is only a generous local circuit breaker across the whole multi-stage run; it
# is intentionally far above a normal project and is not shown as a creative
# requirement.  A single provider request still respects the provider's real
# context window through the compiler.
DEFAULT_AGENT_TOKEN_BUDGET = {"instrumental": 1_000_000, "vocal": 1_000_000}
LEGACY_DEFAULT_AGENT_TOKEN_BUDGET = {"instrumental": 120_000, "vocal": 240_000}

# Recovery belongs to each stage, not to the whole Run.  One difficult stage
# must not consume the only retry that a later stage may need.
STRUCTURAL_REPAIRS_PER_STAGE = 2
TRANSIENT_RETRIES_PER_STAGE = 3

CREATION_MODE_ZH = {
    "undecided": "开放创作（类型待定）",
    "vocal_song": "人声歌曲",
    "instrumental_music": "器乐作品",
    "screen_score": "影视配乐",
    "game_score": "游戏音乐",
    "functional_music": "功能音乐",
    "remix_arrangement": "Remix / 改编",
    "experimental_sound": "实验声音",
}

VOCAL_MODE_ZH = {
    "instrumental": "纯器乐 / 无主唱",
    "vocal": "包含主唱 / 人声",
    "undecided": "人声角色待定",
}

VOCAL_PREFERENCE_ZH = {
    "agent_decides": "由 Agent 决定是否以及如何设计主唱",
    "male_lead": "男声主唱",
    "female_lead": "女声主唱",
    "duet": "男女对唱",
}

LYRICS_LANGUAGE_CHOICES = frozenset({"中文", "英文", "中英文"})


def uses_vocals(request: CreateProjectRequest) -> bool:
    return bool(
        request.creation_mode == "vocal_song"
        or request.vocals == "vocal"
        or request.lyrics_seed
        or request.vocal_direction
        or request.vocal_preference != "agent_decides"
    )


def build_agent_capability_graph(
    request: CreateProjectRequest,
    source_assets: Iterable[CreativeSourceAsset] = (),
) -> list[TaskGraphNode]:
    assets = list(source_assets)
    vocal = uses_vocals(request)
    source_kinds = sorted({asset.kind for asset in assets})
    source_summary = "、".join(source_kinds) if source_kinds else "项目文字"

    nodes = [
        TaskGraphNode(
            key="creative_work_order",
            label="Creative Work Order",
            kind="deterministic",
            selected=True,
            consumes_agent_request=False,
            reason="在生成式工作开始前冻结意图、证据、约束分类、验收标准、权限与预算。",
        ),
        TaskGraphNode(
            key="source_evidence_assembler",
            label="Source Evidence Assembler",
            kind="deterministic",
            selected=bool(assets),
            consumes_agent_request=False,
            reason=f"从{source_summary}组装带来源的证据，不把模型观察冒充为事实。",
            skip_reason=None if assets else "没有启用的外部创意素材；本次只使用项目字段。",
            depends_on=["creative_work_order"],
        ),
    ]

    def agent_node(
        key: str,
        label: str,
        reason: str,
        *,
        selected: bool = True,
        skip_reason: str | None = None,
        depends_on: list[str] | None = None,
    ) -> TaskGraphNode:
        return TaskGraphNode(
            key=key,
            label=label,
            kind="agent",
            selected=selected,
            consumes_agent_request=selected,
            reason=reason,
            skip_reason=skip_reason,
            depends_on=depends_on or [],
        )

    evidence_dependency = (
        "source_evidence_assembler" if assets else "creative_work_order"
    )
    nodes.extend(
        [
            agent_node(
                "understanding_and_direction",
                "Understanding & Direction",
                (
                    f"在同一次共享上下文中理解意图、{source_summary}与“{CREATION_MODE_ZH[request.creation_mode]}”，"
                    "形成创作假设和 Music DNA，不把内部专家交接变成串行关卡。"
                ),
                depends_on=[evidence_dependency],
            ),
            agent_node(
                "music_compiler",
                "Music Compiler",
                (
                    f"把方向发展成完整的 {request.target_duration_seconds} 秒作品包；"
                    "需要人声时在同一上下文完成歌词、演唱、编曲与生成交接。"
                ),
                depends_on=["understanding_and_direction"],
            ),
            agent_node(
                "evaluation_and_revision",
                "Evaluation & Revision",
                "审计意图兑现、音乐逻辑、证据边界与下一版变量，不声称已经听见未生成的音频。",
                depends_on=["music_compiler"],
            ),
        ]
    )
    return nodes


def build_task_graph(
    request: CreateProjectRequest,
    source_assets: Iterable[CreativeSourceAsset] = (),
) -> list[TaskGraphNode]:
    """Frozen specialist graph for historical work orders and resume tests.

    New product Runs use ``build_agent_capability_graph``. Keeping this compiler
    stable prevents persisted eight-stage Runs from changing their authorized
    graph or work-order hash during resume.
    """

    assets = list(source_assets)
    vocal = uses_vocals(request)
    source_kinds = sorted({asset.kind for asset in assets})
    source_summary = "、".join(source_kinds) if source_kinds else "项目文字"
    nodes = [
        TaskGraphNode(
            key="creative_work_order",
            label="Creative Work Order",
            kind="deterministic",
            selected=True,
            consumes_agent_request=False,
            reason="在生成式工作开始前冻结意图、证据、约束分类、验收标准、权限与预算。",
        ),
        TaskGraphNode(
            key="source_evidence_assembler",
            label="Source Evidence Assembler",
            kind="deterministic",
            selected=bool(assets),
            consumes_agent_request=False,
            reason=f"从{source_summary}组装带来源的证据，不把模型观察冒充为事实。",
            skip_reason=None if assets else "没有启用的外部创意素材；本次只使用项目字段。",
            depends_on=["creative_work_order"],
        ),
    ]

    def agent_node(
        key: str,
        label: str,
        reason: str,
        *,
        selected: bool = True,
        skip_reason: str | None = None,
        depends_on: list[str] | None = None,
    ) -> TaskGraphNode:
        return TaskGraphNode(
            key=key,
            label=label,
            kind="agent",
            selected=selected,
            consumes_agent_request=selected,
            reason=reason,
            skip_reason=skip_reason,
            depends_on=depends_on or [],
        )

    evidence_dependency = "source_evidence_assembler" if assets else "creative_work_order"
    nodes.extend(
        [
            agent_node(
                "creative_analyst",
                "Creative Analyst",
                f"理解意图内核和{source_summary}；公开未决问题，不提前锁死曲风或曲式。",
                depends_on=[evidence_dependency],
            ),
            agent_node(
                "music_director",
                "Music Director",
                f"为“{CREATION_MODE_ZH[request.creation_mode]}”形成音乐方向。",
                depends_on=["creative_analyst"],
            ),
            agent_node(
                "songwriter",
                "Songwriter",
                "作品明确需要人声，因此创作并保护完整的演唱材料。",
                selected=vocal,
                skip_reason=None if vocal else "项目不要求人声；擅自发明歌词会改变创作需求。",
                depends_on=["music_director"],
            ),
            agent_node(
                "composer",
                "Composer",
                f"把确认的方向发展成完整的 {request.target_duration_seconds} 秒音乐结构。",
                depends_on=["songwriter" if vocal else "music_director"],
            ),
            agent_node(
                "vocal_designer",
                "Vocal Designer",
                "作品明确需要主唱，因此设计原创且可执行的演唱角色。",
                selected=vocal,
                skip_reason=None if vocal else "未授权人声角色；调用人声设计会凭空增加表演者。",
                depends_on=["songwriter", "composer"],
            ),
            agent_node(
                "sound_designer",
                "Sound Designer",
                "根据作品类型定义前景、中景、背景、动态与空间角色。",
                depends_on=["composer", *(["vocal_designer"] if vocal else [])],
            ),
            agent_node(
                "prompt_engineer",
                "Prompt Engineer",
                "把结构化决策投射为仅供人工确认的生成交接包，不授权真实生成。",
                depends_on=["sound_designer"],
            ),
            agent_node(
                "critic",
                "Critic",
                "审计意图覆盖、内部一致性、证据边界和供应商投射。",
                depends_on=["prompt_engineer"],
            ),
        ]
    )
    return nodes


def planned_stage_names(task_graph: Iterable[TaskGraphNode]) -> list[str]:
    return [
        node.label
        for node in task_graph
        if node.kind == "agent" and node.selected and node.consumes_agent_request
    ]


def build_agent_budget(
    task_graph: Iterable[TaskGraphNode],
    *,
    engine: RunEngine,
    vocal: bool,
    max_total_tokens: int | None = None,
) -> AgentRunBudgetPolicy:
    planned = len(planned_stage_names(task_graph)) if engine != "heuristic" else 0
    repair = 1 if planned else 0
    return AgentRunBudgetPolicy(
        planned_agent_requests=planned,
        structural_repair_allowance=repair,
        max_agent_requests=planned + repair,
        max_total_tokens=(
            max_total_tokens
            if max_total_tokens is not None
            else LEGACY_DEFAULT_AGENT_TOKEN_BUDGET[
                "vocal" if vocal else "instrumental"
            ]
            if planned
            else 0
        ),
    )


def build_agent_budget_v2(
    task_graph: Iterable[TaskGraphNode],
    *,
    engine: RunEngine,
    vocal: bool,
    max_total_tokens: int | None = None,
) -> AgentRunBudgetPolicyV2:
    """Build the recovery-aware budget used by newly compiled work orders.

    ``build_agent_budget`` intentionally remains the frozen v1 compiler.  Keeping
    the two entry points separate prevents an application upgrade from silently
    changing a historical work-order hash during read, resume, or revision.
    """

    planned = len(planned_stage_names(task_graph)) if engine != "heuristic" else 0
    structural = planned * STRUCTURAL_REPAIRS_PER_STAGE
    transient = planned * TRANSIENT_RETRIES_PER_STAGE
    automatic = structural + transient
    return AgentRunBudgetPolicyV2(
        planned_agent_requests=planned,
        automatic_recovery_allowance=automatic,
        structural_repair_allowance=structural,
        transient_retry_allowance=transient,
        max_agent_requests=planned + automatic,
        max_total_tokens=(
            max_total_tokens
            if max_total_tokens is not None
            else DEFAULT_AGENT_TOKEN_BUDGET["vocal" if vocal else "instrumental"]
            if planned
            else 0
        ),
    )


def build_work_order(
    request: CreateProjectRequest,
    source_assets: Iterable[CreativeSourceAsset],
    *,
    source_revision: int,
    engine: RunEngine,
    model: str | None,
    task_graph: list[TaskGraphNode],
    max_total_tokens: int | None = None,
    created_at: datetime | None = None,
    contract_version: Literal["v1", "v2"] = "v1",
) -> CreativeWorkOrder | CreativeWorkOrderV2:
    assets = list(source_assets)
    vocal = uses_vocals(request)
    budget = (
        build_agent_budget_v2(
            task_graph,
            engine=engine,
            vocal=vocal,
            max_total_tokens=max_total_tokens,
        )
        if contract_version == "v2"
        else build_agent_budget(
            task_graph,
            engine=engine,
            vocal=vocal,
            max_total_tokens=max_total_tokens,
        )
    )
    hard = _hard_constraints(request, assets)
    preferences = _soft_preferences(request, assets)
    evidence = _evidence(request, assets)
    unresolved = []
    if request.creation_mode == "undecided":
        unresolved.append("由 Agent 判断哪一种作品类型最能服务已声明的使用与聆听目的。")
    if request.vocals == "undecided":
        unresolved.append("由 Agent 根据创作需要决定成品包含人声还是采用纯器乐，并在生成交接前收口。")
    unresolved.extend(
        f"图片《{asset.filename}》尚未经过多模态模型观察，不能推断其视觉语义。"
        for asset in assets
        if asset.kind == "image" and asset.analysis_status == "NEEDS_MULTIMODAL_ANALYSIS"
    )
    unresolved.extend(
        f"参考音频《{asset.filename}》只有物理分析与用户说明，尚无经过能力基准的语义听评。"
        for asset in assets
        if asset.kind == "audio"
    )
    open_variables = [
        "曲式与各段落比例",
        "曲风与跨风格机制",
        "和声与调性中心",
        "脉搏、拍号与节奏密度",
        "乐器配置与音区",
        "质感、空间视角与制作机制",
    ]
    if vocal or request.vocals == "undecided":
        open_variables.extend(["歌词视角与表达方式", "人声角色与演唱方式"])
    work_order_type = CreativeWorkOrderV2 if contract_version == "v2" else CreativeWorkOrder
    return work_order_type(
        source_revision=source_revision,
        intent_kernel=_intent_kernel(request),
        hard_constraints=hard,
        soft_preferences=preferences,
        challengeable_assumptions=[
            "需求暗示出的第一个曲风、曲式或乐器并不自动成为必选答案。",
            "更多层次、更响的动态和传统高潮并不自动等于更有效。",
            "参考材料是证据或灵感火花，不构成模仿既有作品或身份的许可。",
        ],
        open_creative_variables=open_variables,
        unresolved_questions=unresolved,
        evidence=evidence,
        acceptance_rubric=_acceptance_rubric(request),
        provider_boundary=WorkOrderProviderBoundary(
            text_engine=engine,
            text_model=model,
            text_direction_authorized=True,
            boundary=(
                "本次运行可以形成文字方向；若使用 Agent 引擎，只能在冻结预算内调用已声明的文本模型。"
                "它不能调用模型工具，也不能向 Eleven Music、MiniMax Music 或其他媒体生成器提交请求。"
            ),
        ),
        budget_boundary=budget,
        created_at=created_at or datetime.now(timezone.utc),
    )


def work_order_sha256(work_order: CreativeWorkOrder | CreativeWorkOrderV2) -> str:
    encoded = json.dumps(
        work_order.model_dump(mode="json"),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_creative_contract(
    request: CreateProjectRequest,
    source_assets: Iterable[CreativeSourceAsset],
    work_order: CreativeWorkOrder | CreativeWorkOrderV2,
) -> CreativeContract:
    """Flatten the frozen work order into one stage-to-stage creative handoff."""

    assets = list(source_assets)
    return CreativeContract(
        source_revision=work_order.source_revision,
        intent_kernel=work_order.intent_kernel,
        active_source_ids=[asset.id for asset in assets if asset.active],
        hard_constraints=[item.statement for item in work_order.hard_constraints],
        soft_preferences=[item.statement for item in work_order.soft_preferences],
        open_variables=[*work_order.open_creative_variables],
        unresolved_questions=[*work_order.unresolved_questions],
        quality_targets=[
            f"交付用途：{request.intent}",
            f"目标时长：{request.target_duration_seconds} 秒（供应商实际时长需独立核验）",
            "段落之间要有可感知的情绪/能量变化，而不是只满足可播放",
            "人声作品必须可唱、角色明确，不能把角色标签或制作说明唱进歌词",
        ],
        evidence_refs=[item.id for item in work_order.evidence],
        provider_boundary=work_order.provider_boundary.boundary,
    )


def creative_contract_sha256(contract: CreativeContract) -> str:
    encoded = json.dumps(
        contract.model_dump(mode="json"),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _intent_kernel(request: CreateProjectRequest) -> str:
    inspiration = " ".join(request.inspiration.split())
    return (
        f"《{request.title}》服务于“{request.intent}”。"
        f"创作内核：{inspiration or '没有独立文字描述；仅使用带来源标注的创意素材。'}"
    )


def _hard_constraints(
    request: CreateProjectRequest,
    assets: list[CreativeSourceAsset],
) -> list[WorkOrderConstraint]:
    constraints = [
        WorkOrderConstraint(
            id="intent-fact",
            statement=f"作品必须服务已声明的目标：{request.intent}。",
            category="fact",
            source="project_field",
            rationale="创作方向可以重构形式，但不能悄悄改变作品用途。",
        ),
        WorkOrderConstraint(
            id="duration-delivery",
            statement=f"成品目标时长为 {request.target_duration_seconds} 秒。",
            category="delivery",
            source="project_field",
            rationale="供应商能力可以影响交付方式，但项目目标必须始终可见、可测。",
        ),
        WorkOrderConstraint(
            id="originality-safety",
            statement="不得复制既有歌曲、模仿具名艺术家或克隆真实人物声音。",
            category="rights",
            source="system_policy",
            rationale="创意探索必须保持原创，并尊重身份与声音权利。",
        ),
    ]
    if request.creation_mode != "undecided":
        constraints.append(
            WorkOrderConstraint(
                id="creation-mode",
                statement=f"已确认的作品类型是：{CREATION_MODE_ZH[request.creation_mode]}。",
                category="fact",
                source="project_field",
                rationale="其他形式可以提供灵感，但不能替换已声明的交付类型。",
            )
        )
    if request.vocals != "undecided":
        constraints.append(
            WorkOrderConstraint(
                id="vocal-decision",
                statement=f"已确认的人声决定是：{VOCAL_MODE_ZH[request.vocals]}。",
                category="delivery",
                source="project_field",
                rationale="工作流不得违背用户明确选择，擅自增加或删除人声。",
            )
        )
    if request.lyrics_language in LYRICS_LANGUAGE_CHOICES and uses_vocals(request):
        constraints.append(
            WorkOrderConstraint(
                id="lyrics-language",
                statement=f"已确认的演唱歌词语言是：{request.lyrics_language}。",
                category="delivery",
                source="project_field",
                rationale="歌词语言、语流与咬字必须贯穿方案及 Provider 交接，不能只作为页面标签。",
            )
        )
    if request.vocal_preference != "agent_decides":
        constraints.append(
            WorkOrderConstraint(
                id="vocal-preference",
                statement=f"用户希望的主唱表现是：{VOCAL_PREFERENCE_ZH[request.vocal_preference]}。这是演唱倾向，不是现实歌手身份、声音克隆或逐句分配保证。",
                category="delivery",
                source="project_field",
                rationale="当前普通生成接口以歌词和提示词传递主唱倾向；产品必须记录其可控边界。",
            )
        )
    if request.lyrics_seed and request.lyrics_fidelity == "preserve_exact":
        parsed_lyrics = parse_lyrics_seed(request.lyrics_seed, project_title=request.title)
        preservation_rule = (
            "没有识别到演唱歌词；不得把标题、注释或分隔符误当成歌词"
            if not parsed_lyrics.lyric_lines
            else "逐字、逐行、按原顺序和最低重复次数保留；允许新增原创歌词，但新增后来源必须标记为 mixed；"
            "不得用固定段数或行数判断用户素材是否已经完整"
        )
        constraints.append(
            WorkOrderConstraint(
                id="supplied-lyrics",
                statement=(
                    f"用户素材中识别出 {len(parsed_lyrics.lyric_lines)} 行演唱歌词、"
                    f"{len(parsed_lyrics.stanzas)} 个歌词段落；{preservation_rule}；"
                    f"另分类 {len(parsed_lyrics.title_lines)} 行标题、"
                    f"{len(parsed_lyrics.section_labels)} 个段落标签、"
                    f"{len(parsed_lyrics.separator_lines)} 行分隔符、"
                    f"{len(parsed_lyrics.note_lines)} 行注释和"
                    f"{len(parsed_lyrics.context_lines)} 行副标题/署名；这些不作为演唱歌词。"
                    f"原始来源 SHA-256={parsed_lyrics.raw_sha256_source}。"
                ),
                category="rights",
                source="user",
                rationale="用户明确选择了逐字保留；只有这一模式会启用逐行确定性合同。",
            )
        )
    for asset in assets:
        if asset.kind == "audio":
            constraints.append(
                WorkOrderConstraint(
                    id=f"audio-rights-{asset.id}"[:120],
                    statement=(
                        f"参考音频《{asset.filename}》的权利依据是 {asset.audio_rights_basis}；"
                        "仅允许分析与原创转化，不允许翻唱、声音克隆、身份模仿或复制作品表达。"
                    ),
                    category="rights",
                    source="source_asset",
                    rationale="上传权利声明定义可执行边界，不等于取得额外的生成或身份授权。",
                )
            )
            if asset.audio_avoid_intent:
                constraints.append(
                    WorkOrderConstraint(
                        id=f"audio-avoid-{asset.id}"[:120],
                        statement=f"使用《{asset.filename}》时必须避免：{asset.audio_avoid_intent}",
                        category="rights",
                        source="user",
                        rationale="用户明确排除的内容是不可被创意偏好覆盖的边界。",
                    )
                )
        if asset.fidelity in {"preserve_meaning", "quote_or_fact"}:
            constraints.append(
                WorkOrderConstraint(
                    id=f"source-fidelity-{asset.id}"[:120],
                    statement=f"素材《{asset.filename}》要求遵守 fidelity={asset.fidelity}。",
                    category="fact" if asset.fidelity == "quote_or_fact" else "delivery",
                    source="source_asset",
                    rationale="素材使用合同决定哪些内容可以转化、哪些必须保留。",
                )
            )
    return constraints


def _soft_preferences(
    request: CreateProjectRequest,
    assets: list[CreativeSourceAsset],
) -> list[WorkOrderPreference]:
    preferences = [
        WorkOrderPreference(
            id=f"keyword-{index}",
            statement=f"当关键词“{keyword}”能增强作品时再使用它，不把它当成风格命令。",
            source="project_field",
        )
        for index, keyword in enumerate(request.keywords, start=1)
    ]
    preferences.extend(
        WorkOrderPreference(
            id=f"style-tag-{index}",
            statement=describe_style_cue(tag),
            source="project_field",
            challengeable=False,
        )
        for index, tag in enumerate(request.style_tags, start=1)
    )
    if request.reference_notes:
        preferences.append(
            WorkOrderPreference(
                id="reference-notes",
                statement=request.reference_notes[:1200],
                source="user",
            )
        )
    if request.vocal_direction:
        preferences.append(
            WorkOrderPreference(
                id="vocal-direction",
                statement=request.vocal_direction,
                source="user",
            )
        )
    if request.lyrics_language not in LYRICS_LANGUAGE_CHOICES:
        preferences.append(
            WorkOrderPreference(
                id="lyrics-language-open",
                statement="歌词语言由 Agent 依据用户材料、作品用途和可唱性决定；方案必须明确实际采用的语言。",
                source="project_field",
            )
        )
    if request.lyrics_seed and request.lyrics_fidelity == "preserve_meaning":
        preferences.append(
            WorkOrderPreference(
                id="supplied-lyrics-meaning",
                statement=(
                    "保留用户歌词材料的核心含义、叙事事实与情感冲突；"
                    "允许为可唱性、旋律、节奏和结构改写，不启用逐字匹配关卡。"
                ),
                source="user",
            )
        )
    elif request.lyrics_seed and request.lyrics_fidelity == "inspiration_only":
        preferences.append(
            WorkOrderPreference(
                id="supplied-lyrics-inspiration",
                statement=(
                    "将用户歌词材料仅作为创意起点；允许重构视角、叙事、意象、结构和用词，"
                    "仍需保持原创并准确标记新歌词来源。"
                ),
                source="user",
            )
        )
    preferences.extend(
        WorkOrderPreference(
            id=f"open-source-{asset.id}"[:120],
            statement=f"把《{asset.filename}》作为创意火花，而不是必须服从的命令。",
            source="source_asset",
        )
        for asset in assets
        if asset.fidelity == "open_interpretation"
    )
    preferences.extend(
        WorkOrderPreference(
            id=f"audio-borrow-{asset.id}"[:120],
            statement=f"可从《{asset.filename}》借鉴：{asset.audio_borrow_intent}",
            source="user",
        )
        for asset in assets
        if asset.kind == "audio" and asset.audio_borrow_intent
    )
    return preferences


def _evidence(
    request: CreateProjectRequest,
    assets: list[CreativeSourceAsset],
) -> list[WorkOrderEvidence]:
    evidence = [
        WorkOrderEvidence(
            id="project-brief",
            source_kind="project_fields",
            provenance="用户填写的项目字段",
            confidence="user_stated",
            observation=_intent_kernel(request),
            boundary="这是用户陈述的意图，不是生成作品已经满足需求的证明。",
        )
    ]
    for asset in assets:
        if asset.kind == "audio":
            analysis = asset.deterministic_audio_analysis
            physical = (
                f"文件={asset.filename}；时长={asset.duration_seconds}s；codec={asset.codec}；"
                f"sample_rate={asset.sample_rate_hz}Hz；channels={asset.channels}；"
                f"peak={analysis.peak_dbfs}dBFS；RMS={analysis.rms_dbfs}dBFS；"
                f"silence={analysis.silence_fraction}；clipping={analysis.clipping_fraction}。"
                if analysis
                else f"文件={asset.filename}；物理分析不可用。"
            )
            evidence.append(
                WorkOrderEvidence(
                    id=f"source-{asset.id}"[:240],
                    source_kind="audio",
                    provenance=f"对《{asset.filename}》的本地文件与 PCM 确定性分析",
                    confidence="direct_observation",
                    observation=physical[:1200],
                    boundary=asset.analysis_boundary,
                    source_sha256=asset.sha256,
                )
            )
            evidence.append(
                WorkOrderEvidence(
                    id=f"source-intent-{asset.id}"[:240],
                    source_kind="audio_user_contract",
                    provenance=f"用户填写的《{asset.filename}》参考用途",
                    confidence="user_stated",
                    observation=(
                        f"希望借鉴：{asset.audio_borrow_intent}；"
                        f"希望避免：{asset.audio_avoid_intent or '未补充'}"
                    )[:1200],
                    boundary="这是用户的创作意图与权利声明，不是系统听出的音频内容。",
                    source_sha256=asset.sha256,
                )
            )
            continue
        if asset.semantic_analysis is not None:
            observation = asset.semantic_analysis.content
            confidence = "model_observation"
            provenance = f"MiniMax 对《{asset.filename}》的视觉观察证据"
            boundary = asset.semantic_analysis.evidence_boundary
        elif asset.extracted_text:
            observation = asset.extracted_text
            confidence = "direct_observation"
            provenance = f"从《{asset.filename}》确定性提取的文字"
            boundary = asset.analysis_boundary
        elif asset.user_note:
            observation = asset.user_note
            confidence = "user_stated"
            provenance = f"用户附在《{asset.filename}》上的说明"
            boundary = asset.analysis_boundary
        else:
            observation = f"{asset.filename}；类型={asset.kind}；分析状态={asset.analysis_status}"
            confidence = "direct_observation"
            provenance = "仅物理素材元数据"
            boundary = asset.analysis_boundary
        evidence.append(
            WorkOrderEvidence(
                id=f"source-{asset.id}"[:240],
                source_kind=asset.kind,
                provenance=provenance,
                confidence=confidence,  # type: ignore[arg-type]
                observation=" ".join(observation.split())[:1200],
                boundary=boundary,
                source_sha256=asset.sha256,
            )
        )
    return evidence


def _acceptance_rubric(request: CreateProjectRequest) -> WorkAcceptanceRubric:
    vocal = uses_vocals(request)
    criteria = [
        WorkAcceptanceCriterion(
            id="intent-service",
            layer="creative",
            dimension="创作意图",
            requirement=f"音乐决策必须真正服务“{request.intent}”，而不是只复述需求文字。",
            evidence_required="human_review",
        ),
        WorkAcceptanceCriterion(
            id="duration-target",
            layer="contract",
            dimension="成品时长",
            requirement=f"交付音频必须以项目 {request.target_duration_seconds} 秒目标进行物理测量。",
            hard_failure=True,
            evidence_required="physical_audio",
        ),
        WorkAcceptanceCriterion(
            id="originality-rights",
            layer="contract",
            dimension="原创与权利",
            requirement="提交给供应商的材料必须原创、非模仿，且不得包含声音克隆指令。",
            hard_failure=True,
            evidence_required="structured_direction",
        ),
        WorkAcceptanceCriterion(
            id="emotional-trajectory",
            layer="music",
            dimension="情绪轨迹",
            requirement="实际可听见的情绪轨迹必须支撑意图内核与已声明的核心冲突。",
            evidence_required="audio_review",
        ),
        WorkAcceptanceCriterion(
            id="structural-function",
            layer="music",
            dimension="完整结构",
            requirement=f"实际可听见的曲式必须完整，并符合“{CREATION_MODE_ZH[request.creation_mode]}”的作品类型。",
            evidence_required="audio_review",
        ),
    ]
    if vocal:
        criteria.extend(
            [
                WorkAcceptanceCriterion(
                    id="lyrics-completeness",
                    layer="contract",
                    dimension="歌词完整度",
                    requirement=(
                        "提交给供应商的歌词必须与已审阅 SongPlan 的演唱内容一致；"
                        "不预设固定段落数或行数。"
                    ),
                    hard_failure=True,
                    evidence_required="structured_direction",
                ),
                WorkAcceptanceCriterion(
                    id="vocal-singability",
                    layer="music",
                    dimension="演唱可执行性",
                    requirement="歌词、旋律、分句、发音和音域必须在音频中可唱、可懂。",
                    evidence_required="audio_review",
                ),
            ]
        )
        if request.lyrics_seed and request.lyrics_fidelity == "preserve_exact":
            criteria.append(
                WorkAcceptanceCriterion(
                    id="lyrics-exact-preservation",
                    layer="contract",
                    dimension="用户歌词逐字保留",
                    requirement="用户识别为演唱内容的每行必须逐字、按顺序与最低重复次数保留。",
                    hard_failure=True,
                    evidence_required="structured_direction",
                )
            )
        elif request.lyrics_seed and request.lyrics_fidelity == "preserve_meaning":
            criteria.append(
                WorkAcceptanceCriterion(
                    id="lyrics-meaning-preservation",
                    layer="creative",
                    dimension="用户歌词语义保留",
                    requirement="改写后的歌词应保留用户材料的核心含义与叙事事实。",
                    evidence_required="human_review",
                )
            )
    elif request.vocals == "instrumental" or request.creation_mode == "instrumental_music":
        criteria.append(
            WorkAcceptanceCriterion(
                id="instrumental-boundary",
                layer="contract",
                dimension="纯器乐边界",
                requirement="交付作品不得引入未经要求的主唱或演唱歌词。",
                hard_failure=True,
                evidence_required="audio_review",
            )
        )
    else:
        criteria.append(
            WorkAcceptanceCriterion(
                id="agent-vocal-decision",
                layer="contract",
                dimension="人声与歌词决策",
                requirement=(
                    "用户未指定时由 Agent 依据作品需要决定人声或纯器乐；生成交接不得保留 "
                    "undecided。选择人声必须交付完整歌词与演唱设计，选择纯器乐必须不含演唱材料。"
                ),
                hard_failure=True,
                evidence_required="structured_direction",
            )
        )
    if request.creation_mode == "screen_score":
        criteria.append(
            WorkAcceptanceCriterion(
                id="screen-narrative-fit",
                layer="music",
                dimension="画面叙事适配",
                requirement="结构、动态和频谱密度必须服务场景功能，且不能遮蔽已声明的对白空间。",
                evidence_required="audio_review",
            )
        )
    elif request.creation_mode == "game_score":
        criteria.append(
            WorkAcceptanceCriterion(
                id="game-state-fit",
                layer="music",
                dimension="交互连续性",
                requirement="循环或状态切换必须在声明的边界上保持音乐连续。",
                evidence_required="audio_review",
            )
        )
    elif request.creation_mode == "functional_music":
        criteria.append(
            WorkAcceptanceCriterion(
                id="functional-fatigue",
                layer="music",
                dimension="持续使用",
                requirement="作品必须在持续聆听中支持声明的功能，不能出现破坏用途的疲劳事件。",
                evidence_required="human_review",
            )
        )
    return WorkAcceptanceRubric(criteria=criteria)

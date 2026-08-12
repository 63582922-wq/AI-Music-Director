"""Bounded Creative Search contracts with no provider-generation side effects."""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from .models import (
    CreativeProject,
    CreativeSearchRound,
    SearchBudgetPolicy,
    SearchRole,
)
from .work_order import (
    build_agent_capability_graph as build_task_graph,
    build_work_order,
    work_order_sha256,
)


class CreativeSearchContractError(ValueError):
    pass


ACTIVE_SEARCH_STATUSES = {"DRAFT", "READY", "RUNNING", "PARTIAL"}


ROLE_CONTRACTS: dict[SearchRole, dict[str, object]] = {
    "core": {
        "objective": "建立最忠于用户核心意图、可直接评审的基线方向。",
        "must_do": [
            "把核心情绪冲突落实为明确的曲式、节奏、配器与制作选择",
            "避免为了显得创新而偏离用户事实",
        ],
        "risk": "可能过于稳妥，成为其他方向都只做表面换词的中心。",
        "expected_learning": "确认这个作品不可丢失的最低成立条件。",
    },
    "counterfactual": {
        "objective": "推翻基线最显眼的第一直觉，同时仍服务同一创作意图。",
        "must_do": [
            "至少在三个结构维度上与基线相反，而不是换同义形容词",
            "明确挑战了哪些基线假设以及为什么值得冒险",
        ],
        "risk": "反直觉动作可能牺牲可读性或情绪命中率。",
        "expected_learning": "验证第一直觉是否真是必要条件。",
    },
    "minimal": {
        "objective": "用更少的材料、层次和动作验证表达本体。",
        "must_do": [
            "主动删去非必要声部或段落动作",
            "通过留白、重复或有限材料建立完整结构，而非未完成草稿",
        ],
        "risk": "材料减少后可能缺少推进力或记忆点。",
        "expected_learning": "识别哪些音乐材料是真正承担表达的核心。",
    },
    "wildcard": {
        "objective": "提出一个受控但真正偏离默认解法的高信息量假设。",
        "must_do": [
            "至少在三个结构维度上采用非默认机制",
            "保留可生成、可评审和可回退的边界",
        ],
        "risk": "新颖机制可能压过作品本身或增加生成不确定性。",
        "expected_learning": "发现常规搜索空间之外是否存在更强的作品身份。",
    },
}


def create_search_round(
    project: CreativeProject,
    *,
    budget_policy: SearchBudgetPolicy,
    engine: str = "creative_agent",
    model: str | None = None,
    round_id: str | None = None,
    created_at: datetime | None = None,
) -> CreativeSearchRound:
    """Freeze one local round without starting a run or authorizing music."""

    if engine not in {"creative_agent", "deepseek"}:
        raise CreativeSearchContractError(
            "Creative Search requires the creative Agent or a historical DeepSeek route"
        )
    if any(search_round.status in ACTIVE_SEARCH_STATUSES for search_round in project.search_rounds):
        raise CreativeSearchContractError("project already has an active creative search round")
    now = created_at or datetime.now(timezone.utc)
    active_sources = [asset.model_copy(deep=True) for asset in project.source_assets if asset.active]
    task_graph = build_task_graph(project.source, active_sources)
    work_order = build_work_order(
        project.source,
        active_sources,
        source_revision=project.revision,
        engine=engine,
        model=model,
        task_graph=task_graph,
        created_at=now,
        contract_version="v2",
    )
    return CreativeSearchRound(
        id=round_id or str(uuid4()),
        project_id=project.id,
        source_revision=project.revision,
        source_snapshot=project.source.model_copy(deep=True),
        source_asset_snapshot=active_sources,
        task_graph=task_graph,
        work_order=work_order,
        work_order_sha256=work_order_sha256(work_order),
        engine=engine,
        model=model,
        budget_policy=budget_policy.model_copy(deep=True),
        created_at=now,
        updated_at=now,
    )


def role_search_context(search_round: CreativeSearchRound, role: SearchRole) -> dict[str, object]:
    """Return the frozen, stage-independent role instruction for one model run."""

    contract = ROLE_CONTRACTS[role]
    return {
        "search_round_id": search_round.id,
        "source_revision": search_round.source_revision,
        "work_order_sha256": search_round.work_order_sha256,
        "role": role,
        "objective": contract["objective"],
        "must_do": contract["must_do"],
        "risk": contract["risk"],
        "expected_learning": contract["expected_learning"],
        "quality_contract": {
            "pairwise_minimum_structural_differences": 3,
            "dimensions": [
                "arrangement",
                "harmony",
                "rhythm",
                "instrumentation",
                "vocal_persona",
                "production",
            ],
            "wording_only_changes_do_not_count": True,
        },
        "external_generation_authorized": False,
    }

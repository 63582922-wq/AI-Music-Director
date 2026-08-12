"use client";

import Link from "next/link";
import { useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowLeft,
  Archive,
  ArrowRight,
  Check,
  CircleNotch,
  Headphones,
  Heart,
  Image as ImageIcon,
  MagicWand,
  MusicNotes,
  Paperclip,
  Plus,
  SlidersHorizontal,
  Trash,
  Waveform,
  X,
} from "@phosphor-icons/react";
import { api, explainError } from "@/lib/api";
import type {
  CreativeStance,
  CreativeProject,
  DirectionRun,
  DirectionRunPreflight,
  GenerationBatch,
  GenerationBatchPreview,
  GenerationBatchRoutePreview,
  GenerationSelectionMode,
  GenerationAdapterId,
  GenerationJob,
  GenerationTake,
  ProjectSummary,
  TakeComparisonEvidence,
  TakeFeedbackProposal,
  TakeFeedbackSelection,
  TrashEntry,
  UserRevisionBasis,
} from "@/lib/types";

const modeLabels: Record<string, string> = {
  undecided: "开放创作",
  vocal_song: "歌曲",
  instrumental_music: "纯音乐",
  screen_score: "影视配乐",
  game_score: "游戏配乐",
  functional_music: "功能音乐",
  remix_arrangement: "改编",
  experimental_sound: "实验声音",
};

const vocalLabels: Record<string, string> = {
  undecided: "由 Agent 结合方案决定",
  vocal: "人声作品",
  instrumental: "纯器乐",
};

const providerLabels: Record<string, string> = {
  elevenlabs: "Eleven Music",
  minimax: "MiniMax Music",
  mureka: "Mureka",
  stability: "Stable Audio",
  sunoapi_org: "SunoAPI.org",
};

const generationAdapterLabels: Record<string, string> = {
  eleven_music: "Eleven Music",
  minimax_music: "MiniMax Music",
  mureka_music: "Mureka",
  stable_audio: "Stable Audio",
  sunoapi_org: "SunoAPI.org",
};

const stageLabels: Record<string, string> = {
  starting: "准备创作上下文",
  queued: "等待开始",
  understanding_and_direction: "理解你的灵感",
  music_compilation: "把感觉写成音乐方案",
  evaluation_and_revision: "检查方案是否自洽",
  revision_auditor: "核对这次修改",
  human_review: "方案已完成",
  resume_queued: "继续完成上次的创作",
};

const creativeModelLabels: Record<string, string> = {
  minimax_m3: "MiniMax M3",
  deepseek: "DeepSeek",
};

const provenanceStageLabels: Record<string, string> = {
  understanding_and_direction: "创作理解",
  music_compilation: "音乐方案",
  evaluation_and_revision: "方案核对",
  revision_auditor: "修改核对",
};

const creativeStanceModeLabels: Record<CreativeStance["mode"], string> = {
  source_faithful: "贴近来源",
  atmosphere_first: "氛围优先",
  counter_narrative: "反向叙事",
  user_directed: "按你的叙事",
};

type PlanEditScope = "lyrics" | "arrangement" | "overall";

function dateLabel(value: string) {
  return new Intl.DateTimeFormat("zh-CN", { month: "short", day: "numeric" }).format(new Date(value));
}

function stageLabel(stage: string | null | undefined) {
  if (!stage) return "整理创作方案";
  return stageLabels[stage] ?? stage.replaceAll("_", " ");
}

function textItems(items: unknown): string[] {
  return Array.isArray(items)
    ? items.filter((item): item is string => typeof item === "string").map((item) => item.trim()).filter(Boolean)
    : [];
}

function textValue(value: unknown) {
  return typeof value === "string" ? value.trim() : "";
}

function modelLabel(provider: string) {
  return creativeModelLabels[provider] ?? null;
}

function planModelProvenance(run: DirectionRun | null) {
  if (!run) return null;
  const finalSuccessByStage = new Map<string, DirectionRun["stage_attempts"][number]>();
  for (const attempt of run.stage_attempts) {
    if (attempt.status !== "SUCCEEDED" || !modelLabel(attempt.provider)) continue;
    const current = finalSuccessByStage.get(attempt.stage_key);
    if (!current || attempt.ordinal >= current.ordinal) finalSuccessByStage.set(attempt.stage_key, attempt);
  }
  const finalStages = [...finalSuccessByStage.values()];
  if (finalStages.length === 0) return null;

  const primaryStage = finalStages.find((attempt) => attempt.stage_key === "understanding_and_direction")
    ?? finalStages.toSorted((left, right) => left.ordinal - right.ordinal)[0];
  const primaryProvider = primaryStage.provider;
  const primaryLabel = modelLabel(primaryProvider);
  if (!primaryLabel) return null;

  const alternateStages = finalStages.filter((attempt) => attempt.provider !== primaryProvider);
  if (alternateStages.length === 0) return `本版主创：${primaryLabel}`;

  const alternateProviders = [...new Set(alternateStages.map((attempt) => attempt.provider))];
  const contributions = alternateProviders.flatMap((provider) => {
    const providerLabel = modelLabel(provider);
    if (!providerLabel) return [];
    const stages = alternateStages.filter((attempt) => attempt.provider === provider);
    const stageNames = stages
      .map((attempt) => provenanceStageLabels[attempt.stage_key])
      .filter((label): label is string => Boolean(label));
    if (stageNames.length === 0) return [];
    const usedFallback = stages.some((attempt) => run.stage_attempts.some((candidate) => (
      candidate.stage_key === attempt.stage_key
      && candidate.status === "FAILED"
      && candidate.provider === primaryProvider
    )));
    const stageText = joinChineseLabels([...new Set(stageNames)]);
    return [`${stageText}由 ${providerLabel}${usedFallback ? "兜底" : "完成"}`];
  });
  return contributions.length > 0
    ? `本版主创：${primaryLabel}；${contributions.join("；")}`
    : `本版主创：${primaryLabel}`;
}

function jobTakeIds(job: GenerationJob) {
  return [...new Set([...(job.take_id ? [job.take_id] : []), ...job.take_ids])];
}

type TakeProvenanceState = "verified" | "manual" | "incomplete";

type TakeProvenance = {
  run: DirectionRun | null;
  versionLabel: string | null;
  planRun: DirectionRun | null;
  job: GenerationJob | null;
  providerLabel: string;
  modelLabel: string | null;
  state: TakeProvenanceState;
  note: string;
};

type VerifiedJobPair = {
  job: GenerationJob;
  takes: [GenerationTake, GenerationTake];
};

type VerifiedBatchComparison = {
  batch: GenerationBatch;
  takes: GenerationTake[];
};

function takeProviderLabel(take: GenerationTake, job: GenerationJob | null) {
  const provider = take.provider?.trim();
  if (provider) return providerLabels[provider] ?? provider;
  const jobProvider = job?.provider?.trim();
  if (jobProvider) return providerLabels[jobProvider] ?? jobProvider;
  const adapter = take.adapter ?? job?.adapter ?? null;
  return adapter ? generationAdapterLabels[adapter] ?? adapter : "来源服务未记录";
}

function takeProvenance(
  project: CreativeProject,
  take: GenerationTake,
  creativeRuns: DirectionRun[],
): TakeProvenance {
  const runId = typeof take.run_id === "string" ? take.run_id : "";
  const run = project.runs.find((candidate) => candidate.id === runId) ?? null;
  const versionIndex = creativeRuns.findIndex((candidate) => candidate.id === runId);
  const versionLabel = versionIndex >= 0 ? `V${versionIndex + 1}` : run ? "历史方案" : null;
  const jobId = typeof take.generation_job_id === "string" && take.generation_job_id ? take.generation_job_id : null;
  const job = jobId ? project.generation_jobs.find((candidate) => candidate.id === jobId) ?? null : null;
  const providerLabel = takeProviderLabel(take, job);
  const modelLabel = take.model_id ?? job?.model_id ?? null;

  if (!run) {
    return {
      run: null,
      versionLabel: null,
      planRun: null,
      job,
      providerLabel,
      modelLabel,
      state: "incomplete",
      note: "这首音频没有关联到可用的方案版本。为了避免把别的方案或歌词错配给它，当前不展示方案与歌词。",
    };
  }

  const jobMatchesTake = Boolean(
    job
    && job.status === "VERIFIED"
    && job.run_id === run.id
    && jobTakeIds(job).includes(take.id),
  );
  const generatedWithoutVerifiedJob = take.origin === "generated_api" && !jobMatchesTake;
  const linkedJobMismatch = Boolean(jobId && !jobMatchesTake);
  if (generatedWithoutVerifiedJob || linkedJobMismatch) {
    return {
      run,
      versionLabel,
      planRun: null,
      job,
      providerLabel,
      modelLabel,
      state: "incomplete",
      note: "这首音频的方案或平台任务记录不完整。为了避免把当前方案误当成它的来源，当前不展示方案与歌词。",
    };
  }

  if (take.origin === "manual_import" || take.origin === "manual_reconciliation") {
    return {
      run,
      versionLabel,
      planRun: run,
      job: null,
      providerLabel,
      modelLabel,
      state: "manual",
      note: take.origin === "manual_reconciliation"
        ? "这是人工核对后导回的音频；方案归属已保留，平台结果以人工核对记录为准。"
        : "这是人工导入的音频；方案归属已保留，未把它当作平台生成结果。",
    };
  }

  return {
    run,
    versionLabel,
    planRun: run,
    job,
    providerLabel,
    modelLabel,
    state: "verified",
    note: "音频、方案版本与已核验的平台任务一致。",
  };
}

function exactVerifiedJobPair(project: CreativeProject, job: GenerationJob): VerifiedJobPair | null {
  if (job.status !== "VERIFIED") return null;
  const ids = job.take_ids;
  if (ids.length !== 2 || new Set(ids).size !== 2) return null;
  if (job.take_id && !ids.includes(job.take_id)) return null;
  const takeById = new Map(project.takes.map((take) => [take.id, take]));
  const takes = ids.map((id) => takeById.get(id));
  if (takes.some((take): take is undefined => !take)) return null;
  const pair = takes as [GenerationTake, GenerationTake];
  if (pair.some((take) => take.run_id !== job.run_id || take.generation_job_id !== job.id)) return null;
  return { job, takes: pair };
}

function verifiedPairForRun(project: CreativeProject, run: DirectionRun | null): VerifiedJobPair | null {
  if (!run) return null;
  return [...project.generation_jobs]
    .reverse()
    .filter((job) => job.run_id === run.id)
    .map((job) => exactVerifiedJobPair(project, job))
    .find((pair): pair is VerifiedJobPair => pair !== null) ?? null;
}

function verifiedMultiModelBatchForRun(
  project: CreativeProject,
  run: DirectionRun | null,
): VerifiedBatchComparison | null {
  if (!run) return null;
  const jobById = new Map(project.generation_jobs.map((job) => [job.id, job]));
  const takeById = new Map(project.takes.map((take) => [take.id, take]));
  for (const batch of [...(project.generation_batches ?? [])].reverse()) {
    if (batch.run_id !== run.id || batch.total_generation_requests < 2) continue;
    const jobIds = [...new Set(batch.job_ids)];
    const routeJobIds = new Set(batch.routes.map((route) => route.job_id));
    if (jobIds.length < 2 || jobIds.length !== routeJobIds.size || jobIds.some((id) => !routeJobIds.has(id))) continue;
    const verifiedJobs = jobIds
      .map((id) => jobById.get(id))
      .filter((job): job is GenerationJob => Boolean(job));
    if (verifiedJobs.length !== jobIds.length || verifiedJobs.some((job) => job.status !== "VERIFIED" || job.run_id !== run.id)) continue;
    const modelRoutes = new Set(verifiedJobs.map((job) => `${job.adapter}:${job.model_id}`));
    if (modelRoutes.size < 2) continue;
    const takeIds = [...new Set(verifiedJobs.flatMap(jobTakeIds))];
    const resolvedTakes = takeIds
      .map((id) => takeById.get(id))
      .filter((take): take is GenerationTake => Boolean(take));
    if (resolvedTakes.length < 2 || resolvedTakes.length !== takeIds.length) continue;
    if (resolvedTakes.some((take) => {
      const job = take.generation_job_id ? jobById.get(take.generation_job_id) : null;
      return !job || !jobIds.includes(job.id) || take.run_id !== run.id || job.run_id !== run.id;
    })) continue;
    return { batch, takes: resolvedTakes };
  }
  return null;
}

function joinChineseLabels(labels: string[]) {
  if (labels.length <= 1) return labels[0] ?? "";
  if (labels.length === 2) return `${labels[0]} 和 ${labels[1]}`;
  return `${labels.slice(0, -1).join("、")} 和 ${labels.at(-1)}`;
}

function generationJobState(job: GenerationJob, expectedOutputs: number) {
  const outputs = jobTakeIds(job).length;
  if (job.status === "VERIFIED") return { tone: "done", label: `已收到 ${outputs || expectedOutputs} 个版本` };
  if (job.status === "SUBMITTING") return { tone: "active", label: "正在生成" };
  if (job.status === "AWAITING_AUTHORIZATION") return { tone: "waiting", label: `尚未开始 · 预计 ${expectedOutputs} 个版本` };
  if (job.status === "UNKNOWN_SUBMISSION") return { tone: "checking", label: "已提交 · 正在核对结果" };
  return { tone: "failed", label: "这次未完成" };
}

function displayProjectTitle(rawTitle: string, run: DirectionRun | null) {
  const looksImported = rawTitle.length > 36 || rawTitle.includes("_cgi-bin_") || rawTitle.includes("/");
  return looksImported && run?.outputs.song_plan?.working_title
    ? run.outputs.song_plan.working_title
    : rawTitle;
}

function lyricsForEditing(run: DirectionRun | null) {
  return run?.outputs.song_plan?.sections
    .filter((section) => section.section_type === "vocal" && section.lyrics.length > 0)
    .map((section) => `[${section.name}]\n${section.lyrics.join("\n")}`)
    .join("\n\n") ?? "";
}

function userRevisionBasis(run: DirectionRun | null): UserRevisionBasis | null {
  const basis = run?.revision_basis;
  if (
    run?.run_purpose !== "user_refinement"
    || !basis
    || !("scope" in basis)
    || !("replacement_lyrics" in basis)
  ) return null;
  return basis as UserRevisionBasis;
}

function isUserProjectTitle(title: string) {
  return !/(系统|验收|测试|fixture)/i.test(title);
}

function userFacingRuns(project: CreativeProject) {
  return project.runs.filter((run) => !run.search_round_id && !run.search_role);
}

function preferredRun(project: CreativeProject) {
  const runs = userFacingRuns(project);
  return [...runs].reverse().find((run) => ["QUEUED", "RUNNING"].includes(run.status))
    ?? [...runs].reverse().find((run) => ["SUCCEEDED", "NEEDS_REVIEW"].includes(run.status))
    ?? runs.find((run) => run.id === project.selected_run_id)
    ?? runs.at(-1)
    ?? null;
}

function friendlyWorkspaceError(caught: unknown) {
  const raw = explainError(caught);
  if (raw.includes("NO_COMPATIBLE_GENERATION_ROUTE") || raw.includes("没有能完整承载这版方案")) {
    return "这版方案目前没有可完整表达它的已配置音乐服务；没有提交，也没有扣费。请先修改方案，或到连接服务完成一个兼容音乐模型的配置。";
  }
  if (raw.includes("SELECTED_GENERATION_ROUTE_INCOMPATIBLE") || raw.includes("无法完整承载当前方案")) {
    return "你选择的模型无法完整表达当前方案；没有提交，也没有扣费。请取消它、改选其他兼容模型，或采用 Agent 推荐。";
  }
  if (raw.includes("currently selected direction")) {
    return "当前方案版本刚刚发生变化。请重新打开生成确认；系统会在你确认付费前安全设为主版本。";
  }
  if (raw.includes("Critic optimization requires")) {
    return "这版没有可复用的文字审阅记录。直接写下你听到的问题，Agent 会从试听证据重新整理下一版。";
  }
  if (raw.includes("another external music generation is already in progress")) {
    return "音乐生成正在按顺序执行。已经完成的版本会保留，请等待当前任务结束。";
  }
  if (raw.includes("GENERATION_BATCH_UNKNOWN_SUBMISSION")) {
    return "有一项平台任务的结果还没有核对清楚，系统已暂停后续付费提交。请先恢复原任务。";
  }
  return raw;
}

function runFailureMessage(run: DirectionRun) {
  if (!run.error) return "这次方案没有完成。原有可用方案和试听均未受影响。";
  if (run.error.code === "LYRICS_NOT_CHANGED" || run.error.code === "ARRANGEMENT_NOT_CHANGED" || run.error.code === "USER_REVISION_NOT_APPLIED") return run.error.message;
  if (run.error.code === "UNEXPECTED_ENGINE_ERROR") {
    return "Agent 已完成部分文字工作，但在保存这版方案时发生内部错误；系统没有提交音乐，也不会把它当作可用方案。";
  }
  return run.error.message || "这次方案没有完成。原有可用方案和试听均未受影响。";
}

function preflightConfirmation(preflight: DirectionRunPreflight) {
  return {
    preflight_id: preflight.preflight_id,
    source_revision: preflight.source_revision,
    compiled_at: preflight.compiled_at,
    work_order_sha256: preflight.work_order_sha256,
  };
}

export default function StudioWorkspace({ projectId }: { projectId: string }) {
  const [project, setProject] = useState<CreativeProject | null>(null);
  const [summaries, setSummaries] = useState<ProjectSummary[]>([]);
  const [trash, setTrash] = useState<TrashEntry[]>([]);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [feedback, setFeedback] = useState("");
  const [score, setScore] = useState(3);
  const [favorite, setFavorite] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [generationPreview, setGenerationPreview] = useState<GenerationBatchPreview | null>(null);
  const [rights, setRights] = useState(false);
  const [trashOpen, setTrashOpen] = useState(false);
  const [focusedRunId, setFocusedRunId] = useState<string | null>(null);
  const [selectedTakeId, setSelectedTakeId] = useState<string | null>(null);
  const [isSelectedTakePlaying, setIsSelectedTakePlaying] = useState(false);
  const [editing, setEditing] = useState(false);
  const [titleDraft, setTitleDraft] = useState("");
  const [inspirationDraft, setInspirationDraft] = useState("");
  const [planEditing, setPlanEditing] = useState(false);
  const [planEditScope, setPlanEditScope] = useState<PlanEditScope>("overall");
  const [planInstruction, setPlanInstruction] = useState("");
  const [planSectionNames, setPlanSectionNames] = useState<string[]>([]);
  const [provideReplacementLyrics, setProvideReplacementLyrics] = useState(false);
  const [replacementLyrics, setReplacementLyrics] = useState("");
  const [uploading, setUploading] = useState(false);
  const sourceInputRef = useRef<HTMLInputElement>(null);
  const imageInputRef = useRef<HTMLInputElement>(null);

  async function load() {
    const loaded = await api<CreativeProject>(`/projects/${projectId}`);
    const rows = await api<ProjectSummary[]>("/projects/summaries").catch(async () => {
      const projects = await api<CreativeProject[]>("/projects");
      return projects.map((item) => ({
        id: item.id,
        title: item.source.title,
        status: item.status,
        revision: item.revision,
        created_at: item.created_at,
        updated_at: item.updated_at,
        creation_mode: item.source.creation_mode,
        intent: item.source.intent,
        target_duration_seconds: item.source.target_duration_seconds,
        vocals: item.source.vocals,
        run_count: item.runs.length,
        take_count: item.takes.length,
        source_count: item.source_assets.filter((asset) => asset.active).length,
        selected_run_status: item.runs.find((run) => run.id === item.selected_run_id)?.status ?? null,
        latest_take_id: item.takes.at(-1)?.id ?? null,
        cover_asset_id: null,
        cover_filename: null,
      }));
    });
    const deleted = await api<TrashEntry[]>("/projects/trash").catch(() => []);
    setProject(loaded);
    setSummaries(rows);
    setTrash(deleted);
    setFocusedRunId((current) => (
      current && loaded.runs.some((run) => run.id === current)
        ? current
        : preferredRun(loaded)?.id ?? null
    ));
    return loaded;
  }

  useEffect(() => {
    setLoading(true);
    setFocusedRunId(null);
    load().catch((caught) => setError(explainError(caught))).finally(() => setLoading(false));
  }, [projectId]);

  const creativeRuns = useMemo(() => project ? userFacingRuns(project) : [], [project]);
  const run = project
    ? creativeRuns.find((item) => item.id === focusedRunId) ?? preferredRun(project)
    : null;
  const takes = useMemo(
    () => project?.takes.filter((take) => take.run_id === run?.id) ?? [],
    [project, run?.id],
  );
  const selectedTake = takes.find((take) => take.id === selectedTakeId) ?? null;
  const hasActive = Boolean(project?.runs.some((item) => ["QUEUED", "RUNNING"].includes(item.status)));
  const hasGenerationActive = Boolean(
    project?.generation_jobs.some((job) => job.status === "SUBMITTING")
    || (project?.generation_batches ?? []).some((batch) => batch.status === "RUNNING"),
  );
  const step = takes.length > 0 ? 3 : run?.status === "SUCCEEDED" ? 2 : 1;
  const cover = project?.source_assets.find((asset) => asset.active && asset.kind === "image");
  const selectedRunIsFocused = Boolean(run && project?.selected_run_id === run.id);
  const verifiedPair = project ? verifiedPairForRun(project, run) : null;
  const pairJob = verifiedPair?.job ?? null;
  const pairTakes = verifiedPair?.takes ?? [];
  const verifiedBatchComparison = project ? verifiedMultiModelBatchForRun(project, run) : null;
  const comparisonBatch = verifiedBatchComparison?.batch ?? null;
  const comparisonBatchTakes = verifiedBatchComparison?.takes ?? [];
  const latestGenerationBatch = [...(project?.generation_batches ?? [])]
    .reverse()
    .find((batch) => batch.run_id === run?.id) ?? null;
  const latestGenerationBatchJobs = latestGenerationBatch
    ? latestGenerationBatch.job_ids
        .map((jobId) => project?.generation_jobs.find((job) => job.id === jobId))
        .filter(Boolean) as GenerationJob[]
    : [];
  const pendingBatchJobs = latestGenerationBatchJobs.filter((job) => job.status === "AWAITING_AUTHORIZATION").length;
  const failedBatchJobs = latestGenerationBatchJobs.filter((job) => [
    "VERIFICATION_FAILED",
    "REJECTED",
    "RECONCILED_NO_RESULT",
    "VALIDATION_FAILED",
  ].includes(job.status)).length;
  const unknownBatchJobs = latestGenerationBatchJobs.filter((job) => job.status === "UNKNOWN_SUBMISSION").length;
  const unknownGenerationJobs = latestGenerationBatchJobs.filter((job) => job.status === "UNKNOWN_SUBMISSION");
  const recoverableUnknownJobs = unknownGenerationJobs.filter((job) => (
    Boolean(job.provider_song_id) && ["mureka_music", "sunoapi_org"].includes(job.adapter)
  ));
  const completedBatchOutputs = new Set(latestGenerationBatchJobs.flatMap(jobTakeIds)).size;
  const pendingBatchOutputs = latestGenerationBatch
    ? latestGenerationBatch.routes.reduce((total, route) => {
        const job = latestGenerationBatchJobs.find((item) => item.id === route.job_id);
        return total + (job?.status === "AWAITING_AUTHORIZATION" ? route.max_paid_outputs : 0);
      }, 0)
    : 0;
  const completedBatchProviderNames = latestGenerationBatch
    ? latestGenerationBatch.routes.flatMap((route) => {
        const job = latestGenerationBatchJobs.find((item) => item.id === route.job_id);
        return job?.status === "VERIFIED" ? [providerLabels[route.provider] ?? route.provider] : [];
      })
    : [];
  const pendingBatchProviderNames = latestGenerationBatch
    ? latestGenerationBatch.routes.flatMap((route) => {
        const job = latestGenerationBatchJobs.find((item) => item.id === route.job_id);
        return job?.status === "AWAITING_AUTHORIZATION" ? [providerLabels[route.provider] ?? route.provider] : [];
      })
    : [];
  const unknownBatchProviderNames = latestGenerationBatch
    ? latestGenerationBatch.routes.flatMap((route) => {
        const job = latestGenerationBatchJobs.find((item) => item.id === route.job_id);
        return job?.status === "UNKNOWN_SUBMISSION" ? [providerLabels[route.provider] ?? route.provider] : [];
      })
    : [];
  const batchProviderStates = latestGenerationBatch
    ? latestGenerationBatch.routes.flatMap((route) => {
        const job = latestGenerationBatchJobs.find((item) => item.id === route.job_id);
        if (!job) return [];
        return [{
          id: job.id,
          provider: providerLabels[route.provider] ?? route.provider,
          ...generationJobState(job, route.max_paid_outputs),
        }];
      })
    : [];
  const resumableGenerationBatch = Boolean(
    latestGenerationBatch
    && pendingBatchJobs > 0
    && unknownBatchJobs === 0
    && !latestGenerationBatchJobs.some((job) => job.status === "SUBMITTING")
    && ["AUTHORIZED", "PAUSED", "PARTIAL"].includes(latestGenerationBatch.status),
  );
  const hasUnfinishedGenerationBatch = Boolean(
    hasGenerationActive || pendingBatchJobs > 0 || unknownBatchJobs > 0,
  );

  useEffect(() => {
    setSelectedTakeId((current) => (
      current && takes.some((take) => take.id === current) ? current : takes.at(-1)?.id ?? null
    ));
  }, [run?.id, project?.takes.length]);

  useEffect(() => {
    setIsSelectedTakePlaying(false);
  }, [selectedTakeId]);

  useEffect(() => {
    setFeedback(selectedTake?.evaluation?.reason ?? "");
    setScore(selectedTake?.evaluation?.score ?? 3);
    setFavorite(selectedTake?.evaluation?.favorite ?? false);
  }, [selectedTake?.id, selectedTake?.evaluation?.created_at]);

  useEffect(() => {
    if (!hasActive && !hasGenerationActive && unknownBatchJobs === 0) return;
    const timer = window.setInterval(() => void load().catch(() => undefined), 1300);
    return () => window.clearInterval(timer);
  }, [hasActive, hasGenerationActive, projectId, unknownBatchJobs]);

  useEffect(() => {
    const syncVisibleProject = () => {
      if (document.visibilityState === "visible") void load().catch(() => undefined);
    };
    window.addEventListener("focus", syncVisibleProject);
    document.addEventListener("visibilitychange", syncVisibleProject);
    return () => {
      window.removeEventListener("focus", syncVisibleProject);
      document.removeEventListener("visibilitychange", syncVisibleProject);
    };
  }, [projectId]);

  async function startDirection() {
    setBusy(true); setError(null); setNotice("Agent 正在整理灵感…");
    try {
      const preflight = await api<DirectionRunPreflight>(`/projects/${projectId}/runs/preflight`, {
        method: "POST", body: JSON.stringify({ engine: "creative_agent" }),
      });
      if (!preflight.execution_available) throw new Error("Agent 当前未连接，请到连接服务查看状态。");
      const created = await api<DirectionRun>(`/projects/${projectId}/runs`, {
        method: "POST",
        body: JSON.stringify({ engine: "creative_agent", preflight: preflightConfirmation(preflight) }),
      });
      setFocusedRunId(created.id);
      const refreshed = await load();
      const finished = refreshed.runs.find((item) => item.id === created.id) ?? created;
      if (["FAILED", "CANCELLED"].includes(finished.status)) {
        setFocusedRunId(preferredRun(refreshed)?.id ?? null);
        setError(runFailureMessage(finished));
        setNotice(null);
        return;
      }
      setNotice(
        ["QUEUED", "RUNNING"].includes(finished.status)
          ? "Agent 正在制作方案，进度会在这里实时更新。"
          : "Agent 已完成这版方案，你可以查看、修改或准备生成音乐。",
      );
    } catch (caught) { setError(friendlyWorkspaceError(caught)); setNotice(null); }
    finally { setBusy(false); }
  }

  function returnToUsablePlan() {
    if (!project) return;
    const usable = [...userFacingRuns(project)].reverse().find((item) => (
      item.id !== run?.id && ["SUCCEEDED", "NEEDS_REVIEW"].includes(item.status)
    ));
    if (!usable) return;
    setFocusedRunId(usable.id);
    setError(null);
    setNotice("已回到最近可用方案；这次失败没有覆盖它。");
  }

  function reopenFailedRevision() {
    if (!run?.parent_run_id || !project) return;
    const parent = project.runs.find((item) => item.id === run.parent_run_id);
    if (!parent) return;
    const basis = run.revision_basis;
    const scope: PlanEditScope = (
      run.run_purpose === "user_refinement"
      && basis !== null
      && basis !== undefined
      && "scope" in basis
      && basis.scope === "lyrics"
    ) ? "lyrics" : "overall";
    setFocusedRunId(parent.id);
    setPlanEditScope(scope);
    setPlanInstruction(run.revision_instruction ?? "");
    setPlanSectionNames([]);
    setProvideReplacementLyrics(false);
    setReplacementLyrics("");
    setPlanEditing(true);
    setError(null);
    setNotice("已回到上一版。补充想替换的真实细节后，Agent 会基于它重新制作。 ");
  }

  async function selectPrimary(runId: string) {
    await api<CreativeProject>(`/projects/${projectId}/selection`, {
      method: "PUT", body: JSON.stringify({ run_id: runId, reason: null }),
    });
    await load();
  }

  async function previewGenerationSelection(
    mode: GenerationSelectionMode,
    requestedAdapter: string | null = null,
    requestedAdapters: GenerationAdapterId[] = [],
  ) {
    if (!run) return;
    setBusy(true); setError(null);
    try {
      const preview = await api<GenerationBatchPreview>(`/projects/${projectId}/generation/batch/preview`, {
        method: "POST",
        body: JSON.stringify({
          run_id: run.id,
          mode,
          requested_adapter: mode === "selected_provider" ? requestedAdapter : null,
          requested_adapters: mode === "selected_providers" ? requestedAdapters : [],
          expected_creative_contract_sha256: run.creative_contract_sha256,
        }),
      });
      setGenerationPreview(preview);
    } catch (caught) { setError(friendlyWorkspaceError(caught)); }
    finally { setBusy(false); }
  }

  async function prepareGeneration() {
    await previewGenerationSelection("agent_recommended");
  }

  async function confirmGeneration() {
    if (!run || !generationPreview || !rights) return;
    setBusy(true); setError(null);
    try {
      // Route and quote are compiled before this point.  Only now, immediately
      // before the explicit paid confirmation, make the viewed plan the project
      // main version required by the immutable generation lineage.
      if (project?.selected_run_id !== run.id) await selectPrimary(run.id);
      await api<GenerationBatch>(`/projects/${projectId}/generation/batch/confirm`, {
        method: "POST",
        body: JSON.stringify({
          run_id: run.id,
          mode: generationPreview.mode,
          requested_adapter: generationPreview.requested_adapter,
          requested_adapters: generationPreview.requested_adapters,
          rights_attested: true,
          authorize: true,
          expected_creative_contract_sha256: generationPreview.creative_contract_sha256,
          expected_batch_preview_sha256: generationPreview.batch_preview_sha256,
        }),
      });
      setGenerationPreview(null); setRights(false); await load();
      setNotice(`已授权 ${generationPreview.total_generation_requests} 个生成任务；系统会依次执行，完成的版本会陆续出现在试听区。`);
    } catch (caught) { setError(friendlyWorkspaceError(caught)); }
    finally { setBusy(false); }
  }

  async function resumeGenerationBatch() {
    if (!latestGenerationBatch || !resumableGenerationBatch) return;
    setBusy(true); setError(null); setNotice(null);
    try {
      await api<GenerationBatch>(
        `/projects/${projectId}/generation/batches/${latestGenerationBatch.id}/resume`,
        {
          method: "POST",
          body: JSON.stringify({
            expected_batch_preview_sha256: latestGenerationBatch.batch_preview_sha256,
            authorize: true,
          }),
        },
      );
      await load();
      setNotice(`正在生成 ${joinChineseLabels(pendingBatchProviderNames)} 的 ${pendingBatchOutputs} 个版本；已经完成的版本不会重新提交。`);
    } catch (caught) { setError(friendlyWorkspaceError(caught)); }
    finally { setBusy(false); }
  }

  async function recoverUnknownGenerationResults() {
    if (unknownGenerationJobs.length === 0 || recoverableUnknownJobs.length !== unknownGenerationJobs.length) return;
    setBusy(true); setError(null); setNotice("正在核对原平台任务，不会重新生成或重复付费…");
    try {
      for (const job of recoverableUnknownJobs) {
        await api<GenerationJob>(`/generation-jobs/${job.id}/recover-provider-result`, { method: "POST" });
      }
      await load();
      setNotice("原平台任务已经重新核对；已找到的版本会保留在试听区。");
    } catch (caught) { setError(friendlyWorkspaceError(caught)); setNotice(null); }
    finally { setBusy(false); }
  }

  async function saveEvaluation() {
    if (!selectedTake || feedback.trim().length < 3) throw new Error("请先写下至少 3 个字的真实试听感受。");
    await api<GenerationTake>(`/takes/${selectedTake.id}/evaluation`, {
      method: "POST",
      body: JSON.stringify({ score, favorite, reason: feedback.trim() }),
    });
  }

  async function recordFeeling() {
    if (!selectedTake) return;
    setBusy(true); setError(null);
    try {
      await saveEvaluation();
      await load();
      setNotice("已记录这次试听感受，后续路由会把它作为偏好证据。");
    } catch (caught) { setError(friendlyWorkspaceError(caught)); }
    finally { setBusy(false); }
  }

  function openPlanEditor(scope: PlanEditScope = "overall") {
    if (!run) return;
    setPlanEditScope(scope);
    setPlanInstruction("");
    setPlanSectionNames([]);
    setProvideReplacementLyrics(false);
    setReplacementLyrics("");
    setPlanEditing(true);
    setError(null);
  }

  function togglePlanSection(name: string) {
    setPlanSectionNames((current) => current.includes(name)
      ? current.filter((item) => item !== name)
      : [...current, name]);
  }

  async function createUserPlanRevision(
    scope: PlanEditScope,
    instruction: string,
    sectionNames: string[] = [],
    lyrics: string | null = null,
  ) {
    if (!run) return;
    const request = {
      engine: "creative_agent" as const,
      scope,
      instruction: instruction.trim(),
      section_names: scope === "arrangement" ? sectionNames : [],
      replacement_lyrics: scope === "lyrics" && lyrics?.trim() ? lyrics.trim() : null,
    };
    const preflight = await api<DirectionRunPreflight>(`/projects/${projectId}/runs/${run.id}/user-revisions/preflight`, {
      method: "POST", body: JSON.stringify(request),
    });
    if (!preflight.execution_available) throw new Error("Agent 当前未连接，请到连接服务查看状态。");
    return api<DirectionRun>(`/projects/${projectId}/runs/${run.id}/user-revisions`, {
      method: "POST",
      body: JSON.stringify({ ...request, preflight: preflightConfirmation(preflight) }),
    });
  }

  async function submitPlanEdit() {
    if (!run || planInstruction.trim().length < 3) return;
    if (planEditScope === "arrangement" && planSectionNames.length === 0) {
      setError("请至少选择一个要调整的段落。");
      return;
    }
    setBusy(true); setError(null);
    try {
      const revision = await createUserPlanRevision(
        planEditScope,
        planInstruction,
        planSectionNames,
        provideReplacementLyrics ? replacementLyrics : null,
      );
      if (!revision) return;
      setFocusedRunId(revision.id);
      setPlanEditing(false);
      await load();
      setNotice("Agent 正在按你的修改制作新方案；旧方案与已有音频会保留，不会产生音乐费用。");
    } catch (caught) { setError(friendlyWorkspaceError(caught)); }
    finally { setBusy(false); }
  }

  async function sendFeedback() {
    if (!run || feedback.trim().length < 3) return;
    setBusy(true); setError(null);
    try {
      let revision: DirectionRun;
      if (selectedTake) {
        await saveEvaluation();
        const proposal = await api<TakeFeedbackProposal>(`/takes/${selectedTake.id}/feedback-proposal`);
        const selection: TakeFeedbackSelection = {
          proposal_sha256: proposal.proposal_sha256,
          custom_instruction: feedback.trim(),
        };
        const preflight = await api<DirectionRunPreflight>(`/takes/${selectedTake.id}/feedback-revisions/preflight`, {
          method: "POST", body: JSON.stringify({ selection }),
        });
        revision = await api<DirectionRun>(`/takes/${selectedTake.id}/feedback-revisions`, {
          method: "POST",
          body: JSON.stringify({ selection, preflight: preflightConfirmation(preflight) }),
        });
      } else {
        const created = await createUserPlanRevision("overall", feedback.trim());
        if (!created) return;
        revision = created;
      }
      setFocusedRunId(revision.id);
      await load();
      setNotice("已开始制作下一版方案；当前版本与音频会原样保留。");
    } catch (caught) { setError(friendlyWorkspaceError(caught)); }
    finally { setBusy(false); }
  }

  async function addSource(files: FileList | null, imageOnly: boolean) {
    if (!files?.length || !project) return;
    setUploading(true); setError(null); setNotice(null);
    try {
      for (const file of Array.from(files)) {
        if (imageOnly && !file.type.startsWith("image/")) continue;
        const body = new FormData();
        body.set("file", file);
        body.set("creative_use", file.type.startsWith("image/") ? "visual_world" : "spark");
        body.set("fidelity", "open_interpretation");
        const asset = await api<{ id: string; kind: string; analysis_status: string }>(`/projects/${projectId}/sources`, { method: "POST", body });
        if (asset.kind === "image" && asset.analysis_status === "NEEDS_MULTIMODAL_ANALYSIS") {
          const latest = await api<CreativeProject>(`/projects/${projectId}`);
          await api(`/projects/${projectId}/sources/${asset.id}/analysis`, {
            method: "POST", body: JSON.stringify({ expected_revision: latest.revision }),
          });
        }
      }
      await load();
      setNotice("素材已加入，Agent 会在下一版方案中使用它。");
    } catch (caught) { setError(friendlyWorkspaceError(caught)); }
    finally {
      setUploading(false);
      if (sourceInputRef.current) sourceInputRef.current.value = "";
      if (imageInputRef.current) imageInputRef.current.value = "";
    }
  }

  function beginEdit() {
    if (!project) return;
    setTitleDraft(project.source.title);
    setInspirationDraft(project.source.inspiration || project.source.intent);
    setEditing(true);
  }

  async function saveDescription() {
    if (!project || !inspirationDraft.trim()) return;
    setBusy(true); setError(null);
    try {
      const updated = await api<CreativeProject>(`/projects/${projectId}`, {
        method: "PATCH",
        body: JSON.stringify({
          expected_revision: project.revision,
          source: { ...project.source, title: titleDraft.trim() || "未命名作品", inspiration: inspirationDraft.trim() },
        }),
      });
      const preflight = await api<DirectionRunPreflight>(`/projects/${projectId}/runs/preflight`, {
        method: "POST", body: JSON.stringify({ engine: "creative_agent" }),
      });
      if (!preflight.execution_available) throw new Error("Agent 当前未连接，请到连接服务查看状态。");
      const created = await api<DirectionRun>(`/projects/${projectId}/runs`, {
        method: "POST",
        body: JSON.stringify({ engine: "creative_agent", preflight: preflightConfirmation(preflight) }),
      });
      setFocusedRunId(created.id);
      setEditing(false);
      await load();
      setNotice(`作品描述已更新，Agent 正在依据 V${updated.revision} 制作新方案；已有试听会保留。`);
    } catch (caught) { setError(friendlyWorkspaceError(caught)); }
    finally { setBusy(false); }
  }

  async function moveToTrash() {
    if (!project) return;
    if (!window.confirm(`把“${project.source.title}”移入回收站？30 天内可以恢复。`)) return;
    setBusy(true);
    try { await api(`/projects/${project.id}/trash`, { method: "POST" }); window.location.href = "/"; }
    catch (caught) { setError(friendlyWorkspaceError(caught)); setBusy(false); }
  }

  async function restore(id: string) {
    setBusy(true); setError(null);
    try { await api(`/projects/trash/${id}/restore`, { method: "POST" }); await load(); setTrashOpen(false); }
    catch (caught) { setError(friendlyWorkspaceError(caught)); }
    finally { setBusy(false); }
  }

  async function purge(id: string, title: string) {
    if (!window.confirm(`永久删除“${title}”及其已登记的本地素材与音频？这一步不能撤销。`)) return;
    setBusy(true); setError(null);
    try { await api(`/projects/trash/${id}`, { method: "DELETE" }); await load(); }
    catch (caught) { setError(friendlyWorkspaceError(caught)); }
    finally { setBusy(false); }
  }

  async function clearTrash() {
    if (!trash.length) return;
    if (!window.confirm(`永久删除回收站内 ${trash.length} 个作品，以及它们已登记的本地素材与音频？这一步不能撤销。`)) return;
    setBusy(true); setError(null);
    try { await api("/projects/trash", { method: "DELETE" }); await load(); setTrashOpen(false); }
    catch (caught) { setError(friendlyWorkspaceError(caught)); }
    finally { setBusy(false); }
  }

  if (loading || !project) return <main className="studio-loading"><CircleNotch size={24} className="spin" /> 正在打开作品…</main>;
  const output = run?.outputs;
  const creativeStance = output?.creative_stance ?? null;
  const hasCreativeStance = Boolean(creativeStance && (
    textItems(creativeStance.observed_evidence).length
    || textValue(creativeStance.agent_proposal)
    || textItems(creativeStance.must_preserve).length
    || textItems(creativeStance.must_avoid).length
  ));
  const modelProvenance = planModelProvenance(run);
  const selectedTakeProvenance = selectedTake
    ? takeProvenance(project, selectedTake, creativeRuns)
    : null;
  const selectedTakePlanRun = selectedTakeProvenance?.planRun ?? null;
  const title = displayProjectTitle(project.source.title, run);
  const identityDescription = output?.creative_brief?.narrative
    || output?.creative_brief?.theme
    || project.source.inspiration
    || project.source.intent;
  const activeAssets = project.source_assets.filter((asset) => asset.active);
  const understoodImageCount = activeAssets.filter(
    (asset) => asset.kind === "image" && asset.analysis_status === "READY_MULTIMODAL",
  ).length;
  const planSections = [...new Set([
    ...(output?.song_plan?.sections.map((section) => section.name) ?? []),
    ...(output?.arrangement.map((section) => section.name) ?? []),
  ])];
  return (
    <main className="studio-shell">
      <aside className="studio-sidebar">
        <div className="studio-brand"><MusicNotes size={22} weight="duotone" /><span>AI Music Director</span></div>
        <div className="studio-sidebar-heading"><span>我的作品库</span><Link href="/" className="icon-button" aria-label="新建作品"><Plus size={18} /></Link></div>
        <nav className="studio-library" aria-label="作品库">
          {summaries.filter((item) => item.id !== projectId && isUserProjectTitle(item.title)).slice(0, 8).map((item) => (
            <Link key={item.id} href={`/project/${item.id}`} className="studio-library-item">
              <span className="library-art"><MusicNotes size={18} /></span>
              <span><strong>{item.display_title ?? item.title}</strong><small>{item.take_count ? "已有试听" : item.run_count ? "已有方案" : "未开始"}</small></span>
              <small>V{item.revision}</small>
            </Link>
          ))}
        </nav>
        <button className="trash-link" type="button" onClick={() => setTrashOpen((open) => !open)}><Archive size={18} /> 回收站 <span>{trash.length || ""}</span></button>
        {trashOpen && <div className="trash-popover"><div className="trash-popover-heading"><strong>最近删除</strong>{trash.length > 0 && <button type="button" onClick={clearTrash} disabled={busy}>清空回收站</button>}</div>{trash.length === 0 ? <p>回收站是空的</p> : trash.map((item) => <div key={item.id} className="trash-row"><span>{item.title}</span><div><button type="button" onClick={() => restore(item.id)}>恢复</button><button type="button" onClick={() => purge(item.id, item.title)}>永久删除</button></div></div>)}</div>}
      </aside>

      <section className="studio-main">
        <header className="studio-topbar"><Link href="/" className="back-link"><ArrowLeft size={17} /> 我的作品</Link><div className="topbar-actions"><Link href="/brain" className="text-action"><Waveform size={17} /> 声音偏好</Link><Link href="/settings" className="text-action"><SlidersHorizontal size={17} /> 连接服务</Link><button className="text-action danger" type="button" onClick={moveToTrash} disabled={busy}><Trash size={17} /> 移入回收站</button></div></header>
        <section className="studio-identity">
          <div className="identity-cover">{cover ? <img src={`/api/amd/projects/${project.id}/sources/${cover.id}/content`} alt="作品灵感素材" /> : <div className="cover-placeholder"><MusicNotes size={44} /><span>{title.slice(0, 2)}</span></div>}</div>
          <div className="identity-copy"><div className="eyebrow">{project.status === "DRAFT" ? "创作中" : "作品"} · {creativeRuns.length ? `${creativeRuns.length} 个方案版本` : "尚未生成方案"} · {dateLabel(project.updated_at)}</div><h1>{title}</h1><p>{identityDescription}</p><button type="button" className="inline-edit" onClick={beginEdit}><SlidersHorizontal size={15} /> 编辑作品描述</button></div>
          <div className="identity-facts"><div><span>风格基调</span><strong>{project.source.style_tags.slice(0, 2).join(" · ") || modeLabels[project.source.creation_mode]}</strong></div><div><span>人声设定</span><strong>{vocalLabels[project.source.vocals]}</strong></div><div><span>目标长度</span><strong>约 {Math.round(project.source.target_duration_seconds / 60)} 分钟</strong></div><div><span>灵感素材</span><strong>{activeAssets.length ? `${activeAssets.length} 份` : "文字描述"}</strong></div></div>
        </section>

        <div className="creation-rail" aria-label="创作进度"><div className={step >= 1 ? "active" : ""}><span>1</span><div><strong>灵感</strong><small>说出你想表达的感觉</small></div></div><ArrowRight size={18} /><div className={step >= 2 ? "active" : ""}><span>2</span><div><strong>方案</strong><small>Agent 把感觉变成音乐方向</small></div></div><ArrowRight size={18} /><div className={step >= 3 ? "active" : ""}><span>3</span><div><strong>试听</strong><small>听完告诉 Agent 怎么改</small></div></div></div>

        <section className="studio-workbench">
          <div className="workbench-card inspiration-card"><div className="card-label"><MagicWand size={18} /> 灵感</div><p className="brief-text">{project.source.inspiration || project.source.intent}</p><div className="tag-row"><span>{modeLabels[project.source.creation_mode]}</span>{project.source.style_tags.slice(0, 3).map((tag) => <span key={tag}>{tag}</span>)}<span>{project.source.target_duration_seconds}s</span></div>{understoodImageCount > 0 && <small className="source-understanding">Agent 已理解 {understoodImageCount} 张图片；更新方案时会把画面线索作为创作依据。</small>}<div className="source-actions"><button type="button" onClick={() => sourceInputRef.current?.click()} disabled={uploading}><Paperclip size={17} /> {uploading ? "正在加入…" : "添加素材"}</button><button type="button" onClick={() => imageInputRef.current?.click()} disabled={uploading}><ImageIcon size={17} /> 添加图片</button></div><input ref={sourceInputRef} className="visually-hidden" type="file" multiple accept="image/*,audio/*,.txt,.md,.pdf,.doc,.docx" onChange={(event) => void addSource(event.target.files, false)} /><input ref={imageInputRef} className="visually-hidden" type="file" multiple accept="image/*" onChange={(event) => void addSource(event.target.files, true)} /></div>
          <div className="workbench-card direction-card">
            <div className="card-label"><MusicNotes size={18} /> 方案 {run && <span className="card-version">V{creativeRuns.findIndex((item) => item.id === run.id) + 1}</span>}{run?.status === "SUCCEEDED" && <span className={selectedRunIsFocused ? "plan-state current" : "plan-state viewing"}>{selectedRunIsFocused ? "当前主版本" : "正在查看"}</span>}</div>
            {hasActive && run && ["QUEUED", "RUNNING"].includes(run.status) ? <AgentRunLog run={run} /> : run?.status === "FAILED" ? <div className="empty-stage failed-plan-stage"><strong>这次方案没有完成</strong><small>{runFailureMessage(run)}</small><div className="failed-plan-actions">{run.parent_run_id && <button type="button" className="secondary-button" onClick={reopenFailedRevision} disabled={busy}>继续修改上一版</button>}<button type="button" className="secondary-button" onClick={returnToUsablePlan} disabled={busy}>回到最近可用方案</button></div></div> : !run || !["SUCCEEDED", "NEEDS_REVIEW"].includes(run.status) ? <div className="empty-stage"><strong>还没有可用方案</strong><small>让 Agent 先把你的描述变成一套可试听的音乐方向。</small><button type="button" className="primary-button" onClick={startDirection} disabled={busy}><MagicWand size={18} /> {busy ? "正在生成…" : "生成方案"}</button></div> : <div className="direction-preview">
              <strong>{output?.song_plan?.working_title || "一套新的音乐方向"}</strong>
              <p>{output?.creative_brief?.narrative || output?.creative_brief?.theme || output?.song_plan?.core_hook || "方案已经准备好，可以继续试听或告诉 Agent 怎么调整。"}</p>
              <UserRevisionOutcome run={run} />
              {hasCreativeStance && creativeStance && <CreativeStanceSummary stance={creativeStance} />}
              {modelProvenance && <small className="model-provenance">{modelProvenance}</small>}
              <details className="plan-details">
                <summary>查看人声、歌词与结构</summary>
                <dl><div><dt>人声</dt><dd>{output?.generation_package?.vocal_status === "required" ? output.vocal_design?.character || "人声作品" : output?.generation_package?.vocal_status === "forbidden" ? "纯器乐" : "Agent 将在生成前收口"}</dd></div><div><dt>歌词</dt><dd>{output?.song_plan?.sections.some((section) => section.section_type === "vocal" && section.lyrics.length) ? "本版歌词已写入方案" : "无演唱歌词"}</dd></div><div><dt>结构</dt><dd>{output?.song_plan?.sections.length ?? output?.arrangement.length ?? 0} 个段落</dd></div></dl>
                {lyricsForEditing(run) && <div className="plan-lyrics-preview"><strong>本版完整歌词</strong><pre>{lyricsForEditing(run)}</pre></div>}
              </details>
              <div className="direction-actions">
                <button type="button" className="secondary-button" onClick={() => openPlanEditor("overall")} disabled={busy || hasUnfinishedGenerationBatch}><MagicWand size={17} /> 修改这版方案</button>
                <button type="button" className="primary-button" onClick={prepareGeneration} disabled={busy || hasUnfinishedGenerationBatch}>{hasGenerationActive ? "音乐生成中" : unknownBatchJobs ? "先核对本次生成" : pendingBatchJobs ? "先完成本次生成" : selectedRunIsFocused ? "选择生成方式" : "用这版选择生成方式"} <ArrowRight size={17} /></button>
              </div>
            </div>}
          </div>
          <div className="workbench-card listen-card"><div className="card-label"><Headphones size={18} /> 试听</div>{takes.length === 0 ? <div className="empty-stage"><Headphones size={28} /><strong>本版尚未生成音频</strong><small>生成后会在这里出现，不会覆盖其他版本。</small></div> : <div className="take-list">{takes.map((take, index) => {
            const provenance = takeProvenance(project, take, creativeRuns);
            const duration = take.duration_seconds ? `${Math.round(take.duration_seconds)} 秒` : "已验证音频";
            const source = provenance.state === "incomplete"
              ? `来源待核对 · ${provenance.providerLabel}`
              : `${provenance.versionLabel ?? "方案版本未记录"} · ${provenance.providerLabel}`;
            return <button className={take.id === selectedTakeId ? "take-row selected" : "take-row"} key={take.id} type="button" onClick={() => setSelectedTakeId(take.id)}><span>{take.id === selectedTakeId ? <Headphones size={17} weight="fill" /> : <MusicNotes size={17} />}</span><span><strong>{takes.length > 1 ? `版本 ${String.fromCharCode(65 + index)}` : "试听成品"}</strong><small>{take.id === selectedTakeId ? `当前版本 · ${source}` : `${source} · ${duration}`}</small></span></button>;
          })}</div>}</div>
        </section>

        {latestGenerationBatch && latestGenerationBatch.status !== "COMPLETED" && <section className="generation-progress" aria-live="polite">
          <div className="generation-progress-copy">
            <span className="eyebrow">本次生成</span>
            <strong>{hasGenerationActive ? "正在生成新的音乐版本" : unknownBatchJobs ? `已保留 ${completedBatchOutputs} 个版本，正在核对平台结果` : resumableGenerationBatch ? `已经得到 ${completedBatchOutputs} 个可试听版本` : latestGenerationBatch.status === "FAILED" ? "这次没有生成成功" : `已经得到 ${completedBatchOutputs} 个可试听版本`}</strong>
            <p>本次选择了 {latestGenerationBatch.total_generation_requests} 个音乐服务，计划最多得到 {latestGenerationBatch.total_paid_outputs} 个版本；现在可以试听 {completedBatchOutputs} 个。</p>
            {resumableGenerationBatch && <small>{joinChineseLabels(completedBatchProviderNames)} 已完成；{joinChineseLabels(pendingBatchProviderNames)} 尚未开始。你可以先试听现有版本，也可以继续生成。</small>}
            {unknownBatchJobs > 0 && <small>{joinChineseLabels(unknownBatchProviderNames)} 的任务已经提交，但结果还没有确认。为避免重复扣费，其他尚未开始的音乐服务不会继续。</small>}
            {failedBatchJobs > 0 && <small>有 {failedBatchJobs} 个音乐服务明确没有完成；已收到的版本不会受影响。</small>}
            {latestGenerationBatch.status === "PAUSED" && latestGenerationBatch.pause_message && <small>{latestGenerationBatch.pause_message}</small>}
            <div className="generation-provider-list" aria-label="音乐服务进度">
              {batchProviderStates.map((item) => <div key={item.id}><span>{item.provider}</span><em className={item.tone}>{item.label}</em></div>)}
            </div>
          </div>
          {hasGenerationActive ? <div className="generation-progress-state"><CircleNotch size={20} className="spin" /> 完成后自动出现</div> : unknownBatchJobs > 0 && recoverableUnknownJobs.length === unknownGenerationJobs.length ? <div className="generation-progress-action"><button type="button" className="secondary-button" onClick={recoverUnknownGenerationResults} disabled={busy}>{busy ? "正在核对…" : "重新检查原平台结果"} <ArrowRight size={17} /></button><small>只查询原任务，不会再次生成或付费</small></div> : resumableGenerationBatch ? <div className="generation-progress-action"><button type="button" className="primary-button" onClick={resumeGenerationBatch} disabled={busy}>{busy ? "正在继续…" : `继续生成 ${joinChineseLabels(pendingBatchProviderNames)} 的 ${pendingBatchOutputs} 个版本`} <ArrowRight size={17} /></button><small>会提交 {pendingBatchJobs} 个尚未开始的付费任务；现有版本不会重做</small></div> : null}
        </section>}

        {takes.length > 0 && selectedTakeId && selectedTake && selectedTakeProvenance && <section className="listen-dock"><div className="dock-heading"><strong>{isSelectedTakePlaying ? "正在试听" : "当前版本"}</strong><span>{selectedTake.filename}</span></div><audio className="take-player" aria-label={`试听 ${selectedTake.filename}`} controls src={`/api/amd/takes/${selectedTakeId}/audio`} onPlay={() => setIsSelectedTakePlaying(true)} onPause={() => setIsSelectedTakePlaying(false)} onEnded={() => setIsSelectedTakePlaying(false)} onError={() => setIsSelectedTakePlaying(false)} /><TakeProvenanceSummary provenance={selectedTakeProvenance} /><LyricsSheet songPlan={selectedTakePlanRun?.outputs.song_plan ?? null} planAvailable={Boolean(selectedTakePlanRun)} provenanceState={selectedTakeProvenance.state} /></section>}

        {selectedTake && <section className="listening-review" aria-label="试听反馈"><div className="rating-row"><span>这版整体感受</span><div className="score-buttons" aria-label="一到五分">{[1, 2, 3, 4, 5].map((value) => <button key={value} type="button" className={score === value ? "selected" : ""} onClick={() => setScore(value)} aria-label={`${value} 分`}>{value}</button>)}</div><button type="button" className={favorite ? "favorite-button selected" : "favorite-button"} onClick={() => setFavorite((value) => !value)} aria-pressed={favorite}><Heart size={18} weight={favorite ? "fill" : "regular"} /> 喜欢</button></div></section>}

        <section className="feedback-bar"><label className="visually-hidden" htmlFor="studio-feedback">告诉 Agent 你的试听感受</label><div className="feedback-icon"><Heart size={22} /></div><input id="studio-feedback" value={feedback} onChange={(event) => setFeedback(event.target.value)} placeholder={selectedTake ? "写下真实感受：哪里要保留，哪里要改变" : "告诉 Agent 你想怎样调整这个方案"} onKeyDown={(event) => { if (event.key === "Enter") void sendFeedback(); }} /><div className="feedback-actions">{selectedTake && <button type="button" className="quiet-action" onClick={recordFeeling} disabled={busy || feedback.trim().length < 3}>只记录感受</button>}<button type="button" className="feedback-primary" onClick={sendFeedback} disabled={busy || hasActive || hasUnfinishedGenerationBatch || feedback.trim().length < 3}>{hasActive ? "Agent 正在创作" : hasGenerationActive ? "音乐生成中" : unknownBatchJobs ? "先核对本次生成" : pendingBatchJobs ? "先完成本次生成" : selectedTake ? "制作下一版" : "发送给 Agent"} <ArrowRight size={17} /></button></div></section>

        {!comparisonBatch && pairJob && pairTakes.length === 2 && <PairwiseComparison projectId={project.id} job={pairJob} takes={[pairTakes[0], pairTakes[1]]} comparisons={project.take_comparisons ?? []} onSaved={() => load().then(() => undefined)} />}
        {comparisonBatch && comparisonBatchTakes.length >= 2 && <BatchComparison projectId={project.id} batch={comparisonBatch} takes={comparisonBatchTakes} onSelectTake={setSelectedTakeId} onSaved={() => load().then(() => undefined)} />}
        {notice && <div className="studio-notice" role="status"><Check size={17} /> {notice}</div>}{error && <div className="studio-error" role="alert"><X size={17} /> {error}</div>}

        <section className="version-strip" aria-labelledby="version-title"><div className="track-heading"><strong id="version-title">方案版本</strong><span>切换只改变正在查看的版本；打开生成确认后，可把这一版设为本次生成的主版本。</span></div><div className="version-cards">{creativeRuns.map((item, index) => { const itemTakes = project.takes.filter((take) => take.run_id === item.id); const isFocused = item.id === run?.id; const isPrimary = item.id === project.selected_run_id; return <button type="button" key={item.id} className={isFocused ? "version-card active" : "version-card"} onClick={() => setFocusedRunId(item.id)}><span>V{index + 1}</span><strong>{item.outputs.song_plan?.working_title || (item.run_purpose === "take_feedback_refinement" ? "试听反馈新版本" : "创作方案")}</strong><small>{["QUEUED", "RUNNING"].includes(item.status) ? "Agent 制作中" : itemTakes.length ? `${itemTakes.length} 个试听` : item.status === "SUCCEEDED" ? "方案完成" : "需要处理"}</small>{isPrimary && <em>主版本</em>}</button>; })}{creativeRuns.length === 0 && <div className="version-empty">生成第一版方案后，会在这里保留完整版本历史。</div>}</div>{run?.status === "SUCCEEDED" && !selectedRunIsFocused && <button type="button" className="select-primary" disabled={busy} onClick={() => void selectPrimary(run.id)}>设为主版本</button>}</section>
      </section>

      {editing && <div className="modal-backdrop" role="presentation"><section className="generation-modal edit-modal" role="dialog" aria-modal="true" aria-labelledby="edit-title"><button className="modal-close" type="button" onClick={() => setEditing(false)} aria-label="关闭"><X size={19} /></button><div className="eyebrow">更新灵感</div><h2 id="edit-title">修改作品描述</h2><p>保存后，Agent 会根据新的描述制作一版方案；已有方案和试听会保留。</p><label className="modal-field">作品名称<input value={titleDraft} onChange={(event) => setTitleDraft(event.target.value)} /></label><label className="modal-field">这次想表达什么？<textarea value={inspirationDraft} onChange={(event) => setInspirationDraft(event.target.value)} /></label><button className="primary-button wide" type="button" disabled={busy || !inspirationDraft.trim()} onClick={saveDescription}>{busy ? "正在保存…" : "保存并制作新方案"}</button></section></div>}
      {planEditing && <div className="modal-backdrop" role="presentation"><section className="generation-modal plan-edit-modal" role="dialog" aria-modal="true" aria-labelledby="plan-edit-title"><button className="modal-close" type="button" onClick={() => setPlanEditing(false)} aria-label="关闭"><X size={19} /></button><div className="eyebrow">方案修改 · 不生成音乐</div><h2 id="plan-edit-title">你想改这版的哪里？</h2><p>这会建立一个新的文字方案版本。原方案、原歌词和已生成的音频都会保留；只有之后点击生成音乐才会产生费用。</p><div className="plan-edit-scopes" role="group" aria-label="修改范围"><button type="button" className={planEditScope === "overall" ? "selected" : ""} onClick={() => { setPlanEditScope("overall"); setPlanSectionNames([]); setProvideReplacementLyrics(false); setReplacementLyrics(""); }}><strong>整体方向</strong><span>情绪、风格、旋律记忆点或人声感觉</span></button><button type="button" className={planEditScope === "lyrics" ? "selected" : ""} onClick={() => { setPlanEditScope("lyrics"); setPlanSectionNames([]); setProvideReplacementLyrics(false); setReplacementLyrics(""); }}><strong>歌词改写</strong><span>默认由 Agent 重写；没有实际演唱歌词变化就不会完成新方案</span></button><button type="button" className={planEditScope === "arrangement" ? "selected" : ""} onClick={() => { setPlanEditScope("arrangement"); setProvideReplacementLyrics(false); setReplacementLyrics(""); }}><strong>段落编曲</strong><span>只改指定段落的推进、配器或能量</span></button></div>{planEditScope === "arrangement" && <fieldset className="plan-section-picker"><legend>选择要调整的段落</legend>{planSections.map((name) => <label key={name}><input type="checkbox" checked={planSectionNames.includes(name)} onChange={() => togglePlanSection(name)} /> {name}</label>)}</fieldset>}{planEditScope === "lyrics" && <><details className="current-lyrics-reference"><summary>查看当前歌词</summary><pre>{lyricsForEditing(run) || "当前方案没有演唱歌词。"}</pre></details><label className="replacement-toggle"><input type="checkbox" checked={provideReplacementLyrics} onChange={(event) => { setProvideReplacementLyrics(event.target.checked); if (!event.target.checked) setReplacementLyrics(""); }} /> 我提供完整新版歌词，并要求逐行保留</label>{provideReplacementLyrics && <p className="replacement-locked-note">这会锁定你粘贴的每一句：Agent 会把它写入方案，但不会再改写其中任何字句。若希望 Agent 重写，请不要勾选这一项。</p>}{provideReplacementLyrics && <label className="modal-field">完整新版歌词<textarea value={replacementLyrics} onChange={(event) => setReplacementLyrics(event.target.value)} placeholder="粘贴或写入完整新版歌词；段落标题不会被当成演唱歌词。" /></label>}</>}<label className="modal-field">告诉 Agent 怎么改<textarea value={planInstruction} onChange={(event) => setPlanInstruction(event.target.value)} placeholder={planEditScope === "lyrics" ? "例如：歌词要贴近真实生活：保留分手后的克制，但把抽象比喻改成租房、通勤或晚餐里的具体动作。" : planEditScope === "arrangement" ? "例如：Bridge 留白后加入一次弦乐推进，再进入最后一次副歌。" : "例如：副歌更有释放感，保留目前的克制与中文咬字。"} /></label><button className="primary-button wide" type="button" disabled={busy || planInstruction.trim().length < 3 || (planEditScope === "arrangement" && planSectionNames.length === 0) || (planEditScope === "lyrics" && provideReplacementLyrics && replacementLyrics.trim().length < 3)} onClick={submitPlanEdit}>{busy ? "正在制作新方案…" : "按这个修改制作新方案"}</button></section></div>}
      {generationPreview && <GenerationConfirmation preview={generationPreview} project={project} rights={rights} busy={busy} onRights={setRights} onClose={() => setGenerationPreview(null)} onModeChange={previewGenerationSelection} onConfirm={confirmGeneration} />}
    </main>
  );
}

function AgentRunLog({ run }: { run: DirectionRun }) {
  const latestAttempt = [...run.stage_attempts].reverse().find((attempt) => ["SUBMITTING", "RESPONSE_RECEIVED", "VALIDATING", "QUEUED"].includes(attempt.status));
  const completed = run.trace.filter((step) => step.status === "SUCCEEDED" || step.status === "NEEDS_REVIEW").slice(-2);
  return <div className="agent-run-log" aria-live="polite"><div className="agent-log-title"><CircleNotch size={18} className="spin" /><strong>Agent 正在制作方案</strong></div><p>现在在做：{stageLabel(latestAttempt?.stage_key ?? run.current_stage)}</p><ol>{completed.map((step) => <li key={step.sequence}><Check size={14} /> {stageLabel(step.stage_key ?? step.name)}</li>)}<li className="current"><span /> {stageLabel(latestAttempt?.stage_key ?? run.current_stage)}</li></ol><small>自动更新中。这里只显示实际工作进度，不展示模型内部推理。</small></div>;
}

function UserRevisionOutcome({ run }: { run: DirectionRun }) {
  const effect = run.user_revision_effect;
  const basis = userRevisionBasis(run);
  const interpretation = run.feedback_interpretation;
  const manifest = run.change_manifest;
  const surfaceLabels: Record<string, string> = {
    creative_direction: "创作方向",
    lyrics: "演唱歌词",
    composition: "Hook、旋律与曲式",
    arrangement: "段落编曲",
    vocal_design: "人声设计",
    sound_design: "声音设计",
    generation_handoff: "生成交接",
  };
  const readableFields = (fields: string[]) => fields.map((field) => ({
    "song_plan.sections[].lyrics": "演唱歌词",
    "song_plan.core_hook": "核心 Hook",
    "song_plan.melodic_strategy": "旋律策略",
    "song_plan.structure": "曲式结构",
    "arrangement[].energy": "段落能量",
    "arrangement[].sound_actions": "配器与进入/退出",
    "vocal_design": "人声设计",
    "sound_plan": "声音设计",
    "generation_package": "生成交接",
    "creative_brief": "创作命题",
    "emotion_profile": "情绪走向",
    "music_dna": "音乐 DNA",
  }[field] ?? field));
  if (manifest && interpretation) {
    return <section className="revision-outcome revision-manifest" aria-label="本次方案修改结果">
      <span className="eyebrow">这版修改已核对</span>
      <strong>{manifest.summary}</strong>
      <div className="revision-manifest-grid">
        <div><b>我理解你想改</b>{interpretation.change_targets.slice(0, 3).map((item, index) => <span key={`${item.text}-${index}`}>{surfaceLabels[item.target_surface ?? "creative_direction"]}：{item.text}</span>)}</div>
        {interpretation.keep.length > 0 && <div><b>这次保留</b>{interpretation.keep.slice(0, 2).map((item, index) => <span key={`${item.text}-${index}`}>{item.text}</span>)}</div>}
        <div><b>本版实际改了</b>{manifest.applied.map((delta, index) => <span key={`${delta.target_surface}-${index}`}>{surfaceLabels[delta.target_surface]}：{readableFields(delta.changed_fields).join("、")}</span>)}</div>
        {manifest.unresolved.length > 0 && <div><b>还没有确认</b>{manifest.unresolved.slice(0, 2).map((item, index) => <span key={`${item.requested_text}-${index}`}>{item.reason}</span>)}</div>}
      </div>
      <small>这里只核对文字方案是否真的变化；是否更好听，仍以你的试听为准。</small>
    </section>;
  }
  if (!effect && !(basis?.scope === "lyrics" && basis.replacement_lyrics)) return null;
  if (effect) {
    return <section className="revision-outcome" aria-label="本次方案修改结果">
      <span className="eyebrow">本次修改结果</span>
      <strong>{effect.summary}</strong>
      <div className="revision-outcome-list">{basis?.instruction && <span>你的要求：{basis.instruction}</span>}<span>实际变化：{effect.changed_fields.join("、")}</span>{effect.protected_items.map((item) => <span key={item}>保留：{item}</span>)}</div>
    </section>;
  }
  return <section className="revision-outcome legacy" aria-label="本版歌词保留规则">
    <span className="eyebrow">本版歌词规则</span>
    <strong>你当时提供了完整新版歌词，因此 Agent 按逐行保留执行，不会再改写其中的字句。</strong>
    <div className="revision-outcome-list"><span>若要让 Agent 重写歌词，请新建一次“歌词改写”，不要勾选完整歌词保留。</span></div>
  </section>;
}

function CreativeStanceSummary({ stance }: { stance: CreativeStance }) {
  const observedEvidence = textItems(stance.observed_evidence);
  const mustPreserve = textItems(stance.must_preserve);
  const mustAvoid = textItems(stance.must_avoid);
  const proposal = textValue(stance.agent_proposal);
  return <section className="creative-stance" aria-label="创作立场">
    <div className="creative-stance-heading"><strong>创作立场</strong><span>{creativeStanceModeLabels[stance.mode]}</span></div>
    <div className="creative-stance-rows">
      {observedEvidence.length > 0 && <div><b>来源观察</b><p>{observedEvidence.join(" · ")}</p></div>}
      {proposal && <div><b>Agent 提案</b><p>{proposal}</p></div>}
      {mustPreserve.length > 0 && <div><b>保留什么</b><p>{mustPreserve.join(" · ")}</p></div>}
      {mustAvoid.length > 0 && <div className="creative-stance-avoid"><b>刻意不写</b><p>{mustAvoid.join(" · ")}</p></div>}
    </div>
    <small>不符合你的意思？用“修改这版方案”直接说明要保留或不写什么。</small>
  </section>;
}

function TakeProvenanceSummary({ provenance }: { provenance: TakeProvenance }) {
  const planTitle = provenance.run?.outputs.song_plan?.working_title ?? "未命名方案";
  const sourceLabel = provenance.versionLabel
    ? `${provenance.versionLabel} · ${planTitle}`
    : "方案版本未记录";
  return <section className={`take-provenance take-provenance-${provenance.state}`} aria-label="本次音频来源">
    <div className="take-provenance-heading"><span>本次音频来源</span><strong>{provenance.state === "verified" ? "已核验" : provenance.state === "manual" ? "人工导入" : "待核对"}</strong></div>
    <dl>
      <div><dt>方案</dt><dd>{sourceLabel}</dd></div>
      <div><dt>服务</dt><dd>{provenance.providerLabel}{provenance.modelLabel ? ` · ${provenance.modelLabel}` : ""}</dd></div>
    </dl>
    <small>{provenance.note}</small>
  </section>;
}

function LyricsSheet({
  songPlan,
  planAvailable,
  provenanceState,
}: {
  songPlan: DirectionRun["outputs"]["song_plan"];
  planAvailable: boolean;
  provenanceState: TakeProvenanceState;
}) {
  if (!planAvailable || provenanceState === "incomplete") {
    return <div className="lyrics-sheet-empty lyrics-sheet-unavailable"><strong>暂不显示方案与歌词</strong><span>这首音频的来源记录还不完整，不能安全地把其他版本的内容放在这里。</span></div>;
  }
  if (!songPlan) {
    return <div className="lyrics-sheet-empty"><strong>该方案未保留结构化歌词</strong><span>这不代表没有人声；当前只是不具备可确认展示的歌词记录。</span></div>;
  }
  const sections = songPlan?.sections.filter((section) => section.section_type === "vocal" && section.lyrics.length > 0) ?? [];
  if (sections.length === 0) return <div className="lyrics-sheet-empty"><strong>该方案没有可展示的演唱歌词</strong><span>可能是纯器乐，也可能是这版没有保留歌词；系统不会把别的版本歌词放在这里。</span></div>;
  return <details className="lyrics-sheet" open><summary>这首音频对应的歌词 <span>{songPlan.lyrics_origin === "user_provided" ? "你的原词" : "该方案歌词"}</span></summary><div>{sections.map((section, index) => <article key={`${section.name}-${index}`}><strong>{section.name}</strong><p>{section.lyrics.join("\n")}</p></article>)}</div></details>;
}

function PairwiseComparison({ projectId, job, takes, comparisons, onSaved }: { projectId: string; job: GenerationJob; takes: [GenerationTake, GenerationTake]; comparisons: TakeComparisonEvidence[]; onSaved: () => Promise<void> }) {
  const recorded = comparisons.find((item) => item.candidates.map((candidate) => candidate.take_id).join("|") === job.take_ids.join("|"));
  const [choice, setChoice] = useState<string | null>(null);
  const [reason, setReason] = useState("");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function save() {
    if (!choice || reason.trim().length < 3) return;
    setSaving(true); setError(null);
    try {
      await api<TakeComparisonEvidence>(`/projects/${projectId}/take-comparisons`, {
        method: "POST",
        body: JSON.stringify({ candidate_take_ids: job.take_ids, selected_take_id: choice, reason: reason.trim() }),
      });
      await onSaved();
    } catch (caught) { setError(explainError(caught)); }
    finally { setSaving(false); }
  }

  return <section className="pairwise-panel" aria-labelledby={`pairwise-${job.id}`}><div><span className="eyebrow">同一次任务的双版本</span><h3 id={`pairwise-${job.id}`}>哪一版更接近你？</h3><p>只比较同一个已核验生成任务返回的 A / B，不混入其他方案、旧版本或手动导入音频。</p></div>{recorded ? <div className="pairwise-recorded"><Check size={18} /> 已记录：更喜欢版本 {recorded.selected_take_id === takes[0].id ? "A" : "B"}</div> : <div className="pairwise-form"><div className="pair-choices">{takes.map((take, index) => <label key={take.id} className={choice === take.id ? "selected" : ""}><input type="radio" name={`pair-${job.id}`} checked={choice === take.id} onChange={() => setChoice(take.id)} /><strong>版本 {index === 0 ? "A" : "B"}</strong><span>{take.duration_seconds ? `${Math.round(take.duration_seconds)} 秒` : "已验证"}</span></label>)}</div><label className="pair-reason">为什么？<input value={reason} onChange={(event) => setReason(event.target.value)} placeholder="例如：B 的副歌更有释放感" /></label><button type="button" className="secondary-button" onClick={save} disabled={saving || !choice || reason.trim().length < 3}>{saving ? "正在保存…" : "保存本次比较"}</button>{error && <div className="studio-error" role="alert">{error}</div>}</div>}</section>;
}

function BatchComparison({ projectId, batch, takes, onSelectTake, onSaved }: {
  projectId: string;
  batch: GenerationBatch;
  takes: GenerationTake[];
  onSelectTake: (takeId: string) => void;
  onSaved: () => Promise<void>;
}) {
  const [choice, setChoice] = useState<string | null>(batch.selected_take_id);
  const [reason, setReason] = useState(batch.selection_reason ?? "");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function save() {
    if (!choice || reason.trim().length < 3) return;
    setSaving(true); setError(null);
    try {
      await api<GenerationBatch>(`/projects/${projectId}/generation/batches/${batch.id}/selection`, {
        method: "PUT",
        body: JSON.stringify({ take_id: choice, reason: reason.trim() }),
      });
      await onSaved();
    } catch (caught) { setError(explainError(caught)); }
    finally { setSaving(false); }
  }

  return <section className="batch-comparison-panel" aria-labelledby={`batch-${batch.id}`}>
    <div className="batch-comparison-heading"><span className="eyebrow">同一次多模型批次</span><h3 id={`batch-${batch.id}`}>哪一个版本最接近你想要的作品？</h3><p>这里只放同一方案、同一批次且平台任务均已核验的版本；不把跨版本音频伪装成模型对比。</p></div>
    <div className="batch-version-grid">{takes.map((take, index) => <label key={take.id} className={choice === take.id ? "selected" : ""}><input type="radio" name={`batch-${batch.id}`} checked={choice === take.id} onChange={() => { setChoice(take.id); onSelectTake(take.id); }} /><strong>候选 {index + 1}</strong><span>{take.duration_seconds ? `${Math.round(take.duration_seconds)} 秒` : "已验证"}</span><button type="button" onClick={(event) => { event.preventDefault(); onSelectTake(take.id); }}>试听这个版本</button></label>)}</div>
    <label className="pair-reason">为什么更喜欢它？<input value={reason} onChange={(event) => setReason(event.target.value)} placeholder="例如：旋律更有记忆点，人声也更自然" /></label>
    <button type="button" className="secondary-button" onClick={save} disabled={saving || !choice || reason.trim().length < 3}>{saving ? "正在保存…" : batch.selected_take_id ? "更新我的选择" : "保存我选中的版本"}</button>
    {batch.selected_take_id && <div className="pairwise-recorded"><Check size={18} /> 已保存本次多模型选择</div>}{error && <div className="studio-error" role="alert">{error}</div>}
  </section>;
}

function routeCostLine(route: GenerationBatchRoutePreview) {
  const quote = route.quote;
  if (quote.billing_mode === "metered_usd") {
    return `预计 $${(quote.estimated_cost_usd ?? 0).toFixed(3)}；上限 $${(quote.max_cost_usd ?? quote.estimated_cost_usd ?? 0).toFixed(3)}`;
  }
  if (quote.billing_mode === "token_plan_quota") {
    return `目录等值约 ¥${quote.catalog_value_cny ?? "—"}${quote.estimated_points_if_fallback ? `；额度不足时约 ${quote.estimated_points_if_fallback} 积分` : ""}`;
  }
  if (quote.estimated_provider_credits) {
    return `${quote.estimated_provider_credits} ${quote.provider_credit_unit ?? "平台积分"}`;
  }
  return `${route.max_paid_outputs} 个计费输出；实际扣量以账户为准`;
}

function GenerationConfirmation({ preview, project, rights, busy, onRights, onClose, onModeChange, onConfirm }: {
  preview: GenerationBatchPreview;
  project: CreativeProject;
  rights: boolean;
  busy: boolean;
  onRights: (value: boolean) => void;
  onClose: () => void;
  onModeChange: (
    mode: GenerationSelectionMode,
    requestedAdapter?: string | null,
    requestedAdapters?: GenerationAdapterId[],
  ) => Promise<void>;
  onConfirm: () => Promise<void>;
}) {
  const [choosingProvider, setChoosingProvider] = useState(
    preview.mode === "selected_provider" || preview.mode === "selected_providers",
  );
  const [requestedAdapters, setRequestedAdapters] = useState<GenerationAdapterId[]>(
    preview.mode === "selected_providers"
      ? preview.requested_adapters
      : preview.requested_adapter ? [preview.requested_adapter] : [],
  );
  useEffect(() => {
    setChoosingProvider(
      preview.mode === "selected_provider" || preview.mode === "selected_providers",
    );
    setRequestedAdapters(
      preview.mode === "selected_providers"
        ? preview.requested_adapters
        : preview.requested_adapter ? [preview.requested_adapter] : [],
    );
  }, [preview.batch_preview_sha256, preview.mode, preview.requested_adapter, preview.requested_adapters]);
  const routeOptions = new Map<string, { adapter: string; provider: string; compatible: boolean; reason: string }>();
  for (const route of preview.routes) {
    routeOptions.set(route.adapter, {
      adapter: route.adapter,
      provider: route.provider,
      compatible: true,
      reason: route.route_decision.capability_match[0] ?? "可完整承载当前方案",
    });
  }
  for (const raw of preview.excluded_routes) {
    const adapter = typeof raw.adapter === "string" ? raw.adapter : "";
    const provider = typeof raw.provider === "string" ? raw.provider : "";
    if (!adapter || routeOptions.has(adapter)) continue;
    const compatible = raw.projection_status === "COMPATIBLE";
    const reasons = Array.isArray(raw.reasons) ? raw.reasons.filter((item): item is string => typeof item === "string") : [];
    routeOptions.set(adapter, {
      adapter,
      provider,
      compatible,
      reason: compatible ? "可用于当前方案" : reasons.at(-1) ?? "当前方案不兼容",
    });
  }
  const options = [...routeOptions.values()];
  const compatibleCount = options.filter((item) => item.compatible).length;
  const providerSelectionPending = choosingProvider && (
    preview.mode !== "selected_providers"
    || requestedAdapters.join("|") !== preview.requested_adapters.join("|")
  );
  const modeLabel = preview.mode === "agent_recommended"
    ? "Agent 推荐"
    : preview.mode === "selected_provider" || preview.mode === "selected_providers"
      ? "自选模型"
      : "全部兼容模型对比";
  function toggleRequestedAdapter(adapter: GenerationAdapterId) {
    setRequestedAdapters((current) => (
      current.includes(adapter)
        ? current.filter((item) => item !== adapter)
        : [...current, adapter]
    ));
  }

  return <div className="modal-backdrop" role="presentation"><section className="generation-modal generation-choice-modal" role="dialog" aria-modal="true" aria-labelledby="generation-title">
    <button className="modal-close" type="button" onClick={onClose} aria-label="关闭"><X size={19} /></button>
    <div className="eyebrow">最后一步 · 付费提交前确认</div>
    <h2 id="generation-title">选择这次怎么生成</h2>
    <p>同一份创作方案可以交给 Agent，也可以由你选中几个模型，或让所有兼容模型一起对比。</p>

    <div className="generation-modes" role="group" aria-label="生成方式">
      <button type="button" className={preview.mode === "agent_recommended" ? "active" : ""} disabled={busy} onClick={() => { setChoosingProvider(false); void onModeChange("agent_recommended"); }}><strong>Agent 推荐</strong><span>根据方案和历史试听选择一条路线</span></button>
      <button type="button" className={preview.mode === "selected_provider" || preview.mode === "selected_providers" || choosingProvider ? "active" : ""} disabled={busy} onClick={() => setChoosingProvider(true)}><strong>自选模型</strong><span>任选 1–5 个兼容模型进行对比</span></button>
      <button type="button" className={preview.mode === "compare_all_compatible" ? "active" : ""} disabled={busy || compatibleCount < 2} onClick={() => { setChoosingProvider(false); void onModeChange("compare_all_compatible"); }}><strong>全部模型对比</strong><span>{compatibleCount} 条兼容路线一起生成</span></button>
    </div>

    {choosingProvider && <div className="provider-choice-list" aria-label="选择音乐模型">
      {options.map((option) => {
        const adapter = option.adapter as GenerationAdapterId;
        const selected = requestedAdapters.includes(adapter);
        return <label key={option.adapter} className={selected ? "selected" : ""} data-incompatible={!option.compatible}>
          <input type="checkbox" checked={selected} disabled={busy || !option.compatible} onChange={() => toggleRequestedAdapter(adapter)} />
          <span><strong>{providerLabels[option.provider] ?? option.provider}</strong><small>{option.reason}</small></span>
          <em>{option.compatible ? (selected ? "已选择" : "可选择") : "不适合本版"}</em>
        </label>;
      })}
      <div className="provider-choice-actions">
        <span>已选择 {requestedAdapters.length} 个模型</span>
        <button type="button" disabled={busy || requestedAdapters.length === 0} onClick={() => void onModeChange("selected_providers", null, requestedAdapters)}>核对这 {requestedAdapters.length} 个模型</button>
      </div>
    </div>}

    {providerSelectionPending ? <p className="quote-boundary">请勾选至少一个标记为“可选择”的模型，再核对任务数量、候选数和费用边界。</p> : <>
      <div className="batch-summary"><div><span>当前方式</span><strong>{modeLabel}</strong></div><div><span>真实任务</span><strong>{preview.total_generation_requests} 次</strong></div><div><span>预计交付</span><strong>{preview.total_paid_outputs} 个版本</strong></div><div><span>目标长度</span><strong>约 {Math.max(1, Math.round(project.source.target_duration_seconds / 60))} 分钟</strong></div></div>

      <div className="batch-route-list">{preview.routes.map((route) => <article key={route.adapter}><div><strong>{providerLabels[route.provider] ?? "音乐生成服务"}</strong><span>{route.max_paid_outputs} 个版本</span></div><p>{routeCostLine(route)}</p></article>)}</div>
      {preview.excluded_routes.some((item) => item.projection_status === "INCOMPATIBLE") && <details className="excluded-routes"><summary>为什么有些模型没有参与？</summary>{preview.excluded_routes.filter((item) => item.projection_status === "INCOMPATIBLE").map((item) => <p key={String(item.adapter)}><strong>{providerLabels[String(item.provider)] ?? String(item.provider)}</strong>：当前方案无法被这条路线完整表达，因此提交前已跳过。</p>)}</details>}
      <p className="quote-boundary">这是一次真实付费授权。每个任务独立保存；部分失败不会重新提交已经执行过的任务。</p>
      <label className="rights-check"><input type="checkbox" checked={rights} onChange={(event) => onRights(event.target.checked)} /><span>我确认提交的素材拥有创作或使用权，并授权上方 {preview.total_generation_requests} 次生成任务。</span></label>
      <button className="primary-button wide" type="button" disabled={!rights || busy} onClick={() => void onConfirm()}>{busy ? "正在处理这次请求…" : `确认并生成 ${preview.total_paid_outputs} 个版本`}</button>
    </>}
  </section></div>;
}

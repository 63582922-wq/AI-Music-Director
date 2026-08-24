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
import { api, ApiError, explainError } from "@/lib/api";
import type {
  AudioSourceRightsBasis,
  CreativeStance,
  CreativeProject,
  DirectionRun,
  DirectionRunPreflight,
  GenerationBatch,
  GenerationBatchPreview,
  GenerationBatchRoutePreview,
  ResumeGenerationBatchRequest,
  GenerationSelectionMode,
  GenerationAdapterId,
  GenerationJob,
  GenerationTake,
  LyricTranslationArtifact,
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

const audioRightsLabels: Record<AudioSourceRightsBasis, string> = {
  owned_or_created: "我创作或拥有这段音频",
  licensed: "我已获得使用许可",
  public_domain: "公共领域素材",
  authorized_reference_only: "仅获授权用于创作参考",
};

function isAudioFile(file: File) {
  return file.type.startsWith("audio/") || /\.(?:mp3|wav|m4a|flac|ogg)$/i.test(file.name);
}

function dateLabel(value: string) {
  return new Intl.DateTimeFormat("zh-CN", { month: "short", day: "numeric" }).format(new Date(value));
}

function stageLabel(stage: string | null | undefined) {
  if (!stage) return "整理创作方案";
  return stageLabels[stage] ?? stage.replaceAll("_", " ");
}

function lyricsLanguageLabel(language: string) {
  if (language === "英文") return "英文演唱（附中文对照）";
  if (language === "中英文") return "中英文演唱";
  return language;
}

function isEnglishOnlySongPlan(songPlan: DirectionRun["outputs"]["song_plan"]) {
  if (!songPlan) return false;
  const language = songPlan.language.trim();
  if (/中英|双语|bilingual|mixed|chinese\s*(?:and|&|\+)\s*english|english\s*(?:and|&|\+)\s*chinese/i.test(language)) return false;
  return /英文|english/i.test(language)
    && songPlan.sections.some((section) => section.section_type === "vocal" && section.lyrics.length > 0);
}

function translationForRun(project: CreativeProject, runId: string | null | undefined) {
  if (!runId) return null;
  return [...(project.lyric_translations ?? [])]
    .reverse()
    .find((artifact) => (
      artifact.run_id === runId
      && artifact.display_only === true
      && artifact.eligible_for_music_generation === false
    )) ?? null;
}

function friendlyTranslationError(caught: unknown) {
  const raw = explainError(caught).trim();
  if (/not.+english|english.+required|source language/i.test(raw)) return "这版不是纯英文演唱方案，不需要生成中文对照。";
  if (/run.+not.+succeed|succeeded direction|direction.+incomplete/i.test(raw)) return "这版方案还没有完成，完成后才能生成中文对照。";
  if (/credential|api.?key|not configured|unavailable/i.test(raw)) return "文字服务暂时不可用。英文歌词和已有音频都不受影响，请检查连接服务后重试。";
  if (/timeout|network|connect/i.test(raw)) return "文字服务暂时没有响应。英文歌词和已有音频都不受影响，请稍后重试。";
  if (/[㐀-鿿]/.test(raw) && !/\b[A-Z][A-Z0-9_]{5,}\b|Traceback|stack trace|\/api\//.test(raw)) return raw;
  return "中文对照没有生成。英文歌词和已有音频都已保留，请重试。";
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
    note: "音频文件、方案版本与平台任务身份一致；这不等于歌词、声线或编曲已经符合要求。",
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
  if (job.status === "UNKNOWN_SUBMISSION") {
    const canQueryOriginalTask = Boolean(job.provider_song_id)
      && ["mureka_music", "sunoapi_org"].includes(job.adapter);
    return canQueryOriginalTask
      ? { tone: "checking", label: "结果未确认 · 可重新查询" }
      : { tone: "failed", label: "提交被中断 · 无法自动查询" };
  }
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

function lyricLineFingerprint(lyrics: string) {
  return lyrics
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line && !(line.startsWith("[") && line.endsWith("]")))
    .join("\n");
}

function lyricEditMarkerText(line: string) {
  const match = line.trim().match(/^(?:“([^“”\n]{3,500})”|「([^「」\n]{3,500})」|『([^『』\n]{3,500})』|"([^"]{3,500})")$/);
  return match?.slice(1).find(Boolean)?.trim() ?? null;
}

function lyricEditMarkers(lyrics: string) {
  return lyrics.split(/\r?\n/).map(lyricEditMarkerText).filter((value): value is string => Boolean(value));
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

function isSafeDirectReason(reason: string) {
  const normalized = reason.trim();
  return normalized.length > 0
    && /[\u3400-\u9fff]/.test(normalized)
    && !/(Traceback|stack trace|\/api\/|\.py:\d|\b[A-Z][A-Z0-9_]{5,}\b)/.test(normalized);
}

function friendlyWorkspaceError(caught: unknown) {
  const raw = explainError(caught);
  const detail = caught instanceof ApiError && typeof caught.detail === "object" && caught.detail
    ? caught.detail as { code?: unknown; reason?: unknown }
    : null;
  const code = typeof detail?.code === "string" ? detail.code : "";
  const backendReason = typeof detail?.reason === "string" ? detail.reason.trim() : raw.trim();
  if (code === "NO_COMPATIBLE_GENERATION_ROUTE" || raw.includes("NO_COMPATIBLE_GENERATION_ROUTE") || raw.includes("没有能完整承载这版方案")) {
    const isOldGenericReason = backendReason.includes("请先调整创作方案后再确认生成")
      || backendReason.includes("请先修改方案")
      || backendReason.includes("没有能完整承载这版方案");
    if (!isOldGenericReason && isSafeDirectReason(backendReason)) return backendReason;
    return "没有可用模型。系统没能把这版方案转换成模型可接受的请求。没有提交，也没有扣费；你不需要为了这个系统错误修改作品。";
  }
  if (code === "SELECTED_GENERATION_ROUTE_INCOMPATIBLE" || raw.includes("SELECTED_GENERATION_ROUTE_INCOMPATIBLE") || raw.includes("无法完整承载当前方案")) {
    if (isSafeDirectReason(backendReason) && !backendReason.includes("无法完整承载当前方案")) return backendReason;
    return "这个模型不支持当前方案。没有提交，也没有扣费。请改选标为“可生成”的模型，或交给 Agent 选择。";
  }
  if (raw.includes("currently selected direction")) {
    return "你正在查看的方案已经变化。请重新选择生成方式；确认付费前，系统会把当前版本设为主版本。";
  }
  if (raw.includes("requires a succeeded direction")) {
    return "这版方案还没通过检查，不能生成音乐。请先重新检查这版；没有提交，也没有扣费。";
  }
  if (raw.includes("Critic optimization requires")) {
    return "这版没有可复用的文字审阅记录。直接写下你听到的问题，Agent 会从试听证据重新整理下一版。";
  }
  if (raw.includes("another external music generation is already in progress")) {
    return "音乐生成正在按顺序执行。已经完成的版本会保留，请等待当前任务结束。";
  }
  if (raw.includes("GENERATION_BATCH_UNKNOWN_SUBMISSION")) {
    return "平台没有返回明确结果。系统已停止提交后续付费任务。请先点击“重新检查原平台结果”。";
  }
  if (raw.trim().toLowerCase() === "internal server error") {
    return "系统在准备这一步时出错。原作品和已有音频都已保留；没有提交，也没有扣费。请重试。";
  }
  if (!/[\u3400-\u9fff]/.test(raw)) {
    return "操作没有完成。原作品和已有音频都已保留；如果这是生成前的步骤，没有提交，也没有扣费。请重试。";
  }
  return raw;
}

function friendlyAudioSourceError(filename: string, caught: unknown) {
  const raw = explainError(caught).toLowerCase();
  if (raw.includes("100 mb") || raw.includes("100mb")) return `“${filename}”超过 100 MB，不能作为参考音频加入。`;
  if (raw.includes("15 minute")) return `“${filename}”超过 15 分钟，不能作为参考音频加入。`;
  if (raw.includes("unsupported reference audio") || raw.includes("codec is not supported") || raw.includes("extension does not match")) return `“${filename}”无法识别。请使用 MP3、WAV、M4A、FLAC 或 OGG。`;
  if (raw.includes("could not be decoded") || raw.includes("could not be validated") || raw.includes("empty signal")) return `“${filename}”无法读取，请确认文件能正常播放后重试。`;
  if (raw.includes("maximum of 3 reference audio")) return "这个作品最多可加入 3 份参考音频。";
  if (raw.includes("maximum of 12 creative sources")) return "这个作品的素材已达到 12 份上限。";
  if (raw.includes("duplicate") || raw.includes("already")) return `“${filename}”已经在这个作品里。`;
  return `“${filename}”没有加入。原作品和其他素材都已保留，请重试。`;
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
  const [lyricsVerifyingTakeId, setLyricsVerifyingTakeId] = useState<string | null>(null);
  const [lyricsTranslatingRunId, setLyricsTranslatingRunId] = useState<string | null>(null);
  const [lyricsTranslationErrors, setLyricsTranslationErrors] = useState<Record<string, string>>({});
  const [editing, setEditing] = useState(false);
  const [titleDraft, setTitleDraft] = useState("");
  const [inspirationDraft, setInspirationDraft] = useState("");
  const [lyricsLanguageDraft, setLyricsLanguageDraft] = useState("由 Agent 决定");
  const [vocalPreferenceDraft, setVocalPreferenceDraft] = useState<"agent_decides" | "male_lead" | "female_lead" | "duet">("agent_decides");
  const [planEditing, setPlanEditing] = useState(false);
  const [planEditScope, setPlanEditScope] = useState<PlanEditScope>("overall");
  const [planInstruction, setPlanInstruction] = useState("");
  const [planSectionNames, setPlanSectionNames] = useState<string[]>([]);
  const [replacementLyrics, setReplacementLyrics] = useState("");
  const [uploading, setUploading] = useState(false);
  const [pendingAudioFiles, setPendingAudioFiles] = useState<File[]>([]);
  const [audioRightsBasis, setAudioRightsBasis] = useState<AudioSourceRightsBasis | "">("");
  const [audioBorrowIntent, setAudioBorrowIntent] = useState("");
  const [audioAvoidIntent, setAudioAvoidIntent] = useState("不复制具体旋律、歌词或歌手身份。");
  const sourceInputRef = useRef<HTMLInputElement>(null);
  const imageInputRef = useRef<HTMLInputElement>(null);

  function applyLoadedProject(loaded: CreativeProject) {
    setProject(loaded);
    setFocusedRunId((current) => (
      current && loaded.runs.some((run) => run.id === current)
        ? current
        : preferredRun(loaded)?.id ?? null
    ));
  }

  async function refreshProject() {
    const loaded = await api<CreativeProject>(`/projects/${projectId}`);
    applyLoadedProject(loaded);
    return loaded;
  }

  async function load() {
    const loaded = await api<CreativeProject>(`/projects/${projectId}`);
    applyLoadedProject(loaded);

    // The opened work is the primary surface.  Library summaries and trash
    // are secondary navigation data; they must not keep the whole workspace
    // behind the loading screen when either request is slow or unavailable.
    setLoading(false);
    const rowsPromise = api<ProjectSummary[]>("/projects/summaries")
      .catch(async () => {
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
      })
      .catch(() => [] as ProjectSummary[]);
    const deletedPromise = api<TrashEntry[]>("/projects/trash").catch(() => [] as TrashEntry[]);
    const [rows, deleted] = await Promise.all([rowsPromise, deletedPromise]);
    setSummaries(rows);
    setTrash(deleted);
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
  const currentLyricsText = lyricsForEditing(run);
  const editedLyricsChanged = lyricLineFingerprint(replacementLyrics) !== lyricLineFingerprint(currentLyricsText);
  const localLyricEditMarkers = lyricEditMarkers(replacementLyrics);
  const hasLocalLyricEdit = localLyricEditMarkers.length > 0;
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
  const step = takes.length > 0 ? 3 : run && ["SUCCEEDED", "NEEDS_REVIEW"].includes(run.status) ? 2 : 1;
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
  const pendingGenerationJobs = latestGenerationBatchJobs.filter((job) => job.status === "AWAITING_AUTHORIZATION");
  const pendingBatchJobs = pendingGenerationJobs.length;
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
  const unrecoverableUnknownJobs = unknownGenerationJobs.filter((job) => (
    !recoverableUnknownJobs.some((candidate) => candidate.id === job.id)
  ));
  const importableUnknownJobs = unrecoverableUnknownJobs.filter((job) => (
    !["mureka_music", "sunoapi_org"].includes(job.adapter)
  ));
  const retryableVerificationJobs = latestGenerationBatchJobs.filter((job) => (
    ["VERIFICATION_FAILED", "REJECTED"].includes(job.status)
    && Boolean(job.error)
    && [
      "VERIFICATION_NETWORK_ERROR",
      "VERIFICATION_PROVIDER_ERROR",
      "VERIFICATION_UNEXPECTED_STATUS",
      "VERIFICATION_INVALID_RESPONSE",
      "ACCESS_VERIFICATION_FAILED",
    ].includes(job.error?.code ?? "")
    && !job.submitted_at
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
  const unrecoverableUnknownProviderNames = latestGenerationBatch
    ? latestGenerationBatch.routes.flatMap((route) => {
        const job = unrecoverableUnknownJobs.find((item) => item.id === route.job_id);
        return job ? [providerLabels[route.provider] ?? route.provider] : [];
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
  const canContinueBatchAfterUnknown = Boolean(
    latestGenerationBatch
    && pendingBatchJobs > 0
    && unknownBatchJobs > 0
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
    // UNKNOWN_SUBMISSION is a stopped safety state, not active work.  Polling it
    // cannot produce a result without an explicit provider recovery action and
    // makes the page look as if it is still working forever.
    if (!hasActive && !hasGenerationActive) return;
    // Only refresh this project while work is actually running.  The library
    // list and trash do not change every second, and repeatedly rebuilding
    // them can starve the API when several project tabs are open.
    const timer = window.setInterval(() => void refreshProject().catch(() => undefined), 1300);
    return () => window.clearInterval(timer);
  }, [hasActive, hasGenerationActive, projectId]);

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
          : "方案已完成。你可以查看、修改，或直接选择生成方式。",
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
    setReplacementLyrics(scope === "lyrics" ? lyricsForEditing(parent) : "");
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
    if (!run) return;
    if (run.status === "NEEDS_REVIEW") {
      setBusy(true);
      setError(null);
      setNotice("正在重新检查这版方案…");
      let ready = false;
      try {
        const checked = await api<DirectionRun>(`/runs/${run.id}/revalidate`, { method: "POST" });
        await load();
        ready = checked.status === "SUCCEEDED";
        if (!ready) {
          setNotice(null);
          setError("这版仍有一项问题，不能生成音乐。请先点“修改这版方案”；没有提交，也没有扣费。");
        }
      } catch (caught) {
        setNotice(null);
        setError(friendlyWorkspaceError(caught));
      } finally {
        setBusy(false);
      }
      if (!ready) return;
      setNotice("检查通过，正在准备生成方式…");
    }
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
      setNotice(`已提交 ${generationPreview.total_generation_requests} 个生成任务。完成的版本会陆续出现在试听区。`);
    } catch (caught) { setError(friendlyWorkspaceError(caught)); }
    finally { setBusy(false); }
  }

  async function resumeGenerationBatch(continueAfterUnknown = false) {
    if (
      !latestGenerationBatch
      || (continueAfterUnknown ? !canContinueBatchAfterUnknown : !resumableGenerationBatch)
    ) return;
    const request: ResumeGenerationBatchRequest = {
      expected_batch_preview_sha256: latestGenerationBatch.batch_preview_sha256,
      authorize: true,
    };
    if (continueAfterUnknown) {
      request.continue_after_unknown = true;
      request.acknowledged_unknown_job_ids = unknownGenerationJobs.map((job) => job.id);
      request.authorized_pending_job_ids = pendingGenerationJobs.map((job) => job.id);
      request.expected_generation_requests = pendingBatchJobs;
      request.expected_max_paid_outputs = pendingBatchOutputs;
    }
    setBusy(true); setError(null); setNotice(null);
    try {
      await api<GenerationBatch>(
        `/projects/${projectId}/generation/batches/${latestGenerationBatch.id}/resume`,
        {
          method: "POST",
          body: JSON.stringify(request),
        },
      );
      await load();
      setNotice(continueAfterUnknown
        ? `只继续提交 ${joinChineseLabels(pendingBatchProviderNames)} 的 ${pendingBatchJobs} 个任务；结果未知的任务不会重试。`
        : `正在生成 ${joinChineseLabels(pendingBatchProviderNames)} 的 ${pendingBatchOutputs} 个版本；已经完成的版本不会重新提交。`);
    } catch (caught) { setError(friendlyWorkspaceError(caught)); }
    finally { setBusy(false); }
  }

  async function recoverUnknownGenerationResults() {
    if (recoverableUnknownJobs.length === 0) return;
    setBusy(true); setError(null); setNotice("正在查询原平台任务，不会重新生成或重复付费…");
    try {
      for (const job of recoverableUnknownJobs) {
        await api<GenerationJob>(`/generation-jobs/${job.id}/recover-provider-result`, { method: "POST" });
      }
      await load();
      setNotice("查询完成。已找到的版本会保留在试听区。");
    } catch (caught) { setError(friendlyWorkspaceError(caught)); setNotice(null); }
    finally { setBusy(false); }
  }

  async function importUnknownGenerationResult(job: GenerationJob, files: FileList | null) {
    const file = files?.[0];
    if (!file) return;
    setBusy(true); setError(null); setNotice("正在核对并导入你从平台找到的音频…");
    try {
      const body = new FormData();
      body.set("file", file);
      await api<GenerationTake>(`/generation-jobs/${job.id}/reconciliation/import`, { method: "POST", body });
      await load();
      setNotice("音频已恢复到试听区，并保留了原生成任务的来源记录。");
    } catch (caught) { setError(friendlyWorkspaceError(caught)); setNotice(null); }
    finally { setBusy(false); }
  }

  async function confirmUnknownGenerationNoResult(job: GenerationJob) {
    const provider = providerLabels[job.provider] ?? job.provider;
    const confirmed = window.confirm(
      `只有在你已经到 ${provider} 的任务记录中确认“没有生成结果”时，才继续。确认后系统不会重提这一项，但会允许你继续尚未开始的音乐服务。`,
    );
    if (!confirmed) return;
    setBusy(true); setError(null); setNotice(null);
    try {
      await api(`/generation-jobs/${job.id}/reconciliation/no-result`, {
        method: "POST",
        body: JSON.stringify({ user_confirmed_no_result: true }),
      });
      await load();
      setNotice(`${provider} 已记录为没有结果；这项不会重提。你现在可以决定是否继续其他音乐服务。`);
    } catch (caught) { setError(friendlyWorkspaceError(caught)); }
    finally { setBusy(false); }
  }

  async function retryGenerationVerification() {
    if (retryableVerificationJobs.length === 0) return;
    setBusy(true); setError(null); setNotice("正在重新验证音乐服务；不会提交音乐，也不会扣费…");
    try {
      for (const job of retryableVerificationJobs) {
        await api<GenerationJob>(`/generation-jobs/${job.id}/retry-verification`, {
          method: "POST",
          body: JSON.stringify({ expected_request_sha256: job.request_sha256 }),
        });
      }
      await load();
      setNotice("服务已连接。点击“继续生成”后，还需要确认本次付费任务。");
    } catch (caught) { setError(friendlyWorkspaceError(caught)); setNotice(null); }
    finally { setBusy(false); }
  }

  async function verifySelectedTakeLyrics() {
    const job = selectedTakeProvenance?.job;
    if (!selectedTake || !job || job.adapter !== "sunoapi_org") return;
    setLyricsVerifyingTakeId(selectedTake.id);
    setError(null);
    setNotice("正在读取这首成品的平台时间轴歌词；不会重新生成，也不会扣费…");
    try {
      await api<GenerationTake[]>(`/generation-jobs/${job.id}/verify-lyrics`, {
        method: "POST",
      });
      await load();
      setNotice("歌词核验已更新。文件完整与歌词是否唱对会分别显示。");
    } catch (caught) {
      setError(friendlyWorkspaceError(caught));
      setNotice(null);
    } finally {
      setLyricsVerifyingTakeId(null);
    }
  }

  async function generateLyricsTranslation(runId: string) {
    setLyricsTranslatingRunId(runId);
    setLyricsTranslationErrors((current) => {
      const next = { ...current };
      delete next[runId];
      return next;
    });
    setNotice("正在生成中文对照；只调用文字服务，不会生成音乐…");
    try {
      await api<LyricTranslationArtifact>(`/projects/${projectId}/runs/${runId}/lyrics-translation`, {
        method: "POST",
      });
      await load();
      setNotice("中文对照已生成。它只供阅读，不会发送给音乐模型。");
    } catch (caught) {
      const message = friendlyTranslationError(caught);
      setLyricsTranslationErrors((current) => ({ ...current, [runId]: message }));
      setNotice(null);
    } finally {
      setLyricsTranslatingRunId(null);
    }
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
    setReplacementLyrics(scope === "lyrics" ? lyricsForEditing(run) : "");
    setPlanEditing(true);
    setError(null);
  }

  function selectPlanEditScope(scope: PlanEditScope) {
    setPlanEditScope(scope);
    setPlanSectionNames([]);
    setPlanInstruction("");
    setReplacementLyrics(scope === "lyrics" ? lyricsForEditing(run) : "");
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
    lyricsEditTemplate: string | null = null,
  ) {
    if (!run) return;
    const request = {
      engine: "creative_agent" as const,
      scope,
      instruction: instruction.trim(),
      section_names: scope === "arrangement" ? sectionNames : [],
      replacement_lyrics: scope === "lyrics" && !lyricsEditTemplate && lyrics?.trim() ? lyrics.trim() : null,
      lyrics_edit_template: scope === "lyrics" && lyricsEditTemplate?.trim() ? lyricsEditTemplate.trim() : null,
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
    const instruction = planEditScope === "lyrics"
      ? planInstruction.trim() || "按我编辑后的完整歌词作为本次修改条件，逐行保留，不要自行改写。"
      : planInstruction.trim();
    if (!run || instruction.length < 3) return;
    if (planEditScope === "lyrics") {
      if (replacementLyrics.trim().length < 3) {
        setError("请先编辑完整歌词，再提交这次修改。");
        return;
      }
      if (!editedLyricsChanged) {
        setError("当前歌词还没有变化，请至少修改一行歌词后再提交。");
        return;
      }
    }
    if (planEditScope === "arrangement" && planSectionNames.length === 0) {
      setError("请至少选择一个要调整的段落。");
      return;
    }
    setBusy(true); setError(null);
    try {
      const revision = await createUserPlanRevision(
        planEditScope,
        instruction,
        planSectionNames,
        planEditScope === "lyrics" ? replacementLyrics : null,
        planEditScope === "lyrics" && hasLocalLyricEdit ? replacementLyrics : null,
      );
      if (!revision) return;
      setFocusedRunId(revision.id);
      setPlanEditing(false);
      await load();
      setNotice(planEditScope === "lyrics"
        ? hasLocalLyricEdit
          ? "已把局部歌词指令和其余编辑后的歌词作为本次修改条件提交；Agent 正在制作新方案。"
          : "已把你编辑后的歌词作为本次修改条件提交；Agent 正在制作新方案，旧方案与已有音频会保留。"
        : "Agent 正在按你的修改制作新方案；旧方案与已有音频会保留，不会产生音乐费用。");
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
    const selectedFiles = Array.from(files).filter((file) => !imageOnly || file.type.startsWith("image/"));
    const audioFiles = imageOnly ? [] : selectedFiles.filter(isAudioFile);
    const regularFiles = selectedFiles.filter((file) => !isAudioFile(file));
    if (audioFiles.length > 0) {
      setPendingAudioFiles(audioFiles);
      setAudioRightsBasis("");
      setAudioBorrowIntent("");
      setAudioAvoidIntent("不复制具体旋律、歌词或歌手身份。");
    }
    if (regularFiles.length === 0) {
      if (sourceInputRef.current) sourceInputRef.current.value = "";
      if (imageInputRef.current) imageInputRef.current.value = "";
      return;
    }
    setUploading(true); setError(null); setNotice(null);
    try {
      for (const file of regularFiles) {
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
      setNotice(audioFiles.length > 0 ? "其他素材已加入。请确认参考音频的使用范围。" : "素材已加入，Agent 会在下一版方案中使用它。");
    } catch (caught) { setError(friendlyWorkspaceError(caught)); }
    finally {
      setUploading(false);
      if (sourceInputRef.current) sourceInputRef.current.value = "";
      if (imageInputRef.current) imageInputRef.current.value = "";
    }
  }

  function closeAudioSourceDialog() {
    if (uploading) return;
    setPendingAudioFiles([]);
    setAudioRightsBasis("");
    setAudioBorrowIntent("");
    setAudioAvoidIntent("不复制具体旋律、歌词或歌手身份。");
  }

  async function submitAudioSources() {
    if (pendingAudioFiles.length === 0 || !audioRightsBasis || audioBorrowIntent.trim().length < 3) return;
    setUploading(true);
    setError(null);
    setNotice(null);
    const uploaded = new Set<string>();
    try {
      for (const file of pendingAudioFiles) {
        const body = new FormData();
        body.set("file", file);
        body.set("rights_basis", audioRightsBasis);
        body.set("borrow_intent", audioBorrowIntent.trim());
        if (audioAvoidIntent.trim()) body.set("avoid_intent", audioAvoidIntent.trim());
        try {
          await api(`/projects/${projectId}/audio-sources`, { method: "POST", body });
          uploaded.add(`${file.name}:${file.size}:${file.lastModified}`);
        } catch (caught) {
          throw new Error(friendlyAudioSourceError(file.name, caught));
        }
      }
      await load();
      setPendingAudioFiles([]);
      setAudioRightsBasis("");
      setAudioBorrowIntent("");
      setAudioAvoidIntent("不复制具体旋律、歌词或歌手身份。");
      setNotice("参考音频已加入。Agent 会使用你写明的参考范围，不会把它当成固定歌手声线。");
    } catch (caught) {
      if (uploaded.size > 0) {
        setPendingAudioFiles((current) => current.filter((file) => !uploaded.has(`${file.name}:${file.size}:${file.lastModified}`)));
        await load().catch(() => undefined);
      }
      setError(explainError(caught));
    } finally {
      setUploading(false);
    }
  }

  function beginEdit() {
    if (!project) return;
    setTitleDraft(project.source.title);
    setInspirationDraft(project.source.inspiration || project.source.intent);
    setLyricsLanguageDraft(project.source.lyrics_language || "由 Agent 决定");
    setVocalPreferenceDraft(project.source.vocal_preference ?? "agent_decides");
    setEditing(true);
  }

  async function saveDescription() {
    if (!project || !inspirationDraft.trim()) return;
    setBusy(true); setError(null);
    try {
      const requestsSungWork = lyricsLanguageDraft !== "由 Agent 决定" || vocalPreferenceDraft !== "agent_decides";
      const updated = await api<CreativeProject>(`/projects/${projectId}`, {
        method: "PATCH",
        body: JSON.stringify({
          expected_revision: project.revision,
          source: {
            ...project.source,
            title: titleDraft.trim() || "未命名作品",
            inspiration: inspirationDraft.trim(),
            lyrics_language: lyricsLanguageDraft,
            vocal_preference: vocalPreferenceDraft,
            creation_mode: requestsSungWork && project.source.creation_mode === "instrumental_music" ? "vocal_song" : project.source.creation_mode,
            vocals: requestsSungWork ? "vocal" : project.source.vocals,
          },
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
  const planTranslation = translationForRun(project, run?.id);
  const selectedTakeTranslation = translationForRun(project, selectedTakePlanRun?.id);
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
          <div className="identity-facts"><div><span>风格基调</span><strong>{project.source.style_tags.slice(0, 2).join(" · ") || modeLabels[project.source.creation_mode]}</strong></div><div><span>演唱目标</span><strong>{project.source.vocals === "instrumental" ? "纯器乐" : ({ agent_decides: "由 Agent 决定", male_lead: "男声主唱", female_lead: "女声主唱", duet: "男女对唱" }[project.source.vocal_preference ?? "agent_decides"])} · {lyricsLanguageLabel(project.source.lyrics_language)}</strong></div><div><span>目标长度</span><strong>约 {Math.round(project.source.target_duration_seconds / 60)} 分钟</strong></div><div><span>灵感素材</span><strong>{activeAssets.length ? `${activeAssets.length} 份` : "文字描述"}</strong></div></div>
        </section>

        <div className="creation-rail" aria-label="创作进度"><div className={step >= 1 ? "active" : ""}><span>1</span><div><strong>灵感</strong><small>说出你想表达的感觉</small></div></div><ArrowRight size={18} /><div className={step >= 2 ? "active" : ""}><span>2</span><div><strong>方案</strong><small>Agent 把感觉变成音乐方向</small></div></div><ArrowRight size={18} /><div className={step >= 3 ? "active" : ""}><span>3</span><div><strong>试听</strong><small>听完告诉 Agent 怎么改</small></div></div></div>

        <section className="studio-workbench">
          <div className="workbench-card inspiration-card"><div className="card-label"><MagicWand size={18} /> 灵感</div><p className="brief-text">{project.source.inspiration || project.source.intent}</p><div className="tag-row"><span>{modeLabels[project.source.creation_mode]}</span>{project.source.style_tags.slice(0, 3).map((tag) => <span key={tag}>{tag}</span>)}<span>{project.source.target_duration_seconds}s</span></div>{understoodImageCount > 0 && <small className="source-understanding">Agent 已理解 {understoodImageCount} 张图片；更新方案时会把画面线索作为创作依据。</small>}<div className="source-actions"><button type="button" onClick={() => sourceInputRef.current?.click()} disabled={uploading}><Paperclip size={17} /> {uploading ? "正在加入…" : "添加素材"}</button><button type="button" onClick={() => imageInputRef.current?.click()} disabled={uploading}><ImageIcon size={17} /> 添加图片</button></div><input ref={sourceInputRef} className="visually-hidden" type="file" multiple accept="image/*,audio/*,.txt,.md,.pdf,.doc,.docx" onChange={(event) => void addSource(event.target.files, false)} /><input ref={imageInputRef} className="visually-hidden" type="file" multiple accept="image/*" onChange={(event) => void addSource(event.target.files, true)} /></div>
          <div className="workbench-card direction-card">
            <div className="card-label"><MusicNotes size={18} /> 方案 {run && <span className="card-version">V{creativeRuns.findIndex((item) => item.id === run.id) + 1}</span>}{run?.status === "SUCCEEDED" && <span className={selectedRunIsFocused ? "plan-state current" : "plan-state viewing"}>{selectedRunIsFocused ? "当前主版本" : "正在查看"}</span>}{run?.status === "NEEDS_REVIEW" && <span className="plan-state review">需要检查</span>}</div>
            {hasActive && run && ["QUEUED", "RUNNING"].includes(run.status) ? <AgentRunLog run={run} /> : run?.status === "FAILED" ? <div className="empty-stage failed-plan-stage"><strong>这次方案没有完成</strong><small>{runFailureMessage(run)}</small><div className="failed-plan-actions">{run.parent_run_id && <button type="button" className="secondary-button" onClick={reopenFailedRevision} disabled={busy}>继续修改上一版</button>}<button type="button" className="secondary-button" onClick={returnToUsablePlan} disabled={busy}>回到最近可用方案</button></div></div> : !run || !["SUCCEEDED", "NEEDS_REVIEW"].includes(run.status) ? <div className="empty-stage"><strong>还没有可用方案</strong><small>让 Agent 先把你的描述变成一套可试听的音乐方向。</small><button type="button" className="primary-button" onClick={startDirection} disabled={busy}><MagicWand size={18} /> {busy ? "正在生成…" : "生成方案"}</button></div> : <div className="direction-preview">
              <strong>{output?.song_plan?.working_title || "一套新的音乐方向"}</strong>
              <p>{output?.creative_brief?.narrative || output?.creative_brief?.theme || output?.song_plan?.core_hook || "方案已经准备好，可以继续试听或告诉 Agent 怎么调整。"}</p>
              <UserRevisionOutcome run={run} />
              {hasCreativeStance && creativeStance && <CreativeStanceSummary stance={creativeStance} />}
              {modelProvenance && <small className="model-provenance">{modelProvenance}</small>}
              <details className="plan-details">
                <summary>查看人声、歌词与结构</summary>
                <dl><div><dt>人声</dt><dd>{output?.generation_package?.vocal_status === "required" ? output.vocal_design?.character || "人声作品" : output?.generation_package?.vocal_status === "forbidden" ? "纯器乐" : "Agent 将在生成前收口"}</dd></div><div><dt>歌词</dt><dd>{output?.song_plan?.sections.some((section) => section.section_type === "vocal" && section.lyrics.length) ? "本版歌词已写入方案" : "无演唱歌词"}</dd></div><div><dt>结构</dt><dd>{output?.song_plan?.sections.length ?? output?.arrangement.length ?? 0} 个段落</dd></div></dl>
              </details>
              {run.status === "NEEDS_REVIEW" && <div className="plan-review-note"><strong>这版还不能生成</strong><span>系统会先重新检查。若问题仍在，再修改方案。</span></div>}
              <div className="direction-actions">
                <button type="button" className="secondary-button" onClick={() => openPlanEditor("overall")} disabled={busy || hasActive || hasGenerationActive}><MagicWand size={17} /> 修改这版方案</button>
                <button type="button" className="primary-button" onClick={prepareGeneration} disabled={busy || hasUnfinishedGenerationBatch}>{hasGenerationActive ? "音乐生成中" : unknownBatchJobs ? "先查清平台结果" : pendingBatchJobs ? "先完成本次生成" : run.status === "NEEDS_REVIEW" ? "重新检查这版" : selectedRunIsFocused ? "选择生成方式" : "用这版生成"} <ArrowRight size={17} /></button>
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

        {run && ["SUCCEEDED", "NEEDS_REVIEW"].includes(run.status) && output?.song_plan && <PlanLyricsPanel
          run={run}
          translation={planTranslation}
          translating={lyricsTranslatingRunId === run.id}
          translationError={lyricsTranslationErrors[run.id] ?? null}
          onTranslate={() => void generateLyricsTranslation(run.id)}
        />}

        {latestGenerationBatch && latestGenerationBatch.status !== "COMPLETED" && <section className="generation-progress" aria-live="polite">
          <div className="generation-progress-copy">
            <span className="eyebrow">本次生成</span>
            <strong>{hasGenerationActive ? "正在生成新的音乐版本" : unrecoverableUnknownJobs.length > 0 ? "生成已中断，需要你确认平台结果" : unknownBatchJobs ? `已保留 ${completedBatchOutputs} 个版本，平台结果待查询` : resumableGenerationBatch ? `已经得到 ${completedBatchOutputs} 个可试听版本` : latestGenerationBatch.status === "FAILED" ? "这次没有生成成功" : `已经得到 ${completedBatchOutputs} 个可试听版本`}</strong>
            <p>本次选择了 {latestGenerationBatch.total_generation_requests} 个音乐服务，计划最多得到 {latestGenerationBatch.total_paid_outputs} 个版本；现在可以试听 {completedBatchOutputs} 个。</p>
            {resumableGenerationBatch && <small>{joinChineseLabels(completedBatchProviderNames)} 已完成；{joinChineseLabels(pendingBatchProviderNames)} 尚未开始。你可以先试听现有版本，也可以继续生成。</small>}
            {recoverableUnknownJobs.length > 0 && <small>{joinChineseLabels(unknownBatchProviderNames.filter((name) => !unrecoverableUnknownProviderNames.includes(name)))} 已有平台任务号，但结果还没有确认。点击“重新检查原平台结果”只会查询原任务。</small>}
            {unrecoverableUnknownJobs.length > 0 && <small>{joinChineseLabels(unrecoverableUnknownProviderNames)} 在提交时被应用重启或网络中断，系统没有拿到可查询的任务号。它不会自动重试；其他尚未开始的服务也没有提交、没有扣费。</small>}
            {failedBatchJobs > 0 && <small>有 {failedBatchJobs} 个音乐服务明确没有完成；已收到的版本不会受影响。</small>}
            {latestGenerationBatch.status === "PAUSED" && latestGenerationBatch.pause_message && <small>{latestGenerationBatch.pause_message}</small>}
            <div className="generation-provider-list" aria-label="音乐服务进度">
              {batchProviderStates.map((item) => <div key={item.id}><span>{item.provider}</span><em className={item.tone}>{item.label}</em></div>)}
            </div>
          </div>
          {hasGenerationActive ? <div className="generation-progress-state"><CircleNotch size={20} className="spin" /> 完成后自动出现</div> : unrecoverableUnknownJobs.length > 0 ? <div className="generation-progress-action"><strong>先到平台任务记录中核对</strong><small>如果平台已有成品，先下载后在这里导入；如果平台明确没有结果，再确认“没有生成结果”。</small>{unrecoverableUnknownJobs.map((job) => <div className="generation-recovery-actions" key={job.id}>{importableUnknownJobs.some((candidate) => candidate.id === job.id) && <label className="secondary-button">导入平台已有音频<input className="visually-hidden" type="file" accept="audio/mpeg,audio/wav,audio/x-wav,audio/flac,.mp3,.wav,.flac" disabled={busy} onChange={(event) => { void importUnknownGenerationResult(job, event.currentTarget.files); event.currentTarget.value = ""; }} /></label>}<button type="button" className="secondary-button" onClick={() => void confirmUnknownGenerationNoResult(job)} disabled={busy}>确认平台没有结果</button></div>)}</div> : recoverableUnknownJobs.length > 0 ? <div className="generation-progress-action"><button type="button" className="secondary-button" onClick={recoverUnknownGenerationResults} disabled={busy}>{busy ? "正在查询…" : "重新检查原平台结果"} <ArrowRight size={17} /></button><small>只查询原任务，不会再次生成或付费</small></div> : retryableVerificationJobs.length > 0 ? <div className="generation-progress-action"><button type="button" className="secondary-button" onClick={retryGenerationVerification} disabled={busy}>{busy ? "正在验证…" : `重新验证 ${joinChineseLabels(retryableVerificationJobs.map((job) => providerLabels[job.provider] ?? job.provider))}`}</button><small>只检查当前服务连接；验证通过后仍需你再次确认生成，不会自动扣费。</small></div> : resumableGenerationBatch ? <div className="generation-progress-action"><button type="button" className="primary-button" onClick={() => void resumeGenerationBatch(false)} disabled={busy}>{busy ? "正在继续…" : `继续生成 ${joinChineseLabels(pendingBatchProviderNames)} 的 ${pendingBatchOutputs} 个版本`} <ArrowRight size={17} /></button><small>会提交 {pendingBatchJobs} 个尚未开始的付费任务；现有版本不会重做</small></div> : null}
          {canContinueBatchAfterUnknown && <div className="generation-unknown-continuation" role="group" aria-label="继续剩余生成任务确认">
            <div className="generation-unknown-continuation-copy">
              <strong>要继续其他服务吗？</strong>
              <p>结果未知的任务保持冻结，不查询、不重试；只提交本批次中从未开始的任务。</p>
            </div>
            <dl>
              <div><dt>结果未知</dt><dd>{joinChineseLabels(unknownBatchProviderNames)} 可能已经生成或扣费</dd></div>
              <div><dt>将继续提交</dt><dd>{joinChineseLabels(pendingBatchProviderNames)} · {pendingBatchJobs} 个请求</dd></div>
              <div><dt>最多新增</dt><dd>{pendingBatchOutputs} 个音乐版本</dd></div>
            </dl>
            <button type="button" className="primary-button" onClick={() => void resumeGenerationBatch(true)} disabled={busy}>{busy ? "正在继续…" : `继续生成 ${joinChineseLabels(pendingBatchProviderNames)}（${pendingBatchJobs} 个请求）`} <ArrowRight size={17} /></button>
            <small>点击后只授权上面列出的未开始任务；未知任务不会再次提交。</small>
          </div>}
        </section>}

        {takes.length > 0 && selectedTakeId && selectedTake && selectedTakeProvenance && <section className="listen-dock"><div className="dock-heading"><strong>{isSelectedTakePlaying ? "正在试听" : "当前版本"}</strong><span>{selectedTake.filename}</span></div><audio className="take-player" aria-label={`试听 ${selectedTake.filename}`} controls src={`/api/amd/takes/${selectedTakeId}/audio`} onPlay={() => setIsSelectedTakePlaying(true)} onPause={() => setIsSelectedTakePlaying(false)} onEnded={() => setIsSelectedTakePlaying(false)} onError={() => setIsSelectedTakePlaying(false)} /><TakeProvenanceSummary provenance={selectedTakeProvenance} take={selectedTake} /><LyricsSheet songPlan={selectedTakePlanRun?.outputs.song_plan ?? null} runId={selectedTakePlanRun?.id ?? null} translation={selectedTakeTranslation} planAvailable={Boolean(selectedTakePlanRun)} provenanceState={selectedTakeProvenance.state} take={selectedTake} onVerify={verifySelectedTakeLyrics} verifying={lyricsVerifyingTakeId === selectedTake.id} onTranslate={selectedTakePlanRun ? () => void generateLyricsTranslation(selectedTakePlanRun.id) : undefined} translating={lyricsTranslatingRunId === selectedTakePlanRun?.id} translationError={selectedTakePlanRun ? lyricsTranslationErrors[selectedTakePlanRun.id] ?? null : null} /></section>}

        {selectedTake && selectedTakeProvenance && <ReleasePreparation projectId={project.id} take={selectedTake} provenance={selectedTakeProvenance} translation={selectedTakeTranslation} />}

        {selectedTake && <section className="listening-review" aria-label="试听反馈"><div className="rating-row"><span>这版整体感受</span><div className="score-buttons" aria-label="一到五分">{[1, 2, 3, 4, 5].map((value) => <button key={value} type="button" className={score === value ? "selected" : ""} onClick={() => setScore(value)} aria-label={`${value} 分`}>{value}</button>)}</div><button type="button" className={favorite ? "favorite-button selected" : "favorite-button"} onClick={() => setFavorite((value) => !value)} aria-pressed={favorite}><Heart size={18} weight={favorite ? "fill" : "regular"} /> 喜欢</button></div></section>}

        <section className="feedback-bar"><label className="visually-hidden" htmlFor="studio-feedback">告诉 Agent 你的试听感受</label><div className="feedback-icon"><Heart size={22} /></div><input id="studio-feedback" value={feedback} onChange={(event) => setFeedback(event.target.value)} placeholder={selectedTake ? "写下真实感受：哪里要保留，哪里要改变" : "告诉 Agent 你想怎样调整这个方案"} onKeyDown={(event) => { if (event.key === "Enter") void sendFeedback(); }} /><div className="feedback-actions">{selectedTake && <button type="button" className="quiet-action" onClick={recordFeeling} disabled={busy || feedback.trim().length < 3}>只记录感受</button>}<button type="button" className="feedback-primary" onClick={sendFeedback} disabled={busy || hasActive || hasGenerationActive || feedback.trim().length < 3}>{hasActive ? "Agent 正在创作" : hasGenerationActive ? "音乐生成中" : selectedTake ? "制作下一版" : "发送给 Agent"} <ArrowRight size={17} /></button></div></section>

        {!comparisonBatch && pairJob && pairTakes.length === 2 && <PairwiseComparison projectId={project.id} job={pairJob} takes={[pairTakes[0], pairTakes[1]]} comparisons={project.take_comparisons ?? []} onSaved={() => load().then(() => undefined)} />}
        {comparisonBatch && comparisonBatchTakes.length >= 2 && <BatchComparison projectId={project.id} batch={comparisonBatch} takes={comparisonBatchTakes} onSelectTake={setSelectedTakeId} onSaved={() => load().then(() => undefined)} />}
        {notice && <div className="studio-notice" role="status"><Check size={17} /> {notice}</div>}{error && <div className="studio-error" role="alert"><X size={17} /> {error}</div>}

        <section className="version-strip" aria-labelledby="version-title"><div className="track-heading"><strong id="version-title">方案版本</strong><span>切换只改变正在查看的版本；打开生成确认后，可把这一版设为本次生成的主版本。</span></div><div className="version-cards">{creativeRuns.map((item, index) => { const itemTakes = project.takes.filter((take) => take.run_id === item.id); const isFocused = item.id === run?.id; const isPrimary = item.id === project.selected_run_id; return <button type="button" key={item.id} className={isFocused ? "version-card active" : "version-card"} onClick={() => setFocusedRunId(item.id)}><span>V{index + 1}</span><strong>{item.outputs.song_plan?.working_title || (item.run_purpose === "take_feedback_refinement" ? "试听反馈新版本" : "创作方案")}</strong><small>{["QUEUED", "RUNNING"].includes(item.status) ? "Agent 制作中" : itemTakes.length ? `${itemTakes.length} 个试听` : item.status === "SUCCEEDED" ? "方案完成" : "需要处理"}</small>{isPrimary && <em>主版本</em>}</button>; })}{creativeRuns.length === 0 && <div className="version-empty">生成第一版方案后，会在这里保留完整版本历史。</div>}</div>{run?.status === "SUCCEEDED" && !selectedRunIsFocused && <button type="button" className="select-primary" disabled={busy} onClick={() => void selectPrimary(run.id)}>设为主版本</button>}</section>
      </section>

      {pendingAudioFiles.length > 0 && <div className="modal-backdrop" role="presentation"><section className="generation-modal audio-source-modal" role="dialog" aria-modal="true" aria-labelledby="audio-source-title"><button className="modal-close" type="button" onClick={closeAudioSourceDialog} disabled={uploading} aria-label="关闭"><X size={19} /></button><div className="eyebrow">加入参考音频 · 不生成音乐</div><h2 id="audio-source-title">这段声音可以怎样参考？</h2><p>{pendingAudioFiles.length === 1 ? `文件：${pendingAudioFiles[0].name}` : `共 ${pendingAudioFiles.length} 个音频文件`}</p><label className="modal-field">你对音频拥有什么权利？<select value={audioRightsBasis} onChange={(event) => setAudioRightsBasis(event.target.value as AudioSourceRightsBasis | "")}><option value="">请选择真实情况</option>{Object.entries(audioRightsLabels).map(([value, label]) => <option key={value} value={value}>{label}</option>)}</select></label><label className="modal-field">想参考什么？<textarea value={audioBorrowIntent} onChange={(event) => setAudioBorrowIntent(event.target.value)} placeholder="例如：参考鼓点的松弛感、低音的律动和副歌前的留白；不要复制旋律。" /></label><label className="modal-field">明确不要什么？<textarea value={audioAvoidIntent} onChange={(event) => setAudioAvoidIntent(event.target.value)} /></label><p className="audio-source-boundary">系统会检查音频文件，并把你写下的参考范围交给 Agent。当前不会克隆歌手声线，也不会把参考曲旋律当成你的旋律。</p><button className="primary-button wide" type="button" disabled={uploading || !audioRightsBasis || audioBorrowIntent.trim().length < 3} onClick={submitAudioSources}>{uploading ? "正在加入…" : "确认并加入作品"}</button></section></div>}
      {editing && <div className="modal-backdrop" role="presentation"><section className="generation-modal edit-modal" role="dialog" aria-modal="true" aria-labelledby="edit-title"><button className="modal-close" type="button" onClick={() => setEditing(false)} aria-label="关闭"><X size={19} /></button><div className="eyebrow">更新灵感</div><h2 id="edit-title">修改作品描述</h2><p>保存后，Agent 会根据新的描述制作一版方案；已有方案和试听会保留。</p><label className="modal-field">作品名称<input value={titleDraft} onChange={(event) => setTitleDraft(event.target.value)} /></label><label className="modal-field">这次想表达什么？<textarea value={inspirationDraft} onChange={(event) => setInspirationDraft(event.target.value)} /></label><div className="edit-choice-grid"><label className="modal-field">歌词语言<select value={lyricsLanguageDraft} onChange={(event) => setLyricsLanguageDraft(event.target.value)}><option value="由 Agent 决定">由 Agent 决定</option><option value="中文">中文</option><option value="英文">英文演唱（附中文对照）</option><option value="中英文">中英文演唱</option></select></label><label className="modal-field">人声偏好<select value={vocalPreferenceDraft} onChange={(event) => setVocalPreferenceDraft(event.target.value as typeof vocalPreferenceDraft)}><option value="agent_decides">由 Agent 决定</option><option value="male_lead">男声主唱</option><option value="female_lead">女声主唱</option><option value="duet">男女对唱</option></select></label></div><p className="edit-choice-note">“英文演唱”只把英文歌词交给音乐模型，中文对照单独生成、仅供阅读；“中英文演唱”会把两种语言都写进演唱歌词。人声效果仍以试听为准。</p><button className="primary-button wide" type="button" disabled={busy || !inspirationDraft.trim()} onClick={saveDescription}>{busy ? "正在保存…" : "保存并制作新方案"}</button></section></div>}
      {planEditing && <div className="modal-backdrop" role="presentation"><section className="generation-modal plan-edit-modal" role="dialog" aria-modal="true" aria-labelledby="plan-edit-title"><button className="modal-close" type="button" onClick={() => setPlanEditing(false)} aria-label="关闭"><X size={19} /></button><div className="eyebrow">方案修改 · 不生成音乐</div><h2 id="plan-edit-title">你想改这版的哪里？</h2><p>这会建立一个新的文字方案版本。原方案、原歌词和已生成的音频都会保留；只有之后点击生成音乐才会产生费用。</p><div className="plan-edit-scopes" role="group" aria-label="修改范围"><button type="button" className={planEditScope === "overall" ? "selected" : ""} onClick={() => selectPlanEditScope("overall")}><strong>整体方向</strong><span>情绪、风格、旋律记忆点或人声感觉</span></button><button type="button" className={planEditScope === "lyrics" ? "selected" : ""} onClick={() => selectPlanEditScope("lyrics")}><strong>歌词改写</strong><span>直接编辑当前歌词，改好后作为本次修改条件逐行保留</span></button><button type="button" className={planEditScope === "arrangement" ? "selected" : ""} onClick={() => selectPlanEditScope("arrangement")}><strong>段落编曲</strong><span>只改指定段落的推进、配器或能量</span></button></div>{planEditScope === "arrangement" && <fieldset className="plan-section-picker"><legend>选择要调整的段落</legend>{planSections.map((name) => <label key={name}><input type="checkbox" checked={planSectionNames.includes(name)} onChange={() => togglePlanSection(name)} /> {name}</label>)}</fieldset>}{planEditScope === "lyrics" && <><span className="lyrics-edit-boundary"><strong>歌词可以整首改，也可以只改局部</strong><span>整首改写：直接改歌词。局部改写：删除要让 Agent 重写的原句，在原位置单独一行写“这段歌词改成英文”。带引号的这一行是 Agent 的指令，不会被唱出来；其他未加引号的内容按你编辑后的文字逐字保留，重复段落按出现顺序识别。</span></span><label className="modal-field lyrics-edit-field">编辑完整歌词<textarea aria-label="编辑完整歌词" value={replacementLyrics} onChange={(event) => setReplacementLyrics(event.target.value)} placeholder="直接改写完整歌词；局部改写时，删除要让 Agent 重写的原句，并在原位置单独一行写“这段歌词改成英文”。引号指令不会被唱出来。" /></label><p className="replacement-locked-note">{hasLocalLyricEdit ? "已识别局部修改指令：引号位置交给 Agent 改写，其他文字按你编辑后的内容逐字保留。" : "请至少修改一行歌词。只有歌词真正发生变化，才会创建新的文字方案版本。"}</p></>}<label className="modal-field">{planEditScope === "lyrics" ? "补充说明（可选）" : "告诉 Agent 怎么改"}<textarea value={planInstruction} onChange={(event) => setPlanInstruction(event.target.value)} placeholder={planEditScope === "lyrics" ? "可不填；上面编辑后的歌词已经是本次修改条件。也可以补充：保留副歌第一句，第二段写得更具体。" : planEditScope === "arrangement" ? "例如：Bridge 留白后加入一次弦乐推进，再进入最后一次副歌。" : "例如：副歌更有释放感，保留目前的克制与中文咬字。"} /></label><button className="primary-button wide" type="button" disabled={busy || (planEditScope === "lyrics" ? replacementLyrics.trim().length < 3 || !editedLyricsChanged : planInstruction.trim().length < 3) || (planEditScope === "arrangement" && planSectionNames.length === 0)} onClick={submitPlanEdit}>{busy ? "正在制作新方案…" : planEditScope === "lyrics" ? hasLocalLyricEdit ? "按局部歌词指令制作新方案" : "按编辑后的歌词制作新方案" : "按这个修改制作新方案"}</button></section></div>}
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
    generation_handoff: "生成设置",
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
    "generation_package": "生成设置",
    "creative_brief": "创作命题",
    "emotion_profile": "情绪走向",
    "music_dna": "音乐特征",
  }[field] ?? field));
  if (manifest && interpretation) {
    return <section className="revision-outcome revision-manifest" aria-label="本次方案修改结果">
      <span className="eyebrow">这版修改已完成</span>
      <strong>{manifest.summary}</strong>
      <div className="revision-manifest-grid">
        <div><b>我理解你想改</b>{interpretation.change_targets.slice(0, 3).map((item, index) => <span key={`${item.text}-${index}`}>{surfaceLabels[item.target_surface ?? "creative_direction"]}：{item.text}</span>)}</div>
        {interpretation.keep.length > 0 && <div><b>这次保留</b>{interpretation.keep.slice(0, 2).map((item, index) => <span key={`${item.text}-${index}`}>{item.text}</span>)}</div>}
        <div><b>本版实际改了</b>{manifest.applied.map((delta, index) => <span key={`${delta.target_surface}-${index}`}>{surfaceLabels[delta.target_surface]}：{readableFields(delta.changed_fields).join("、")}</span>)}</div>
        {manifest.unresolved.length > 0 && <div><b>还没有确认</b>{manifest.unresolved.slice(0, 2).map((item, index) => <span key={`${item.requested_text}-${index}`}>{item.reason}</span>)}</div>}
      </div>
      <small>系统已确认文字方案发生了变化；是否更好听，仍以你的试听为准。</small>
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

function LyricsDisplay({
  songPlan,
  translation,
  tone,
}: {
  songPlan: NonNullable<DirectionRun["outputs"]["song_plan"]>;
  translation: LyricTranslationArtifact | null;
  tone: "light" | "dark";
}) {
  const [displayMode, setDisplayMode] = useState<"bilingual" | "source">("bilingual");
  const translationByPosition = useMemo(() => new Map(
    (translation?.lines ?? []).map((line) => [`${line.section_index}:${line.line_index}`, line]),
  ), [translation]);
  const sections = songPlan.sections
    .map((section, sectionIndex) => ({ section, sectionIndex }))
    .filter(({ section }) => section.section_type === "vocal" && section.lyrics.length > 0);
  const showTranslation = Boolean(translation) && displayMode === "bilingual";

  return <div className={`structured-lyrics structured-lyrics-${tone}`}>
    {translation && <div className="lyrics-display-controls" role="group" aria-label="歌词显示方式">
      <button type="button" className={displayMode === "bilingual" ? "active" : ""} onClick={() => setDisplayMode("bilingual")}>中英对照</button>
      <button type="button" className={displayMode === "source" ? "active" : ""} onClick={() => setDisplayMode("source")}>仅英文</button>
    </div>}
    <div className="structured-lyrics-sections">{sections.map(({ section, sectionIndex }) => <article key={`${section.name}-${sectionIndex}`}>
      <strong>{section.name}</strong>
      <ol>{section.lyrics.map((sourceText, lineIndex) => {
        const translated = translationByPosition.get(`${sectionIndex}:${lineIndex}`);
        const translationMatches = translated?.source_text === sourceText;
        return <li key={`${sectionIndex}-${lineIndex}`}>
          <span className="lyric-source">{sourceText}</span>
          {showTranslation && translationMatches && <span className="lyric-translation">{translated.translated_text}</span>}
        </li>;
      })}</ol>
    </article>)}</div>
  </div>;
}

function TranslationAction({
  runId,
  translating,
  error,
  onTranslate,
  tone,
}: {
  runId: string;
  translating: boolean;
  error: string | null;
  onTranslate: () => void;
  tone: "light" | "dark";
}) {
  return <div className={`translation-action translation-action-${tone}`} data-run-id={runId}>
    <div><strong>需要中文对照？</strong><span>只调用文字服务，失败时最多切换一次备用服务；不生成音乐、不改英文歌词，也不会产生音乐费用。</span></div>
    <button type="button" className="secondary-button" onClick={onTranslate} disabled={translating}>{translating ? <><CircleNotch size={15} className="spin" /> 正在生成中文对照…</> : "生成中文对照"}</button>
    {error && <p role="alert">{error}</p>}
  </div>;
}

function PlanLyricsPanel({
  run,
  translation,
  translating,
  translationError,
  onTranslate,
}: {
  run: DirectionRun;
  translation: LyricTranslationArtifact | null;
  translating: boolean;
  translationError: string | null;
  onTranslate: () => void;
}) {
  const songPlan = run.outputs.song_plan;
  if (!songPlan) return null;
  const hasLyrics = songPlan.sections.some((section) => section.section_type === "vocal" && section.lyrics.length > 0);
  if (!hasLyrics) return null;
  const englishOnly = isEnglishOnlySongPlan(songPlan);
  return <details className="plan-lyrics-panel" open>
    <summary><span><strong>本版完整歌词</strong><small>{englishOnly ? (translation ? "英文原词与中文对照" : "英文演唱歌词") : "实际写入本版方案的歌词"}</small></span><em>{songPlan.lyrics_origin === "user_provided" ? "你的原词" : "该方案歌词"}</em></summary>
    <LyricsDisplay songPlan={songPlan} translation={englishOnly ? translation : null} tone="light" />
    {englishOnly && translation && <p className="translation-boundary">AI 中文对照仅供理解，不会发送给音乐模型；实际演唱内容仍是英文原词。</p>}
    {englishOnly && !translation && run.status === "SUCCEEDED" && <TranslationAction runId={run.id} translating={translating} error={translationError} onTranslate={onTranslate} tone="light" />}
  </details>;
}

function TakeProvenanceSummary({ provenance, take }: { provenance: TakeProvenance; take: GenerationTake }) {
  const planTitle = provenance.run?.outputs.song_plan?.working_title ?? "未命名方案";
  const sourceLabel = provenance.versionLabel
    ? `${provenance.versionLabel} · ${planTitle}`
    : "方案版本未记录";
  return <section className={`take-provenance take-provenance-${provenance.state}`} aria-label="本次音频来源">
    <div className="take-provenance-heading"><span>本次音频来源</span><strong>{provenance.state === "verified" ? "来源已确认" : provenance.state === "manual" ? "人工导入" : "来源待确认"}</strong></div>
    <dl>
      <div><dt>方案</dt><dd>{sourceLabel}</dd></div>
      <div><dt>服务</dt><dd>{provenance.providerLabel}{provenance.modelLabel ? ` · ${provenance.modelLabel}` : ""}</dd></div>
      <div><dt>音频</dt><dd>{audioSpecLabel(take)} · {audioSourceQualityLabel(take)}</dd></div>
    </dl>
    <AudioQcDetails take={take} />
    <small>{provenance.note}</small>
  </section>;
}

function LyricsSheet({
  songPlan,
  runId,
  translation,
  planAvailable,
  provenanceState,
  take,
  onVerify,
  verifying,
  onTranslate,
  translating,
  translationError,
}: {
  songPlan: DirectionRun["outputs"]["song_plan"];
  runId: string | null;
  translation: LyricTranslationArtifact | null;
  planAvailable: boolean;
  provenanceState: TakeProvenanceState;
  take: GenerationTake;
  onVerify: () => void;
  verifying: boolean;
  onTranslate?: () => void;
  translating: boolean;
  translationError: string | null;
}) {
  if (!planAvailable || provenanceState === "incomplete") {
    return <div className="lyrics-sheet-empty lyrics-sheet-unavailable"><strong>暂不显示方案与歌词</strong><span>这首音频的来源记录还不完整，不能安全地把其他版本的内容放在这里。</span></div>;
  }
  if (!songPlan) {
    return <div className="lyrics-sheet-empty"><strong>该方案未保留结构化歌词</strong><span>这不代表没有人声；当前只是不具备可确认展示的歌词记录。</span></div>;
  }
  const sections = songPlan?.sections.filter((section) => section.section_type === "vocal" && section.lyrics.length > 0) ?? [];
  if (sections.length === 0) return <div className="lyrics-sheet-empty"><strong>该方案没有可展示的演唱歌词</strong><span>可能是纯器乐，也可能是这版没有保留歌词；系统不会把别的版本歌词放在这里。</span></div>;
  const englishOnly = isEnglishOnlySongPlan(songPlan);
  const isSuno = take.adapter === "sunoapi_org";
  const fidelity = take.lyrics_fidelity ?? null;
  const fidelityLabel = fidelity?.status === "MATCHED"
    ? "平台时间轴一致"
    : fidelity?.status === "DEVIATED"
      ? "实际演唱有偏离"
      : fidelity?.status === "UNAVAILABLE"
        ? "暂时无法检查"
        : "尚未检查实际演唱";
  const fidelitySummary = fidelity?.status === "MATCHED"
    ? "平台返回的演唱顺序、歌词次数与本次提交歌词一致。"
    : fidelity?.status === "DEVIATED"
      ? "平台时间轴显示了漏唱、重复或顺序变化；音频文件仍完整，但不能称为歌词已遵守。"
      : fidelity?.status === "UNAVAILABLE"
        ? "当前没有足够的平台时间轴证据，不能判断实际唱词是否一致。"
        : "当前只保留了提交歌词，还没有检查成品实际唱了什么。";

  return <details className="lyrics-sheet" open>
    <summary>{isSuno ? "提交给平台的歌词" : "该方案提交的歌词"} <span>{englishOnly && translation ? "英文原词与中文对照" : songPlan.lyrics_origin === "user_provided" ? "你的原词" : "该方案歌词"}</span></summary>
    {isSuno && <section className={`lyrics-fidelity lyrics-fidelity-${fidelity?.status?.toLowerCase() ?? "pending"}`}>
      <div className="lyrics-fidelity-heading"><strong>{fidelityLabel}</strong><button type="button" className="secondary-button" onClick={onVerify} disabled={verifying}>{verifying ? "正在检查…" : fidelity ? "重新检查" : "检查实际演唱"}</button></div>
      <p>{fidelitySummary}</p>
      {fidelity && <div className="lyrics-fidelity-metrics"><span>平台收到的歌词 {fidelity.provider_prompt_matches_request === true ? "一致" : fidelity.provider_prompt_matches_request === false ? "不一致" : "未取得"}</span><span>歌词顺序一致 {Math.round(fidelity.ordered_coverage_ratio * 100)}%</span><span>漏唱 {fidelity.missing_occurrence_count}</span><span>额外重复 {fidelity.extra_occurrence_count}</span><span>乱序 {fidelity.reordered_occurrence_count}</span></div>}
      <small>这里只比较平台时间轴中的文字、顺序和次数；不判断发音、音准、情绪、声线或音乐质量。</small>
      {fidelity && fidelity.actual_segments.length > 0 && <details className="actual-lyrics-evidence"><summary>查看平台时间轴中的实际演唱顺序</summary><ol>{fidelity.actual_segments.map((segment, index) => <li key={`${segment.start_seconds}-${index}`} className={segment.alignment_succeeded ? "" : "alignment-partial"}><time>{formatLyricTimestamp(segment.start_seconds)}</time><span>{segment.text}</span></li>)}</ol></details>}
    </section>}
    <LyricsDisplay songPlan={songPlan} translation={englishOnly ? translation : null} tone="dark" />
    {englishOnly && translation && <p className="translation-boundary">{isSuno ? "中文对照基于提交方案，不代表成品逐字实际唱词；实际演唱以平台时间轴核验为准。" : "AI 中文对照仅供理解，不会发送给音乐模型；实际演唱内容仍是英文原词。"}</p>}
    {englishOnly && !translation && runId && onTranslate && <TranslationAction runId={runId} translating={translating} error={translationError} onTranslate={onTranslate} tone="dark" />}
  </details>;
}

function formatLyricTimestamp(seconds: number) {
  const rounded = Math.max(0, Math.floor(seconds));
  return `${Math.floor(rounded / 60)}:${String(rounded % 60).padStart(2, "0")}`;
}

const releasePlatformLabels: Record<string, string> = {
  douyin_soda: "汽水音乐",
  netease_cloud_music: "网易云音乐",
  qq_music: "QQ 音乐",
  other_distributor: "其他发行商",
};

function audioSpecLabel(take: GenerationTake) {
  const qc = take.audio_qc?.metrics;
  const codec = qc?.codec ?? take.codec ?? take.output_format;
  const sampleRate = qc?.sample_rate_hz ?? take.sample_rate_hz;
  const bitrate = qc?.bitrate_bps ?? take.bitrate_bps;
  const parts = [codec?.toUpperCase() ?? "格式待核对"];
  if (sampleRate) parts.push(`${(sampleRate / 1000).toFixed(1).replace(/\.0$/, "")} kHz`);
  if (qc?.bit_depth) parts.push(`${qc.bit_depth} bit`);
  if (bitrate) parts.push(`${Math.round(bitrate / 1000)} kbps`);
  return parts.join(" · ");
}

function audioSourceQualityLabel(take: GenerationTake) {
  const codec = (take.audio_qc?.metrics.codec ?? take.codec ?? "").toUpperCase();
  if (codec === "MP3") return "有损试听原件";
  if (take.audio_qc?.level === "RELEASE_CANDIDATE") return "发行候选";
  return "技术需注意";
}

function isLosslessAudioCodec(codec: string) {
  const normalized = codec.trim().toUpperCase();
  return normalized === "WAV" || normalized === "FLAC" || normalized.startsWith("PCM_");
}

function audioQcLevelLabel(take: GenerationTake) {
  if (!take.audio_qc || take.audio_qc.level === "FILE_INTACT") return "技术需注意";
  return take.audio_qc.level === "RELEASE_CANDIDATE" ? "发行候选" : "技术需注意";
}

function formatQcMetric(value: number | null | undefined, unit: string, digits = 1) {
  return value == null ? "尚未测得" : `${value.toFixed(digits)} ${unit}`;
}

function AudioQcDetails({ take }: { take: GenerationTake }) {
  const qc = take.audio_qc;
  if (!qc) return <details className="lyrics-sheet audio-qc-details"><summary>音频体检 <span>技术需注意</span></summary><div><p>这首原件尚未完成本地音频体检。可以继续试听，但不能据此判断是否适合发行。</p></div></details>;
  const metrics = qc.metrics;
  return <details className="lyrics-sheet audio-qc-details"><summary>音频体检 <span>{audioQcLevelLabel(take)}</span></summary><div><dl>
    <div><dt>整体响度</dt><dd>{formatQcMetric(metrics.integrated_lufs, "LUFS")}</dd></div>
    <div><dt>真实峰值</dt><dd>{formatQcMetric(metrics.true_peak_dbtp, "dBTP")}</dd></div>
    <div><dt>响度起伏</dt><dd>{formatQcMetric(metrics.loudness_range_lu, "LU")}</dd></div>
    <div><dt>削波样本</dt><dd>{metrics.clipped_sample_count == null ? "尚未测得" : `${metrics.clipped_sample_count} 个`}</dd></div>
  </dl><p>{qc.level === "RELEASE_CANDIDATE" ? "技术指标可进入发行前人工复核；这不等于平台已接收，也不代表音乐审美已通过。" : "请把它当作试听原件；发布前仍需取得无损源或处理体检提示。"}</p></div></details>;
}

function releaseAdvice(take: GenerationTake) {
  const advice: string[] = [];
  const codec = (take.audio_qc?.metrics.codec ?? take.codec ?? "").toUpperCase();
  if (!isLosslessAudioCodec(codec)) advice.push("这是已生成的有损原件；转成 WAV 不会补回细节，也不算提升音质。");
  const sampleRate = take.audio_qc?.metrics.sample_rate_hz ?? take.sample_rate_hz;
  const bitrate = take.audio_qc?.metrics.bitrate_bps ?? take.bitrate_bps;
  if (take.audio_qc?.metrics.true_peak_dbtp != null && take.audio_qc.metrics.true_peak_dbtp > -1) advice.push("真实峰值高于 -1 dBTP，发布前建议留出峰值余量并重新核验。");
  if (sampleRate && sampleRate < 44_100) advice.push("采样率低于 44.1 kHz，建议不要直接当作常规发行母带。");
  if (codec === "MP3" && bitrate && bitrate < 192_000) advice.push("码率低于 192 kbps，建议优先重生成或请工程师评估。");
  if (take.audio_qc?.metrics.clipped_sample_count && take.audio_qc.metrics.clipped_sample_count > 0) advice.push("本地音频体检发现削波样本；发布前需要人工监听，必要时重生成或进行母带处理。");
  return advice.length ? advice : ["已记录实际文件规格。音色、混音审美与平台审核仍需人工监听和发行商确认。"];
}

function ReleasePreparation({ projectId, take, provenance, translation }: { projectId: string; take: GenerationTake; provenance: TakeProvenance; translation: LyricTranslationArtifact | null }) {
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [title, setTitle] = useState("");
  const [rightsHolder, setRightsHolder] = useState("");
  const [composer, setComposer] = useState("");
  const [lyricist, setLyricist] = useState("");
  const [performer, setPerformer] = useState("");
  const [platforms, setPlatforms] = useState<string[]>([]);
  const [commercialRights, setCommercialRights] = useState(false);
  const [sourceRights, setSourceRights] = useState(false);
  const lineageReady = provenance.state !== "incomplete";
  const isGenerated = take.origin === "generated_api";
  const englishOnly = isEnglishOnlySongPlan(provenance.planRun?.outputs.song_plan ?? null);

  function togglePlatform(platform: string) {
    setPlatforms((current) => current.includes(platform) ? current.filter((item) => item !== platform) : [...current, platform]);
  }

  async function downloadPackage() {
    if (!lineageReady || !title.trim() || !rightsHolder.trim() || !composer.trim() || platforms.length === 0 || !commercialRights || !sourceRights) return;
    setBusy(true); setError(null);
    try {
      const response = await fetch(`/api/amd/projects/${projectId}/takes/${take.id}/release-package`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          expected_take_sha256: take.sha256,
          release_title: title.trim(),
          rights_holder: rightsHolder.trim(),
          composer: composer.trim(),
          lyricist: lyricist.trim() || null,
          performer: performer.trim() || null,
          intended_platforms: platforms,
          commercial_rights_attested: true,
          source_rights_attested: true,
        }),
      });
      if (!response.ok) {
        const payload = await response.json().catch(() => null);
        const reason = typeof payload?.detail === "string" ? payload.detail.trim() : "";
        throw new Error(/[\u3400-\u9fff]/.test(reason) && !/\b[A-Z][A-Z0-9_]{5,}\b|Traceback|stack trace|\/api\//.test(reason)
          ? reason
          : "发行包没有生成。请先确认这首音频的来源记录，再重试。");
      }
      const file = await response.blob();
      const url = URL.createObjectURL(file);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = `${title.trim() || "未命名作品"}-发行准备包.zip`;
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 1_000);
      setOpen(false);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "发行包没有生成。请重试。");
    } finally {
      setBusy(false);
    }
  }

  return <section className="release-preparation" aria-label="发行准备">
    <div className="release-copy"><span className="eyebrow">{audioSourceQualityLabel(take)}</span><strong>保留原始音频，整理可查证的创作与生成记录</strong><p>{audioSpecLabel(take)} · {take.duration_seconds ? `${Math.round(take.duration_seconds)} 秒` : "时长待记录"}</p>{releaseAdvice(take).slice(0, 2).map((item) => <small key={item}>{item}</small>)}</div>
    <div className="release-actions"><a className="secondary-button" href={`/api/amd/takes/${take.id}/audio?download=true`}>下载原始音频</a><button type="button" className="primary-button" onClick={() => setOpen(true)} disabled={!lineageReady}>准备发行包</button></div>
    {!lineageReady && <p className="release-blocked">这首音频的生成来源还没有确认，因此不能创建发行材料。</p>}
    {open && <div className="modal-backdrop" role="presentation"><section className="generation-modal release-modal" role="dialog" aria-modal="true" aria-labelledby="release-title"><button className="modal-close" type="button" onClick={() => setOpen(false)} aria-label="关闭"><X size={19} /></button><div className="eyebrow">只下载文件 · 不上传平台</div><h2 id="release-title">生成发行准备包</h2><p>会下载原始音频、真实文件规格、文件校验值、方案、歌词和生成来源记录。它不是版权登记证、平台审核结果或母带处理证明。</p>{englishOnly && <div className={`release-translation-status ${translation ? "included" : "missing"}`}><strong>{translation ? "包含英文歌词中文对照" : "当前不包含中文对照"}</strong><span>{translation ? "包内会加入“英文歌词中文对照（仅供阅读）”，并明确标记它没有提交给音乐模型。" : "如需对照文件，请关闭这里，先在本音频的歌词区生成中文对照。"}</span></div>}<label className="modal-field">发行作品名<input value={title} onChange={(event) => setTitle(event.target.value)} placeholder="例如：双人份" /></label><div className="release-credit-grid"><label className="modal-field">权利主体<input value={rightsHolder} onChange={(event) => setRightsHolder(event.target.value)} placeholder="个人或公司名称" /></label><label className="modal-field">作曲署名<input value={composer} onChange={(event) => setComposer(event.target.value)} placeholder="用于发行资料" /></label><label className="modal-field">作词署名（可选）<input value={lyricist} onChange={(event) => setLyricist(event.target.value)} /></label><label className="modal-field">表演者/演唱者（可选）<input value={performer} onChange={(event) => setPerformer(event.target.value)} /></label></div><fieldset className="release-platform-picker"><legend>计划提交到哪里？</legend>{Object.entries(releasePlatformLabels).map(([key, label]) => <label key={key}><input type="checkbox" checked={platforms.includes(key)} onChange={() => togglePlatform(key)} /> {label}</label>)}</fieldset><label className="rights-check"><input type="checkbox" checked={commercialRights} onChange={(event) => setCommercialRights(event.target.checked)} /> 我确认本次作品和使用的生成服务，在拟发行范围内具备所需的商业使用权；提交当天仍需再次检查服务条款。</label><label className="rights-check"><input type="checkbox" checked={sourceRights} onChange={(event) => setSourceRights(event.target.checked)} /> 我确认上传素材、歌词、参考内容及署名信息具有所需权利或授权。</label>{isGenerated && <small className="release-boundary">包内会记录本次音乐服务、模型与提交时间。它只能证明本地保存的创作与生成过程，不能替代国家版权登记或平台的最终权利判断。</small>}{error && <div className="studio-error" role="alert"><X size={17} /> {error}</div>}<button className="primary-button wide" type="button" disabled={busy || !title.trim() || !rightsHolder.trim() || !composer.trim() || platforms.length === 0 || !commercialRights || !sourceRights} onClick={downloadPackage}>{busy ? "正在检查并打包…" : "下载发行准备包"}</button></section></div>}
  </section>;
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

function directRouteReason(reasons: string[], compatible: boolean) {
  const joined = reasons.join(" ");
  if (!compatible) {
    if (/VOCAL_UNSUPPORTED|instrumental only|不支持人声/i.test(joined)) return "只支持纯音乐，当前方案需要人声";
    if (/DURATION|时长/i.test(joined)) return "不支持当前时长";
    if (/LYRICS|歌词/i.test(joined)) return "不支持当前歌词要求";
    if (/LANGUAGE|语言/i.test(joined)) return "不支持当前演唱语言";
    if (/CREDENTIAL|API.?KEY|未配置/i.test(joined)) return "尚未连接这个模型";
    if (/PROMPT|PROJECTION|BUDGET|STYLE_LIMIT|表达|转换/i.test(joined)) return "系统还不能把这版方案转换给该模型";
  }
  const safeReason = reasons.find((reason) => (
    isSafeDirectReason(reason)
    && !/当前账户已配置|暂无可比试听|试听反馈|真实交付|排除.+路线/.test(reason)
  ));
  if (safeReason) return safeReason;
  if (compatible) return "可生成当前方案";
  return "不支持当前方案";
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
    const reasons = route.route_decision.capability_match.filter((item): item is string => typeof item === "string");
    routeOptions.set(route.adapter, {
      adapter: route.adapter,
      provider: route.provider,
      compatible: true,
      reason: directRouteReason(reasons, true),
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
      reason: directRouteReason(reasons, compatible),
    });
  }
  const options = [...routeOptions.values()];
  const compatibleCount = options.filter((item) => item.compatible).length;
  const providerSelectionPending = choosingProvider && (
    preview.mode !== "selected_providers"
    || requestedAdapters.join("|") !== preview.requested_adapters.join("|")
  );
  const modeLabel = preview.mode === "agent_recommended"
    ? "Agent 选择"
    : preview.mode === "selected_provider" || preview.mode === "selected_providers"
      ? "自己选择"
      : "全部生成";
  function toggleRequestedAdapter(adapter: GenerationAdapterId) {
    setRequestedAdapters((current) => (
      current.includes(adapter)
        ? current.filter((item) => item !== adapter)
        : [...current, adapter]
    ));
  }

  return <div className="modal-backdrop" role="presentation"><section className="generation-modal generation-choice-modal" role="dialog" aria-modal="true" aria-labelledby="generation-title">
    <button className="modal-close" type="button" onClick={onClose} aria-label="关闭"><X size={19} /></button>
    <div className="eyebrow">付费提交前确认</div>
    <h2 id="generation-title">选择这次怎么生成</h2>
    <p>让 Agent 选择一个模型，自己选择 1–5 个模型，或同时生成全部可用模型。</p>

    <div className="generation-modes" role="group" aria-label="生成方式">
      <button type="button" className={preview.mode === "agent_recommended" ? "active" : ""} disabled={busy} onClick={() => { setChoosingProvider(false); void onModeChange("agent_recommended"); }}><strong>Agent 选择</strong><span>根据方案和历史试听选择一个模型</span></button>
      <button type="button" className={preview.mode === "selected_provider" || preview.mode === "selected_providers" || choosingProvider ? "active" : ""} disabled={busy} onClick={() => setChoosingProvider(true)}><strong>自己选择</strong><span>选择 1–5 个可用模型</span></button>
      <button type="button" className={preview.mode === "compare_all_compatible" ? "active" : ""} disabled={busy || compatibleCount < 2} onClick={() => { setChoosingProvider(false); void onModeChange("compare_all_compatible"); }}><strong>全部生成</strong><span>{compatibleCount} 个可用模型同时生成</span></button>
    </div>

    {choosingProvider && <div className="provider-choice-list" aria-label="选择音乐模型">
      {options.map((option) => {
        const adapter = option.adapter as GenerationAdapterId;
        const selected = requestedAdapters.includes(adapter);
        return <label key={option.adapter} className={selected ? "selected" : ""} data-incompatible={!option.compatible}>
          <input type="checkbox" checked={selected} disabled={busy || !option.compatible} onChange={() => toggleRequestedAdapter(adapter)} />
          <span><strong>{providerLabels[option.provider] ?? option.provider}</strong><small>{option.reason}</small></span>
          <em>{option.compatible ? (selected ? "已选择" : "可生成") : "不支持本版"}</em>
        </label>;
      })}
      <div className="provider-choice-actions">
        <span>已选择 {requestedAdapters.length} 个模型</span>
        <button type="button" disabled={busy || requestedAdapters.length === 0} onClick={() => void onModeChange("selected_providers", null, requestedAdapters)}>确认选择</button>
      </div>
    </div>}

    {providerSelectionPending ? <p className="quote-boundary">至少选择一个标为“可生成”的模型，然后点击“确认选择”。</p> : <>
      <div className="batch-summary"><div><span>生成方式</span><strong>{modeLabel}</strong></div><div><span>付费任务</span><strong>{preview.total_generation_requests} 次</strong></div><div><span>预计版本</span><strong>{preview.total_paid_outputs} 个</strong></div><div><span>目标长度</span><strong>约 {Math.max(1, Math.round(project.source.target_duration_seconds / 60))} 分钟</strong></div></div>

      <div className="batch-route-list">{preview.routes.map((route) => <article key={route.adapter}><div><strong>{providerLabels[route.provider] ?? "音乐生成服务"}</strong><span>{route.max_paid_outputs} 个版本</span></div><p>{routeCostLine(route)}</p></article>)}</div>
      {preview.excluded_routes.some((item) => item.projection_status === "INCOMPATIBLE") && <details className="excluded-routes"><summary>未参与的模型</summary>{preview.excluded_routes.filter((item) => item.projection_status === "INCOMPATIBLE").map((item) => <p key={String(item.adapter)}><strong>{providerLabels[String(item.provider)] ?? String(item.provider)}</strong>：不支持当前方案，已跳过。</p>)}</details>}
      <p className="quote-boundary">点击下方按钮会提交真实付费任务。每个任务独立保存；已提交的任务不会重复提交。</p>
      <label className="rights-check"><input type="checkbox" checked={rights} onChange={(event) => onRights(event.target.checked)} /><span>我确认提交的素材拥有创作或使用权，并授权上方 {preview.total_generation_requests} 次生成任务。</span></label>
      <button className="primary-button wide" type="button" disabled={!rights || busy} onClick={() => void onConfirm()}>{busy ? "正在处理这次请求…" : `确认并生成 ${preview.total_paid_outputs} 个版本`}</button>
    </>}
  </section></div>;
}

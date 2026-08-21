"use client";

import Link from "next/link";
import { FormEvent, useEffect, useState } from "react";
import {
  Archive,
  ArrowRight,
  CircleNotch,
  Image as ImageIcon,
  MagicWand,
  MusicNotes,
  Paperclip,
  Plus,
  Waveform,
} from "@phosphor-icons/react";
import { useRouter } from "next/navigation";
import { ApiError, api, explainError } from "@/lib/api";
import { CREATION_MODES, STYLE_CUE_GROUPS } from "@/lib/music";
import type {
  CreationMode,
  AudioSourceRightsBasis,
  CreativeProject,
  CreativeSourceAsset,
  ProjectSource,
  ProjectSummary,
  TrashEntry,
  VocalMode,
  VoiceProfile,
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

type Draft = {
  title: string;
  inspiration: string;
  creation_mode: CreationMode;
  intent: string;
  style_tags: string[];
  target_duration_seconds: number;
  vocals: VocalMode;
  lyrics_language: string;
  vocal_preference: "agent_decides" | "male_lead" | "female_lead" | "duet";
  lyrics_seed: string;
  vocal_direction: string;
  voice_profile_id: string;
};
const blank: Draft = {
  title: "",
  inspiration: "",
  creation_mode: "undecided",
  intent: "自由音乐创作",
  style_tags: [],
  target_duration_seconds: 180,
  vocals: "undecided",
  lyrics_language: "由 Agent 决定",
  vocal_preference: "agent_decides",
  lyrics_seed: "",
  vocal_direction: "",
  voice_profile_id: "",
};

const DEFAULT_AUDIO_AVOID_INTENT = "不复制具体旋律、歌词或歌手身份。";
const AUDIO_FILE_EXTENSIONS = new Set(["mp3", "wav", "m4a", "flac", "ogg"]);

function projectSource(draft: Draft): ProjectSource {
  return {
    ...draft,
    title: draft.title.trim() || "未命名作品",
    lyrics_seed: draft.lyrics_seed.trim() || null,
    vocal_direction: draft.vocal_direction.trim() || null,
    keywords: [],
    reference_notes: null,
    lyrics_fidelity: "preserve_meaning",
    voice_profile_id: draft.voice_profile_id || null,
  };
}

function sourceFingerprint(source: ProjectSource) {
  return JSON.stringify(source);
}

function fileExtension(file: File) {
  return file.name.split(".").at(-1)?.toLowerCase() ?? "";
}

function isAudioFile(file: File) {
  return file.type.startsWith("audio/") || AUDIO_FILE_EXTENSIONS.has(fileExtension(file));
}

function fileUploadKey(file: File) {
  return [isAudioFile(file) ? "audio" : "source", file.name, file.size, file.lastModified, file.type].join("\u0000");
}

function matchesAttachedFile(file: File, asset: CreativeSourceAsset) {
  return (
    asset.active &&
    asset.filename === file.name &&
    asset.size_bytes === file.size &&
    (isAudioFile(file) ? asset.kind === "audio" : asset.kind !== "audio")
  );
}

function friendlyHomeError(caught: unknown) {
  const raw = explainError(caught).trim();
  if (/[\u3400-\u9fff]/.test(raw) && !/\b[A-Z][A-Z0-9_]{5,}\b|Traceback|stack trace|\/api\//.test(raw)) return raw;
  if (/Failed to fetch|NetworkError|network|timeout/i.test(raw)) return "无法连接到服务。已有作品不会丢失，请稍后重试。";
  if (/CREDENTIAL|API.?KEY|unauthorized|forbidden/i.test(raw)) return "创作模型尚未连接。请先到“连接服务”保存有效密钥。";
  if (/PAYLOAD|FILE|UPLOAD|TOO_LARGE/i.test(raw)) return "素材没有上传成功。请检查文件格式和大小后重试。";
  return "操作没有完成。已有作品和素材不会被删除，请重试。";
}

function friendlySourceUploadError(file: File, caught: unknown) {
  const raw = explainError(caught).trim();
  const filename = `“${file.name}”`;
  let reason = "上传没有完成，请检查文件后重试";
  if (/exceeds the 100 MB|too large|request entity too large/i.test(raw)) {
    reason = isAudioFile(file) ? "超过 100 MB 的音频上限" : "超过 15 MB 的素材上限";
  } else if (/exceeds the 15 minute/i.test(raw)) {
    reason = "超过 15 分钟的参考音频上限";
  } else if (/at least 1 second|empty/i.test(raw)) {
    reason = "音频为空或短于 1 秒";
  } else if (/unsupported reference audio|codec is not supported/i.test(raw)) {
    reason = "格式不受支持，请使用 MP3、WAV、M4A、FLAC 或 OGG";
  } else if (/extension does not match|could not be decoded|could not be validated|readable reference audio/i.test(raw)) {
    reason = "扩展名与真实音频不符，或文件无法正常解码";
  } else if (/maximum of 3 reference audio/i.test(raw)) {
    reason = "一个作品最多可放 3 段参考音频";
  } else if (/maximum of 12 creative sources/i.test(raw)) {
    reason = "一个作品最多可放 12 份素材";
  } else if (/Failed to fetch|NetworkError|network|timeout/i.test(raw)) {
    reason = "连接中断，作品和已经上传的素材仍已保存";
  }
  return `${filename}上传失败：${reason}。再次提交只会补传未完成的文件。`;
}

export default function CreativeHome() {
  const router = useRouter();
  const [draft, setDraft] = useState(blank);
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [trash, setTrash] = useState<TrashEntry[]>([]);
  const [files, setFiles] = useState<File[]>([]);
  const [audioRightsBasis, setAudioRightsBasis] = useState<
    AudioSourceRightsBasis | ""
  >("");
  const [audioBorrowIntent, setAudioBorrowIntent] = useState("");
  const [audioAvoidIntent, setAudioAvoidIntent] = useState(
    DEFAULT_AUDIO_AVOID_INTENT,
  );
  const [draftProjectId, setDraftProjectId] = useState<string | null>(null);
  const [savedDraftFingerprint, setSavedDraftFingerprint] = useState<
    string | null
  >(null);
  const [uploadedFileKeys, setUploadedFileKeys] = useState<string[]>([]);
  const [progress, setProgress] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [trashOpen, setTrashOpen] = useState(false);
  const [voiceProfiles, setVoiceProfiles] = useState<VoiceProfile[]>([]);

  async function load() {
    const rows = await api<ProjectSummary[]>("/projects/summaries").catch(
      async () => {
        const projects = await api<CreativeProject[]>("/projects");
        return projects.map((project) => ({
          id: project.id,
          title: project.source.title,
          status: project.status,
          revision: project.revision,
          created_at: project.created_at,
          updated_at: project.updated_at,
          creation_mode: project.source.creation_mode,
          intent: project.source.intent,
          target_duration_seconds: project.source.target_duration_seconds,
          vocals: project.source.vocals,
          run_count: project.runs.length,
          take_count: project.takes.length,
          source_count: project.source_assets.filter((asset) => asset.active)
            .length,
          selected_run_status:
            project.runs.find((run) => run.id === project.selected_run_id)
              ?.status ?? null,
          latest_take_id: project.takes.at(-1)?.id ?? null,
          cover_asset_id:
            project.source_assets.find(
              (asset) => asset.active && asset.kind === "image",
            )?.id ?? null,
          cover_filename:
            project.source_assets.find(
              (asset) => asset.active && asset.kind === "image",
            )?.filename ?? null,
        }));
      },
    );
    const deleted = await api<TrashEntry[]>("/projects/trash").catch(() => []);
    setProjects(rows);
    setTrash(deleted);
    const voices = await api<VoiceProfile[]>("/voice-profiles").catch(() => []);
    setVoiceProfiles(voices.filter((voice) => voice.status === "ACTIVE"));
  }
  useEffect(() => {
    load().catch((caught) => setError(friendlyHomeError(caught)));
  }, []);

  function chooseMode(mode: CreationMode) {
    const definition = CREATION_MODES.find((item) => item.id === mode);
    setDraft((current) => ({
      ...current,
      creation_mode: mode,
      vocals:
        mode === "vocal_song"
          ? "vocal"
          : mode === "instrumental_music"
            ? "instrumental"
            : "undecided",
      vocal_preference:
        mode === "instrumental_music" ? "agent_decides" : current.vocal_preference,
      intent: definition?.defaultIntent ?? current.intent,
    }));
  }
  function chooseLyricsLanguage(language: Draft["lyrics_language"]) {
    setDraft((current) => ({
      ...current,
      lyrics_language: language,
      // Choosing a concrete lyric language is an affirmative request for a
      // sung work.  "Agent decides" restores the open vocal decision without
      // silently changing an explicitly selected instrumental work.
      vocals:
        language === "由 Agent 决定"
          ? current.vocals
          : "vocal",
      creation_mode:
        language === "由 Agent 决定" || current.creation_mode !== "instrumental_music"
          ? current.creation_mode
          : "vocal_song",
    }));
  }
  function chooseVocalPreference(preference: Draft["vocal_preference"]) {
    setDraft((current) => ({
      ...current,
      vocal_preference: preference,
      vocals:
        preference === "agent_decides"
          ? (current.creation_mode === "instrumental_music" ? "instrumental" : "undecided")
          : "vocal",
      creation_mode:
        preference === "agent_decides" || current.creation_mode !== "instrumental_music"
          ? current.creation_mode
          : "vocal_song",
    }));
  }
  function chooseStyleCue(groupId: string, tag: string) {
    const group = STYLE_CUE_GROUPS.find((item) => item.id === groupId);
    const groupTags = new Set<string>(group?.cues.map((cue) => cue.label) ?? []);
    setDraft((current) => ({
      ...current,
      style_tags: current.style_tags.includes(tag)
        ? current.style_tags.filter((item) => item !== tag)
        : [...current.style_tags.filter((item) => !groupTags.has(item)), tag],
    }));
  }

  async function create(event: FormEvent) {
    event.preventDefault();
    setError(null);
    if (
      draft.creation_mode === "vocal_song" &&
      draft.style_tags.includes("纯器乐留白")
    ) {
      return;
    }
    const audioFiles = files.filter(isAudioFile);
    if (files.length > 12) {
      setError("一个作品最多可放 12 份素材，请减少文件后再提交。");
      return;
    }
    if (audioFiles.length > 3) {
      setError("一个作品最多可放 3 段参考音频，请减少音频后再提交。");
      return;
    }
    if (audioFiles.some((file) => file.size > 100 * 1024 * 1024)) {
      const file = audioFiles.find((item) => item.size > 100 * 1024 * 1024)!;
      setError(`“${file.name}”超过 100 MB 的参考音频上限。`);
      return;
    }
    const oversizedSource = files.find(
      (file) => !isAudioFile(file) && file.size > 15 * 1024 * 1024,
    );
    if (oversizedSource) {
      setError(`“${oversizedSource.name}”超过 15 MB 的素材上限。`);
      return;
    }
    const unsupportedAudio = audioFiles.find(
      (file) => !AUDIO_FILE_EXTENSIONS.has(fileExtension(file)),
    );
    if (unsupportedAudio) {
      setError(
        `“${unsupportedAudio.name}”不是支持的参考音频。请使用 MP3、WAV、M4A、FLAC 或 OGG。`,
      );
      return;
    }
    if (audioFiles.length > 0 && !audioRightsBasis) {
      setError("请先选择参考音频的真实权利依据，再创建作品。");
      return;
    }
    if (audioFiles.length > 0 && audioBorrowIntent.trim().length < 3) {
      setError("请写清楚想从参考音频借鉴什么，至少 3 个字。");
      return;
    }

    const source = projectSource(draft);
    const fingerprint = sourceFingerprint(source);
    const completedUploads = new Set(uploadedFileKeys);
    let project: CreativeProject;
    let failedFile: File | null = null;
    setProgress("正在创建作品…");
    try {
      if (draftProjectId) {
        setProgress("正在继续已保存的作品…");
        project = await api<CreativeProject>(`/projects/${draftProjectId}`);
        if (savedDraftFingerprint !== fingerprint) {
          setProgress("正在保存最新创作要求…");
          project = await api<CreativeProject>(`/projects/${draftProjectId}`, {
            method: "PATCH",
            body: JSON.stringify({
              expected_revision: project.revision,
              source,
            }),
          });
          setSavedDraftFingerprint(fingerprint);
        }
        for (const file of files) {
          if (project.source_assets.some((asset) => matchesAttachedFile(file, asset))) {
            completedUploads.add(fileUploadKey(file));
          }
        }
        setUploadedFileKeys(Array.from(completedUploads));
      } else {
        project = await api<CreativeProject>("/projects", {
          method: "POST",
          body: JSON.stringify(source),
        });
        setDraftProjectId(project.id);
        setSavedDraftFingerprint(fingerprint);
      }

      for (const file of files) {
        const uploadKey = fileUploadKey(file);
        if (completedUploads.has(uploadKey)) continue;
        failedFile = file;
        setProgress(`正在上传素材：${file.name}`);
        const body = new FormData();
        body.set("file", file);
        const endpoint = isAudioFile(file)
          ? `/projects/${project.id}/audio-sources`
          : `/projects/${project.id}/sources`;
        if (isAudioFile(file)) {
          body.set("rights_basis", audioRightsBasis as AudioSourceRightsBasis);
          body.set("borrow_intent", audioBorrowIntent.trim());
          const avoidIntent = audioAvoidIntent.trim();
          if (avoidIntent) body.set("avoid_intent", avoidIntent);
        } else {
          body.set(
            "creative_use",
            file.type.startsWith("image/") ? "visual_world" : "spark",
          );
          body.set("fidelity", "open_interpretation");
        }
        try {
          await api<CreativeSourceAsset>(endpoint, {
            method: "POST",
            body,
          });
        } catch (caught) {
          if (
            caught instanceof ApiError &&
            caught.status === 409 &&
            /already attached|duplicate/i.test(explainError(caught))
          ) {
            const latest = await api<CreativeProject>(`/projects/${project.id}`);
            if (latest.source_assets.some((asset) => matchesAttachedFile(file, asset))) {
              completedUploads.add(uploadKey);
              setUploadedFileKeys(Array.from(completedUploads));
              failedFile = null;
              continue;
            }
          }
          throw caught;
        }
        completedUploads.add(uploadKey);
        setUploadedFileKeys(Array.from(completedUploads));
        failedFile = null;
      }
      let prepared = await api<CreativeProject>(`/projects/${project.id}`);
      for (const asset of prepared.source_assets.filter(
        (item) =>
          item.active &&
          item.kind === "image" &&
          item.analysis_status === "NEEDS_MULTIMODAL_ANALYSIS",
      )) {
        setProgress("Agent 正在理解画面…");
        await api<CreativeSourceAsset>(
          `/projects/${project.id}/sources/${asset.id}/analysis`,
          {
            method: "POST",
            body: JSON.stringify({ expected_revision: prepared.revision }),
          },
        );
        prepared = await api<CreativeProject>(`/projects/${project.id}`);
      }
      setProgress("Agent 正在生成方案…");
      const preflight = await api<{
        execution_available: boolean;
        preflight_id: string;
        source_revision: number;
        compiled_at: string;
        work_order_sha256: string;
      }>(`/projects/${project.id}/runs/preflight`, {
        method: "POST",
        body: JSON.stringify({ engine: "creative_agent" }),
      });
      if (!preflight.execution_available)
        throw new Error("Agent 当前未连接，请到连接服务配置后再开始。");
      const run = await api<{ id: string }>(`/projects/${project.id}/runs`, {
        method: "POST",
        body: JSON.stringify({
          engine: "creative_agent",
          preflight: {
            preflight_id: preflight.preflight_id,
            source_revision: preflight.source_revision,
            compiled_at: preflight.compiled_at,
            work_order_sha256: preflight.work_order_sha256,
          },
        }),
      });
      router.push(`/project/${project.id}?run=${run.id}`);
    } catch (caught) {
      setError(
        failedFile
          ? friendlySourceUploadError(failedFile, caught)
          : friendlyHomeError(caught),
      );
      setProgress(null);
    }
  }

  async function restore(id: string) {
    try {
      await api(`/projects/trash/${id}/restore`, { method: "POST" });
      await load();
    } catch (caught) {
      setError(friendlyHomeError(caught));
    }
  }
  async function purge(id: string, title: string) {
    if (
      !window.confirm(
        `永久删除“${title}”及其已登记的本地素材与音频？这一步不能撤销。`,
      )
    )
      return;
    try {
      await api(`/projects/trash/${id}`, { method: "DELETE" });
      await load();
    } catch (caught) {
      setError(friendlyHomeError(caught));
    }
  }
  async function clearTrash() {
    if (
      !trash.length ||
      !window.confirm(
        `永久删除回收站内 ${trash.length} 个作品，以及它们已登记的本地素材与音频？这一步不能撤销。`,
      )
    )
      return;
    try {
      await api("/projects/trash", { method: "DELETE" });
      await load();
      setTrashOpen(false);
    } catch (caught) {
      setError(friendlyHomeError(caught));
    }
  }

  const userProjects = projects.filter(
    (project) => !/(系统|验收|测试|fixture)/i.test(project.title),
  );
  const selectedMode =
    CREATION_MODES.find((mode) => mode.id === draft.creation_mode) ??
    CREATION_MODES[0];
  const selectedStyleCues = STYLE_CUE_GROUPS.flatMap((group) => group.cues).filter(
    (cue) => draft.style_tags.includes(cue.label),
  );
  const unspecifiedListeningChoice = "未额外指定，由 Agent 结合你的描述决定";
  const listeningRows = [
    { key: "rhythm", label: "节奏" },
    { key: "instrumentation", label: "配器" },
    { key: "vocal", label: "唱法" },
    { key: "dynamics", label: "动态" },
    { key: "avoid", label: "避免" },
  ] as const;
  const hasVocalInstrumentalConflict =
    draft.creation_mode === "vocal_song" &&
    draft.style_tags.includes("纯器乐留白");
  const hasAudioFiles = files.some(isAudioFile);
  return (
    <main className="home-shell">
      <aside className="studio-sidebar home-sidebar">
        <div className="studio-brand">
          <MusicNotes size={22} weight="duotone" />
          <span>AI Music Director</span>
        </div>
        <div className="studio-sidebar-heading">
          <span>我的作品库</span>
          <Link href="#new" className="icon-button" aria-label="新建作品">
            <Plus size={18} />
          </Link>
        </div>
        <nav className="studio-library">
          {userProjects.slice(0, 10).map((project) => (
            <Link
              href={`/project/${project.id}`}
              className="studio-library-item"
              key={project.id}
            >
              <span className="library-art">
                <MusicNotes size={18} />
              </span>
              <span>
                <strong>{project.display_title ?? project.title}</strong>
                <small>
                  {project.take_count
                    ? "已有试听"
                    : project.run_count
                      ? "已有方案"
                      : "未开始"}
                </small>
              </span>
              <small>V{project.revision}</small>
            </Link>
          ))}
        </nav>
        <Link href="/brain" className="trash-link">
          <Waveform size={18} /> 声音偏好
        </Link>
        <Link href="/settings#voice-clone" className="trash-link">
          <Waveform size={18} /> 克隆声音
        </Link>
        <button
          className="trash-link"
          type="button"
          onClick={() => setTrashOpen((open) => !open)}
        >
          <Archive size={18} /> 回收站 <span>{trash.length || ""}</span>
        </button>
        {trashOpen && (
          <div className="trash-popover">
            <div className="trash-popover-heading">
              <strong>最近删除</strong>
              {trash.length > 0 && (
                <button type="button" onClick={clearTrash}>
                  清空回收站
                </button>
              )}
            </div>
            {trash.length === 0 ? (
              <p>回收站是空的</p>
            ) : (
              trash.map((item) => (
                <div className="trash-row" key={item.id}>
                  <span>{item.title}</span>
                  <div>
                    <button type="button" onClick={() => restore(item.id)}>
                      恢复
                    </button>
                    <button
                      type="button"
                      onClick={() => purge(item.id, item.title)}
                    >
                      永久删除
                    </button>
                  </div>
                </div>
              ))
            )}
          </div>
        )}
      </aside>
      <section className="home-main">
        <header className="studio-topbar">
          <span className="eyebrow">创作空间</span>
          <Link href="/settings" className="text-action">
            连接服务 <ArrowRight size={17} />
          </Link>
        </header>
        <section className="home-hero">
          <div>
            <div className="eyebrow">把一个感觉，变成一首音乐</div>
            <h1>
              开始一张
              <br />
              <em>新的唱片。</em>
            </h1>
            <p>
              告诉 Agent
              你想表达什么。文字、图片、歌词或声音，都可以成为创作的起点。
            </p>
          </div>
          <div className="hero-mark">
            <MusicNotes size={70} weight="thin" />
          </div>
        </section>
        <form className="creation-desk" id="new" onSubmit={create}>
          <div className="desk-title">
            <span>新建作品</span>
            <span className="desk-step">01 / 灵感</span>
          </div>
          <label className="creation-label">
            作品名称 <span>可以之后再改</span>
            <input
              value={draft.title}
              onChange={(event) =>
                setDraft({ ...draft, title: event.target.value })
              }
              placeholder="给这段音乐一个名字"
            />
          </label>
          <label className="creation-label">
            你想表达什么？
            <textarea
              value={draft.inspiration}
              onChange={(event) =>
                setDraft({ ...draft, inspiration: event.target.value })
              }
              placeholder="例如：一首关于离开后仍然想念的歌，前半段克制，副歌像海浪一样打开…"
              required
            />
          </label>
          <div className="creation-row">
            <label className="creation-label compact">
              音乐类型
              <select
                value={draft.creation_mode}
                onChange={(event) =>
                  chooseMode(event.target.value as CreationMode)
                }
              >
                {CREATION_MODES.map((mode) => (
                  <option key={mode.id} value={mode.id}>
                    {modeLabels[mode.id]}
                  </option>
                ))}
              </select>
              <span className="creation-mode-description" aria-live="polite">
                {selectedMode.description}
              </span>
            </label>
            <label className="creation-label compact">
              目标长度
              <select
                value={draft.target_duration_seconds}
                onChange={(event) =>
                  setDraft({
                    ...draft,
                    target_duration_seconds: Number(event.target.value),
                  })
                }
              >
                <option value={90}>约 1 分钟</option>
                <option value={180}>约 3 分钟</option>
                <option value={300}>约 5 分钟</option>
                <option value={600}>约 10 分钟</option>
              </select>
            </label>
          </div>
          <div className="creation-row creation-choice-row">
            <label className="creation-label compact">
              歌词语言
              <select value={draft.lyrics_language} onChange={(event) => chooseLyricsLanguage(event.target.value as Draft["lyrics_language"])}>
                <option value="由 Agent 决定">由 Agent 决定</option>
                <option value="中文">中文</option>
                <option value="英文">英文演唱（附中文对照）</option>
                <option value="中英文">中英文演唱</option>
              </select>
            </label>
            <label className="creation-label compact">
              人声偏好
              <select value={draft.vocal_preference} onChange={(event) => chooseVocalPreference(event.target.value as Draft["vocal_preference"])}>
                <option value="agent_decides">由 Agent 决定</option>
                <option value="male_lead">男声主唱</option>
                <option value="female_lead">女声主唱</option>
                <option value="duet">男女对唱</option>
              </select>
            </label>
          </div>
          <label className="creation-label compact">
            演唱声音
            <select
              value={draft.voice_profile_id}
              onChange={(event) =>
                setDraft({ ...draft, voice_profile_id: event.target.value })
              }
            >
              <option value="">由 Agent 选择新的声音</option>
              {voiceProfiles.map((voice) => (
                <option key={voice.id} value={voice.id}>
                  我的声音 · {voice.name}（Mureka）
                </option>
              ))}
            </select>
            <span className="creation-mode-description">
              选择已保存的声音后，本次生成会锁定 Mureka；它不会替换已有歌曲的人声。
            </span>
            <Link href="/settings#voice-clone" className="voice-clone-link">还没有声音？去克隆一个</Link>
          </label>
          <p className="creation-choice-boundary">“英文演唱”只把英文歌词交给音乐模型，中文对照之后单独生成、仅供阅读；“中英文演唱”会把两种语言都写进演唱歌词。最终效果仍以试听为准。</p>
          <div className="creation-label">
            <span>
              风格线索{" "}
              <small>
                每一类最多选 1 项。这些选择会具体影响节奏、配器、唱法和动态，不会覆盖你的文字描述。
              </small>
            </span>
            <div className="style-cue-groups">
              {STYLE_CUE_GROUPS.map((group) => (
                <div className="style-cue-group" key={group.label}>
                  <small>{group.label}</small>
                  <div className="tag-picker">
                    {group.cues.map((cue) => (
                      <button
                        type="button"
                        title={cue.hint}
                        aria-pressed={draft.style_tags.includes(cue.label)}
                        className={
                          draft.style_tags.includes(cue.label)
                            ? "tag selected"
                            : "tag"
                        }
                        key={cue.label}
                        onClick={() => chooseStyleCue(group.id, cue.label)}
                      >
                        {cue.label}
                      </button>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          </div>
          {selectedStyleCues.length > 0 && (
            <section className="style-listening-summary" aria-labelledby="style-listening-title">
              <div className="style-listening-heading">
                <h3 id="style-listening-title">你会听到的方向</h3>
                <span>{selectedStyleCues.map((cue) => cue.label).join(" · ")}</span>
              </div>
              <dl>
                {listeningRows.map((row) => {
                  const values = selectedStyleCues
                    .map((cue) => cue.listening[row.key])
                    .filter((value): value is string => Boolean(value));
                  return (
                    <div key={row.key}>
                      <dt>{row.label}</dt>
                      <dd>
                        {values.length
                          ? values.join("；")
                          : unspecifiedListeningChoice}
                      </dd>
                    </div>
                  );
                })}
              </dl>
              <small>
                这些选择会进入创作方案和音乐模型提示。最终效果以试听为准。
              </small>
            </section>
          )}
          {hasVocalInstrumentalConflict && (
            <section className="creation-conflict" role="alert">
              <strong>“人声歌曲”和“纯器乐留白”不能同时提交</strong>
              <p>
                人声歌曲需要主唱；纯器乐留白则要求不用主唱。请选择你真正想要的一种。
              </p>
              <div>
                <button
                  type="button"
                  onClick={() => chooseStyleCue("production_texture", "纯器乐留白")}
                >
                  保留人声歌曲，去掉纯器乐留白
                </button>
                <button
                  type="button"
                  onClick={() => chooseMode("instrumental_music")}
                >
                  改为器乐作品
                </button>
              </div>
            </section>
          )}
          <div className="dropzone">
            <Paperclip size={20} />
            <span>
              <strong>把图片、文档或声音放到这里</strong>
              <small>
                它们会作为创作素材被 Agent 理解，不会改变你的原始文件
              </small>
            </span>
            <label className="upload-button">
              添加素材
              <input
                type="file"
                multiple
                accept="image/*,audio/*,.txt,.md,.pdf,.doc,.docx"
                onChange={(event) => {
                  setFiles(Array.from(event.target.files ?? []));
                  setError(null);
                }}
              />
            </label>
          </div>
          {files.length > 0 && (
            <div className="file-list">
              {files.map((file) => (
                <span key={`${file.name}-${file.size}`}>
                  <Paperclip size={14} /> {file.name}
                </span>
              ))}
            </div>
          )}
          {hasAudioFiles && (
            <section
              className="audio-reference-settings"
              aria-labelledby="audio-reference-settings-title"
            >
              <div className="audio-reference-heading">
                <div>
                  <h3 id="audio-reference-settings-title">参考音频设置</h3>
                  <p>请按真实情况说明这段声音的权利和使用边界。</p>
                </div>
                <span>{files.filter(isAudioFile).length} 段音频</span>
              </div>
              <div className="creation-row">
                <label className="creation-label compact">
                  权利依据 <span>必填</span>
                  <select
                    aria-required="true"
                    value={audioRightsBasis}
                    onChange={(event) => {
                      setAudioRightsBasis(
                        event.target.value as AudioSourceRightsBasis | "",
                      );
                      setError(null);
                    }}
                  >
                    <option value="">请选择真实情况</option>
                    <option value="owned_or_created">由我创作或我拥有</option>
                    <option value="licensed">我已获得许可</option>
                    <option value="public_domain">属于公共领域</option>
                    <option value="authorized_reference_only">
                      仅获授权作创作参考
                    </option>
                  </select>
                </label>
                <label className="creation-label compact">
                  想参考什么？ <span>必填</span>
                  <input
                    aria-required="true"
                    value={audioBorrowIntent}
                    onChange={(event) => {
                      setAudioBorrowIntent(event.target.value);
                      setError(null);
                    }}
                    placeholder="例如：参考鼓点律动、空间感和由弱到强的推进"
                  />
                </label>
              </div>
              <label className="creation-label">
                明确避免 <span>可修改</span>
                <input
                  value={audioAvoidIntent}
                  onChange={(event) => setAudioAvoidIntent(event.target.value)}
                />
              </label>
              <p className="audio-reference-boundary">
                Agent 会记录音频的时长、响度等物理特征，并使用你写明的参考要求；当前不会识别歌曲语义、克隆声音或复制旋律。
              </p>
            </section>
          )}
          {error && (
            <div className="studio-error" role="alert">
              <span>{error}</span>
              {draftProjectId && (
                <Link
                  className="draft-recovery-link"
                  href={`/project/${draftProjectId}`}
                >
                  打开已保存作品 <ArrowRight size={15} />
                </Link>
              )}
            </div>
          )}
          <section className="creation-receipt" aria-label="本次创作设置">
            <div>
              <strong>本次创作设置</strong>
              <span>Agent 会按这些要求创作</span>
            </div>
            <dl>
              <div>
                <dt>音乐类型</dt>
                <dd>{selectedMode.label}</dd>
              </div>
              <div>
                <dt>风格线索</dt>
                <dd>
                  {selectedStyleCues.length
                    ? selectedStyleCues.map((cue) => cue.label).join(" · ")
                    : "未选择，由 Agent 结合描述决定"}
                </dd>
              </div>
              <div>
                <dt>目标长度</dt>
                <dd>约 {Math.round(draft.target_duration_seconds / 60)} 分钟</dd>
              </div>
            </dl>
            <small>这些设置已经进入创作流程。实际节奏、配器和演唱效果以试听为准。</small>
          </section>
          <button
            type="submit"
            className="primary-button create-button"
            disabled={Boolean(progress) || hasVocalInstrumentalConflict}
          >
            {progress ? (
              <>
                <CircleNotch size={18} className="spin" /> {progress}
              </>
            ) : (
              <>
                <MagicWand size={19} /> 生成我的方案 <ArrowRight size={18} />
              </>
            )}
          </button>
        </form>
        <footer className="home-footer">
          <span>每个作品都可以继续修改，不满意就告诉 Agent。</span>
          <span>Agent 只从你保存的试听反馈里学习。</span>
        </footer>
      </section>
    </main>
  );
}

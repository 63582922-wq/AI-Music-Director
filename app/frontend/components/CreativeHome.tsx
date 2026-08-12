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
import { api, explainError } from "@/lib/api";
import { CREATION_MODES, STYLE_CUE_GROUPS } from "@/lib/music";
import type {
  CreationMode,
  CreativeProject,
  CreativeSourceAsset,
  ProjectSummary,
  TrashEntry,
  VocalMode,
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
  lyrics_seed: string;
  vocal_direction: string;
};
const blank: Draft = {
  title: "",
  inspiration: "",
  creation_mode: "undecided",
  intent: "自由音乐创作",
  style_tags: [],
  target_duration_seconds: 180,
  vocals: "undecided",
  lyrics_language: "中文",
  lyrics_seed: "",
  vocal_direction: "",
};

export default function CreativeHome() {
  const router = useRouter();
  const [draft, setDraft] = useState(blank);
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [trash, setTrash] = useState<TrashEntry[]>([]);
  const [files, setFiles] = useState<File[]>([]);
  const [progress, setProgress] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [trashOpen, setTrashOpen] = useState(false);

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
  }
  useEffect(() => {
    load().catch((caught) => setError(explainError(caught)));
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
      intent: definition?.defaultIntent ?? current.intent,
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
    setProgress("正在保存创作…");
    try {
      const project = await api<CreativeProject>("/projects", {
        method: "POST",
        body: JSON.stringify({
          ...draft,
          title: draft.title.trim() || "未命名作品",
          lyrics_seed: draft.lyrics_seed.trim() || null,
          vocal_direction: draft.vocal_direction.trim() || null,
          keywords: [],
          reference_notes: null,
          lyrics_fidelity: "preserve_meaning",
        }),
      });
      for (const file of files) {
        setProgress(`正在加入材料… ${file.name}`);
        const body = new FormData();
        body.set("file", file);
        body.set(
          "creative_use",
          file.type.startsWith("image/") ? "visual_world" : "spark",
        );
        body.set("fidelity", "open_interpretation");
        await api<CreativeSourceAsset>(`/projects/${project.id}/sources`, {
          method: "POST",
          body,
        });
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
      setProgress("Agent 正在开始…");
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
      setError(explainError(caught));
      setProgress(null);
    }
  }

  async function restore(id: string) {
    try {
      await api(`/projects/trash/${id}/restore`, { method: "POST" });
      await load();
    } catch (caught) {
      setError(explainError(caught));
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
      setError(explainError(caught));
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
      setError(explainError(caught));
    }
  }

  const userProjects = projects.filter(
    (project) => !/(系统|验收|测试|fixture)/i.test(project.title),
  );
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
          <div className="creation-label">
            <span>
              风格线索{" "}
              <small>
                每一类最多选 1 项。每一项都会被翻译成可听机制，但不会覆盖你的描述。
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
                onChange={(event) =>
                  setFiles(Array.from(event.target.files ?? []))
                }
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
          {error && (
            <div className="studio-error" role="alert">
              {error}
            </div>
          )}
          <button
            type="submit"
            className="primary-button create-button"
            disabled={Boolean(progress)}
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

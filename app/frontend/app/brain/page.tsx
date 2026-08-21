"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { ArrowLeft, Check, CircleNotch, Eye, Waveform, X } from "@phosphor-icons/react";
import { api, explainError } from "@/lib/api";
import type { PersonalTasteProfile, PersonalTasteSignal } from "@/lib/types";

const confidenceLabel: Record<PersonalTasteSignal["confidence"], string> = {
  LOW: "还在观察",
  MEDIUM: "多次出现",
  USER_CONFIRMED: "你已确认",
};

function friendlyBrainError(caught: unknown) {
  const raw = explainError(caught).trim();
  if (/[\u3400-\u9fff]/.test(raw) && !/\b[A-Z][A-Z0-9_]{5,}\b|Traceback|stack trace|\/api\//.test(raw)) return raw;
  if (/Failed to fetch|NetworkError|network|timeout/i.test(raw)) return "无法读取声音偏好。请检查网络后重试。";
  return "声音偏好没有更新。原来的记录仍然保留，请重试。";
}

export default function PersonalBrainPage() {
  const [profile, setProfile] = useState<PersonalTasteProfile | null>(null);
  const [pending, setPending] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  async function load() {
    setProfile(await api<PersonalTasteProfile>("/brain/profile"));
  }

  useEffect(() => { load().catch((caught) => setError(friendlyBrainError(caught))); }, []);

  async function setSignal(signal: PersonalTasteSignal, enabled: boolean) {
    setPending(signal.id); setError(null); setNotice(null);
    try {
      const updated = await api<PersonalTasteProfile>(`/brain/signals/${signal.id}`, {
        method: "PUT",
        body: JSON.stringify({
          enabled,
          reason: enabled ? "我确认这条认识可以继续用于新作品" : "暂时不把这条认识带入新作品",
        }),
      });
      setProfile(updated);
      setNotice(enabled ? "已带入今后的新方案；当前作品的明确要求仍然优先。" : "已停用；原来的试听评价没有被删除。");
    } catch (caught) {
      setError(friendlyBrainError(caught));
    } finally {
      setPending(null);
    }
  }

  if (!profile && !error) {
    return <main className="brain-shell"><div className="brain-loading"><CircleNotch className="spin" size={22} /> 正在整理你的试听记录…</div></main>;
  }

  return (
    <main className="brain-shell">
      <header className="brain-topbar">
        <Link href="/"><ArrowLeft size={17} /> 返回作品库</Link>
        <span><Waveform size={18} /> 我的声音偏好</span>
      </header>
      <section className="brain-hero">
        <div>
          <span className="eyebrow">从你的真实试听中学习</span>
          <h1>我正在理解，<br /><em>什么更像你。</em></h1>
          <p>这里只使用你主动保存的评分、理由和版本选择。Agent 会参考这些偏好，但你当前写下的要求始终优先。</p>
        </div>
        {profile && <dl className="brain-summary">
          <div><dt>正在使用</dt><dd>{profile.active_signal_count}</dd><small>条可关闭的偏好</small></div>
          <div><dt>证据来自</dt><dd>{profile.eligible_project_count}</dd><small>个真实作品</small></div>
          <div><dt>没有纳入</dt><dd>{profile.excluded_evidence_count}</dd><small>条测试或技术记录</small></div>
        </dl>}
      </section>
      {error && <div className="truth-error">{error}</div>}
      {notice && <div className="brain-notice"><Check size={17} /> {notice}</div>}
      {profile && profile.signals.length === 0 ? (
        <div className="brain-empty">
          <Waveform size={44} weight="thin" />
          <div><h2>还没有足够的试听记录</h2><p>试听作品后写下一句真实感受。一次评价只会成为观察，多个不同作品反复出现时，才会形成暂定偏好。</p></div>
        </div>
      ) : profile && <section className="brain-signals" aria-label="声音偏好">
        <div className="brain-section-heading"><div><span className="eyebrow">Agent 会参考哪些偏好</span><h2>每一条都能查看来源，也能关闭。</h2></div><p><Eye size={17} /> 单个作品只算一次观察；同一偏好出现在多个作品里，才会自动用于新方案。</p></div>
        <div className="brain-signal-list">
          {profile.signals.map((signal, index) => (
            <article className="brain-signal" data-status={signal.status} key={signal.id}>
              <div className="brain-signal-index">{String(index + 1).padStart(2, "0")}</div>
              <div className="brain-signal-main">
                <div className="brain-signal-meta"><span>{confidenceLabel[signal.confidence]}</span><span>{signal.project_count} 个作品 · {signal.evidence_count} 条理由</span></div>
                <h3>{signal.title}</h3>
                <p>{signal.statement}</p>
                <details className="brain-sources"><summary>为什么会有这条认识</summary><div>{signal.sources.map((source) => <blockquote key={source.evidence_id}><span>“{source.reason}”</span><Link href={`/project/${source.project_id}`}>《{source.project_title}》</Link></blockquote>)}</div><small>{signal.boundary}</small></details>
              </div>
              <div className="brain-signal-control">
                {signal.status === "ACTIVE" ? <><span className="signal-state active"><Check size={15} /> 会带入新方案</span><button type="button" disabled={pending === signal.id} onClick={() => void setSignal(signal, false)}>{pending === signal.id ? "正在保存…" : "暂不带入创作"}</button></> : signal.status === "MUTED" ? <><span className="signal-state muted"><X size={15} /> 已由你停用</span><button type="button" disabled={pending === signal.id} onClick={() => void setSignal(signal, true)}>{pending === signal.id ? "正在保存…" : "重新带入创作"}</button></> : <><span className="signal-state observing"><Eye size={15} /> 还只是观察</span><button type="button" disabled={pending === signal.id} onClick={() => void setSignal(signal, true)}>{pending === signal.id ? "正在保存…" : "确认这是我的偏好"}</button></>}
              </div>
            </article>
          ))}
        </div>
      </section>}
      {profile && <footer className="brain-boundary"><strong>使用范围</strong><p>这里只学习你对真实生成歌曲的评分和版本选择。系统测试、文件检查和 Agent 的文字自评不会影响声音偏好。所有偏好都能关闭，你当前写下的要求始终优先。</p></footer>}
    </main>
  );
}

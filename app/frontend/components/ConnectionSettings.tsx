"use client";

import Link from "next/link";
import { FormEvent, useCallback, useEffect, useState } from "react";
import {
  ArrowLeft,
  CheckCircle,
  CircleNotch,
  Key,
  MusicNotes,
  ShieldCheck,
  WarningCircle,
} from "@phosphor-icons/react";
import { api, explainError } from "@/lib/api";
import type { ProviderId, ProviderStatus, ProviderVerification, VoiceProfile } from "@/lib/types";

type MusicProviderId = Exclude<ProviderId, "deepseek" | "minimax_m3">;

const providers: Array<{ id: MusicProviderId; name: string; role: string; key: string }> = [
  { id: "mureka_music", name: "Mureka", role: "中文人声、国风与完整歌曲", key: "Mureka API Key" },
  { id: "sunoapi_org", name: "SunoAPI.org", role: "人声歌曲与纯音乐，一次任务提供多个版本", key: "SunoAPI.org API Key" },
  { id: "minimax_music", name: "MiniMax Music", role: "中文歌曲与快速成曲", key: "Token Plan Key" },
  { id: "eleven_music", name: "Eleven Music", role: "多语言歌曲与质感配乐", key: "ElevenLabs API Key" },
  { id: "stable_audio", name: "Stable Audio", role: "纯器乐、BGM 与声音设计", key: "Stability API Key" },
];

function providerName(id: MusicProviderId) {
  return providers.find((item) => item.id === id)?.name ?? "音乐服务";
}

function friendlyConnectionError(caught: unknown) {
  const raw = explainError(caught).trim();
  if (/invalid balance|invalid.*credit|balance.*invalid/i.test(raw)) {
    return "服务返回的余额无法识别。密钥没有被删除；请稍后重试。";
  }
  if (/unauthorized|forbidden|invalid.*key|CREDENTIAL_INVALID|401|403/i.test(raw)) {
    return "密钥无效或没有权限。请重新复制密钥后再试。";
  }
  if (/Failed to fetch|NetworkError|network|timeout|could not reach/i.test(raw)) {
    return "无法连接到服务。密钥没有被修改，请稍后重试。";
  }
  if (/[\u3400-\u9fff]/.test(raw) && !/\b[A-Z][A-Z0-9_]{5,}\b|Traceback|stack trace|\/api\//.test(raw)) return raw;
  return "连接没有完成。请检查密钥和网络后重试。";
}

export default function ConnectionSettings() {
  const [rows, setRows] = useState<ProviderStatus[]>([]);
  const [keys, setKeys] = useState<Partial<Record<ProviderId, string>>>({});
  const [working, setWorking] = useState<string | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [voiceProfiles, setVoiceProfiles] = useState<VoiceProfile[]>([]);
  const [voiceName, setVoiceName] = useState("");
  const [voiceSample, setVoiceSample] = useState<File | null>(null);
  const [voiceRights, setVoiceRights] = useState(false);
  const [voiceWorking, setVoiceWorking] = useState(false);
  const load = useCallback(async () => setRows(await api<ProviderStatus[]>("/providers")), []);
  const loadVoices = useCallback(async () => {
    setVoiceProfiles(await api<VoiceProfile[]>("/voice-profiles"));
  }, []);

  useEffect(() => {
    load().catch((caught) => setError(friendlyConnectionError(caught)));
    loadVoices().catch(() => undefined);
  }, [load, loadVoices]);

  const row = (id: ProviderId) => rows.find((item) => item.provider === id);
  const cloudManaged = rows.some((item) => item.storage === "render_environment");

  async function save(event: FormEvent, id: ProviderId) {
    event.preventDefault();
    const value = keys[id] ?? "";
    if (!value) return;
    setWorking(id);
    setError(null);
    setMessage(null);
    try {
      await api<ProviderStatus>(`/providers/${id}/credential`, {
        method: "PUT",
        body: JSON.stringify({ api_key: value }),
      });
      setKeys((current) => ({ ...current, [id]: "" }));
      await load();
      setMessage(
        id === "minimax_m3" || id === "deepseek"
          ? "密钥已保存。下一次创作会自动使用主模型或备用模型。"
          : "密钥已保存。生成音乐时可以使用这个模型。",
      );
    } catch (caught) {
      setError(friendlyConnectionError(caught));
    } finally {
      setWorking(null);
    }
  }

  async function verify(id: MusicProviderId) {
    setWorking(`${id}_verify`);
    setError(null);
    setMessage(null);
    try {
      await api<ProviderVerification>(`/providers/${id}/verify`, { method: "POST" });
      await load();
      setMessage(`${providerName(id)} 连接正常。`);
    } catch (caught) {
      await load().catch(() => undefined);
      setError(friendlyConnectionError(caught));
    } finally {
      setWorking(null);
    }
  }

  async function createVoice(event: FormEvent) {
    event.preventDefault();
    if (!voiceSample || !voiceName.trim() || !voiceRights) return;
    setVoiceWorking(true); setError(null); setMessage(null);
    try {
      const body = new FormData();
      body.set("name", voiceName.trim());
      body.set("rights_confirmed", "true");
      body.set("file", voiceSample);
      await api<VoiceProfile>("/voice-profiles/mureka", { method: "POST", body });
      setVoiceName(""); setVoiceSample(null); setVoiceRights(false);
      await loadVoices();
      setMessage("声音已保存。新建歌曲时可以选择它；当前只支持 Mureka。");
    } catch (caught) {
      setError(friendlyConnectionError(caught));
    } finally {
      setVoiceWorking(false);
    }
  }

  async function revokeVoice(id: string) {
    if (!window.confirm("停用这个声音？已有歌曲不会受影响。")) return;
    try {
      await api(`/voice-profiles/${encodeURIComponent(id)}`, { method: "DELETE" });
      await loadVoices();
    } catch (caught) { setError(friendlyConnectionError(caught)); }
  }

  const minimaxM3 = row("minimax_m3");
  const deepseek = row("deepseek");

  return <main className="connections-page">
    <header className="studio-topbar">
      <Link href="/" className="back-link"><ArrowLeft size={17} /> 返回创作</Link>
      <span className="eyebrow">连接服务</span>
    </header>
    <section className="connections-intro">
      <div className="eyebrow">{cloudManaged ? "密钥由云端管理" : "填写 API 密钥"}</div>
      <h1>连接创作模型和<br /><em>音乐生成服务。</em></h1>
      <p>MiniMax-M3 负责主要创作和图片理解，DeepSeek 在主模型不可用时接手。生成音乐时，Agent 会根据作品选择已连接的音乐模型。</p>
    </section>
    {cloudManaged && <div className="studio-notice"><ShieldCheck size={17} /> 密钥保存在部署环境中。这里不能填写密钥，只能检查连接。</div>}

    <section id="voice-clone" className="connections-list voice-profile-panel">
      <div className="connections-heading"><span>克隆我的声音</span><small>上传一段你有权使用的人声样本，创建后可在新歌里选择</small></div>
      <form className="voice-profile-form" onSubmit={createVoice}>
        <input value={voiceName} onChange={(event) => setVoiceName(event.target.value)} placeholder="声音名称，例如：小鹿的主唱" />
        <input type="file" accept="audio/mpeg,audio/mp4,.mp3,.m4a" onChange={(event) => setVoiceSample(event.target.files?.[0] ?? null)} />
        <label><input type="checkbox" checked={voiceRights} onChange={(event) => setVoiceRights(event.target.checked)} /> 我拥有这段录音和声音的使用权</label>
        <button disabled={voiceWorking || !voiceSample || !voiceName.trim() || !voiceRights}>{voiceWorking ? "正在保存…" : "创建我的声音"}</button>
      </form>
      <p className="connection-footnote">Mureka 要求 MP3/M4A、10 MB 内、约 15–30 秒的人声样本。创建会调用 Mureka 接口并可能产生供应商费用。</p>
      {voiceProfiles.length > 0 && <div className="voice-profile-list">{voiceProfiles.map((voice) => <div className="voice-profile-row" key={voice.id}><span><strong>{voice.name}</strong><small>Mureka 声音 · 已保存</small></span><button type="button" onClick={() => revokeVoice(voice.id)}>停用</button></div>)}</div>}
    </section>

    <div className="connections-list">
      <div className="connections-heading"><span>创作模型</span><small>主模型不可用时自动切换到备用模型</small></div>
      <section id="creative-agent-primary" className="agent-connection">
        <div className="connection-icon"><MusicNotes size={22} /></div>
        <div><strong>主模型 · MiniMax-M3</strong><span>{minimaxM3?.model ?? "MiniMax-M3"} · 理解文字与图片，生成创作方案</span></div>
        <div className="connection-state" data-tone={minimaxM3?.configured ? "ready" : "neutral"}><i />{minimaxM3?.configured ? "已配置" : "未配置"}</div>
        {!cloudManaged && <form onSubmit={(event) => save(event, "minimax_m3")}>
          <input type="password" value={keys.minimax_m3 ?? ""} onChange={(event) => setKeys((current) => ({ ...current, minimax_m3: event.target.value }))} placeholder={minimaxM3?.configured ? "替换 MiniMax-M3 密钥" : "粘贴 MiniMax API 密钥"} autoComplete="off" />
          <button disabled={working !== null || (keys.minimax_m3 ?? "").length < 12}>{working === "minimax_m3" ? "保存中…" : "保存"}</button>
        </form>}
      </section>
      <section id="creative-agent-fallback" className="agent-connection">
        <div className="connection-icon"><ShieldCheck size={22} /></div>
        <div><strong>备用模型 · DeepSeek</strong><span>{deepseek?.model ?? "deepseek-v4-flash"} · 主模型不可用时接手当前创作</span></div>
        <div className="connection-state" data-tone={deepseek?.configured ? "ready" : "neutral"}><i />{deepseek?.configured ? "已配置" : "未配置"}</div>
        {!cloudManaged && <form onSubmit={(event) => save(event, "deepseek")}>
          <input type="password" value={keys.deepseek ?? ""} onChange={(event) => setKeys((current) => ({ ...current, deepseek: event.target.value }))} placeholder={deepseek?.configured ? "替换 DeepSeek 密钥" : "粘贴 DeepSeek API 密钥"} autoComplete="off" />
          <button disabled={working !== null || (keys.deepseek ?? "").length < 12}>{working === "deepseek" ? "保存中…" : "保存"}</button>
        </form>}
      </section>
    </div>

    <div className="connections-list">
      <div className="connections-heading"><span>音乐模型</span><small>{cloudManaged ? "密钥由云端管理；可在这里检查连接" : "可以配置多个，生成时由 Agent 或你选择"}</small></div>
      {providers.map((item) => {
        const current = row(item.id);
        const verified = current?.runtime_status === "CREDENTIAL_VERIFIED";
        return <article className="connection-row" key={item.id}>
          <div className="connection-icon"><MusicNotes size={20} /></div>
          <div className="connection-info">
            <strong>{item.name}</strong>
            <span>{item.role}</span>
            {verified && current?.last_verified_at && <small>最近检查 {new Intl.DateTimeFormat("zh-CN", { month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit" }).format(new Date(current.last_verified_at))}</small>}
          </div>
          <div className="connection-status" data-tone={verified ? "ready" : current?.configured ? "neutral" : "attention"}>
            {verified ? <><CheckCircle size={17} /> 连接正常</> : current?.configured ? <><WarningCircle size={17} /> 未检查</> : <><Key size={17} /> 未配置</>}
          </div>
          {cloudManaged ? (
            current?.configured && <button type="button" className="verify-button" disabled={working !== null} onClick={() => verify(item.id)}>{working === `${item.id}_verify` ? <CircleNotch size={15} className="spin" /> : <ShieldCheck size={15} />} 检查连接</button>
          ) : <form onSubmit={(event) => save(event, item.id)} className="connection-form">
            <input type="password" value={keys[item.id] ?? ""} onChange={(event) => setKeys((previous) => ({ ...previous, [item.id]: event.target.value }))} placeholder={current?.configured ? "替换密钥" : item.key} autoComplete="off" />
            <button disabled={working !== null || (keys[item.id] ?? "").length < 12}>{working === item.id ? "保存中" : "保存"}</button>
            {current?.configured && <button type="button" className="verify-button" disabled={working !== null} onClick={() => verify(item.id)}>{working === `${item.id}_verify` ? <CircleNotch size={15} className="spin" /> : <ShieldCheck size={15} />} 检查连接</button>}
          </form>}
        </article>;
      })}
    </div>
    {message && <div className="studio-notice"><CheckCircle size={17} /> {message}</div>}
    {error && <div className="studio-error"><WarningCircle size={17} /> {error}</div>}
    <p className="connections-note">{cloudManaged ? "密钥不会进入浏览器、项目文件或日志。生成音乐前仍会让你确认任务和费用。" : "密钥只保存在这台 Mac 的钥匙串中。生成音乐前仍会让你确认任务和费用。"}</p>
  </main>;
}

# AI Music Director

AI Music Director 是本地优先的个人音乐创作智能体工作站，不是 Suno 插件，也不是专门的短片器乐配乐工具。

当前创作范围包括：

- 人声歌曲：完整歌词、Hook、曲式、人声角色/音域/唱法/和声与制作方向。
- 独立器乐作品。
- 影视与游戏配乐。
- 专注、睡眠、冥想、运动等功能音乐。
- Remix、改编与实验声音作品。
- 开放创作：先探索音乐材料，不预设成品类型。

工作流是“创作意图 → 类型专属 Agent 路由 → 可审阅蓝图 → 人工选择 → 生成交接 → 物理音频 → 试听评价 → 审美证据”。SunoAPI.org（第三方）、Udio、Eleven Music 或本地模型都只能作为可替换 Adapter，不能定义产品。

## 当前能力

- Schema v13 保存创作类型、创意来源、可追溯多模态证据、歌词/人声方案、多个 Direction/Search Run、可审计的 Duration Plan、输入快照、受控 Generation Job、音频 Take、成对试听比较和 Taste Evidence。
- 创作入口和工作区可上传图片、TXT/Markdown/HTML、PDF 与 DOCX。文字与文档在本机提取；图片先验证实体、格式、checksum 和尺寸，开始创作时由 MiniMax-M3 做一次有来源标注的视觉蒸馏，后续阶段复用结果而不重复读取图片。
- MiniMax-M3 视觉结果与原图 checksum、Provider、能力 ID、Adapter 版本、内容 checksum、trace 和分析时间绑定；历史 MiniMax Vision 证据继续可读，不会被伪装成新模型观察。
- 每份素材分别声明“它提供什么”和“如何对待”：可作为灵感、含义、视觉世界、结构、歌词或事实，也可开放演绎、保留核心含义或要求引用准确。素材默认是创作证据，不自动升级为限制条件。
- 每次 Direction Run 与 Creative Search Round 冻结当时启用的素材快照；后续换文件或改说明不会污染历史决策。
- 当前创作采用三个共享阶段：理解与方向、音乐编译、评估与修订；不同作品在阶段内部自主决定歌词、人声、结构与生成投影，不向用户暴露角色关卡。
- 稳定引擎 `creative_agent` 默认由 `MiniMax-M3` 执行文字与图片创作理解；主模型缺少凭据或出现允许备用的明确故障时，同一阶段切到 `deepseek-v4-flash`。每次实际尝试仍记录真实 Provider、模型与用量。
- V4 结构化适配器显式关闭默认思考模式、设置 8192 输出上限，并只对“同名集合被多包一层”做语义不变的确定性展开；原始失败 Run 继续保留，不自动重试。
- Songwriter 会先自主选择诗性、白话、直接、叙事或混合歌词表达策略，再生成歌词；工作区显示选择理由、语言密度与 Hook 策略。
- 工作区显示动态阶段、用时、请求/token、已保存中间成果、分段歌词稿和人声导演批注。
- 生成交接包把风格/编曲 Prompt、完整歌词、人声 Brief 与禁止项分开导出。
- Music Director 会结合项目目标、编曲段落和 Adapter 能力生成 Duration Plan；默认采用完整作品建议，30 秒只作为明确标记的链路验证，也允许在模型边界内自定义。
- 人声生成编译器使用 Arrangement 的真实段落时长，并逐段传递演唱方向；30 秒验证只选择代表性 Verse + Chorus，旧编译器预检不会进入付费执行。
- MiniMax Provider Prompt 使用有语义分区的确定性预算编译：创作方向、Music DNA、声音动态、人声、结构时长与禁用项合计不超过 2000 字符；完整歌词仍以独立字段传输，不用删歌词或启用 Provider 自动改写来规避上限。预检页可展开审计实际 Prompt 与两项字符数。
- Eleven Music Adapter 支持人声歌曲与器乐：先本地编译零费用预检和报价，再对冻结请求单独授权一次。
- 外部执行不自动重试；网络或平台结果不确定时进入 `UNKNOWN_SUBMISSION`，防止重复扣费。
- 平台返回的音频只有取得 `song-id`、下载到本机并通过格式、48 kHz、时长与 checksum 校验后，才建立 `VERIFIED` Take。
- 独立第三方 SunoAPI.org 已接入自动路由；Suno 官方页面及其他未接平台仍可人工导回，物理音频同样记录来源、checksum 与评价证据。

## 真实性边界

- `heuristic` 是可重复规则基线，不是模型，也不证明音乐质量。
- MiniMax-M3 能处理文字和图片，也能组织歌词与音乐方案；官方当前消息输入没有列出音频，因此系统不能据此声称它已经听过歌曲、判断真实混音或理解声线质量。
- 图片观察仍只是与精确源图 checksum 绑定的模型证据，不是真相、用户意图、版权许可或作品质量证明；文档/PDF 继续由本地提取器处理，音频质量继续依赖物理分析和用户试听。
- Eleven Music 官方 API Adapter 已接入，状态分为 `CREDENTIAL_MISSING / CONFIGURED_UNVERIFIED / CREDENTIAL_VERIFIED`；这些状态都不等于歌曲已经生成。
- SunoAPI.org 是独立第三方服务，不是 Suno 官方 API；其只读积分验证、任务提交、双输出轮询下载和原任务恢复状态必须与 Suno 官方身份分开。
- `CREDENTIAL_VERIFIED` 只证明 API Key 可以读取订阅端点，不证明 Music scope、剩余额度、实际账单或输出质量。
- `CONFIGURED_UNVERIFIED` 是进程级健康标签，只表示 SDK 与本机凭据已配置；不能单独证明网络、余额、模型权限或实际输出。项目中的成功 Run、trace 与 usage 才是更强的真实调用证据。
- `vocal_status=undecided` 会一直保留到人工选择，不会被默认改成纯器乐；短歌词种子会原样保留并补写为 `mixed` 草案。
- 任何付费生成都必须经过零费用预检、明确费用上限与第二次授权，再下载和核验物理文件。
- 当前 Critic 只审阅文字方案，不能听音频；当前也不能把已保存的 Taste Evidence 表述为已经回流的 Personal Music Brain。

## 下一产品里程碑

不继续增加表面 Agent 角色。下一阶段固定建设：

1. Audio Evidence Critic：只基于已验证物理音频、时间点、段落和歌词证据定位问题。
2. Visual Evidence Correction：允许用户逐条纠正视觉观察，并让新旧证据版本可比较、可追溯。

这是产品从“可靠生成工作流”走向“比直接使用生成网页更有价值的个人音乐决策系统”的关键门。详细审计见 [Agent存在价值审计与下一阶段计划](09_Development/Agent存在价值审计与下一阶段计划.md)。

## 本地启动

后端：

```bash
.venv/bin/python -m uvicorn app.backend.music_director.main:app --host 127.0.0.1 --port 8020
```

前端（另一个终端）：

```bash
cd app/frontend
npm ci
npm run dev -- --hostname 127.0.0.1 --port 3000
```

打开 `http://127.0.0.1:3000`。设置页可分别保存 MiniMax-M3 主模型、DeepSeek 备用模型和各音乐 Provider 的 API Key；明文只进入 macOS Keychain，不进入仓库、项目文件、日志或响应。只读验证不会生成音乐。

## 验证

```bash
scripts/verify-local.sh
cd app/frontend && npm run build
```

验证脚本默认优先使用本机已部署的 AI Music Director Python 运行时，避免工作区 `.venv` 的 iCloud `dataless` 文件导致卡住。需要指定其他环境时使用 `PYTHON_BIN=/absolute/path/to/python scripts/verify-local.sh`。脚本覆盖版本一致性、Python 合同、14 条规则评测、零请求 heuristic 闭环和前端 TypeScript 检查；这些验证不调用任何付费模型。完整范围和路线见 [PLAN.md](PLAN.md)，当前事实见 [PROJECT_STATUS.md](PROJECT_STATUS.md)，可复现证据见 [VERIFICATION.md](VERIFICATION.md)。

## Render 部署

Render 交付不是把本机目录直接上传。仓库提供 [`render.yaml`](render.yaml)：一个公网 Next.js 工作台和一个仅供工作台访问的 FastAPI 私有服务；项目、素材、音频、恢复记录和维护日志保存在后端的单实例持久磁盘中。

首次部署会创建空的云端工作区，不会传输本机项目、音频或 Keychain。必须在 Render Dashboard 为后端填入需要的 Provider 环境密钥，并为前端设置独立的访问口令 `AMD_DEPLOY_ACCESS_TOKEN`。云端设置页只显示状态/可做只读验证，不能从浏览器改写生产密钥。详细步骤、验收和回滚边界见 [Render 部署实施计划](09_Development/2026-08-12_Render部署实施计划.md)。

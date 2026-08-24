# M1 创作路径 UI 自动化边界

本组测试位于 `m1-ui.spec.ts`，只验证浏览器内的信息架构与响应式合同。

- 所有 `/api/amd/**` 请求都在浏览器层拦截；任何 `POST`、`PUT`、`PATCH`、`DELETE` 都会被拒绝并使断言失败。
- 项目、Run 与 Take 夹具由本地规则引擎在系统临时目录中生成，不读取或写入正式 `8020` 项目仓库，不调用 DeepSeek、Eleven Music、MiniMax 或其他外部接口。
- 覆盖首页唯一主路径、默认折叠、三标签与 URL `step`、已有 Take 的试听优先路径，以及 390×844、320×568 首屏与横向溢出。
- 旧 `workspace.spec.ts` 中会创建项目、Run、Take 或评价的流程默认跳过；只有同时显式设置 `AMD_E2E_ALLOW_MUTATIONS=1` 与 `AMD_E2E_ISOLATED_BACKEND=1` 时才允许运行。
- 本组是 UI 合同测试，不证明真实音乐生成、真实音频质量或正式数据迁移正确；这些证据应由独立的受控全流程验收提供。

# Pi Agent 在 PortraitLab 中的使用

本次实现对照 [earendil-works/pi 的 e9ff3d6](https://github.com/earendil-works/pi/tree/e9ff3d641785c9789712e90a2202f6f571f595eb)，行为测试使用官方 npm 包 1.10.0。这里记录本次改动的来源，不对早期代码做归因。桌面端沿用原生 Rust 和本地图库，移植 Pi 的顺序工具执行及终止处理。只在独立对照测试中运行官方 TypeScript 实现。应用无需安装 Node.js。

| 上游 | 原生实现及约束 |
| --- | --- |
| [agent-loop.ts](https://github.com/earendil-works/pi/blob/e9ff3d641785c9789712e90a2202f6f571f595eb/packages/agent/src/agent-loop.ts) 中的 runLoop、prepareNextTurn、executeToolCallsSequential | [harness.rs](../native/src/harness.rs) 按序执行，下一轮开始前读取用户补充的要求，刷新当前照片上下文。工具权限收窄时重建声明与校验器。编辑共用一份草稿，调用顺序会改变结果。 |
| prepareToolCall 及 [validateToolCall](https://github.com/earendil-works/pi/blob/e9ff3d641785c9789712e90a2202f6f571f595eb/packages/ai/src/utils/validation.ts) | [harness/pi.rs](../native/src/harness/pi.rs) 从实际授权的工具表查找，再用 jsonschema 检查参数。不自动把字符串转为照片 ID。参数校验与执行前的状态、版本、锁定检查相互独立。 |
| failToolCallsFromTruncatedMessage 和 [各协议的结束原因映射](https://github.com/earendil-works/pi/tree/e9ff3d641785c9789712e90a2202f6f571f595eb/packages/ai/src/api) | [llm.rs](../native/src/llm.rs) 分别处理 OpenAI Completions、Responses、Anthropic 和 Google 的结束事件。遇到截断、过滤、缺少明确终止、空回复、工具参数残缺时，阻止该轮执行和自动保存。 |
| Pi 的工具可用性、错误结果和中止信号 | [ui/safety.rs](../native/src/ui/safety.rs) 与后台任务共用权限设置。点评只提供读取工具，预览只改当前草稿。照片处理、人脸分区、目录范围、批次历史及授权均由 PortraitLab 管理。 |

照片处理有额外限制。换片失败后，同批后续写操作被跳过。切换成功后要让模型先看到目标照片。单张草稿的自动保存要求模型收到最近一次预览并正常结束。这里能检查的是消息传递和终止条件，无法证明模型主观上正确判断了照片。已授权的批量同步逐张写入，停止时已经完成的照片可按批撤销。远端工具错误只包含错误码和照片 ID，本机保留详细诊断。用户自己的提示、文件名、末级目录名及会话仍可能包含隐私信息。

## 照片范围和复核

- 对照 Pi 的 `beforeToolCall`，在 [harness.rs](../native/src/harness.rs) 中核对本次授权的照片、来源和版本。工具改动构图或镜头畸变后，[圈选校验](../native/src/harness/local.rs)会拒绝继续沿用此前的消除坐标。
- 对照 `prepareNextTurn` 和顺序工具调用，压缩消息时为最近的整图调整保留图像位置。局部查看不能代替整图。请求实际包含该预览、模型正常返回后，才允许保存对应草稿。模拟服务检查了连续两次查看局部后收到的图像和顺序。
- [会话记录](../native/src/catalog/chat.rs)按协议、端点和模型区分目的地。每次开始远程任务均需确认，历史迁移单独选择。这些权限和照片范围属于应用自身的约束。

## 复现

在空的临时目录复制 [pi-test.mjs](pi-test.mjs)，用支持官方包的 Node.js 运行。无需 API 密钥。

```sh
npm install --ignore-scripts --no-audit --no-fund @earendil-works/pi-agent-core@1.10.0 @earendil-works/pi-ai@1.10.0
node pi-test.mjs
```

四种输入按顺序预期执行调整工具 1、0、0、0 次，分别对应合法调用、截断、缺少必填参数、没有写入工具。原生版本通过本地 HTTP 测试服务覆盖同类情况，另测实际配方、拒绝越权、丢失文件、空输出和中断。对照范围仅限这些行为。

```sh
cd native
cargo test --locked tool_batches_require_scope_permission_completion_and_review
```

Linux 开发机需要图形后端，可添加 `--features eframe/x11`。上游许可见 [THIRD_PARTY_LICENSES.md](../THIRD_PARTY_LICENSES.md)。

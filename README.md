# MathBridge AI — user testing

从 `app.py` 启动：`streamlit run app.py`。

## 代码交接与调用地图

当前交接说明见 [`docs/PROJECT_HANDOVER.md`](docs/PROJECT_HANDOVER.md)。它按功能列出课程、绘图、Hint、词汇、contexture、判题、数据库和部署入口，基于 2026-11-30 的 `b1f0dd7` 核查。

| 目录 | 内容 |
| --- | --- |
| [`ai/hints/`](ai/hints/README.md) | Tutor、Hint、教材提示检索、先修提示适配和模糊提问澄清 |
| [`ai/visuals/`](ai/visuals/README.md) | 课程原图、图像调用、SVG 修复、校验、渲染及配色 |
| [`archive/README.md`](archive/README.md) | 已删除旧实现的恢复入口；归档代码不再保留在当前树中 |
| `ui/` | 学生、教师、家长界面；对话状态和 hint 按钮仍由原界面管理 |
| `ai/` 其余模块 | 共用的课程数据库、诊断、评估、上下文和模型队列 |
| `tests/` | 离线回归测试及原有压力测试入口 |
| `scripts/`、`sql/` | 课程维护、导入、校验与数据库迁移；不属于无用代码 |
| `data/`、`schemas/` | 原有课程素材、提示资料、schema 和本地数据，位置不变 |

本次删除 19 个已退出运行链的旧模块、5 个归档包初始化文件及 2 个历史迁移脚本，共 26 个文件、10,289 行。当前入口可达的 68 个 Python 文件及运行素材保持原字节内容。删除清单、哈希及完整导入关系见 [`cleanup-audit.json`](docs/handover/cleanup-audit.json)。

离线回归清理前后均为 **372 passed、10 failed、64 subtests passed**，失败集合一致；没有把既有失败计为通过。验证说明见交接文档第 10 节和 [`validation.json`](docs/handover/validation.json)。本次未改变提示词、教学流程、绘图逻辑、配色或 LLM 调用。

2026-11-23 的目录搬迁记录 [`docs/code-layout.json`](docs/code-layout.json) 和 [`docs/code-layout-validation.md`](docs/code-layout-validation.md) 保留为历史证据，不代表本次清理后的文件树。

`README_upgrade.md`、`WALKTHROUGH.md` 保留历史说明；当前代码位置以本页为准。

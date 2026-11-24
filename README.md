# MathBridge AI — user testing

从 `app.py` 启动：`streamlit run app.py`。

## 代码入口 / Code map

| 目录 | 内容 |
| --- | --- |
| [`ai/hints/`](ai/hints/README.md) | 当前 Tutor / Hint 调用、教材提示检索、先修提示适配（3 个模块） |
| [`ai/visuals/`](ai/visuals/README.md) | 课程原图、图像调用、SVG 修复、校验、渲染及配色（21 个模块） |
| [`archive/unused/`](archive/README.md) | 当前 `app.py` 无导入路径的旧代码（19 个模块），保留备查 |
| `ui/` | 学生、教师、家长界面；对话状态和 hint 按钮仍由原界面管理 |
| `ai/` 其余模块 | 共用的课程数据库、诊断、评估、上下文和模型队列 |
| `tests/` | 离线回归测试及原有压力测试入口 |
| `scripts/`、`sql/` | 课程维护、导入、校验与数据库迁移；不属于无用代码 |
| `data/`、`schemas/` | 原有课程素材、提示资料、schema 和本地数据，位置不变 |

本轮只整理目录及引用，不修改提示词、教学流程、绘图逻辑、配色或模型调用次数。
Hint 和首轮 SVG 仍可由同一次 Tutor 调用返回，整理目录没有拆成两个模型调用。

完整的新旧路径、归档依据见 [`docs/code-layout.json`](docs/code-layout.json)；
整理验证见 [`docs/code-layout-validation.md`](docs/code-layout-validation.md)。

`README_upgrade.md`、`WALKTHROUGH.md` 保留历史说明；当前代码位置以本页为准。

# 归档代码 / Archived code

这里保留原文件，不删除历史实现，也不通过自动导入把它们重新接入主程序。

## `unused/`：当前主程序未接入的 19 个模块

判断范围是基线 `d08e8c4` 的 `app.py` 导入图，包含函数内导入和条件导入，
并检查仓库引用。它不等于这些代码永远没有用途；仓库外的脚本若使用旧路径，
需要按 [`docs/code-layout.json`](../docs/code-layout.json) 的路径表更新。

| 位置 | 保留内容 |
| --- | --- |
| `hints/hint_agent.py` | 旧独立 Hint Agent；当前 hint 在 `ai/hints/tutor_chain.py` |
| `ai/answer_evaluator.py`、`ai/practice_generator.py` | 未接入当前主程序的旧独立评估 / 练习生成器 |
| `ai/adaptive_*.py`、`ai/prerequisite_mapping_repository.py` | 未接入当前主程序的旧诊断流水线；仍被当前代码使用的 schema 和先修路由保留在 `ai/` |
| `ai/free_mode_course_visual_matcher_v1.py` | 旧课程配图匹配入口；当前共用课程桥接仍在 `ai/free_mode_curriculum_bridge_v1.py` |
| `ai/learning_evidence.py`、`ai/misconception_rule_runtime_v1.py`、`ai/rag.py` | 未接入当前主程序的旧证据、误解及 RAG 实现 |
| `ui/curriculum_check.py` | 未挂接到当前页面路由的旧课程检查页 |
| `approved_visual_runtime.py`、`deterministic_visuals.py`、`visual_planner.py` | 原仓库根目录的三份旧绘图实现；当前使用 `ai/visuals/` 中的版本 |

课程素材、原图、SQL、schema、维护脚本没有因不被 `app.py` 导入而归档。
原来放在 `ai/` 的两份测试已移至 `tests/`；教材下载工具在 `scripts/`。

## `legacy_migration/`：旧迁移脚本

`retire_legacy_curriculum_runtime.sh` 和 `verify_student_runtime_replacement.sh`
属于历史单一路径替换方案，与当前仍保留的绘图分支不一致，原样存档。
它们不属于当前部署步骤。

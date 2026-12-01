# 图像调用、修复与显示

## 从哪里开始看

| 阶段 | 文件 |
| --- | --- |
| 学生端调度、重画和显示 | [`ui/student.py`](../../ui/student.py)，保留界面中的原调用顺序 |
| 同次 Tutor 回复返回 hint + SVG | [`ai/hints/tutor_chain.py`](../hints/tutor_chain.py) |
| 课程原图与变形上下文 | [`course_reference_flow.py`](course_reference_flow.py)、[`student_visual_bridge_v1_1.py`](student_visual_bridge_v1_1.py)、[`approved_visual_runtime_v1_1.py`](approved_visual_runtime_v1_1.py) |
| 图像规划、输出清理及候选验证 | [`visual_planner.py`](visual_planner.py) |
| 现有条件修图及语义复核 | [`tutor_visual_review.py`](tutor_visual_review.py)、[`course_reference_flow.py`](course_reference_flow.py) |
| 原有受约束图像调用 | [`constrained_llm_visual_renderer_v1_1.py`](constrained_llm_visual_renderer_v1_1.py)、[`visual_representation_selector.py`](visual_representation_selector.py) |
| 本地 SVG 几何处理 | [`geometry_handoff.py`](geometry_handoff.py)、[`svg_arithmetic.py`](svg_arithmetic.py)、[`measured_diagrams.py`](measured_diagrams.py)、[`triangle_marks.py`](triangle_marks.py) |
| 分数几何、场景与布局 | [`fraction_geometry.py`](fraction_geometry.py)、[`scene_contract.py`](scene_contract.py)、[`scene_layout.py`](scene_layout.py) |
| 浏览器中的标签排版 | [`ui/assets/svg_label_layout.js`](../../ui/assets/svg_label_layout.js)，由 `ui/student.py::_render_svg` 嵌入 |
| 校验、配色及显示转换 | [`visual_quality_gate_v1_1.py`](visual_quality_gate_v1_1.py)、[`visual_color_palette.py`](visual_color_palette.py)、[`visual_renderer.py`](visual_renderer.py) |
| 数据契约、保护规则及原有渲染分支 | `visual_contract_v1_1.py`、`visual_disclosure_gate_v1.py`、`free_visual_contract_adapter.py`、`visual_renderer_registry_v1_1.py`、`deterministic_visuals.py`、`free_fraction_bar_runtime_v1.py`、`visual_followup_routing.py` |

上述是代码职责索引，各条件分支仍按原条件执行，并非每次都依次调用全部模块。
共用模型队列仍在 `ai/llm_runtime.py`；课程数据库和匹配层仍在 `ai/`。

`visual_representation_policy_v1.json` 随代码一起移入本目录，内容不变；
Tutor 和图像选择器读取同一份文件。原图、教材、SQL、学生数据未移动。

本轮没有添加绘图模板，也没有更改原有模板开关、SVG 算法、颜色或模型调用。
根目录旧版图像代码已在 2026-11-30 清理，恢复记录见 [`archive/README.md`](../../archive/README.md)。
当前所有绘图分支仍保留，完整流程、条件调用和数据库关联见 [`交接文档`](../../docs/PROJECT_HANDOVER.md)。

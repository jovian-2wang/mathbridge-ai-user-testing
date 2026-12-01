# MathBridge 代码交接说明

## 1 范围与交付

本说明面向项目负责人及接手开发者，说明连接 Streamlit 的 `jovian-2wang/mathbridge-ai-user-testing` 仓库中，各功能由哪些代码执行、数据从哪里读取、结果写到哪里，以及本次删除了哪些旧实现。按所提供 Project_Handover 的范围、架构、运行、数据和待办结构组织，内容以当前代码为依据。

核查日期为 2026-11-30，基线为 main 的 `b1f0dd7363e12e5f530ef82f5ec37681f09ec55a`，提交说明为 “Unify follow-up teaching around supported mathematical relationships”。本说明中的路径均相对于该仓库根目录。它不是其他 MathBridge 仓库或旧候选分支的说明。

| 交付项 | 内容与状态 |
| --- | --- |
| 功能调用地图 | 课程、原图和变形、Hint、词汇、澄清、contexture、判题、学生记忆及教师家长页面 |
| 数据库对应表 | Supabase 客户端、表和视图、对象存储、读写责任及本地资料 |
| 实际清理 | 删除 26 个已退出运行链的归档文件，共 10,289 行；Git 历史保留恢复能力 |
| 验证证据 | 68 个入口可达 Python 模块原字节保留；前后离线测试结果一致 |
| 完整清单 | `docs/handover/cleanup-audit.json` 含删除路径、哈希及运行模块导入图；`validation.json` 记录测试结果 |

### 核查边界

本次基于源代码、导入关系、资源路径和离线测试完成整理，没有调用真实模型或修改 Supabase。数据库名称表示代码引用的对象，不表示已逐项验证云端数据、权限和发布状态。GitHub main 的提交也不能单独证明某个 Streamlit 进程已经加载相同代码；部署核验入口见第 8 节。

运行代码仍保持原位置。Hint 集中在 `ai/hints/`，绘图集中在 `ai/visuals/`；课程数据访问和词汇诊断属于共用层，在 `ai/`。本次用调用地图把这些关系整理清楚，避免为目录整齐而再次改变导入路径或绘图流程。

<!-- page -->

## 2 应用入口与课程流程

### 2.1 页面入口

`app.py` 加载配置和环境，记录加载版本，然后由 `ui/login.py::require_login` 及角色路由进入页面。正常学生入口是 `ui/student.py::render`；教师、班级、家长分别进入 `ui/teacher.py`、`ui/class_overview.py`、`ui/parent.py`。`ui/landing.py` 承载概览和学习档案入口。

查询参数 `view=proposal` 或 `view=figure` 以及 `MATHBRIDGE_PROPOSAL_DEFAULT` 会进入 `ui/proposal.py::render_workspace`。该分支引用 `ui/proposal_view/`、`ui/connected_view/` 的 HTML/JS，因此这些前端文件不能按“Python 未导入”删除。

### 2.2 课程从数据库到学生端

| 顺序与入口 | 实际职责和下游 |
| --- | --- |
| 1 `ui/student.py::_render_source_task_picker` | 调用 `get_runtime_source_task_catalog`、`get_runtime_course_types`，构建可选课程和题型 |
| 2 `ai/source_task_repository.py::get_runtime_source_task_graph` | 通过 `_runtime_graph` 读任务及关联词汇、原图、hint、先修知识、误解和证据规则；用 `source_task_id` 关联 |
| 3 `ui/student.py::_activate_source_task` | 把选定题目、任务身份和会话状态设为当前课程锚点；`_task_presentation_visual_plan` 准备课程显示图 |
| 4 `ui/student.py::_run_reply_turn` | 收集本题历史、学生档案、语言、hint 层级及任务上下文，交给统一 Tutor |
| 5 `ai/hints/tutor_chain.py::get_tutor_response_payload_with_context` | 协调已发布任务上下文、教学步骤、词汇检查、回答及同次候选图；不是独立的旧 Hint Agent |
| 6 判定与保存 | `source_task_validator` / `course_action_evidence` / `evidence_contract` 处理证据；repository 写答题事件，student_memory 保存会话 |

`ai/curriculum_repository.py` 提供共享 Supabase 客户端和 TEKS 资料包；`ai/curriculum_grounding.py` 执行微技能绑定的教学工作流，不负责任意生成课程。`ai/practice_template_runtime.py` 读取已发布练习模板、生成实例、判定及记录练习结果。以上是不同职责，不能因都提到 curriculum 就合并或删除。

自由提问通过 `ai/free_mode_curriculum_bridge_v1.py::match_free_mode_problem_to_curriculum` 区分 exact_task、micro_skill 和未匹配。同微技能不等于同原题，不能复用原题答案契约；精确匹配才有机会复用课程原图。

<!-- page -->

## 3 图像调用与显示

### 3.1 课程原图与 LLM 变形

课程图由 `source_task_repository._runtime_graph` 将数据库中的 visual_payload 附加到题目。`visual_contract_v1_1.task_visual_contracts` 读取图像契约，`approved_visual_runtime_v1_1._task_asset` 消费 `asset.inline_svg`。GitHub 中有素材文件，并不自动等于学生端已接通该图；运行时还依赖题目和 visual_id 的关联、发布视图、契约及显示条件。

`course_reference_flow_enabled` 只为任务声明 `visual_flow=course_original_then_llm_variants` 的分支启用原图流程。`course_reference_plan` 首次返回课程原图；后续把固定原图、已展示历史及必要的内嵌栅格参考交给现有 Tutor 变形，再检查候选图。失败时该分支保留原图并附失败说明。并非所有课程任务都无条件走此分支。

### 3.2 代码分工

| 位置 | 调用和职责 |
| --- | --- |
| `ui/student.py` | `_run_reply_turn` 调度首图、重画与分支；`latest_visual_for_problem` 按题目追历史；`_render_svg` 输出最终 iframe |
| `ai/hints/tutor_chain.py` | `_build_messages` → `_call_tutor` → 输出解析；教学文本与 `tutor_visual_output` 可在同次返回 |
| `ai/visuals/course_reference_flow.py` | `course_original_reference` 固定来源；`course_reference_plan` 控制原图与变形 |
| `ai/visuals/student_visual_bridge_v1_1.py` | `build_visual_runtime_state` / `resolve_student_visual` 连接课程契约及自由提问；`reusable_course_visual` 恢复已批准课程图 |
| `ai/visuals/approved_visual_runtime_v1_1.py` | 执行显示条件、来源顺序和契约；`execute_task_asset_only_v1_1` 只尝试课程已有 SVG，不调用模型 |
| `ai/visuals/visual_planner.py` | `validate_visual_candidate` 清理 SVG、应用本地几何、校验；`plan_visual` 是现有独立规划分支 |
| `ai/visuals/tutor_visual_review.py` | 现有候选检查及条件修图；携带原候选和已完成几何，修后再次验证 |

现有 main 仍含条件模型调用：旧候选修图分支、受约束绘图分支，以及 `G6.M1.T2.` 原图变形的语义复核。带 scene_layout 的候选有本地处理分支，不再由该修图函数添加第二个模型写入者。这是本次核查到的既有行为；清理没有新增调用，也没有把整套系统描述为永远只调用一次 LLM。

<!-- page -->

## 4 图像几何 配色与文字排版

| 模块 目录均为 `ai/visuals/` | 职责 |
| --- | --- |
| `geometry_handoff.py`、`svg_arithmetic.py` | 原图坐标/变换交接与共享坐标表达式计算 |
| `triangle_marks.py`、`measured_diagrams.py` | 三角形标记、已知量及测量关系检查和处理 |
| `fraction_geometry.py` | 分数几何的本地处理与检查 |
| `scene_contract.py`、`scene_layout.py` | 场景关系、图形和布局所有权，局部排版的约束与处理 |
| `visual_quality_gate_v1_1.py` | SVG 几何及文字位置等质量检查；通过语法检查不等于数学正确 |
| `visual_disclosure_gate_v1.py` | 检查是否泄露学生应推导的答案关系 |
| `visual_color_palette.py` | 共用绘图配色；本次没有修改 |
| `visual_renderer.py` | `create_visual` 按既有 visual_type 转换/渲染图像；SVG 在学生端另有显示入口 |
| `visual_contract_v1_1.py` | 图像契约标准化、任务绑定及显示条件 |
| `visual_renderer_registry_v1_1.py` | 现有注册渲染器及数据参数入口 |
| `deterministic_visuals.py`、`free_fraction_bar_runtime_v1.py` | 现有本地渲染分支，仍有调用，不能按名称或旧争议删除 |
| `visual_representation_selector.py`、`free_visual_contract_adapter.py` | 表征选择和自由提问契约适配 |
| `constrained_llm_visual_renderer_v1_1.py` | 契约允许时使用的受约束模型绘图路径 |
| `visual_followup_routing.py` | 识别“只换图/重画”这类跟进请求 |

### 4.1 文字压图应从哪一层查

浏览器最终文字排版在 `ui/assets/svg_label_layout.js`，由 `ui/student.py::_svg_label_layout_script` / `_render_svg` 嵌入；场景和几何处理还在上述 Python 模块中。排查时应保留原始候选 SVG、本地处理后 SVG 和浏览器显示结果，分别判断模型坐标、几何变换、真实字形测量与容器裁切。不能只看到最终截图就认定是模型或界面中的某一层。

`visual_representation_policy_v1.json` 是 Tutor 和表征选择器共享的数据文件。它和课程素材、原图约束、浏览器 JS 都在本次保留范围内。此节仅给出当前代码位置；本次清理不是新一轮绘图准确率测试。

<!-- page -->

## 5 Hint 词汇与模糊问题

### 5.1 Hint 调用链

学生端管理 hint 层级和本题历史 → `tutor_chain.get_tutor_response_payload_with_context` → `_source_task_tutor_context` 与教材支持检索 → `_build_messages` → `_call_tutor` → 学生端显示。题目绑定的 hint 来自 source_task_repository 读取的课程任务图；文本提示与候选图的对应关系由同次 Tutor 输出及学生端选择逻辑保留。

`ai/hints/instructional_support_repository.py::hint_support_context` 在 `MATHBRIDGE_INSTRUCTIONAL_SUPPORTS_ENABLED=1` 时读取 `curriculum_runtime_instructional_supports`，按微技能、任务、hint 层级、允许使用方和答案泄漏风险过滤。它不把教师答案资料直接发给学生。

`textbook_hint_references` / `textbook_symbol_notes` 提供教材公式及符号释义。优先读取 Supabase Storage 的 `mathbridge-curriculum/runtime/hint-references/grade-math-v2.json`，不可用时读取 `data/curriculum_runtime/textbook_hint_references.json`。旧 `archive/unused/hints/hint_agent.py` 不在这条链中，已删除。

### 5.2 词汇在哪

| 层次 | 代码和数据 |
| --- | --- |
| 课程词汇关联 | `ai/source_task_repository.py::_runtime_graph` 读取 `curriculum_runtime_source_task_vocabulary` 及可选 vocabulary_support 视图，附加 vocabulary_id、定义、别名、access_checks 和改述题目 |
| 练习词汇 | `ai/practice_template_runtime.py::_approved_vocabulary` 读取 question_template_vocabulary 及其 support 视图 |
| 词汇检查 | `ai/vocabulary_diagnosis.py::choose_vocabulary_probe`、`build_vocabulary_probe_payload`、`evaluate_vocabulary_probe`；本地使用已发布定义及检查规则 |
| 教学接入 | `ai/hints/tutor_chain.py::_workflow_payload`、`_vocabulary_probe_result_payload` 协调词汇检查与教学步骤 |
| 基础资料与导入资料 | `ai/curriculum_repository.py::get_curriculum_bundle` 可读 curriculum_vocabulary；本地映射材料在 `data/10_runtime/approved_data/adaptive_diagnosis/` |

### 5.3 澄清与先修支持

`ai/hints/clarification.py` 保存并验证候选理解、学生选择及已确认题意。`ui/student.py::_pending_clarification` 和 `_run_reply_turn` 将其接入会话；候选理解来自现有 Tutor 输出，澄清模块不是另一个独立模型入口。

先修知识由 `ai/prerequisite_repository.py` 读取发布视图；`prerequisite_routing_runtime_v1_1.py` 决定后续路由，`prerequisite_remediation_runtime_v1_2.py` 检查补救练习，`ai/hints/prerequisite_support_adapter_v1_3.py` 把已发布提示和图像契约转换为学生端使用的支持内容。

<!-- page -->

## 6 Contexture 判题与学习记录

### 6.1 Contexture 的传递

`ui/student.py::_render_contextualization_setup` 收集档案偏好，`memory/student_memory.py::update_context_profile` 保存。每轮通过 `get_context_profile` 和 `ai/contextualization.py::build_contextualization_context` 形成 Tutor 上下文。语言统一由 `normalize_language_preference`、`enforce_response_language` 管理，使用情况由 `summarize_context_used` 展示。

`ai/problem_personalization_adapter.py::personalize_problem_context` 是题目情境改写入口；`ai/problem_relationship.py::classify_problem_relationship` 判断当前消息与本题关系；`ai/grade_scope_guard.py::check_grade_scope` 负责年级范围。它们和学生档案、当前题、历史轮次都有关系，不能与旧孤立生成器混为一谈。

### 6.2 判题与诊断

| 文件 | 职责与下游 |
| --- | --- |
| `ai/source_task_validator.py` | `evaluate_source_task_answer` 使用课程任务验证契约；共用本地验证在 evidence_contract |
| `ai/course_action_evidence.py` | `contract_for` / `prepare_evidence` / `derived_validation` 处理课程动作证据 |
| `ai/evidence_contract.py` | `evaluate_validation_contract` 及自由题答题状态、分步结果和反馈 |
| `ai/curriculum_grounding.py` | 执行发布的教学步骤与状态转移；数据契约决定当前教学阶段 |
| `ai/signals.py`、`ai/diagnostic_agent.py` | 学习信号提取及技能诊断；学生端仍有本地快速信号分支 |
| `ai/adaptive_diagnosis_schema_v1.py` | 当前诊断结果共用 schema，仍被运行链引用 |

### 6.3 记录与其他页面

`ui/student.py::_auto_update_learning_record`、`_save_student_session_state`、`_end_session` 连接 `memory/student_memory.py`，更新档案、掌握情况、信号、会话与周摘要。后端由 `MATHBRIDGE_DATA_BACKEND` 及 Supabase 配置决定，详见第 7 节。

教师页面使用 `ai/insights.py::generate_teacher_insights`；家长摘要使用 `generate_parent_summary`；班级页面使用 `ai/class_insights.py::generate_class_overview_insights`。`ai/grounding_agent.py::generate_grounding_panel` 提供课程依据面板，`ai/staar_question_matcher.py` 提供已发布试题和来源关联。`ui/voice_support.py` 负责朗读控件。这些入口都在当前导入图内，本次保留。

<!-- page -->

## 7 数据库与资源对应关系

### 7.1 直接访问 Supabase 的模块

课程模块通过 `ai/curriculum_repository.py::_client` / `_client_for` 共用客户端。学生记忆使用 `memory/student_memory.py::_supabase_client` 的独立缓存客户端。界面多数通过 repository 间接读写，并不是每个文件都直接连接数据库。

| 模块 | 表 视图或对象存储 |
| --- | --- |
| `ai/curriculum_repository.py` | 读取 curriculum_teks、curriculum_lessons、curriculum_micro_skills、curriculum_prerequisites、curriculum_vocabulary、curriculum_misconceptions；也可读取先修补救所需 runtime 视图 |
| `ai/source_task_repository.py` | 读取 curriculum_runtime_source_tasks 及 source_task_prerequisites、source_task_misconceptions、source_task_vocabulary、source_task_vocabulary_support、source_task_visuals、source_task_visual_capabilities、source_task_hints、source_task_evidence_rules（均带 curriculum_runtime_ 前缀） |
| `ai/source_task_repository.py` 其他用途 | 课程目录、课程类型、统一 task catalog、微技能工作流和先修诊断；读取 student_profiles、student_learning_evidence/events；写 learning_evidence_events。精确字面量及行号见 database-references.json |
| `ai/prerequisite_repository.py` | 读取 curriculum_runtime_prerequisite_routes、curriculum_runtime_prerequisite_diagnostics、curriculum_runtime_prerequisite_remediation_nodes、curriculum_runtime_prerequisite_support_records |
| `ai/practice_template_runtime.py` | 读取 curriculum_runtime_question_templates、curriculum_runtime_question_template_vocabulary 及 vocabulary_support；写 student_question_attempts |
| `ai/hints/instructional_support_repository.py` | 读取 curriculum_runtime_instructional_supports；下载 Storage 中的教材 hint 目录 |
| `ai/staar_question_matcher.py` | 读取 curriculum_teacher_staar_bank、curriculum_sources、curriculum_staar_micro_skill_links、curriculum_staar_items；从 Storage 下载注册 PDF |
| `memory/student_memory.py` | 读写 student_memory；写 student_profiles、student_sessions；管理学生列表、档案、会话、信号和掌握记录 |

图中原题关联缺失时，应从 source_task_id → visual_id → visual_payload → asset.inline_svg → 显示条件逐层核查。运行原图入口直接读取内嵌 SVG；不能假设它会自动搜索 GitHub 中名字相似的图片。

<!-- page -->

## 8 运行 配置与文件资源

### 8.1 运行和版本核验

安装 `requirements.txt` 后运行 `streamlit run app.py`。配置名称见 `.env.example` 和 `.streamlit/secrets.example.toml`，具体凭据不写入本交接文档。`config.py` 定义页面配置、默认模型和颜色；`ai/llm_runtime.py::install_global_llm_queue` 为 ChatOpenAI.invoke 安装进程共享并发队列，默认最大并发为 5，等待上限默认 180 秒，可由配置覆盖。

`MATHBRIDGE_DATA_BACKEND=json` 明确使用本地 JSON；auto 在 Supabase URL 和服务凭据齐全时选择 Supabase。课程内容仍由独立 curriculum repository 读取，切换学生记忆后端并不等于把整套课程数据库改成本地。

`runtime_release.py::log_loaded_release` 在日志中记录已加载模块、磁盘内容哈希及浏览器布局 JS 哈希。核对 Streamlit 部署时，应同时对照 GitHub main 和该日志，不能只根据页面外观判断代码版本。本轮没有修改部署参数、模型配置或数据库结构。

### 8.2 资源位置

| 路径 | 用途与保留原因 |
| --- | --- |
| `data/curriculum_runtime/` | lookup_index、runtime_config、textbook_hint_references、Topic 2 原图不变量等运行资料 |
| `data/curriculum/`、`data/source_docs/` | 课程文本、映射资料及原始教材 PDF；作为课程依据与维护来源保留 |
| `data/memory/` | 本地学生记忆、账号配置和技能资料；属于数据，不按未导入代码删除 |
| `data/10_runtime/approved_data/` | 已批准资料/导入映射材料，保留其来源价值 |
| `schemas/` | 数据契约和校验结构 |
| `sql/`、`supabase_memory_tables.sql` | 发布视图、课程与记忆表迁移；运行时不 import SQL，但部署和更新会使用 |
| `scripts/` | 课程导入、PDF 索引、Topic 2 原图构建、发布预检和 SQL 校验等独立维护入口 |
| `ui/assets/`、`ui/connected_view/`、`ui/proposal_view/` | 标签排版、嵌入式前端、KaTeX 及许可证；由 Python 读取或由浏览器执行 |
| `tests/`、`.github/workflows/` | 离线回归，以及手动触发的 20 用户浏览器压力测试工作流 |

`scripts/test_topic2_assessment_llm.py` 和 `tests/mathbridge_load_test.py` 属于会调用外部服务的测试入口。本次整理使用离线测试，没有执行这些在线测试或创建新账号。

<!-- page -->

## 9 冗余代码清理结果

### 9.1 删除依据

以 `app.py` 为入口解析所有 Python import，包括函数内和条件 import；同时审查动态导入、字符串路径、测试、维护脚本及 Actions。68 个运行模块全部保留。归档区与外部运行/测试/脚本之间没有导入边；两份旧迁移脚本只描述历史替换方案，未被当前部署或维护入口调用。

删除的实现仍在 Git 历史中。未声称“这些文件从未有人运行过”；能确认的是它们已退出本次核查的仓库运行链。仅靠静态可达也不能证明模块内每个函数都会运行，因此本轮没有删除活跃模块中缺乏充分证据的函数。

| 删除位置 | 内容 |
| --- | --- |
| `archive/unused/hints/hint_agent.py` | 旧独立 Hint Agent |
| `archive/unused/ui/curriculum_check.py` | 未挂接当前路由的旧课程检查页 |
| `archive/unused/approved_visual_runtime.py`、`deterministic_visuals.py`、`visual_planner.py` | 根目录旧绘图实现；当前 ai/visuals 版本全部保留 |
| `archive/unused/ai/answer_evaluator.py`、`practice_generator.py`、`rag.py` | 旧独立评估、练习生成及 RAG |
| `archive/unused/ai/free_mode_course_visual_matcher_v1.py`、`learning_evidence.py`、`misconception_rule_runtime_v1.py`、`prerequisite_mapping_repository.py` | 已退出当前链的旧匹配、证据、误解和先修映射实现 |
| `archive/unused/ai/adaptive_*.py` 共 7 个 | 旧 diagnosis_pipeline、diagnosis_update、difficulty_hypothesis、evidence_collection、evidence_diagnostic_tags、prerequisite_mapping_bridge、probe_selection |
| `archive/legacy_migration/` 两份 .sh | retire_legacy_curriculum_runtime、verify_student_runtime_replacement |
| 5 个归档 `__init__.py` | archive、unused 及其 ai/hints/ui 包初始化文件 |

合计删除 19 个实现模块、2 个历史脚本、5 个包初始化文件，共 26 文件、10,289 行。完整精确路径及 SHA-256 在 `docs/handover/cleanup-audit.json`，避免只用通配符记录删除范围。

恢复单个文件时，在新分支使用 `git restore --source=b1f0dd7363e12e5f530ef82f5ec37681f09ec55a -- <精确路径>`。`archive/README.md` 留有可直接执行的示例。

<!-- page -->

## 10 验证结果与交接注意事项

### 10.1 清理前后结果

在同一 Python 3.12 / Streamlit 1.67.0 环境执行 `pytest -q tests --ignore=tests/mathbridge_load_test.py`，关闭外部网络并使用占位模型密钥。清理前后均为 372 项通过、10 项失败、64 个子测试通过，逐项判定一致。失败没有被删除或改成通过，测试代码也没有为清理而修改。

68 个运行 Python 模块、全部原有运行资产和配置、SQL、数据、测试及维护脚本的内容哈希与基线一致。新的文档及审计文件不参与业务执行。详见 `docs/handover/validation.json`。

### 10.2 保留的既有失败

| 测试位置 | 失败项与本次边界 |
| --- | --- |
| `tests/test_course_task_rendering.py` 共 5 项 | 重画隐藏同题历史图、最新图摘要、候选图池、候选输出 alternatives、中文“画别的”识别；基线即失败，不能由清理结果推断已修复 |
| `tests/test_source_task_runtime.py` 共 2 项 | count_model 与其他课程表征渲染返回预期未满足；基线即失败 |
| 同文件共 2 项 | 仍引用不存在的 supabase/ 目录下 SQL 路径：20260814_curriculum_grounding_workflow.sql、20260813_unified_runtime_task_catalog.sql |
| 同文件共 1 项 | 仍断言学生端存在 `_activate_approved_similar_task`；当前实现不满足该旧名称断言 |

精确失败测试 ID、前后结果及基线提交放在 validation.json，便于后续逐项处理。这些失败的业务影响需要单独核查；本次没有扩大范围去重写绘图、提示词或教学逻辑。

### 10.3 接手时如何使用本说明

- 改课程内容或关联图，先查任务 repository、Supabase 发布视图和 visual_payload，再查显示分支。
- 改 Hint 或词汇，先查题目绑定数据、教材支持和教学工作流，再定位 Tutor 文本生成。
- 查文字压图，保留候选、本地处理和浏览器显示三个阶段的证据，对照第 4 节代码位置。
- 继续清理时同时检查 Python 引用、动态路径、HTML/JS 资源、CLI 和工作流；“不由 app.py 导入”不是删除维护脚本的依据。
- 2026-11-23 的 code-layout 文件是历史迁移记录；当前维护入口以本说明、README 和本次审计 JSON 为准。

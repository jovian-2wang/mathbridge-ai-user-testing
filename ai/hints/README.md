# Hint / Tutor 代码

| 文件 | 职责 |
| --- | --- |
| [`tutor_chain.py`](tutor_chain.py) | 当前统一教学回复、hint 层级、提示词、输出解析及同次回复里的 SVG；入口 `get_tutor_response_payload_with_context` |
| [`instructional_support_repository.py`](instructional_support_repository.py) | Supabase 教材提示、公式和符号说明；原有本地资料仍在 `data/curriculum_runtime/` |
| [`prerequisite_support_adapter_v1_3.py`](prerequisite_support_adapter_v1_3.py) | 将数据库的先修 hints / visual contracts 转成现有流程使用的数据 |

`ui/student.py` 继续管理学生点击 hint、对话状态和显示；共用的
`ai/source_task_repository.py`、`ai/prerequisite_repository.py` 继续负责数据库读取。
这些共用模块没有拆分或复制。

旧 `hint_agent.py` 没有接入当前主程序，保存在
[`archive/unused/hints/hint_agent.py`](../../archive/unused/hints/hint_agent.py)。
它不是当前的 hint 生成入口。

绘图处理集中在 [`../visuals/`](../visuals/README.md)。现有同次 Tutor 回复中的
提示与 SVG 仍在一起生成；目录分组不会增加 LLM 调用。

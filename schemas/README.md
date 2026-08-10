# MathBridge Curriculum Data Schemas

These JSON Schema files define the line-level records used by MathBridge JSONL data.

Production curriculum records must satisfy both conditions:

- `teacher_review_status` is `approved`.
- `runtime_enabled` is `true`.

Candidate records remain `pending` with `runtime_enabled` set to `false` until teacher review is complete.

| JSONL dataset | Schema |
| --- | --- |
| `micro_skills.jsonl` | `micro_skill.schema.json` |
| `prerequisite_map.jsonl` | `prerequisite.schema.json` |
| `vocabulary_registry.jsonl` | `vocabulary.schema.json` |
| `visual_registry.jsonl` | `visual.schema.json` |
| `misconception_registry.jsonl` | `misconception.schema.json` |
| `hint_ladders.jsonl` | `hint_ladder.schema.json` |
| Learning evidence events | `evidence_event.schema.json` |


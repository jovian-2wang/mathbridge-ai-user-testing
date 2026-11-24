#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root after copying the package files and before push.
# The optional first argument is the student page actually imported by app.py;
# default: ui/student.py.
student_page="${1:-ui/student.py}"
if [[ ! -f "$student_page" ]]; then
  echo "Student page not found: $student_page" >&2
  exit 1
fi
required=(
  'Student Chat: Approved Class Tasks'
  'Approved Curriculum Task'
  'source_task_count_model'
  '_activate_approved_similar_task'
)
retired=(
  'Ratio Structure'
  'ratio_dots_context_labeled'
  'Deterministic Visual Template'
  'Curriculum Grounding'
  'ai.deterministic_visuals'
  'ai.visual_planner'
)

for phrase in "${required[@]}"; do
  rg --fixed-strings --quiet "$phrase" "$student_page" ai/visual_renderer.py || {
    echo "MISSING REQUIRED SINGLE-SOURCE MARKER: $phrase" >&2
    exit 1
  }
done

for phrase in "${retired[@]}"; do
  if rg --fixed-strings --quiet "$phrase" "$student_page" ai/visual_renderer.py; then
    echo "RETIRED STUDENT RUNTIME MARKER FOUND: $phrase" >&2
    exit 1
  fi
done

echo "Student runtime replacement verified."

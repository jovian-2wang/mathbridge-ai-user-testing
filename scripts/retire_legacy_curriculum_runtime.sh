#!/usr/bin/env bash
set -euo pipefail

# Run from the MathBridge repository root in the same commit as this package.
# These modules are retired because the student runtime now reads only the
# approved Supabase source-task graph. --ignore-unmatch makes the script safe
# for repositories where one or more legacy files were already removed.
git rm --ignore-unmatch \
  ai/answer_evaluator.py \
  ai/deterministic_visuals.py \
  ai/diagnostic_agent.py \
  ai/grounding_agent.py \
  ai/practice_generator.py \
  ai/rag.py \
  ai/visual_planner.py

#!/usr/bin/env bash
set -euo pipefail

# Run from the MathBridge repository root only after the replacement
# ui/student.py and ai/visual_renderer.py are in the same commit. These are the
# two visual engines proven to conflict with the source-task renderer.
#
# Do not delete diagnostic, RAG, or practice modules in this step: current
# teacher/parent pages may still import them and need their own migration.
git rm --ignore-unmatch ai/deterministic_visuals.py ai/visual_planner.py

# Unified STAAR / textbook / original question bank

`curriculum_sources` records a document.  It does **not** mean its questions
are runnable.  Every released-assessment question must first become one row in
`curriculum_source_items`.

1. Extract a numbered source item with `index_released_assessment_pdf.py`, or
   process the registered public STAAR files in bulk with
   `index_registered_staar_sources.py --out data/candidates/staar_g6.json`.
2. Import the resulting candidate JSON with `build_assessment_item_index_sql.py`.
3. In teacher review, complete its existing graph references: lesson,
   micro-skill, canonical vocabulary, confirmation-required misconceptions,
   one approved visual, validator, five hints, and evidence rule.
4. Mark the indexed item `approved`, then run
   `select public.curriculum_promote_indexed_item('<source_item_id>');`.
5. Final teacher release sets the promoted `curriculum_source_tasks` row and
   its required linked records to `approved` + `runtime_enabled=true`.

The student runtime does not need a special STAAR branch.  It already reads
`curriculum_runtime_source_tasks`; therefore Similar selects the next released
textbook, STAAR, or original item in the same micro-skill once it passes the
same approval gate.

The indexer extracts source text and page locations only.  It never lets an
LLM invent a task, map a term, choose a visual, or release an item.  An LLM may
propose mappings for staff review, but only the reviewed database links become
curriculum facts at runtime.

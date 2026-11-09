-- Teacher-only page locators. Preserve all existing approval flags and metadata.
-- An item must already be approved, and the locator must belong to the exact
-- audited released-test file. Reapplying the migration is idempotent.
WITH locators(item_id, source_id, sha, pdf_page, top_pt, bottom_pt) AS (VALUES
  ('STAAR.2019.G6.Q13', 'G6_R107', '82a7fa780284a13a261d94f30d6366c37057ca057f4e0b4d1d1ea190cca6d928', 14, 26, 250),
  ('STAAR.2019.G6.Q34', 'G6_R107', '82a7fa780284a13a261d94f30d6366c37057ca057f4e0b4d1d1ea190cca6d928', 26, 427, 704),
  ('STAAR.2021.G6.Q15', 'G6_R103', '08bfdff7d54adc8e0cdd4908121d801923b32bba06b3e01981ae815c5e48a6a2', 16, 26, 464),
  ('STAAR.2021.G6.Q20', 'G6_R103', '08bfdff7d54adc8e0cdd4908121d801923b32bba06b3e01981ae815c5e48a6a2', 20, 26, 238),
  ('STAAR.2021.G6.Q28', 'G6_R103', '08bfdff7d54adc8e0cdd4908121d801923b32bba06b3e01981ae815c5e48a6a2', 23, 26, 543),
  ('STAAR.2021.G6.Q31', 'G6_R103', '08bfdff7d54adc8e0cdd4908121d801923b32bba06b3e01981ae815c5e48a6a2', 24, 409, 704),
  ('STAAR.2021.G6.Q38', 'G6_R103', '08bfdff7d54adc8e0cdd4908121d801923b32bba06b3e01981ae815c5e48a6a2', 27, 234, 704),
  ('STAAR.2022.G6.Q08', 'G6_R099', 'e3afb0ebcc849f92fda94b4077971a0518c4a840c2d6b0d1f20283b8f89c6688', 11, 298, 704),
  ('STAAR.2022.G6.Q18', 'G6_R099', 'e3afb0ebcc849f92fda94b4077971a0518c4a840c2d6b0d1f20283b8f89c6688', 20, 47, 338),
  ('STAAR.2022.G6.Q19', 'G6_R099', 'e3afb0ebcc849f92fda94b4077971a0518c4a840c2d6b0d1f20283b8f89c6688', 20, 342, 704),
  ('STAAR.2022.G6.Q22', 'G6_R099', 'e3afb0ebcc849f92fda94b4077971a0518c4a840c2d6b0d1f20283b8f89c6688', 22, 53, 281),
  ('STAAR.2022.G6.Q30', 'G6_R099', 'e3afb0ebcc849f92fda94b4077971a0518c4a840c2d6b0d1f20283b8f89c6688', 26, 260, 704)
)
UPDATE public.curriculum_staar_items AS i
SET payload = coalesce(i.payload, '{}'::jsonb) || jsonb_build_object(
  'teacher_original', jsonb_build_object('source_id', l.source_id, 'sha256', l.sha,
  'page', l.pdf_page, 'top_pt', l.top_pt, 'bottom_pt', l.bottom_pt))
FROM locators AS l JOIN public.curriculum_sources AS s ON s.source_id=l.source_id
WHERE i.staar_item_id=l.item_id AND i.teacher_review_status='approved' AND i.runtime_enabled
  AND s.payload->>'assessment_reference_type'='released_test' AND s.payload->>'sha256'=l.sha
RETURNING i.staar_item_id;

-- Attach read-only full papers to the existing verified exam indexes after Storage upload.
-- One numbered question per page, including original options and diagrams.
BEGIN;
DO $$
DECLARE
    f record;
    matched int;
BEGIN
  FOR f IN SELECT * FROM (VALUES
(2023,'STAAR-G6-2023-teacher-copy.pdf','0be34e7f842567f730ba8f730deb42d575777e9b9df1158429008565b84e7643',36,'https://txpt.cambiumtds.com/student/?testId=TXPT-GEN-PRAC-UD-MA-2023-6&skipIntoTest=true&grade=6'),
(2024,'STAAR-G6-2024-teacher-copy.pdf','96669c0fb5904067b2bc1a0faf3b45d2baa00d500f08bc7d16f3cb096fa339ed',36,'https://txpt.cambiumtds.com/student/?testId=TXPT-GEN-PRAC-UD-MA-2024-6&skipIntoTest=true&grade=6'),
(2025,'STAAR-G6-2025-teacher-copy.pdf','1e1c5b15ed745a16018470b7552e1ff0622c17e5a1be5c6f25c92c9953c3ac66',36,'https://txpt.cambiumtds.com/student/?testId=TXPT-GEN-PRAC-UD-MA-2025-6&skipIntoTest=true&grade=6'),
(2026,'STAAR-G6-2026-teacher-copy.pdf','b6ac2e53db7491706ed4c1b8b924025731404ce5e502f2780d45ef5bf4774662',36,'https://txpt.cambiumtds.com/student/?testId=TXPT-GEN-PRAC-UD-MA-2026-6&grade=6')
  ) AS forms(year, filename, pdf_sha, pages, url) LOOP
    UPDATE public.curriculum_sources s
    SET payload = s.payload || jsonb_build_object('teacher_readonly_form', jsonb_build_object(
      'assessment_year',f.year, 'storage_bucket',s.payload->>'storage_bucket', 'storage_path',f.filename,
      'sha256',f.pdf_sha, 'page_count',f.pages, 'official_form_url',f.url,
      'question_top_pt',82,'question_bottom_pt',758))
    WHERE s.payload->>'provider'='TEA STAAR'
      AND EXISTS (SELECT FROM storage.objects o JOIN storage.buckets b ON b.id=o.bucket_id
        WHERE b.public = false AND o.bucket_id=s.payload->>'storage_bucket' AND o.name=f.filename)
      AND (SELECT count(*) FROM public.curriculum_teacher_staar_bank i
        WHERE i.source_id=s.source_id AND i.sha256=s.payload->>'sha256' AND i.form_kind='online'
          AND i.assessment_year=f.year AND i.official_form_url=f.url
          AND i.item_number BETWEEN 1 AND f.pages)=f.pages;
    GET DIAGNOSTICS matched = ROW_COUNT;
    IF matched <> 1 THEN RAISE EXCEPTION 'Expected one complete indexed release and a private PDF for %', f.year; END IF;
  END LOOP;
END $$;
COMMIT;
SELECT payload->'teacher_readonly_form'->>'assessment_year' AS year,
       payload->'teacher_readonly_form'->>'page_count' AS pages
FROM public.curriculum_sources WHERE payload ? 'teacher_readonly_form' ORDER BY year;

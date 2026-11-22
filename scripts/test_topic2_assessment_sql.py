"""Exercise the release transaction against an isolated PostgreSQL fixture."""
import ast,hashlib,json,re,sys,uuid
from pathlib import Path
import psycopg
from psycopg import sql
ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT.parent/'mathbridge-ai-upstream-20261121'
template='mathbridge_topic2_20261121_'+hashlib.sha256((OLD/'data/topic2/module1_topic2.json').read_bytes()).hexdigest()[:8]
database='mathbridge_t2_assessment_'+uuid.uuid4().hex[:8]
kw=dict(host='127.0.0.1',port=15439,user='mathbridge_trial',autocommit=True,connect_timeout=3)
source=(ROOT/'deliverables/topic2_assessment/Topic2_评分审核与正式发布.sql').read_text(encoding='utf8')
with psycopg.connect(dbname='postgres',**kw) as db:
    if not db.execute("SELECT 1 FROM pg_roles WHERE rolname='service_role'").fetchone():db.execute('CREATE ROLE service_role')
    db.execute(sql.SQL('CREATE DATABASE {} TEMPLATE {}').format(sql.Identifier(database),sql.Identifier(template)))
with psycopg.connect(dbname=database,**kw) as db:
    assert db.execute('SELECT current_database(),host(inet_server_addr())').fetchone()==(database,'127.0.0.1')
    # The old import fixture intentionally used a minimal skills registry.
    # Add the production governance columns before using production view DDL.
    db.execute("ALTER TABLE curriculum_micro_skills ADD COLUMN IF NOT EXISTS teacher_review_status text NOT NULL DEFAULT 'pending', ADD COLUMN IF NOT EXISTS runtime_enabled boolean NOT NULL DEFAULT false")
    db.execute('CREATE TABLE IF NOT EXISTS learning_evidence_events(event_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),correctness boolean NOT NULL)')
    strings=[n.value for n in ast.walk(ast.parse((ROOT/'scripts/build_g6m2_source_task_migration.py').read_text(encoding='utf8'))) if isinstance(n,ast.Constant) and isinstance(n.value,str)]
    text='\n'.join(strings)
    # Use the original migration definitions, not relaxed test-only gates.
    for name in ['curriculum_runtime_source_tasks','curriculum_runtime_source_task_hints','curriculum_runtime_source_task_visuals','curriculum_runtime_source_task_vocabulary','curriculum_runtime_source_task_evidence_rules']:
        match=re.search(r'create or replace view public\.'+name+r' as\n.*?;',text,re.S)
        assert match,name
        db.execute(match[0],prepare=False)
    assert db.execute("SELECT count(*) FROM curriculum_source_task_evidence_rules WHERE source_task_id LIKE 'G6.M1.T2.%'").fetchone()[0]==0
    try:db.execute(source.replace('COMMIT;\nSELECT','SELECT 1/0;\nCOMMIT;\nSELECT'),prepare=False)
    except psycopg.errors.DivisionByZero:db.execute('ROLLBACK')
    else:raise AssertionError('Failure injection did not run')
    assert db.execute("SELECT count(*) FROM curriculum_runtime_source_tasks WHERE source_task_id LIKE 'G6.M1.T2.%'").fetchone()[0]==0
    assert db.execute("SELECT count(*) FROM curriculum_source_task_evidence_rules WHERE source_task_id LIKE 'G6.M1.T2.%'").fetchone()[0]==0
    for _ in range(2):
        cursor=db.execute(source,prepare=False)
        while cursor.nextset():pass
        assert cursor.fetchone()[0]==22
    assert db.execute("SELECT count(*) FROM curriculum_source_task_evidence_rules WHERE source_task_id LIKE 'G6.M1.T2.%'").fetchone()[0]==22
    assert db.execute("SELECT is_nullable FROM information_schema.columns WHERE table_name='learning_evidence_events' AND column_name='correctness'").fetchone()[0]=='YES'
    assert db.execute("SELECT data_type FROM information_schema.columns WHERE table_name='learning_evidence_events' AND column_name='gap_summary'").fetchone()[0]=='jsonb'
    db.execute("UPDATE curriculum_source_tasks SET task_spec=task_spec||'{\"edited_after_review\":true}'::jsonb WHERE source_task_id='G6.M1.T2.TASK.L1.GS'")
    try:db.execute(source,prepare=False)
    except psycopg.errors.RaiseException:db.execute('ROLLBACK')
    else:raise AssertionError('A changed task should block release')
    assert db.execute("SELECT task_spec->>'edited_after_review' FROM curriculum_source_tasks WHERE source_task_id='G6.M1.T2.TASK.L1.GS'").fetchone()[0]=='true'
report={'reviewed_tasks_released':22,'evidence_rules':22,'repeated_release_idempotent':True,
        'failure_rolls_back_all_changes':True,'changed_content_preserved':True,
        'live_supabase_modified':False}
(ROOT/'deliverables/topic2_assessment/sql_verification.json').write_text(json.dumps(report,indent=2),encoding='utf8')
print(json.dumps(report))

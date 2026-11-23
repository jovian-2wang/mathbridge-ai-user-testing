"""Build the metadata-only SQL for the reviewed Topic 2 reference invariants."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SUPPLEMENTAL={'L1.GS','L1.A1_1','L1.TTT','L1.ASSIGNMENT','L1.A1_3',
              'L2.GS','L2.ASSIGNMENT','L3.ASSIGNMENT'}


def rows():
    data=json.loads((ROOT/'data/curriculum_runtime/topic2_reference_invariants.json').read_text(encoding='utf8'))
    assert len(data)==22
    return [('G6.M1.T2.VISUAL.'+('COURSE.' if stem in SUPPLEMENTAL else '')+stem, constraints)
            for stem,constraints in data.items()]


if __name__=='__main__':
    sql=['-- Reviewed source facts only. No question, scoring, answer or Topic 1 changes.', 'BEGIN;']
    for vid, constraints in rows():
        sql.append("UPDATE public.curriculum_visuals SET payload=jsonb_set(payload, "
                   "'{visual_contract,metadata,reference_constraints}', $mb_constraints$"+
                   json.dumps(constraints,ensure_ascii=False)+"$mb_constraints$::jsonb, true), "
                   "updated_at=now() WHERE visual_id='"+vid+"';")
    sql.append('COMMIT;')
    (ROOT/'sql/20261122_topic2_reference_invariants.sql').write_text('\n'.join(sql),encoding='utf8')
    print('Built reference constraints for 22 Topic 2 originals.')

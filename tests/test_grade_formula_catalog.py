import json
import unittest
from unittest.mock import Mock, patch

from ai.hints import instructional_support_repository as repo


def sample(grade):
    return dict(reference_id='sample_'+grade, grade=grade, definition='A test concept.',
                source={'printed_pages':[1], 'storage_path':'private-path'},
                match_patterns=['test concept'], formula='a=b')


class FormulaCatalogTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.multiple(repo, _private_index=(), _next_attempt=0)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_grade_isolated_and_cached(self):
        refs = [sample(g) for g in ['4','5','6']]
        client = Mock()
        download = client.return_value.storage.from_.return_value.download
        download.return_value = json.dumps(dict(schema_version=2, references=refs)).encode()
        with patch.object(repo, '_client', client):
            for grade in ['4','5','6']:
                rows = repo.textbook_hint_references('test concept', grade)
                self.assertEqual([r['reference_id'] for r in rows], ['sample_'+grade])
                self.assertNotIn('storage_path', rows[0]['source'])
            self.assertFalse(repo.textbook_hint_references('unrelated', '4'))
            download.assert_called_once()

    def test_transient_failure_uses_baseline_then_recovers(self):
        client = Mock()
        client.return_value.storage.from_.return_value.download.side_effect = [
            ConnectionError(), json.dumps(dict(schema_version=2,references=[sample('5')])).encode()]
        with patch.object(repo, '_client', client), patch.object(repo,'monotonic',return_value=10) as now:
            self.assertTrue(repo.textbook_hint_references('triangle area', '6'))
            self.assertFalse(repo.textbook_hint_references('test concept', '5'))
            self.assertEqual(client.call_count, 1)
            now.return_value = 311
            self.assertEqual(repo.textbook_hint_references('test concept','5')[0]['reference_id'], 'sample_5')

    def test_specific_subject_breaks_tie_between_valid_candidates(self):
        broad = dict(sample('6'), title='Length of an edge', requires=['frame|rail'])
        narrow = dict(broad, reference_id='narrow', title='Length of a rail', requires=['rail'])
        with patch.object(repo, '_private_index', repo._compile_hint_index({'references':[broad, narrow]})):
            refs = repo.textbook_hint_references('test concept for a rail', '6', prefer_specific=True)
            self.assertEqual(refs[0]['reference_id'], 'narrow')

    def test_display_after_definition_in_both_hints_and_languages(self):
        from ai.hints.tutor_chain import _parse_json_response
        from ai.hints.tutor_chain import _tutor_response_format
        row = dict(sample('5'), formula='u=v', symbol_glossary={
            k: {'en':k+' quantity', 'es':'cantidad '+k, 'zh':'量'+k} for k in ('u','v')})
        text = {k:{'en': k+' en','es':k+' es','zh':''} for k in ('explanation','example','question')}
        with patch.object(repo, '_private_index', repo._compile_hint_index({'references':[row]})):
            refs = repo.textbook_hint_references('test concept', '5')
            schema = _tutor_response_format(refs, formula_focus=True)['json_schema']['schema']
            self.assertNotIn('anyOf',schema['$defs']['hint'])
            raw = {'answer':text,'visual_output':{'show_visual':True,'matched_hint':text},
                   'formula_reference_id':row['reference_id'],'formula_bindings':{},'custom_formula':None}
            result = _parse_json_response(json.dumps(raw),'English/Spanish',refs)
            for hint in (result['answer'], result['tutor_visual_output']['matched_hint']):
                for lang,meaning in [('en','v quantity'),('es','cantidad v')]:
                    positions = [hint.index(term,hint.index('explanation '+lang)) for term in
                                 ('explanation '+lang,'$$\nu=v\n$$','$u$',meaning,'example '+lang)]
                    self.assertEqual(positions, sorted(positions))
            raw.update(formula_reference_id='none', custom_formula={'latex':'x=y','symbols':[
                {'symbol':'x','meaning':{'en':'one magnitude'}}, {'symbol':'y','meaning':{'en':'another magnitude'}}]})
            result = _parse_json_response(json.dumps(raw),'English',refs)
            self.assertIn('$$\nx=y\n$$',result['answer'])
            self.assertEqual(result['formula_reference_id'],'')
            # The existing renderer protects currency dollars. Glossary
            # constants and expressions must survive that boundary as math,
            # while actual prices in prose remain ordinary currency.
            import ast,re
            from pathlib import Path
            module=ast.parse((Path(__file__).resolve().parents[1]/'ui/student.py').read_text())
            renderer=next(n for n in module.body if isinstance(n,ast.FunctionDef) and n.name=='_student_chat_markdown')
            namespace={'re':re}
            exec(compile(ast.Module(body=[renderer],type_ignores=[]),'student-markdown','exec'),namespace)
            raw['custom_formula']['symbols']=[{'symbol':s,'meaning':{'en':'quantity'}} for s in ('4','24','n','2/3','2n')]
            result=_parse_json_response(json.dumps(raw),'English',refs)
            rendered=namespace['_student_chat_markdown'](result['answer']+'\nPrice is $12.')
            self.assertIn('- 4 — quantity',rendered)
            self.assertIn('- 24 — quantity',rendered)
            for symbol in ('n','2/3','2n'):self.assertIn('${'+symbol+'}$',rendered)
            self.assertIn(r'Price is \$12.',rendered)

    def test_explicit_review_can_use_earlier_but_not_later_textbooks(self):
        rows = [dict(sample(g), title='lesson '+g, match_patterns=['lesson '+g]) for g in ('4','5','6')]
        with patch.object(repo, '_private_index', repo._compile_hint_index({'references':rows})):
            self.assertEqual(repo.textbook_hint_references('lesson 4', '6', prefer_specific=True)[0]['grade'],'4')
            self.assertFalse(repo.textbook_hint_references('lesson 6', '4', prefer_specific=True))
            self.assertFalse(repo.textbook_hint_references('lesson 4', '6'))

    def test_requested_formula_cannot_silently_choose_none(self):
        from ai.hints.tutor_chain import _tutor_response_format
        formula = _tutor_response_format([sample('4')], formula_focus=True,
                                         formula_required=True)['json_schema']['schema']
        self.assertIn('formula_choice',formula['required'])
        order=list(formula['properties'])
        self.assertLess(order.index('formula_choice'),order.index('formula_bindings'))
        self.assertLess(order.index('formula_bindings'),order.index('visual_output'))
        choices = formula['properties']['formula_choice']['anyOf']
        self.assertEqual(choices[0]['properties']['reference_id']['enum'], ['sample_4'])
        self.assertEqual(set(choices[1]['required']), {'latex','symbols'})

    def test_ordinary_hint_choice_even_without_a_catalog_hit(self):
        from ai.hints.tutor_chain import _tutor_response_format
        from ai.hints.tutor_chain import _parse_json_response
        schema = _tutor_response_format([], formula_focus=True, formula_required=True,
                                        conditional_formula=True)['json_schema']['schema']
        self.assertIn('formula_choice',schema['required'])
        self.assertEqual([set(c['required']) for c in schema['properties']['formula_choice']['anyOf']],
                         [{'latex','symbols'}, {'no_formula_reason'}])
        sections = {k:{'en':k, 'es':'', 'zh':''} for k in ('explanation','example','question')}
        raw = {'answer':sections,'formula_choice':{'no_formula_reason':'learner_is_deriving_or_declined'}}
        self.assertNotIn('$$',_parse_json_response(json.dumps(raw), 'English', [sample('4')])['answer'])

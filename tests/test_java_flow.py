import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from csa_grader.java_flow import block_order_facts
from csa_grader.pointwise import apply_question_contracts, point_messages
from csa_grader.core import load_dataset


class JavaFlowTests(unittest.TestCase):
    def flow(self, code):
        facts = block_order_facts(code)
        if not facts['available']:
            self.skipTest('Optional Java parser unavailable')
        return facts

    def test_assignments_before_return_stay_in_the_same_branch_and_order(self):
        facts = self.flow('class X { boolean f(boolean ok) { if (ok) { a[i][j] = 0; a[r][c] = 0; return true; } return false; } }')
        branch = next(b for b in facts['blocks'] if b['context'].get('branch') == 'then')
        self.assertEqual([s['kind'] for s in branch['statements_in_source_order']], ['expression_statement','expression_statement','return_statement'])
        self.assertEqual(branch['statements_in_source_order'][1]['assignment']['left'], 'a[r][c]')
        self.assertEqual(branch['statements_in_source_order'][2]['source'], 'return true;')
        self.assertIn('not a combined execution trace', facts['scope'])

    def test_local_shadowing_and_sibling_scope_are_not_instance_writes(self):
        facts = self.flow('class X { int[][] a; void f() { int[][] a = new int[2][2]; a[0][0] = 1; } void g(boolean ok) { if (ok) { int[][] a = new int[1][1]; a[0][0] = 2; } a[0][0] = 3; } }')
        writes = [s['assignment'] for b in facts['blocks'] for s in b['statements_in_source_order'] if 'assignment' in s]
        by_value = {w['right']: w['binding'] for w in writes}
        self.assertEqual(by_value['1'], 'local_variable')
        self.assertEqual(by_value['2'], 'local_variable')
        self.assertTrue(by_value['3'].startswith('no_local_or_parameter'))

    def test_comments_and_string_literals_do_not_create_statements(self):
        facts = self.flow('class X { void f() { String s = "a[0] = 0; return true;"; /* return true; */ } }')
        statements = [s for b in facts['blocks'] for s in b['statements_in_source_order']]
        self.assertEqual([s['kind'] for s in statements], ['local_variable_declaration'])

    def test_official_scope_is_complete_and_distinguishes_constructor_from_method(self):
        contracts = json.loads((ROOT / 'data/question_contracts_v6_scoped.json').read_text())
        q,c,_ = load_dataset(ROOT / 'data/development-multiyear-v2')
        q = apply_question_contracts(q, contracts)
        self.assertEqual(q['2025-q4']['rubric_scopes']['p2']['heading'], 'SumOrSameGame')
        self.assertEqual(q['2025-q4']['rubric_scopes']['p9']['heading'], 'clearPair')
        self.assertEqual(q['2024-q4']['rubric_scopes']['p3']['heading'], 'getNextLoc')
        self.assertEqual(q['2024-q4']['rubric_scopes']['p4']['heading'], 'sumPath')
        case = next(row for row in c if row['id'] == '2025-q4-A')
        messages = point_messages(q['2025-q4'],case,'p2',compact_contract=True)
        self.assertIn('OFFICIAL TARGET SCOPE',messages[-1]['content'])
        self.assertIn('SumOrSameGame',messages[-1]['content'])
        self.assertNotIn('reference_score',messages[-1]['content'])


if __name__ == '__main__':
    unittest.main()

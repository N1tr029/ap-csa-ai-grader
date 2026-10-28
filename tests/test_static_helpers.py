import sys
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from csa_grader.random_ranges import analyze_expression
from csa_grader.ap_syntax import scoring_view
from csa_grader.java_structure import structure_facts

class StaticHelperTests(unittest.TestCase):
    def test_random_cast_position_changes_the_actual_range(self):
        r=analyze_expression('(int)(Math.random()*8)+1')
        self.assertEqual((r['lower'],r['upper'],r['numeric_kind']),(1,8,'integer'))
        r=analyze_expression('(int)Math.random()*9+1')
        self.assertEqual((r['lower'],r['upper']),(1,1))
        r=analyze_expression('Math.random()*9+1')
        self.assertEqual(r['numeric_kind'],'floating');self.assertFalse(r['upper_inclusive'])
        self.assertEqual(r['upper'],10)

    def test_unsupported_or_unbounded_expressions_are_not_executed(self):
        for text in ['Runtime.getRuntime().exec("bad")','unknownName * 9','(int)1e999','Math.random()/0']:
            with self.assertRaises(ValueError):analyze_expression(text)

    def test_ap_view_changes_only_explicitly_permitted_syntax(self):
        policy='= instead of == and vice versa. If there are missing closed-double-quotes or closed-parentheses, assume them at line end.'
        code='if ((a == b) && !(i == r && j == c){\n  grid[i][j] == 0;\n  x = Math.random()*9+1;\n}'
        out=scoring_view(code,policy)
        self.assertIn('!(i == r && j == c)){',out['code'])
        self.assertIn('grid[i][j] = 0;',out['code'])
        self.assertIn('x = Math.random()*9+1;',out['code'])
        self.assertNotIn('(int)',out['code'])
        self.assertEqual(len(out['edits']),2)
        self.assertEqual(scoring_view(code,'No such exceptions')['code'],code)

    def test_java_parser_distinguishes_a_local_from_an_instance_field(self):
        out=structure_facts('class X { private int[][] grid; X(int n) { int[][] grid = new int[n][n]; } }')
        if not out['available']:self.skipTest('Optional local Java parser unavailable')
        found={x['kind'] for x in out['declarations'] if x['name']=='grid'}
        self.assertEqual(found,{'field_declaration','local_variable_declaration'})

if __name__=='__main__':unittest.main()

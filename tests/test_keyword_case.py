"""Only source-authorized, unambiguous declaration keywords get case handling."""
import sys
import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from csa_grader.ap_syntax import scoring_view

POLICY='No Penalty\nSpelling/case discrepancies where there is no ambiguity*'


class KeywordCaseTests(unittest.TestCase):
    def test_modifiers_and_class_keyword_are_fixed_but_algorithm_is_identical(self):
        code='Public Class Test {\n Private int n;\n Public int f() { int k = (int)Math.random() * 10; return k; }\n}'
        view=scoring_view(code,POLICY,keyword_case=True)
        self.assertIn('public class Test',view['code']);self.assertIn('private int n;',view['code'])
        self.assertIn('(int)Math.random() * 10',view['code'])
        self.assertEqual(len(view['edits']),3)

    def test_comments_literals_identifiers_and_real_Class_fields_are_not_keywords(self):
        code='/*\nPublic void fake() {}\n*/\nPublic String s = "Public";\npublic Class field;\npublic int CountIncreasingCols() { return 1; }'
        view=scoring_view(code,POLICY,keyword_case=True)
        self.assertIn('Public void fake()',view['code']);self.assertIn('public String s = "Public";',view['code'])
        self.assertIn('public Class field;',view['code']);self.assertIn('CountIncreasingCols()',view['code'])
        self.assertEqual(len(view['edits']),1)

    def test_user_defined_Public_type_and_missing_policy_remain_unchanged(self):
        code='class Public {}\nPublic value;'
        self.assertEqual(scoring_view(code,POLICY,keyword_case=True)['code'],code)
        self.assertEqual(scoring_view('Public int f() { return 0; }','',keyword_case=True)['code'],'Public int f() { return 0; }')
        self.assertEqual(scoring_view('Public int f() { return 0; }',POLICY)['edits'],[])


if __name__=='__main__':unittest.main()

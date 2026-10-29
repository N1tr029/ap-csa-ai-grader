"""Regression checks for source fidelity, explicit deductions, and fresh corpus boundaries."""
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
import extract_rubric_tables as legacy
from extract_ordered_rubrics import ordered_lines, extract_ordered
from build_2021_archive import explicit_penalties
from csa_grader.core import load_dataset


class OrderedSourceTests(unittest.TestCase):
    def test_mixed_fonts_keep_original_word_order_and_distinct_lines(self):
        words = [{'text': text, 'x': x, 'y': y} for text,x,y in [
            ('Compares', 104, 105), ('guess', 160, 108.5), ('to', 205, 105),
            ('a', 220, 105), ('substring', 230, 105), ('of', 290, 105),
            ('secret', 104, 120)]]
        self.assertEqual(ordered_lines(words), ['Compares guess to a substring of', 'secret'])

    def test_versioned_extraction_restores_legacy_function_even_on_failure(self):
        original = legacy.lines
        with patch.object(legacy, 'extract', side_effect=RuntimeError('broken PDF')):
            with self.assertRaises(RuntimeError): extract_ordered(Path('fixture.pdf'))
        self.assertIs(legacy.lines, original)

    def test_only_explicit_applied_penalties_are_labels(self):
        self.assertEqual(explicit_penalties('No penalty is assessed. A penalty (-1y) may be applied in another case.'), [])
        records = explicit_penalties('A penalty (-1y) was applied because secret is changed. Penalty point: 1 point was deducted (–1v) to address access confusion.')
        self.assertEqual({r['code'] for r in records}, {'-1y','-1v'})
        self.assertEqual(sum(r['deduction'] for r in records), 2)

    def test_fresh_snapshot_retains_penalties_and_all_included_point_labels(self):
        q,c,g = load_dataset(ROOT / 'data/development-multiyear-v4')
        self.assertEqual((len(q),len(c)), (16,45))
        self.assertEqual({x['year'] for x in q.values()}, {2021,2022,2024,2025})
        self.assertEqual({r['id'] for r in g.values() if r['penalty']}, {'2021-q1-C','2021-q4-C'})
        self.assertEqual(g['2021-q1-C']['total_score'], 4)
        self.assertEqual(sum(g['2021-q1-C']['points'].values()), 5)
        self.assertNotIn('2021-q3-A', g)
        scope = json.loads((ROOT / 'data/question_contracts_v8_ordered.json').read_text())['questions']['2021-q4']['rubric_points']['p1']['scope']
        self.assertEqual(scope['original_heading'], 'isNonZero')
        self.assertEqual(scope['heading'], 'isNonZeroRow')


if __name__ == '__main__': unittest.main()

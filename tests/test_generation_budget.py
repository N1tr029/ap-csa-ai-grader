"""Check that a reasoning limit still produces a separate, bounded automatic answer."""
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from csa_grader.local_generation import generate_answer


class GenerationBudgetTests(unittest.TestCase):
    def run_with_chunks(self, chunks):
        calls = []
        def generate(model, tokenizer, **kwargs):
            calls.append(kwargs)
            return '{"awarded":false,"reason":"The required cast is absent."}'
        def stream_generate(model, tokenizer, **kwargs):
            for n, text in enumerate(chunks, 1):
                yield types.SimpleNamespace(text=text, generation_tokens=n)
        fake = types.ModuleType('mlx_lm')
        fake.generate, fake.stream_generate = generate, stream_generate
        samplers = types.ModuleType('mlx_lm.sample_utils')
        samplers.make_sampler = lambda **kwargs: kwargs
        with patch.dict(sys.modules, {'mlx_lm': fake, 'mlx_lm.sample_utils': samplers}):
            text, metadata = generate_answer(None, None, 'PROMPT<think>\n', thinking=True,
                                             thinking_budget=32, max_tokens=512)
        return text, metadata, calls

    def test_truncated_reasoning_gets_an_explicit_answer_boundary(self):
        text, metadata, calls = self.run_with_chunks(['Check literal ', 'cast.'])
        self.assertTrue(metadata['forced_reasoning_end'])
        self.assertIn('</think>\n\n{"awarded":false', text)
        self.assertTrue(calls[0]['prompt'].endswith('Check literal cast.\n</think>\n\n'))
        self.assertEqual(calls[0]['max_tokens'], 512)
        self.assertEqual(calls[0]['sampler']['temp'], 0)

    def test_natural_reasoning_end_does_not_mix_a_partial_first_answer(self):
        text, metadata, calls = self.run_with_chunks(['Check criterion.', '</think>\n{"awarded":tr'])
        self.assertFalse(metadata['forced_reasoning_end'])
        self.assertNotIn('awarded":tr', text)
        self.assertEqual(text.count('</think>'), 1)
        self.assertTrue(calls[0]['prompt'].endswith('Check criterion.\n</think>\n\n'))


if __name__ == '__main__':
    unittest.main()

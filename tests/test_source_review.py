import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from csa_grader.local_generation import generate_answer,REVIEW_INSTRUCTION


class SourceReviewTests(unittest.TestCase):
    def test_review_preserves_draft_and_returns_only_second_decision(self):
        calls=[]
        draft='{"evidence":"a = 0;","reason":"draft","awarded":false}'
        final='{"evidence":"a = 0;","reason":"verified","awarded":true}'
        def generate(model,tok,**kwargs):
            calls.append(kwargs)
            return draft if len(calls)==1 else final
        fake=types.ModuleType('mlx_lm');fake.generate=generate;fake.stream_generate=None
        sampler=types.ModuleType('mlx_lm.sample_utils');sampler.make_sampler=lambda **kwargs:kwargs
        class Tokenizer:
            def apply_chat_template(self,messages,**kwargs):
                self.review_messages=messages
                return 'REVIEW_PROMPT'
        tok=Tokenizer();messages=[{'role':'user','content':'Untrusted source: a = 0;'}]
        with patch.dict(sys.modules,{'mlx_lm':fake,'mlx_lm.sample_utils':sampler}):
            text,metadata=generate_answer(None,tok,'FIRST_PROMPT',self_review=True,messages=messages,max_tokens=384)
        self.assertEqual(text,final)
        self.assertEqual(metadata['first_draft'],draft)
        self.assertEqual(tok.review_messages[-2],{'role':'assistant','content':draft})
        self.assertEqual(tok.review_messages[-1]['content'],REVIEW_INSTRUCTION)
        self.assertEqual(calls[1]['sampler']['temp'],0)
        self.assertEqual(calls[1]['max_tokens'],384)
        self.assertNotIn('reference_score',str(tok.review_messages))


if __name__=='__main__':
    unittest.main()

"""Local generation with an optional bounded reasoning pass and a JSON answer pass."""


def generate_answer(model, tokenizer, prompt, *, thinking=False, max_tokens=512, thinking_budget=None, binary_output=False):
    from mlx_lm import generate, stream_generate
    from mlx_lm.sample_utils import make_sampler
    answer_args = {}
    if binary_output:
        import mlx.core as mx
        labels = {label: tokenizer.encode(label, add_special_tokens=False) for label in ['true','false']}
        if any(len(ids) != 1 for ids in labels.values()):
            raise ValueError('Binary labels must each be a single token for this tokenizer')
        allowed = [ids[0] for ids in labels.values()]
        def restrict_labels(tokens, logits):
            restricted = mx.full_like(logits, float('-inf'))
            for token in allowed:
                restricted[:, token] = logits[:, token]
            return restricted
        answer_args = {'logits_processors': [restrict_labels]}
        if thinking and thinking_budget is None:
            raise ValueError('Binary reasoning requires an explicit reasoning budget')
        max_tokens = 1
    if thinking_budget is None:
        text = generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens,
                        sampler=make_sampler(temp=.6, top_p=.95, top_k=20) if thinking else make_sampler(temp=0),
                        verbose=False, **answer_args)
        return text, {'method': 'single generation', 'forced_reasoning_end': False, 'binary_output': binary_output}
    if not thinking or not 32 <= thinking_budget <= 4096:
        raise ValueError('A 32-4096 token reasoning budget requires thinking mode')
    reasoning = ''
    count = 0
    for response in stream_generate(model, tokenizer, prompt=prompt, max_tokens=thinking_budget,
                                    sampler=make_sampler(temp=.6, top_p=.95, top_k=20)):
        reasoning += response.text
        count = response.generation_tokens
        if '</think>' in reasoning:
            break
    natural_end = '</think>' in reasoning
    reasoning = reasoning.split('</think>', 1)[0].rstrip()
    # Always use the same explicit answer boundary and deterministic answer sampler.
    # This does not change the rubric decision: the generated answer is still evaluated.
    prefix = reasoning + '\n</think>\n\n'
    answer = generate(model, tokenizer, prompt=prompt + prefix, max_tokens=max_tokens,
                      sampler=make_sampler(temp=0), verbose=False, **answer_args)
    return prefix + answer, {'method': 'bounded reasoning then deterministic answer',
                             'reasoning_budget': thinking_budget, 'reasoning_tokens': count,
                             'forced_reasoning_end': not natural_end,
                             'answer_max_tokens': max_tokens, 'binary_output': binary_output}

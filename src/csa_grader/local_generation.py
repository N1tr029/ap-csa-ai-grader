"""Local generation with an optional bounded reasoning pass and a JSON answer pass."""


REVIEW_INSTRUCTION = ('Audit the draft against the supplied target criterion, official part scope, student code, and recovered source facts. '
    'Check all relevant statements and their order. Do not invent requirements, contradict a target-specific exception, or claim a statement is missing when it appears in the relevant block. '
    'Confirm the draft only if its decision and reason follow from the actual source; otherwise correct them. '
    'Use no published score or outside information. Return exactly one JSON object with evidence (one verbatim source line), reason (one short sentence), and awarded (boolean).')


def restrict_binary_logits(logits, allowed):
    """Reject invalid decision scores before greedy decoding can mask a failure."""
    import mlx.core as mx
    if not bool(mx.all(mx.isfinite(logits[:, mx.array(allowed)])).item()):
        raise ValueError('Non-finite binary decision logits: no rubric award can be inferred')
    restricted = mx.full_like(logits, float('-inf'))
    for token in allowed:
        restricted[:, token] = logits[:, token]
    return restricted


def generate_answer(model, tokenizer, prompt, *, thinking=False, max_tokens=512, thinking_budget=None, binary_output=False, self_review=False, messages=None):
    from mlx_lm import generate, stream_generate
    from mlx_lm.sample_utils import make_sampler
    if self_review and (thinking or binary_output or messages is None):
        raise ValueError('Source-review mode requires original messages and non-thinking JSON generation')
    answer_args = {}
    if binary_output:
        import mlx.core as mx
        labels = {label: tokenizer.encode(label, add_special_tokens=False) for label in ['true','false']}
        if any(len(ids) != 1 for ids in labels.values()):
            raise ValueError('Binary labels must each be a single token for this tokenizer')
        allowed = [ids[0] for ids in labels.values()]
        def restrict_labels(tokens, logits):
            return restrict_binary_logits(logits, allowed)
        answer_args = {'logits_processors': [restrict_labels]}
        if thinking and thinking_budget is None:
            raise ValueError('Binary reasoning requires an explicit reasoning budget')
        max_tokens = 1
    if thinking_budget is None:
        text = generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens,
                        sampler=make_sampler(temp=.6, top_p=.95, top_k=20) if thinking else make_sampler(temp=0),
                        verbose=False, **answer_args)
        metadata = {'method': 'single generation', 'forced_reasoning_end': False, 'binary_output': binary_output}
        if self_review:
            from .core import digest
            review_messages = [*messages, {'role':'assistant','content':text}, {'role':'user','content':REVIEW_INSTRUCTION}]
            review_prompt = tokenizer.apply_chat_template(review_messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
            answer = generate(model,tokenizer,prompt=review_prompt,max_tokens=max_tokens,sampler=make_sampler(temp=0),verbose=False)
            metadata.update(method='deterministic draft then source/rubric audit',self_review=True,first_draft=text,review_input_hash=digest(review_messages),review_instruction=REVIEW_INSTRUCTION)
            return answer, metadata
        return text, metadata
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

"""Versioned PDF extraction that keeps mixed-font words on their original line.

The original extractor and previously evaluated contracts stay unchanged. This
process-local hook is restored before returning; it only affects fresh snapshots.
"""
import extract_rubric_tables as original


def ordered_lines(words):
    groups = []
    for word in sorted(words, key=lambda w: (w['y'], w['x'])):
        if not groups or abs(groups[-1][0] - word['y']) > 5:
            groups.append((word['y'], [word]))
        else:
            groups[-1][1].append(word)
    return [' '.join(word['text'] for word in sorted(group, key=lambda w: w['x']))
            for _, group in groups]


def extract_ordered(path):
    previous = original.lines
    original.lines = ordered_lines
    try:
        return original.extract(path)
    finally:
        original.lines = previous

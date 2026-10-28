"""Conservative lexical observations, never a compiler verdict or rubric award."""
import re

_TOKENS=re.compile(r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'')

def java_facts(code):
    # Comments and string literals must not create fake casts or random calls.
    stripped=_TOKENS.sub(lambda m:'\n'*m.group().count('\n')+' ',code)
    casts=[]
    for m in re.finditer(r'\(\s*(byte|short|int|long|float|double|char|boolean)\s*\)',stripped):
        casts.append({'type':m.group(1),'line':stripped[:m.start()].count('\n')+1})
    random_lines=[line.strip() for line in stripped.splitlines() if re.search(r'\bMath\s*\.\s*random\s*\(',line)]
    negated=[m.group(0) for m in re.finditer(r'!\s*\([^)]*(?:==|!=)[^)]*\)',stripped)]
    from .random_ranges import random_expression_facts
    from .java_structure import structure_facts
    return {
        'scope':'Static facts only. These facts do not decide rubric credit or repair code.',
        'recovered_java_structure':structure_facts(code),
        'explicit_primitive_casts':casts[:40],
        'any_explicit_int_cast_present':any(c['type']=='int' for c in casts),
        'random_call_lines':random_lines[:20],
        'symbolic_random_expression_bounds':random_expression_facts(random_lines[:20]),
        'range_scope':'Bounds apply only to the displayed expression. Later statements may convert a floating value; these facts alone do not decide rubric credit. Uniformity is not asserted.',
        'literal_negated_comparisons':negated[:20],
        'java_type_rule':'Math.random() returns double. Arithmetic on that value remains floating point unless an actual explicit conversion changes it. Assigning a double expression to an int variable or int-array element does not insert an int cast.',
        'scoring_rule':'Apply the supplied AP syntax exceptions and target decision rules. Do not turn a syntax issue into lost credit when AP explicitly tolerates it.'
    }

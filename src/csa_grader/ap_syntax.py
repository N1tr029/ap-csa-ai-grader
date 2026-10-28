"""An auditable AP scoring view applying only explicitly permitted syntax repairs.

The original response is retained. This does not repair logic, types, casts,
return values, traversal bounds, or missing rubric requirements.
"""
import re

def scoring_view(code,policy):
    allow_equal=bool(re.search(r'=\s+instead of\s+==\s+and vice versa',policy,re.I))
    allow_parens='missing closed-double-quotes or closed-parentheses' in policy.lower()
    lines=code.splitlines();result=[];edits=[]
    for number,line in enumerate(lines,1):
        current=line
        # Do not infer repairs through comments or string literals.
        simple=not any(x in line for x in ['"',"'",'//','/*','*/'])
        if allow_parens and simple and re.match(r'^\s*(?:if|while)\s*\(',current) and re.search(r'\{\s*$',current):
            count=current.count('(')-current.count(')')
            if 0<count<=3:
                brace=current.rfind('{');current=current[:brace]+')'*count+current[brace:]
                edits.append({'line':number,'rule':'2025 digital decision rule: assume missing closed parentheses before the curly bracket','original':line,'scoring_view':current})
        if allow_equal and simple:
            match=re.fullmatch(r'(\s*)([A-Za-z_$][\w$]*(?:\s*\[[^\]\n]+\]){0,2})\s*==\s*([^;\n]+);\s*',current)
            if match:
                replacement=match.group(1)+match.group(2)+' = '+match.group(3)+';'
                edits.append({'line':number,'rule':'AP no-penalty rule: = instead of == and vice versa, in a standalone statement','original':current,'scoring_view':replacement})
                current=replacement
        result.append(current)
    return {'code':'\n'.join(result),'edits':edits,'scope':'Only listed AP-permitted syntax changes. Original logic and all casts/types are unchanged.'}

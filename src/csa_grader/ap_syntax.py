"""An auditable AP scoring view applying only explicitly permitted syntax repairs.

The original response is retained. This does not repair logic, types, casts,
return values, traversal bounds, or missing rubric requirements.
"""
import re

_NONCODE = re.compile(r'//[^\n]*|/\*[\s\S]*?(?:\*/|$)|"""[\s\S]*?(?:"""|$)|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'')
_MODIFIERS = r'public|private|protected|static|final|abstract|synchronized|native|strictfp'


def keyword_case_view(code, policy):
    """Normalize only clearly positioned declaration keywords, never identifiers."""
    if not re.search(r'spelling\s*/\s*case discrepancies[^\n]*no ambiguity', policy, re.I):
        return code, []
    masked = _NONCODE.sub(lambda m: ''.join('\n' if c == '\n' else ' ' for c in m[0]), code)
    declared = set(re.findall(r'\bclass\s+([A-Za-z_$][\w$]*)', masked))
    edits, output = [], []
    for number, (line, visible) in enumerate(zip(code.splitlines(), masked.splitlines()), 1):
        match = re.match(r'^(\s*)((?:(?:'+_MODIFIERS+r')\s+)+)(.*)$', visible, re.I)
        replacements = []
        if match:
            rest = match[3]
            class_header = re.match(r'(?i)^class\s+[A-Za-z_$][\w$]*(?:\s+(?:extends|implements)\b[^{}]*)?\s*\{', rest)
            declaration = re.match(r'^[A-Za-z_$][\w$]*(?:\s*<[^;(){}=]+>)?(?:\s*\[\s*\])*\s+[A-Za-z_$][\w$]*\s*(?:\(|=|;|,|\[)', rest)
            constructor = re.match(r'^([A-Za-z_$][\w$]*)\s*\(', rest)
            if class_header or declaration or (constructor and constructor[1] in declared):
                for token in re.finditer(r'[A-Za-z]+', match[2]):
                    word = token[0]
                    if word != word.lower() and word not in declared:
                        replacements.append((match.start(2)+token.start(), match.start(2)+token.end(), word.lower()))
                if class_header and rest[:5] != 'class':
                    replacements.append((match.start(3), match.start(3)+5, 'class'))
        changed = line
        for begin,end,value in sorted(replacements, reverse=True):
            changed = changed[:begin] + value + changed[end:]
        if changed != line:
            edits.append({'line':number,'rule':'AP unambiguous declaration-keyword case discrepancy',
                          'original':line,'scoring_view':changed})
        output.append(changed)
    return '\n'.join(output), edits


def scoring_view(code,policy,*,keyword_case=False):
    allow_equal=bool(re.search(r'=\s+instead of\s+==\s+and vice versa',policy,re.I))
    allow_parens='missing closed-double-quotes or closed-parentheses' in policy.lower()
    code, edits = keyword_case_view(code,policy) if keyword_case else (code, [])
    lines=code.splitlines();result=[]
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

"""Source-derived penalty component labels, used only by development-data preparation."""
from csa_grader.penalties import penalty_catalog, rubric_parts


def penalty_targets(question, case_id, reference, annotations):
    catalog, parts = penalty_catalog(question), rubric_parts(question)
    result = {part+'-'+code:False for part in parts for code in catalog}
    deduction = reference.get('penalty',0)
    if type(deduction) is not int or not 0 <= deduction <= 3: raise ValueError('Invalid explicit reference penalty')
    annotation = annotations.get('cases',{}).get(case_id)
    if not deduction:
        if annotation and annotation.get('applicable'): raise ValueError('Positive annotation contradicts zero official deduction')
        return result
    if not annotation or annotation.get('source_url') != reference.get('source_url') or not annotation.get('source_explanation') or len(annotation.get('pdf_sha256','')) != 64:
        raise ValueError('Nonzero reference deduction requires a documented source-derived part/category annotation')
    positive = annotation.get('applicable',[])
    if len({(item['part'],item['code']) for item in positive}) != len(positive): raise ValueError('Repeated penalty component label')
    categories = {item['code'] for item in positive}
    if len(categories) != deduction: raise ValueError('Annotation category count differs from the explicit published deduction')
    published = {item['code'].removeprefix('-1') for item in reference.get('penalty_records',[])}
    if published and categories != published: raise ValueError('Annotation differs from the published penalty category')
    for item in positive:
        key = item['part']+'-'+item['code']
        if key not in result: raise ValueError('Unknown official part or penalty category')
        result[key] = True
    return result

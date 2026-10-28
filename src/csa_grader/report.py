"""Self-contained, offline review artifact with escaped student code and labels."""

import csv
import html
import json
from pathlib import Path

from .core import write_json


def write_report(result, manifest, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "metrics.json", {k:v for k,v in result.items() if k != "rows"})
    write_json(directory / "case_analysis.json", result["rows"])
    fields = ["id", "question_id", "split", "condition", "reference_score", "predicted_score", "score_error", "mismatched_points", "min_confidence", "defer", "defer_reasons"]
    with (directory / "scores.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in result["rows"]:
            writer.writerow({k: "; ".join(map(str,v)) if isinstance(v,list) else v for k,v in row.items()})
    e = html.escape
    def pct(x):
        return "—" if x is None else f"{100*x:.1f}%"
    summaries = []
    for name, s in result["summaries"].items():
        m = s["all"]
        mae = "—" if m["mae"] is None else format(m["mae"], ".2f")
        summaries.append(f'<tr><th>{e(name)}</th><td>{m["n"]}/{s["attempted"]}</td><td>{pct(m["exact_agreement"])}</td><td>{pct(m["within_one"])}</td><td>{mae}</td><td>{pct(m["point_accuracy"])}</td><td>{pct(s["selective"]["coverage"])}</td></tr>')
    cases_html = []
    for r in result["rows"]:
        details = []
        for key, point in r["prediction"]["points"].items():
            ref = r["reference_points"][key]
            bad = point["awarded"] != ref
            details.append(f'<tr class="{"wrong" if bad else ""}"><th>{e(key)}</th><td>{int(ref)}</td><td>{int(point["awarded"])}</td><td>{point["confidence"]:.2f}</td><td>{e(point["reason"])}</td></tr>')
        wrong = r["score_error"] != 0 or bool(r["mismatched_points"])
        cases_html.append(f'''<details class="case" data-wrong="{str(wrong).lower()}" data-condition="{e(r['condition'])}">
<summary><strong>{e(r['id'])}</strong><span>{e(r['condition'])}</span><span>Human {r['reference_score']}/9 → model {r['predicted_score']}/9</span><span class="badge">{len(r['mismatched_points'])} point disagreements</span></summary>
<p>{e(r['question_title'])} · {'Defer: '+e('; '.join(r['defer_reasons'])) if r['defer'] else 'No heuristic review trigger'}</p>
<table><thead><tr><th>Point</th><th>Human</th><th>Model</th><th>Confidence*</th><th>Model justification</th></tr></thead><tbody>{''.join(details)}</tbody></table>
<h3>Student response</h3><pre>{e(r['response'])}</pre><h3>Official commentary</h3><p>{e(r['reference_commentary'])}</p>
<p><a href="{e(r['source_url'], quote=True)}">Official source PDF</a> · sample pages {e(str(r['source_pages']))}</p></details>''')
    notes = "".join(f"<li>{e(n)}</li>" for n in result["interpretation_notes"])
    errors = "".join(f"<li>{e(f['case_id'])} / {e(f['condition'])}: {e(f['error'])}</li>" for f in result["failures"])
    page = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AP CSA grader · Pilot evidence</title><style>
:root{{color-scheme:light;--ink:#183b38;--accent:#087f73;--line:#d7e1dc}}*{{box-sizing:border-box}}body{{margin:0;background:#f6f7f3;color:#243b36;font:16px/1.55 system-ui,sans-serif}}main{{max-width:1180px;margin:auto;padding:48px 24px}}header{{border-bottom:3px solid var(--accent);padding-bottom:24px}}.eyebrow{{text-transform:uppercase;letter-spacing:.12em;font-size:12px;color:var(--accent);font-weight:700}}h1{{font-size:42px;line-height:1.1;max-width:800px;color:var(--ink);margin:12px 0}}h2{{margin-top:36px}}table{{border-collapse:collapse;width:100%;font-size:14px;background:white}}th,td{{padding:12px;text-align:left;border-bottom:1px solid var(--line);vertical-align:top}}thead{{background:#e7eee9}}.table-wrap{{overflow-x:auto}}.case{{border:1px solid var(--line);margin:12px 0;background:white;padding:16px}}summary{{cursor:pointer;display:flex;gap:16px;flex-wrap:wrap;align-items:center}}.badge{{font-size:12px;padding:4px 8px;background:#edf2ef;border-radius:4px}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;padding:18px;background:#eff2ef;font-size:13px}}.wrong{{background:#fff2e9}}label{{display:inline-block;margin-right:20px}}select,input{{font:inherit}}small,.muted{{color:#526961}}a{{color:#076e63}}footer{{border-top:1px solid var(--line);margin-top:36px;padding-top:18px;font-size:13px}}p,li{{max-width:95ch}}@media(max-width:650px){{h1{{font-size:30px}}th,td{{padding:8px}}}}
</style><main><header><div class="eyebrow">ECE 4424 / CS 4824 · Measured local-model pilot</div><h1>When does a local AI grader agree with AP CSA scoring?</h1><p>Model: <strong>{e(manifest['model_name'])}</strong> · split: <strong>{e(manifest['split'])}</strong> · prompt version {e(manifest['prompt_version'])}</p><p class="muted">Official public examples, scored point by point. These are measured model outputs; this small pilot does not establish reliability for real student grading.</p></header>
<h2>Agreement with official scores</h2><div class="table-wrap"><table><thead><tr><th>Prompt condition</th><th>Valid / attempted</th><th>Exact score</th><th>Within 1 point</th><th>MAE / 9</th><th>Point accuracy</th><th>Heuristic accepted</th></tr></thead><tbody>{''.join(summaries)}</tbody></table></div>
<p><small>*Confidence is the model's self-report and has not been calibrated. Prompt disagreement or low confidence can trigger review; agreement is not proof of correctness.</small></p>
<h2>Limits on the conclusion</h2><ul>{notes}</ul>
{'<h2>Failed predictions</h2><ul>'+errors+'</ul>' if errors else ''}
<h2>Inspect the evidence</h2><p>Read the model's point decisions beside the published labels and original Java response.</p><label><input type="checkbox" id="wrong"> Disagreements only</label><label>Condition <select id="condition"><option value="all">Both</option><option value="ap_policy">AP policy</option><option value="rubric_only">Rubric only</option></select></label>
{''.join(cases_html)}<footer>Sources: College Board 2025 AP CSA released questions, scoring guidelines, and sample commentary. Reference labels are never included in model requests. The run manifest records source, prompt, model, and input hashes.</footer></main>
<script>function filter(){{document.querySelectorAll('.case').forEach(x=>{{x.hidden=(document.querySelector('#wrong').checked&&x.dataset.wrong!=='true')||(document.querySelector('#condition').value!=='all'&&x.dataset.condition!==document.querySelector('#condition').value)}})}}document.querySelector('#wrong').addEventListener('change',filter);document.querySelector('#condition').addEventListener('change',filter);</script></html>'''
    (directory / "index.html").write_text(page)

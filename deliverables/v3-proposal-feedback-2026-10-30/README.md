# Current milestone submission - revision 3, October 30, 2026

Use revision 3 for the current assignment. It adds the verified proposal connection and the professor's advice, reported by Hassan, to preserve enough exams for evaluation. Original and revision-2 files remain historical.

## Upload-ready files

- `AP_CSA_Milestone_Poster_v3.pdf`: one-page poster.
- `AP_CSA_Milestone_Walkthrough_v3.mp4`: approximately two minutes, synthetic narration and captions.
- `AP_CSA_Milestone_Report_v3.pdf`: three content pages plus references in NeurIPS format, including Contributions and a draft survey entry.
- `Walkthrough_Script_v3.txt` and `AP_CSA_Walkthrough_v3.srt`: matching narration and captions.
- `AP_CSA_Submission_Package_v3.zip`: all three deliverables, script, captions, instructions, source files and code/evidence archive.
- `AP_CSA_Project_Code_v3.zip`: current runnable prototype and saved evidence; no credentials or model weights.

Editable poster: https://docs.google.com/presentation/d/1ihlQSwnB1ZZXsZVDy1kw9YKyxmMaELVljnrD5Ov_XMU/edit

The poster/video assignment is due **Friday, October 30 at 11:59 PM ET**. The report is a separate Canvas assignment due the same day. One team member submits group materials. No Canvas submission, upload or teammate message was performed.

## Proposal and professor feedback

The shared proposal asked whether stronger testing establishes reliability of AI-generated code; the proposal presentation framed AP CSA rubric scoring. The milestone narrows this to automatic reproduction of official point awards and totals. It implements a pipeline, comparisons and error audits; a property-based robustness suite is proposed rather than claimed complete.

Hassan reported the professor's verbal advice: make sure there are enough exams to test whether the model works. Our response is to separate development examples from independent exam evidence, preserve the registered 2023 test and sealed 2026 trial, and avoid reusing already-opened labels as a new test. The 2019 check is now consumed. After a future correction, a new fixed older cohort must be registered before scoring. This revision did not fetch any new exam or open reserved material.

## Actual results, unchanged

The frozen JEV 1.14.0 separate check remains **4/9 exact response totals, 75/81 correct point decisions, zero invalid outputs, and 8/9 within one**. Predictions were committed before scores opened.

The known ten-response **7/10** is **training replay / same-data threshold fitting**, with 83/90 correct points and two matching totals containing cancelling errors. No JEV project weight training occurred. These results do not establish dependable final-exam grading or general human replacement. Handwriting is manually transcribed, automated OCR and general deductions are not implemented, and public pretraining exposure is unknown.

The local round-20 continuation was interrupted with 340/432 updates recorded; all 18 saved adapter files are finite. It produced no new accuracy result and was not restarted. Existing automatic grading has no mandatory teacher-signoff step.

## Run and rebuild

From the code archive root, Python 3.10+ standard library suffices for:

```sh
./grade-jev --list-questions
./grade-jev --question 2019-q3 --response student.java --preview
./grade-jev --question 2019-q3 --response student.java --output /tmp/jev-new-grade
```

A real call sends literal code to the official TypeSafe API and requires `TYPESAFE_API_KEY` or the protected mode-0600 credential file outside Git. The command saves the request, raw output and automatic rubric total; rejects release drift; and gives no guessed total for invalid decisions. No key is included in this package.

Rebuild the report from `source/report/main.tex` using Tectonic/LaTeX. The native poster link supplies editable text and chart objects. Rebuild the video from `source/repro/build_walkthrough_v3.py` using Pillow, macOS `say`, FFmpeg and the provided assets. Artifact builds make no grading API calls. Codex assisted implementation, extraction, evaluation and artifact authoring; narration is synthetic macOS Samantha. Team verification remains necessary.

## Individual discussion - due November 6, 11:59 PM ET

Each student posts their own 5-6 line initial summary and at least two replies of at least four lines, including one project outside their discipline when possible. Read each actual poster and video first. The detailed rubric asks each review to identify the strongest supported conclusion, any overclaim, one useful next test, and a connection to another class project.

The team must answer questions, record useful feedback and one resulting revision, and add its project/class connection to the shared synthesis board. `Team_Review_and_Discussion_v3.txt` provides a preparation draft and checklist; no peer reviews or class-survey results were fabricated or posted. All members must demonstrate understanding; the assigned role list should be checked by the team before submission.

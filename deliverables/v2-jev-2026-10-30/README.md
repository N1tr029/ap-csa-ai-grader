# Milestone revision 2 - October 30, 2026

This is the current versioned submission package. The original milestone files one directory above remain historical and unchanged.

## Use these files

- `AP_CSA_Milestone_Poster_v2.pdf`: one-page digital poster.
- `AP_CSA_Milestone_Report_v2.pdf`: three content pages plus references, using the original NeurIPS 2026 format.
- `AP_CSA_Milestone_Walkthrough_v2.mp4`: 2 minutes 7 seconds, 1080p, synthetic macOS Samantha narration, burned-in and selectable captions.
- `Walkthrough_Script_v2.txt` and `AP_CSA_Walkthrough_v2.srt`: narration and captions.
- `AP_CSA_Project_Code_v2.zip`: runnable code, prepared text inputs and saved JEV evidence; no API key or model weights.
- `AP_CSA_Submission_Package_v2.zip`: poster, report, video, script, captions, discussion draft and code archive.
- `SHA256SUMS_v2.json`: integrity checks.

Editable poster: https://docs.google.com/presentation/d/1tRYObleLj_CJobVa3T6itPhsUhzzw9K7AvLAkIttUD0/edit

## What the evidence supports

JEV 1.14.0 with the frozen guide and probability threshold 0.36 scored **4/9 exact published totals**, **75/81 correct points**, **0 invalid outputs**, and **8/9 within one** on a separate fixed nine-response 2019 check. All predictions were committed before opening the scores.

The **7/10** result on ten known 2022 responses is **training replay / same-data threshold fitting**. Three prompt/primitive trials and all threshold candidates are retained. The fitted result has 83/90 correct points and two matching totals with cancelling errors; it is not an independent success. No JEV weight training occurred. The separate result does not establish reliable automatic final exam grades or general human replacement.

Handwriting was manually transcribed with uncertainty records; automated OCR and general score deductions are not implemented. Public pretraining exposure is unknown. The 2023 registered student responses/scores and every part of the 2026 exam remain unopened, subject to the already-recorded limited 2023 topic/policy excerpt disclosure. The nine 2019 labels are now opened/consumed.

## Run the prototype

From the code archive root:

```sh
./grade-jev --list-questions
./grade-jev --question 2019-q3 --response student.java --preview
./grade-jev --question 2019-q3 --response student.java --output /tmp/jev-new-grade
```

Python 3.10+ standard library suffices for the JEV command. A real call sends literal code to the official TypeSafe API and requires a key in `TYPESAFE_API_KEY` or a protected mode-0600 credential file outside the repository. Keys are never included. The command saves request/raw output/grade, rejects release drift, and adds nine rubric points automatically. An invalid response has no guessed total. The 4/10 local fallback remains separate through `grade-current`, with cached local model dependencies.

Rebuild the report from `source/report/main.tex` using Tectonic or a compatible LaTeX installation. The editable Google Slides copy supplies the poster. Rebuild the video using `source/repro/build_walkthrough_v2.py`, Pillow, macOS `say`, and FFmpeg/FFprobe. The chart script reads the saved separate-check metrics. These artifact builds do not make grading API calls.

## Canvas requirements from the assignment

The poster materials are due **Friday, October 30, 2026 at 11:59 PM ET**. One group member posts the materials. The discussion is due **Friday, November 6 at 11:59 PM ET**: each person posts their own 5-6 line initial comment and at least two replies of at least four lines, including one project outside their discipline when possible. Discussion participation is individual. No Canvas submission or teammate messages were sent.

`Team_Review_and_Discussion_v2.txt` provides a six-line project summary to adapt in each person's own initial comment. Peer replies require reading actual peer projects; none are fabricated here. Shared class-survey responses were unavailable, so the connection is proposed rather than an invented survey finding.

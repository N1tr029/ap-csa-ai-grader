Editable sources and rebuild instructions

report/main.tex uses the official NeurIPS 2026 style, downloaded from:
https://media.neurips.cc/Conferences/NeurIPS2026/Formatting_Instructions_For_NeurIPS_2026.zip
The course-project footer identifies this as a milestone, not a NeurIPS publication.
Compile with: tectonic report/main.tex
A standard LaTeX engine can also compile the same source.

repro/prepare_milestone.py recalculates the explicitly post-hoc constant-score baseline and the compact plot from the saved project data. Run from the repository root:
python deliverables/source/repro/prepare_milestone.py . /tmp/csa-figures
Requires matplotlib. No inference occurs.

repro/build_walkthrough.py produces local speech and captioned MP4 from the supplied poster/viewer assets. Run on macOS:
python deliverables/source/repro/build_walkthrough.py --assets deliverables/source/video-assets --output /tmp/csa-video
Requires Pillow, macOS say (Samantha voice), ffmpeg, and ffprobe.
The frames use the actual poster export and results-viewer screenshots.

poster/poster-plan.json records the class-template exemplar, content mapping, and final copy.
The live Google Slides file is the editable poster source:
https://docs.google.com/presentation/d/1UJaM1b0KQKJ-FzV53ssu5xV91lQ0xye81V9tuejnLkk/edit
All narrative text, chart bars, values, and labels remain native editable objects.

No teammate's independent source verification or class discussion is represented as completed by these generated materials.

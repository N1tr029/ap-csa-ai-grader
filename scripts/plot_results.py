#!/usr/bin/env python3
"""Render measured pilot evidence as publication-friendly PNG and SVG figures."""

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir", type=Path)
    p.add_argument("--output", type=Path, default=ROOT / "reports/figures")
    args = p.parse_args()
    rows = json.loads((args.run_dir / "case_analysis.json").read_text())
    manifest = json.loads((args.run_dir / "manifest.json").read_text())
    ids = sorted({r["id"] for r in rows})
    conditions = [c for c in ("rubric_only", "ap_policy") if any(r["condition"] == c for r in rows)]
    by_key = {(r["condition"], r["id"]):r for r in rows}
    if any((c,i) not in by_key for c in conditions for i in ids):
        raise ValueError("Cannot compare incomplete prediction groups")
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(12,5))
    width = .25
    x = list(range(len(ids)))
    gold = [by_key[conditions[0], i]["reference_score"] for i in ids]
    ax.bar([v-width for v in x], gold, width, color="#243b36", label="Official human score")
    colors = ["#4e9a8e", "#d18a43"]
    for j,c in enumerate(conditions):
        ax.bar([v+j*width for v in x], [by_key[c,i]["predicted_score"] for i in ids], width,
               color=colors[j], label="Rubric only" if c=="rubric_only" else "Rubric + AP policy")
    ax.set(xticks=x, xticklabels=[i.replace("2025-", "").upper() for i in ids],
           ylabel="Rubric score (out of 9)", ylim=(0,10), yticks=range(10),
           title="AP CSA: local-model scores versus official scores")
    ax.grid(axis="y", alpha=.18)
    ax.set_axisbelow(True)
    ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(.5,-.12))
    fig.text(.01,.01, f'{manifest["model_name"]} · {manifest["split"]} split · {len(ids)} selected public responses · descriptive pilot', fontsize=9, color="#526961")
    fig.tight_layout(rect=(0,.07,1,1))
    for ext in ("png", "svg"):
        fig.savefig(args.output / f"score_comparison.{ext}", dpi=200, facecolor="white")
    plt.close(fig)
    fig, axes = plt.subplots(1, len(conditions), figsize=(12,6), squeeze=False)
    palette = ["#e6ece8", "#69a99d", "#df9a55", "#8876b4"]
    for ax,c in zip(axes[0], conditions):
        grid=[]
        for cid in ids:
            r=by_key[c,cid]
            row=[]
            for n in range(1,10):
                key=f"p{n}"
                g, pred=r["reference_points"][key], r["prediction"]["points"][key]["awarded"]
                row.append(1 if pred and g else 2 if pred else 3 if g else 0)
            grid.append(row)
        ax.imshow(grid, cmap=ListedColormap(palette), vmin=0, vmax=3, aspect="auto", interpolation="nearest")
        ax.set(xticks=range(9), xticklabels=range(1,10), yticks=range(len(ids)),
               yticklabels=[i.replace("2025-", "").upper() for i in ids], xlabel="Question-specific rubric point",
               title="Rubric only" if c=="rubric_only" else "Rubric + AP policy")
        for boundary in (2.5,5.5):
            if boundary<len(ids): ax.axhline(boundary, color="white", lw=3)
    fig.suptitle("Rubric-point agreement with official human scoring", fontsize=16)
    fig.legend(handles=[Patch(color=palette[i],label=label) for i,label in enumerate(
        ["Correct denial", "Correct award", "False award", "Missed award"])], loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(.5,.03))
    fig.text(.01,.005,"Point numbers refer to different criteria in each question. Each row is one response; decisions within a row are dependent.",fontsize=9,color="#526961")
    fig.tight_layout(rect=(0,.1,1,.93))
    for ext in ("png", "svg"):
        fig.savefig(args.output / f"rubric_decisions.{ext}", dpi=200, facecolor="white")
    plt.close(fig)
    for name in ("score_comparison.svg", "rubric_decisions.svg"):
        path = args.output / name
        path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    print(str(args.output.resolve()))


if __name__ == "__main__":
    main()

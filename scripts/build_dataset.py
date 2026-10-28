#!/usr/bin/env python3
"""Extract the official 2025 pilot corpus, preserving code and source provenance."""

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from csa_grader.core import load_dataset, write_json

RAW, OUT = ROOT / "data/raw", ROOT / "data/processed"
SOURCE = "https://apcentral.collegeboard.org/media/pdf/"
Q_PAGES = {1: (3, 7), 2: (8, 10), 3: (11, 15), 4: (16, 19)}
TITLES = {1: "DogWalker / methods and control structures", 2: "SignedText / class design",
          3: "Round / arrays and ArrayList", 4: "SumOrSameGame / 2D arrays"}
CRITERIA = {
1: ["Calls DogWalkCompany method(s) on company", "Compares available dogs and maxDogs to determine number of dogs to walk",
    "Calls numAvailableDogs with hour and updateDogs with hour and correct number of dogs to walk (algorithm)",
    "Returns calculated value", "Loops from startHour to endHour, inclusive", "Calls walkDogs with int parameter in a loop",
    "Calculates base pay for an hour", "Calculates possible bonus for an hour's pay", "Accumulates total pay (algorithm)"],
2: ["Declares class header: class SignedText", "Declares appropriate private instance variables and constructor initializes them using appropriate parameters",
    "Declares constructor header: SignedText(String, String)", "Declares public String getSignature() and public String addSignature(String)",
    "Compares first name to the empty string", "Determines appropriate signature string in both cases (algorithm)",
    "Calls String methods using correct syntax throughout the class", "Identifies the three required cases for addSignature using appropriate conditions",
    "addSignature returns appropriate String in all three cases (algorithm)"],
3: ["Accesses all elements of names without bounds errors", "Initializes and maintains rank associated with each accessed competitor, beginning at 1",
    "Constructs Competitor with provided name and computed rank", "Adds all constructed competitors to instance competitorList in the correct order (algorithm)",
    "Declares and initializes local ArrayList of Match objects", "Initializes and maintains an index used to move from both ends of competitorList (algorithm)",
    "Computes starting low index based on even/odd comparison", "Gets two competitorList elements based on maintained index, constructs a Match, and adds it to the local list",
    "Populates the list with the correct number of pairs, omitting the first competitor in the odd case, without bounds errors (algorithm)"],
4: ["Constructs correctly sized 2D array of int and assigns it to instance variable puzzle", "Traverses 2D array without bounds errors",
    "Generates a random integer uniform in the inclusive range 1 through 9", "Assigns values to 2D array elements (algorithm)",
    "Accesses all and only necessary puzzle elements in rows >= row without bounds errors", "Guards against pairing an element with itself",
    "Determines whether two elements are the same or sum to 10", "Sets a 2D array element to 0 in the context of a loop",
    "Sets both identified elements to 0 when a match is found and returns appropriate boolean in both cases (algorithm)"]}


def extract_pages(path):
    # Poppler preserves Java token order better than pypdf's tagged-PDF ordering.
    text = subprocess.check_output(["pdftotext", "-layout", str(path), "-"]).decode()
    pages = text.split("\f")
    if not pages[-1].strip():
        pages.pop()
    return pages


def clean(text):
    lines = text.splitlines()
    lines = [line for line in lines if not re.search(
        r"AP.?\s*Computer\s+Science\s+A\s+2025|©\s*2025|Visit College Board|AP COMPUTER SCIENCE A 2025|FREE-RESPONSE QUESTIONS", line, re.I)]
    return "\n".join(re.sub(r"[ \t]{2,}", " ", line).rstrip() for line in lines).strip()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frq = extract_pages(RAW / "ap25-frq-computer-science-a.pdf")
    questions, cases, labels, sources = [], [], [], []
    for path in sorted(RAW.glob("*.pdf")):
        sources.append({"file": path.name, "url": SOURCE + path.name,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size})
    for q in range(1, 5):
        name = f"ap25-apc-computer-science-a-q{q}.pdf"
        pdf = PdfReader(RAW / name)
        pages = extract_pages(RAW / name)
        if len(pages) != len(pdf.pages):
            raise ValueError("Text extraction lost a PDF page")
        sample_pages = {}
        for n, page in enumerate(pages):
            match = re.search(rf"Q{q}\s+Sample\s+([ABC])\s+(\d+)\s+of\s+(\d+)", page)
            if match:
                sample_pages.setdefault(match[1], []).append(n)
        if set(sample_pages) != {"A", "B", "C"}:
            raise ValueError(f"Expected three official sample responses for Q{q}")
        start = next(i for i, p in enumerate(pages) if re.search(rf"Sample:\s*{q}[ABC]", p))
        commentary = re.sub(r"\s+", " ", "\n".join(pages[start:]))
        blocks = re.split(rf"Sample:\s*{q}([ABC])\s+Score:\s*(\d+)", commentary)
        if len(blocks) != 10:
            raise ValueError(f"Cannot segment Q{q} scoring commentary")
        begin, end = Q_PAGES[q]
        question = {"id": f"2025-q{q}", "year": 2025, "question_number": q,
                    "title": TITLES[q], "max_score": 9,
                    "prompt": "\n\n".join(clean(frq[i-1]) for i in range(begin, end+1)),
                    "criteria": {f"p{i}": description for i,description in enumerate(CRITERIA[q],1)},
                    "rubric": "\n\n".join(clean(p) for p in pages[3:min(min(v) for v in sample_pages.values())]),
                    "policy": "\n\n".join(clean(p) for p in pages[1:3]),
                    "sources": {"question_url": SOURCE + "ap25-frq-computer-science-a.pdf",
                                "question_pages": list(range(begin, end+1)), "rubric_url": SOURCE + name}}
        questions.append(question)
        for i in range(1, len(blocks), 3):
            letter, total, explanation = blocks[i:i+3]
            matches = re.findall(r"\bpoint\s*([1-9])\s*(?:was|is)\s*(not\s*)?earned", explanation, re.I)
            point_labels = {}
            for point_id, negative in matches:
                key, awarded = f"p{point_id}", not bool(negative)
                if key in point_labels and point_labels[key] != awarded:
                    raise ValueError(f"Contradictory annotation for Q{q}{letter} {key}")
                point_labels[key] = awarded
            if len(point_labels) != 9 or sum(point_labels.values()) != int(total):
                raise ValueError(f"Incomplete/inconsistent official labels for Q{q}{letter}: {point_labels}, total {total}")
            indices = sample_pages[letter]
            code = "\n\n".join(re.sub(rf"Q{q}\s+Sample\s+[ABC]\s+\d+\s+of\s+\d+", "", pages[n]).strip() for n in indices)
            cid = f"2025-q{q}-{letter}"
            cases.append({"id": cid, "question_id": question["id"],
                          "split": "development" if q == 1 else "evaluation",
                          "response": code, "source_url": SOURCE + name,
                          "source_pages": [n+1 for n in indices]})
            labels.append({"id": cid, "total_score": int(total), "points": point_labels, "penalty": 0,
                           "label_origin": "explicit College Board point-by-point scoring commentary",
                           "commentary": explanation.strip(), "source_url": SOURCE+name,
                           "commentary_page_range": [start+1, len(pages)]})
    write_json(OUT / "questions.json", questions)
    for name, records in (("responses.jsonl", cases), ("reference_labels.jsonl", labels)):
        (OUT / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    write_json(OUT / "manifest.json", {"name": "AP CSA 2025 official scored-sample pilot", "version": 1,
              "sources": sources, "split_rule": "All Q1 samples development; all Q2-Q4 samples evaluation. No question family crosses splits.",
              "n_responses": len(cases), "n_reference_point_decisions": len(cases)*9,
              "extraction": "Poppler pdftotext -layout; explicit numbered criterion index transcribed from official scoring tables; original decision rules also supplied.",
              "limitations": ["Illustrative published samples are not a random student population.",
                              "Only nine evaluation responses, clustered in three questions; no broad reliability claim.",
                              "Public benchmark contamination cannot be ruled out.",
                              "Point labels are extracted from official commentary; human verification remains necessary.",
                              "Reference samples are intentionally heterogeneous; categories A/B/C are not random strata."]})
    load_dataset(OUT)
    print(json.dumps({"responses": len(cases), "development": 3, "evaluation": 9,
                      "point_labels": len(cases)*9, "validated": True}))


if __name__ == "__main__":
    main()

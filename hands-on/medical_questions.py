"""List every question of the Medical Question Pairs dataset, one JSON object per line.

    curl -LO https://raw.githubusercontent.com/curai/medical-question-pair-dataset/master/mqp.csv
    uv run hands-on/medical_questions.py    # writes medical.jsonl
"""
# /// script
# requires-python = ">=3.12"
# ///

import csv
import json

with open("mqp.csv", newline="", encoding="utf-8") as source, open("medical.jsonl", "w") as out:
    # No header row. Columns: doctor id, question 1, question 2, same meaning or not.
    for _, first, second, _ in csv.reader(source):
        for question in (first, second):
            out.write(json.dumps({"question": question}) + "\n")

"""Convert MedQuAD (XML) into one Alpaca-style JSON file.

    git clone https://github.com/abachaa/MedQuAD.git
    uv run hands-on/medquad.py MedQuAD      # writes medquad.json
"""
# /// script
# requires-python = ">=3.12"
# ///

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

INSTRUCTION = "You are a medical expert and you will answer questions related to medical inquiries."


def text_of(pair: ET.Element, tag: str) -> str:
    element = pair.find(tag)
    return "" if element is None else " ".join("".join(element.itertext()).split())


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "MedQuAD")
    files = sorted(root.glob("*/*.xml"))
    if not files:
        sys.exit(f"No XML files in {root}/. Clone https://github.com/abachaa/MedQuAD.git first.")
    records = [
        {"instruction": INSTRUCTION, "input": question, "output": answer}
        for file in files
        for pair in ET.parse(file).iter("QAPair")
        if (question := text_of(pair, "Question")) and (answer := text_of(pair, "Answer"))
    ]
    Path("medquad.json").write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(records):,} question/answer pairs from {len(files):,} files -> medquad.json")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path


PLACEHOLDER_TEXTS = [
    "PEGAR AQUÍ LA HISTORIA GENERADA PARA ESTE PROMPT",
    "PEGAR AQUI LA HISTORIA GENERADA PARA ESTE PROMPT",
]


def count_words(text: str) -> int:
    return len(re.findall(r"\b[\wáéíóúÁÉÍÓÚñÑüÜ]+\b", text, flags=re.UNICODE))


def is_generated(path: Path, min_chars: int = 600) -> bool:
    if not path.exists():
        return False
    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    if len(text) < min_chars:
        return False
    if any(p in text.upper() for p in PLACEHOLDER_TEXTS):
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Revisa cuántas historias finales están generadas.")
    parser.add_argument("--index", default="outputs/full_generation_108/full_generation_108_index.csv")
    parser.add_argument("--output", default="outputs/full_generation_108/full_generation_108_progress.csv")
    args = parser.parse_args()

    index_path = Path(args.index)
    with index_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    out_rows = []
    generated = 0

    for row in rows:
        path = Path(row["story_output_path"])
        ok = is_generated(path)
        text = path.read_text(encoding="utf-8", errors="ignore") if path.exists() else ""
        words = count_words(text) if ok else 0
        if ok:
            generated += 1
        out_rows.append({
            "prompt_id": row["prompt_id"],
            "scenario_id": row["scenario_id"],
            "config": row["config"],
            "seed": row["seed"],
            "generated": str(ok),
            "word_count": str(words),
            "story_output_path": str(path),
        })

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)

    print(f"Historias generadas: {generated}/{len(rows)}")
    print(f"Progreso: {output}")


if __name__ == "__main__":
    main()

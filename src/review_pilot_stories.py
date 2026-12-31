from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path


def count_words(text: str) -> int:
    return len(re.findall(r"\b[\wáéíóúÁÉÍÓÚñÑüÜ]+\b", text, flags=re.UNICODE))


def parse_filename(path: Path) -> dict[str, str]:
    # Ejemplo:
    # LOCAL_01__rag_revision__seed_42__STORY_OUTPUT.txt
    name = path.name.replace("__STORY_OUTPUT.txt", "")
    parts = name.split("__")
    if len(parts) < 3:
        return {"scenario_id": "", "config": "", "seed": ""}
    scenario_id = parts[0]
    config = parts[1]
    seed = parts[2].replace("seed_", "")
    return {"scenario_id": scenario_id, "config": config, "seed": seed}


def contains_any(text: str, terms: list[str]) -> bool:
    lower = text.lower()
    return any(term.lower() in lower for term in terms)


def main() -> None:
    parser = argparse.ArgumentParser(description="Crea inventario y plantilla de evaluación del piloto de historias.")
    parser.add_argument("--pilot-dir", default="outputs/pilot_prompts_9")
    parser.add_argument("--output-dir", default="outputs/pilot_review")
    args = parser.parse_args()

    pilot_dir = Path(args.pilot_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    story_files = sorted(pilot_dir.rglob("*__STORY_OUTPUT.txt"))

    if not story_files:
        raise FileNotFoundError(f"No se han encontrado historias en {pilot_dir}")

    rows = []
    eval_rows = []

    for path in story_files:
        text = path.read_text(encoding="utf-8")
        info = parse_filename(path)
        words = count_words(text)

        has_metadata = "METADATOS" in text
        has_final_story = "HISTORIA_FINAL" in text
        has_autoeval = "AUTOEVALUACION" in text or "AUTOEVALUACIÓN" in text
        has_changes = "CAMBIOS_REALIZADOS" in text

        mentions_modern = contains_any(text, ["teléfono", "ordenador", "internet", "coche", "avión", "whatsapp", "email"])
        mentions_ulises = contains_any(text, ["Ulises"])
        mentions_penelope = contains_any(text, ["Penélope", "Penelope"])
        mentions_telemaco = contains_any(text, ["Telémaco", "Telemaco"])
        mentions_feacios = contains_any(text, ["feacios", "Esqueria", "Alcínoo", "Arete"])

        row = {
            "scenario_id": info["scenario_id"],
            "config": info["config"],
            "seed": info["seed"],
            "story_path": str(path),
            "characters": len(text),
            "words": words,
            "has_metadata": has_metadata,
            "has_historia_final": has_final_story,
            "has_autoevaluacion": has_autoeval,
            "has_cambios_realizados": has_changes,
            "mentions_modern_terms": mentions_modern,
            "mentions_ulises": mentions_ulises,
            "mentions_penelope": mentions_penelope,
            "mentions_telemaco": mentions_telemaco,
            "mentions_feacios": mentions_feacios,
        }
        rows.append(row)

        eval_rows.append({
            "scenario_id": info["scenario_id"],
            "config": info["config"],
            "seed": info["seed"],
            "story_path": str(path),
            "word_count": words,
            "coherencia_canonica": "",
            "coherencia_temporal": "",
            "integracion_personaje": "",
            "uso_contexto_rag": "",
            "ausencia_contradicciones": "",
            "calidad_narrativa": "",
            "observaciones": "",
        })

    inventory_csv = output_dir / "pilot_story_inventory.csv"
    inventory_json = output_dir / "pilot_story_inventory.json"
    eval_template = output_dir / "pilot_manual_eval_template.csv"
    summary_txt = output_dir / "pilot_review_summary.txt"

    with inventory_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    inventory_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    with eval_template.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(eval_rows[0].keys()))
        writer.writeheader()
        writer.writerows(eval_rows)

    total = len(rows)
    min_words = min(r["words"] for r in rows)
    max_words = max(r["words"] for r in rows)
    avg_words = sum(r["words"] for r in rows) / total
    rag_revision_count = sum(1 for r in rows if r["config"] == "rag_revision")
    revision_ok = sum(1 for r in rows if r["config"] == "rag_revision" and r["has_autoevaluacion"] and r["has_cambios_realizados"])
    modern_flags = sum(1 for r in rows if r["mentions_modern_terms"])

    summary = f"""Resumen de revisión automática del piloto

Historias encontradas: {total}
Longitud mínima: {min_words} palabras
Longitud máxima: {max_words} palabras
Longitud media: {avg_words:.1f} palabras
Historias rag_revision: {rag_revision_count}
Historias rag_revision con autoevaluación y cambios: {revision_ok}/{rag_revision_count}
Historias con posibles términos modernos: {modern_flags}

Archivos creados:
- {inventory_csv}
- {inventory_json}
- {eval_template}

Nota:
Esta revisión es automática y solo comprueba inventario, longitud y formato.
La evaluación de calidad debe completarse en pilot_manual_eval_template.csv.
"""
    summary_txt.write_text(summary, encoding="utf-8")

    print(summary)


if __name__ == "__main__":
    main()

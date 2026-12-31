from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


PLACEHOLDER_TEXTS = [
    "PEGAR AQUÍ LA HISTORIA GENERADA PARA ESTE PROMPT",
    "PEGAR AQUI LA HISTORIA GENERADA PARA ESTE PROMPT",
]


ODISEA_SETTING = """# Setting primer para LudicMetrics — La Odisea

Dominio narrativo: La Odisea de Homero, poema épico griego centrado en el regreso de Ulises/Odiseo a Ítaca tras la guerra de Troya.

Contexto canónico usado en el TFM:
- La acción se organiza en 24 cantos.
- Los personajes principales canónicos incluyen Ulises, Penélope, Telémaco, Atenea, Poseidón, Alcínoo, Arete, Nausícaa, Eumeo, Euriclea, los pretendientes, Laertes, Circe, Calipso, Polifemo y otros personajes de los cantos.
- El objetivo experimental no es reescribir la obra, sino insertar personajes secundarios nuevos sin alterar los acontecimientos canónicos.
- Las historias deben respetar la cronología, los acontecimientos obligatorios y las restricciones de conocimiento de cada personaje nuevo.
- Lore/canon relevante: hospitalidad feacia, viaje de Ulises, reconocimiento progresivo en Ítaca, permanencia de Penélope, desarrollo de Telémaco, regreso de Ulises y castigo de los pretendientes.
- Para la dimensión linkage, considera más vinculado al lore aquello que se relacione claramente con episodios, lugares, personajes, conflictos o temas canónicos de La Odisea.
- Para la dimensión divergence, considera menor divergencia cuando el personaje nuevo observa, ayuda de forma menor o aporta perspectiva sin cambiar el canon; considera mayor divergencia cuando introduce tensión narrativa, decisiones o conflictos secundarios que podrían abrir líneas de relato sin contradecir el canon.

Uso en este TFM:
Este setting primer se utiliza solo para una evaluación automática preliminar de potencial narrativo/lúdico mediante LudicMetrics. No sustituye a la evaluación de coherencia canónica ni a la comparación base-RAG-revisión.
"""


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def is_generated(path: Path, min_chars: int = 600) -> bool:
    if not path.exists():
        return False
    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    if len(text) < min_chars:
        return False
    upper = text.upper()
    if any(p in upper for p in PLACEHOLDER_TEXTS):
        return False
    return True


def write_jsonl(path: Path, items: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepara entradas para evaluar historias con LudicMetrics.")
    parser.add_argument("--index", default="outputs/full_generation_108/full_generation_108_index.csv")
    parser.add_argument("--out-dir", default="outputs/ludicmetrics_odisea")
    parser.add_argument("--sample-config", default="rag_revision", help="Configuración preferida para la muestra de 12.")
    parser.add_argument("--sample-seed", default="42", help="Semilla preferida para la muestra de 12.")
    args = parser.parse_args()

    index_path = Path(args.index)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = read_rows(index_path)

    generated_items: list[dict] = []
    for row in rows:
        story_path = Path(row["story_output_path"])
        if not is_generated(story_path):
            continue
        story = story_path.read_text(encoding="utf-8", errors="ignore").strip()
        item = {
            "id": row["prompt_id"],
            "scenario_id": row["scenario_id"],
            "config": row["config"],
            "seed": str(row["seed"]),
            "story": story,
            "story_output_path": str(story_path),
        }
        generated_items.append(item)

    write_jsonl(out_dir / "stories_all_generated.jsonl", generated_items)

    # Muestra recomendada: 1 historia por escenario, preferiblemente rag_revision seed 42.
    by_scenario: dict[str, list[dict]] = {}
    for item in generated_items:
        by_scenario.setdefault(item["scenario_id"], []).append(item)

    sample: list[dict] = []
    for scenario_id in sorted(by_scenario):
        candidates = by_scenario[scenario_id]
        preferred = [
            x for x in candidates
            if x["config"] == args.sample_config and x["seed"] == str(args.sample_seed)
        ]
        if preferred:
            sample.append(preferred[0])
        else:
            # fallback: cualquier historia generada del escenario
            sample.append(candidates[0])

    write_jsonl(out_dir / "stories_sample_12.jsonl", sample)

    (out_dir / "odisea_setting.md").write_text(ODISEA_SETTING, encoding="utf-8")

    # CSV de resumen para saber qué contiene cada archivo
    summary_path = out_dir / "ludic_input_summary.csv"
    with summary_path.open("w", encoding="utf-8-sig", newline="") as f:
        fieldnames = ["id", "scenario_id", "config", "seed", "story_output_path"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in generated_items:
            writer.writerow({k: item[k] for k in fieldnames})

    print(f"Historias generadas exportadas: {len(generated_items)}")
    print(f"Muestra preparada: {len(sample)}")
    print(f"Carpeta: {out_dir}")
    print(f"- {out_dir / 'stories_all_generated.jsonl'}")
    print(f"- {out_dir / 'stories_sample_12.jsonl'}")
    print(f"- {out_dir / 'odisea_setting.md'}")
    print(f"- {summary_path}")


if __name__ == "__main__":
    main()

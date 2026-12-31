from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path


# Selecciona un piloto pequeño:
# 3 escenarios x 3 configuraciones x 1 semilla = 9 prompts
#
# Escenarios elegidos:
# - LOCAL_01: aparición local
# - MULTI_03: multicanto
# - LONG_01: longitudinal
#
# Configuraciones:
# - base
# - rag
# - rag_revision
#
# Semilla:
# - 42


def main() -> None:
    parser = argparse.ArgumentParser(description="Crea un subconjunto piloto de 9 prompts.")
    parser.add_argument("--prompts-dir", default="outputs/generation_prompts")
    parser.add_argument("--output-dir", default="outputs/pilot_prompts_9")
    parser.add_argument("--scenario-ids", default="LOCAL_01,MULTI_03,LONG_01")
    parser.add_argument("--configs", default="base,rag,rag_revision")
    parser.add_argument("--seed", default="42")
    args = parser.parse_args()

    prompts_dir = Path(args.prompts_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    index_path = prompts_dir / "prompts_index.csv"
    if not index_path.exists():
        raise FileNotFoundError(f"No existe el índice de prompts: {index_path}")

    scenario_ids = [s.strip() for s in args.scenario_ids.split(",") if s.strip()]
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    seed = str(args.seed)

    selected = []

    with index_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if (
                row["scenario_id"] in scenario_ids
                and row["config"] in configs
                and str(row["seed"]) == seed
            ):
                selected.append(row)

    expected = len(scenario_ids) * len(configs)
    if len(selected) != expected:
        print(f"ADVERTENCIA: se esperaban {expected} prompts y se encontraron {len(selected)}.")
        print("Revisa los nombres de escenarios/configuraciones/semilla.")

    # Orden estable: escenario y configuración
    config_order = {name: i for i, name in enumerate(configs)}
    scenario_order = {name: i for i, name in enumerate(scenario_ids)}
    selected.sort(key=lambda r: (scenario_order.get(r["scenario_id"], 999), config_order.get(r["config"], 999)))

    copied_rows = []

    for row in selected:
        src_txt = Path(row["txt_path"])
        src_json = Path(row["json_path"])

        if not src_txt.exists():
            raise FileNotFoundError(f"No existe prompt TXT: {src_txt}")
        if not src_json.exists():
            raise FileNotFoundError(f"No existe prompt JSON: {src_json}")

        dest_folder = output_dir / row["scenario_id"] / row["config"]
        dest_folder.mkdir(parents=True, exist_ok=True)

        dest_txt = dest_folder / src_txt.name
        dest_json = dest_folder / src_json.name

        shutil.copy2(src_txt, dest_txt)
        shutil.copy2(src_json, dest_json)

        story_output = output_dir / row["scenario_id"] / row["config"] / f"{row['prompt_id']}__STORY_OUTPUT.txt"

        copied = dict(row)
        copied["pilot_txt_path"] = str(dest_txt)
        copied["pilot_json_path"] = str(dest_json)
        copied["story_output_path"] = str(story_output)
        copied_rows.append(copied)

    pilot_index = output_dir / "pilot_prompts_index.csv"
    with pilot_index.open("w", encoding="utf-8", newline="") as f:
        fieldnames = list(copied_rows[0].keys()) if copied_rows else [
            "prompt_id", "scenario_id", "config", "seed", "pilot_txt_path", "story_output_path"
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(copied_rows)

    manifest = {
        "pilot_name": "pilot_prompts_9",
        "description": "Piloto mínimo previo a la generación completa: 3 escenarios x 3 configuraciones x 1 semilla.",
        "scenario_ids": scenario_ids,
        "configs": configs,
        "seed": seed,
        "total_prompts": len(copied_rows),
        "input_prompts_dir": str(prompts_dir),
        "output_dir": str(output_dir),
        "index_csv": str(pilot_index),
        "manual_generation_instruction": (
            "Abrir cada archivo .txt, copiar el prompt en el modelo generador, "
            "guardar la respuesta en el archivo __STORY_OUTPUT.txt correspondiente."
        ),
    }
    (output_dir / "pilot_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    readme = f"""# Piloto de generación narrativa — 9 historias

Este subconjunto contiene 9 prompts:

- 3 escenarios: {", ".join(scenario_ids)}
- 3 configuraciones: {", ".join(configs)}
- 1 semilla: {seed}

## Cómo usarlo

1. Abrir un prompt `.txt`.
2. Copiarlo completo en el modelo generador.
3. Guardar la respuesta en el archivo indicado como `__STORY_OUTPUT.txt`.
4. Repetir con los 9 prompts.
5. Revisar si:
   - respeta los eventos canónicos,
   - no cambia la trama original,
   - integra bien al personaje nuevo,
   - usa mejor el contexto en RAG que en BASE,
   - la revisión mejora la versión RAG.

## Archivos principales

- `pilot_prompts_index.csv`: índice de los 9 prompts.
- `pilot_manifest.json`: metadatos del piloto.
"""
    (output_dir / "README_PILOTO_9.md").write_text(readme, encoding="utf-8")

    print(f"Prompts piloto copiados: {len(copied_rows)}")
    print(f"Carpeta piloto: {output_dir}")
    print(f"Índice piloto: {pilot_index}")


if __name__ == "__main__":
    main()

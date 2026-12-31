from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path


def replace_length(text: str, length_to: str) -> str:
    replacements = {
        "entre 600 y 800 palabras aproximadamente": f"entre {length_to} palabras aproximadamente",
        "entre 600 y 800": f"entre {length_to}",
        "600 y 800": length_to,
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("No hay filas para escribir.")
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepara la estructura definitiva para generar las 108 historias."
    )
    parser.add_argument("--source-dir", default="outputs/generation_prompts")
    parser.add_argument("--output-dir", default="outputs/full_generation_108")
    parser.add_argument("--length-to", default="550 y 750")
    args = parser.parse_args()

    source_dir = Path(args.source_dir)
    output_dir = Path(args.output_dir)

    index_path = source_dir / "prompts_index.csv"
    if not index_path.exists():
        raise FileNotFoundError(f"No existe el índice de prompts: {index_path}")

    rows = read_csv(index_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    final_rows: list[dict[str, str]] = []

    for row in rows:
        prompt_id = row["prompt_id"]
        scenario_id = row["scenario_id"]
        config = row["config"]
        seed = row["seed"]

        src_txt = Path(row["txt_path"])
        src_json = Path(row["json_path"])

        if not src_txt.exists():
            raise FileNotFoundError(f"No existe prompt TXT: {src_txt}")
        if not src_json.exists():
            raise FileNotFoundError(f"No existe prompt JSON: {src_json}")

        dest_dir = output_dir / scenario_id / config / f"seed_{seed}"
        dest_dir.mkdir(parents=True, exist_ok=True)

        prompt_txt_path = dest_dir / f"{prompt_id}__PROMPT.txt"
        prompt_json_path = dest_dir / f"{prompt_id}__PROMPT.json"
        story_output_path = dest_dir / f"{prompt_id}__STORY_OUTPUT.txt"

        txt = src_txt.read_text(encoding="utf-8")
        txt = replace_length(txt, args.length_to)
        prompt_txt_path.write_text(txt, encoding="utf-8")

        data = json.loads(src_json.read_text(encoding="utf-8"))
        if "prompt" in data and isinstance(data["prompt"], str):
            data["prompt"] = replace_length(data["prompt"], args.length_to)
        data["length_words_final"] = args.length_to
        prompt_json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

        if not story_output_path.exists():
            story_output_path.write_text(
                "PEGAR AQUÍ LA HISTORIA GENERADA PARA ESTE PROMPT.\n",
                encoding="utf-8",
            )

        final_row = {
            "prompt_id": prompt_id,
            "scenario_id": scenario_id,
            "config": config,
            "seed": seed,
            "target_cantos": row.get("target_cantos", ""),
            "retrieved_cantos": row.get("retrieved_cantos", ""),
            "retrieved_chunk_ids": row.get("retrieved_chunk_ids", ""),
            "prompt_txt_path": str(prompt_txt_path),
            "prompt_json_path": str(prompt_json_path),
            "story_output_path": str(story_output_path),
            "story_generated": "False",
        }
        final_rows.append(final_row)

    final_index = output_dir / "full_generation_108_index.csv"
    write_csv(final_index, final_rows)

    manifest = {
        "name": "full_generation_108",
        "description": "Estructura definitiva para generar 108 historias: 12 escenarios x 3 configuraciones x 3 semillas.",
        "total_prompts": len(final_rows),
        "length_words": args.length_to,
        "source_dir": str(source_dir),
        "output_dir": str(output_dir),
        "index_csv": str(final_index),
        "configs": sorted(set(r["config"] for r in final_rows)),
        "scenario_ids": sorted(set(r["scenario_id"] for r in final_rows)),
        "seeds": sorted(set(r["seed"] for r in final_rows)),
    }
    (output_dir / "full_generation_108_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    readme = f"""# Generación completa — 108 historias

Estructura creada para el experimento final:

- 12 escenarios
- 3 configuraciones: base, rag, rag_revision
- 3 semillas: 42, 123, 2026
- Total: {len(final_rows)} prompts

## Longitud ajustada

Tras el piloto, el rango se ajusta a:

{args.length_to} palabras aproximadamente

## Cómo generar

1. Abrir cada archivo `__PROMPT.txt`.
2. Copiarlo completo en el modelo generador.
3. Pegar la historia generada en el archivo `__STORY_OUTPUT.txt` de la misma carpeta.
4. No cambiar nombres de archivos.
5. Mantener el índice `full_generation_108_index.csv`.

## Siguiente control

Cuando haya historias generadas, se podrá ejecutar una revisión automática para contar textos completados, palabras y formato.
"""
    (output_dir / "README_GENERACION_108.md").write_text(readme, encoding="utf-8")

    print(f"Prompts preparados: {len(final_rows)}")
    print(f"Carpeta final: {output_dir}")
    print(f"Índice: {final_index}")
    print(f"Manifiesto: {output_dir / 'full_generation_108_manifest.json'}")


if __name__ == "__main__":
    main()

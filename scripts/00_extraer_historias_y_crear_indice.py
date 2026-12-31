#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Extrae full_generation_108.zip y crea un índice real de las 108 historias.
Uso:
  py scripts/00_extraer_historias_y_crear_indice.py --stories-zip full_generation_108.zip --project-root .
"""
from __future__ import annotations
import argparse
import csv
import json
import re
import sys
import zipfile
from pathlib import Path

CONFIGS = {"base", "rag", "rag_revision"}


def safe_extract(zip_path: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            name = info.filename.replace("\\", "/")
            if not name or name.endswith("/"):
                (dest / name).mkdir(parents=True, exist_ok=True)
                continue
            target = (dest / name).resolve()
            if root not in target.parents and target != root:
                raise RuntimeError(f"Ruta insegura dentro del ZIP: {info.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as out:
                out.write(src.read())


def family_from_scenario(scenario_id: str) -> str:
    if scenario_id.startswith("LOCAL"):
        return "local"
    if scenario_id.startswith("MULTI"):
        return "multicanto"
    if scenario_id.startswith("LONG"):
        return "longitudinal"
    return "desconocida"


def word_count(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text, flags=re.UNICODE))


def rel(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def load_prompt_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except UnicodeDecodeError:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stories-zip", required=True, help="Ruta a full_generation_108.zip")
    ap.add_argument("--project-root", default=".", help="Carpeta raíz del proyecto")
    ap.add_argument("--output-dir", default="outputs/full_generation_108", help="Destino de extracción")
    args = ap.parse_args()

    project_root = Path(args.project_root).resolve()
    zip_path = Path(args.stories_zip)
    if not zip_path.is_absolute():
        zip_path = (project_root / zip_path).resolve()
    if not zip_path.exists():
        print(f"ERROR: no encuentro el ZIP: {zip_path}", file=sys.stderr)
        return 1

    out_dir = project_root / args.output_dir
    print(f"[1/3] Extrayendo historias en: {out_dir}")
    safe_extract(zip_path, out_dir)

    print("[2/3] Buscando STORY_OUTPUT.txt...")
    story_files = sorted(out_dir.rglob("*__STORY_OUTPUT.txt"))
    rows = []
    for story_path in story_files:
        parts = story_path.relative_to(out_dir).parts
        # Esperado: SCENARIO/config/seed_x/PROMPTID__STORY_OUTPUT.txt
        scenario_id = parts[0] if len(parts) >= 4 else ""
        config = parts[1] if len(parts) >= 4 else ""
        seed_folder = parts[2] if len(parts) >= 4 else ""
        m = re.match(r"seed_(\d+)$", seed_folder)
        seed = int(m.group(1)) if m else ""
        prompt_id = story_path.name.replace("__STORY_OUTPUT.txt", "")

        prompt_json = story_path.with_name(prompt_id + "__PROMPT.json")
        prompt_txt = story_path.with_name(prompt_id + "__PROMPT.txt")
        meta = load_prompt_json(prompt_json) if prompt_json.exists() else {}
        story_text = story_path.read_text(encoding="utf-8", errors="replace")

        rows.append({
            "prompt_id": prompt_id,
            "scenario_id": scenario_id or meta.get("scenario_id", ""),
            "family": family_from_scenario(scenario_id or meta.get("scenario_id", "")),
            "config": config or meta.get("config", ""),
            "seed": seed or meta.get("seed", ""),
            "target_cantos": "|".join(map(str, meta.get("target_cantos", []))),
            "retrieved_cantos": "|".join(map(str, meta.get("retrieved_cantos", []))),
            "retrieved_chunk_ids": "|".join(map(str, meta.get("retrieved_chunk_ids", []))),
            "story_words": word_count(story_text),
            "story_chars": len(story_text),
            "story_output_path": rel(story_path, project_root),
            "prompt_json_path": rel(prompt_json, project_root) if prompt_json.exists() else "",
            "prompt_txt_path": rel(prompt_txt, project_root) if prompt_txt.exists() else "",
            "story_generated": bool(story_text.strip()),
        })

    index_path = out_dir / "full_generation_108_index_resolved.csv"
    fieldnames = [
        "prompt_id", "scenario_id", "family", "config", "seed", "target_cantos",
        "retrieved_cantos", "retrieved_chunk_ids", "story_words", "story_chars",
        "story_output_path", "prompt_json_path", "prompt_txt_path", "story_generated"
    ]
    with index_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    n = len(rows)
    by_config = {c: sum(1 for r in rows if r["config"] == c) for c in sorted(CONFIGS)}
    by_seed = {s: sum(1 for r in rows if str(r["seed"]) == str(s)) for s in [42, 123, 2026]}
    empty = [r for r in rows if not r["story_generated"]]

    print("[3/3] Índice creado")
    print(f"Historias encontradas: {n}/108")
    print(f"Por configuración: {by_config}")
    print(f"Por semilla: {by_seed}")
    print(f"Vacías: {len(empty)}")
    print(f"Índice: {index_path}")

    if n != 108 or empty:
        print("AVISO: no hay 108 historias válidas. Revisa el ZIP antes de evaluar.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

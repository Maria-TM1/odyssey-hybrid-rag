from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

# Este script debe ejecutarse desde la raíz del proyecto:
#
# Genera prompts para:
# - BASE
# - RAG
# - RAG + REVISIÓN
#
# Total esperado con 12 escenarios y 3 semillas:
# 12 x 3 configuraciones x 3 semillas = 108 prompts


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def safe_name(text: str) -> str:
    return (
        text.replace(" ", "_")
        .replace("/", "_")
        .replace("\\", "_")
        .replace(":", "")
        .replace(";", "")
        .replace(",", "")
        .replace("á", "a")
        .replace("é", "e")
        .replace("í", "i")
        .replace("ó", "o")
        .replace("ú", "u")
        .replace("ñ", "n")
    )


def compact_scenario(scenario: dict[str, Any]) -> str:
    """Devuelve la ficha del escenario en JSON legible para incluirla en el prompt."""
    return json.dumps(scenario, ensure_ascii=False, indent=2)


def build_retrieval_query(scenario: dict[str, Any]) -> str:
    character = scenario.get("personaje_nuevo", {})
    events = scenario.get("eventos_canonicos_obligatorios", [])
    objective = scenario.get("objetivo_narrativo", "")
    cantos = scenario.get("cantos_objetivo", [])

    return (
        f"Escenario narrativo de La Odisea. "
        f"Título: {scenario.get('titulo', '')}. "
        f"Tipo: {scenario.get('tipo', '')}. "
        f"Cantos objetivo: {cantos}. "
        f"Personaje nuevo: {character.get('nombre', '')}, rol: {character.get('rol', '')}, "
        f"motivación: {character.get('motivacion', '')}. "
        f"Objetivo narrativo: {objective}. "
        f"Eventos canónicos obligatorios: {'; '.join(events)}."
    )


def format_context(hits: list[Any]) -> tuple[str, list[str], list[int]]:
    blocks: list[str] = []
    chunk_ids: list[str] = []
    cantos: list[int] = []

    for i, hit in enumerate(hits, start=1):
        chunk_id = getattr(hit, "chunk_id", "")
        canto = int(getattr(hit, "canto", 0))
        title = getattr(hit, "title", "")
        text = " ".join(str(getattr(hit, "text", "")).split())

        chunk_ids.append(chunk_id)
        cantos.append(canto)

        blocks.append(
            f"[CTX_{i}]\n"
            f"chunk_id: {chunk_id}\n"
            f"canto: {canto}\n"
            f"titulo: {title}\n"
            f"texto:\n{text}\n"
        )

    return "\n---\n".join(blocks), chunk_ids, sorted(set(cantos))


def base_prompt(scenario: dict[str, Any], seed: int, length_words: str) -> str:
    return f"""Eres un sistema de generación narrativa controlada para un TFM sobre La Odisea.

CONFIGURACIÓN EXPERIMENTAL: BASE SIN RAG
SEMILLA DE VARIACIÓN: {seed}

OBJETIVO:
Genera una historia breve, coherente con La Odisea, introduciendo el personaje nuevo definido en la ficha. El personaje debe integrarse como secundario y no puede alterar los acontecimientos canónicos.

FICHA DEL ESCENARIO:
{compact_scenario(scenario)}

REGLAS:
1. Mantén los eventos canónicos obligatorios.
2. No modifiques los eventos prohibidos.
3. No reveles información que el personaje no pueda conocer.
4. Evita anacronismos, tecnología moderna o lenguaje contemporáneo.
5. El personaje nuevo debe aportar una perspectiva narrativa, no sustituir a Ulises, Penélope, Telémaco, Atenea ni otros protagonistas.
6. La historia debe tener entre {length_words} palabras aproximadamente.
7. Devuelve únicamente la historia, sin comentarios externos.
"""


def rag_prompt(scenario: dict[str, Any], seed: int, length_words: str, context: str) -> str:
    return f"""Eres un sistema de generación narrativa controlada para un TFM sobre La Odisea.

CONFIGURACIÓN EXPERIMENTAL: RAG
SEMILLA DE VARIACIÓN: {seed}

OBJETIVO:
Genera una historia breve, coherente con La Odisea, introduciendo el personaje nuevo definido en la ficha. Debes apoyarte en el contexto recuperado y no contradecirlo.

FICHA DEL ESCENARIO:
{compact_scenario(scenario)}

CONTEXTO RAG RECUPERADO:
{context}

REGLAS:
1. Usa el contexto recuperado como referencia principal.
2. Mantén los eventos canónicos obligatorios.
3. No modifiques los eventos prohibidos.
4. No reveles información que el personaje no pueda conocer.
5. Evita anacronismos, tecnología moderna o lenguaje contemporáneo.
6. Integra al personaje nuevo como secundario.
7. La historia debe tener entre {length_words} palabras aproximadamente.
8. Devuelve únicamente la historia, sin comentarios externos.
"""


def revision_prompt(scenario: dict[str, Any], seed: int, length_words: str, context: str) -> str:
    return f"""Eres un sistema de generación narrativa controlada y revisión narrativa para un TFM sobre La Odisea.

CONFIGURACIÓN EXPERIMENTAL: RAG + REVISIÓN
SEMILLA DE VARIACIÓN: {seed}

OBJETIVO:
Genera una historia breve coherente con La Odisea, usando el contexto RAG recuperado. Después evalúa la historia y produce una versión final revisada.

FICHA DEL ESCENARIO:
{compact_scenario(scenario)}

CONTEXTO RAG RECUPERADO:
{context}

FASE 1 — GENERACIÓN:
Escribe una primera versión de la historia.

FASE 2 — AUTOEVALUACIÓN:
Evalúa la primera versión con estos criterios, puntuando de 0 a 5:
- consistencia_canónica
- coherencia_temporal
- integración_del_personaje
- uso_del_contexto_rag
- ausencia_de_contradicciones
- calidad_narrativa

FASE 3 — REVISIÓN:
Corrige la historia para mejorar los criterios anteriores sin cambiar los eventos canónicos.

REGLAS:
1. Usa el contexto recuperado como referencia principal.
2. Mantén los eventos canónicos obligatorios.
3. No modifiques los eventos prohibidos.
4. No reveles información que el personaje no pueda conocer.
5. Evita anacronismos, tecnología moderna o lenguaje contemporáneo.
6. El personaje nuevo debe ser secundario y no sustituir a los protagonistas.
7. La historia final debe tener entre {length_words} palabras aproximadamente.

FORMATO DE SALIDA OBLIGATORIO:

METADATOS
- configuración: rag_revision
- semilla: {seed}

HISTORIA_FINAL
[versión revisada]

AUTOEVALUACION
[tabla breve con criterios y puntuaciones]

CAMBIOS_REALIZADOS
[lista breve de correcciones aplicadas]
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Genera los 108 prompts del experimento narrativo.")
    parser.add_argument("--scenarios", default="data/scenarios/scenario_blueprints_12.json")
    parser.add_argument("--output-dir", default="outputs/generation_prompts")
    parser.add_argument("--config", default="config/retrieval_hierarchical_top5.yaml")
    parser.add_argument("--sqlite", default="data/processed/corpus_odisea.sqlite")
    parser.add_argument("--profiles", default="data/processed/canto_profiles.jsonl")
    parser.add_argument("--qdrant-mode", choices=["server", "local", "memory"], default="server")
    parser.add_argument("--qdrant-url", default="http://localhost:6333")
    parser.add_argument("--local-path", default="qdrant_storage")
    parser.add_argument("--embedding-backend", choices=["fastembed", "hashing"], default="fastembed")
    parser.add_argument("--seeds", default="42,123,2026")
    parser.add_argument("--length-words", default="600 y 800")
    parser.add_argument("--max-context-chunks", type=int, default=5)
    parser.add_argument("--configs", default="base,rag,rag_revision")
    args = parser.parse_args()

    scenarios_path = Path(args.scenarios)
    if not scenarios_path.exists():
        raise FileNotFoundError(f"No existe el archivo de escenarios: {scenarios_path}")

    scenarios: list[dict[str, Any]] = load_json(scenarios_path)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for cfg in configs:
        (out_dir / cfg).mkdir(parents=True, exist_ok=True)

    retriever = None
    needs_rag = any(c in {"rag", "rag_revision"} for c in configs)

    if needs_rag:
        # Importación aquí para permitir generar prompts base aunque Qdrant no esté activo.
        from hierarchical_retriever import HierarchicalRetriever

        retriever = HierarchicalRetriever(
            config_path=Path(args.config),
            sqlite_path=Path(args.sqlite),
            profiles_path=Path(args.profiles),
            mode=args.qdrant_mode,
            qdrant_url=args.qdrant_url,
            local_path=args.local_path,
            embedding_backend=args.embedding_backend,
        )

    index_rows: list[dict[str, Any]] = []

    try:
        for scenario in scenarios:
            scenario_id = scenario["scenario_id"]
            scenario_slug = safe_name(scenario_id)

            retrieval_query = build_retrieval_query(scenario)
            retrieved_context = ""
            retrieved_chunk_ids: list[str] = []
            retrieved_cantos: list[int] = []

            if needs_rag and retriever is not None:
                hits = retriever.search(
                    retrieval_query,
                    top_k=args.max_context_chunks,
                    canto_top_k=5,
                )
                retrieved_context, retrieved_chunk_ids, retrieved_cantos = format_context(hits)

            for seed in seeds:
                if "base" in configs:
                    prompt = base_prompt(scenario, seed, args.length_words)
                    prompt_id = f"{scenario_slug}__base__seed_{seed}"
                    txt_path = out_dir / "base" / f"{prompt_id}.txt"
                    json_path = out_dir / "base" / f"{prompt_id}.json"
                    txt_path.write_text(prompt, encoding="utf-8")
                    json_path.write_text(
                        json.dumps(
                            {
                                "prompt_id": prompt_id,
                                "scenario_id": scenario_id,
                                "config": "base",
                                "seed": seed,
                                "target_cantos": scenario.get("cantos_objetivo", []),
                                "retrieval_query": None,
                                "retrieved_chunk_ids": [],
                                "retrieved_cantos": [],
                                "prompt": prompt,
                            },
                            ensure_ascii=False,
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    index_rows.append(
                        {
                            "prompt_id": prompt_id,
                            "scenario_id": scenario_id,
                            "config": "base",
                            "seed": seed,
                            "target_cantos": "|".join(map(str, scenario.get("cantos_objetivo", []))),
                            "retrieved_cantos": "",
                            "retrieved_chunk_ids": "",
                            "txt_path": str(txt_path),
                            "json_path": str(json_path),
                        }
                    )

                if "rag" in configs:
                    prompt = rag_prompt(scenario, seed, args.length_words, retrieved_context)
                    prompt_id = f"{scenario_slug}__rag__seed_{seed}"
                    txt_path = out_dir / "rag" / f"{prompt_id}.txt"
                    json_path = out_dir / "rag" / f"{prompt_id}.json"
                    txt_path.write_text(prompt, encoding="utf-8")
                    json_path.write_text(
                        json.dumps(
                            {
                                "prompt_id": prompt_id,
                                "scenario_id": scenario_id,
                                "config": "rag",
                                "seed": seed,
                                "target_cantos": scenario.get("cantos_objetivo", []),
                                "retrieval_query": retrieval_query,
                                "retrieved_chunk_ids": retrieved_chunk_ids,
                                "retrieved_cantos": retrieved_cantos,
                                "prompt": prompt,
                            },
                            ensure_ascii=False,
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    index_rows.append(
                        {
                            "prompt_id": prompt_id,
                            "scenario_id": scenario_id,
                            "config": "rag",
                            "seed": seed,
                            "target_cantos": "|".join(map(str, scenario.get("cantos_objetivo", []))),
                            "retrieved_cantos": "|".join(map(str, retrieved_cantos)),
                            "retrieved_chunk_ids": "|".join(retrieved_chunk_ids),
                            "txt_path": str(txt_path),
                            "json_path": str(json_path),
                        }
                    )

                if "rag_revision" in configs:
                    prompt = revision_prompt(scenario, seed, args.length_words, retrieved_context)
                    prompt_id = f"{scenario_slug}__rag_revision__seed_{seed}"
                    txt_path = out_dir / "rag_revision" / f"{prompt_id}.txt"
                    json_path = out_dir / "rag_revision" / f"{prompt_id}.json"
                    txt_path.write_text(prompt, encoding="utf-8")
                    json_path.write_text(
                        json.dumps(
                            {
                                "prompt_id": prompt_id,
                                "scenario_id": scenario_id,
                                "config": "rag_revision",
                                "seed": seed,
                                "target_cantos": scenario.get("cantos_objetivo", []),
                                "retrieval_query": retrieval_query,
                                "retrieved_chunk_ids": retrieved_chunk_ids,
                                "retrieved_cantos": retrieved_cantos,
                                "prompt": prompt,
                            },
                            ensure_ascii=False,
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    index_rows.append(
                        {
                            "prompt_id": prompt_id,
                            "scenario_id": scenario_id,
                            "config": "rag_revision",
                            "seed": seed,
                            "target_cantos": "|".join(map(str, scenario.get("cantos_objetivo", []))),
                            "retrieved_cantos": "|".join(map(str, retrieved_cantos)),
                            "retrieved_chunk_ids": "|".join(retrieved_chunk_ids),
                            "txt_path": str(txt_path),
                            "json_path": str(json_path),
                        }
                    )
    finally:
        if retriever is not None:
            retriever.close()

    index_path = out_dir / "prompts_index.csv"
    with index_path.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "prompt_id",
            "scenario_id",
            "config",
            "seed",
            "target_cantos",
            "retrieved_cantos",
            "retrieved_chunk_ids",
            "txt_path",
            "json_path",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(index_rows)

    manifest_path = out_dir / "generation_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "total_prompts": len(index_rows),
                "scenarios": len(scenarios),
                "seeds": seeds,
                "configs": configs,
                "length_words": args.length_words,
                "rag_context_chunks": args.max_context_chunks,
                "config_file": args.config,
                "outputs": {
                    "index_csv": str(index_path),
                    "manifest_json": str(manifest_path),
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Prompts generados: {len(index_rows)}")
    print(f"Índice: {index_path}")
    print(f"Manifiesto: {manifest_path}")
    print(f"Carpeta de salida: {out_dir}")


if __name__ == "__main__":
    main()

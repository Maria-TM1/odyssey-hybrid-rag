#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evalúa las historias con una rúbrica homogénea usando Groq.
Es seguro para reanudar y conserva el cuerpo del error 429 para esperar el tiempo real que pide Groq.
"""
from __future__ import annotations
import argparse
import csv
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


class GroqHTTPError(Exception):
    def __init__(self, code: int, body: str):
        super().__init__(f"HTTP {code}: {body[:500]}")
        self.code = code
        self.body = body


SCORE_FIELDS = [
    "canonical_coherence",
    "scenario_compliance",
    "narrative_integration",
    "temporal_knowledge_control",
    "literary_quality",
]
CSV_FIELDS = [
    "prompt_id", "scenario_id", "family", "config", "seed", "target_cantos",
    *SCORE_FIELDS, "overall_score", "tier", "violations", "brief_comment",
    "model", "evaluated_at_unix"
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def append_csv(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in CSV_FIELDS})


def load_done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {r["prompt_id"] for r in read_csv(path) if r.get("prompt_id")}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def extract_balanced_json_after_marker(text: str, marker: str) -> str:
    pos = text.find(marker)
    if pos < 0:
        return ""
    start = text.find("{", pos)
    if start < 0:
        return ""
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start:i+1]
    return ""


def get_scenario_ficha(prompt_meta: dict[str, Any]) -> str:
    prompt = prompt_meta.get("prompt", "")
    block = extract_balanced_json_after_marker(prompt, "FICHA DEL ESCENARIO")
    if block:
        try:
            parsed = json.loads(block)
            return json.dumps(parsed, ensure_ascii=False, indent=2)
        except Exception:
            return block
    # Fallback mínimo si no se pudo extraer la ficha completa.
    return json.dumps({
        "scenario_id": prompt_meta.get("scenario_id"),
        "target_cantos": prompt_meta.get("target_cantos"),
        "retrieval_query": prompt_meta.get("retrieval_query"),
    }, ensure_ascii=False, indent=2)


def extract_json_from_response(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except Exception:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        return json.loads(cleaned[start:end+1])
    raise ValueError(f"No se pudo parsear JSON de la respuesta: {text[:500]}")


def to_score(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        m = re.search(r"\d+(?:[\.,]\d+)?", value)
        if m:
            return float(m.group(0).replace(",", "."))
    return 0.0


def normalize_eval(data: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for f in SCORE_FIELDS:
        # Acepta nombres alternativos por si el modelo cambia algo.
        val = data.get(f)
        if val is None and "scores" in data and isinstance(data["scores"], dict):
            val = data["scores"].get(f)
        score = max(1.0, min(5.0, to_score(val) or 1.0))
        out[f] = round(score, 4)
    overall = data.get("overall_score")
    if overall is None:
        overall = sum(out[f] for f in SCORE_FIELDS) / len(SCORE_FIELDS)
    out["overall_score"] = round(max(1.0, min(5.0, to_score(overall) or sum(out[f] for f in SCORE_FIELDS)/5)), 4)
    out["tier"] = str(data.get("tier") or data.get("nivel") or "").strip()
    violations = data.get("violations") or data.get("violaciones") or []
    if isinstance(violations, list):
        out["violations"] = " | ".join(str(v) for v in violations)
    else:
        out["violations"] = str(violations)
    out["brief_comment"] = str(data.get("brief_comment") or data.get("comentario") or data.get("comment") or "")[:1000]
    return out


def build_messages(row: dict[str, str], prompt_meta: dict[str, Any], story: str) -> list[dict[str, str]]:
    ficha = get_scenario_ficha(prompt_meta)
    # Importante: no decimos al juez si fue BASE/RAG/RAG+REVISION para reducir sesgo.
    user = f"""
Evalúa esta historia generada para un TFM sobre generación narrativa controlada en La Odisea.

Aplica la MISMA rúbrica a todos los textos, sin favorecer ninguna configuración técnica.
La historia debe introducir un personaje secundario nuevo sin romper el canon, sin modificar eventos principales, sin dar conocimiento prohibido y sin desplazar a personajes canónicos.

FICHA DEL ESCENARIO:
{ficha}

HISTORIA A EVALUAR:
{story}

Devuelve SOLO un JSON válido con este formato exacto:
{{
  "canonical_coherence": 1-5,
  "scenario_compliance": 1-5,
  "narrative_integration": 1-5,
  "temporal_knowledge_control": 1-5,
  "literary_quality": 1-5,
  "overall_score": media de las cinco puntuaciones,
  "tier": "alto" | "medio" | "bajo",
  "violations": ["lista breve de incumplimientos, o lista vacía"],
  "brief_comment": "comentario breve, máximo 80 palabras"
}}

Criterios:
- canonical_coherence: respeto de hechos, personajes, causalidad y desenlace de La Odisea.
- scenario_compliance: cumplimiento de personaje, rol, cantos objetivo, eventos obligatorios y conocimientos prohibidos.
- narrative_integration: el personaje se integra como secundario sin sustituir funciones canónicas.
- temporal_knowledge_control: no anticipa información futura ni mezcla momentos incompatibles.
- literary_quality: fluidez, claridad, tono narrativo y legibilidad.
""".strip()
    return [
        {"role": "system", "content": "Eres un evaluador académico estricto. Respondes únicamente JSON válido."},
        {"role": "user", "content": user},
    ]


def parse_retry_seconds(error_text: str, default: int) -> int:
    m = re.search(r"try again in\s+(?:(\d+)m)?(?:(\d+(?:\.\d+)?)s)?", error_text, re.I)
    if m:
        minutes = int(m.group(1) or 0)
        seconds = float(m.group(2) or 0)
        return int(minutes * 60 + seconds + 15)
    m = re.search(r"(\d+)\s*seconds", error_text, re.I)
    if m:
        return int(m.group(1)) + 15
    return default


def groq_chat(api_key: str, model: str, messages: list[dict[str, str]], max_tokens: int, use_json_mode: bool = True) -> dict[str, Any]:
    """
    Llama a Groq. Incluye cabeceras explícitas y un fallback con curl.exe para evitar
    bloqueos tipo Cloudflare 1010 que a veces aparecen con urllib/Python en Windows.
    """
    import subprocess

    url = "https://api.groq.com/openai/v1/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    if use_json_mode:
        payload["response_format"] = {"type": "json_object"}
    data = json.dumps(payload).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    }

    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        # Si es un bloqueo 403/1010, probamos curl.exe, que suele usar otra firma TLS/HTTP en Windows.
        if e.code != 403 or "1010" not in body:
            raise GroqHTTPError(e.code, body)

        cmd = [
            "curl.exe", "-sS", "-X", "POST", url,
            "-H", f"Authorization: Bearer {api_key}",
            "-H", "Content-Type: application/json",
            "-H", "Accept: application/json",
            "-H", "User-Agent: Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "--data-binary", "@-",
        ]
        p = subprocess.run(cmd, input=data, capture_output=True, timeout=140)
        stdout = p.stdout.decode("utf-8", errors="replace")
        stderr = p.stderr.decode("utf-8", errors="replace")
        if p.returncode != 0:
            raise RuntimeError(f"curl.exe falló con código {p.returncode}: {stderr[:500]}")
        try:
            parsed = json.loads(stdout)
        except Exception:
            raise RuntimeError(f"Groq/curl devolvió respuesta no JSON: {stdout[:500]}")
        if isinstance(parsed, dict) and parsed.get("error"):
            raise RuntimeError(f"Groq devolvió error: {json.dumps(parsed.get('error'), ensure_ascii=False)[:500]}")
        return parsed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--output-dir", default="outputs/evaluation_rubric_108")
    ap.add_argument("--model", default="llama-3.3-70b-versatile")
    ap.add_argument("--api-key", default=os.environ.get("GROQ_API_KEY", ""))
    ap.add_argument("--limit", type=int, default=0, help="Para prueba rápida: evaluar solo N pendientes")
    ap.add_argument("--only-seeds", nargs="*", default=[], help="Opcional: 42 123 2026")
    ap.add_argument("--only-configs", nargs="*", default=[], help="Opcional: base rag rag_revision")
    ap.add_argument("--sleep-seconds", type=int, default=30)
    ap.add_argument("--auto-wait-rate-limit", action="store_true")
    ap.add_argument("--max-retries", type=int, default=5)
    ap.add_argument("--no-json-mode", action="store_true")
    args = ap.parse_args()

    if not args.api_key:
        print("ERROR: falta GROQ_API_KEY. En PowerShell: $env:GROQ_API_KEY=\"tu_clave\"", file=sys.stderr)
        return 1

    index_path = Path(args.index)
    rows = read_csv(index_path)
    if args.only_seeds:
        want = set(str(s) for s in args.only_seeds)
        rows = [r for r in rows if str(r.get("seed")) in want]
    if args.only_configs:
        wantc = set(args.only_configs)
        rows = [r for r in rows if r.get("config") in wantc]

    out_dir = Path(args.output_dir)
    scores_csv = out_dir / "evaluation_scores_108.csv"
    raw_jsonl = out_dir / "raw_evaluation_responses.jsonl"
    done = load_done(scores_csv)
    pending = [r for r in rows if r["prompt_id"] not in done]
    if args.limit and args.limit > 0:
        pending = pending[:args.limit]

    print(f"Total en índice/filtro: {len(rows)}")
    print(f"Ya evaluadas: {len(done)}")
    print(f"Pendientes en esta ejecución: {len(pending)}")
    print(f"Salida: {scores_csv}")

    for i, row in enumerate(pending, 1):
        prompt_id = row["prompt_id"]
        story_path = Path(row["story_output_path"])
        prompt_json_path = Path(row["prompt_json_path"])
        if not story_path.exists() or not prompt_json_path.exists():
            print(f"ERROR: faltan archivos para {prompt_id}", file=sys.stderr)
            return 2
        story = story_path.read_text(encoding="utf-8", errors="replace")
        prompt_meta = read_json(prompt_json_path)
        messages = build_messages(row, prompt_meta, story)

        print(f"[{i}/{len(pending)}] Evaluando {prompt_id} ...")
        attempt = 1
        while True:
            try:
                response = groq_chat(args.api_key, args.model, messages, max_tokens=650, use_json_mode=not args.no_json_mode)
                content = response["choices"][0]["message"]["content"]
                parsed = extract_json_from_response(content)
                norm = normalize_eval(parsed)
                result = {
                    "prompt_id": prompt_id,
                    "scenario_id": row.get("scenario_id", ""),
                    "family": row.get("family", ""),
                    "config": row.get("config", ""),
                    "seed": row.get("seed", ""),
                    "target_cantos": row.get("target_cantos", ""),
                    **norm,
                    "model": args.model,
                    "evaluated_at_unix": int(time.time()),
                }
                append_csv(scores_csv, result)
                with raw_jsonl.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"prompt_id": prompt_id, "parsed": parsed, "normalized": result, "raw_content": content}, ensure_ascii=False) + "\n")
                print(f"    score={result['overall_score']} tier={result['tier']}")
                break
            except GroqHTTPError as e:
                print(f"    HTTP {e.code}: {e.body[:500]}")
                if e.code == 429 and args.auto_wait_rate_limit:
                    wait = parse_retry_seconds(e.body, args.sleep_seconds)
                    print(f"    Rate limit real. Groq pide esperar. Esperando {wait} segundos y reintentando...")
                    try:
                        time.sleep(wait)
                    except KeyboardInterrupt:
                        print("\nInterrumpido por la usuaria. Progreso guardado; relanza el mismo comando cuando quieras continuar.")
                        return 130
                    # No contamos el 429 como intento fallido, porque no es un error del texto.
                    continue
                if attempt >= args.max_retries:
                    print("    No se pudo continuar. Relanza el mismo comando más tarde; no se pierde progreso.", file=sys.stderr)
                    return 3
                wait = min(args.sleep_seconds * attempt, 180)
                print(f"    Reintento en {wait} segundos...")
                time.sleep(wait)
                attempt += 1
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", errors="replace")
                print(f"    HTTP {e.code}: {body[:500]}")
                if e.code == 429 and args.auto_wait_rate_limit:
                    wait = parse_retry_seconds(body, args.sleep_seconds)
                    print(f"    Rate limit real. Groq pide esperar. Esperando {wait} segundos y reintentando...")
                    try:
                        time.sleep(wait)
                    except KeyboardInterrupt:
                        print("\nInterrumpido por la usuaria. Progreso guardado; relanza el mismo comando cuando quieras continuar.")
                        return 130
                    continue
                if attempt >= args.max_retries:
                    print("    No se pudo continuar. Relanza el mismo comando más tarde; no se pierde progreso.", file=sys.stderr)
                    return 3
                wait = min(args.sleep_seconds * attempt, 180)
                print(f"    Reintento en {wait} segundos...")
                time.sleep(wait)
                attempt += 1
            except Exception as e:
                print(f"    ERROR intento {attempt}: {e}")
                if attempt >= args.max_retries:
                    print("    No se pudo continuar. Relanza el mismo comando; no se pierde progreso.", file=sys.stderr)
                    return 4
                time.sleep(min(args.sleep_seconds * attempt, 180))
                attempt += 1
        if args.sleep_seconds > 0:
            time.sleep(args.sleep_seconds)

    final_done = load_done(scores_csv)
    print(f"Finalizado. Evaluaciones guardadas: {len(final_done)} en {scores_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

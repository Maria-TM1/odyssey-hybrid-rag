from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

PLACEHOLDER_TEXTS = [
    "PEGAR AQUÍ LA HISTORIA GENERADA PARA ESTE PROMPT",
    "PEGAR AQUI LA HISTORIA GENERADA PARA ESTE PROMPT",
]

def read_rows(index_path: Path) -> list[dict[str, str]]:
    with index_path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

def is_story_already_generated(path: Path, min_chars: int = 600) -> bool:
    if not path.exists():
        return False
    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    if len(text) < min_chars:
        return False
    upper = text.upper()
    if any(p in upper for p in PLACEHOLDER_TEXTS):
        return False
    return True

def normalize_filter(value: str | None) -> set[str] | None:
    if not value:
        return None
    items = {v.strip() for v in value.split(",") if v.strip()}
    return items or None

def row_matches(row: dict[str, str], scenario_ids, configs, seeds) -> bool:
    return (
        (scenario_ids is None or row.get("scenario_id") in scenario_ids)
        and (configs is None or row.get("config") in configs)
        and (seeds is None or str(row.get("seed")) in seeds)
    )

def extract_wait_seconds(error_text: str) -> int | None:
    m = re.search(r"try again in\s+([^\n\"]+?s)", error_text, re.IGNORECASE)
    if not m:
        return None
    s = m.group(1).strip()
    hours = minutes = seconds = 0.0
    mh = re.search(r"(\d+(?:\.\d+)?)h", s)
    mm = re.search(r"(\d+(?:\.\d+)?)m", s)
    ms = re.search(r"(\d+(?:\.\d+)?)s", s)
    if mh:
        hours = float(mh.group(1))
    if mm:
        minutes = float(mm.group(1))
    if ms:
        seconds = float(ms.group(1))
    return max(int(hours * 3600 + minutes * 60 + seconds), 0)

def call_groq_once(api_key: str, model: str, prompt: str, temperature: float, top_p: float, max_completion_tokens: int, timeout: int = 120):
    url = "https://api.groq.com/openai/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Eres un generador narrativo académico. Cumple estrictamente el prompt del usuario. No añadas comentarios fuera del formato solicitado."},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "top_p": top_p,
        "max_completion_tokens": max_completion_tokens,
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "Mozilla/5.0 TFM-Odisea-UDIT/1.0 Python-urllib",
            "Connection": "close",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
            data = json.loads(raw)
            text = data["choices"][0]["message"]["content"].strip()
            usage = data.get("usage", {}) or {}
            return text, {
                "prompt_tokens": str(usage.get("prompt_tokens", "")),
                "completion_tokens": str(usage.get("completion_tokens", "")),
                "total_tokens": str(usage.get("total_tokens", "")),
            }, "", None
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="ignore")
        return "", {}, f"HTTP {e.code}: {body}", e.code
    except Exception as e:
        return "", {}, f"{type(e).__name__}: {e}", None

def refresh_status(rows: list[dict[str, str]], status_path: Path) -> int:
    status_rows = []
    for row in rows:
        story_path = Path(row["story_output_path"])
        status_rows.append({
            "prompt_id": row.get("prompt_id", ""),
            "scenario_id": row.get("scenario_id", ""),
            "config": row.get("config", ""),
            "seed": row.get("seed", ""),
            "story_output_path": str(story_path),
            "story_generated": str(is_story_already_generated(story_path)),
        })
    write_csv(status_path, status_rows)
    return sum(1 for r in status_rows if r["story_generated"] == "True")

def main() -> None:
    parser = argparse.ArgumentParser(description="Generación Groq protegida frente a rate limits.")
    parser.add_argument("--index", default="outputs/full_generation_108/full_generation_108_index.csv")
    parser.add_argument("--model", default=os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile"))
    parser.add_argument("--scenario-ids", default="")
    parser.add_argument("--configs", default="")
    parser.add_argument("--seeds", default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-completion-tokens", type=int, default=1600)
    parser.add_argument("--sleep-seconds", type=float, default=60.0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--auto-wait-rate-limit", action="store_true", help="Espera automáticamente el tiempo indicado por Groq y reintenta la misma historia.")
    parser.add_argument("--extra-wait-seconds", type=int, default=120)
    parser.add_argument("--log", default="outputs/full_generation_108/groq_generation_log_rate_safe.csv")
    parser.add_argument("--status", default="outputs/full_generation_108/groq_generation_status.csv")
    args = parser.parse_args()
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError('$env:GROQ_API_KEY no está configurada.')
    rows = read_rows(Path(args.index))
    scenario_ids = normalize_filter(args.scenario_ids)
    configs = normalize_filter(args.configs)
    seeds = normalize_filter(args.seeds)
    selected = [r for r in rows if row_matches(r, scenario_ids, configs, seeds)]
    if args.limit > 0:
        selected = selected[: args.limit]
    print(f"Modelo Groq: {args.model}")
    print(f"Filas seleccionadas: {len(selected)}")
    print(f"Sleep entre historias: {args.sleep_seconds}s")
    print(f"Max completion tokens: {args.max_completion_tokens}")
    print(f"Auto-wait rate limit: {args.auto_wait_rate_limit}")
    log_rows = []
    ok = skipped = errors = rate_stops = 0
    for i, row in enumerate(selected, start=1):
        prompt_path = Path(row["prompt_txt_path"])
        story_path = Path(row["story_output_path"])
        status = ""
        error = ""
        usage = {}
        print(f"\n[{i}/{len(selected)}] {row['prompt_id']}")
        if is_story_already_generated(story_path) and not args.overwrite:
            print("  Saltada: ya parece generada.")
            status = "skipped_existing"
            skipped += 1
        else:
            prompt = prompt_path.read_text(encoding="utf-8")
            while True:
                text, usage, error, http_code = call_groq_once(
                    api_key=api_key, model=args.model, prompt=prompt,
                    temperature=args.temperature, top_p=args.top_p,
                    max_completion_tokens=args.max_completion_tokens,
                )
                if text:
                    story_path.parent.mkdir(parents=True, exist_ok=True)
                    story_path.write_text(text + "\n", encoding="utf-8")
                    print(f"  Generada: {story_path} ({len(text)} caracteres)")
                    status = "generated"
                    ok += 1
                    if args.sleep_seconds > 0:
                        time.sleep(args.sleep_seconds)
                    break
                is_rate_limit = http_code == 429 or "rate_limit" in error.lower() or "rate limit" in error.lower()
                if is_rate_limit:
                    wait_seconds = extract_wait_seconds(error)
                    readable = f"{wait_seconds} segundos" if wait_seconds is not None else "tiempo no detectado"
                    print(f"  RATE LIMIT: Groq pide esperar {readable}.")
                    if args.auto_wait_rate_limit and wait_seconds is not None:
                        total_wait = wait_seconds + args.extra_wait_seconds
                        print(f"  Esperando automáticamente {total_wait} segundos y reintentando la misma historia...")
                        time.sleep(total_wait)
                        continue
                    print("  Paro aquí para no acumular errores. Reanuda más tarde con el mismo comando.")
                    status = "rate_limited_stop"
                    rate_stops += 1
                    break
                print(f"  ERROR: {error}")
                status = "error"
                errors += 1
                break
        log_rows.append({
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "prompt_id": row.get("prompt_id", ""), "scenario_id": row.get("scenario_id", ""),
            "config": row.get("config", ""), "seed": row.get("seed", ""),
            "model": args.model, "status": status, "story_path": str(story_path),
            "prompt_tokens": usage.get("prompt_tokens", ""), "completion_tokens": usage.get("completion_tokens", ""),
            "total_tokens": usage.get("total_tokens", ""), "error": error,
        })
        if status == "rate_limited_stop":
            break
    if log_rows:
        write_csv(Path(args.log), log_rows)
    total_generated = refresh_status(rows, Path(args.status))
    print("\nResumen")
    print(f"  Generadas en esta ejecución: {ok}")
    print(f"  Saltadas por existir: {skipped}")
    print(f"  Errores: {errors}")
    print(f"  Paradas por rate limit: {rate_stops}")
    print(f"  Total generadas según status: {total_generated}/{len(rows)}")
    print(f"  Log: {args.log}")
    print(f"  Status: {args.status}")

if __name__ == "__main__":
    main()

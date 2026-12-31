from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

from ludicmetrics import FactLedger, score_ledger


NOTARY_SYSTEM = """You are a Narrative Notary. Convert the character background into a strict JSON Fact Ledger.

CRITICAL ENUM RULES:
- Write ALL enum values in English, never in Spanish.
- npc.status must be exactly one of: alive, dead, missing, unknown.
- event.phase must be exactly one of: infancy, adolescence, adulthood.
- open_hooks.tier must be exactly one of: T1, T2, T3.
- Return only one valid JSON object.
- Do not invent facts; only record what the text states or clearly implies.
"""


NOTARY_TEMPLATE = """\
SETTING PRIMER:
{setting}

Read the following character background and extract a Fact Ledger as JSON matching this schema.
Omit fields with no evidence.

{{
  "character": "<protagonist name>",
  "physical_state": [<short strings>],
  "npcs": [
    {{
      "name": "...",
      "relation": "enemy|mentor|creditor|family|ally|...",
      "status": "alive|dead|missing|unknown",
      "motive_vs_protagonist": "...",
      "faction": "..."
    }}
  ],
  "events": [
    {{
      "phase": "infancy|adolescence|adulthood",
      "summary": "...",
      "immediacy": <1-10>,
      "gravity": <1-10>,
      "linkage": <1-10>,
      "divergence": <1-10>,
      "bible_refs": ["<lore node ids if any>"]
    }}
  ],
  "open_hooks": [
    {{"description": "...", "tier": "T1|T2|T3", "resolved": false}}
  ],
  "thematic_holes": ["<mysteries introduced but unexplained>"],
  "motivations": ["<proactive goals the protagonist pursues>"]
}}

BACKGROUND:
{story}
"""


def extract_wait_seconds(error_text: str) -> int | None:
    m = re.search(r"try again in\s+([^.\n\"]+(?:\.\d+)?s)", error_text, re.IGNORECASE)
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
    return int(hours * 3600 + minutes * 60 + seconds)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def read_existing_scores(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return {r.get("id", ""): r for r in rows if r.get("id")}


def write_scores(path: Path, rows_by_id: dict[str, dict[str, Any]], order: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [rows_by_id[k] for k in order if k in rows_by_id]
    if not rows:
        return

    preferred = [
        "id", "scenario_id", "config", "seed",
        "character", "LPI", "RTN", "MV", "UCR", "TH",
        "PCV", "PCV_tier",
        "n_npcs", "n_events", "n_open_hooks", "n_motivations", "n_thematic_holes",
        "error",
    ]
    extras: list[str] = []
    for r in rows:
        for k in r:
            if k not in preferred and k not in extras:
                extras.append(k)
    fieldnames = [k for k in preferred if any(k in r for r in rows)] + extras

    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def extract_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text, flags=re.IGNORECASE).strip()
        text = re.sub(r"```$", "", text).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start:end + 1])
        raise


class GroqClient:
    def __init__(self, model: str = "llama-3.3-70b-versatile", api_key: Optional[str] = None):
        self.model = model
        self.api_key = api_key or os.environ.get("GROQ_API_KEY", "").strip()
        if not self.api_key:
            raise RuntimeError('Falta GROQ_API_KEY. Configúrala con: $env:GROQ_API_KEY="TU_CLAVE"')

    def complete_json(self, prompt: str, *, system: str, temperature: float, max_tokens: int) -> dict[str, Any]:
        url = "https://api.groq.com/openai/v1/chat/completions"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
            "max_completion_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }

        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "TFM-Odisea-LudicMetrics-ResumeSafe/1.0",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"HTTP {e.code}: {body}") from e

        data = json.loads(raw)
        content = data["choices"][0]["message"]["content"]
        return extract_json_object(content)


def norm_text(value: Any) -> str:
    return str(value).strip().lower()


def normalize_status(value: Any) -> str:
    v = norm_text(value)
    mapping = {
        "alive": "alive", "vivo": "alive", "vivos": "alive", "viva": "alive", "vivas": "alive",
        "dead": "dead", "muerto": "dead", "muertos": "dead", "muerta": "dead", "muertas": "dead",
        "fallecido": "dead", "fallecida": "dead", "deceased": "dead",
        "missing": "missing", "desaparecido": "missing", "desaparecida": "missing", "perdido": "missing",
        "unknown": "unknown", "desconocido": "unknown", "desconocida": "unknown", "incierto": "unknown",
    }
    return mapping.get(v, "unknown")


def normalize_phase(value: Any) -> str:
    v = norm_text(value)
    mapping = {
        "infancy": "infancy", "childhood": "infancy", "niñez": "infancy", "ninez": "infancy",
        "infancia": "infancy", "niño": "infancy", "nino": "infancy", "niña": "infancy", "nina": "infancy",
        "adolescence": "adolescence", "adolescencia": "adolescence", "juventud": "adolescence",
        "youth": "adolescence", "joven": "adolescence",
        "adulthood": "adulthood", "adulto": "adulthood", "adulta": "adulthood",
        "adultez": "adulthood", "edad adulta": "adulthood", "madurez": "adulthood",
    }
    return mapping.get(v, "adulthood")


def clamp_int(value: Any, low: int = 1, high: int = 10, default: int = 5) -> int:
    try:
        x = int(round(float(value)))
    except Exception:
        x = default
    return max(low, min(high, x))


def normalize_ledger_dict(data: dict[str, Any]) -> dict[str, Any]:
    data = dict(data)
    data.setdefault("character", "unknown")
    data.setdefault("physical_state", [])
    data.setdefault("npcs", [])
    data.setdefault("events", [])
    data.setdefault("open_hooks", [])
    data.setdefault("thematic_holes", [])
    data.setdefault("motivations", [])

    fixed_npcs = []
    for npc in data.get("npcs") or []:
        if not isinstance(npc, dict):
            continue
        npc = dict(npc)
        npc["status"] = normalize_status(npc.get("status", "unknown"))
        npc.setdefault("relation", "unknown")
        npc.setdefault("name", "unknown")
        fixed_npcs.append(npc)
    data["npcs"] = fixed_npcs

    fixed_events = []
    for ev in data.get("events") or []:
        if not isinstance(ev, dict):
            continue
        ev = dict(ev)
        ev["phase"] = normalize_phase(ev.get("phase", "adulthood"))
        ev["summary"] = str(ev.get("summary", ""))
        ev["immediacy"] = clamp_int(ev.get("immediacy", 5))
        ev["gravity"] = clamp_int(ev.get("gravity", 5))
        ev["linkage"] = clamp_int(ev.get("linkage", 5))
        ev["divergence"] = clamp_int(ev.get("divergence", 5))
        refs = ev.get("bible_refs", [])
        if refs is None:
            refs = []
        if not isinstance(refs, list):
            refs = [str(refs)]
        ev["bible_refs"] = [str(x) for x in refs]
        fixed_events.append(ev)
    data["events"] = fixed_events

    fixed_hooks = []
    for hook in data.get("open_hooks") or []:
        if not isinstance(hook, dict):
            continue
        hook = dict(hook)
        tier = str(hook.get("tier", "T3")).upper().strip()
        if tier not in {"T1", "T2", "T3"}:
            if "1" in tier or "HIGH" in tier:
                tier = "T1"
            elif "2" in tier or "MID" in tier:
                tier = "T2"
            else:
                tier = "T3"
        hook["tier"] = tier
        hook.setdefault("description", "")
        hook["resolved"] = bool(hook.get("resolved", False))
        fixed_hooks.append(hook)
    data["open_hooks"] = fixed_hooks

    for key in ["physical_state", "thematic_holes", "motivations"]:
        val = data.get(key, [])
        if val is None:
            val = []
        if not isinstance(val, list):
            val = [str(val)]
        data[key] = [str(x) for x in val]

    return data


def score_story_safe(story: str, *, client: GroqClient, setting: str, max_tokens: int) -> tuple[dict[str, Any], dict[str, Any]]:
    prompt = NOTARY_TEMPLATE.format(setting=setting.strip(), story=story.strip())
    raw = client.complete_json(prompt, system=NOTARY_SYSTEM, temperature=0.1, max_tokens=max_tokens)
    normalized = normalize_ledger_dict(raw)
    ledger = FactLedger.model_validate(normalized)
    result = score_ledger(ledger)
    return result, ledger.model_dump()


def is_ok_row(row: dict[str, Any]) -> bool:
    return bool(str(row.get("LPI", "")).strip()) and not str(row.get("error", "")).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="LudicMetrics reanudable con normalización de enums español→inglés.")
    parser.add_argument("--input", default="outputs/ludicmetrics_odisea/stories_sample_12.jsonl")
    parser.add_argument("--setting", default="outputs/ludicmetrics_odisea/odisea_setting.md")
    parser.add_argument("--out", default="outputs/ludicmetrics_odisea/ludic_scores_sample_12.csv")
    parser.add_argument("--ledgers-out", default="outputs/ludicmetrics_odisea/ludic_ledgers_sample_12.jsonl")
    parser.add_argument("--model", default="llama-3.3-70b-versatile")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--sleep-seconds", type=float, default=90.0)
    parser.add_argument("--auto-wait-rate-limit", action="store_true")
    parser.add_argument("--extra-wait-seconds", type=int, default=180)
    parser.add_argument("--max-tokens", type=int, default=2500)
    parser.add_argument("--retry-errors", action="store_true", help="Reintenta filas con error existentes.")
    parser.add_argument("--overwrite-ok", action="store_true", help="Recalcula incluso filas ya OK.")
    args = parser.parse_args()

    items = load_jsonl(Path(args.input))
    if args.limit > 0:
        items = items[: args.limit]
    order = [item.get("id", str(i)) for i, item in enumerate(items, start=1)]

    setting = Path(args.setting).read_text(encoding="utf-8") if args.setting else ""
    client = GroqClient(model=args.model)

    rows_by_id = read_existing_scores(Path(args.out))

    print(f"Historias a evaluar: {len(items)}")
    print(f"Modelo Notary Groq: {args.model}")
    print(f"Salida: {args.out}")
    print("Modo: resume-safe, normaliza enums español→inglés")

    for i, item in enumerate(items, start=1):
        ident = item.get("id", str(i))
        existing = rows_by_id.get(ident)

        if existing and is_ok_row(existing) and not args.overwrite_ok:
            print(f"\n[{i}/{len(items)}] {ident}")
            print("  Saltada: ya tiene resultado OK en el CSV.")
            continue

        if existing and existing.get("error") and not args.retry_errors:
            print(f"\n[{i}/{len(items)}] {ident}")
            print("  Saltada: tiene error previo. Usa --retry-errors para reintentar.")
            continue

        print(f"\n[{i}/{len(items)}] {ident}")

        while True:
            try:
                result, ledger = score_story_safe(
                    item["story"],
                    client=client,
                    setting=setting,
                    max_tokens=args.max_tokens,
                )
                row = {
                    "id": ident,
                    "scenario_id": item.get("scenario_id", ""),
                    "config": item.get("config", ""),
                    "seed": item.get("seed", ""),
                    **result,
                    "error": "",
                }
                rows_by_id[ident] = row
                append_jsonl(Path(args.ledgers_out), {"id": ident, **ledger})
                write_scores(Path(args.out), rows_by_id, order)
                print(f"  OK: LPI={row.get('LPI')} PCV={row.get('PCV')} tier={row.get('PCV_tier')}")
                if args.sleep_seconds > 0:
                    time.sleep(args.sleep_seconds)
                break

            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                is_rate = "HTTP 429" in error or "rate limit" in error.lower() or "rate_limit" in error.lower()
                if is_rate:
                    wait = extract_wait_seconds(error)
                    print(f"  RATE LIMIT: {error[:500]}")
                    if args.auto_wait_rate_limit and wait is not None:
                        total_wait = wait + args.extra_wait_seconds
                        print(f"  Esperando {total_wait} segundos y reintentando...")
                        time.sleep(total_wait)
                        continue

                print(f"  ERROR: {error}")
                rows_by_id[ident] = {
                    "id": ident,
                    "scenario_id": item.get("scenario_id", ""),
                    "config": item.get("config", ""),
                    "seed": item.get("seed", ""),
                    "error": error,
                }
                write_scores(Path(args.out), rows_by_id, order)
                break

    print(f"\nResultados guardados en: {args.out}")
    print(f"Ledgers guardados en: {args.ledgers_out}")


if __name__ == "__main__":
    main()

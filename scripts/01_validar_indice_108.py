#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Comprueba que el índice contiene exactamente 108 historias: 12 escenarios × 3 configuraciones × 3 semillas."""
from __future__ import annotations
import argparse, csv, sys
from collections import Counter, defaultdict
from pathlib import Path


def read_rows(index_path: Path):
    with index_path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    args = ap.parse_args()
    index_path = Path(args.index)
    if not index_path.exists():
        print(f"ERROR: no encuentro el índice: {index_path}", file=sys.stderr)
        return 1
    rows = read_rows(index_path)
    print(f"Filas: {len(rows)}")
    print("Configuraciones:", dict(Counter(r["config"] for r in rows)))
    print("Semillas:", dict(Counter(r["seed"] for r in rows)))
    print("Familias:", dict(Counter(r.get("family", "") for r in rows)))
    print("Escenarios:", dict(sorted(Counter(r["scenario_id"] for r in rows).items())))
    missing = []
    root = index_path.resolve().parents[2] if "outputs" in index_path.parts else Path(".").resolve()
    for r in rows:
        for col in ["story_output_path", "prompt_json_path"]:
            p = Path(r[col])
            if not p.is_absolute():
                p = Path(".").resolve() / p
            if not p.exists():
                missing.append((r["prompt_id"], col, str(p)))
    if missing:
        print("\nFaltan archivos:")
        for item in missing[:20]:
            print(" -", item)
        if len(missing) > 20:
            print(f" ... y {len(missing)-20} más")
        return 2
    ok = (
        len(rows) == 108 and
        Counter(r["config"] for r in rows) == Counter({"base":36,"rag":36,"rag_revision":36}) and
        Counter(r["seed"] for r in rows) == Counter({"42":36,"123":36,"2026":36}) and
        all(Counter((r["config"], r["seed"]) for r in rows)[(c,s)] == 12 for c in ["base","rag","rag_revision"] for s in ["42","123","2026"])
    )
    print("\nVALIDACIÓN:", "OK, matriz completa de 108" if ok else "REVISAR")
    return 0 if ok else 3

if __name__ == "__main__":
    raise SystemExit(main())

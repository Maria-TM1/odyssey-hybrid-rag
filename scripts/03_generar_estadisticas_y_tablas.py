#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Genera descriptivos, Friedman, Wilcoxon-Holm y texto listo para pegar en la memoria."""
from __future__ import annotations
import argparse, csv, math, statistics, sys
from collections import defaultdict
from pathlib import Path

CONFIG_ORDER = ["base", "rag", "rag_revision"]
CONFIG_LABEL = {"base": "Base", "rag": "RAG", "rag_revision": "RAG + revisión"}


def read_rows(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def fnum(x):
    try:
        return float(str(x).replace(",", "."))
    except Exception:
        return float("nan")


def mean(xs):
    return statistics.mean(xs) if xs else float("nan")


def sd(xs):
    return statistics.stdev(xs) if len(xs) > 1 else 0.0


def median(xs):
    return statistics.median(xs) if xs else float("nan")


def percentile(xs, p):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = (len(xs)-1) * p
    f = math.floor(k); c = math.ceil(k)
    if f == c:
        return xs[int(k)]
    return xs[f] * (c-k) + xs[c] * (k-f)


def fmt(x, nd=4):
    if x != x:
        return "NA"
    return f"{x:.{nd}f}".replace(".", ",")


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)


def holm_adjust(pvals):
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adjusted = [None] * m
    running = 0.0
    for rank, (idx, p) in enumerate(indexed):
        adj = min(1.0, (m - rank) * p)
        running = max(running, adj)
        adjusted[idx] = running
    return adjusted


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output-dir", default="outputs/evaluation_rubric_108/stats")
    args = ap.parse_args()
    input_path = Path(args.input)
    rows = read_rows(input_path)
    if not rows:
        print("ERROR: CSV vacío", file=sys.stderr)
        return 1
    for r in rows:
        r["overall_score_num"] = fnum(r.get("overall_score"))
        r["block_id"] = f"{r.get('scenario_id')}__seed_{r.get('seed')}"

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Descriptivos por configuración.
    desc_rows = []
    for cfg in CONFIG_ORDER:
        xs = [r["overall_score_num"] for r in rows if r.get("config") == cfg and r["overall_score_num"] == r["overall_score_num"]]
        desc_rows.append({
            "config": cfg,
            "config_label": CONFIG_LABEL[cfg],
            "n": len(xs),
            "mean": round(mean(xs), 6),
            "sd": round(sd(xs), 6),
            "median": round(median(xs), 6),
            "q1": round(percentile(xs, 0.25), 6),
            "q3": round(percentile(xs, 0.75), 6),
            "min": round(min(xs), 6) if xs else "",
            "max": round(max(xs), 6) if xs else "",
        })
    write_csv(out_dir / "descriptive_by_config.csv", desc_rows, list(desc_rows[0].keys()))

    # Descriptivos por familia y configuración.
    fam_rows = []
    families = sorted(set(r.get("family", "") for r in rows))
    for fam in families:
        for cfg in CONFIG_ORDER:
            xs = [r["overall_score_num"] for r in rows if r.get("family") == fam and r.get("config") == cfg and r["overall_score_num"] == r["overall_score_num"]]
            fam_rows.append({"family": fam, "config": cfg, "n": len(xs), "mean": round(mean(xs), 6), "sd": round(sd(xs), 6), "median": round(median(xs), 6)})
    write_csv(out_dir / "descriptive_by_family_config.csv", fam_rows, list(fam_rows[0].keys()))

    # Pivot emparejado por escenario+semilla.
    blocks = defaultdict(dict)
    for r in rows:
        blocks[r["block_id"]][r.get("config")] = r["overall_score_num"]
    complete = {b: vals for b, vals in blocks.items() if all(c in vals for c in CONFIG_ORDER)}
    paired = [[vals[c] for c in CONFIG_ORDER] for vals in complete.values()]
    n_blocks = len(paired)

    try:
        from scipy.stats import friedmanchisquare, wilcoxon
    except Exception as e:
        print("ERROR: necesitas scipy. Ejecuta: py -m pip install scipy", file=sys.stderr)
        print(e, file=sys.stderr)
        return 2

    friedman_rows = []
    pair_rows = []
    if n_blocks >= 2:
        base = [x[0] for x in paired]
        rag = [x[1] for x in paired]
        rev = [x[2] for x in paired]
        stat, p = friedmanchisquare(base, rag, rev)
        kendall_w = stat / (n_blocks * (len(CONFIG_ORDER)-1)) if n_blocks else float("nan")
        friedman_rows.append({"n_blocks": n_blocks, "chi_square": round(float(stat), 8), "p_value": round(float(p), 8), "kendall_w": round(float(kendall_w), 8)})

        comparisons = [("base", "rag", base, rag), ("base", "rag_revision", base, rev), ("rag", "rag_revision", rag, rev)]
        raw_p = []
        temp = []
        for a,b,xa,xb in comparisons:
            diffs = [u-v for u,v in zip(xa, xb)]
            if all(abs(d) < 1e-12 for d in diffs):
                wstat, wp = 0.0, 1.0
            else:
                wstat, wp = wilcoxon(xa, xb, zero_method="wilcox", alternative="two-sided")
            raw_p.append(float(wp))
            temp.append({"comparison": f"{a}_vs_{b}", "config_a": a, "config_b": b, "n_blocks": n_blocks, "wilcoxon_stat": round(float(wstat), 8), "p_value_raw": float(wp), "mean_a": mean(xa), "mean_b": mean(xb), "mean_diff_a_minus_b": mean(diffs)})
        adj = holm_adjust(raw_p)
        for t, apv in zip(temp, adj):
            t["p_value_holm"] = round(apv, 8)
            t["p_value_raw"] = round(t["p_value_raw"], 8)
            t["mean_a"] = round(t["mean_a"], 6)
            t["mean_b"] = round(t["mean_b"], 6)
            t["mean_diff_a_minus_b"] = round(t["mean_diff_a_minus_b"], 6)
            pair_rows.append(t)
    else:
        friedman_rows.append({"n_blocks": n_blocks, "chi_square": "", "p_value": "", "kendall_w": ""})

    write_csv(out_dir / "friedman_summary.csv", friedman_rows, list(friedman_rows[0].keys()))
    if pair_rows:
        write_csv(out_dir / "wilcoxon_pairwise_holm.csv", pair_rows, list(pair_rows[0].keys()))

    # Markdown para memoria.
    md = []
    md.append("# Tablas para memoria - rúbrica homogénea 108\n")
    md.append("## Descriptivos por configuración\n")
    md.append("| Configuración | n | Media | DT | Mediana | Q1 | Q3 |\n|---|---:|---:|---:|---:|---:|---:|")
    for r in desc_rows:
        md.append(f"| {r['config_label']} | {r['n']} | {fmt(r['mean'])} | {fmt(r['sd'])} | {fmt(r['median'])} | {fmt(r['q1'])} | {fmt(r['q3'])} |")
    md.append("\n## Friedman\n")
    fr = friedman_rows[0]
    md.append("| Bloques emparejados | Chi-cuadrado | p | Kendall W |\n|---:|---:|---:|---:|")
    md.append(f"| {fr['n_blocks']} | {fmt(float(fr['chi_square']) if fr['chi_square'] != '' else float('nan'))} | {fmt(float(fr['p_value']) if fr['p_value'] != '' else float('nan'))} | {fmt(float(fr['kendall_w']) if fr['kendall_w'] != '' else float('nan'))} |")
    if pair_rows:
        md.append("\n## Comparaciones Wilcoxon con corrección Holm\n")
        md.append("| Comparación | p sin corregir | p Holm | Diferencia media |\n|---|---:|---:|---:|")
        for r in pair_rows:
            md.append(f"| {r['comparison']} | {fmt(r['p_value_raw'])} | {fmt(r['p_value_holm'])} | {fmt(r['mean_diff_a_minus_b'])} |")
    (out_dir / "tables_for_memory.md").write_text("\n".join(md), encoding="utf-8")

    # Texto para pegar.
    complete_msg = "completa" if len(rows) == 108 and n_blocks == 36 else f"parcial ({len(rows)} evaluaciones, {n_blocks} bloques emparejados completos)"
    fr = friedman_rows[0]
    text = []
    text.append(f"La rúbrica automática homogénea se aplicó de forma {complete_msg} sobre la matriz experimental. La comparación emparejada se organizó por escenario y semilla, comparando las tres configuraciones: base, RAG y RAG con revisión.")
    if fr["p_value"] != "":
        text.append(f"El test de Friedman sobre {fr['n_blocks']} bloques emparejados obtuvo χ² = {fmt(float(fr['chi_square']))}, p = {fmt(float(fr['p_value']))} y W de Kendall = {fmt(float(fr['kendall_w']))}. Este resultado indica que, con esta rúbrica y esta muestra, {'no se observan diferencias estadísticamente significativas entre configuraciones' if float(fr['p_value']) >= 0.05 else 'se observan diferencias estadísticamente significativas entre configuraciones'}.")
    text.append("Los resultados deben interpretarse como una evaluación automática y homogénea, útil para ampliar la evidencia cuantitativa del TFM, pero no como sustituto de una revisión humana experta de fidelidad canónica.")
    (out_dir / "texto_para_memoria.txt").write_text("\n\n".join(text), encoding="utf-8")

    print(f"Evaluaciones leídas: {len(rows)}")
    print(f"Bloques emparejados completos: {n_blocks}/36")
    print(f"Archivos generados en: {out_dir}")
    print("- descriptive_by_config.csv")
    print("- descriptive_by_family_config.csv")
    print("- friedman_summary.csv")
    if pair_rows:
        print("- wilcoxon_pairwise_holm.csv")
    print("- tables_for_memory.md")
    print("- texto_para_memoria.txt")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

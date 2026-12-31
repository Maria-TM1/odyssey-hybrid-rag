from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path
import matplotlib.pyplot as plt


def to_float(value: str) -> float:
    return float(str(value).replace(",", "."))


def main() -> None:
    parser = argparse.ArgumentParser(description="Genera tablas y figuras de LudicMetrics para la memoria.")
    parser.add_argument("--input", default="outputs/ludicmetrics_odisea/ludic_scores_sample_12.csv")
    parser.add_argument("--out-dir", default="outputs/ludicmetrics_odisea/figures")
    parser.add_argument("--tables-dir", default="outputs/ludicmetrics_odisea/tables")
    args = parser.parse_args()

    input_path = Path(args.input)
    out_dir = Path(args.out_dir)
    tables_dir = Path(args.tables_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    with input_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    valid = []
    for r in rows:
        if r.get("LPI") and r.get("PCV") and not r.get("error"):
            item = dict(r)
            item["LPI"] = to_float(r["LPI"])
            item["PCV"] = to_float(r["PCV"])
            item["familia"] = r["scenario_id"].split("_")[0]
            valid.append(item)

    fields = ["scenario_id", "familia", "config", "seed", "LPI", "PCV", "PCV_tier"]
    with (tables_dir / "tabla_ludicmetrics_por_escenario.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in valid:
            writer.writerow({k: r[k] for k in fields})

    md_lines = [
        "| Escenario | Familia | Configuración | Semilla | LPI | PCV | PCV tier |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for r in valid:
        md_lines.append(f"| {r['scenario_id']} | {r['familia']} | {r['config']} | {r['seed']} | {r['LPI']:.4f} | {r['PCV']:.1f} | {r['PCV_tier']} |")
    (tables_dir / "tabla_ludicmetrics_por_escenario.md").write_text("\n".join(md_lines), encoding="utf-8")

    familias = ["LOCAL", "LONG", "MULTI"]
    summary_rows = []
    for fam in familias:
        vals = [r for r in valid if r["familia"] == fam]
        summary_rows.append({
            "familia": fam,
            "n": len(vals),
            "LPI_medio": round(statistics.mean(r["LPI"] for r in vals), 4),
            "LPI_min": round(min(r["LPI"] for r in vals), 4),
            "LPI_max": round(max(r["LPI"] for r in vals), 4),
            "PCV_medio": round(statistics.mean(r["PCV"] for r in vals), 2),
            "PCV_min": round(min(r["PCV"] for r in vals), 2),
            "PCV_max": round(max(r["PCV"] for r in vals), 2),
        })

    with (tables_dir / "resumen_ludicmetrics_por_familia.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    pcv_means = [statistics.mean(r["PCV"] for r in valid if r["familia"] == fam) for fam in familias]
    lpi_means = [statistics.mean(r["LPI"] for r in valid if r["familia"] == fam) for fam in familias]

    plt.figure(figsize=(7, 4.5))
    plt.bar(familias, pcv_means)
    plt.title("PCV medio por familia de escenarios")
    plt.xlabel("Familia de escenario")
    plt.ylabel("PCV medio")
    plt.tight_layout()
    plt.savefig(out_dir / "fig_ludicmetrics_pcv_medio_familia.png", dpi=200)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    plt.bar(familias, lpi_means)
    plt.title("LPI medio por familia de escenarios")
    plt.xlabel("Familia de escenario")
    plt.ylabel("LPI medio")
    plt.ylim(0, max(lpi_means) * 1.2)
    plt.tight_layout()
    plt.savefig(out_dir / "fig_ludicmetrics_lpi_medio_familia.png", dpi=200)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    plt.boxplot([[r["LPI"] for r in valid if r["familia"] == fam] for fam in familias], tick_labels=familias)
    plt.title("Distribución de LPI por familia")
    plt.xlabel("Familia de escenario")
    plt.ylabel("LPI")
    plt.tight_layout()
    plt.savefig(out_dir / "fig_ludicmetrics_boxplot_lpi.png", dpi=200)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    plt.boxplot([[r["PCV"] for r in valid if r["familia"] == fam] for fam in familias], tick_labels=familias)
    plt.title("Distribución de PCV por familia")
    plt.xlabel("Familia de escenario")
    plt.ylabel("PCV")
    plt.tight_layout()
    plt.savefig(out_dir / "fig_ludicmetrics_boxplot_pcv.png", dpi=200)
    plt.close()

    print("Tablas guardadas en:", tables_dir)
    print("Figuras guardadas en:", out_dir)


if __name__ == "__main__":
    main()

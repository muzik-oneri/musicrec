#!/usr/bin/env python3
"""Etiket grubu modellerini (train_cnn.py --tags ...) aynı etiketlerde tam (56 etiketli) modelle karşılaştırır.

Her koşu klasöründe seed*/per_tag.csv aranır; etiket başına metrikler seed'ler üzerinden ortalanır (± std).
Test seti iki modelde de aynı olduğundan fark doğrudan yorumlanabilir.

Örnek:
    python src/compare_tag_groups.py --full runs_resnet/resnet34 \
        --group "en iyi 10=runs_top10/resnet34_top10" --group "en kötü 10=runs_bottom10/resnet34_bottom10" \
        --out tag_groups_report
Çıktı: <out>/tag_groups.md ve <out>/tag_groups.csv
"""
import argparse
import csv
from pathlib import Path

import numpy as np

METRICS = [("pr_auc", "PR-AUC"), ("roc_auc", "ROC-AUC"), ("f1", "F1")]


def load_runs(run_dir):
    """{etiket: {metrik: [seed değerleri], 'n_test_pos': int}} ve seed sayısı."""
    files = sorted(Path(run_dir).glob("seed*/per_tag.csv"))
    if not files:
        raise SystemExit(f"{run_dir} altında seed*/per_tag.csv yok")
    out = {}
    for f in files:
        with open(f) as fh:
            for r in csv.DictReader(fh):
                d = out.setdefault(r["tag"], {k: [] for k, _ in METRICS})
                d["n_test_pos"] = int(float(r["n_test_pos"]))
                for k, _ in METRICS:
                    d[k].append(float(r[k]))
    return out, len(files)


def ms(v):
    v = np.asarray(v, dtype=float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", required=True, help="tam modelin koşu klasörü (seed*/per_tag.csv içeren)")
    ap.add_argument("--group", action="append", required=True, help="'ad=klasör', birden çok verilebilir")
    ap.add_argument("--out", default="tag_groups_report")
    args = ap.parse_args()

    full, n_full = load_runs(args.full)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    md = [f"Tam model: `{args.full}` ({n_full} seed). Değerler seed ortalaması ± std; Δ = grup modeli − tam model.", ""]
    rows = []
    summary = []
    for g in args.group:
        name, d = g.split("=", 1)
        grp, n_grp = load_runs(d)
        tags = sorted(grp, key=lambda t: -np.mean(full[t]["pr_auc"]) if t in full else 0)
        md += [f"## {name} (`{d}`, {n_grp} seed)", "",
               "| etiket | test pozitif | PR-AUC tam | PR-AUC grup | Δ PR-AUC | ROC-AUC tam | ROC-AUC grup | F1 tam | F1 grup |",
               "|---|---|---|---|---|---|---|---|---|"]
        macro = {k: ([], []) for k, _ in METRICS}
        for t in tags:
            if t not in full:
                print(f"uyarı: {t} tam modelde yok, atlandı")
                continue
            cells, rec = [], {"group": name, "tag": t, "n_test_pos": grp[t]["n_test_pos"]}
            for k, _ in METRICS:
                (fm, fs), (gm, gs) = ms(full[t][k]), ms(grp[t][k])
                macro[k][0].append(fm), macro[k][1].append(gm)
                rec.update({f"{k}_full": round(fm, 4), f"{k}_full_std": round(fs, 4),
                            f"{k}_group": round(gm, 4), f"{k}_group_std": round(gs, 4)})
                if k == "pr_auc":
                    cells += [f"{fm:.4f} ± {fs:.4f}", f"{gm:.4f} ± {gs:.4f}", f"{gm - fm:+.4f}"]
                else:
                    cells += [f"{fm:.4f}", f"{gm:.4f}"]
            rows.append(rec)
            md.append(f"| {t} | {grp[t]['n_test_pos']} | " + " | ".join(cells) + " |")
        m = {k: (np.mean(a), np.mean(b)) for k, (a, b) in macro.items()}
        md.append(f"| **macro** | | **{m['pr_auc'][0]:.4f}** | **{m['pr_auc'][1]:.4f}** | "
                  f"**{m['pr_auc'][1] - m['pr_auc'][0]:+.4f}** | {m['roc_auc'][0]:.4f} | {m['roc_auc'][1]:.4f} | "
                  f"{m['f1'][0]:.4f} | {m['f1'][1]:.4f} |")
        md.append("")
        summary.append((name, m))
    md += ["## Özet (grup içi macro)", "", "| grup | PR-AUC tam | PR-AUC grup | Δ | ROC-AUC tam | ROC-AUC grup | F1 tam | F1 grup |",
           "|---|---|---|---|---|---|---|---|"]
    for name, m in summary:
        md.append(f"| {name} | {m['pr_auc'][0]:.4f} | {m['pr_auc'][1]:.4f} | {m['pr_auc'][1] - m['pr_auc'][0]:+.4f} | "
                  f"{m['roc_auc'][0]:.4f} | {m['roc_auc'][1]:.4f} | {m['f1'][0]:.4f} | {m['f1'][1]:.4f} |")
    (out / "tag_groups.md").write_text("\n".join(md) + "\n")
    with open(out / "tag_groups.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\n".join(md))


if __name__ == "__main__":
    main()

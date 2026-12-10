#!/usr/bin/env python3
"""Experimentos del tercer parcial: 6 configuraciones del AG y 3 presupuestos de
búsqueda aleatoria, 30 semillas (101 a 130). También actúa como generador de datos."""
import csv
import json
import math
import os
import platform
import statistics as st

from scipy import stats

from ga import exhaustive_search, random_search, run_ga

CONFIGS = {
    "C1": dict(pop_size=50, p_cross=0.8, p_mut=0.01),
    "C2": dict(pop_size=20, p_cross=0.8, p_mut=0.01),
    "C3": dict(pop_size=100, p_cross=0.8, p_mut=0.01),
    "C4": dict(pop_size=50, p_cross=0.8, p_mut=0.001),
    "C5": dict(pop_size=50, p_cross=0.8, p_mut=0.10),
    "C6": dict(pop_size=50, p_cross=0.5, p_mut=0.01),
}
BASELINES = {"BA-20": 20, "BA-50": 50, "BA-100": 100}  # presupuesto = N x 101
BASE_OF = {"C1": "BA-50", "C2": "BA-20", "C3": "BA-100",
           "C4": "BA-50", "C5": "BA-50", "C6": "BA-50"}
SEEDS = list(range(101, 131))
TARGET = 2.8502


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0, mid - half), min(1, mid + half)


def a12(a, b):
    """Tamaño del efecto de Vargha-Delaney: P(a > b) + 0.5 P(a = b)."""
    return sum((x > y) + 0.5 * (x == y) for x in a for y in b) / (len(a) * len(b))


def holm(pvalues):
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def main():
    os.makedirs("resultados", exist_ok=True)
    opt_x, opt_f = exhaustive_search({})
    data, rows = {}, []
    for name, params in CONFIGS.items():
        data[name] = [run_ga({**params, "seed": s}) for s in SEEDS]
    for name, pop in BASELINES.items():
        data[name] = [random_search({"pop_size": pop, "seed": s}) for s in SEEDS]

    summary = {}
    for name, runs in data.items():
        best = [r["best_fitness"] for r in runs]
        ga_run = name in CONFIGS
        pop = CONFIGS[name]["pop_size"] if ga_run else BASELINES[name]
        evals = []
        for seed, r in zip(SEEDS, runs):
            hit = next((g for g, v in enumerate(r["hist_best"]) if v >= TARGET), None)
            to_target = None if hit is None else pop * (hit + 1)
            if to_target:
                evals.append(to_target)
            rows.append({
                "config": name, "semilla": seed, "mejor_x": r["best_x"],
                "mejor_aptitud": r["best_fitness"],
                "aptitud_media_final": r.get("final_mean", r.get("mean_fitness")),
                "tiempo_s": r["time_s"], "gen_convergencia": r.get("stab_generation", ""),
                "diversidad_final": r.get("final_diversity", ""),
                "evaluaciones_hasta_objetivo": to_target or ""})
        k = sum(v >= TARGET for v in best)
        summary[name] = {
            "n": len(best), "media": st.fmean(best), "desv": st.stdev(best),
            "mediana": st.median(best), "min": min(best), "max": max(best),
            "exitos": k, "ic95": wilson(k, len(best)),
            "tiempo": st.fmean(r["time_s"] for r in runs),
            "media_final": st.fmean(r.get("final_mean", r.get("mean_fitness")) for r in runs),
            "gen_conv": st.fmean(r["stab_generation"] for r in runs) if ga_run else None,
            "diversidad": st.fmean(r["final_diversity"] for r in runs) if ga_run else None,
            "evals_mediana": st.median(evals) if evals else None}

    with open("resultados/corridas.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    values = {n: [r["best_fitness"] for r in data[n]] for n in data}
    h, p = stats.kruskal(*[values[c] for c in CONFIGS])
    pairs = [(c, BASE_OF[c]) for c in CONFIGS] + [(c, "C1") for c in CONFIGS if c != "C1"]
    tests = []
    for a, b in pairs:
        u = stats.mannwhitneyu(values[a], values[b], alternative="two-sided")
        ka, kb = summary[a]["exitos"], summary[b]["exitos"]
        fisher = stats.fisher_exact([[ka, 30 - ka], [kb, 30 - kb]])
        tests.append({"a": a, "b": b, "U": float(u.statistic), "p": float(u.pvalue),
                      "A12": a12(values[a], values[b]), "p_fisher": float(fisher.pvalue)})
    for t, adj, adj_f in zip(tests, holm([t["p"] for t in tests]),
                             holm([t["p_fisher"] for t in tests])):
        t["p_holm"], t["p_fisher_holm"] = adj, adj_f

    singles = {}
    for label, cfg in [("E1", dict(seed=42)),
                       ("E2", {**CONFIGS["C3"], "seed": 101}),
                       ("E3", {**CONFIGS["C5"], "seed": 101})]:
        singles[label] = run_ga(cfg)

    with open("resultados/resumen.json", "w", encoding="utf-8") as fh:
        json.dump({"optimo": [opt_x, opt_f], "resumen": summary, "kruskal": [h, p],
                   "pruebas": tests, "corridas_ejemplo": singles,
                   "curvas": {n: [[st.fmean(v) for v in zip(*[r[key] for r in data[n]])]
                                  for key in (["hist_best", "hist_div"] if n in CONFIGS
                                              else ["hist_best"])] for n in data},
                   "entorno": {"python": platform.python_version(),
                               "sistema": platform.system()}}, fh, indent=1)

    for n, s in summary.items():
        print(f"{n:7s} media={s['media']:.6f} desv={s['desv']:.6f} min={s['min']:.4f} "
              f"éxitos={s['exitos']}/30 IC95={s['ic95'][0]:.2f}-{s['ic95'][1]:.2f} "
              f"conv={s['gen_conv']} div={s['diversidad']} evals={s['evals_mediana']} "
              f"t={s['tiempo']:.4f} mediaFinal={s['media_final']:.4f}")
    print(f"Kruskal-Wallis H={h:.3f} p={p:.3g}")
    for t in tests:
        print(f"{t['a']} vs {t['b']}: U={t['U']:.0f} p_holm={t['p_holm']:.3g} "
              f"A12={t['A12']:.3f} fisher_holm={t['p_fisher_holm']:.3g}")
    # Prueba exploratoria de mejora, definida DESPUÉS de ver C1-C6: pm = 1/L
    extra = [run_ga({"p_mut": 1 / 22, "seed": s}) for s in SEEDS]
    best = [r["best_fitness"] for r in extra]
    c7 = {"p_mut": 1 / 22, "media": st.fmean(best), "desv": st.stdev(best), "min": min(best),
          "exitos": sum(v >= TARGET for v in best),
          "gen_conv": st.fmean(r["stab_generation"] for r in extra),
          "diversidad": st.fmean(r["final_diversity"] for r in extra),
          "media_final": st.fmean(r["final_mean"] for r in extra),
          "tiempo": st.fmean(r["time_s"] for r in extra)}
    with open("resultados/exploratorio_C7.json", "w", encoding="utf-8") as fh:
        json.dump(c7, fh, indent=1)
    print("C7", c7)
    for label, r in singles.items():
        print(label, r["best_chromosome"], f"{r['best_x']:.6f} {r['best_fitness']:.6f} "
              f"{r['final_mean']:.4f} {r['time_s']:.4f} {r['stab_generation']} "
              f"{r['final_diversity']:.3f}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Algoritmo genético binario para maximizar f(x) = x*sin(10*pi*x) + 1 en [-1, 2].

Base: ga.py del segundo parcial (operadores y orden de uso de números aleatorios
sin cambios, por lo que la semilla 42 reproduce el resultado anterior).
Tercer parcial: validación de parámetros, manejo de errores, retrollamada para
monitoreo en tiempo real y línea base de búsqueda aleatoria.

Uso:
  python ga.py                     ejecuta con config.json
  python ga.py --config otro.json  usa otro archivo
  python ga.py --menu              menú interactivo
  python ga.py --seed 7 --no-plot  sobrescribe parámetros
  python gui.py                    interfaz gráfica
"""
import argparse
import json
import math
import os
import random
import statistics
import sys
import time

DEFAULTS = {
    "pop_size": 50,      # tamaño de la población
    "generations": 100,  # criterio de paro: número de generaciones
    "p_cross": 0.8,      # probabilidad de cruce por pareja
    "p_mut": 0.01,       # probabilidad de mutación por bit
    "seed": 42,          # semilla aleatoria
    "n_bits": 22,        # longitud del cromosoma
    "tournament_k": 3,   # tamaño del torneo
    "n_elite": 1,        # individuos élite
    "lower": -1.0,       # límite inferior del dominio
    "upper": 2.0,        # límite superior del dominio
}


class ConfigError(ValueError):
    """Error de configuración con un mensaje comprensible para el usuario."""


def validate_config(cfg):
    """Completa los valores por defecto y comprueba tipos y rangos."""
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise ConfigError("Parámetros desconocidos: " + ", ".join(sorted(unknown)))
    cfg = {**DEFAULTS, **cfg}
    for key, default in DEFAULTS.items():
        value = cfg[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{key} debe ser numérico (se recibió {value!r}).")
        if not math.isfinite(value):
            raise ConfigError(f"{key} debe ser un número finito.")
        if isinstance(default, int) and not isinstance(value, int):
            raise ConfigError(f"{key} debe ser un número entero.")
    rules = [
        (2 <= cfg["pop_size"] <= 10000, "pop_size debe estar entre 2 y 10000."),
        (1 <= cfg["generations"] <= 100000, "generations debe estar entre 1 y 100000."),
        (0 <= cfg["p_cross"] <= 1, "p_cross debe estar entre 0 y 1."),
        (0 <= cfg["p_mut"] <= 1, "p_mut debe estar entre 0 y 1."),
        (2 <= cfg["n_bits"] <= 52, "n_bits debe estar entre 2 y 52."),
        (1 <= cfg["tournament_k"] <= cfg["pop_size"], "tournament_k debe estar entre 1 y pop_size."),
        (0 <= cfg["n_elite"] < cfg["pop_size"], "n_elite debe ser menor que pop_size."),
        (cfg["lower"] < cfg["upper"], "lower debe ser menor que upper."),
    ]
    for ok, message in rules:
        if not ok:
            raise ConfigError(message)
    return cfg


# ---------------------------------------------------------------- problema
def decode(bits, lower, upper):
    """Convierte una lista de bits en un número real dentro de [lower, upper]."""
    value = int("".join(map(str, bits)), 2)
    return lower + value * (upper - lower) / (2 ** len(bits) - 1)


def objective(x):
    """Función objetivo a maximizar."""
    return x * math.sin(10 * math.pi * x) + 1


def fitness(bits, cfg):
    """Aptitud = valor de la función objetivo en el fenotipo decodificado."""
    return objective(decode(bits, cfg["lower"], cfg["upper"]))


# ---------------------------------------------------------------- operadores
def init_population(cfg, rng):
    return [[rng.randint(0, 1) for _ in range(cfg["n_bits"])]
            for _ in range(cfg["pop_size"])]


def tournament_selection(pop, fits, k, rng):
    """Elige k individuos distintos al azar y copia el de mayor aptitud."""
    idx = rng.sample(range(len(pop)), k)
    winner = max(idx, key=lambda i: fits[i])
    return pop[winner][:]


def one_point_crossover(p1, p2, p_cross, rng):
    """Cruce de un punto con probabilidad p_cross; si no, copia a los padres."""
    if rng.random() < p_cross:
        point = rng.randint(1, len(p1) - 1)
        return p1[:point] + p2[point:], p2[:point] + p1[point:]
    return p1[:], p2[:]


def bitflip_mutation(ind, p_mut, rng):
    """Invierte cada bit con probabilidad p_mut."""
    return [1 - b if rng.random() < p_mut else b for b in ind]


def diversity(pop):
    """Promedio por locus de 4p(1-p): 1 = máxima diversidad, 0 = clones."""
    n, n_bits = len(pop), len(pop[0])
    total = 0.0
    for j in range(n_bits):
        p = sum(ind[j] for ind in pop) / n
        total += 4 * p * (1 - p)
    return total / n_bits


# ---------------------------------------------------------------- ciclo evolutivo
def run_ga(cfg, verbose=False, on_generation=None):
    """Ejecuta el algoritmo genético.

    on_generation(info) se llama en cada generación; si devuelve False, se detiene.
    """
    cfg = validate_config(cfg)
    rng = random.Random(cfg["seed"])
    t0 = time.perf_counter()
    pop = init_population(cfg, rng)
    fits = [fitness(ind, cfg) for ind in pop]
    hist_best, hist_mean, hist_div = [], [], []
    best_ind, best_fit = None, -float("inf")

    for gen in range(cfg["generations"] + 1):
        i_best = max(range(len(pop)), key=lambda i: fits[i])
        if fits[i_best] > best_fit:
            best_fit, best_ind = fits[i_best], pop[i_best][:]
        hist_best.append(best_fit)
        hist_mean.append(statistics.fmean(fits))
        hist_div.append(diversity(pop))
        if verbose and (gen % 10 == 0 or gen == cfg["generations"]):
            print(f"Gen {gen:3d} | mejor = {best_fit:.6f} | "
                  f"media = {hist_mean[-1]:.4f} | diversidad = {hist_div[-1]:.3f}")
        if on_generation is not None and on_generation({
                "gen": gen, "best": best_fit, "mean": hist_mean[-1],
                "div": hist_div[-1], "best_x": decode(best_ind, cfg["lower"], cfg["upper"]),
                "xs": [decode(i, cfg["lower"], cfg["upper"]) for i in pop],
                "fits": fits[:]}) is False:
            break
        if gen == cfg["generations"]:
            break

        order = sorted(range(len(pop)), key=lambda i: fits[i], reverse=True)
        new_pop = [pop[i][:] for i in order[:cfg["n_elite"]]]
        while len(new_pop) < cfg["pop_size"]:
            p1 = tournament_selection(pop, fits, cfg["tournament_k"], rng)
            p2 = tournament_selection(pop, fits, cfg["tournament_k"], rng)
            c1, c2 = one_point_crossover(p1, p2, cfg["p_cross"], rng)
            new_pop.append(bitflip_mutation(c1, cfg["p_mut"], rng))
            if len(new_pop) < cfg["pop_size"]:
                new_pop.append(bitflip_mutation(c2, cfg["p_mut"], rng))
        pop = new_pop
        fits = [fitness(ind, cfg) for ind in pop]

    elapsed = time.perf_counter() - t0
    stab_gen = next(g for g, v in enumerate(hist_best) if v >= best_fit - 1e-9)
    return {
        "best_fitness": best_fit,
        "best_x": decode(best_ind, cfg["lower"], cfg["upper"]),
        "best_chromosome": "".join(map(str, best_ind)),
        "stab_generation": stab_gen, "time_s": elapsed,
        "hist_best": hist_best, "hist_mean": hist_mean, "hist_div": hist_div,
        "final_diversity": hist_div[-1], "final_mean": hist_mean[-1], "config": cfg,
    }


# ---------------------------------------------------------------- referencias
def random_search(cfg):
    """Línea base sin evolución: mismas evaluaciones, codificación y semilla."""
    cfg = validate_config(cfg)
    rng = random.Random(cfg["seed"])
    budget = cfg["pop_size"] * (cfg["generations"] + 1)
    best_fit, best_ind, total, hist_best = -float("inf"), None, 0.0, []
    t0 = time.perf_counter()
    for n in range(1, budget + 1):
        ind = [rng.randint(0, 1) for _ in range(cfg["n_bits"])]
        fit = fitness(ind, cfg)
        total += fit
        if fit > best_fit:
            best_fit, best_ind = fit, ind
        if n % cfg["pop_size"] == 0:
            hist_best.append(best_fit)
    return {
        "best_fitness": best_fit,
        "best_x": decode(best_ind, cfg["lower"], cfg["upper"]),
        "mean_fitness": total / budget, "evaluations": budget,
        "hist_best": hist_best, "time_s": time.perf_counter() - t0,
    }


def exhaustive_search(cfg):
    """Evalúa las 2^n_bits codificaciones (solo viable en espacios pequeños)."""
    cfg = validate_config(cfg)
    if cfg["n_bits"] > 24:
        raise ConfigError("La búsqueda exhaustiva se limita a n_bits <= 24.")
    n = 2 ** cfg["n_bits"]
    try:
        import numpy as np
    except ImportError:
        step = (cfg["upper"] - cfg["lower"]) / (n - 1)
        x = max((cfg["lower"] + v * step for v in range(n)), key=objective)
        return x, objective(x)
    x = cfg["lower"] + np.arange(n) * (cfg["upper"] - cfg["lower"]) / (n - 1)
    f = x * np.sin(10 * np.pi * x) + 1
    i = int(np.argmax(f))
    return float(x[i]), float(f[i])


# ---------------------------------------------------------------- interfaz de consola
def load_config(path, required=False):
    """Lee un archivo JSON; informa de forma clara si falta o está mal escrito."""
    if not os.path.exists(path):
        if required:
            raise ConfigError(f"No existe el archivo de configuración: {path}")
        return dict(DEFAULTS)
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ConfigError(f"No se pudo leer {path}: {error}") from error
    if not isinstance(data, dict):
        raise ConfigError(f"{path} debe contener un objeto JSON.")
    return validate_config(data)


def interactive_menu(cfg):
    editable = ["pop_size", "generations", "p_cross", "p_mut", "seed"]
    while True:
        print("\n=== MENÚ DE PARÁMETROS ===")
        for i, key in enumerate(editable, 1):
            print(f" {i}. {key:12s} = {cfg[key]}")
        print(" 6. Ejecutar   0. Salir")
        op = input("Opción: ").strip()
        if op == "0":
            raise SystemExit
        if op == "6":
            return cfg
        if op in {"1", "2", "3", "4", "5"}:
            key = editable[int(op) - 1]
            raw = input(f"Nuevo valor de {key}: ").strip()
            try:
                cfg = validate_config({**cfg, key: type(DEFAULTS[key])(raw)})
            except ValueError as error:
                print("Valor rechazado:", error)
        else:
            print("Opción no válida.")


def plot_convergence(result, path="convergencia.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(7, 4))
    plt.plot(result["hist_best"], label="Mejor aptitud acumulada")
    plt.plot(result["hist_mean"], label="Aptitud media", alpha=0.7)
    plt.xlabel("Generación")
    plt.ylabel("Aptitud f(x)")
    plt.title("Convergencia del algoritmo genético")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def main():
    ap = argparse.ArgumentParser(description="AG: max x*sin(10*pi*x)+1 en [-1,2]")
    ap.add_argument("--config")
    ap.add_argument("--menu", action="store_true")
    ap.add_argument("--no-plot", action="store_true")
    for k in ["pop_size", "generations", "seed"]:
        ap.add_argument("--" + k.replace("_", "-"), type=int)
    for k in ["p_cross", "p_mut"]:
        ap.add_argument("--" + k.replace("_", "-"), type=float)
    args = ap.parse_args()
    try:
        cfg = load_config(args.config or "config.json", required=bool(args.config))
        for k in ["pop_size", "generations", "seed", "p_cross", "p_mut"]:
            if getattr(args, k) is not None:
                cfg[k] = getattr(args, k)
        cfg = validate_config(cfg)
        if args.menu:
            cfg = interactive_menu(cfg)
        print("Parámetros:", json.dumps(cfg, ensure_ascii=False))
        res = run_ga(cfg, verbose=True)
        print("\n=== REPORTE DEL MEJOR INDIVIDUO ===")
        print(f"Cromosoma : {res['best_chromosome']}")
        print(f"x : {res['best_x']:.6f}")
        print(f"f(x) : {res['best_fitness']:.6f}")
        print(f"Generación de estabilización: {res['stab_generation']}")
        print(f"Tiempo de ejecución: {res['time_s']:.4f} s")
        if cfg["n_bits"] <= 24:
            xb, fb = exhaustive_search(cfg)
            print("\n=== VALIDACIÓN (búsqueda exhaustiva) ===")
            print(f"Óptimo exhaustivo: x = {xb:.6f}, f(x) = {fb:.6f}")
            print(f"Error absoluto del AG: {abs(fb - res['best_fitness']):.2e}")
        if not args.no_plot:
            plot_convergence(res)
            print("Gráfica guardada en convergencia.png")
    except ConfigError as error:
        print("Error de configuración:", error, file=sys.stderr)
        raise SystemExit(2)
    except (KeyboardInterrupt, EOFError):
        print("\nEjecución cancelada por el usuario.", file=sys.stderr)
        raise SystemExit(130)
    except ImportError as error:
        print("Falta una biblioteca:", error, "(pip install -r requirements.txt)", file=sys.stderr)
        raise SystemExit(1)
    except OSError as error:
        print("No se pudo escribir un archivo:", error, file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()

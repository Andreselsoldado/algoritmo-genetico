#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Interfaz gráfica (Tkinter + Matplotlib) con monitoreo en tiempo real del AG."""
import csv
import json
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

import ga

FIELDS = [("pop_size", "Tamaño de población", int), ("generations", "Generaciones", int),
          ("p_cross", "Prob. de cruce", float), ("p_mut", "Prob. de mutación", float),
          ("seed", "Semilla", int), ("tournament_k", "Tamaño de torneo", int),
          ("n_elite", "Individuos élite", int), ("n_bits", "Bits del cromosoma", int)]


class App:
    def __init__(self, root):
        self.root = root
        self.stop = False
        self.closed = False
        self.running = False
        self.result = None
        self.hook = None  # usado solo para generar las capturas de evidencia
        root.title("Algoritmo genético: f(x) = x·sen(10πx) + 1 en [−1, 2]")
        root.geometry("1180x760")
        root.protocol("WM_DELETE_WINDOW", self.close)

        side = ttk.Frame(root, padding=10)
        side.pack(side="left", fill="y")
        ttk.Label(side, text="Parámetros", font=("DejaVu Sans", 11, "bold")).pack(anchor="w")
        self.vars = {}
        for key, label, _ in FIELDS:
            ttk.Label(side, text=label).pack(anchor="w", pady=(6, 0))
            self.vars[key] = tk.StringVar(value=str(ga.DEFAULTS[key]))
            ttk.Entry(side, textvariable=self.vars[key], width=22).pack(anchor="w")
        ttk.Label(side, text="Pausa por generación (ms)").pack(anchor="w", pady=(6, 0))
        self.delay = tk.IntVar(value=20)
        tk.Scale(side, from_=0, to=300, orient="horizontal", variable=self.delay,
                 length=160).pack(anchor="w")
        self.buttons = {}
        for name, command in [("Ejecutar", self.run), ("Detener", self.request_stop),
                              ("Cargar configuración", self.load),
                              ("Guardar configuración", self.save),
                              ("Exportar historial CSV", self.export)]:
            button = ttk.Button(side, text=name, command=command, width=24)
            button.pack(pady=3)
            self.buttons[name] = button

        main = ttk.Frame(root, padding=6)
        main.pack(side="right", fill="both", expand=True)
        self.status = tk.StringVar(value="Listo.")
        ttk.Label(main, textvariable=self.status, font=("DejaVu Sans Mono", 10),
                  justify="left").pack(anchor="w", pady=(0, 4))
        self.fig = Figure(figsize=(9, 7), dpi=100)
        grid = self.fig.add_gridspec(2, 2)
        self.ax_pop = self.fig.add_subplot(grid[0, :])
        self.ax_fit = self.fig.add_subplot(grid[1, 0])
        self.ax_div = self.fig.add_subplot(grid[1, 1])
        self.canvas = FigureCanvasTkAgg(self.fig, master=main)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.reset_plots(ga.DEFAULTS)

    def reset_plots(self, cfg):
        for ax in (self.ax_pop, self.ax_fit, self.ax_div):
            ax.clear()
            ax.grid(alpha=0.3)
        x = np.linspace(cfg["lower"], cfg["upper"], 1500)
        self.ax_pop.plot(x, x * np.sin(10 * np.pi * x) + 1, lw=0.8, color="0.5")
        self.ax_pop.set_title("Población sobre la función objetivo")
        self.dots = self.ax_pop.scatter([], [], s=18, color="C1", zorder=3)
        self.best_line, = self.ax_fit.plot([], [], label="Mejor")
        self.mean_line, = self.ax_fit.plot([], [], label="Media")
        self.ax_fit.set_title("Aptitud")
        self.ax_fit.set_xlabel("Generación")
        self.ax_fit.legend(loc="lower right")
        self.div_line, = self.ax_div.plot([], [], color="C2")
        self.ax_div.set_title("Diversidad genotípica")
        self.ax_div.set_xlabel("Generación")
        self.fig.tight_layout()
        self.canvas.draw()

    def read_config(self):
        cfg = {}
        for key, label, kind in FIELDS:
            raw = self.vars[key].get().strip()
            try:
                cfg[key] = kind(raw)
            except ValueError:
                kind_name = "un entero" if kind is int else "un número"
                raise ga.ConfigError(f"«{label}» debe ser {kind_name}; se escribió «{raw}».")
        return ga.validate_config(cfg)

    def run(self):
        if self.running:
            return
        try:
            cfg = self.read_config()
        except ga.ConfigError as error:
            self.status.set(f"Error: {error}")
            messagebox.showerror("Configuración no válida", str(error))
            return
        self.running, self.stop, self.history = True, False, []
        self.buttons["Ejecutar"].state(["disabled"])
        self.reset_plots(cfg)
        try:
            self.result = ga.run_ga(cfg, on_generation=self.update_view)
            if not self.closed:
                r = self.result
                state = "Detenido por el usuario." if self.stop else "Ejecución terminada."
                self.status.set(
                    f"{state}\nCromosoma: {r['best_chromosome']}\n"
                    f"x = {r['best_x']:.6f}   f(x) = {r['best_fitness']:.6f}   "
                    f"estabilización: gen. {r['stab_generation']}   "
                    f"tiempo con visualización: {r['time_s']:.2f} s")
        except Exception as error:  # la ventana no debe cerrarse por un fallo
            if not self.closed:
                self.status.set(f"Error durante la ejecución: {error}")
                messagebox.showerror("Error", str(error))
        finally:
            self.running = False
            if self.closed:
                self.root.destroy()
            else:
                self.buttons["Ejecutar"].state(["!disabled"])

    def update_view(self, info):
        if self.closed:
            return False
        self.history.append((info["gen"], info["best"], info["mean"], info["div"]))
        gens, best, mean, div = zip(*self.history)
        self.dots.set_offsets(np.column_stack([info["xs"], info["fits"]]))
        self.best_line.set_data(gens, best)
        self.mean_line.set_data(gens, mean)
        self.div_line.set_data(gens, div)
        for ax in (self.ax_fit, self.ax_div):
            ax.relim()
            ax.autoscale_view()
        self.status.set(
            f"Generación {info['gen']}\nMejor x = {info['best_x']:.6f}   "
            f"f(x) = {info['best']:.6f}\nAptitud media = {info['mean']:.4f}   "
            f"diversidad = {info['div']:.3f}")
        self.canvas.draw()
        self.root.update()
        if self.hook:
            self.hook(info["gen"])
        if self.delay.get():
            time.sleep(self.delay.get() / 1000)
        return not (self.stop or self.closed)

    def request_stop(self):
        self.stop = True

    def close(self):
        if self.running:
            self.closed = self.stop = True
        else:
            self.root.destroy()

    def load(self):
        path = filedialog.askopenfilename(filetypes=[("JSON", "*.json")])
        if not path:
            return
        try:
            cfg = ga.load_config(path, required=True)
        except ga.ConfigError as error:
            messagebox.showerror("Archivo no válido", str(error))
            return
        for key, var in self.vars.items():
            var.set(str(cfg[key]))
        self.status.set(f"Configuración cargada: {path}")

    def save(self):
        try:
            cfg = self.read_config()
            path = filedialog.asksaveasfilename(defaultextension=".json")
            if path:
                with open(path, "w", encoding="utf-8") as fh:
                    json.dump(cfg, fh, indent=2)
        except (ga.ConfigError, OSError) as error:
            messagebox.showerror("No se pudo guardar", str(error))

    def export(self):
        if not self.result:
            messagebox.showinfo("Sin datos", "Primero ejecute el algoritmo.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv")
        if not path:
            return
        try:
            with open(path, "w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(["generacion", "mejor", "media", "diversidad"])
                writer.writerows(self.history)
        except OSError as error:
            messagebox.showerror("No se pudo exportar", str(error))


def main():
    try:
        root = tk.Tk()
    except tk.TclError as error:
        raise SystemExit(f"No hay entorno gráfico disponible: {error}")
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()

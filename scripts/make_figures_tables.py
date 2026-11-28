#!/usr/bin/env python3
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from src.data import ARTIFACTS, DATASETS, ROOT, write_json
from src.objectives import synthetic_problems
from src.solvers import SOLVERS, Settings, synthetic_spectral_factor

FIG = ROOT / "report" / "figures"
TABLE = ROOT / "report" / "tables"
DATA_NAMES = {"beaver": "BeaverTails", "safeguard": "Safe-Guard"}
from src.plot_style import WIDTH, panel, solver_legend, solver_style, style_context, subplots


def get(path):
    return json.loads(path.read_text())


def group(runs, *fields):
    result = defaultdict(list)
    for run in runs:
        result[tuple(run[field] for field in fields)].append(run)
    return result


def stats(values):
    series = np.array([value for value in values if value is not None], dtype=float)
    if not len(series):
        return None
    return {"mean": float(series.mean()), "std": float(series.std(ddof=1)) if len(series) > 1 else 0.0,
            "n": len(series)}


def history_stat(runs, key):
    return stats(run["history"][-1].get(key) for run in runs if run["status"] == "ok")


def run_stat(runs, key):
    return stats(run.get(key) for run in runs if run["status"] == "ok")


def eval_stat(runs, key):
    return stats(run["test"].get(key) for run in runs if "test" in run)


def trace(ax, runs, metric, time_axis=False):
    if not runs:
        return
    method = runs[0]["solver"]
    aligned = defaultdict(list)
    for run in runs:
        for row in run["history"]:
            if metric in row:
                aligned[row["nge"]].append(row)
    if not aligned:
        return
    x, median, low, high = [], [], [], []
    floor = 1e-30 if metric == "distance" else 1e-16
    for nge, rows in sorted(aligned.items()):
        x.append(np.median([row["optimizer_seconds"] for row in rows]) if time_axis else nge)
        values = np.maximum([row[metric] for row in rows], floor)
        a, b, c = np.quantile(values, [.25, .5, .75])
        low.append(a)
        median.append(b)
        high.append(c)
    st = solver_style(method)
    ax.plot(x, median, label=method, markevery=max(1, len(x) // 7), **st)
    ax.fill_between(x, low, high, color=st["color"], linewidth=0, alpha=.13, zorder=2)
    ax.set_yscale("log")


def traces(ax, runs, metric, time_axis=False):
    by = group(runs, "solver")
    for solver in SOLVERS:
        trace(ax, by.get((solver,), []), metric, time_axis)


def save_pdf(name, figures):
    path = FIG / name
    temporary = path.with_suffix(".tmp.pdf")
    with PdfPages(temporary, metadata={"Creator": "COMP 6704 experimental suite"}) as pdf:
        for fig in figures:
            fig.canvas.draw()
            bounds = fig.get_tightbbox(fig.canvas.get_renderer())
            assert bounds.x0 >= -.02 and bounds.y0 >= -.02, bounds
            assert bounds.x1 <= fig.get_figwidth() + .02, bounds
            assert bounds.y1 <= fig.get_figheight() + .02, bounds
            pdf.savefig(fig)
            plt.close(fig)
    temporary.replace(path)


def synthetic_figure(rows):
    fig, axes = subplots(1, 2, 3.15)
    for row in rows:
        if row["kind"] == "bilinear" and row["seed"] == 0:
            points = np.array(row["trajectory"][:36])
            axes[0].plot(*points.T, markevery=6, **solver_style(row["solver"]))
    axes[0].plot(0, 0, color="black", marker="+", ms=4)
    axes[0].set(xlabel="$x$", ylabel="$y$", aspect="equal")
    panel(axes[0], 0, "Bilinear phase, first 35 steps")
    traces(axes[1], [row for row in rows if row["kind"] == "scsc"], "distance")
    panel(axes[1], 1, "Ill-conditioned SCSC")
    axes[1].set(xlabel="Optimizer NGE", ylabel=r"$\|z_k-z^\star\|_2$")
    solver_legend(fig, title="SCSC median and IQR · 5 paired seeds")
    save_pdf("fig1_synthetic_phase_and_scsc.pdf", [fig])


def dro_figure(rows):
    fig, axes = subplots(2, 2, 3.55, sharex=True, sharey="row")
    for i, (data, ax) in enumerate(zip(tuple(DATASETS) * 2, axes.flat)):
        metric = "gap_upper" if i < 2 else "normalized_residual"
        traces(ax, [r for r in rows if r["dataset"] == data and r["kind"] == "dro"], metric)
        panel(ax, i, DATA_NAMES[data])
        if i % 2 == 0:
            ax.set_ylabel("Certified gap upper bound" if i < 2 else "Normalized VI residual")
        if i >= 2:
            ax.set_xlabel("Optimizer NGE")
    solver_legend(fig)
    save_pdf("fig2_dro_convergence.pdf", [fig])


def adv_figure(rows, radii):
    fig, axes = subplots(2, 2, 3.75, sharex="row")
    axes[0, 1].sharey(axes[0, 0])
    for i, regime in enumerate(("nc", "sc")):
        ax = axes[0, i]
        chosen = [r for r in rows if r["dataset"] == "safeguard" and
                  r["kind"] == "mlp" and r["regime"] == regime]
        traces(ax, chosen, "residual")
        panel(ax, i, "Safe-Guard, " + (r"$\mu=0$" if regime == "nc" else "certified SC"))
        ax.set_xlabel("Optimizer NGE")
    axes[0, 0].set_ylabel("VI residual")
    for i, data in enumerate(DATASETS):
        ax = axes[1, i]
        for method in (*SOLVERS, "ERM"):
            fits = [r["test"]["robust_auc_by_radius"] for r in rows if r["dataset"] == data
                    and r["kind"] == "mlp" and r["solver"] == method and
                    r["regime"] == ("erm" if method == "ERM" else "sc") and "test" in r]
            values = [stats(fit[str(radius)] for fit in fits) for radius in radii]
            means = np.array([v["mean"] for v in values])
            sd = np.array([v["std"] for v in values])
            ax.errorbar(radii, means, yerr=[means - np.maximum(0., means - sd),
                                            np.minimum(1., means + sd) - means],
                        capsize=1.5, **solver_style(method))
        panel(ax, i + 2, DATA_NAMES[data] + " MLP, SC vs ERM")
        ax.set(xlabel="Test radius", xticks=radii, xticklabels=[f"{r:g}" for r in radii])
    axes[1, 0].set_ylabel("PGD-20 robust ROC–AUC")
    axes[1, 0].set_ylim(0, 1.01)
    safeguard_lower = min(line.get_ydata().min() for line in axes[1, 1].get_lines())
    axes[1, 1].set_ylim(min(.75, float(safeguard_lower) - .015), 1.01)
    solver_legend(fig, (*SOLVERS, "ERM"))
    save_pdf("fig3_adv_guardrail.pdf", [fig])


def heatmap_stat(row):
    metric = "gap_upper" if row["kind"] == "dro" else "normalized_residual"
    first, last = row["history"][0][metric], row["history"][-1][metric]
    good = row["status"] == "ok" and last <= 0.1 * first
    return last if row["status"] == "ok" else None, good


def heatmap_figure(rows, config):
    solvers = [solver for solver in SOLVERS if solver != "Alt-GDA"]
    by = group(rows, "kind", "solver")
    def ratio(row):
        metric = "gap_upper" if row["kind"] == "dro" else "normalized_residual"
        return math.log10(max(row["history"][-1][metric], 1e-16) / row["history"][0][metric])

    extent = max(1, math.ceil(max(abs(ratio(r)) for r in rows if r["status"] == "ok")))
    norm = matplotlib.colors.CenteredNorm(vcenter=0, halfrange=extent)
    cmap = matplotlib.colormaps["PuOr_r"].with_extremes(bad="#bfbfbf")
    fig, axes = subplots(2, 5, 2.45)
    for i, kind in enumerate(("dro", "linear")):
        for j, (solver, ax) in enumerate(zip(solvers, axes[i])):
            grid = np.full((5, 5), np.nan)
            for row in by[(kind, solver)]:
                x, y = row["grid_x"], row["grid_y"]
                if row["status"] == "ok":
                    grid[y, x] = ratio(row)
                    if grid[y, x] <= -1:
                        ax.plot(x, y, "o", mfc="none", mec="#202020", mew=.65, ms=3)
                else:
                    ax.plot(x, y, "x", color="#333333", ms=3)
            edges = np.arange(6) - .5
            im = ax.pcolormesh(edges, edges, np.ma.masked_invalid(grid), cmap=cmap, norm=norm)
            if i == 0:
                ax.set_title(solver, fontsize=6.4, color=solver_style(solver)["color"],
                             fontweight="semibold")
            ax.set(xticks=(0, 2, 4), yticks=(0, 2, 4), aspect="equal")
            ax.tick_params(length=1.5, labelsize=6)
            ax.set_xticklabels((".01", "1", "100") if i else [])
            ax.set_yticklabels((".01", "1", "100") if j == 0 else [])
            if j == 0:
                ax.set_ylabel(("(a) BeaverTails DRO" if i == 0 else "(b) Safe-Guard Linear") +
                              "\n" + r"$m_\phi$", fontsize=7)
            ax.grid(False)
    fig.supxlabel(r"Primal multiplier $m_\theta$", fontsize=7)
    bar = fig.colorbar(im, ax=list(axes.flat), shrink=.84, ticks=(-extent, 0, extent),
                       label=r"$\log_{10}(\mathrm{final}/\mathrm{initial})$")
    bar.solids.set_rasterized(False)
    bar.ax.tick_params(labelsize=6)
    save_pdf("fig4_stability_heatmaps.pdf", [fig])


def ablation_points(ax, rows, kind, variants, labels):
    metric = "gap_upper" if kind == "dro" else "residual"
    for i, variant in enumerate(variants):
        runs = [row for row in rows if row["kind"] == kind and row["variant"] == variant]
        values = [row["history"][-1][metric] for row in runs if row["status"] == "ok"]
        if not values:
            continue
        lo, median, hi = np.quantile(np.maximum(values, 1e-16), [.25, .5, .75])
        ax.errorbar(i, median, yerr=[[median - lo], [hi - median]], capsize=2,
                    **solver_style(runs[0]["solver"]))
    ax.set(xticks=range(len(labels)), xticklabels=labels, yscale="log",
           ylabel="Certified gap" if kind == "dro" else "VI residual")


def ablation_figure(rows, scaling):
    fig, axes = subplots(2, 2, 3.55)
    ax = axes[0, 0]
    batches = group(scaling, "n")
    ns = sorted(key[0] for key in batches)
    plain = {"color": "#444444", "linestyle": ":", "marker": "o", "markersize": 3.2}
    for metric, label, style in (("operator_ms", "Operator", plain),
                                 ("optimizer_ms_per_nge", "BAT-GRAAL", solver_style("BAT-GRAAL"))):
        v = [stats(row[metric] for row in batches[(n,)]) for n in ns]
        means = [s["mean"] for s in v]
        slope = np.polyfit(np.log(ns), np.log(means), 1)[0]
        ax.errorbar(ns, means, yerr=[s["std"] for s in v], capsize=2,
                    label=f"{label} ({slope:.2f})", **style)
    panel(ax, 0, "DRO scaling")
    ax.set(xscale="log", yscale="log", xlabel="Training samples", ylabel="ms per NGE")
    ax.set_xticks(ns, labels=[f"{n // 1000}k" for n in ns])
    ax.legend(frameon=False, fontsize=6.7)
    controls = ("fixed beta=1", "tuned scalar", "unfrozen", "phi=1.5")
    ablation_points(axes[0, 1], rows, "dro", controls, ("Fixed β", "Scalar", "Unfrozen", "Frozen"))
    panel(axes[0, 1], 1, "DRO block metric")
    ratios = ("phi=1.3", "phi=1.5", "phi=1.61", "phi=1.8")
    for i, kind in enumerate(("dro", "mlp")):
        ax = axes[1, i]
        for variant, phi in zip(ratios, (1.30, 1.50, 1.61, 1.80)):
            values = [r["history"][-1]["gap_upper" if kind == "dro" else "residual"]
                      for r in rows if r["kind"] == kind and r["variant"] == variant and r["status"] == "ok"]
            lo, med, hi = np.quantile(np.maximum(values, 1e-16), [.25, .5, .75])
            ax.errorbar(phi, med, yerr=[[med-lo], [hi-med]], capsize=2, **solver_style("BAT-GRAAL"))
        ax.axvline((1 + math.sqrt(5))/2, linestyle="--", color="#555555", linewidth=.8)
        ax.set(xlabel=r"Parameter $\varphi$", yscale="log",
               ylabel="Certified gap" if kind == "dro" else "VI residual")
        ax.set_xticks((1.30, 1.50, 1.61, 1.80))
        panel(ax, i + 2, "DRO parameter" if kind == "dro" else "MLP parameter")
    save_pdf("fig5_scaling_and_ablations.pdf", [fig])


def table(name, headings, rows, note=None):
    lines = [r"\begin{tabular}{" + "l" * 2 + "r" * (len(headings) - 2) + "}", r"\toprule"]
    if note:
        lines.append(r"\multicolumn{" + str(len(headings)) + r"}{l}{" + note + r"} \\")
    lines.extend([" & ".join(headings) + r" \\", r"\midrule"])

    lines += [" & ".join(map(str, row)) + r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLE / name).write_text("\n".join(lines) + "\n")


def fmt(stat, digits=3, scientific=False):
    if stat is None:
        return "--"
    precision = f".{digits}{'e' if scientific else 'f'}"
    return "$" + format(stat["mean"], precision) + r"\pm " + format(stat["std"], precision) + "$"


def summary_and_tables(synthetic, main, heatmaps, ablations, scaling, test_sizes):
    output = {"dataset_metadata": [get(p) for p in sorted((ARTIFACTS / "embeddings").glob("*.json"))],
              "devices": get(ARTIFACTS / "device_benchmark.json"),
              "radius_pilot": get(ARTIFACTS / "runs" / "radius_pilot.json")}
    series, values = [], []
    problems = synthetic_problems()
    for (kind, solver), runs in group(synthetic, "kind", "solver").items():
        metrics = {key: history_stat(runs, key) for key in
                   ("distance", "distance_ratio", "per_nge_contraction")}
        theory = synthetic_spectral_factor(problems[kind], solver, Settings(**runs[0]["settings"]))
        series.append({"problem": kind, "solver": solver, "spectral_factor": theory, **metrics,
                       "failures": sum(run["status"] != "ok" for run in runs)})
        values.append([kind, solver, fmt(metrics["distance_ratio"], 2, True),
                       fmt(metrics["per_nge_contraction"], 4),
                       "--" if theory is None else f"{theory:.4f}", series[-1]["failures"]])
    output["synthetic"] = series
    table("tab_synthetic.tex", ["Problem", "Solver", "Final/initial distance", "Fitted factor/NGE", "Spectral factor/NGE", "Failures"], values)

    series, dro_values, adv_values = [], [], {"beaver": [], "safeguard": []}
    for (dataset, kind, regime, solver), runs in group(main, "dataset", "kind", "regime", "solver").items():
        history = {key: history_stat(runs, key) for key in
                   ("gap_lower", "gap_upper", "gap_width", "residual", "normalized_residual",
                    "lambda_max", "effective_n", "delta_fraction")}
        test = {key: eval_stat(runs, key) for key in
                ("auc", "f1", "malicious_recall", "robust_auc", "robust_recall", "asr",
                 "pgd_linear_max_logit_error")}
        timing = run_stat(runs, "optimizer_seconds")
        max_upper = [run["trajectory_curvature_upper"] for run in runs
                     if run["trajectory_curvature_upper"] is not None]
        observed = [row["lambda_max"] for run in runs for row in run["history"]
                    if "lambda_max" in row]
        series.append({"dataset": dataset, "kind": kind, "regime": regime, "solver": solver,
                       "seed_count": len(runs), "failures": sum(run["status"] != "ok" for run in runs),
                       "history": history, "test": test, "optimizer_seconds": timing,
                       "robust_auc_by_radius": {
                           radius: stats(run["test"]["robust_auc_by_radius"].get(radius)
                                         for run in runs if "robust_auc_by_radius" in run.get("test", {}))
                           for radius in ("0.0", "0.1", "0.2", "0.25", "0.35")
                       },
                       "mu": runs[0]["mu"],
                       "diagnostic_seconds": run_stat(runs, "diagnostic_seconds"),
                       "nge": run_stat(runs, "nge"), "nfe": run_stat(runs, "nfe"),
                       "trajectory_uniform_curvature_upper_max": max(max_upper, default=None),
                       "checkpoint_lambda_max_min": min(observed, default=None),
                       "checkpoint_lambda_max_max": max(observed, default=None),
                       "certified_sc_runs": (sum(v < 0 for v in max_upper) if regime == "sc" else None)})
        if kind == "dro":
            dro_values.append([f"{DATA_NAMES[dataset]} ({test_sizes[dataset]:,})", solver,
                               fmt(history["gap_upper"], 2, True),
                               fmt(history["normalized_residual"], 2, True), fmt(timing, 2),
                               fmt(test["auc"]), fmt(test["f1"]), fmt(test["malicious_recall"])])
        else:
            adv_values[dataset].append([kind.upper() if kind == "mlp" else kind, solver, regime.upper(),
                                        *[fmt(test[key]) for key in ("auc", "f1", "malicious_recall",
                                                                     "robust_auc", "robust_recall", "asr")],
                                        "--" if regime == "erm" else fmt(history["lambda_max"], 2, True),
                                        "--" if regime == "erm" else fmt(history["delta_fraction"])])
    output["main"] = series
    output["collapse_audit"] = get(ARTIFACTS / "runs" / "collapse_audit.json")
    if (ARTIFACTS / "warmup_audit.json").is_file():
        output["warmup_audit"] = get(ARTIFACTS / "warmup_audit.json")
    output["sc_calibration"] = {str(path.stem): get(path)
                                for path in sorted((ARTIFACTS / "runs").glob("mu_*.json"))}
    table("tab_dro.tex", ["Data (test N)", "Solver", "Gap upper", "VI residual", "Time (s)",
                          "AUC", "F1", "Recall"], dro_values)
    for dataset, rows in adv_values.items():
        penalties = {entry["kind"]: entry["mu"] for entry in series
                     if entry["dataset"] == dataset and entry["regime"] == "sc"}
        note = (f"{DATA_NAMES[dataset]}, test N={test_sizes[dataset]:,}, " +
                rf"SC $\mu={penalties['linear']:g}$ (linear), $\mu={penalties['mlp']:g}$ (MLP)")
        table(f"tab_adv_{dataset}.tex", ["Model", "Solver", "Regime", "AUC", "F1", "Recall",
                                        "PGD AUC", "PGD recall", "ASR", r"$\lambda_{\max}$",
                                        r"$\|\hat\delta\|/\epsilon$"], rows, note=note)

    series, values = [], []
    for (kind, solver), runs in group(heatmaps, "kind", "solver").items():
        endpoint = [heatmap_stat(run) for run in runs]
        record = {"kind": kind, "solver": solver, "cells": len(endpoint),
                  "tenfold_reduction": sum(good for _, good in endpoint),
                  "diverged": sum(value is None for value, _ in endpoint),
                  "tenfold_amplification": sum(
                      value is not None and value >= 10 * row["history"][0][
                          "gap_upper" if kind == "dro" else "normalized_residual"]
                      for row, (value, _) in zip(runs, endpoint)),
                  "dataset": runs[0]["dataset"], "center": runs[0]["center"],
                  "finite_endpoint_median": float(np.median([v for v, _ in endpoint if v is not None]))}
        series.append(record)
        values.append([kind, solver, record["tenfold_reduction"], record["tenfold_amplification"],
                       record["diverged"], f'{record["finite_endpoint_median"]:.2e}'])
    output["stability"] = series
    table("tab_stability.tex", ["Problem", "Solver", r"$10\times$ reduction", r"$10\times$ amplification", "Diverged",
                                "Median finite endpoint"], values)

    series, values = [], []
    for (n,), runs in sorted(group(scaling, "n").items()):
        costs = {key: stats(run[key] for run in runs) for key in ("operator_ms", "optimizer_ms_per_nge")}
        series.append({"n": n, **costs})
        values.append([n, len(runs), fmt(costs["operator_ms"]), fmt(costs["optimizer_ms_per_nge"])])
    output["scaling"] = series
    output["scaling_loglog_slope"] = {
        metric: float(np.polyfit(np.log([r["n"] for r in series]),
                                 np.log([r[metric]["mean"] for r in series]), 1)[0])
        for metric in ("operator_ms", "optimizer_ms_per_nge")}
    table("tab_scaling.tex", ["Samples", "Repeats", "Operator (ms)", "BAT-GRAAL (ms/NGE)"], values)

    series, values = [], []
    for (kind, variant), runs in group(ablations, "kind", "variant").items():
        metric = "gap_upper" if kind == "dro" else "residual"
        result = history_stat(runs, metric)
        beta = history_stat(runs, "beta")
        series.append({"kind": kind, "variant": variant, "endpoint_metric": metric,
                       "endpoint": result, "beta": beta,
                       "failures": sum(run["status"] != "ok" for run in runs)})
        label = variant.replace("phi=", r"$\varphi=$").replace("beta=1", r"$\beta=1$")
        values.append([kind, label, fmt(result, 2, True), fmt(beta, 2, True), series[-1]["failures"]])
    output["ablations"] = series
    table("tab_ablations.tex", ["Problem", "Variant", "Final metric", r"Final $\beta$",
                               "Failures"], values)
    write_json(ARTIFACTS / "summary.json", output)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    TABLE.mkdir(parents=True, exist_ok=True)
    run_dir = ARTIFACTS / "runs"
    if not (run_dir / "fit_complete.json").exists():
        raise RuntimeError("Complete the fitting stage before generating artifacts")
    batches = {prefix: [get(path) for path in sorted(run_dir.glob(f"{prefix}_*.json"))]
               for prefix in ("synthetic", "main", "heat", "ablation")}
    for run in batches["main"]:
        if run["status"] == "ok":
            run["test"] = get(ARTIFACTS / "evaluation" / f'{run["run"]}.json')
    scaling = get(run_dir / "scaling.json")
    test_sizes = {
        "beaver": get(ARTIFACTS / "embeddings" / "beaver_grouped.json")["splits"]["test"]["n"],
        "safeguard": get(ARTIFACTS / "embeddings" / "safeguard_test.json")["splits"]["evaluated_test"]["n"],
    }
    config = get(run_dir / "suite_config.json")
    with style_context(), warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        if not (FIG / "fig1_synthetic_phase_and_scsc.pdf").exists():
            synthetic_figure(batches["synthetic"])
        dro_figure(batches["main"])
        adv_figure(batches["main"], config["test_radii"])
        heatmap_figure(batches["heat"], config)
        ablation_figure(batches["ablation"], scaling)
    messages = [str(w.message) for w in recorded]
    write_json(ARTIFACTS / "figure_render.json", {
        "width_inches": WIDTH, "layout_warnings": messages, "matplotlib": matplotlib.__version__,
        "sources": ["artifacts/runs", "artifacts/evaluation", "configs/suite.json"],
        "bands": "median/IQR at NGE checkpoints, mean +/- sample SD for evaluations and timings",
        "log_floors": {"synthetic_distance": 1e-30, "other_positive_metrics": 1e-16}})
    if messages:
        raise RuntimeError(f"Figure warnings: {messages}")
    summary_and_tables(batches["synthetic"], batches["main"], batches["heat"],
                       batches["ablation"], scaling, test_sizes)
    print(f"Wrote {len(list(FIG.glob('*.pdf')))} vector figures and "
          f"{len(list(TABLE.glob('*.tex')))} booktabs tables", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from threadpoolctl import threadpool_limits

from src.data import ARTIFACTS, DATASETS, ROOT, load_splits, write_json
from src.metrics import (pgd_positive, predict_metrics, robust_auc, robust_metrics,
                         robust_validation_loss, threshold)
from src.objectives import Adversarial, DRO, bce, linear_collapse_certificate, synthetic_problems
from src.solvers import SOLVERS, Settings, solve


def read_json(path):
    return json.loads(path.read_text())


def fitted_theta(problem, state):
    return state[:problem.primal]


def save_state(path, state):
    temporary = path.with_suffix(".tmp.npy")
    np.save(temporary, state, allow_pickle=False)
    temporary.replace(path)


def summarize_trajectory(log):
    first, last = log["history"][0], log["history"][-1]
    if "distance" in last:
        last["distance_ratio"] = last["distance"] / first["distance"]
        usable = [row for row in log["history"] if row["distance"] > 1e-14]
        if len(usable) >= 3:
            tail = usable[len(usable) // 2:]
            if len(tail) >= 2:
                slope = np.polyfit([row["nge"] for row in tail],
                                   np.log([row["distance"] for row in tail]), 1)[0]
                last["per_nge_contraction"] = float(math.exp(slope))


def gpu_snapshot():
    result = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu",
                             "--format=csv,noheader,nounits"], capture_output=True,
                            text=True, check=True, timeout=10)
    return [line.strip() for line in result.stdout.splitlines()]


class UncertifiedCurvature(RuntimeError):
    pass


class Suite:
    def __init__(self, config):
        self.config = read_json(config)
        self.run_dir = ARTIFACTS / "runs"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        path = self.run_dir / "suite_config.json"
        if path.exists() and read_json(path) != self.config:
            raise ValueError("Suite config differs from existing outputs")
        write_json(path, self.config)
        self.devices = read_json(ARTIFACTS / "device_benchmark.json")["selection"]
        if self.devices["mlp"]["device"] == "cuda":
            os.environ["CUDA_VISIBLE_DEVICES"] = self.devices["mlp"]["gpu"]["uuid"]
        write_json(self.run_dir / "devices.json", self.devices)
        self.splits = {}
        self.epsilon = self.config["epsilon"]

    def pairs(self, dataset, test=False):
        key = (dataset, test)
        if key not in self.splits:
            self.splits[key] = load_splits(dataset, include_test=test)
        return self.splits[key]

    def kind_device(self, kind):
        return self.devices.get(kind, {"device": "cpu", "threads": 1, "dtype": "float64"})

    def problem(self, dataset, kind, regime, subset=None, mu=None):
        x, y = self.pairs(dataset)["train"]
        if subset is not None:
            x, y = x[subset], y[subset]
        if kind == "dro":
            return DRO(x, y, self.config["lambda"], self.config["gamma0"])
        device = self.kind_device(kind)["device"]
        mu = 0.0 if mu is None else mu
        return Adversarial(x, y, model=kind, lam=self.config["lambda"],
                           epsilon=self.epsilon, mu=mu, device=device)

    def execute(self, name, problem, solver, settings, seed, experiment, kind,
                dataset, regime, budget, *, every=None, save_path=False,
                save_fit=False, **fields):
        path = self.run_dir / f"{name}.json"
        state_path = path.with_suffix(".npy")
        if path.exists() and (not save_fit or state_path.exists()):
            previous = read_json(path)
            if (previous["settings"] == asdict(settings) and previous["budget"] == budget
                    and previous["mu"] == getattr(problem, "mu", None)
                    and previous["device"] == self.kind_device(kind)):
                return previous
        device = self.kind_device(kind)
        with threadpool_limits(limits=device["threads"]):
            state, result = solve(problem, problem.start(seed), solver, settings,
                                  budget, every=every or self.config["checkpoint_nge"],
                                  save_path=save_path,
                                  certify_trajectory=kind in ("linear", "mlp") and regime != "erm")
            if save_fit and result["status"] == "ok":
                x, y = self.pairs(dataset)["val"]
                result["threshold"] = threshold(y, problem.logits(fitted_theta(problem, state), x))
        summarize_trajectory(result)
        record = {"run": name, "experiment": experiment, "kind": kind, "dataset": dataset,
                  "regime": regime, "seed": seed, "device": device, "epsilon": self.epsilon,
                  "mu": getattr(problem, "mu", None), "sample_count": getattr(problem, "n",
                                problem.dual if kind == "dro" else None), **fields, **result}
        if save_fit:
            save_state(state_path, state)
        write_json(path, record)
        return record

    def pilot(self):
        path = self.run_dir / "radius_pilot.json"
        if path.exists():
            self.epsilon = read_json(path)["selected_epsilon"]
            return
        panels = {}
        x, y = self.pairs("beaver")["val"]
        for kind in ("linear", "mlp"):
            problem = self.problem("beaver", kind, "erm")
            with threadpool_limits(limits=self.kind_device(kind)["threads"]):
                state, _ = solve(problem, problem.start(0), "ERM", Settings(2.0, 2.0),
                                 budget=198, diagnostics=False)
                theta = fitted_theta(problem, state)
                logits = problem.logits(theta, x)
                cutoff = threshold(y, logits)
                clean = predict_metrics(y, logits, cutoff)["malicious_recall"]
                sweep = []
                for radius in self.config["epsilon_candidates"]:
                    attacked = pgd_positive(problem, theta, x[y == 1], radius)
                    sweep.append({"epsilon": radius, "clean_recall": clean,
                                  "robust_recall": float((attacked >= cutoff).mean())})
                panels[kind] = sweep
        eligible = [index for index in range(len(self.config["epsilon_candidates"]))
                    if all(panel[index]["clean_recall"] - panel[index]["robust_recall"] >= 0.05
                           and panel[index]["robust_recall"] >= 0.05 for panel in panels.values())]
        self.epsilon = self.config["epsilon_candidates"][eligible[0]] if eligible else self.epsilon
        write_json(path, {"dataset": "beaver", "split": "validation", "seed": 0,
                          "selected_epsilon": self.epsilon,
                          "degradation_and_learnability_met": bool(eligible), "results": panels})
        print(f"Validation-only radius pilot: epsilon={self.epsilon}; target met={bool(eligible)}", flush=True)

    def candidates(self, problem, kind, solver):
        if solver == "ERM":
            return [Settings(value, value) for value in (.25, 1., 2., 4., 8.)]
        if solver in ("Scalar-aGRAAL", "BAT-GRAAL"):
            values = ((.15 / problem.dual, .5 / problem.dual, 1. / problem.dual,
                       .003, .01, .03, .1) if kind == "dro" else (.003, .03, .1, .3, 1.))
            return [Settings(value, value) for value in values]
        if kind == "dro":
            choices = [(.2, .25), (.8, .25), (2., .25), (.8, .65), (2., .65),
                       (4., .65), (.8, 1.15), (2., 1.15), (4., 1.15)]
            return [Settings(eta, dual / problem.dual) for eta, dual in choices]
        scale = max(1.0, problem.mu)
        choices = [(.15, .15), (.5, .15), (1.5, .15), (.5, .45), (1.5, .45),
                   (4., .45), (1.5, .9), (4., .9)]
        return [Settings(eta, dual / scale) for eta, dual in choices]

    def tune(self, problem, dataset, kind, regime, solver):
        folder = ARTIFACTS / "tuning"
        path = folder / f"{dataset}_{kind}_{regime}_{solver}.json"
        protocol = "validation_with_gap_screen_v2" if kind == "dro" else "validation_v2"
        if path.exists():
            previous = read_json(path)
            if previous.get("protocol") == protocol and previous.get("mu") == getattr(problem, "mu", None):
                return Settings(**previous["selected"])
        x, y = self.pairs(dataset)["val"]
        if kind == "mlp" and len(x) > 1024:
            subset = np.random.default_rng(0).choice(len(x), 1024, replace=False)
            x, y = x[subset], y[subset]
        seed = self.config["validation_seed"]
        rows = []
        with threadpool_limits(limits=self.kind_device(kind)["threads"]):
            for settings in self.candidates(problem, kind, solver):
                state, log = solve(problem, problem.start(seed), solver, settings,
                                   self.config["optimization_nge"] if regime == "sc"
                                   else self.config["tuning_nge"], diagnostics=False,
                                   certify_trajectory=kind in ("linear", "mlp") and regime == "sc")
                validation_score = training_gap = None
                if log["status"] == "ok":
                    theta = fitted_theta(problem, state)
                    validation_score = float(bce(problem.logits(theta, x), y).mean())
                    if kind == "dro":
                        training_gap = problem.gap(state)["gap_upper"]
                    elif solver != "ERM":
                        validation_score = robust_validation_loss(problem, theta, x, y, self.epsilon)
                rows.append({"settings": asdict(settings), "val_loss": validation_score,
                             "training_gap_upper": training_gap,
                             "trajectory_curvature_upper": log["trajectory_curvature_upper"],
                             "status": log["status"], "nge": log["nge"]})
        valid = [row for row in rows if row["val_loss"] is not None]
        gap_screen = None
        if kind == "dro":
            gap_screen = max(1e-4, 5 * min(row["training_gap_upper"] for row in valid))
            valid = [row for row in valid if row["training_gap_upper"] <= gap_screen]
        if regime == "sc":
            valid = [row for row in valid if row["trajectory_curvature_upper"] < 0]
            if not valid:
                raise UncertifiedCurvature(solver)
        best = min(valid, key=lambda row: row["val_loss"])
        write_json(path, {"seed": seed, "split": "validation", "sample_count": len(x),
                          "protocol": protocol, "training_gap_screen": gap_screen, "mu": getattr(problem, "mu", None),
                          "criterion": "clean BCE" if kind == "dro" or solver == "ERM" else
                          "mean clean and adversarial BCE", "selected": best["settings"],
                          "candidates": rows})
        return Settings(**best["settings"])

    def synthetic(self):
        for task, problem in synthetic_problems().items():
            for solver in SOLVERS:
                if task == "bilinear":
                    step = .18 if solver == "Sim-GDA" else .40
                    settings = Settings(step, step)
                elif solver == "Scalar-aGRAAL":
                    settings = Settings(.2, .2)
                elif solver == "BAT-GRAAL":
                    settings = Settings(.5, .5)
                else:
                    settings = Settings(4., .15 if solver == "Proj-OGDA" else .23)
                for seed in range(5):
                    self.execute(f"synthetic_{task}_{solver}_{seed}", problem, solver, settings,
                                 seed, "synthetic", task, "synthetic", "fixed",
                                 self.config["synthetic_nge"], every=12,
                                 save_path=task == "bilinear" and seed == 0)
        print("Completed Exp 0", flush=True)

    def calibrate_mu(self, dataset, kind):
        path = self.run_dir / f"mu_{dataset}_{kind}.json"
        if path.exists():
            return read_json(path)
        tested = []
        candidates = self.config["sc_candidates"]
        with threadpool_limits(limits=self.kind_device(kind)["threads"]):
            for mu in candidates:
                problem = self.problem(dataset, kind, "sc", mu=mu)
                _, sim = solve(problem, problem.start(0), "Sim-GDA",
                               Settings(.5 if kind == "mlp" else 4.0,
                                        .45 / max(1., mu)), self.config["optimization_nge"],
                               diagnostics=False, certify_trajectory=True)
                upper = sim["trajectory_curvature_upper"]
                tested.append({"mu": mu, "trajectory_upper": upper, "status": sim["status"]})
                print(f"SC pilot {dataset}/{kind}: mu={mu:g}, upper={upper:.5g}", flush=True)
                if sim["status"] == "ok" and upper <= -.20:
                    return {"initial": mu, "screened": tested, "attempts": []}
        write_json(path.with_name(f"failed_{path.name}"), {"screened": tested})
        raise UncertifiedCurvature(f"No penalty passed the pilot for {dataset}/{kind}")

    def fit_group(self, dataset, kind, regime, mu=None):
        problem = self.problem(dataset, kind, regime, mu=mu)
        solvers = ("ERM",) if regime == "erm" else SOLVERS
        largest_bound = -math.inf
        for solver in solvers:
            selected = self.tune(problem, dataset, kind, regime, solver)
            candidates = [selected]
            tuning = ARTIFACTS / "tuning" / f"{dataset}_{kind}_{regime}_{solver}.json"
            if regime == "sc":
                tuning_record = read_json(tuning)
                ranked = sorted((row for row in tuning_record["candidates"]
                                 if row["status"] == "ok" and row["trajectory_curvature_upper"] < 0),
                                key=lambda row: row["val_loss"])
                candidates.extend(Settings(**row["settings"]) for row in ranked
                                  if row["settings"] != asdict(selected))
            rejected = []
            for settings in candidates:
                local_upper = -math.inf
                failure = None
                for seed in range(self.config["seed_counts"][dataset][kind]):
                    run = self.execute(f"main_{dataset}_{kind}_{regime}_{solver}_{seed}",
                                       problem, solver, settings, seed, "main", kind, dataset,
                                       regime, self.config["optimization_nge"], save_fit=True)
                    if regime == "sc":
                        local_upper = max(local_upper, run["trajectory_curvature_upper"])
                        if run["status"] != "ok" or local_upper >= 0:
                            failure = run["run"]
                            rejected.append({"settings": asdict(settings), "failed": failure,
                                             "trajectory_upper": local_upper})
                            break
                if failure is None:
                    largest_bound = max(largest_bound, local_upper)
                    if rejected:
                        tuning_record["initial_validation_choice"] = asdict(selected)
                        tuning_record["selected"] = asdict(settings)
                        tuning_record["training_certificate_rejections"] = rejected
                        write_json(tuning, tuning_record)
                    break
            else:
                raise UncertifiedCurvature(f"No training-certified {solver} setting")
            print(f"Completed {dataset} / {kind} / {regime} / {solver}", flush=True)
        return largest_bound

    def fit_certified_group(self, dataset, kind):
        path = self.run_dir / f"mu_{dataset}_{kind}.json"
        calibration = self.calibrate_mu(dataset, kind)
        if "selected" in calibration:
            self.fit_group(dataset, kind, "sc", calibration["selected"])
            return
        for mu in self.config["sc_candidates"]:
            if mu < calibration["initial"]:
                continue
            try:
                maximum = self.fit_group(dataset, kind, "sc", mu)
            except UncertifiedCurvature as error:
                calibration["attempts"].append({"mu": mu, "failed": str(error)})
                print(f"Raising {dataset}/{kind} SC penalty after {mu}: {error}", flush=True)
                continue
            calibration.update(selected=mu, maximum_trajectory_upper=maximum)
            write_json(path, calibration)
            print(f"Certified {dataset}/{kind}: mu={mu}, upper={maximum:.4g}", flush=True)
            return
        raise UncertifiedCurvature(f"No common penalty certified for {dataset}/{kind}")

    def real_runs(self):
        for kind in ("dro", "linear", "mlp"):
            for dataset in DATASETS:
                if kind == "dro":
                    self.fit_group(dataset, kind, "dro")
                    continue
                if kind == "mlp":
                    print(f"Before MLP batch {dataset}: {gpu_snapshot()}", flush=True)
                for regime in ("nc", "erm"):
                    self.fit_group(dataset, kind, regime)
                self.fit_certified_group(dataset, kind)

    def collapse(self):
        problem = self.problem("beaver", "linear", "nc")
        audit = linear_collapse_certificate(problem)
        old = ARTIFACTS / "phase1" / "runs"
        def norms(folder, regime):
            states = sorted(folder.glob(f"main_beaver_linear_{regime}_BAT-GRAAL_*.npy"))
            return [float(np.linalg.norm(np.load(state)[:problem.primal - 1])) for state in states]
        audit["phase1_bat_final_weight_norms"] = norms(old, "nc")
        audit["phase15_bat_final_weight_norms"] = norms(self.run_dir, "nc")
        prior = {}
        for dataset in DATASETS:
            for kind, primal in (("linear", 385), ("mlp", 24705)):
                states = list(old.glob(f"main_{dataset}_{kind}_sc_*.npy"))
                if states:
                    prior[f"{dataset}_{kind}"] = float(np.mean([
                        np.linalg.norm(np.load(state)[primal:]) / self.epsilon for state in states]))
        audit["phase1_sc_delta_fractions_all_solvers"] = prior
        write_json(self.run_dir / "collapse_audit.json", audit)

    def heatmaps(self):
        solvers = [name for name in SOLVERS if name != "Alt-GDA"]
        for dataset, kind, regime in (("beaver", "dro", "dro"), ("safeguard", "linear", "nc")):
            problem = self.problem(dataset, kind, regime)
            reference = self.tune(problem, dataset, kind, regime, "Proj-OGDA")
            for solver in solvers:
                for i, x in enumerate(self.config["heatmap_steps"]):
                    for j, y in enumerate(self.config["heatmap_steps"]):
                        settings = Settings(x * reference.eta_theta, y * reference.eta_phi)
                        self.execute(f"heat_{kind}_{solver}_{i}_{j}", problem, solver, settings,
                                     0, "heatmap", kind, dataset, regime,
                                     self.config["heatmap_nge"], every=self.config["heatmap_nge"],
                                     grid_x=i, grid_y=j, center=asdict(reference))
                print(f"Completed heatmap {kind} / {solver}", flush=True)

    def scaling(self):
        path = self.run_dir / "scaling.json"
        if path.exists():
            return
        x, _ = self.pairs("beaver")["train"]
        device = self.kind_device("dro")
        rows = []
        for n in self.config["scaling_sizes"]:
            indices = np.random.default_rng(252).permutation(len(x))[:n]
            problem = self.problem("beaver", "dro", "dro", indices)
            settings = Settings(.8, .65 / n)
            with threadpool_limits(limits=device["threads"]):
                problem.operator(problem.start(0))
                for repeat in range(5):
                    state = problem.start(repeat)
                    start = time.perf_counter()
                    for _ in range(60):
                        problem.operator(state)
                    operator_ms = (time.perf_counter() - start) / 60 * 1000
                    _, result = solve(problem, state, "BAT-GRAAL", settings,
                                      120, diagnostics=False)
                    rows.append({"n": n, "repeat": repeat, "operator_ms": operator_ms,
                                 "optimizer_ms_per_nge": 1000 * result["optimizer_seconds"] /
                                 result["nge"], "device": device})
        write_json(path, rows)
        print("Completed sample-size scaling", flush=True)

    def ablations(self):
        for kind, regime in (("dro", "dro"), ("mlp", "nc")):
            problem = self.problem("beaver", kind, regime)
            base = self.tune(problem, "beaver", kind, regime, "BAT-GRAAL")
            scalar = self.tune(problem, "beaver", kind, regime, "Scalar-aGRAAL")
            variants = [("fixed beta=1", "Scalar-aGRAAL",
                         base),
                        ("tuned scalar", "Scalar-aGRAAL", scalar),
                        ("unfrozen", "BAT-GRAAL", Settings(base.eta_theta, base.eta_phi,
                                                           freeze=None))]
            variants += [(f"phi={ratio}", "BAT-GRAAL", Settings(base.eta_theta, base.eta_phi,
                                                                ratio=ratio))
                         for ratio in (1.3, 1.5, 1.61, 1.8)]
            for index, (variant, solver, settings) in enumerate(variants):
                for seed in range(3):
                    self.execute(f"ablation_{kind}_{index}_{seed}", problem, solver, settings,
                                 seed, "ablation", kind, "beaver", regime,
                                 self.config["ablation_nge"], variant=variant)
            print(f"Completed ablation {kind}", flush=True)

    def fit(self):
        self.synthetic()
        self.pilot()
        self.real_runs()
        self.collapse()
        self.heatmaps()
        self.scaling()
        self.ablations()
        write_json(self.run_dir / "fit_complete.json", {"complete": True, "epsilon": self.epsilon,
                                                        "gpu_end": gpu_snapshot()})

    def evaluate(self):
        complete = self.run_dir / "fit_complete.json"
        if not complete.exists():
            raise RuntimeError("Finish all fits and validation choices before opening held-out data")
        self.epsilon = read_json(complete)["epsilon"]
        eval_dir = ARTIFACTS / "evaluation"
        for dataset in DATASETS:
            tx, ty = self.pairs(dataset, test=True)["test"]
            for kind in ("dro", "linear", "mlp"):
                x, y = self.pairs(dataset)["train"]
                problem = DRO(x, y) if kind == "dro" else Adversarial(x, y, model=kind)
                paths = sorted(self.run_dir.glob(f"main_{dataset}_{kind}_*.json"))
                threads = min(4, self.kind_device(kind)["threads"])
                with threadpool_limits(limits=threads):
                    for path in paths:
                        destination = eval_dir / path.name
                        run = read_json(path)
                        sweep_needed = (run["solver"] in ("ERM", "BAT-GRAAL", "Proj-EG", "Proj-OGDA", "Alt-GDA")
                                        or (kind == "mlp" and run["regime"] == "sc"))
                        existing = read_json(destination) if destination.exists() else None
                        if existing is not None and (not sweep_needed or kind == "dro"
                                                     or "robust_auc_by_radius" in existing):
                            continue
                        if run["status"] != "ok":
                            continue
                        start = time.perf_counter()
                        state = np.load(path.with_suffix(".npy"), allow_pickle=False)
                        theta = fitted_theta(problem, state)
                        cutoff = run["threshold"]
                        metrics = existing or predict_metrics(ty, problem.logits(theta, tx), cutoff)
                        if kind != "dro" and existing is None:
                            metrics.update(robust_metrics(problem, theta, tx, ty, cutoff,
                                                          self.epsilon, seed=run["seed"]))
                        if kind != "dro" and sweep_needed:
                            metrics["robust_auc_by_radius"] = {
                                str(radius): (metrics["robust_auc"] if radius == self.epsilon else
                                              robust_auc(problem, theta, tx, ty, radius,
                                                         seed=run["seed"]))
                                for radius in self.config["test_radii"]}
                            metrics["evaluation_gradient_calls_per_positive"] += 40 * sum(
                                radius not in (0., self.epsilon) for radius in self.config["test_radii"])
                        write_json(destination, {"run": run["run"], "threshold": cutoff,
                                                  "device": "cpu", "threads": threads,
                                                  **metrics, "evaluation_seconds": (time.perf_counter() - start
                                                      + (existing or {}).get("evaluation_seconds", 0.0))})
                print(f"Completed held-out evaluation {dataset} / {kind} ({len(paths)} fits)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("fit", "evaluate"), default="fit")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "suite.json")
    arguments = parser.parse_args()
    suite = Suite(arguments.config)
    getattr(suite, arguments.phase)()


if __name__ == "__main__":
    main()

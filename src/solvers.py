from dataclasses import asdict, dataclass
import math
import time

import numpy as np

SOLVERS = ("Sim-GDA", "Alt-GDA", "Proj-EG", "Proj-OGDA", "Scalar-aGRAAL", "BAT-GRAAL")
CALLS = dict(zip((*SOLVERS, "ERM"), (1, 6, 2, 1, 1, 1, 1)))


def squared_norm(vector):
    return float(np.einsum("i,i->", vector, vector))


@dataclass(frozen=True)
class Settings:
    eta_theta: float
    eta_phi: float
    ratio: float = 1.5
    freeze: int | None = 40
    step_cap: float = 1e6


class Oracle:
    def __init__(self, problem, erm=False):
        self.problem = problem
        self.erm = erm
        self.nge = 0
        self.nfe = 0

    def gradient(self, state):
        self.nge += 1
        return (self.problem.erm_operator if self.erm else self.problem.operator)(state)

    def value(self, state):
        self.nfe += 1
        return self.problem.value(state)


class Solver:
    def __init__(self, name, problem, settings):
        self.name = name
        self.problem = problem
        self.settings = settings
        self.primal = problem.primal
        self.eta = settings.eta_theta
        if name in ("Scalar-aGRAAL", "BAT-GRAAL"):
            self.eta = math.sqrt(settings.eta_theta * settings.eta_phi)
            self.beta = 1.0
        else:
            self.beta = settings.eta_theta / settings.eta_phi
        self.previous_state = None
        self.previous_gradient = None
        self.anchor = None
        self.adaptive_theta = 1.0
        self.k = 0
        self.metric_updates = 0
        self.boundary_skips = 0

    def move(self, anchor, gradient, eta, beta):
        candidate = anchor - eta * gradient
        if beta != 1.0:
            candidate[self.primal:] = anchor[self.primal:] - eta / beta * gradient[self.primal:]
        return self.problem.project(candidate)

    def golden_step(self, state, gradient):
        options = self.settings
        ratio = options.ratio
        warmup = options.freeze is None or self.k <= options.freeze
        restart = (self.name == "BAT-GRAAL" and options.freeze not in (0, None)
                   and self.k == options.freeze)
        if self.previous_state is None:
            self.anchor = state.copy()
            self.adaptive_theta = 1.0
        else:
            ds = state - self.previous_state
            dg = gradient - self.previous_gradient
            split = self.primal
            dx, dy = squared_norm(ds[:split]), squared_norm(ds[split:])
            gx, gy = squared_norm(dg[:split]), squared_norm(dg[split:])
            old_beta = self.beta
            eligible = self.name == "BAT-GRAAL" and warmup and dx > 1e-16 and dy > 1e-16
            pinned = eligible and self.problem.newly_pinned(state[split:], self.previous_state[split:])
            self.boundary_skips += int(pinned)
            if eligible and not pinned:
                ltheta = math.sqrt(gx / dx) + 1e-12
                lphi = math.sqrt(gy / dy) + 1e-12
                target = np.clip(math.log(lphi) - math.log(ltheta), -math.log(1e6), math.log(1e6))
                weight = 0.3 / (1 + self.k / 10)
                change = float(np.clip(weight * (target - math.log(self.beta)),
                                       -math.log(2), math.log(2)))
                self.beta = min(1e6, max(1e-6, self.beta * math.exp(change)))
                self.metric_updates += int(self.beta != old_beta)
            denominator = gx + gy / self.beta
            eta = min((1 / ratio + 1 / ratio**2) * self.eta, options.step_cap)
            if denominator > 1e-30:
                safe_theta = min(self.adaptive_theta, 1.0) if self.beta != old_beta else self.adaptive_theta
                numerator = dx + self.beta * dy
                eta = min(eta, ratio * safe_theta * numerator / (4 * self.eta * denominator))
            eta = max(eta, np.finfo(np.float64).tiny ** 0.5)
            self.adaptive_theta = ratio * (eta / self.eta)
            self.eta = eta
            self.anchor = ((ratio - 1) * state + self.anchor) / ratio
        if restart:
            self.anchor = state.copy()
            self.adaptive_theta = 1.0
        self.previous_state = state
        self.previous_gradient = gradient
        return self.move(self.anchor, gradient, self.eta, self.beta)

    def step(self, state, oracle):
        name = self.name
        if name == "Alt-GDA":
            for _ in range(5):
                gradient = oracle.gradient(state)
                dual = self.problem.project_dual(
                    state[self.primal:] - self.settings.eta_phi * gradient[self.primal:])
                state = np.r_[state[:self.primal], dual]
            gradient = oracle.gradient(state)
            return np.r_[state[:self.primal] - self.settings.eta_theta * gradient[:self.primal],
                         state[self.primal:]]
        gradient = oracle.gradient(state)
        if name in ("Sim-GDA", "ERM"):
            return self.move(state, gradient, self.eta, self.beta)
        if name == "Proj-EG":
            prediction = self.move(state, gradient, self.eta, self.beta)
            return self.move(state, oracle.gradient(prediction), self.eta, self.beta)
        if name == "Proj-OGDA":
            reflected = gradient if self.previous_gradient is None else 2 * gradient - self.previous_gradient
            self.previous_gradient = gradient
            return self.move(state, reflected, self.eta, self.beta)
        if name in ("Scalar-aGRAAL", "BAT-GRAAL"):
            result = self.golden_step(state, gradient)
            self.k += 1
            return result
        raise ValueError(f"Unknown solver {name}")


def solve(problem, state, name, settings, budget, every=60, diagnostics=True,
          save_path=False, certify_trajectory=False):
    state = np.array(state, dtype=np.float64, copy=True)
    engine = Solver(name, problem, settings)
    oracle = Oracle(problem, erm=name == "ERM")
    maximum_step = CALLS[name]
    history, trajectory = [], []
    optimizer_seconds = diagnostic_seconds = 0.0
    diagnostic_nge = diagnostic_nfe = 0
    upper_curvature = None
    status = "ok"

    def observe_curvature(candidate):
        nonlocal upper_curvature, diagnostic_seconds
        start = time.perf_counter()
        local_bound = problem.curvature_bound(candidate)
        if local_bound is not None:
            upper_curvature = local_bound if upper_curvature is None else max(upper_curvature, local_bound)
        diagnostic_seconds += time.perf_counter() - start

    def checkpoint():
        nonlocal diagnostic_seconds, diagnostic_nge, diagnostic_nfe
        start = time.perf_counter()
        values = problem.diagnostics(state) if diagnostics else {}
        if diagnostics:
            primal_calls = values.get("gap_primal_calls", 0)
            diagnostic_nge += 1 + primal_calls + int("gap_upper" in values)
            diagnostic_nfe += primal_calls + 2 * int("gap_upper" in values)
        history.append({"nge": oracle.nge, "nfe": oracle.nfe,
                        "optimizer_seconds": optimizer_seconds, "eta": engine.eta,
                        "beta": engine.beta, **values})
        diagnostic_seconds += time.perf_counter() - start

    if save_path:
        trajectory.append(state.tolist())
    if certify_trajectory:
        observe_curvature(state)
    if diagnostics:
        checkpoint()
    next_checkpoint = every
    while oracle.nge + maximum_step <= budget:
        start = time.perf_counter()
        with np.errstate(over="ignore", invalid="ignore"):
            candidate = engine.step(state, oracle)
        magnitude = squared_norm(candidate)
        optimizer_seconds += time.perf_counter() - start
        if not math.isfinite(magnitude) or magnitude > 1e8:
            status = "diverged"
            break
        state = candidate
        if certify_trajectory:
            observe_curvature(state)
        if save_path:
            trajectory.append(state.tolist())
        if diagnostics and oracle.nge >= next_checkpoint:
            checkpoint()
            next_checkpoint += every
    if diagnostics and status == "ok" and history[-1]["nge"] != oracle.nge:
        checkpoint()
    return state, {"solver": name, "settings": asdict(settings), "status": status,
                   "nge": oracle.nge, "nfe": oracle.nfe, "budget": budget,
                   "optimizer_seconds": optimizer_seconds, "diagnostic_seconds": diagnostic_seconds,
                   "diagnostic_nge": diagnostic_nge, "diagnostic_nfe": diagnostic_nfe,
                   "trajectory_curvature_upper": upper_curvature,
                   "metric_updates": engine.metric_updates, "boundary_skips": engine.boundary_skips,
                   "history": history, "trajectory": trajectory}


def synthetic_spectral_factor(problem, solver, settings):
    if solver not in ("Sim-GDA", "Alt-GDA", "Proj-EG", "Proj-OGDA"):
        return None
    dx, dy = problem.primal, problem.dual
    diagonal_x, diagonal_y = np.eye(dx), np.eye(dy)
    identity = np.eye(dx + dy)
    scaled = np.block([[settings.eta_theta * problem.lambda_x * diagonal_x,
                        settings.eta_theta * problem.matrix],
                       [-settings.eta_phi * problem.matrix.T,
                        settings.eta_phi * problem.lambda_y * diagonal_y]])
    if solver == "Sim-GDA":
        update = identity - scaled
    elif solver == "Alt-GDA":
        primal = identity.copy()
        dual = identity.copy()
        primal[:dx] -= scaled[:dx]
        dual[dx:] -= scaled[dx:]
        update = primal @ np.linalg.matrix_power(dual, 5)
    elif solver == "Proj-EG":
        update = identity - scaled + scaled @ scaled
    else:
        update = np.block([[identity - 2 * scaled, scaled],
                           [identity, np.zeros_like(identity)]])
    return float(np.max(np.abs(np.linalg.eigvals(update))) ** (1 / CALLS[solver]))

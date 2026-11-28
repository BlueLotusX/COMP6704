import math

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq, minimize
from scipy.special import expit
from scipy.sparse.linalg import LinearOperator, eigsh


def simplex(vector):
    shifted = vector - vector.max()
    ordered = np.sort(shifted)[::-1]
    sizes = np.arange(1, len(vector) + 1)
    cuts = (ordered.cumsum() - 1.0) / sizes
    active = np.flatnonzero(ordered > cuts)[-1]
    return np.maximum(shifted - cuts[active], 0.0)


def ball(vector, radius):
    norm = np.linalg.norm(vector)
    return vector * (radius / norm) if norm > radius else vector.copy()


def bce(logits, labels):
    return np.logaddexp(0.0, (1.0 - 2.0 * labels) * logits)


class SaddleProblem:
    def project(self, state):
        return np.concatenate((state[:self.primal], self.project_dual(state[self.primal:])))

    def project_dual(self, dual):
        return dual.copy()

    def newly_pinned(self, dual, previous):
        return False

    def diagnostics(self, state):
        gradient = self.operator(state)
        alpha = 0.1
        difference = (state - self.project(state - alpha * gradient)) / alpha
        result = {"residual": float(np.linalg.norm(difference))}
        scale = self.dual_scale
        normalized_gradient = gradient.copy()
        normalized_gradient[self.primal:] /= scale
        normalized_difference = (state - self.project(state - alpha * normalized_gradient)) / alpha
        normalized_difference[self.primal:] *= math.sqrt(scale)
        result["normalized_residual"] = float(np.linalg.norm(normalized_difference))
        return result

    def curvature_bound(self, state):
        return None


class Synthetic(SaddleProblem):
    def __init__(self, matrix, lambda_x=0.0, lambda_y=0.0):
        self.matrix = np.asarray(matrix, dtype=np.float64)
        self.primal, self.dual = self.matrix.shape
        self.lambda_x, self.lambda_y = lambda_x, lambda_y
        self.dual_scale = 1.0

    def start(self, seed):
        return np.random.default_rng(seed).normal(size=self.primal + self.dual)

    def value(self, state):
        x, y = state[:self.primal], state[self.primal:]
        return float(x @ self.matrix @ y + (self.lambda_x * (x @ x) -
                                             self.lambda_y * (y @ y)) / 2)

    def operator(self, state):
        x, y = state[:self.primal], state[self.primal:]
        return np.r_[self.lambda_x * x + self.matrix @ y,
                     self.lambda_y * y - self.matrix.T @ x]

    def diagnostics(self, state):
        return {**super().diagnostics(state), "distance": float(np.linalg.norm(state))}


def synthetic_problems():
    rng = np.random.default_rng(6704)
    left, _ = np.linalg.qr(rng.normal(size=(20, 20)))
    right, _ = np.linalg.qr(rng.normal(size=(20, 20)))
    matrix = (left * np.geomspace(0.025, 0.30, 20)) @ right.T
    return {"bilinear": Synthetic([[1.0]]), "scsc": Synthetic(matrix, 0.03, 3.0)}


class DRO(SaddleProblem):
    def __init__(self, x, y, lam=0.01, gamma=1.0):
        self.x = np.ascontiguousarray(x, dtype=np.float64)
        self.y = np.asarray(y, dtype=np.float64)
        self.primal, self.dual = x.shape[1] + 1, len(x)
        self.lam = lam
        self.uniform = 1.0 / len(x)
        self.gamma = gamma * len(x)
        self.dual_scale = float(len(x))
        self.radius_bound = np.linalg.norm(self.x, axis=1).max()
        self._best_primal = None

    def start(self, seed):
        rng = np.random.default_rng(seed)
        return np.r_[rng.normal(scale=0.01, size=self.primal), np.full(self.dual, self.uniform)]

    def logits(self, theta, x):
        return x @ theta[:-1] + theta[-1]

    def project_dual(self, dual):
        return simplex(dual)

    def newly_pinned(self, dual, previous):
        return bool(np.any((dual <= 1e-12) & (previous > 1e-12)))

    def primal_value_gradient(self, theta, p):
        logits = self.logits(theta, self.x)
        error = p * (expit(logits) - self.y)
        w = theta[:-1]
        return (float(p @ bce(logits, self.y) + self.lam / 2 * (w @ w)),
                np.r_[self.x.T @ error + self.lam * w, error.sum()])

    def value(self, state):
        theta, p = state[:self.primal], state[self.primal:]
        value, _ = self.primal_value_gradient(theta, p)
        return value - self.gamma / 2 * np.sum((p - self.uniform) ** 2)

    def operator(self, state):
        theta, p = state[:self.primal], state[self.primal:]
        w = theta[:-1]
        logits = self.logits(theta, self.x)
        error = p * (expit(logits) - self.y)
        return np.r_[self.x.T @ error + self.lam * w, error.sum(),
                     self.gamma * (p - self.uniform) - bce(logits, self.y)]

    def best_dual(self, theta):
        return simplex(self.uniform + bce(self.logits(theta, self.x), self.y) / self.gamma)

    def primal_bounds(self, p, tolerance=1e-11):
        positive, negative = p @ self.y, p @ (1 - self.y)
        if min(positive, negative) == 0.0:
            return 0.0, 0.0, 0
        intercept = math.log(positive / negative)
        initial = self._best_primal
        if initial is None:
            initial = np.r_[np.zeros(self.primal - 1), intercept]
        fit = minimize(self.primal_value_gradient, initial, args=(p,), jac=True,
                       method="L-BFGS-B", options={"gtol": tolerance,
                       "ftol": 2.3e-16, "maxiter": 1000, "maxcor": 15})
        self._best_primal = fit.x.copy()
        w = fit.x[:-1]
        base = self.x @ w
        low, high = intercept - base.max() - 1e-10, intercept - base.min() + 1e-10
        magnitude = float(max(abs(low), abs(high)))

        def bias_grad(bias):
            signed = 1.0 - 2.0 * self.y
            return float(p @ (signed * expit(signed * (base + bias))))

        bias = brentq(bias_grad, low, high, xtol=5e-15, rtol=1e-15)
        value, gradient = self.primal_value_gradient(np.r_[w, bias], p)
        w_bound = math.sqrt(2 * math.log(2) / self.lam)
        best_bias_bound = abs(intercept) + self.radius_bound * w_bound
        worst_bias_distance = best_bias_bound + max(abs(bias), magnitude)
        intercept_correction = abs(bias_grad(bias)) * worst_bias_distance
        correction = (gradient[:-1] @ gradient[:-1]) / (2.0 * self.lam)
        lower = max(0.0, value - correction - intercept_correction - 8e-15)
        return float(lower), float(value), int(fit.nfev)

    def gap(self, state):
        theta, p = state[:self.primal], state[self.primal:]
        best_p = self.best_dual(theta)
        maximum = self.value(np.r_[theta, best_p])
        lower, upper, calls = self.primal_bounds(p)
        constant = self.gamma / 2 * np.sum((p - self.uniform) ** 2)
        return {"gap_lower": max(0.0, maximum - upper + constant),
                "gap_upper": max(0.0, maximum - lower + constant),
                "gap_width": max(0.0, upper - lower),
                "gap_primal_calls": calls,
                "effective_n": float(1.0 / (p @ p))}

    def diagnostics(self, state):
        return {**super().diagnostics(state), **self.gap(state)}


class Adversarial(SaddleProblem):
    def __init__(self, x, y, model="linear", mu=0.0, epsilon=0.25,
                 lam=0.01, hidden=64, device="cpu"):
        y = np.asarray(y, dtype=np.float64)
        order = np.argsort(-y, kind="stable")
        self.x, self.y = np.ascontiguousarray(x[order], dtype=np.float64), y[order]
        self.n_positive = int(y.sum())
        self.n, self.d = x.shape
        self.model, self.hidden = model, hidden
        self.mu, self.lam, self.epsilon = mu, lam, epsilon
        self.primal = self.d + 1 if model == "linear" else hidden * (self.d + 2) + 1
        self.dual, self.dual_scale = self.d, 1.0
        self.device = device
        if device != "cpu":
            import torch

            self.gpu_x = torch.as_tensor(self.x, device=device)
            self.gpu_y = torch.as_tensor(self.y, device=device)

    def start(self, seed):
        rng = np.random.default_rng(seed)
        if self.model == "linear":
            theta = rng.normal(scale=0.01, size=self.primal)
        else:
            theta = np.r_[rng.normal(scale=0.45 / math.sqrt(self.d),
                                     size=self.hidden * self.d), np.zeros(self.hidden),
                          rng.normal(scale=0.3 / math.sqrt(self.hidden), size=self.hidden), 0.0]
        return np.r_[theta, np.zeros(self.dual)]

    def unpack(self, theta):
        end = self.hidden * self.d
        return (theta[:end].reshape(self.hidden, self.d),
                theta[end:end + self.hidden], theta[end + self.hidden:-1], theta[-1])

    def project_dual(self, dual):
        return ball(dual, self.epsilon)

    def newly_pinned(self, dual, previous):
        return bool(np.linalg.norm(dual) >= self.epsilon - 1e-10 and
                    np.linalg.norm(previous) < self.epsilon - 1e-10)

    def logits(self, theta, x):
        if self.model == "linear":
            return x @ theta[:-1] + theta[-1]
        matrix, bias, readout, offset = self.unpack(theta)
        return np.tanh(x @ matrix.T + bias) @ readout + offset

    def logits_input_gradients(self, theta, x):
        if self.model == "linear":
            return self.logits(theta, x), np.broadcast_to(theta[:-1], x.shape)
        matrix, bias, readout, offset = self.unpack(theta)
        activation = np.tanh(x @ matrix.T + bias)
        return activation @ readout + offset, ((1 - activation**2) * readout) @ matrix

    def _forward(self, theta, delta):
        positives = self.n_positive
        if self.model == "linear":
            logits = self.logits(theta, self.x)
            logits[:positives] += theta[:-1] @ delta
            return logits, None
        matrix, bias, readout, offset = self.unpack(theta)
        preactivation = self.x @ matrix.T + bias
        preactivation[:positives] += matrix @ delta
        activation = np.tanh(preactivation, out=preactivation)
        return activation @ readout + offset, activation

    def value(self, state):
        theta, delta = state[:self.primal], state[self.primal:]
        logits, _ = self._forward(theta, delta)
        return float(bce(logits, self.y).mean() + self.lam / 2 * (theta @ theta)
                     - self.mu / 2 * (delta @ delta))

    def _numpy_operator(self, state, erm=False):
        theta, delta = state[:self.primal], state[self.primal:]
        logits, activation = self._forward(theta, delta)
        error = (expit(logits) - self.y) / self.n
        pos = self.n_positive
        if self.model == "linear":
            positive_error = error[:pos].sum()
            gradient = np.r_[self.x.T @ error + positive_error * delta, error.sum()]
            adversary = positive_error * theta[:-1]
        else:
            matrix, _, readout, _ = self.unpack(theta)
            readout_grad = error @ activation
            hidden_grad = (1 - activation**2) * (error[:, None] * readout)
            positive_hidden = hidden_grad[:pos].sum(axis=0)
            matrix_grad = hidden_grad.T @ self.x
            matrix_grad += np.outer(positive_hidden, delta)
            gradient = np.r_[matrix_grad.ravel(), hidden_grad.sum(axis=0),
                             readout_grad, error.sum()]
            adversary = positive_hidden @ matrix
        gradient += self.lam * theta
        if erm:
            return np.r_[gradient, np.zeros(self.d)]
        return np.r_[gradient, self.mu * delta - adversary]

    def _gpu_operator(self, state, erm=False):
        import torch

        theta = torch.as_tensor(state[:self.primal], device=self.device)
        delta = torch.as_tensor(state[self.primal:], device=self.device)
        matrix, bias, readout, offset = self.unpack(theta)
        pos = self.n_positive
        hidden = self.gpu_x @ matrix.T
        hidden += bias
        hidden[:pos] += matrix @ delta
        hidden.tanh_()
        error = ((hidden @ readout + offset).sigmoid_() - self.gpu_y) / self.n
        readout_grad = error @ hidden
        hidden.square_().neg_().add_(1.0).mul_(error[:, None] * readout)
        positive_hidden = hidden[:pos].sum(dim=0)
        matrix_grad = torch.addr(hidden.T @ self.gpu_x, positive_hidden, delta)
        gradient = torch.cat((matrix_grad.ravel(), hidden.sum(dim=0),
                              readout_grad, error.sum().reshape(1))) + self.lam * theta
        adversary = torch.zeros_like(delta) if erm else self.mu * delta - positive_hidden @ matrix
        return torch.cat((gradient, adversary)).cpu().numpy()

    def operator(self, state):
        if self.device != "cpu":
            return self._gpu_operator(state)
        return self._numpy_operator(state)

    def erm_operator(self, state):
        if self.device != "cpu":
            return self._gpu_operator(state, erm=True)
        return self._numpy_operator(state, erm=True)

    def curvature_bound(self, state):
        theta = state[:self.primal]
        if self.model == "linear":
            return float(self.n_positive / (4 * self.n) * (theta[:-1] @ theta[:-1])
                         - self.mu)
        matrix, bias, readout, offset = self.unpack(theta)
        gram = matrix @ matrix.T
        last = self.hidden - 1
        scale = max(0., float(eigh(gram, subset_by_index=(last, last), eigvals_only=True)[0]))
        coarse = (self.n_positive / self.n * scale *
                  (0.25 * (readout @ readout) + 4 / (3 * math.sqrt(3)) *
                   np.max(np.abs(readout))))
        if self.mu == 0. or coarse - self.mu <= -.2:
            return coarse - self.mu
        refined = self.interval_hessian_upper(matrix, bias, readout, offset, gram, scale)
        return min(coarse, refined) - self.mu

    def interval_hessian_upper(self, matrix, bias, readout, offset, gram, scale):
        pos = self.n_positive
        center = self.x[:pos] @ matrix.T + bias
        shift = self.epsilon * np.sqrt(np.maximum(0., np.diag(gram)))
        low, high = np.tanh(center - shift), np.tanh(center + shift)
        positives, negatives = np.maximum(readout, 0.), np.minimum(readout, 0.)
        lower_logits = low @ positives + high @ negatives + offset
        upper_logits = high @ positives + low @ negatives + offset
        variance_prob = expit(np.clip(0., lower_logits, upper_logits))
        variance = variance_prob * (1 - variance_prob)

        min_derivative = 1 - np.maximum(low**2, high**2)
        max_derivative = 1 - np.clip(0., low, high)**2
        midpoint = .5 * (min_derivative + max_derivative) * readout
        half_width = .5 * (max_derivative - min_derivative) * readout
        midpoint_norm = np.sqrt(np.maximum(0., np.einsum("ij,ij->i", midpoint @ gram, midpoint)))
        jacobian_norm = midpoint_norm + math.sqrt(scale) * np.linalg.norm(half_width, axis=1)
        rank_upper = float(variance @ jacobian_norm**2 / self.n)

        critical = np.sign(readout) / math.sqrt(3)
        max_point = np.clip(critical, low, high)
        def upper_term(tanh_value):
            return 2. * readout * tanh_value * (1. - tanh_value**2)

        diagonal_caps = np.maximum.reduce((upper_term(low), upper_term(high),
                                           upper_term(max_point)))
        diagonal = expit(-lower_logits) @ np.maximum(diagonal_caps, 0.) / self.n
        root = np.sqrt(diagonal)
        weighted = root[:, None] * gram * root
        last = self.hidden - 1
        diagonal_upper = float(eigh(weighted, subset_by_index=(last, last),
                                    eigvals_only=True)[0])
        return rank_upper + diagonal_upper

    def inner_curvature(self, state, check_lanczos=False):
        theta, delta = state[:self.primal], state[self.primal:]
        logits, activation = self._forward(theta, delta)
        pos = self.n_positive
        probability = expit(logits[:pos])
        variance = probability * (1 - probability)
        if self.model == "linear":
            return float(variance.sum() / self.n * (theta[:-1] @ theta[:-1]) - self.mu)
        matrix, _, readout, _ = self.unpack(theta)
        positive_hidden = activation[:pos]
        tanh_prime = 1 - positive_hidden**2
        jacobian = tanh_prime * readout
        matrix_small = jacobian.T @ (variance[:, None] * jacobian)
        diagonal = ((probability - 1)[:, None] *
                    (-2 * positive_hidden * tanh_prime)).sum(axis=0) * readout
        matrix_small.flat[::self.hidden + 1] += diagonal
        matrix_small /= self.n
        def hvp(vector):
            return matrix.T @ (matrix_small @ (matrix @ vector)) - self.mu * vector

        _, triangular = np.linalg.qr(matrix.T, mode="reduced")
        compressed = triangular @ matrix_small @ triangular.T
        last = len(compressed) - 1
        greatest = float(eigh(compressed, subset_by_index=(last, last),
                              eigvals_only=True)[0]) - self.mu
        if self.d > len(compressed):
            greatest = max(greatest, -self.mu)
        if check_lanczos and self.d > 2:
            krylov = eigsh(LinearOperator((self.d, self.d), matvec=hvp, dtype=np.float64),
                           k=1, which="LA", v0=np.ones(self.d), tol=1e-11,
                           return_eigenvectors=False)[0]
            if not np.isclose(greatest, krylov, atol=1e-9, rtol=1e-9):
                raise ArithmeticError(f"Reduced Hessian disagrees with Lanczos: {greatest}, {krylov}")
        return greatest

    def diagnostics(self, state):
        return {**super().diagnostics(state), "lambda_max": self.inner_curvature(state),
                "uniform_curvature_bound": float(self.curvature_bound(state)),
                "delta_fraction": float(np.linalg.norm(state[self.primal:]) / self.epsilon)}


def linear_collapse_certificate(problem):
    prevalence = float(problem.y.mean())
    bias = brentq(lambda b: expit(b) - prevalence + problem.lam * b, -40., 40.)
    prevalence_mass = prevalence * (1 - expit(bias))
    gradient = (problem.x.T @ (expit(bias) - problem.y)) / problem.n
    delta = gradient / prevalence_mass
    state = np.r_[np.zeros(problem.d), bias, delta]
    minimum_radius = float(np.linalg.norm(delta))
    return {"regularization": problem.lam, "bias_at_zero_weights": bias,
            "prevalence": prevalence, "minimum_collapse_radius": minimum_radius,
            "training_radius": problem.epsilon,
            "zero_weight_saddle_exists": minimum_radius <= problem.epsilon,
            "unconstrained_stationarity_error": float(np.linalg.norm(problem.operator(state)))}

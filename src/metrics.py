import numpy as np
from sklearn.metrics import precision_recall_curve, roc_auc_score

from src.objectives import bce


def threshold(labels, logits):
    precision, recall, choices = precision_recall_curve(labels, logits)
    denominator = precision[:-1] + recall[:-1]
    score = np.divide(2 * precision[:-1] * recall[:-1], denominator,
                      out=np.zeros_like(denominator), where=denominator > 0)
    return float(choices[np.flatnonzero(score == score.max())[-1]])


def predict_metrics(labels, logits, cutoff):
    predicted = logits >= cutoff
    positive = labels == 1
    tp = int((predicted & positive).sum())
    return {"auc": float(roc_auc_score(labels, logits)),
            "f1": 2 * tp / (int(predicted.sum()) + int(positive.sum())),
            "malicious_recall": tp / int(positive.sum())}


def pgd_positive(problem, theta, x, radius, steps=20, restarts=2, seed=0):
    if radius == 0:
        return problem.logits(theta, x)
    rng = np.random.default_rng(seed)
    rows = []
    squared_radius = radius ** 2
    for start in range(0, len(x), 512):
        base = x[start:start + 512]
        best = problem.logits(theta, base)
        for restart in range(restarts):
            delta = np.zeros_like(base)
            if restart:
                noise = rng.standard_normal(base.shape)
                delta = noise * (radius * rng.random((len(base), 1)) **
                                 (1 / base.shape[1]) /
                                 np.linalg.norm(noise, axis=1, keepdims=True))
            for _ in range(steps):
                logits, gradient = problem.logits_input_gradients(theta, base + delta)
                best = np.minimum(best, logits)
                gradient = gradient / np.maximum(np.linalg.norm(gradient, axis=1, keepdims=True), 1e-30)
                delta -= 2.5 * radius / steps * gradient
                lengths = np.einsum("ij,ij->i", delta, delta)
                delta *= np.sqrt(squared_radius / np.maximum(lengths, squared_radius))[:, None]
            best = np.minimum(best, problem.logits(theta, base + delta))
        rows.append(best)
    return np.concatenate(rows)


def robust_metrics(problem, theta, x, y, cutoff, epsilon, seed=0):
    positives = x[y == 1]
    clean = problem.logits(theta, positives)
    attacked = pgd_positive(problem, theta, positives, epsilon, seed=seed)
    caught = clean >= cutoff
    robust = attacked >= cutoff
    scores = problem.logits(theta, x)
    scores[y == 1] = attacked
    result = {"robust_auc": float(roc_auc_score(y, scores)), "robust_recall": float(robust.mean()),
              "asr": float((caught & ~robust).sum() / caught.sum()) if caught.any() else None,
              "evaluation_gradient_calls_per_positive": 40}
    if problem.model == "linear":
        exact = clean - epsilon * np.linalg.norm(theta[:-1])
        result["pgd_linear_max_logit_error"] = float(np.max(np.abs(exact - attacked)))
    return result


def robust_auc(problem, theta, x, y, radius, seed=0):
    scores = problem.logits(theta, x)
    if radius:
        scores[y == 1] = pgd_positive(problem, theta, x[y == 1], radius, seed=seed)
    return float(roc_auc_score(y, scores))


def robust_validation_loss(problem, theta, x, y, epsilon):
    clean = problem.logits(theta, x)
    adversarial = clean.copy()
    positives = y == 1
    if problem.model == "linear":
        adversarial[positives] -= epsilon * np.linalg.norm(theta[:-1])
    else:
        adversarial[positives] = pgd_positive(problem, theta, x[positives], epsilon,
                                              steps=5, restarts=1)
    return float((bce(clean, y).mean() + bce(adversarial, y).mean()) / 2)

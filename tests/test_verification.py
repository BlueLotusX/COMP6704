import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import xlogy

from src.data import group_key, split_groups
from src.metrics import pgd_positive, threshold
from src.objectives import Adversarial, DRO, Synthetic, ball, simplex
from src.solvers import CALLS, SOLVERS, Settings, solve


def mock_data():
    rng = np.random.default_rng(2026)
    return rng.normal(size=(12, 5)), np.arange(12, dtype=np.float64) % 2


@pytest.mark.parametrize("kind", ["dro", "linear", "mlp"])
def test_gradients_match_central_finite_differences(kind):
    x, y = mock_data()
    problem = DRO(x, y) if kind == "dro" else Adversarial(x, y, model=kind, hidden=3, mu=0.4)
    state = problem.start(2) + np.linspace(-0.02, 0.02, problem.primal + problem.dual)
    operator = problem.operator(state)
    operator[problem.primal:] *= -1
    steps = np.eye(len(state)) * 1e-6
    differences = np.array([(problem.value(state + h) - problem.value(state - h)) /
                            (2e-6) for h in steps])
    assert np.max(np.abs(operator - differences)) < 1e-7


@pytest.mark.parametrize("vector", [np.array([3., 2., -4., 3.6]),
                                    np.array([-1., -1., -1., -1.]),
                                    np.random.default_rng(3).normal(size=50)])
def test_simplex_projection_kkt(vector):
    projected = simplex(vector)
    active = projected > 0
    multiplier = (vector - projected)[active].mean()
    assert abs(projected.sum() - 1) < 1e-12
    assert projected.min() >= 0
    assert np.max(np.abs((vector - projected)[active] - multiplier)) < 1e-12
    assert np.all(vector[~active] <= multiplier + 1e-12)


@pytest.mark.parametrize("radius", [0.1, 5.0])
def test_ball_projection_kkt(radius):
    vector = np.array([-1.5, 0.3, 2.5, 0.0])
    projected = ball(vector, radius)
    norm = np.linalg.norm(projected)
    dual = max(0., np.linalg.norm(vector) / radius - 1)
    assert norm <= radius + 1e-12
    assert np.linalg.norm(projected - vector + dual * projected) < 1e-12
    assert abs(dual * (norm - radius)) < 1e-12


def test_dro_exact_responses_and_certified_gap():
    y = np.array([1., 0., 1., 0.])
    problem = DRO(np.zeros((4, 2)), y)
    optimum = np.r_[np.zeros(3), np.full(4, .25)]
    optimum_cert = problem.gap(optimum)
    assert optimum_cert["gap_upper"] < 1e-10
    assert problem.diagnostics(optimum)["residual"] < 1e-12
    for p in (np.array([.2, .3, .27, .23]), np.array([.5, 0., .5, 0.]),
              np.array([1e-13, .5, 0., .5 - 1e-13])):
        theta = np.array([.1, -.4, .3])
        p_star = problem.best_dual(theta)
        numerical = minimize(lambda q: -problem.value(np.r_[theta, q]), np.full(4, .25),
                             constraints={"type": "eq", "fun": lambda q: q.sum() - 1},
                             bounds=[(0, 1)] * 4, method="SLSQP",
                             options={"ftol": 1e-13})
        assert np.linalg.norm(p_star - numerical.x) < 1e-7
        q = p @ y
        entropy = -xlogy(q, q) - xlogy(1 - q, 1 - q)
        truth = problem.value(np.r_[theta, p_star]) - entropy + problem.gamma / 2 * np.sum((p - .25)**2)
        gap = problem.gap(np.r_[theta, p])
        assert gap["gap_lower"] - 1e-13 <= truth <= gap["gap_upper"] + 1e-13
        assert gap["gap_width"] < 1e-10


@pytest.mark.parametrize("kind", ["linear", "mlp"])
def test_curvature_bound_matches_hessian_and_lanczos(kind):
    x, y = mock_data()
    problem = Adversarial(x, y, model=kind, hidden=3, mu=.3)
    state = problem.start(9)
    local = problem.inner_curvature(state, check_lanczos=True)
    h = np.eye(problem.dual) * 1e-5
    h = np.c_[np.zeros((problem.dual, problem.primal)), h]
    hessian = np.column_stack([-(problem.operator(state + dx)[problem.primal:] -
                                 problem.operator(state - dx)[problem.primal:]) /
                               2e-5 for dx in h])
    assert abs(local - np.linalg.eigvalsh(hessian)[-1]) < 1e-8
    assert local <= problem.curvature_bound(state) + 1e-12


@pytest.mark.parametrize("solver", SOLVERS)
def test_bilinear_and_oracle_accounting(solver):
    problem = Synthetic([[1.]])
    start = np.array([0.8, 0.6])
    step = .2 if solver == "Sim-GDA" else .3
    final, log = solve(problem, start, solver, Settings(step, step), 240,
                       every=60, save_path=True)
    if solver == "Sim-GDA":
        assert np.linalg.norm(final) > 10.
    elif solver != "Alt-GDA":
        assert np.linalg.norm(final) < 1e-2
    assert log["nfe"] == 0
    assert log["nge"] == 240
    assert log["nge"] == (len(log["trajectory"]) - 1) * CALLS[solver]
    assert log["diagnostic_nge"] == len(log["history"])


def test_repeatability_and_metric_freeze():
    x, y = mock_data()
    problem = Adversarial(x, y, model="mlp", hidden=3, mu=2.0)
    settings = Settings(.4, .1, freeze=4)
    left, a = solve(problem, problem.start(5), "BAT-GRAAL", settings, 30, every=1)
    right, b = solve(problem, problem.start(5), "BAT-GRAAL", settings, 30, every=1)
    np.testing.assert_array_equal(left, right)
    assert [row["beta"] for row in a["history"]] == [row["beta"] for row in b["history"]]
    assert len({row["beta"] for row in a["history"][5:]}) == 1


def test_grouping_and_independent_linear_pgd():
    keys = np.array([group_key(text) for text in ("Foo bar", " foo  BAR ", "X", "Y", "Z")])
    assert keys[0] == keys[1]
    train, val = split_groups(np.array([1, 0, 1, 0, 1]), keys)
    assert not set(keys[train]).intersection(keys[val])
    x, y = mock_data()
    problem = Adversarial(x, y)
    theta = problem.start(7)[:problem.primal]
    attained = pgd_positive(problem, theta, x, .25)
    exact = problem.logits(theta, x) - .25 * np.linalg.norm(theta[:-1])
    np.testing.assert_allclose(attained, exact, atol=1e-12)
    assert threshold(np.array([0, 1]), np.array([-.1, .2])) == .2


def test_beavertails_grouped_test_is_large_and_disjoint():
    from src.data import ARTIFACTS

    with np.load(ARTIFACTS / "embeddings" / "beaver_grouped.npz") as data:
        train, val, test = (set(data["keys"][data[name]]) for name in ("train", "val", "test"))
        assert len(data["test"]) > 3000
        assert not (train & val or train & test or val & test)
        assert sum(len(data[name]) for name in ("train", "val", "test")) == len(data["keys"])


def test_bat_neutral_initialization_and_exact_freeze_reset():
    from src.solvers import Oracle, Solver

    problem = Synthetic([[1.]], .1, 3.)
    settings = Settings(.1, .001, freeze=4)
    solver = Solver("BAT-GRAAL", problem, settings)
    oracle = Oracle(problem)
    assert solver.beta == 1.0 and solver.eta == pytest.approx(.01)
    point = problem.start(9)
    for k in range(7):
        old_beta = solver.beta
        point = solver.step(point, oracle)
        assert .5 <= (solver.beta / old_beta) <= 2.
        if k == 4:
            assert solver.adaptive_theta == 1.
        if k > 4:
            assert solver.beta == old_beta
    assert oracle.nge == 7


def test_robust_auc_is_threshold_independent():
    from src.metrics import robust_auc, robust_metrics

    x = np.array([[-.1], [0.], [.12], [.4]], dtype=np.float64)
    y = np.array([0., 0., 1., 1.])
    problem = Adversarial(x, y)
    theta = np.array([1., 0.])
    easy = robust_metrics(problem, theta, x, y, -.2, .2)
    strict = robust_metrics(problem, theta, x, y, .3, .2)
    assert easy["robust_recall"] != strict["robust_recall"]
    assert easy["robust_auc"] == strict["robust_auc"] == pytest.approx(.75)
    assert robust_auc(problem, theta, x, y, 0.) == 1.


def test_linear_collapse_is_a_feasible_saddle_only_above_critical_radius():
    from src.objectives import linear_collapse_certificate

    x = np.array([[-.2], [-.2], [.2], [.2]])
    y = np.array([0., 0., 1., 1.])
    small = linear_collapse_certificate(Adversarial(x, y, epsilon=.2))
    large = linear_collapse_certificate(Adversarial(x, y, epsilon=.5))
    assert small["minimum_collapse_radius"] == pytest.approx(.4)
    assert not small["zero_weight_saddle_exists"]
    assert large["zero_weight_saddle_exists"]
    assert large["unconstrained_stationarity_error"] < 1e-12


def test_bat_skips_a_newly_active_ball_boundary():
    from src.solvers import Oracle, Solver

    problem = Adversarial(np.array([[-.2], [.2]]), np.array([0., 1.]))
    engine = Solver("BAT-GRAAL", problem, Settings(.1, .1))
    oracle = Oracle(problem)
    engine.step(np.array([.2, 0., 0.]), oracle)
    engine.step(np.array([.3, 0., problem.epsilon]), oracle)
    assert engine.boundary_skips == 1
    assert engine.metric_updates == 0
    assert engine.beta == 1.


def test_mlp_interval_certificate_bounds_hessian_over_ball():
    x, y = mock_data()
    problem = Adversarial(x, y, model="mlp", hidden=3, mu=.05)
    state = problem.start(8)
    w, b, v, a = problem.unpack(state[:problem.primal] * 3)
    state[:problem.primal] *= 3
    gram = w @ w.T
    bound = problem.interval_hessian_upper(w, b, v, a, gram, np.linalg.eigvalsh(gram)[-1])
    rng = np.random.default_rng(18)
    for _ in range(30):
        state[problem.primal:] = ball(rng.normal(size=problem.dual), problem.epsilon)
        assert problem.inner_curvature(state) + problem.mu <= bound + 1e-12

"""
When a mixed-model fit is run a second time, and which point is kept.

A fit is one complete run of the optimiser for a gene. fit_lmm has two settings
that can add a run:

    restart         True by default. A run that exits with any flag other than
                    0 is followed by one more run from the point at which it
                    stopped.
    boundary_check  "step" by default. Applied to a converged fit with a
                    variance parameter (theta) at exactly zero.
                    "step": each zero theta in turn is set to 0.001 and the
                    criterion evaluated once. If it falls by more than 1e-10,
                    the fit is run once more from the point at which it stopped.
                    "two_start": the fit is run once more from a start of 1 for
                    every theta. No step test is made.
                    "none": nothing.

The rules tested here:

    1. With restart on, a clean second run makes the fit converged. An unclean
       second run makes it converged only if the two runs' criteria agree to
       within 1e-8. There is never a third run of this kind. A run that stops
       at its evaluation limit is unclean, like any other flag but 0.
    2. A stop with every theta at zero and an unclean exit is run again like any
       other. If the point kept after that run has every theta at zero, the fit
       is converged whatever the two flags, and then gets the boundary check
       like any other converged fit with a theta at zero.
    3. With restart off the rules are those of 0.1.2: flags 0 and 1 are
       converged, and a stop with every theta at zero is converged whatever the
       flag.
    4. Of two runs, the point with the lower criterion is kept. Under
       "two_start" the second point must be lower by more than 1e-8.
    5. An extra run made by the boundary check cannot turn a converged fit into
       a failed one, whatever its exit flag.
    6. A gene has at most three runs: the first, one restart, one from the
       boundary check.
    7. restart=False with boundary_check="none" makes one run and one
       evaluation after it, as 0.1.2 does.
    8. The diagnostics record each run's exit flag and evaluation count,
       whether a restart happened, the largest fall seen by the step test,
       whether the boundary check made a run, and whether its point was kept.

No optimiser is run. Py-BOBYQA is replaced by a stand-in that returns a
scripted stopping point and exit flag for each call and records the start and
the first radius it was given. The criterion is the fitter's own, so "lower" in
these tests means lower on the surface fit_lmm minimises.

Real data supplies too few of these cases to test with: in 910,794 fits of the
Wells 2025 and Perez 2022 validation data, 24 exited uncleanly and 5 boundary
fits failed the step test.

Not covered here: the L-BFGS-B path, which has no exit flag of this kind; a
caller-supplied starting theta, where the older restart_edge argument also
acts; precision weights, which do not enter these rules; two runs whose
criteria tie at different points.
"""

from dataclasses import dataclass
from functools import cache

import numpy as np
import pytest
from scipy.optimize import minimize

from dreampy import fitting

SEED = 11
REML = True

# The constants of the rules.
STEP = 1e-3
STEP_THRESHOLD = 1e-10
AGREEMENT = 1e-8

# Py-BOBYQA's exit flags, as fit_lmm reads them.
CLEAN = 0
EVALUATION_LIMIT = 1
SLOW_PROGRESS = 2
LINEAR_ALGEBRA = -3
UNCLEAN_FLAGS = [EVALUATION_LIMIT, SLOW_PROGRESS, LINEAR_ALGEBRA]

N_DONORS = 6
N_BATCHES = 4
N_SAMPLES = N_DONORS * N_BATCHES
SD_NOISE = 0.3


# ---------------------------------------------------------------------------
# The genes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Gene:
    """One simulated gene, its design, and the optimum of the fitter's criterion."""

    y: np.ndarray
    X: np.ndarray
    Z: np.ndarray
    block_sizes: tuple
    optimum: tuple

    @property
    def k(self):
        return len(self.block_sizes)

    def criterion(self, theta):
        theta = np.atleast_1d(np.asarray(theta, dtype=float))
        return float(
            fitting.profile_loglik(
                theta,
                self.y,
                self.X,
                self.Z,
                np.ones(len(self.y)),
                list(self.block_sizes),
                reml=REML,
            ).deviance
        )

    def fit(self, **settings):
        return fitting.fit_lmm(
            self.y, self.X, self.Z, list(self.block_sizes), reml=REML, **settings
        )


def _indicator(labels):
    levels = np.unique(labels)
    return (labels[:, None] == levels[None, :]).astype(float)


def _centred(values, labels):
    """Remove each group's mean."""
    out = values.copy()
    for level in np.unique(labels):
        out[labels == level] -= out[labels == level].mean()
    return out


def _unit(values):
    values = values - values.mean()
    return values / values.std(ddof=1)


@cache
def _gene(name):
    """
    Every donor has one sample in every batch, and condition alternates within
    both, so the three are orthogonal.

    The noise has its donor means and its batch means removed. A grouping that
    is given no effect then has a between-group variance of exactly zero, and
    zero is the optimum for its theta by construction, not by luck of the draw.

        "both"        a donor effect and a batch effect
        "donor_only"  a donor effect; zero is the optimum for batch
        "neither"     zero is the optimum for both
        "one_effect"  a model with the donor intercept alone, with a donor effect
    """
    sd_donor, sd_batch, with_batch = {
        "both": (1.0, 1.0, True),
        "donor_only": (1.0, 0.0, True),
        "neither": (0.0, 0.0, True),
        "one_effect": (1.0, 0.0, False),
    }[name]

    rng = np.random.default_rng(SEED)
    donor = np.repeat(np.arange(N_DONORS), N_BATCHES)
    batch = np.tile(np.arange(N_BATCHES), N_DONORS)
    condition = ((donor + batch) % 2).astype(float)

    noise = _centred(_centred(rng.normal(0.0, SD_NOISE, N_SAMPLES), donor), batch)
    donor_effect = _unit(rng.normal(size=N_DONORS))
    batch_effect = _unit(rng.normal(size=N_BATCHES))

    y = (
        5.0
        + 0.5 * condition
        + sd_donor * donor_effect[donor]
        + sd_batch * batch_effect[batch]
        + noise
    )
    X = np.column_stack([np.ones(N_SAMPLES), condition])
    if with_batch:
        Z = np.hstack([_indicator(donor), _indicator(batch)])
        block_sizes = (N_DONORS, N_BATCHES)
    else:
        Z = _indicator(donor)
        block_sizes = (N_DONORS,)

    bare = Gene(y, X, Z, block_sizes, optimum=())
    return Gene(y, X, Z, block_sizes, optimum=_reference_optimum(bare))


def _reference_optimum(gene):
    """Derivative-free search from several starts, and from each with a theta held at zero."""
    k = gene.k
    candidates = [np.zeros(k)]
    for mask in range(2**k):
        free = np.array([(mask >> i) & 1 for i in range(k)], dtype=bool)
        if not free.any():
            continue

        def objective(v, free=free):
            theta = np.zeros(k)
            theta[free] = np.abs(v)
            return gene.criterion(theta)

        for start in (0.3, 1.0, 3.0):
            found = minimize(
                objective,
                np.full(int(free.sum()), start),
                method="Nelder-Mead",
                options={"xatol": 1e-10, "fatol": 1e-13, "maxiter": 5000, "maxfev": 5000},
            )
            theta = np.zeros(k)
            theta[free] = np.abs(found.x)
            theta[theta < fitting._THETA_SNAP_ZERO] = 0.0
            candidates.append(theta)
    best = min(candidates, key=gene.criterion)
    return tuple(float(t) for t in best)


def _off(gene):
    """A point inside the bounds that is not the optimum: every theta 5% too large."""
    return tuple(1.05 * t for t in gene.optimum)


def _further_off(gene):
    return tuple(1.25 * t for t in gene.optimum)


def _far(gene):
    """A point whose criterion is higher than at all-zero theta: the first theta far too large."""
    return (30.0,) + tuple(0.0 for _ in gene.optimum[1:])


def _with_zero(gene, component):
    """The optimum with one theta wrongly set to zero."""
    theta = list(gene.optimum)
    theta[component] = 0.0
    return tuple(theta)


# ---------------------------------------------------------------------------
# The stand-in for Py-BOBYQA
# ---------------------------------------------------------------------------


class _Exit:
    """What pybobyqa.solve returns, as far as fit_lmm reads it."""

    EXIT_SUCCESS = 0
    EXIT_MAXFUN_WARNING = 1

    def __init__(self, x, f, flag, nf):
        self.x = x
        self.f = f
        self.flag = flag
        self.nf = nf
        self.msg = f"scripted exit, flag {flag}"


class ScriptedOptimiser:
    """
    Returns the next (stopping point, exit flag, evaluations) of its script on
    each call. A call past the end of the script repeats the last entry, so a
    test that counts calls sees every call; an error raised here would be
    caught by fit_lmm and turned into an L-BFGS-B run.
    """

    def __init__(self, script):
        self.script = list(script)
        self.calls = []
        self.inside = False

    def solve(self, objfun, x0, bounds=None, rhobeg=None, rhoend=None, maxfun=None, **_):
        self.calls.append({"x0": np.array(x0, dtype=float), "rhobeg": rhobeg, "maxfun": maxfun})
        stop, flag, nf = self.script[min(len(self.calls), len(self.script)) - 1]
        x = np.array(stop, dtype=float)
        self.inside = True
        try:
            f = objfun(x)
        finally:
            self.inside = False
        return _Exit(x, f, flag, nf)


class Harness:
    def __init__(self, optimiser):
        self.optimiser = optimiser
        self.evaluations_outside_runs = 0

    @property
    def calls(self):
        return self.optimiser.calls


@pytest.fixture
def scripted(monkeypatch):
    """Install a scripted optimiser and count criterion evaluations made outside its runs."""

    def install(*script):
        optimiser = ScriptedOptimiser(script)
        harness = Harness(optimiser)
        real = fitting.profile_loglik

        def counting(*args, **kwargs):
            if not optimiser.inside:
                harness.evaluations_outside_runs += 1
            return real(*args, **kwargs)

        monkeypatch.setattr(fitting, "pybobyqa", optimiser, raising=False)
        monkeypatch.setattr(fitting, "PYBOBYQA_AVAILABLE", True)
        monkeypatch.setattr(fitting, "profile_loglik", counting)
        return harness

    return install


def _usual_radius(start):
    """fit_lmm's rule for the first radius of a run."""
    return max(float(np.mean(start)) * 0.5, 0.1)


def _assert_theta(result, expected):
    np.testing.assert_allclose(
        result.theta, np.asarray(expected, dtype=float), rtol=1e-12, atol=0.0
    )


def _assert_started_from(call, point):
    """The run started at the point, apart from fit_lmm lifting a zero start to 1e-6."""
    np.testing.assert_allclose(call["x0"], np.asarray(point, dtype=float), rtol=1e-12, atol=1e-6)
    assert call["rhobeg"] == pytest.approx(_usual_radius(point), rel=1e-5)


# ---------------------------------------------------------------------------
# The premises of the tests
# ---------------------------------------------------------------------------


def _step_test_fall(gene, theta):
    """The largest fall of the criterion when one zero theta is set to STEP."""
    at_stop = gene.criterion(theta)
    falls = []
    for i, value in enumerate(theta):
        if value == 0.0:
            stepped = np.array(theta, dtype=float)
            stepped[i] = STEP
            falls.append(at_stop - gene.criterion(stepped))
    return max(falls)


def test_the_simulated_genes_are_what_the_tests_assume():
    both = _gene("both")
    assert min(both.optimum) > 0.5
    assert both.criterion(_off(both)) - both.criterion(both.optimum) > 100 * AGREEMENT
    assert both.criterion(_further_off(both)) - both.criterion(_off(both)) > 100 * AGREEMENT
    assert both.criterion(np.ones(2)) - both.criterion(both.optimum) > 100 * AGREEMENT
    assert both.criterion(_far(both)) - both.criterion((0.0, 0.0)) > 1.0
    for wrong in [_with_zero(both, 0), _with_zero(both, 1), (0.0, 0.0)]:
        assert both.criterion(wrong) - both.criterion(both.optimum) > 1.0
        assert _step_test_fall(both, wrong) > 100 * STEP_THRESHOLD

    donor_only = _gene("donor_only")
    assert donor_only.optimum[0] > 0.5
    assert donor_only.optimum[1] == 0.0
    assert _step_test_fall(donor_only, donor_only.optimum) < 0.0

    neither = _gene("neither")
    assert neither.optimum == (0.0, 0.0)
    assert _step_test_fall(neither, neither.optimum) < 0.0
    assert neither.criterion(np.ones(2)) - neither.criterion(neither.optimum) > 1.0

    one_effect = _gene("one_effect")
    assert one_effect.optimum[0] > 0.5
    assert _step_test_fall(one_effect, (0.0,)) > 100 * STEP_THRESHOLD


# ---------------------------------------------------------------------------
# 1. An unclean exit, with restart on (the default)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("flag", UNCLEAN_FLAGS)
def test_an_unclean_exit_is_followed_by_one_run_from_where_it_stopped(scripted, flag):
    gene = _gene("both")
    run = scripted((_off(gene), flag, 40), (gene.optimum, CLEAN, 30))

    result = gene.fit()

    assert len(run.calls) == 2
    _assert_started_from(run.calls[1], _off(gene))
    assert run.calls[1]["maxfun"] == run.calls[0]["maxfun"]
    assert result.converged
    _assert_theta(result, gene.optimum)

    diagnostics = result.diagnostics
    assert diagnostics.restarted is True
    assert tuple(diagnostics.exit_flags) == (flag, CLEAN)
    assert tuple(diagnostics.n_feval_runs) == (40, 30)
    assert diagnostics.n_runs == 2
    assert diagnostics.boundary_rerun is False


def test_a_clean_exit_is_not_followed_by_another_run(scripted):
    gene = _gene("both")
    run = scripted((gene.optimum, CLEAN, 40))

    result = gene.fit()

    assert len(run.calls) == 1
    assert result.converged
    _assert_theta(result, gene.optimum)

    diagnostics = result.diagnostics
    assert diagnostics.restarted is False
    assert tuple(diagnostics.exit_flags) == (CLEAN,)
    assert tuple(diagnostics.n_feval_runs) == (40,)
    assert diagnostics.n_runs == 1
    assert diagnostics.step_test_drop is None
    assert diagnostics.boundary_rerun is False
    assert diagnostics.boundary_rerun_kept is None


def test_a_restart_that_stops_higher_does_not_replace_the_first_point(scripted):
    gene = _gene("both")
    run = scripted((_off(gene), SLOW_PROGRESS, 40), (_further_off(gene), CLEAN, 30))

    result = gene.fit()

    assert len(run.calls) == 2
    assert result.converged
    _assert_theta(result, _off(gene))


@pytest.mark.parametrize("flag", UNCLEAN_FLAGS)
def test_two_unclean_exits_at_the_same_criterion_are_a_converged_fit(scripted, flag):
    gene = _gene("both")
    run = scripted((_off(gene), flag, 40), (_off(gene), flag, 30))

    result = gene.fit()

    assert len(run.calls) == 2
    assert result.converged
    _assert_theta(result, _off(gene))
    assert tuple(result.diagnostics.exit_flags) == (flag, flag)


@pytest.mark.parametrize(
    "first_flag, second_flag",
    [
        (EVALUATION_LIMIT, EVALUATION_LIMIT),
        (SLOW_PROGRESS, SLOW_PROGRESS),
        (SLOW_PROGRESS, LINEAR_ALGEBRA),
        (EVALUATION_LIMIT, SLOW_PROGRESS),
    ],
)
def test_two_unclean_exits_at_different_criteria_are_not_converged(
    scripted, first_flag, second_flag
):
    gene = _gene("both")
    # The script's last entry repeats, so a third run would be counted.
    run = scripted((_further_off(gene), first_flag, 40), (_off(gene), second_flag, 30))

    result = gene.fit()

    assert not result.converged
    assert len(run.calls) == 2
    assert tuple(result.diagnostics.exit_flags) == (first_flag, second_flag)
    if first_flag != second_flag:
        assert str(first_flag) in result.message
        assert str(second_flag) in result.message


def test_a_fit_that_is_not_converged_gets_no_boundary_check(scripted):
    gene = _gene("both")
    wrong = _with_zero(gene, 1)
    higher = (1.25 * wrong[0], 0.0)
    run = scripted((higher, SLOW_PROGRESS, 40), (wrong, SLOW_PROGRESS, 30))

    result = gene.fit()

    assert not result.converged
    assert len(run.calls) == 2
    assert result.diagnostics.step_test_drop is None
    assert result.diagnostics.boundary_rerun is False


# ---------------------------------------------------------------------------
# 2. A stop with every theta at zero
# ---------------------------------------------------------------------------


def test_an_unclean_stop_at_zero_is_run_again_and_can_leave_zero(scripted):
    gene = _gene("both")
    run = scripted(((0.0, 0.0), LINEAR_ALGEBRA, 20), (gene.optimum, CLEAN, 30))

    result = gene.fit()

    assert len(run.calls) == 2
    _assert_started_from(run.calls[1], (0.0, 0.0))
    assert result.converged
    _assert_theta(result, gene.optimum)
    assert not np.any(result.hit_lower_bound)


@pytest.mark.parametrize("second_flag", [CLEAN, LINEAR_ALGEBRA])
def test_an_unclean_stop_at_zero_that_is_the_optimum_is_confirmed_by_the_restart(
    scripted, second_flag
):
    gene = _gene("neither")
    run = scripted(((0.0, 0.0), LINEAR_ALGEBRA, 20), ((0.0, 0.0), second_flag, 30))

    result = gene.fit()

    # Two runs: the restart, and no run from the step test, which sees no fall.
    assert len(run.calls) == 2
    assert result.converged
    _assert_theta(result, (0.0, 0.0))
    assert np.all(result.hit_lower_bound)
    assert result.diagnostics.restarted is True
    assert result.diagnostics.boundary_rerun is False
    assert result.diagnostics.step_test_drop <= STEP_THRESHOLD


def test_two_unclean_exits_are_a_converged_fit_when_the_point_kept_is_all_zero(scripted):
    # Zero is the optimum for this gene. The first run stopped away from it, so
    # the two criteria differ and the agreement rule does not apply.
    gene = _gene("neither")
    away = (0.4, 0.4)
    assert gene.criterion(away) - gene.criterion((0.0, 0.0)) > 100 * AGREEMENT
    run = scripted((away, SLOW_PROGRESS, 40), ((0.0, 0.0), LINEAR_ALGEBRA, 30))

    result = gene.fit()

    # Two runs: the restart, and no run from the step test, which sees no fall.
    assert len(run.calls) == 2
    assert result.converged
    _assert_theta(result, (0.0, 0.0))
    assert np.all(result.hit_lower_bound)
    assert result.diagnostics.restarted is True
    assert result.diagnostics.step_test_drop <= STEP_THRESHOLD
    assert result.diagnostics.boundary_rerun is False


@pytest.mark.parametrize("boundary_check", ["step", "two_start"])
@pytest.mark.parametrize("third_flag", [CLEAN, SLOW_PROGRESS])
def test_a_wrong_all_zero_accepted_after_two_unclean_exits_is_caught_by_the_boundary_check(
    scripted, boundary_check, third_flag
):
    gene = _gene("both")
    run = scripted(
        (_far(gene), SLOW_PROGRESS, 40),
        ((0.0, 0.0), LINEAR_ALGEBRA, 30),
        (gene.optimum, third_flag, 20),
    )

    result = gene.fit(boundary_check=boundary_check)

    assert len(run.calls) == 3
    assert result.converged
    _assert_theta(result, gene.optimum)
    assert not np.any(result.hit_lower_bound)

    diagnostics = result.diagnostics
    assert diagnostics.restarted is True
    assert diagnostics.boundary_rerun is True
    assert diagnostics.boundary_rerun_kept is True
    assert tuple(diagnostics.exit_flags) == (SLOW_PROGRESS, LINEAR_ALGEBRA, third_flag)


def test_an_all_zero_accepted_after_two_unclean_exits_is_not_checked_when_the_check_is_off(
    scripted,
):
    gene = _gene("both")
    run = scripted((_far(gene), SLOW_PROGRESS, 40), ((0.0, 0.0), LINEAR_ALGEBRA, 30))

    result = gene.fit(boundary_check="none")

    assert len(run.calls) == 2
    assert result.converged
    _assert_theta(result, (0.0, 0.0))
    assert result.diagnostics.step_test_drop is None
    assert result.diagnostics.boundary_rerun is False


def test_an_all_zero_stop_that_is_not_the_point_kept_does_not_make_the_fit_converged(scripted):
    # The restart stopped at zero, but the first run's point is lower and is the
    # one kept. The exception is about the point kept, not about any run.
    gene = _gene("both")
    run = scripted((_off(gene), SLOW_PROGRESS, 40), ((0.0, 0.0), LINEAR_ALGEBRA, 30))

    result = gene.fit()

    assert len(run.calls) == 2
    assert not result.converged


def test_an_unclean_exit_away_from_zero_after_a_stop_at_zero_is_not_converged(scripted):
    gene = _gene("both")
    run = scripted(((0.0, 0.0), LINEAR_ALGEBRA, 20), (_off(gene), SLOW_PROGRESS, 30))

    result = gene.fit()

    assert len(run.calls) == 2
    assert not result.converged


# ---------------------------------------------------------------------------
# 3. With restart off, the rules of 0.1.2
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "gene_name, stop, flag, converged",
    [
        pytest.param("both", "off", CLEAN, True, id="flag_0"),
        pytest.param("both", "off", EVALUATION_LIMIT, True, id="evaluation_limit"),
        pytest.param("both", "off", SLOW_PROGRESS, False, id="slow_progress"),
        pytest.param("both", "off", LINEAR_ALGEBRA, False, id="linear_algebra_away_from_zero"),
        pytest.param("both", "zero", LINEAR_ALGEBRA, True, id="linear_algebra_at_zero"),
        pytest.param("both", "zero", SLOW_PROGRESS, True, id="slow_progress_at_zero"),
        pytest.param(
            "both", "one_zero", SLOW_PROGRESS, False, id="slow_progress_with_one_theta_at_zero"
        ),
    ],
)
def test_with_restart_off_convergence_is_judged_as_in_0_1_2(
    scripted, gene_name, stop, flag, converged
):
    gene = _gene(gene_name)
    point = {"off": _off(gene), "zero": (0.0, 0.0), "one_zero": _with_zero(gene, 1)}[stop]
    run = scripted((point, flag, 40))

    result = gene.fit(restart=False, boundary_check="none")

    assert len(run.calls) == 1
    assert result.converged is converged
    _assert_theta(result, point)
    assert result.diagnostics.restarted is False
    assert tuple(result.diagnostics.exit_flags) == (flag,)


def test_with_both_settings_off_there_is_one_run_and_one_evaluation_after_it(scripted):
    gene = _gene("both")
    wrong = _with_zero(gene, 1)
    run = scripted((wrong, CLEAN, 40))

    result = gene.fit(restart=False, boundary_check="none")

    assert len(run.calls) == 1
    # The one evaluation is fit_lmm's recomputation at the point it reports.
    assert run.evaluations_outside_runs == 1
    assert result.converged
    _assert_theta(result, wrong)
    assert result.diagnostics.step_test_drop is None


def test_restart_acts_without_the_boundary_check(scripted):
    gene = _gene("both")
    wrong = _with_zero(gene, 1)
    run = scripted((wrong, SLOW_PROGRESS, 40), (wrong, CLEAN, 30))

    result = gene.fit(boundary_check="none")

    assert len(run.calls) == 2
    assert result.converged
    _assert_theta(result, wrong)
    assert result.diagnostics.step_test_drop is None
    assert result.diagnostics.boundary_rerun is False


def test_the_boundary_check_acts_without_restart(scripted):
    gene = _gene("both")
    wrong = _with_zero(gene, 1)
    run = scripted((wrong, CLEAN, 40), (gene.optimum, CLEAN, 30))

    result = gene.fit(restart=False)

    assert len(run.calls) == 2
    assert result.converged
    _assert_theta(result, gene.optimum)
    assert result.diagnostics.restarted is False
    assert result.diagnostics.boundary_rerun is True


# ---------------------------------------------------------------------------
# 4. The step test (the default boundary check)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "gene_name, stop",
    [
        pytest.param("both", "donor_zero", id="donor_wrongly_zero"),
        pytest.param("both", "batch_zero", id="batch_wrongly_zero"),
        pytest.param("both", "all_zero", id="both_wrongly_zero"),
        pytest.param("both", "below_snap", id="batch_stopped_below_the_snap_to_zero"),
        pytest.param("one_effect", "all_zero", id="one_random_effect"),
    ],
)
def test_a_zero_that_fails_the_step_test_is_run_again_from_where_it_stopped(
    scripted, gene_name, stop
):
    gene = _gene(gene_name)
    wrong = {
        "donor_zero": _with_zero(gene, 0),
        "batch_zero": _with_zero(gene, gene.k - 1),
        "all_zero": tuple(0.0 for _ in range(gene.k)),
        "below_snap": _with_zero(gene, gene.k - 1),
    }[stop]
    returned = list(wrong)
    if stop == "below_snap":
        # fit_lmm sets a theta under 1e-6 to zero; the check applies after that.
        returned[-1] = 5e-7
    run = scripted((tuple(returned), CLEAN, 40), (gene.optimum, CLEAN, 30))

    result = gene.fit()

    assert len(run.calls) == 2
    _assert_started_from(run.calls[1], wrong)
    assert result.converged
    _assert_theta(result, gene.optimum)
    assert not np.any(result.hit_lower_bound)

    diagnostics = result.diagnostics
    assert diagnostics.restarted is False
    assert diagnostics.boundary_rerun is True
    assert diagnostics.boundary_rerun_kept is True
    assert diagnostics.step_test_drop == pytest.approx(_step_test_fall(gene, wrong), rel=1e-6)
    assert diagnostics.step_test_drop > STEP_THRESHOLD
    assert tuple(diagnostics.exit_flags) == (CLEAN, CLEAN)
    assert tuple(diagnostics.n_feval_runs) == (40, 30)


@pytest.mark.parametrize("gene_name", ["donor_only", "neither"])
def test_a_zero_that_passes_the_step_test_gets_no_extra_run(scripted, gene_name):
    gene = _gene(gene_name)
    run = scripted((gene.optimum, CLEAN, 40))

    result = gene.fit()

    assert len(run.calls) == 1
    assert result.converged
    _assert_theta(result, gene.optimum)
    np.testing.assert_array_equal(result.hit_lower_bound, np.array(gene.optimum) == 0.0)

    diagnostics = result.diagnostics
    assert diagnostics.step_test_drop is not None
    assert diagnostics.step_test_drop <= STEP_THRESHOLD
    assert diagnostics.step_test_drop == pytest.approx(
        _step_test_fall(gene, gene.optimum), rel=1e-6
    )
    assert diagnostics.boundary_rerun is False
    assert diagnostics.boundary_rerun_kept is None


def test_an_interior_fit_gets_no_step_test(scripted):
    gene = _gene("both")
    run = scripted((gene.optimum, CLEAN, 40))

    result = gene.fit()

    assert len(run.calls) == 1
    assert run.evaluations_outside_runs == 1
    assert result.diagnostics.step_test_drop is None


def test_a_run_from_the_step_test_that_stops_higher_is_not_kept(scripted):
    gene = _gene("both")
    wrong = _with_zero(gene, 1)
    higher = (1.25 * wrong[0], 0.0)
    assert gene.criterion(higher) > gene.criterion(wrong)
    run = scripted((wrong, CLEAN, 40), (higher, CLEAN, 30))

    result = gene.fit()

    assert len(run.calls) == 2
    assert result.converged
    _assert_theta(result, wrong)
    assert result.diagnostics.boundary_rerun is True
    assert result.diagnostics.boundary_rerun_kept is False


# ---------------------------------------------------------------------------
# 5. Two starts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gene_name", ["both", "one_effect"])
def test_two_start_runs_a_boundary_fit_again_from_one(scripted, gene_name):
    gene = _gene(gene_name)
    wrong = _with_zero(gene, gene.k - 1)
    run = scripted((wrong, CLEAN, 40), (gene.optimum, CLEAN, 30))

    result = gene.fit(boundary_check="two_start")

    assert len(run.calls) == 2
    np.testing.assert_array_equal(run.calls[1]["x0"], np.ones(gene.k))
    assert run.calls[1]["rhobeg"] == pytest.approx(_usual_radius(np.ones(gene.k)))
    assert result.converged
    _assert_theta(result, gene.optimum)

    diagnostics = result.diagnostics
    assert diagnostics.boundary_rerun is True
    assert diagnostics.boundary_rerun_kept is True
    assert diagnostics.step_test_drop is None
    # The first run's evaluation at its stop is inside the run. Outside: the
    # criterion of each of the two points, and the recomputation, at most.
    assert run.evaluations_outside_runs <= 3


@pytest.mark.parametrize("second", ["same_point", "higher_point"])
def test_two_start_keeps_the_first_point_unless_the_second_is_lower(scripted, second):
    gene = _gene("donor_only")
    stop = gene.optimum
    other = stop if second == "same_point" else (1.25 * stop[0], 0.4)
    run = scripted((stop, CLEAN, 40), (other, CLEAN, 30))

    result = gene.fit(boundary_check="two_start")

    # A correct zero still costs a second run under this setting.
    assert len(run.calls) == 2
    assert result.converged
    _assert_theta(result, stop)
    assert result.diagnostics.boundary_rerun is True
    assert result.diagnostics.boundary_rerun_kept is False


def test_two_start_leaves_an_interior_fit_alone(scripted):
    gene = _gene("both")
    run = scripted((gene.optimum, CLEAN, 40))

    result = gene.fit(boundary_check="two_start")

    assert len(run.calls) == 1
    assert result.diagnostics.boundary_rerun is False


# ---------------------------------------------------------------------------
# 6. What an extra run cannot do, and how many runs there can be
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("boundary_check", ["step", "two_start"])
@pytest.mark.parametrize("extra_flag", UNCLEAN_FLAGS)
@pytest.mark.parametrize("extra_stop", ["lower", "higher"])
def test_an_unclean_extra_run_does_not_fail_a_converged_fit(
    scripted, boundary_check, extra_flag, extra_stop
):
    gene = _gene("both")
    wrong = _with_zero(gene, 1)
    other = gene.optimum if extra_stop == "lower" else (1.25 * wrong[0], 0.0)
    run = scripted((wrong, CLEAN, 40), (other, extra_flag, 30))

    result = gene.fit(boundary_check=boundary_check)

    assert len(run.calls) == 2
    assert result.converged
    _assert_theta(result, gene.optimum if extra_stop == "lower" else wrong)
    assert result.diagnostics.restarted is False
    assert result.diagnostics.boundary_rerun_kept is (extra_stop == "lower")
    assert tuple(result.diagnostics.exit_flags) == (CLEAN, extra_flag)


@pytest.mark.parametrize("boundary_check", ["step", "two_start"])
def test_a_gene_has_at_most_three_runs(scripted, boundary_check):
    gene = _gene("both")
    wrong = _with_zero(gene, 1)
    # Unclean, then clean at a wrong zero, then the same wrong zero for every later run.
    run = scripted((wrong, SLOW_PROGRESS, 40), (wrong, CLEAN, 30), (wrong, CLEAN, 20))

    result = gene.fit(boundary_check=boundary_check)

    assert len(run.calls) == 3
    assert result.converged
    _assert_theta(result, wrong)

    diagnostics = result.diagnostics
    assert diagnostics.n_runs == 3
    assert diagnostics.restarted is True
    assert diagnostics.boundary_rerun is True
    assert diagnostics.boundary_rerun_kept is False
    assert tuple(diagnostics.exit_flags) == (SLOW_PROGRESS, CLEAN, CLEAN)
    assert tuple(diagnostics.n_feval_runs) == (40, 30, 20)


# ---------------------------------------------------------------------------
# 7. The settings themselves
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", ["Step", "two-start", "restart", "", None, True])
def test_an_unknown_boundary_check_is_refused_before_any_run(scripted, value):
    gene = _gene("both")
    run = scripted((gene.optimum, CLEAN, 40))

    with pytest.raises(ValueError) as raised:
        gene.fit(boundary_check=value)

    for valid in ("step", "two_start", "none"):
        assert valid in str(raised.value)
    assert len(run.calls) == 0

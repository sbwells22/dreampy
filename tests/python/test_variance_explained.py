"""
The variance-explained table of a fit: dp.variance_explained(fit, fractions=True).

One row for each feature, indexed by the feature names, the index named "id".
The columns, in variancePartition's order: the random effects, sorted by
code point; the fixed effects; "Residuals"; then "method". With
fractions=True each component is divided by the sum of the feature's
components; with fractions=False the components are returned.

The rules, as variancePartition 1.40.2 computes them (calcVarPart and
getVarianceComponents), with w the feature's weights, or ones:

    wvar(x, w)   the weighted variance of variancePartition's weighted.var:
                 w rescaled to sum to n, then sum(w (x - weighted mean)^2) / (n - 1)

    A mixed-model fit, per design column j other than the intercept:
        each random effect   sigma_u^2
        column j             v_j / sum(v) * T, with
                             v_j = wvar(X_j beta_j, w) * (n - 1) / n and
                             T   = wvar(sum_j X_j beta_j, w) * (n - 1) / n
        Residuals            sigma^2 as the fit holds it. dreampy fits a mixed
                             model with each feature's weights divided by their
                             mean, as variancePartition does, so sigma is
                             already on variancePartition's scale.

    A fixed-effects fit, per term (the columns that col_to_term gives to it),
    the intercept left out:
        term t               SS_t = wvar(sum_{j in t} X_j beta_j, w) * (n - 1)
        Residuals            SS = sigma^2 / mean(w) * (n - p). dreampy fits
                             with the weights as given and variancePartition
                             with them divided by their mean, so sigma^2 is
                             divided by mean(w).
        a component          SS / n

The coefficients are those of the model (fit.model_coefficients), so a fit
with contrasts gives the table of the same fit without them.

The rules tested here:

    1. Each component and each fraction of small fits whose values are worked
       out by hand below, mixed and fixed-effects, unweighted and weighted,
       each in a test of its own. A mixed-model fit with a three-level fixed
       factor, which variancePartition refuses, is computed per column by the
       same rule.
    2. The fractions of a feature sum to one; the fixed columns of a mixed
       fit sum to T.
    3. The order of the columns, the index, the dtypes, the method column and
       the table's attributes.
    4. A feature without a usable fit is NaN in every numeric column: a
       status of FAILED or LOW_DF, or a sigma, sigma_u, coefficient or weight
       that is not finite, or a weight that is not positive. The method
       column is filled on every row, and the other rows are unchanged.
    5. A random effect at zero gives 0. A mixed fit whose fixed effects have
       no variance gives NaN in the fixed columns, and NaN in every fraction,
       as variancePartition's 0 / 0 does.
    6. What is refused: something that is not a fit; fractions that is not a
       boolean; a fixed-effects fit without col_to_term, or with one of the
       wrong length; a fit without a design matrix or coefficients; a mixed
       fit without sigma_u; an unknown fit method; weights of the wrong
       shape; two columns of the table with one name; a model without an
       intercept, which variancePartition refuses too.
    7. The table does not change when the weights are multiplied by a
       constant, on fits built by hand of both kinds.
    8. On fits made by fit_models: the table equals the rules applied here to
       the fit's own numbers; it does not change when the weights of a
       fixed-effects fit are multiplied by a constant; contrasts change nothing; a feature whose
       weights are NaN is a NaN row; a model without an intercept is refused.
    9. On fits made by fit_models of a model whose only fixed term is the
       intercept, each categorical variable a random intercept, by REML and
       by ML, weighted and not: every feature is fitted; the columns are the
       random effects and Residuals; the table equals the rules applied here
       to the fit's own numbers; the fractions sum to one; the method column
       says the estimator.

Not covered here: the comparison with variancePartition, which has its own
tests on the reference files under tests/data/variance_explained/; how the
estimator (REML or ML) biases the fractions; whether fit_models reaches the
optimum of a model with only random effects, which these tests take from the
fit as it is.
"""

import functools
import warnings

import numpy as np
import pandas as pd
import pytest

import dreampy as dp
from dreampy.de_types import DEFit, FitStatus

SEED = 11
REL = 1e-12
ABS = 1e-14


def _table(fit, **kwargs):
    """The function under test, looked up at call time."""
    return dp.variance_explained(fit, **kwargs)


def _close(value, expected):
    return value == pytest.approx(expected, rel=REL, abs=ABS)


# =============================================================================
# Fits built by hand
# =============================================================================


def _fit(
    X,
    coef_names,
    col_to_term,
    beta,
    sigma,
    sigma_u=None,
    weights=None,
    status=None,
    method="lmm",
    reml=True,
    formula="~ hand-built",
    genes=None,
    contrast=None,
):
    """A DEFit holding the numbers given, one row of beta for each feature."""
    X = np.asarray(X, dtype=float)
    beta = np.atleast_2d(np.asarray(beta, dtype=float))
    n_genes, n_samples = beta.shape[0], X.shape[0]
    genes = np.array([f"g{i}" for i in range(n_genes)]) if genes is None else np.asarray(genes)
    test_names = list(coef_names)
    coefficients = beta
    contrast_names = contrast_matrix = None
    if contrast is not None:
        contrast_matrix = np.asarray(contrast, dtype=float).reshape(len(coef_names), 1)
        contrast_names = ["k"]
        test_names = ["k", *coef_names]
        coefficients = np.hstack([beta @ contrast_matrix, beta])
    return DEFit(
        gene_names=genes,
        sample_names=np.array([f"s{i}" for i in range(n_samples)]),
        formula=formula,
        design_matrix=X,
        coef_names=list(coef_names),
        test_names=test_names,
        contrast_names=contrast_names,
        contrast_matrix=contrast_matrix,
        coefficients=coefficients,
        sigma=np.broadcast_to(np.asarray(sigma, dtype=float), (n_genes,)).copy(),
        sigma_u=None
        if sigma_u is None
        else {
            name: np.broadcast_to(np.asarray(v, dtype=float), (n_genes,)).copy()
            for name, v in sigma_u.items()
        },
        df_resid_eb=np.full(n_genes, float(n_samples - X.shape[1])),
        weights=None
        if weights is None
        else np.broadcast_to(np.asarray(weights, dtype=float), (n_genes, n_samples)).copy(),
        fit_status=np.full(n_genes, int(FitStatus.SUCCESS))
        if status is None
        else np.asarray(status, dtype=int),
        method=method,
        reml=reml,
        col_to_term=None if col_to_term is None else tuple(col_to_term),
        assay_name="hand",
    )


# Mixed model of four samples: an intercept, age and score, with two random
# intercepts, donor and batch.
#
#   X age beta_age     = [1, 2, 3, 4]   (age = 1..4, beta_age = 1)
#   X score beta_score = [0, 0, 2, 2]   (score = 0, 0, 1, 1, beta_score = 2)
#   their sum          = [1, 2, 5, 6]
#
# Unweighted, a population variance (sum of squared deviations / 4):
#   v_age = 5 / 4,  v_score = 4 / 4 = 1,  T = 17 / 4
#   age   = (5/4) / (9/4) * 17/4 = 85/36
#   score = 1     / (9/4) * 17/4 = 17/9
#
# Weights 3, 1, 1, 1: rescaled to sum to 4 they are 2, 2/3, 2/3, 2/3.
#   age:   weighted mean 2,   sum w d^2 = 16/3,  v_age   = 4/3
#   score: weighted mean 2/3, sum w d^2 = 32/9,  v_score = 8/9
#   sum:   weighted mean 8/3, sum w d^2 = 152/9, T       = 38/9
#   age   = (4/3) / (20/9) * 38/9 = 38/15
#   score = (8/9) / (20/9) * 38/9 = 76/45
#
# sigma_u: donor 0.5, batch 1.5; sigma 2. The residual is sigma^2 = 4 in both,
# not 4 divided by the mean weight of 1.5.
X4 = np.column_stack([np.ones(4), [1.0, 2.0, 3.0, 4.0], [0.0, 0.0, 1.0, 1.0]])
NAMES4 = ["(Intercept)", "age", "score"]
TERMS4 = [None, "age", "score"]
BETA4 = [7.0, 1.0, 2.0]
SIGMA_U4 = {"donor": 0.5, "batch": 1.5}  # given in this order; the table sorts them
W4 = [3.0, 1.0, 1.0, 1.0]

MIXED4_UNWEIGHTED = {
    "batch": 2.25,
    "donor": 0.25,
    "age": 85 / 36,
    "score": 17 / 9,
    "Residuals": 4.0,
}
MIXED4_WEIGHTED = {
    "batch": 2.25,
    "donor": 0.25,
    "age": 38 / 15,
    "score": 76 / 45,
    "Residuals": 4.0,
}


def _mixed4(weights=None, beta=BETA4, sigma=2.0, sigma_u=SIGMA_U4, **kwargs):
    return _fit(X4, NAMES4, TERMS4, beta, sigma, sigma_u=sigma_u, weights=weights, **kwargs)


# Mixed model of six samples with a three-level factor cond (a, a, b, b, c, c),
# coded against its first level, and age (0, 2, 0, 2, 0, 2):
#
#   cond_b part = [0, 0, 1, 1, 0, 0]   (beta 1):    v = (4/3) / 6 = 2/9
#   cond_c part = [0, 0, 0, 0, 3, 3]   (beta 3):    v = 12 / 6    = 2
#   age part    = [0, 1, 0, 1, 0, 1]   (beta 0.5):  v = 1.5 / 6   = 1/4
#   sum(v) = 89/36
#   their sum   = [0, 1, 1, 2, 3, 4]:  T = (65/6) / 6 = 65/36
#
# One random intercept, donor 1; sigma 0.5.
X6 = np.column_stack(
    [
        np.ones(6),
        [0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
        [0.0, 2.0, 0.0, 2.0, 0.0, 2.0],
    ]
)
NAMES6 = ["(Intercept)", "cond_b", "cond_c", "age"]
BETA6 = [5.0, 1.0, 3.0, 0.5]

MIXED6 = {
    "donor": 1.0,
    "cond_b": (2 / 9) / (89 / 36) * (65 / 36),
    "cond_c": 2 / (89 / 36) * (65 / 36),
    "age": (1 / 4) / (89 / 36) * (65 / 36),
    "Residuals": 0.25,
}


def _mixed6(**kwargs):
    return _fit(
        X6, NAMES6, [None, "cond", "cond", "age"], BETA6, 0.5, sigma_u={"donor": 1.0}, **kwargs
    )


# The same six samples, fitted without a random effect: terms cond and age.
#
# Unweighted:
#   cond part = [0, 0, 1, 1, 3, 3]: sum of squared deviations 28/3 = SS_cond
#   age part  = [0, 1, 0, 1, 0, 1]: 3/2 = SS_age
#   Residuals: sigma^2 (n - p) = 4 * 2 = 8
#
# Weights 1, 1, 2, 2, 1, 1 (mean 4/3), rescaled to sum to 6:
# 3/4, 3/4, 3/2, 3/2, 3/4, 3/4.
#   cond: weighted mean 5/4, sum w d^2 = 57/8 = SS_cond
#   age:  weighted mean 1/2, sum w d^2 = 3/2  = SS_age
#   Residuals: sigma^2 / mean(w) * (n - p) = 4 / (4/3) * 2 = 6
#
# Each component is SS / 6.
FIXED6_UNWEIGHTED = {"cond": (28 / 3) / 6, "age": 1.5 / 6, "Residuals": 8 / 6}
FIXED6_WEIGHTED = {"cond": (57 / 8) / 6, "age": 1.5 / 6, "Residuals": 6 / 6}
W6 = [1.0, 1.0, 2.0, 2.0, 1.0, 1.0]


def _fixed6(weights=None, beta=BETA6, sigma=2.0, **kwargs):
    return _fit(
        X6,
        NAMES6,
        [None, "cond", "cond", "age"],
        beta,
        sigma,
        weights=weights,
        method="lm",
        **kwargs,
    )


def _fractions(components):
    total = sum(components.values())
    return {name: value / total for name, value in components.items()}


CASES = {
    "mixed-unweighted": (lambda: _mixed4(), MIXED4_UNWEIGHTED),
    "mixed-weighted": (lambda: _mixed4(weights=W4), MIXED4_WEIGHTED),
    "mixed-three-level-factor": (lambda: _mixed6(), MIXED6),
    "fixed-unweighted": (lambda: _fixed6(), FIXED6_UNWEIGHTED),
    "fixed-weighted": (lambda: _fixed6(weights=W6), FIXED6_WEIGHTED),
}

COMPONENT_CASES = [
    pytest.param(case, column, id=f"{case}-{column}")
    for case, (_, expected) in CASES.items()
    for column in expected
]


# =============================================================================
# 1. Each component and each fraction, worked out by hand
# =============================================================================


@pytest.mark.parametrize(("case", "column"), COMPONENT_CASES)
def test_component(case, column):
    make, expected = CASES[case]
    table = _table(make(), fractions=False)
    assert _close(table.loc["g0", column], expected[column])


@pytest.mark.parametrize(("case", "column"), COMPONENT_CASES)
def test_fraction(case, column):
    make, expected = CASES[case]
    table = _table(make(), fractions=True)
    assert _close(table.loc["g0", column], _fractions(expected)[column])


def test_fractions_is_true_by_default():
    fit = _mixed4(weights=W4)
    pd.testing.assert_frame_equal(_table(fit), _table(fit, fractions=True))


def test_mixed_residual_is_not_divided_by_the_mean_weight():
    """The mean weight is 1.5; the residual stays sigma^2 = 4."""
    table = _table(_mixed4(weights=W4), fractions=False)
    assert _close(table.loc["g0", "Residuals"], 4.0)


def test_fixed_residual_is_divided_by_the_mean_weight():
    """The mean weight is 4/3: 4 / (4/3) * 2 / 6 = 1, where without the division it is 4/3."""
    table = _table(_fixed6(weights=W6), fractions=False)
    assert _close(table.loc["g0", "Residuals"], 1.0)


@pytest.mark.parametrize("fractions", [True, False])
def test_mixed_weights_multiplied_by_a_constant_change_nothing(fractions):
    """A mixed fit holds sigma for the weights divided by their mean, so sigma does not change."""
    table = _table(_mixed4(weights=W4), fractions=fractions)
    scaled = _table(_mixed4(weights=3.0 * np.asarray(W4)), fractions=fractions)
    pd.testing.assert_frame_equal(scaled, table, rtol=REL, atol=ABS)


@pytest.mark.parametrize("fractions", [True, False])
def test_fixed_weights_multiplied_by_a_constant_change_nothing(fractions):
    """A fixed-effects fit with weights times 3 has sigma^2 times 3."""
    table = _table(_fixed6(weights=W6), fractions=fractions)
    scaled = _table(
        _fixed6(weights=3.0 * np.asarray(W6), sigma=2.0 * np.sqrt(3.0)), fractions=fractions
    )
    pd.testing.assert_frame_equal(scaled, table, rtol=REL, atol=ABS)


def test_a_factor_in_a_fixed_effects_fit_is_one_term():
    table = _table(_fixed6())
    assert "cond" in table.columns
    assert "cond_b" not in table.columns
    assert "cond_c" not in table.columns


def test_a_factor_in_a_mixed_fit_is_one_column_for_each_level_but_the_first():
    table = _table(_mixed6())
    assert {"cond_b", "cond_c"} <= set(table.columns)
    assert "cond" not in table.columns


def test_the_intercept_is_not_a_column():
    for make in (_mixed4, _fixed6):
        assert "(Intercept)" not in _table(make()).columns


# =============================================================================
# 2. Sums
# =============================================================================


@pytest.mark.parametrize("case", list(CASES))
def test_fractions_sum_to_one(case):
    make, _ = CASES[case]
    table = _table(make())
    assert _close(table.loc["g0", :"Residuals"].sum(), 1.0)


@pytest.mark.parametrize(
    ("make", "columns", "total"),
    [
        pytest.param(lambda: _mixed4(), ["age", "score"], 17 / 4, id="unweighted"),
        pytest.param(lambda: _mixed4(weights=W4), ["age", "score"], 38 / 9, id="weighted"),
        pytest.param(
            lambda: _mixed6(), ["cond_b", "cond_c", "age"], 65 / 36, id="three-level-factor"
        ),
    ],
)
def test_the_fixed_columns_of_a_mixed_fit_sum_to_the_variance_of_the_fixed_part(
    make, columns, total
):
    table = _table(make(), fractions=False)
    assert _close(table.loc["g0", columns].sum(), total)


# =============================================================================
# 3. Layout
# =============================================================================


def test_columns_of_a_mixed_fit_in_order():
    table = _table(_mixed4())
    assert list(table.columns) == ["batch", "donor", "age", "score", "Residuals", "method"]


def test_columns_of_a_fixed_effects_fit_in_order():
    table = _table(_fixed6())
    assert list(table.columns) == ["cond", "age", "Residuals", "method"]


def test_terms_of_a_fixed_effects_fit_follow_the_design():
    """age before cond when the design has it first."""
    X = X6[:, [0, 3, 1, 2]]
    fit = _fit(
        X,
        ["(Intercept)", "age", "cond_b", "cond_c"],
        [None, "age", "cond", "cond"],
        [5.0, 0.5, 1.0, 3.0],
        2.0,
        method="lm",
    )
    assert list(_table(fit).columns) == ["age", "cond", "Residuals", "method"]


def test_random_effects_sorted_by_code_point():
    """Capitals sort before lower case, whatever the locale."""
    fit = _mixed4(sigma_u={"cohort": 1.0, "batch": 1.0, "Donor": 1.0})
    assert list(_table(fit).columns[:3]) == ["Donor", "batch", "cohort"]


def test_index_is_the_feature_names_named_id():
    fit = _mixed4(beta=np.tile(BETA4, (3, 1)), genes=["CD3E", "MS4A1", "NKG7"])
    table = _table(fit)
    assert list(table.index) == ["CD3E", "MS4A1", "NKG7"]
    assert table.index.name == "id"


def test_numeric_columns_are_floats():
    table = _table(_mixed4())
    assert all(table[column].dtype == np.float64 for column in table.columns[:-1])


@pytest.mark.parametrize(
    ("make", "expected"),
    [
        pytest.param(lambda: _mixed4(reml=True), "REML", id="reml"),
        pytest.param(lambda: _mixed4(reml=False), "ML", id="ml"),
        pytest.param(lambda: _fixed6(), "lm", id="fixed-effects"),
    ],
)
def test_method_column(make, expected):
    assert list(_table(make())["method"]) == [expected]


@pytest.mark.parametrize(
    ("key", "expected"),
    [("method", "ML"), ("formula", "~ hand-built"), ("fractions", False), ("assay_name", "hand")],
)
def test_attributes(key, expected):
    table = _table(_mixed4(reml=False), fractions=False)
    assert table.attrs[key] == expected


@pytest.mark.parametrize("fractions", [True, False])
@pytest.mark.parametrize(
    ("make", "contrast"),
    [
        pytest.param(_mixed4, [0.0, 1.0, -1.0], id="mixed"),
        pytest.param(_fixed6, [0.0, 0.0, 1.0, -2.0], id="fixed-effects"),
    ],
)
def test_a_contrast_changes_nothing(make, contrast, fractions):
    without = _table(make(), fractions=fractions)
    with_contrast = _table(make(contrast=contrast), fractions=fractions)
    pd.testing.assert_frame_equal(with_contrast, without)


def test_the_fit_is_not_changed():
    fit = _fixed6(weights=W6)
    weights, coefficients, sigma = fit.weights.copy(), fit.coefficients.copy(), fit.sigma.copy()
    _table(fit)
    np.testing.assert_array_equal(fit.weights, weights)
    np.testing.assert_array_equal(fit.coefficients, coefficients)
    np.testing.assert_array_equal(fit.sigma, sigma)


def test_a_fixed_effects_fit_with_only_an_intercept():
    """Residuals alone: sigma^2 (n - 1) / n = 4 * 5 / 6."""
    fit = _fit(X6[:, :1], ["(Intercept)"], [None], [5.0], 2.0, method="lm")
    assert list(_table(fit).columns) == ["Residuals", "method"]
    assert _close(_table(fit, fractions=False).loc["g0", "Residuals"], 4 * 5 / 6)
    assert _close(_table(fit).loc["g0", "Residuals"], 1.0)


def test_a_mixed_fit_with_only_an_intercept():
    fit = _fit(X4[:, :1], ["(Intercept)"], [None], [7.0], 2.0, sigma_u={"donor": 0.5})
    table = _table(fit, fractions=False)
    assert list(table.columns) == ["donor", "Residuals", "method"]
    assert _close(table.loc["g0", "donor"], 0.25)
    assert _close(table.loc["g0", "Residuals"], 4.0)


def test_a_mixed_fit_without_col_to_term_finds_the_intercept_by_name():
    fit = _fit(X4, NAMES4, None, BETA4, 2.0, sigma_u=SIGMA_U4)
    table = _table(fit, fractions=False)
    assert _close(table.loc["g0", "age"], MIXED4_UNWEIGHTED["age"])


def test_a_fit_without_features():
    fit = DEFit(
        gene_names=np.array([], dtype=str),
        sample_names=np.array(["s0", "s1", "s2", "s3"]),
        formula="~ age + score + (1|donor) + (1|batch)",
        design_matrix=X4,
        coef_names=NAMES4,
        coefficients=np.zeros((0, 3)),
        sigma=np.zeros(0),
        sigma_u={"donor": np.zeros(0), "batch": np.zeros(0)},
        fit_status=np.zeros(0, dtype=int),
        col_to_term=tuple(TERMS4),
    )
    table = _table(fit)
    assert len(table) == 0
    assert list(table.columns) == ["batch", "donor", "age", "score", "Residuals", "method"]


# =============================================================================
# 4. Features without a usable fit
# =============================================================================

THREE = np.tile(BETA4, (3, 1))


def _three(**kwargs):
    """Three features with the same numbers; the middle one is interfered with."""
    return _mixed4(beta=THREE, weights=W4, **kwargs)


def _middle(values, bad):
    values = np.array(np.broadcast_to(np.asarray(values, dtype=float), (3,) + np.shape(values)))
    values[1] = bad
    return values


BAD_FEATURES = {
    "failed": lambda: _three(status=[0, int(FitStatus.FAILED), 0]),
    "low-df": lambda: _three(status=[0, int(FitStatus.LOW_DF), 0]),
    "sigma-nan": lambda: _three(sigma=[2.0, np.nan, 2.0]),
    "sigma-inf": lambda: _three(sigma=[2.0, np.inf, 2.0]),
    "sigma-u-nan": lambda: _three(sigma_u={"donor": [0.5, np.nan, 0.5], "batch": 1.5}),
    "sigma-u-inf": lambda: _three(sigma_u={"donor": 0.5, "batch": [1.5, np.inf, 1.5]}),
    "coefficient-nan": lambda: _mixed4(
        beta=np.array([BETA4, [7.0, np.nan, 2.0], BETA4]), weights=W4
    ),
    "coefficient-inf": lambda: _mixed4(
        beta=np.array([BETA4, [7.0, 1.0, np.inf], BETA4]), weights=W4
    ),
    "weights-all-nan": lambda: _mixed4(beta=THREE, weights=_middle(W4, np.nan)),
    "weight-one-nan": lambda: _mixed4(beta=THREE, weights=_middle(W4, [3.0, np.nan, 1.0, 1.0])),
    "weight-inf": lambda: _mixed4(beta=THREE, weights=_middle(W4, [3.0, 1.0, np.inf, 1.0])),
    "weight-zero": lambda: _mixed4(beta=THREE, weights=_middle(W4, [3.0, 1.0, 1.0, 0.0])),
    "weight-negative": lambda: _mixed4(beta=THREE, weights=_middle(W4, [3.0, -1.0, 1.0, 1.0])),
}


@pytest.mark.parametrize("fractions", [True, False])
@pytest.mark.parametrize("kind", list(BAD_FEATURES))
def test_a_feature_without_a_usable_fit_is_nan(kind, fractions):
    table = _table(BAD_FEATURES[kind](), fractions=fractions)
    assert table.loc["g1", :"Residuals"].isna().all()


@pytest.mark.parametrize("kind", list(BAD_FEATURES))
def test_a_feature_without_a_usable_fit_has_its_method(kind):
    assert _table(BAD_FEATURES[kind]())["method"].tolist() == ["REML"] * 3


@pytest.mark.parametrize("kind", list(BAD_FEATURES))
def test_the_other_features_are_unchanged(kind):
    table = _table(BAD_FEATURES[kind](), fractions=False)
    alone = _table(_mixed4(weights=W4), fractions=False)
    for gene in ("g0", "g2"):
        for column in MIXED4_WEIGHTED:
            assert _close(table.loc[gene, column], alone.loc["g0", column])


@pytest.mark.parametrize(
    "make", [_fixed6, lambda **k: _fixed6(weights=W6, **k)], ids=["unweighted", "weighted"]
)
def test_a_failed_feature_of_a_fixed_effects_fit_is_nan(make):
    fit = make(beta=np.tile(BETA6, (2, 1)), status=[int(FitStatus.FAILED), 0])
    table = _table(fit)
    assert table.loc["g0", :"Residuals"].isna().all()
    assert table.loc["g1", :"Residuals"].notna().all()


@pytest.mark.parametrize("fractions", [True, False])
def test_a_random_effect_at_zero_is_zero(fractions):
    fit = _mixed4(sigma_u={"donor": 0.0, "batch": 1.5}, status=[int(FitStatus.BOUNDARY)])
    table = _table(fit, fractions=fractions)
    assert table.loc["g0", "donor"] == 0.0
    assert table.loc["g0", :"Residuals"].notna().all()


def test_a_residual_of_zero_is_zero():
    table = _table(_mixed4(sigma=0.0), fractions=False)
    assert table.loc["g0", "Residuals"] == 0.0
    assert _close(table.loc["g0", "age"], MIXED4_UNWEIGHTED["age"])


def test_mixed_fixed_effects_without_variance_are_nan():
    """variancePartition divides 0 by 0 for each fixed column."""
    table = _table(_mixed4(beta=[7.0, 0.0, 0.0]), fractions=False)
    assert table.loc["g0", ["age", "score"]].isna().all()


def test_mixed_fixed_effects_without_variance_leave_the_other_components():
    table = _table(_mixed4(beta=[7.0, 0.0, 0.0]), fractions=False)
    assert _close(table.loc["g0", "batch"], 2.25)
    assert _close(table.loc["g0", "donor"], 0.25)
    assert _close(table.loc["g0", "Residuals"], 4.0)


def test_mixed_fixed_effects_without_variance_make_every_fraction_nan():
    """variancePartition's sum of the components is then NaN, and so is every fraction."""
    table = _table(_mixed4(beta=[7.0, 0.0, 0.0]))
    assert table.loc["g0", :"Residuals"].isna().all()


def test_fixed_effects_fit_with_nothing_to_explain():
    """Every component 0, so every fraction is 0 / 0."""
    fit = _fixed6(beta=[5.0, 0.0, 0.0, 0.0], sigma=0.0)
    assert (_table(fit, fractions=False).loc["g0", :"Residuals"] == 0.0).all()
    assert _table(fit).loc["g0", :"Residuals"].isna().all()


# =============================================================================
# 5. What is refused
# =============================================================================


@pytest.mark.parametrize("not_a_fit", [None, {}, pd.DataFrame()], ids=["none", "dict", "frame"])
def test_refuses_what_is_not_a_fit(not_a_fit):
    with pytest.raises(TypeError, match="DEFit"):
        _table(not_a_fit)


@pytest.mark.parametrize("fractions", [1, 0, "True", None], ids=["one", "zero", "text", "none"])
def test_refuses_fractions_that_is_not_a_boolean(fractions):
    with pytest.raises(TypeError, match="fractions"):
        _table(_mixed4(), fractions=fractions)


def test_accepts_a_numpy_boolean():
    pd.testing.assert_frame_equal(_table(_mixed4(), fractions=np.True_), _table(_mixed4()))


def test_refuses_a_fixed_effects_fit_without_col_to_term():
    fit = _fit(X6, NAMES6, None, BETA6, 2.0, method="lm")
    with pytest.raises(ValueError, match="col_to_term"):
        _table(fit)


@pytest.mark.parametrize("make", [_mixed4, _fixed6], ids=["mixed", "fixed-effects"])
def test_refuses_col_to_term_of_the_wrong_length(make):
    fit = make()
    fit.col_to_term = fit.col_to_term[:-1]
    with pytest.raises(ValueError, match="col_to_term"):
        _table(fit)


def test_refuses_a_fit_without_a_design_matrix():
    fit = _mixed4()
    fit.design_matrix = np.array([])
    with pytest.raises(ValueError, match="design"):
        _table(fit)


def test_refuses_a_fit_without_coefficients():
    fit = _mixed4()
    fit.coefficients = np.array([])
    with pytest.raises(ValueError, match="coefficients"):
        _table(fit)


def test_refuses_a_mixed_fit_without_sigma_u():
    fit = _mixed4()
    fit.sigma_u = None
    with pytest.raises(ValueError, match="sigma_u"):
        _table(fit)


def test_refuses_an_unknown_fit_method():
    fit = _mixed4()
    fit.method = "glmm"
    with pytest.raises(ValueError, match="glmm"):
        _table(fit)


def test_refuses_weights_of_the_wrong_shape():
    fit = _mixed4(weights=W4)
    fit.weights = fit.weights[:, :3]
    with pytest.raises(ValueError, match="weights"):
        _table(fit)


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(
            lambda: _fit(
                X4,
                ["(Intercept)", "Residuals", "score"],
                [None, "Residuals", "score"],
                BETA4,
                2.0,
                sigma_u=SIGMA_U4,
            ),
            id="mixed-column-Residuals",
        ),
        pytest.param(
            lambda: _fit(
                X4,
                ["(Intercept)", "method", "score"],
                [None, "method", "score"],
                BETA4,
                2.0,
                sigma_u=SIGMA_U4,
            ),
            id="mixed-column-method",
        ),
        pytest.param(
            lambda: _fit(X4, NAMES4, TERMS4, BETA4, 2.0, sigma_u={"age": 0.5}),
            id="grouping-named-like-a-column",
        ),
        pytest.param(
            lambda: _fit(X4, NAMES4, TERMS4, BETA4, 2.0, sigma_u={"Residuals": 0.5}),
            id="grouping-Residuals",
        ),
        pytest.param(
            lambda: _fit(
                X6, NAMES6, [None, "Residuals", "Residuals", "age"], BETA6, 2.0, method="lm"
            ),
            id="fixed-term-Residuals",
        ),
        pytest.param(
            lambda: _fit(X6, NAMES6, [None, "method", "method", "age"], BETA6, 2.0, method="lm"),
            id="fixed-term-method",
        ),
    ],
)
def test_refuses_two_columns_with_one_name(make):
    with pytest.raises(ValueError, match="name"):
        _table(make())


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(
            lambda: _fit(X4[:, 1:], NAMES4[1:], TERMS4[1:], BETA4[1:], 2.0, sigma_u=SIGMA_U4),
            id="mixed",
        ),
        pytest.param(
            lambda: _fit(X4[:, 1:], NAMES4[1:], None, BETA4[1:], 2.0, sigma_u=SIGMA_U4),
            id="mixed-no-col_to_term",
        ),
        pytest.param(
            lambda: _fit(
                X6[:, 1:], NAMES6[1:], ["cond", "cond", "age"], BETA6[1:], 2.0, method="lm"
            ),
            id="fixed-effects",
        ),
    ],
)
def test_refuses_a_model_without_an_intercept(make):
    with pytest.raises(ValueError, match=r"[Ii]ntercept"):
        _table(make())


# =============================================================================
# 6. Fits made by fit_models
# =============================================================================

N_DONORS = 8
PER_DONOR = 3
N_SAMPLES = N_DONORS * PER_DONOR
N_GENES = 12
FIXED = "~ cond + age"
MIXED = "~ age + score + (1|donor)"
# Only an intercept among the fixed effects: cond, three levels crossed with
# donor, is a random intercept, as variancePartition fits a categorical
# variable.
RANDOM_ONLY = "~ (1|cond) + (1|donor)"


def test_variance_explained_is_exported():
    assert "variance_explained" in dp.__all__


@functools.cache
def _data():
    rng = np.random.default_rng(SEED)
    donor = np.repeat([f"d{i}" for i in range(N_DONORS)], PER_DONOR)
    age = np.repeat(rng.integers(25, 70, size=N_DONORS).astype(float), PER_DONOR)
    score = 0.05 * age + rng.normal(0.0, 1.0, size=N_SAMPLES)
    metadata = pd.DataFrame(
        {
            "donor": donor,
            "age": age,
            "score": score,
            "cond": np.tile(["a", "b", "c"], N_SAMPLES // 3),
        },
        index=[f"s{i:02d}" for i in range(N_SAMPLES)],
    )
    donor_effect = np.repeat(rng.normal(0.0, 0.6, size=(N_GENES, N_DONORS)), PER_DONOR, axis=1)
    Y = (
        rng.uniform(3.0, 9.0, size=(N_GENES, 1))
        + 0.03 * age
        + 0.4 * score
        + donor_effect
        + rng.normal(0.0, 0.4, size=(N_GENES, N_SAMPLES))
    )
    weights = rng.uniform(0.5, 2.0, size=(N_GENES, N_SAMPLES))
    genes = np.array([f"gene{i:02d}" for i in range(N_GENES)])
    return Y, metadata, weights, genes


def _fit_models(
    formula, weights=True, scale=1.0, contrasts=None, Y=None, weight_rows=None, reml=True
):
    data_Y, metadata, data_w, genes = _data()
    w = data_w * scale if weights else None
    if weight_rows is not None:
        w = weight_rows
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return dp.fit_models(
            data_Y if Y is None else Y,
            formula,
            metadata,
            weights=w,
            gene_names=genes,
            reml=reml,
            ddf=None,
            n_jobs=1,
            contrasts=contrasts,
        )


def _wvar(x, w):
    """variancePartition's weighted.var."""
    w = w * len(w) / np.sum(w)
    mean = np.sum(w * x) / np.sum(w)
    return np.sum(w * (x - mean) ** 2) / (np.sum(w) - 1)


def _rules_applied_here(fit, gene):
    """The components of one feature, from the fit's own numbers."""
    i = list(fit.gene_names).index(gene)
    X = fit.design_matrix
    n, p = X.shape
    beta = fit.model_coefficients[i]
    w = np.ones(n) if fit.weights is None else fit.weights[i]
    names = list(fit.coef_names)
    out = {}
    if fit.method == "lmm":
        for name in sorted(fit.sigma_u):
            out[name] = fit.sigma_u[name][i] ** 2
        columns = [j for j, name in enumerate(names) if name != "(Intercept)"]
        parts = {names[j]: X[:, j] * beta[j] for j in columns}
        v = {name: _wvar(x, w) * (n - 1) / n for name, x in parts.items()}
        T = _wvar(np.sum(list(parts.values()), axis=0), w) * (n - 1) / n
        for name in parts:
            out[name] = v[name] / sum(v.values()) * T
        out["Residuals"] = fit.sigma[i] ** 2
    else:
        for term in dict.fromkeys(t for t in fit.col_to_term if t is not None):
            columns = [j for j, t in enumerate(fit.col_to_term) if t == term]
            out[term] = _wvar(X[:, columns] @ beta[columns], w) * (n - 1) / n
        out["Residuals"] = fit.sigma[i] ** 2 / np.mean(w) * (n - p) / n
    return out


@pytest.mark.parametrize("weights", [True, False], ids=["weighted", "unweighted"])
@pytest.mark.parametrize("formula", [FIXED, MIXED], ids=["fixed-effects", "mixed"])
def test_a_fit_of_fit_models_follows_the_rules(formula, weights):
    fit = _fit_models(formula, weights=weights)
    table = _table(fit, fractions=False)
    for gene in fit.gene_names:
        for column, expected in _rules_applied_here(fit, gene).items():
            assert table.loc[gene, column] == pytest.approx(expected, rel=1e-10, abs=1e-14), (
                gene,
                column,
            )


@pytest.mark.parametrize("fractions", [True, False])
def test_weights_multiplied_by_a_constant_change_nothing_in_a_fixed_effects_fit(fractions):
    """The fit's sigma grows with the weights; the table does not.

    Not made for a mixed fit of fit_models: the fit divides the weights by
    their mean, and the rounding of that division moves where the optimiser
    stops by about 1e-8, which is the fit's and not the table's. The rule for
    a mixed fit is tested on fits built by hand, above.
    """
    table = _table(_fit_models(FIXED), fractions=fractions)
    scaled = _table(_fit_models(FIXED, scale=3.0), fractions=fractions)
    numeric = table.columns[:-1]
    np.testing.assert_allclose(
        scaled[numeric].to_numpy(), table[numeric].to_numpy(), rtol=1e-10, atol=1e-14
    )


@pytest.mark.parametrize(
    ("formula", "contrasts"),
    [
        pytest.param(FIXED, {"c_vs_b": "cond_c - cond_b"}, id="fixed-effects"),
        pytest.param(MIXED, {"age_vs_score": "age - score"}, id="mixed"),
    ],
)
def test_contrasts_in_fit_models_change_nothing(formula, contrasts):
    table = _table(_fit_models(formula))
    with_contrasts = _table(_fit_models(formula, contrasts=contrasts))
    numeric = table.columns[:-1]
    np.testing.assert_allclose(
        with_contrasts[numeric].to_numpy(), table[numeric].to_numpy(), rtol=1e-10, atol=1e-14
    )


@pytest.mark.parametrize("formula", [FIXED, MIXED], ids=["fixed-effects", "mixed"])
def test_a_feature_whose_weights_are_nan_is_a_nan_row(formula):
    _, _, w, genes = _data()
    w = w.copy()
    w[3] = np.nan
    fit = _fit_models(formula, weight_rows=w)
    table = _table(fit)
    assert FitStatus(fit.fit_status[3]) == FitStatus.FAILED
    assert table.loc[genes[3], :"Residuals"].isna().all()


@pytest.mark.parametrize("formula", [FIXED, MIXED], ids=["fixed-effects", "mixed"])
def test_a_feature_whose_weights_are_nan_leaves_the_others(formula):
    _, _, w, genes = _data()
    w = w.copy()
    w[3] = np.nan
    table = _table(_fit_models(formula, weight_rows=w))
    whole = _table(_fit_models(formula))
    others = [g for g in genes if g != genes[3]]
    numeric = whole.columns[:-1]
    np.testing.assert_allclose(
        table.loc[others, numeric].to_numpy(),
        whole.loc[others, numeric].to_numpy(),
        rtol=1e-10,
        atol=1e-14,
    )


@pytest.mark.parametrize(
    "formula",
    [
        pytest.param("~ 0 + cond + age", id="fixed-effects-factor-coded-in-full"),
        pytest.param("~ 0 + age", id="fixed-effects-through-the-origin"),
        pytest.param("~ 0 + age + score + (1|donor)", id="mixed"),
    ],
)
def test_a_fit_of_a_model_without_an_intercept_is_refused(formula):
    fit = _fit_models(formula)
    with pytest.raises(ValueError, match=r"[Ii]ntercept"):
        _table(fit)


# =============================================================================
# 7. A model whose only fixed term is the intercept, made by fit_models
# =============================================================================

ESTIMATORS = [pytest.param(True, id="REML"), pytest.param(False, id="ML")]
WEIGHTING = [pytest.param(True, id="weighted"), pytest.param(False, id="unweighted")]


@functools.cache
def _random_only(weights, reml):
    return _fit_models(RANDOM_ONLY, weights=weights, reml=reml)


@pytest.mark.parametrize("reml", ESTIMATORS)
@pytest.mark.parametrize("weights", WEIGHTING)
def test_random_only_every_feature_is_fitted(weights, reml):
    """SUCCESS, or BOUNDARY: the data have no effect of cond, so its variance
    is at zero for some genes, which the table gives as 0."""
    fit = _random_only(weights, reml)
    statuses = {FitStatus(s) for s in fit.fit_status}
    assert statuses <= {FitStatus.SUCCESS, FitStatus.BOUNDARY}


@pytest.mark.parametrize("reml", ESTIMATORS)
@pytest.mark.parametrize("weights", WEIGHTING)
def test_random_only_the_design_is_the_intercept(weights, reml):
    assert list(_random_only(weights, reml).coef_names) == ["(Intercept)"]


@pytest.mark.parametrize("reml", ESTIMATORS)
@pytest.mark.parametrize("weights", WEIGHTING)
def test_random_only_columns_are_the_random_effects_and_residuals(weights, reml):
    table = _table(_random_only(weights, reml))
    assert list(table.columns) == ["cond", "donor", "Residuals", "method"]


@pytest.mark.parametrize("reml", ESTIMATORS)
@pytest.mark.parametrize("weights", WEIGHTING)
@pytest.mark.parametrize("column", ["cond", "donor", "Residuals"])
def test_random_only_component_follows_the_rules(weights, reml, column):
    fit = _random_only(weights, reml)
    table = _table(fit, fractions=False)
    for gene in fit.gene_names:
        expected = _rules_applied_here(fit, gene)[column]
        assert table.loc[gene, column] == pytest.approx(expected, rel=1e-12, abs=1e-14), gene


@pytest.mark.parametrize("reml", ESTIMATORS)
@pytest.mark.parametrize("weights", WEIGHTING)
def test_random_only_fractions_sum_to_one(weights, reml):
    table = _table(_random_only(weights, reml))
    sums = table.loc[:, :"Residuals"].sum(axis=1).to_numpy()
    np.testing.assert_allclose(sums, 1.0, rtol=0, atol=1e-12)


@pytest.mark.parametrize(("reml", "expected"), [(True, "REML"), (False, "ML")], ids=["REML", "ML"])
def test_random_only_method_column(reml, expected):
    table = _table(_random_only(True, reml))
    assert (table["method"] == expected).all()

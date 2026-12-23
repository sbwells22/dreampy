"""
The variance-explained table of a fit, as variancePartition computes it.

One public function, variance_explained(fit, fractions=True), which reads a
fit and changes nothing in it. The arithmetic for one feature is in
_components(), which takes plain arrays, so that it can be given another
program's estimates.
"""

import numpy as np
import pandas as pd

from .de_types import DEFit, FitStatus

__all__ = ["variance_explained"]

_INTERCEPT = "(Intercept)"
_RESIDUALS = "Residuals"
_METHOD = "method"
_USABLE = (int(FitStatus.SUCCESS), int(FitStatus.BOUNDARY))
_KINDS = ("lmm", "lm")


def variance_explained(fit: DEFit, fractions: bool = True) -> pd.DataFrame:
    """
    The share of each feature's variance that each part of the model explains.

    The table of variancePartition's fitExtractVarPartModel and calcVarPart
    (variancePartition 1.40.2), computed from a fit that is already made.

    Parameters
    ----------
    fit : DEFit
        A fit from fit_models(), with or without random effects, by REML or
        by ML, weighted or not, with or without contrasts.
    fractions : bool, default True
        True divides each component by the sum of the feature's components,
        so that a row sums to one. False returns the components.

    Returns
    -------
    pandas.DataFrame
        One row for each feature, indexed by the feature names; the index is
        named ``id``. The columns, in variancePartition's order: the random
        effects, by grouping name; the fixed effects; ``Residuals``; and
        ``method``, which is ``"REML"`` or ``"ML"`` for a mixed-model fit and
        ``"lm"`` for a fixed-effects fit. ``table.loc[:, :"Residuals"]`` is the
        numeric part. ``table.attrs`` holds ``method``, ``formula``,
        ``fractions`` and ``assay_name``.

    The rules
    ---------
    With w the feature's weights (ones for a fit without weights), and the
    weighted variance of variancePartition, which rescales w to sum to n:

    A mixed-model fit is split per design column, the intercept left out.
    Each random effect is its variance, sigma_u squared. Each column j has
    v_j, the weighted variance of X_j beta_j, and the columns share T, the
    weighted variance of the whole fixed part, in proportion to v_j. The
    residual is sigma squared. If the fixed part has no variance, its
    columns are NaN, and with fractions=True so is every column of the row,
    as in variancePartition.

    A fixed-effects fit is split per term: a factor is one term, whatever its
    number of columns. A term's sum of squares is the weighted variance of
    its part of the fit times n - 1; the residual's is sigma squared divided
    by the mean of w, times n - p. A component is a sum of squares divided by
    n. dreampy fits with the weights as given and variancePartition with
    them divided by their mean, hence the division; a mixed-model fit is
    made with them divided by their mean in both, and needs none.

    The coefficients are the model's own (fit.model_coefficients), so
    contrasts change nothing.

    A feature whose fit failed or has fewer than one residual degree of
    freedom, or whose sigma, sigma_u, coefficients or weights are not all
    finite, or whose weights are not all above zero, is NaN in every numeric
    column. A random effect at zero is 0.

    Differences from variancePartition
    ----------------------------------
    - **The estimator.** fit_models() fits by REML by default, and
      fitExtractVarPartModel by ML (its default, REML = FALSE), so the
      variance components differ. To reproduce variancePartition, fit with ``reml=False``; ``ddf=None``
      saves the degrees of freedom the table does not use::

          fit = dp.fit_models(adata, formula, reml=False, ddf=None)
          table = dp.variance_explained(fit)

      How far each estimator is from the truth, in a simulation over
      sample sizes, covariates, random intercepts and weights, is in the
      repository's validation/README.md, "REML and ML in the
      variance-explained table".

    - **A categorical fixed effect in a mixed model.** variancePartition
      refuses such a fit, because each column's share depends on how the
      factor is coded. Here it is computed by the same rule, per column. The
      factor is coded against its first level in sorted order, as R codes
      it by default; the factor's columns together share T whatever the
      coding, and how T is split among them and the other columns depends on
      it.
    - **The order of the random effects** is by code point, the same on
      every system, so a name with a capital letter comes before the names
      in lower case. R sorts by the locale, and can put it elsewhere.

    Raises
    ------
    TypeError
        fit is not a DEFit, or fractions is not a boolean.
    ValueError
        The fit does not hold what the table needs: its design matrix, its
        coefficients, the status of its features, sigma, sigma_u for a
        mixed-model fit, col_to_term for a fixed-effects fit, weights of
        its shape. The fit's method is neither ``"lmm"`` nor ``"lm"``. Two
        columns of the table would have one name: a design column, a term or
        a grouping variable called ``Residuals`` or ``method``, or a grouping
        variable with the name of a column. The model has no intercept;
        variancePartition refuses such a model too.
    """
    if not isinstance(fit, DEFit):
        raise TypeError(
            f"variance_explained() takes a DEFit, the result of fit_models(); got "
            f"{type(fit).__name__}."
        )
    if not isinstance(fractions, (bool, np.bool_)):
        raise TypeError(
            f"fractions must be True or False; got {fractions!r} ({type(fractions).__name__})."
        )
    fractions = bool(fractions)

    kind = fit.method
    if kind not in _KINDS:
        raise ValueError(
            f"The fit's method is {kind!r}; variance_explained() takes a mixed-model fit "
            '("lmm") or a fixed-effects fit ("lm").'
        )
    mixed = kind == "lmm"

    n_genes = len(fit.gene_names)
    n_samples = len(fit.sample_names)
    coef_names = [str(name) for name in fit.coef_names]
    n_coef = len(coef_names)

    X = np.asarray(fit.design_matrix, dtype=np.float64)
    if X.ndim != 2 or X.size == 0 or X.shape != (n_samples, n_coef):
        raise ValueError(
            f"The fit has no usable design matrix: its shape is {X.shape}, where "
            f"({n_samples}, {n_coef}) was expected, one row for each sample and one column "
            "for each coefficient."
        )

    coefficients = np.asarray(fit.coefficients, dtype=np.float64)
    if coefficients.ndim != 2 or coefficients.shape[0] != n_genes or coefficients.shape[1] < n_coef:
        raise ValueError(
            f"The fit has no usable coefficients: their shape is {coefficients.shape}, where "
            f"{n_genes} rows, one for each feature, and at least {n_coef} columns were expected."
        )
    beta = coefficients[:, coefficients.shape[1] - n_coef :]

    status = np.asarray(fit.fit_status)
    if status.shape != (n_genes,):
        raise ValueError(
            f"The fit does not hold the status of each feature: fit_status has the shape "
            f"{status.shape}, where ({n_genes},) was expected."
        )

    sigma = np.asarray(fit.sigma, dtype=np.float64)
    if sigma.shape != (n_genes,):
        raise ValueError(
            f"The fit does not hold sigma for each feature: its shape is {sigma.shape}, where "
            f"({n_genes},) was expected."
        )

    col_to_term = fit.col_to_term
    if col_to_term is not None and len(col_to_term) != n_coef:
        raise ValueError(
            f"col_to_term has {len(col_to_term)} entries and the design has {n_coef} columns; "
            "it must name the term of each column."
        )
    if not mixed and col_to_term is None:
        raise ValueError(
            "A fixed-effects fit is split by term, and this fit has no col_to_term to say which "
            "columns belong to which term. A fit from fit_models() has one; a fit object built "
            "from per-feature results needs create_de_fit_from_results(..., design=...)."
        )

    if col_to_term is not None:
        intercept = [owner is None for owner in col_to_term]
    else:
        intercept = [name == _INTERCEPT for name in coef_names]
    if not any(intercept):
        raise ValueError(
            "The model has no intercept, and variance_explained() needs one: without it the "
            "fixed effects carry the mean of the data. variancePartition refuses such a model "
            'too ("No Intercept term was specified in the formula"). Fit the model with an '
            "intercept; a factor coded in full gives the same fit with one."
        )

    if mixed:
        if not fit.sigma_u:
            raise ValueError(
                "A mixed-model fit needs sigma_u, the standard deviation of each random effect, "
                "and this fit has none."
            )
        grouping_names = sorted(str(name) for name in fit.sigma_u)
        by_name = {str(name): values for name, values in fit.sigma_u.items()}
        sigma_u = (
            np.column_stack(
                [np.asarray(by_name[name], dtype=np.float64) for name in grouping_names]
            )
            if n_genes
            else np.zeros((0, len(grouping_names)))
        )
        if sigma_u.shape != (n_genes, len(grouping_names)):
            raise ValueError(
                "sigma_u must hold one value for each feature for each grouping variable; "
                f"its arrays give the shape {sigma_u.shape}, where "
                f"({n_genes}, {len(grouping_names)}) was expected."
            )
        fixed_columns = [[j] for j in range(n_coef) if not intercept[j]]
        fixed_names = [coef_names[j] for j in range(n_coef) if not intercept[j]]
    else:
        grouping_names = []
        sigma_u = np.zeros((n_genes, 0))
        terms = list(dict.fromkeys(str(owner) for owner in col_to_term if owner is not None))
        fixed_columns = [
            [j for j, owner in enumerate(col_to_term) if owner is not None and str(owner) == term]
            for term in terms
        ]
        fixed_names = terms

    columns = [*grouping_names, *fixed_names, _RESIDUALS]
    seen: dict[str, int] = {}
    for name in [*columns, _METHOD]:
        seen[name] = seen.get(name, 0) + 1
    repeated = [name for name, count in seen.items() if count > 1]
    if repeated:
        raise ValueError(
            "Two columns of the table would have the same name: "
            + ", ".join(repr(name) for name in repeated)
            + ". The table has a column for each grouping variable, each "
            + ("design column" if mixed else "term")
            + ', and "Residuals" and "method"; rename the variable in the metadata and fit '
            "again."
        )

    weights = fit.weights
    if weights is not None:
        weights = np.asarray(weights, dtype=np.float64)
        if weights.shape != (n_genes, n_samples):
            raise ValueError(
                f"The fit's weights have the shape {weights.shape}, where ({n_genes}, "
                f"{n_samples}) was expected, one row for each feature."
            )

    values = np.full((n_genes, len(columns)), np.nan)
    for i in range(n_genes):
        if int(status[i]) not in _USABLE:
            continue
        values[i] = _components(
            X,
            beta[i],
            sigma[i],
            None if weights is None else weights[i],
            mixed=mixed,
            fixed_columns=fixed_columns,
            sigma_u=sigma_u[i],
        )
    if fractions:
        with np.errstate(invalid="ignore", divide="ignore"):
            values = values / values.sum(axis=1, keepdims=True)

    method = ("REML" if fit.reml else "ML") if mixed else "lm"
    table = pd.DataFrame(
        values,
        index=pd.Index(np.asarray(fit.gene_names), name="id"),
        columns=columns,
        dtype=np.float64,
    )
    table[_METHOD] = method
    table.attrs = {
        "method": method,
        "formula": fit.formula,
        "fractions": fractions,
        "assay_name": fit.assay_name,
    }
    return table


def _components(X, beta, sigma, weights, *, mixed, fixed_columns, sigma_u=()):
    """
    The components of one feature, unscaled: random effects, fixed effects, residual.

    Parameters
    ----------
    X : (n, p) array
        The design matrix.
    beta : (p,) array
        The model's coefficients.
    sigma : float
        The residual standard deviation, as the fit holds it.
    weights : (n,) array or None
        The weights as given to the fit; None for a fit without weights.
    mixed : bool
        True for a mixed-model fit, False for a fixed-effects fit.
    fixed_columns : sequence of sequences of int
        For each fixed column of the table, the columns of X it holds: one
        each for a mixed-model fit, a term's columns for a fixed-effects fit.
        The intercept is in none of them.
    sigma_u : sequence of float
        The standard deviation of each random effect, in the table's order;
        empty for a fixed-effects fit.

    Returns
    -------
    (len(sigma_u) + len(fixed_columns) + 1,) array
        NaN everywhere when an input is not finite or a weight is not above
        zero.
    """
    X = np.asarray(X, dtype=np.float64)
    beta = np.asarray(beta, dtype=np.float64)
    sigma_u = np.asarray(sigma_u, dtype=np.float64)
    n, p = X.shape
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=np.float64)
    out = np.full(len(sigma_u) + len(fixed_columns) + 1, np.nan)

    if not (
        np.isfinite(sigma)
        and np.all(np.isfinite(sigma_u))
        and np.all(np.isfinite(beta))
        and np.all(np.isfinite(w))
        and np.all(w > 0)
    ):
        return out

    # variancePartition's weighted.var rescales w to sum to n and divides by
    # n - 1. Times (n - 1) / n, as the mixed-model rule and a component of a
    # fixed-effects fit both take it, that is sum(w (x - mean)^2) / n.
    w_n = w * n / np.sum(w)

    def population_variance(x):
        mean = np.sum(w_n * x) / n
        return np.sum(w_n * (x - mean) ** 2) / n

    parts = [X[:, cols] @ beta[cols] for cols in fixed_columns]
    k = len(sigma_u)
    out[:k] = sigma_u**2

    if mixed:
        if parts:
            v = np.array([population_variance(x) for x in parts])
            total = population_variance(np.sum(parts, axis=0))
            with np.errstate(invalid="ignore", divide="ignore"):
                out[k : k + len(parts)] = v / np.sum(v) * total
        out[-1] = sigma**2
    else:
        for m, x in enumerate(parts):
            out[k + m] = population_variance(x)
        rdf = n - p
        out[-1] = sigma**2 / np.mean(w) * rdf / n if rdf > 0 else np.nan
    return out

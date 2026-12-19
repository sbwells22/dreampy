"""
Fitted values, residuals and partial residuals of a fit.

Three functions of a fit object. Each returns an array with one row for each
feature and one column for each sample, on the scale of the response and not
weighted. Nothing is fitted again and nothing is stored on the fit.

With X beta the fixed part of the model and Z b the member effects of its
random effects (fit.random_effects):

    fitted_values(fit)                       X beta + Z b
    fitted_values(fit, random_effects=False) X beta
    residuals(fit, y)                        y - X beta - Z b
    residuals(fit, y, random_effects=True)   y - X beta
    partial_residuals(fit, y, term)          the residual, plus what the named
                                             term contributes

In all three, random_effects says whether the returned array contains the
member effects. A model without a random effect has none, and the argument
then changes nothing.

A feature with no usable fit (failed, or set aside as LOW_DF) is NaN in every
sample.
"""

from typing import Any

import numpy as np

from .de_types import DEFit, FitStatus

_INTERCEPT = "(Intercept)"


# =============================================================================
# What the fit holds
# =============================================================================


def _has_usable_fit(fit: DEFit) -> np.ndarray:
    """(n_features,) True where the feature has a fit to report."""
    status = np.asarray(fit.fit_status)
    return (status == FitStatus.SUCCESS) | (status == FitStatus.BOUNDARY)


def _masked(fit: DEFit, values: np.ndarray) -> np.ndarray:
    """A new float array, NaN in the rows of features with no usable fit."""
    values = np.array(values, dtype=np.float64)
    values[~_has_usable_fit(fit)] = np.nan
    return values


def _is_mixed(fit: DEFit) -> bool:
    return fit.method == "lmm"


def _design_matrix(fit: DEFit) -> np.ndarray:
    return np.asarray(fit.design_matrix, dtype=np.float64)


def _fixed_part(fit: DEFit) -> np.ndarray:
    """X beta, features by samples. model_coefficients, so that contrasts do not matter."""
    return np.asarray(fit.model_coefficients, dtype=np.float64) @ _design_matrix(fit).T


def _grouping_variables(fit: DEFit, asked_for: str) -> list[str]:
    """
    The grouping variables of a mixed model, after checking that the fit holds
    their member effects and the member of each sample.
    """
    effects, index = fit.random_effects, fit.grouping_index
    if effects is None or index is None or any(name not in index for name in effects):
        raise ValueError(
            f"{asked_for} needs the member effects of the random effects and the member of "
            "each sample, and this fit does not hold both. A fit from fit_models() does; a "
            "fit object built from per-feature results needs its design "
            "(create_de_fit_from_results(..., design=...)) and results that carry "
            "random_effects."
        )
    return list(effects)


def _member_part(fit: DEFit, grouping: str) -> np.ndarray:
    """Z b for one grouping variable: each sample gets the effect of its own member."""
    effects = np.asarray(fit.random_effects[grouping], dtype=np.float64)  # type: ignore[index]
    members = np.asarray(fit.grouping_index[grouping], dtype=np.intp)  # type: ignore[index]
    return effects[:, members]


def _fitted(fit: DEFit, random_effects: bool, asked_for: str) -> np.ndarray:
    """X beta, with Z b when asked for and the model has random effects. Not masked."""
    values = _fixed_part(fit)
    if random_effects and _is_mixed(fit):
        for grouping in _grouping_variables(fit, asked_for):
            values = values + _member_part(fit, grouping)
    return values


# =============================================================================
# The response
# =============================================================================


def _checked_response(fit: DEFit, response: Any) -> np.ndarray:
    """
    The response as a new float array, features by samples, after checking that
    it is the shape of the fit, that an AnnData has the fit's names in the
    fit's order, and that every value is finite.
    """
    is_anndata = hasattr(response, "X") and hasattr(response, "obs")
    if is_anndata:
        stored = response.X
        values = stored.toarray() if hasattr(stored, "toarray") else np.asarray(stored)
        values = values.T
    else:
        values = np.asarray(response)

    expected = (len(fit.gene_names), len(fit.sample_names))
    if values.shape != expected:
        layout = (
            "An AnnData is samples by features" if is_anndata else "An array is features by samples"
        )
        raise ValueError(
            f"The response has shape {values.shape} as (features, samples), and the fit has "
            f"{expected[0]} features and {expected[1]} samples. {layout}. Pass the response "
            "the model was fitted to."
        )

    if is_anndata:
        _check_names(response.var_names, fit.gene_names, "feature names")
        _check_names(response.obs_names, fit.sample_names, "sample names")

    try:
        values = np.array(values, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"The response is not numeric: {error}") from error
    n_bad = int(np.sum(~np.isfinite(values)))
    if n_bad:
        raise ValueError(
            f"The response has {n_bad} value(s) that are not finite (NaN or infinite). Pass "
            "the response the model was fitted to, which fit_models() requires to be finite."
        )
    return values


def _check_names(found: Any, expected: Any, what: str) -> None:
    found = np.asarray(found).astype(str)
    expected = np.asarray(expected).astype(str)
    if np.array_equal(found, expected):
        return
    if sorted(found.tolist()) == sorted(expected.tolist()):
        detail = "They are the same names in another order; nothing is reordered here."
    else:
        position = int(np.flatnonzero(found != expected)[0])
        detail = (
            f"The first difference is at position {position}: {found[position]!r} in the "
            f"response and {expected[position]!r} in the fit."
        )
    raise ValueError(
        f"The {what} of the response are not those of the fit, in the fit's order. {detail}"
    )


# =============================================================================
# Public functions
# =============================================================================


def fitted_values(fit: DEFit, random_effects: bool = True) -> np.ndarray:
    """
    The fitted values of every feature.

    Parameters
    ----------
    fit : DEFit
        A fit from fit_models(), before or after ebayes().
    random_effects : bool, default True
        Whether the result contains the member effects of the random effects.
        True gives X beta + Z b, what lme4's fitted() gives. False gives the
        fixed part, X beta. A model without a random effect has no member
        effects, and the argument changes nothing.

    Returns
    -------
    np.ndarray (n_features, n_samples)
        On the scale of the response. NaN in every sample for a feature with
        no usable fit. A new array each time.

    Raises
    ------
    ValueError
        If the member effects are asked for and the fit does not hold them
        with the member of each sample, as a fit object built by hand without
        its design does not.
    """
    return _masked(fit, _fitted(fit, random_effects, "fitted_values() with random_effects=True"))


def residuals(fit: DEFit, response: Any, random_effects: bool = False) -> np.ndarray:
    """
    The residuals of every feature: the response minus the fitted values.

    They are on the scale of the response and are not weighted, whether or not
    the fit used weights.

    Parameters
    ----------
    fit : DEFit
        A fit from fit_models(), before or after ebayes().
    response : np.ndarray or AnnData
        The response the model was fitted to, as fit_models() takes it: an
        array of features by samples, or an AnnData of samples by features in
        .X. The fit does not keep it. An AnnData must have the fit's feature
        and sample names in the fit's order. The names of anything else are
        not checked: an array is taken to be in the fit's order.
    random_effects : bool, default False
        Whether the result contains the member effects of the random effects.
        False gives y - X beta - Z b, what lme4's residuals() gives. True
        leaves the member effects in: y - X beta. A model without a random
        effect has no member effects, and the argument changes nothing.

    Returns
    -------
    np.ndarray (n_features, n_samples)
        NaN in every sample for a feature with no usable fit. A new array
        each time.

    Raises
    ------
    ValueError
        If the response is not the shape of the fit, if an AnnData has other
        names or another order, if a value is not finite, or if the member
        effects are needed and the fit does not hold them with the member of
        each sample.
    """
    values = _checked_response(fit, response)
    fitted = _fitted(fit, not random_effects, "residuals() with random_effects=False")
    return _masked(fit, values - fitted)


def partial_residuals(
    fit: DEFit,
    response: Any,
    term: str,
    random_effects: bool = False,
    intercept: bool = False,
) -> np.ndarray:
    """
    The partial residuals of every feature for one term of the model.

    The residual plus what the named term contributes to the fitted values:
    the response with every other part of the model taken out. Plotted against
    the term, it shows the term's effect as the model sees it.

    For "y ~ condition + age + (1|donor) + (1|hospital)":

        dp.partial_residuals(fit, y, term="age")        residual + age's slope * age
        dp.partial_residuals(fit, y, term="condition")  residual + condition's columns
        dp.partial_residuals(fit, y, term="donor")      residual + each donor's effect

    Parameters
    ----------
    fit : DEFit
        A fit from fit_models(), before or after ebayes().
    response : np.ndarray or AnnData
        The response the model was fitted to, as for residuals().
    term : str
        A fixed variable of the fitted model, or one of its grouping
        variables. A term is named by its variable ("condition"), not by one
        of its coefficients ("condition_b"). For a categorical variable the
        contributions of all its columns are added; a sample at the reference
        level gets none. For a grouping variable each sample gets the effect
        of its own member.
    random_effects : bool, default False
        Whether the result contains the member effects of the random effects
        other than the term. False takes them out. True leaves them in, for a
        fixed term. A grouping variable given as the term is always included,
        and cannot be combined with True (see Raises). A model without a
        random effect has no member effects, and the argument changes nothing.
    intercept : bool, default False
        Add the intercept, so that the values are on the scale of the response
        and not centred near zero. It is added to every sample, whatever kind
        of term is named.

    Returns
    -------
    np.ndarray (n_features, n_samples)
        NaN in every sample for a feature with no usable fit. A new array
        each time.

    Raises
    ------
    ValueError
        - The response does not match the fit, as for residuals(). The
          response is checked first.
        - The fit does not say which columns belong to which term: it was not
          built from a design.
        - The term is not in the fitted model. A term that cleaning removed is
          not, and neither is a grouping variable of a model without random
          effects. The message lists the terms the model has and the messages
          of its design.
        - The term is the intercept. Name another term and pass
          intercept=True.
        - intercept=True and the fitted model has no intercept.
        - The term is a grouping variable and random_effects=True. With every
          member effect left in, the term's own would be counted twice, or
          else the result would be the same whichever grouping variable was
          named: residuals(fit, response, random_effects=True).
    """
    values = _checked_response(fit, response)

    if fit.col_to_term is None:
        raise ValueError(
            "partial_residuals() needs to know which columns of the design belong to which "
            "term, and this fit was not built from a design. A fit from fit_models() is; a "
            "fit object built from per-feature results needs "
            "create_de_fit_from_results(..., design=...)."
        )
    coef_names = [str(name) for name in fit.coef_names]
    fixed_terms = list(dict.fromkeys(owner for owner in fit.col_to_term if owner is not None))
    grouping_terms = list(fit.random_effect_levels or {}) if _is_mixed(fit) else []

    if term == _INTERCEPT:
        raise ValueError(
            "The intercept cannot be the term of partial_residuals(). To have it added to "
            "the values, name a fixed variable or a grouping variable as the term and pass "
            "intercept=True."
        )
    if term not in fixed_terms and term not in grouping_terms:
        present = ", ".join(repr(name) for name in fixed_terms + grouping_terms) or "none"
        text = (
            f"The term {term!r} is not in the fitted model. A term is named by its variable. "
            f"The terms of the model are: {present}."
        )
        if fit.design_messages:
            text += " Messages from the design: " + " ".join(fit.design_messages)
        raise ValueError(text)
    if intercept and _INTERCEPT not in coef_names:
        raise ValueError(
            "intercept=True was given, and the fitted model has no intercept to add. Leave it out."
        )

    is_grouping = term not in fixed_terms
    if is_grouping and random_effects:
        raise ValueError(
            f"{term!r} is a grouping variable, and random_effects=True leaves every member "
            "effect in the residual. Its own would then be counted twice, or else the result "
            "would be the same whichever grouping variable was named. For the response with "
            "only the fixed part taken out, use residuals(fit, response, "
            f"random_effects=True); for the effect of {term!r} alone, leave random_effects "
            "at False."
        )

    fitted = _fitted(fit, not random_effects, "partial_residuals() with random_effects=False")
    values = values - fitted
    if is_grouping:
        values = values + _member_part(fit, term)
    else:
        columns = [i for i, owner in enumerate(fit.col_to_term) if owner == term]
        coefficients = np.asarray(fit.model_coefficients, dtype=np.float64)[:, columns]
        values = values + coefficients @ _design_matrix(fit)[:, columns].T
    if intercept:
        position = coef_names.index(_INTERCEPT)
        values = values + np.asarray(fit.model_coefficients, dtype=np.float64)[:, [position]]
    return _masked(fit, values)

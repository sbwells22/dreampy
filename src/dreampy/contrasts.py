"""
Contrasts: weighted sums of the coefficients of a model.

Nothing is fitted here. What a user writes is turned into a checked matrix
with one row for each coefficient of the design and one column for each
contrast.

A contrast can be written in three ways:

    an expression    "stage_late - stage_early", "(a + b) / 2 - c"
    weights by name  {"stage_late": 1, "stage_early": -1}
    a DataFrame      rows labelled by coefficient, one column per contrast

and make_contrasts() can generate every comparison of two levels of a
categorical variable.

An expression is parsed with Python's ast module and is never evaluated as
code. It may hold coefficient names, numbers, + - * /, parentheses and a minus
sign in front of a term, and must be linear in the coefficients. A coefficient
name that is not a valid identifier, such as "stage_late-MS" or "(Intercept)",
is written between backticks.

Public:
- make_contrasts(): expressions, weights and pairwise comparisons to a matrix
- coef_names(): the coefficient names of a model, before any fit
- check_contrasts(): a dictionary or a DataFrame, checked against a design
- ContrastWarning: the category of the warnings issued here
"""

import ast
import math
import numbers
import warnings

import numpy as np
import pandas as pd

from .design import Design, DesignWarning, _build

# A weight counts as zero when it is smaller than this, times the largest
# absolute weight of the contrast where that is above one. For weights no
# larger than one this is the tolerance variancePartition::makeContrastsDream
# applies to the sum of the weights, sqrt(.Machine$double.eps).
ZERO_TOLERANCE = float(np.sqrt(np.finfo(float).eps))


class ContrastWarning(UserWarning):
    """A contrast that is fitted as written and may not be what was meant."""


# =============================================================================
# Public functions
# =============================================================================


def coef_names(
    formula, metadata: pd.DataFrame | None = None, *, on_redundant: str = "drop"
) -> tuple[str, ...]:
    """
    The coefficient names of a model, before any fit.

    These are the names a contrast is written in.

    Parameters
    ----------
    formula : str, Formula or Design
        The model, or a design built from it.
    metadata : pd.DataFrame, optional
        Sample metadata. Needed with a formula; must be left out with a
        design.
    on_redundant : {"drop", "raise"}
        As for build_design(): with "raise", a formula from which anything
        would be removed is an error. It has no effect with a design, which
        keeps the setting it was built with.

    Returns
    -------
    tuple of str
        The design's coef_names: one name for each column of the
        fixed-effects matrix, after anything redundant has been removed.

    Raises
    ------
    TypeError
        If a formula is given without metadata.
    ValueError
        If metadata is given with a design. Whatever build_design() raises
        for the formula.

    Warns
    -----
    DesignWarning
        Once for each message of a design built here.
    """
    return _design_of(formula, metadata, on_redundant, "coef_names").coef_names


def make_contrasts(
    formula,
    metadata: pd.DataFrame | None = None,
    contrasts: dict | None = None,
    pairwise=None,
    *,
    on_redundant: str = "drop",
) -> pd.DataFrame:
    """
    Build a matrix of contrasts for a model.

    Parameters
    ----------
    formula : str, Formula or Design
        The model, or a design built from it.
    metadata : pd.DataFrame, optional
        Sample metadata. Needed with a formula; must be left out with a
        design.
    contrasts : dict, optional
        Contrasts by name. Each value is either an expression over the
        coefficient names or a dictionary of weights by coefficient name, and
        the two can be mixed:

            {"late_vs_early": "stage_late - stage_early",
             "ms": {"stage_late": 0.5, "stage_early": 0.5}}

        An expression may hold coefficient names, numbers, + - * /,
        parentheses and a minus sign in front of a term. A name that is not a
        valid identifier is written between backticks:
        "`stage_late-MS` - `(Intercept)`". Whitespace between backticks is
        part of the name. A coefficient whose name itself holds a backtick
        can be given a weight only in a dictionary.
    pairwise : str or list of str, optional
        A categorical fixed variable, or several. For each, every level is
        compared with every level before it. A contrast is named
        "<later>_vs_<earlier>" and is the later level minus the earlier one.
        With several variables each name has its variable in front:
        "stage:late_vs_early". The result does not depend on whether the
        formula has an intercept.
    on_redundant : {"drop", "raise"}
        As for build_design(): with "raise", a formula from which anything
        would be removed is an error. It has no effect with a design, which
        keeps the setting it was built with. Given by name.

    At least one of contrasts and pairwise is needed.

    Returns
    -------
    pd.DataFrame
        One row for each coefficient, in the order of the design, and one
        column for each contrast: those of pairwise first, in the order of
        the variables and of their levels, then those of contrasts in the
        order given.

    Raises
    ------
    TypeError
        If a formula is given without metadata; if contrasts is not a
        dictionary; if a contrast name is not text; if a
        contrast is neither an expression nor a dictionary; if a weight is
        not a real number (a boolean is not); if pairwise is not a name or a
        list of names.
    ValueError
        If metadata is given with a design. If neither contrasts nor pairwise
        is given, or contrasts is empty. For a contrast: a name that is not a coefficient (the message lists
        the coefficients, or quotes the design's message when the column was
        removed from the design); an expression that is not linear, holds
        anything but names, numbers and arithmetic, leaves a constant,
        divides by zero or cannot be read; a weight that is not finite; every
        weight zero; a name that is empty, is the name of a coefficient or is
        the name of another contrast. For pairwise: a variable that is not in
        the model, is not categorical, is a grouping variable, was removed
        from the design, has fewer than two levels or is named twice; a
        generated name that is already taken. Whatever build_design() raises
        for the formula.

    Warns
    -----
    ContrastWarning
        For a contrast of `contrasts` with one non-zero weight: it repeats
        the test of that coefficient. In a design without an intercept, for a
        contrast of `contrasts` whose weights do not sum to zero. A contrast
        generated by pairwise does not warn.
    DesignWarning
        Once for each message of a design built here.

    Notes
    -----
    A weight counts as zero when it is smaller than
    sqrt(eps) * max(1, largest absolute weight of the contrast), about
    1.5e-8 for weights no larger than one. The same threshold decides whether
    every weight is zero, whether one weight is not, and whether the weights
    sum to zero. A contrast whose weights are all below it is refused;
    multiplying a contrast by a constant gives the same test. Weights below
    the threshold are returned as they were written and are not set to zero.

    A pairwise contrast compares the levels the design holds for the
    variable (Design.factor_levels). Under reference coding the reference
    level has no coefficient, and a comparison with it is the coefficient of
    the other level.
    """
    design = _design_of(formula, metadata, on_redundant, "make_contrasts")
    if contrasts is None and pairwise is None:
        raise ValueError("make_contrasts needs contrasts, pairwise or both; neither was given.")
    if contrasts is not None and not isinstance(contrasts, dict):
        raise TypeError(
            "make_contrasts: contrasts must be a dictionary of expressions or of weights by "
            f"contrast name; got {type(contrasts).__name__}. A DataFrame of contrasts is "
            "already a matrix and needs no building."
        )

    generated = None if pairwise is None else _pairwise(pairwise, design)
    custom = None if contrasts is None else _from_dictionary(contrasts, design)

    if generated is None:
        result = custom
    elif custom is None:
        result = generated
    else:
        taken = [name for name in custom.columns if name in generated.columns]
        if taken:
            raise ValueError(
                f"The contrast name {_quoted(taken)} in contrasts is also a name that pairwise "
                "generates. Give the contrast another name."
            )
        result = pd.concat([generated, custom], axis=1)

    if custom is not None:
        _warn_about(custom, design, stacklevel=3)
    return result


def check_contrasts(
    contrasts, design: Design, on_invalid: str = "raise", stacklevel: int = 2
) -> pd.DataFrame | None:
    """
    Contrasts as a checked matrix for a design.

    This is what fitting calls with the contrasts it is given.

    Parameters
    ----------
    contrasts : dict or pd.DataFrame
        A dictionary as make_contrasts() takes it, or a DataFrame with one
        row for each coefficient, labelled by coefficient name, and one
        column for each contrast. The rows may be in any order.
    design : Design
        The design the contrasts are for.
    on_invalid : {"raise", "skip"}
        What to do with a contrast of a dictionary that names a coefficient
        this design does not have, as happens when one set of contrasts is
        used for several assays and a level is absent from one of them.
        "raise", the default, stops. "skip" leaves that contrast out, with one
        ContrastWarning that names every contrast left out and the
        coefficient it lacked. Every other fault of a contrast is an error
        under either value. A DataFrame is a matrix for one design: its row
        labels must be this design's coefficients under either value.
    stacklevel : int
        Where the warnings point: 2 is the caller of this function.

    Returns
    -------
    pd.DataFrame or None
        A new DataFrame of floating-point weights, rows in the order of the
        design's coefficients and columns in the order given. None when
        on_invalid="skip" left no contrast.

    Raises
    ------
    TypeError
        If design is not a Design; if contrasts is neither a dictionary nor a
        DataFrame; for a dictionary, as make_contrasts(); for a DataFrame, a
        column name that is not text or a column that does not hold real
        numbers (a boolean or object column does not).
    ValueError
        If on_invalid is neither "raise" nor "skip". For a dictionary, as
        make_contrasts(). For a DataFrame: no columns; a
        column name that is empty, is given twice or is the name of a
        coefficient; a row label that is not a coefficient (with the design's
        message when that column was removed from the design) or is given
        twice; a coefficient without a row; a weight that is not finite; a
        column with every weight zero.

    Warns
    -----
    ContrastWarning
        For a dictionary, as make_contrasts(). A DataFrame is checked for
        errors only and warns about nothing: a matrix from make_contrasts()
        has had its warnings, and its pairwise columns are meant to have one
        non-zero weight under reference coding.
    """
    if not isinstance(design, Design):
        raise TypeError(
            f"check_contrasts: design must be a dreampy Design; got {type(design).__name__}."
        )
    if not isinstance(on_invalid, str) or on_invalid not in ("raise", "skip"):
        raise ValueError(
            f"Unknown on_invalid={on_invalid!r}. Use 'raise' to stop on a contrast that names a "
            "coefficient this model does not have, or 'skip' to leave that contrast out."
        )
    if isinstance(contrasts, pd.DataFrame):
        return _from_frame(contrasts, design)
    if isinstance(contrasts, dict):
        skipped: dict[str, str] | None = {} if on_invalid == "skip" else None
        result = _from_dictionary(contrasts, design, skipped=skipped)
        if skipped:
            reasons = " ".join(f"'{name}': {reason}" for name, reason in skipped.items())
            left = "none is left" if result is None else f"{result.shape[1]} left"
            warnings.warn(
                f"Skipped {len(skipped)} of {len(contrasts)} contrasts that name a coefficient "
                f"this model does not have ({left}). {reasons}",
                ContrastWarning,
                stacklevel=stacklevel,
            )
        if result is not None:
            _warn_about(result, design, stacklevel=stacklevel + 1)
        return result
    raise TypeError(
        "contrasts must be a dictionary by contrast name or a DataFrame with a row for each "
        f"coefficient; got {type(contrasts).__name__}."
    )


# =============================================================================
# The design
# =============================================================================


def _design_of(formula, metadata, on_redundant, function: str) -> Design:
    """
    The design for one call of a public function here.

    A design is used as it is, whatever on_redundant says. A formula is built
    into one and each of its messages is issued once as a DesignWarning,
    pointing at the caller of the public function. Metadata with a design is a
    ValueError, as it is from fit_models() and estimate_weights().
    """
    if isinstance(formula, Design):
        if metadata is not None:
            raise ValueError(
                f"{function}: metadata was passed together with a design. A design already "
                "holds what it needs from the metadata it was built with, so metadata here "
                "would be ignored. Pass a formula with metadata, or a design alone."
            )
        return formula
    if metadata is None:
        raise TypeError(
            f"{function}: metadata is needed with a formula. Pass the sample metadata, or a "
            "design built with build_design()."
        )
    design = _build(formula, metadata, on_redundant)
    for message in design.messages:
        warnings.warn(message, DesignWarning, stacklevel=3)
    return design


def _quoted(names) -> str:
    return ", ".join(f"'{name}'" for name in names)


class _NotACoefficient(ValueError):
    """A contrast names something that is not a coefficient of the design."""


def _not_a_coefficient(name, design: Design, where: str) -> ValueError:
    """The error for a name that is not a coefficient of the design."""
    if isinstance(name, str) and name in design.dropped:
        return _NotACoefficient(
            f"{where}: '{name}' is not a coefficient of the model, because it was removed "
            f"from the design. {design.dropped[name]}"
        )
    shown = f"'{name}'" if isinstance(name, str) else repr(name)
    return _NotACoefficient(
        f"{where}: {shown} is not a coefficient of the model. The coefficients are "
        f"{_quoted(design.coef_names)}. A name that is not a valid identifier is written "
        "between backticks in an expression."
    )


# =============================================================================
# Expressions
# =============================================================================


def _without_backticks(expression: str, where: str) -> tuple[str, dict[str, str]]:
    """
    Replace each backticked name of an expression with a placeholder identifier.

    Python's parser does not read backticks. Each name between a pair of them
    is replaced with an identifier that occurs nowhere in the expression, set
    off by spaces so that it cannot join what stands next to it.

    Returns
    -------
    text : str
        The expression with placeholders.
    names : dict of str to str
        The name each placeholder stands for.
    """
    if "`" not in expression:
        return expression, {}
    pieces = expression.split("`")
    if len(pieces) % 2 == 0:
        raise ValueError(
            f"{where}: a backtick is not closed in {expression!r}. A name that is not a valid "
            "identifier is written between two backticks."
        )
    prefix = "_name"
    while prefix in expression:
        prefix += "_"
    names: dict[str, str] = {}
    text = []
    for position, piece in enumerate(pieces):
        if position % 2 == 0:
            text.append(piece)
            continue
        if piece == "":
            raise ValueError(f"{where}: there is nothing between two backticks in {expression!r}.")
        placeholder = f"{prefix}{len(names)}"
        names[placeholder] = piece
        text.append(f" {placeholder} ")
    return "".join(text), names


def _weights_of_expression(expression: str, design: Design, where: str) -> dict[str, float]:
    """
    The weights an expression gives to the coefficients.

    Raises
    ------
    ValueError
        If the expression is empty, cannot be read, holds anything but
        coefficient names, numbers and arithmetic, is not linear, divides by
        zero, gives a weight that is not finite or leaves a constant.
    """
    if expression.strip() == "":
        raise ValueError(f"{where}: the expression is empty.")
    text, names = _without_backticks(expression, where)
    allowed = (
        "An expression may hold coefficient names, numbers, + - * /, parentheses and a minus "
        "sign in front of a term."
    )

    try:
        tree = ast.parse(text.strip(), mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        raise ValueError(
            f"{where}: {expression!r} cannot be read as an expression. {allowed}"
        ) from None

    def refuse(reason: str) -> ValueError:
        return ValueError(f"{where}: {reason} in {expression!r}. {allowed}")

    def linear(node) -> tuple[float, dict[str, float]]:
        """A constant and weights by coefficient name."""
        if isinstance(node, ast.Constant):
            value = node.value
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise refuse(f"{value!r} is not a number")
            try:
                return float(value), {}
            except OverflowError:
                return math.inf, {}
        if isinstance(node, ast.Name):
            name = names.get(node.id, node.id)
            if name not in design.coef_names:
                raise _not_a_coefficient(name, design, f"{where}, in {expression!r}")
            return 0.0, {name: 1.0}
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            constant, weights = linear(node.operand)
            return -constant, {name: -weight for name, weight in weights.items()}
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            constant, weights = linear(node.left)
            other_constant, other_weights = linear(node.right)
            sign = 1.0 if isinstance(node.op, ast.Add) else -1.0
            weights = dict(weights)
            for name, weight in other_weights.items():
                weights[name] = weights.get(name, 0.0) + sign * weight
            return constant + sign * other_constant, weights
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            constant, weights = linear(node.left)
            other_constant, other_weights = linear(node.right)
            if weights and other_weights:
                raise refuse("a product of coefficients is not linear")
            if weights:
                constant, other_constant = other_constant, constant
                other_weights = weights
            # `constant` is now the pure number.
            return (
                constant * other_constant,
                {name: constant * weight for name, weight in other_weights.items()},
            )
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            constant, weights = linear(node.left)
            divisor, divisor_weights = linear(node.right)
            if divisor_weights:
                raise refuse("a division by a coefficient is not linear")
            if divisor == 0.0:
                raise refuse("a division by zero")
            return (
                constant / divisor,
                {name: weight / divisor for name, weight in weights.items()},
            )
        raise refuse("something other than names, numbers and arithmetic")

    try:
        constant, weights = linear(tree.body)
    except RecursionError:
        raise ValueError(f"{where}: {expression!r} is nested too deeply to be read.") from None

    if not math.isfinite(constant) or not all(math.isfinite(w) for w in weights.values()):
        raise ValueError(f"{where}: {expression!r} gives a weight that is not finite.")
    if constant != 0.0:
        raise ValueError(
            f"{where}: {expression!r} leaves a constant of {constant:g}. A contrast is a "
            "weighted sum of coefficients and has no constant term."
        )
    return weights


# =============================================================================
# Dictionaries
# =============================================================================


def _weights_of_dictionary(given: dict, design: Design, where: str) -> dict[str, float]:
    """Weights by coefficient name, checked."""
    weights: dict[str, float] = {}
    for name, weight in given.items():
        if name not in design.coef_names:
            raise _not_a_coefficient(name, design, where)
        if isinstance(weight, (bool, np.bool_)) or not isinstance(weight, numbers.Real):
            raise TypeError(
                f"{where}: the weight of '{name}' must be a real number; got "
                f"{type(weight).__name__}."
            )
        if not math.isfinite(weight):
            raise ValueError(f"{where}: the weight of '{name}' is not finite ({weight!r}).")
        weights[name] = float(weight)
    return weights


def _from_dictionary(
    contrasts: dict, design: Design, skipped: dict[str, str] | None = None
) -> pd.DataFrame | None:
    """
    The matrix of a dictionary of contrasts, checked. Issues no warning.

    With `skipped` a dictionary, a contrast that names something that is not
    a coefficient of the design is left out and its message put there under
    its name; None is returned when none is left. Without it such a contrast
    raises.
    """
    if not contrasts:
        raise ValueError("contrasts holds no contrast: the dictionary is empty.")
    _check_names(list(contrasts), design)
    positions = {name: position for position, name in enumerate(design.coef_names)}
    columns = {}
    for name, value in contrasts.items():
        where = f"Contrast '{name}'"
        try:
            if isinstance(value, str):
                weights = _weights_of_expression(value, design, where)
            elif isinstance(value, dict):
                weights = _weights_of_dictionary(value, design, where)
            else:
                raise TypeError(
                    f"{where} must be an expression or a dictionary of weights by coefficient "
                    f"name; got {type(value).__name__}."
                )
        except _NotACoefficient as error:
            if skipped is None:
                raise
            skipped[name] = str(error)
            continue
        column = np.zeros(len(design.coef_names))
        for coefficient, weight in weights.items():
            column[positions[coefficient]] = weight
        _refuse_all_zero(name, column)
        columns[name] = column
    if not columns:
        return None
    return pd.DataFrame(columns, index=list(design.coef_names), dtype=float)


# =============================================================================
# DataFrames
# =============================================================================


def _from_frame(frame: pd.DataFrame, design: Design) -> pd.DataFrame:
    """A DataFrame of contrasts, checked and with its rows in the order of the design."""
    if frame.shape[1] == 0:
        raise ValueError("contrasts holds no contrast: the DataFrame has no columns.")
    _check_names(list(frame.columns), design)

    labels = list(frame.index)
    for label in labels:
        if label not in design.coef_names:
            raise _not_a_coefficient(
                label, design, "The row labels of contrasts must be the coefficient names"
            )
    twice = list(dict.fromkeys(frame.index[frame.index.duplicated()]))
    if twice:
        raise ValueError(f"contrasts has more than one row for {_quoted(twice)}.")
    missing = [name for name in design.coef_names if name not in labels]
    if missing:
        raise ValueError(
            f"contrasts has no row for {_quoted(missing)}. A DataFrame of contrasts has a row "
            "for every coefficient of the model; give the weight zero where a coefficient "
            "takes no part."
        )

    for name in frame.columns:
        kind = frame[name].dtype
        is_real = pd.api.types.is_integer_dtype(kind) or pd.api.types.is_float_dtype(kind)
        if pd.api.types.is_bool_dtype(kind) or not is_real:
            raise TypeError(
                f"Contrast '{name}': the weights must be real numbers; the column holds {kind}."
            )

    result = frame.loc[list(design.coef_names)].astype(float)
    for name in result.columns:
        column = result[name].to_numpy()
        if not np.all(np.isfinite(column)):
            raise ValueError(f"Contrast '{name}': a weight is not finite.")
        _refuse_all_zero(name, column)
    return result.copy()


# =============================================================================
# Checks on names and weights
# =============================================================================


def _check_names(names: list, design: Design) -> None:
    """Contrast names: text, not empty, not a coefficient, not given twice."""
    seen = set()
    for name in names:
        if not isinstance(name, str):
            raise TypeError(f"A contrast name must be text; got {name!r} ({type(name).__name__}).")
        if name.strip() == "":
            raise ValueError(f"A contrast name must not be empty; got {name!r}.")
        if name in design.coef_names:
            raise ValueError(
                f"A contrast may not have the name of a coefficient of the model: '{name}'. "
                "Every coefficient is tested under its own name, and the two could not be "
                "told apart."
            )
        if name in seen:
            raise ValueError(f"Two contrasts have the name '{name}'.")
        seen.add(name)


def _zero_threshold(column: np.ndarray) -> float:
    """Below this, a weight of the contrast, or the sum of its weights, counts as zero."""
    return ZERO_TOLERANCE * max(1.0, float(np.max(np.abs(column))))


def _refuse_all_zero(name: str, column: np.ndarray) -> None:
    threshold = _zero_threshold(column)
    if np.all(np.abs(column) < threshold):
        raise ValueError(
            f"Contrast '{name}': every weight is zero, or smaller than {threshold:.2g} and "
            "counted as zero. If small weights are meant, multiply the contrast by a "
            "constant: the test is the same."
        )


def _warn_about(matrix: pd.DataFrame, design: Design, stacklevel: int) -> None:
    """
    Warn about contrasts that are valid and may not be what was meant.

    stacklevel is as for warnings.warn() called from the function that calls
    this one, plus one.
    """
    for name in matrix.columns:
        column = matrix[name].to_numpy()
        threshold = _zero_threshold(column)
        not_zero = np.flatnonzero(np.abs(column) >= threshold)
        if len(not_zero) == 1:
            coefficient = design.coef_names[not_zero[0]]
            warnings.warn(
                f"Contrast '{name}' has one non-zero weight, on the coefficient "
                f"'{coefficient}', and repeats the test that coefficient already has.",
                ContrastWarning,
                stacklevel=stacklevel,
            )
        total = float(np.sum(column))
        if not design.has_intercept and abs(total) >= threshold:
            warnings.warn(
                f"Contrast '{name}': the weights do not sum to zero (they sum to {total:g}) "
                "in a model without an intercept, where each level of the first categorical "
                "variable has its own coefficient. A comparison of levels has weights that "
                "sum to zero.",
                ContrastWarning,
                stacklevel=stacklevel,
            )


# =============================================================================
# Pairwise comparisons
# =============================================================================


def _pairwise(pairwise, design: Design) -> pd.DataFrame:
    """Every level against every earlier level, for each variable named."""
    if isinstance(pairwise, str):
        variables = [pairwise]
    elif isinstance(pairwise, (list, tuple)) and all(isinstance(v, str) for v in pairwise):
        variables = list(pairwise)
    else:
        raise TypeError(
            "pairwise must be the name of a categorical fixed variable, or a list of such "
            f"names; got {pairwise!r}."
        )
    if not variables:
        raise ValueError("pairwise names no variable: the list is empty.")
    twice = [variable for variable in dict.fromkeys(variables) if variables.count(variable) > 1]
    if twice:
        raise ValueError(f"pairwise names {_quoted(twice)} more than once.")

    available = (
        f"The categorical fixed variables of the model are {_quoted(design.factor_levels)}."
        if design.factor_levels
        else "The model has no categorical fixed variable."
    )
    positions = {name: position for position, name in enumerate(design.coef_names)}
    columns: dict[str, np.ndarray] = {}

    for variable in variables:
        if variable not in design.factor_levels:
            if variable in design.dropped and variable not in design.coef_names:
                reason = f"was removed from the design. {design.dropped[variable]}"
            elif variable in (design.grouping_names or ()):
                reason = (
                    "is the grouping variable of a random effect, and its members have no "
                    f"coefficients to compare. {available}"
                )
            elif variable in design.term_of_column:
                reason = f"is not categorical: it has one coefficient, a slope. {available}"
            else:
                reason = f"is not a variable of the model. {available}"
            raise ValueError(f"pairwise: '{variable}' {reason}")

        levels = design.factor_levels[variable]
        if len(levels) < 2:
            raise ValueError(
                f"pairwise: '{variable}' has fewer than two levels in the design, so there is "
                "nothing to compare."
            )

        def weights_of(level, variable=variable) -> np.ndarray:
            # A level without a column is the reference: its mean is in the
            # intercept, and its weights are all zero.
            column = np.zeros(len(design.coef_names))
            position = positions.get(f"{variable}_{level}")
            if position is not None:
                column[position] = 1.0
            return column

        for later in range(1, len(levels)):
            for earlier in range(later):
                name = f"{levels[later]}_vs_{levels[earlier]}"
                if len(variables) > 1:
                    name = f"{variable}:{name}"
                if name in columns:
                    raise ValueError(
                        f"pairwise generates the name '{name}' more than once. Write these "
                        "contrasts in contrasts, under names of your own."
                    )
                if name in design.coef_names:
                    raise ValueError(
                        f"pairwise generates the name '{name}', which is the name of a "
                        "coefficient of the model. Write these contrasts in contrasts, under "
                        "names of your own."
                    )
                columns[name] = weights_of(levels[later]) - weights_of(levels[earlier])

    return pd.DataFrame(columns, index=list(design.coef_names), dtype=float)

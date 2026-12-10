"""
The design of a model: its matrices, and every check on a formula and metadata.

A formula and the metadata it is used with are turned into a design once, by
build_design(). The design holds the fixed-effects matrix X, the random-effects
indicator matrix Z, and what is needed to read them: the name and the term of
every column, the members of every grouping variable, the sample names, and a
record of anything that was removed.

Every check on a formula or a design is listed in one table, CHECKS, and does
one of three things:

    Stop      The model as written cannot be estimated, or is incoherent.
              A ValueError names the term and the reason.
    Rewrite   A term or a column is removed, and only where the smaller model
              is the same model for everything that is reported. A message
              says what was removed and why. With on_redundant="raise" the
              messages are raised as an error and nothing is fitted.
    Warn      The model can be estimated but is weak. It is fitted as written
              and a message says so.

No check removes a term because one column of it equals one column of another
term. A column of the fixed effects is removed only when it adds nothing to
the columns before it, and a random effect only by a test on the whole
grouping variable.

lme4 stops on some of these designs and fits the others. variancePartition and
dreamlet add checks on the fixed-effect columns only. None of the three
compares a grouping variable with anything; the checks on grouping variables
are dreampy's own.

Public:
- build_design(): formula and metadata to a Design
- Design: the result, which cannot be changed
- DesignWarning: the category of every message issued as a warning
- CHECKS: the table of checks
- build_model_matrices(): the same work, returned as the seven values of 0.1.2
"""

import datetime
import numbers
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import pandas as pd

from .formula import Formula

# A column is redundant when what is left of it, after projection on the
# columns kept before it, is below this fraction of its own length. The value
# is the one lme4 uses for the rank of X (chkRank.drop.cols).
RANK_TOLERANCE = 1e-7

# Columns of different terms whose correlation is within this of 1, in a
# matrix of full rank, are reported as nearly collinear and kept.
NEAR_COLLINEAR_TOLERANCE = 1e-3

_SETTINGS = ("drop", "raise")


class DesignWarning(UserWarning):
    """A term or column was removed from a design, or the design is weak."""


# =============================================================================
# The table of checks
# =============================================================================


@dataclass(frozen=True)
class Check:
    """
    One check on a formula or a design.

    Attributes
    ----------
    name : str
        Short name, used in the code to refer to the check.
    kind : str
        "stop", "rewrite" or "warn". See the module docstring.
    message : str
        The message, with fields in braces filled in when the check acts.
    """

    name: str
    kind: str
    message: str


_CHECK_LIST = (
    # ---- Stage 1: the setting and the column names --------------------------
    Check(
        "unknown_setting",
        "stop",
        "Unknown on_redundant={value}. Use 'drop' to remove a redundant term or column with a "
        "message, or 'raise' to make every such removal an error.",
    ),
    Check(
        "column_names_not_text",
        "stop",
        "The column names of the metadata must be text. These are not: {names}. Rename them, "
        "for example with metadata.columns = metadata.columns.astype(str).",
    ),
    Check(
        "no_samples",
        "stop",
        "The metadata has no rows, so there is nothing to fit formula '{formula}' to.",
    ),
    # ---- Stage 2: the formula. Raised by the parser, dreampy.formula.Formula -
    Check("formula_empty_or_no_tilde", "stop", "Raised by Formula; see dreampy.formula."),
    Check("formula_term_cannot_be_used", "stop", "Raised by Formula; see dreampy.formula."),
    # ---- Stage 3: the variables the formula uses ----------------------------
    Check(
        "column_name_duplicated",
        "stop",
        "Formula '{formula}' cannot be used: {names} appear more than once in the column "
        "names of the metadata, so it is not clear which column is meant. Give every column "
        "the formula uses a name of its own.",
    ),
    Check(
        "missing_values",
        "stop",
        "Missing values in metadata variables used by formula '{formula}': {details}. "
        "Samples are not dropped automatically. Remove these samples from both the "
        "expression data and the metadata, or fill in the values, before fitting.",
    ),
    Check(
        "date_column",
        "stop",
        "Formula '{formula}' cannot be used: {names} hold dates or times. Coded as a factor "
        "a date gives one level per distinct date. Compute the quantity you mean, such as "
        "days since a reference date or a batch label, as a new metadata column and use that.",
    ),
    Check(
        "mixed_types",
        "stop",
        "Formula '{formula}' cannot be used: values of mixed type in {details}. A variable "
        "must be numeric throughout or categorical throughout. Convert the column to one "
        "type before fitting.",
    ),
    Check(
        "unsupported_type",
        "stop",
        "Formula '{formula}' cannot be used: {details}. A variable must be real numbers, "
        "booleans, text or a pandas categorical.",
    ),
    Check(
        "not_finite",
        "stop",
        "Formula '{formula}' cannot be used: values that are not finite in {details}. "
        "A numeric variable must be finite in every sample.",
    ),
    Check(
        "fixed_and_grouping",
        "stop",
        "Formula '{formula}' cannot be fitted: {names} is both a fixed term and a grouping "
        "variable. With its fixed columns in the model, the variance of its random effect "
        "cannot be estimated. Keep one of the two.",
    ),
    # ---- Stage 4: grouping levels --------------------------------------------
    Check(
        "grouping_one_level_per_sample",
        "stop",
        "Formula '{formula}' cannot be fitted to {samples}: {details}. A random-effect "
        "grouping variable must have fewer levels than there are samples. With one level per "
        "sample, the random effect cannot be separated from the residual variation. Remove "
        "the term, or use a grouping variable whose levels repeat across samples.",
    ),
    # ---- Stage 5: the columns as written -------------------------------------
    Check(
        "no_fixed_column",
        "stop",
        "Formula '{formula}' has no fixed-effect column{left}. A model needs at least one: "
        "keep the intercept, or add a fixed term.{reported}",
    ),
    Check(
        "coefficient_names_collide",
        "stop",
        "Formula '{formula}' cannot be fitted: two coefficients would have the same name: "
        "{details}. Rename a column or a level in the metadata.",
    ),
    # ---- Stage 6: rewrites of the fixed columns ------------------------------
    Check("constant_variable", "rewrite", "Dropped '{name}': only {count} unique value(s)"),
    Check("zero_column", "rewrite", "Dropped '{name}': every value is zero"),
    Check(
        "constant_for_its_size",
        "rewrite",
        "Dropped '{name}': constant to within {tolerance:g} of its size, so it cannot be told "
        "apart from {others}",
    ),
    Check(
        "redundant_column",
        "rewrite",
        "Dropped '{name}': redundant, an exact combination of {others}",
    ),
    # ---- Stage 7: warnings on the fixed columns ------------------------------
    Check(
        "nearly_collinear",
        "warn",
        "'{first}' and '{second}' are nearly collinear (correlation {correlation:.5f}). Both "
        "are kept, and their coefficients are poorly determined; consider removing one",
    ),
    # ---- Stage 8: rewrites of the random effects -----------------------------
    Check("grouping_one_level", "rewrite", "Dropped random effect {term}: only {count} level(s)"),
    Check(
        "grouping_identical",
        "rewrite",
        "Dropped random effect {term}: collinear with random effect {other} "
        "(identical grouping structure)",
    ),
    Check(
        "grouping_within_one_fixed_term",
        "rewrite",
        "Dropped random effect {term}: collinear with fixed effect '{fixed}'",
    ),
    Check(
        "grouping_within_fixed_effects",
        "rewrite",
        "Dropped random effect {term}: its groups are fixed by the fixed effects taken "
        "together ({fixed}), so its variance cannot be estimated",
    ),
    Check(
        "no_random_effect_left",
        "rewrite",
        "All random effects were dropped. Model will be fixed-effects only.",
    ),
    # ---- Stage 9: the number of samples --------------------------------------
    Check(
        "too_few_samples",
        "stop",
        "Formula '{formula}' cannot be fitted: the design has {columns} and only {samples}. "
        "The number of samples must be greater than the number of columns, or no residual "
        "variance can be estimated. Columns: {names}.{rest}",
    ),
)

#: Every check on a formula and a design, by name. Nothing outside this table
#: removes a term, removes a column or raises on a design.
CHECKS: Mapping[str, Check] = MappingProxyType({check.name: check for check in _CHECK_LIST})


class _Runner:
    """
    Applies the checks. The only code that raises on a design or records a removal.

    Parameters
    ----------
    formula : str
        The formula as given, for messages.
    on_redundant : str
        "drop" or "raise".
    """

    def __init__(self, formula: str, on_redundant: str):
        self.formula = formula
        self.on_redundant = on_redundant
        self.messages: list[str] = []
        self.rewrites: list[str] = []
        self.dropped: dict[str, str] = {}

    def _text(self, name: str, kind: str, fields: dict) -> str:
        check = CHECKS[name]
        if check.kind != kind:
            raise RuntimeError(f"Check '{name}' is of kind '{check.kind}', not '{kind}'.")
        return check.message.format(formula=self.formula, **fields)

    def stop(self, name: str, /, **fields) -> None:
        """Raise the error of a stop check."""
        raise ValueError(self._text(name, "stop", fields))

    def rewrite(self, name: str, /, subjects: tuple[str, ...] = (), **fields) -> None:
        """Record a removal. Each subject is listed as dropped, under its first message."""
        text = self._text(name, "rewrite", fields)
        self.messages.append(text)
        self.rewrites.append(text)
        for subject in subjects:
            self.dropped.setdefault(subject, text)

    def warn(self, name: str, /, **fields) -> None:
        """Record a message about a weak design. Nothing is removed."""
        self.messages.append(self._text(name, "warn", fields))

    def refuse_rewrites_if_asked(self) -> None:
        """With on_redundant="raise", raise if anything was removed."""
        if self.on_redundant == "raise" and self.rewrites:
            raise ValueError(
                f"Formula '{self.formula}' cannot be fitted as written, and "
                "on_redundant='raise' does not allow it to be changed:\n"
                + "\n".join(f"  - {text}" for text in self.rewrites)
                + "\nRemove these from the formula, or use on_redundant='drop' to have them "
                "removed with a warning."
            )


# =============================================================================
# The design
# =============================================================================


@dataclass(frozen=True, eq=False, repr=False)
class Design:
    """
    A formula applied to metadata. A design cannot be changed after it is built.

    Build one with build_design(). Sequences are tuples, mappings are
    read-only and arrays are read-only. The design holds its own copies and no
    reference to the metadata.

    Attributes
    ----------
    formula : Formula
        The formula after anything redundant has been removed.
    formula_given : Formula
        The formula as it was written.
    X : np.ndarray, shape (n_samples, n_columns)
        The fixed-effects matrix.
    coef_names : tuple of str
        The name of each column of X. The intercept is "(Intercept)", a
        numeric variable has its own name, and a level of a categorical
        variable is "variable_level".
    term_of_column : tuple of (str or None)
        The variable each column of X belongs to. None for the intercept.
    has_intercept : bool
        Whether X has an intercept column.
    Z : np.ndarray, shape (n_samples, sum(block_sizes)), or None
        The random-effects indicator matrix: one block of columns per
        grouping variable, in the order of grouping_names. None for a
        fixed-effects model, as are the next four.
    block_sizes : tuple of int, or None
        The number of members of each grouping variable.
    grouping_names : tuple of str, or None
        The grouping variables, in the order of the formula.
    grouping_levels : mapping of str to np.ndarray, or None
        For each grouping variable, the labels of its members in the order of
        its columns in Z. Labels keep the type they have in the metadata.
    grouping_index : mapping of str to np.ndarray of int, or None
        For each grouping variable, the position of each sample's member in
        grouping_levels.
    sample_names : np.ndarray
        The index of the metadata.
    n_samples : int
        The number of samples.
    messages : tuple of str
        What was removed and why, and any warning about a weak design.
    dropped : mapping of str to str
        The message for each thing removed: a column under its coefficient
        name, a fixed variable under its name once it has no column left, and
        a random effect under its grouping variable.
    is_mixed : bool
        Whether the design has a random effect.
    on_redundant : str
        The setting the design was built with.
    factor_levels : mapping of str to tuple
        For each categorical or text fixed variable with a column in the
        design, its levels in the order of the coding; the variables are in
        the order of the formula. Labels keep the type they have in the
        metadata. Under reference coding the first level is the reference,
        which has no column, so the variable has one more level than columns.
        A level whose column was removed as redundant is not listed. Empty
        when the design has no such variable.
    """

    formula: Formula
    formula_given: Formula
    X: np.ndarray
    coef_names: tuple[str, ...]
    term_of_column: tuple[str | None, ...]
    has_intercept: bool
    Z: np.ndarray | None
    block_sizes: tuple[int, ...] | None
    grouping_names: tuple[str, ...] | None
    grouping_levels: Mapping[str, np.ndarray] | None
    grouping_index: Mapping[str, np.ndarray] | None
    sample_names: np.ndarray
    n_samples: int
    messages: tuple[str, ...]
    dropped: Mapping[str, str]
    is_mixed: bool
    on_redundant: str
    factor_levels: Mapping[str, tuple]

    def __repr__(self) -> str:
        random = "" if not self.is_mixed else f", random effects: {list(self.grouping_names)}"
        return (
            f"Design('{self.formula.to_string()}', {self.n_samples} samples, "
            f"{len(self.coef_names)} fixed-effect columns{random})"
        )


def build_design(formula, metadata: pd.DataFrame, on_redundant: str = "drop") -> Design:
    """
    Build the design of a model from a formula and metadata.

    Every check on the formula and the design is made here, once. A message
    about anything removed, or about a weak design, is stored on the design
    and issued once as a DesignWarning.

    Parameters
    ----------
    formula : str or Formula
        The model, for example "~ diagnosis + age + (1|donor)". A left-hand
        side is ignored.
    metadata : pd.DataFrame
        Sample metadata, one row per sample, with a column for every variable
        of the formula. Rows must be in the order of the samples of the data
        the design will be used with.
    on_redundant : {"drop", "raise"}
        What to do when a term or a column adds nothing to the model.
        "drop", the default, removes it; the smaller model is the same model
        for everything that is reported. "raise" makes every such removal an
        error, so a formula is either fitted exactly as written or not at all.

    Returns
    -------
    Design

    Raises
    ------
    TypeError
        If the metadata is not a DataFrame, or the formula is not text or a
        Formula.
    ValueError
        If the model cannot be estimated as written. The checks of kind
        "stop" in CHECKS are the full list: an unknown variable or
        unsupported term; missing or non-finite values, mixed types or dates
        in a variable used; one variable as a fixed term and a grouping
        variable; a grouping variable with one level per sample; no
        fixed-effect column; two coefficients with one name; no more samples
        than fixed-effect columns. With on_redundant="raise", also when
        anything would be removed.

    Warns
    -----
    DesignWarning
        Once for each entry of Design.messages. Nothing is warned when an
        error is raised; an error that follows a removal reports it.

    Notes
    -----
    Order of the checks: the formula; the variables it uses; the levels of
    the grouping variables; the fixed-effect columns; the random effects; the
    number of samples against the number of columns.

    Coding. A numeric or boolean variable is one column, a slope: an
    integer-coded category must be made categorical or text to be fitted as a
    factor. A categorical or text variable is reference coded, its first
    level absorbed by the intercept. In a formula without an intercept the
    first such variable has a column for every level.

    What is removed. A fixed variable with one unique value, when an
    intercept or an earlier column already carries it. A fixed-effect column
    that is an exact combination of the columns before it, to a tolerance of
    1e-7 of its own length, the value lme4 uses: the later column goes, and a
    factor that loses a column keeps its others. A covariate that varies by
    less than that fraction of its size counts as constant. A random effect
    whose grouping variable has one level, has the same groups as an earlier
    grouping variable, or has groups that the fixed-effect columns already
    separate, so that its variance could not be estimated.

    What is not removed. Columns that are highly correlated but not exactly
    dependent are kept and reported. One level of a grouping variable that
    coincides with one level of another variable removes nothing. A variance
    component estimated from very few levels is weak, and dreampy does not
    warn about it.
    """
    design = _build(formula, metadata, on_redundant)
    for message in design.messages:
        warnings.warn(message, DesignWarning, stacklevel=2)
    return design


def build_model_matrices(
    formula,
    metadata: pd.DataFrame,
    verbose: bool = True,
    on_redundant: str = "drop",
) -> tuple[
    np.ndarray, list[str], np.ndarray | None, list[int] | None, list[str] | None, str, list[str]
]:
    """
    Build all model matrices from a formula and metadata.

    A wrapper around build_design() that returns the seven values this
    function returned in 0.1.2. New code should use build_design().

    Parameters
    ----------
    formula : str or Formula
        Model formula, e.g. "~ diagnosis + (1|donor) + (1|batch)"
    metadata : pd.DataFrame
        Sample metadata with columns for all formula variables.
        Rows = samples.
    verbose : bool
        Issue a DesignWarning for each message (default True). The messages
        are returned either way.
    on_redundant : {"drop", "raise"}
        See build_design().

    Returns
    -------
    X : np.ndarray (n, p)
        Fixed effects design matrix (includes intercept by default)
    coef_names : List[str]
        Column names for X, e.g. ['(Intercept)', 'diagnosis_dcm']
    Z : np.ndarray (n, q_total) or None
        Random effects indicator matrix. None for FE-only formulas.
    block_sizes : List[int] or None
        Number of groups per RE term, e.g. [23, 5]. None for FE-only.
    re_names : List[str] or None
        RE term names, e.g. ['donor', 'batch']. None for FE-only.
    formula_clean : str
        The formula after anything redundant has been removed
    all_warnings : List[str]
        The messages of the design

    Raises
    ------
    ValueError
        As build_design().

    Notes
    -----
    The arrays returned are copies and can be written to. Z and block_sizes
    are constant for a given assay and should be passed to fit_lmm /
    fit_genes_parallel directly. They must NOT be rebuilt per gene.
    """
    design = _build(formula, metadata, on_redundant)
    if verbose:
        for message in design.messages:
            warnings.warn(message, DesignWarning, stacklevel=2)

    X = design.X.copy()
    coef_names = list(design.coef_names)
    formula_clean = design.formula.to_string()
    messages = list(design.messages)
    if not design.is_mixed:
        return X, coef_names, None, None, None, formula_clean, messages
    return (
        X,
        coef_names,
        design.Z.copy(),
        list(design.block_sizes),
        list(design.grouping_names),
        formula_clean,
        messages,
    )


def _design_for_call(
    formula,
    metadata,
    on_redundant: str,
    n_samples: int,
    function: str,
    sample_names=None,
    stacklevel: int = 3,
) -> Design:
    """
    The design for one call of fit_models() or estimate_weights().

    A Design is used as it is, after a check that it fits the data. A formula
    is built into one, and each of its messages is issued once as a
    DesignWarning.

    Parameters
    ----------
    formula : str, Formula or Design
        What the caller was given in the formula position.
    metadata : pd.DataFrame or None
        The metadata to build from. Must be None with a Design.
    on_redundant : str
        See build_design(). Not used with a Design, which keeps the setting
        it was built with.
    n_samples : int
        The number of samples in the data.
    function : str
        The name of the calling function, for messages.
    sample_names : sequence, optional
        The sample names of the data, when the data carry them (AnnData).
        With a Design they are compared with the names the design was built
        from. With array input there is nothing to compare, and only the
        number of samples is checked.
    stacklevel : int
        Where the warnings point: 3 is the caller of the function that
        called this one.

    Raises
    ------
    ValueError
        If metadata is passed with a Design; if the Design was built for
        another number of samples; if the sample names of the data are not
        those of the Design, or are in another order. Whatever build_design()
        raises for a formula.
    """
    if not isinstance(formula, Design):
        design = _build(formula, metadata, on_redundant)
        for message in design.messages:
            warnings.warn(message, DesignWarning, stacklevel=stacklevel)
        return design

    design = formula
    if metadata is not None:
        raise ValueError(
            f"{function}: metadata was passed together with a design. A design already holds "
            "what it needs from the metadata it was built with, so metadata here would be "
            "ignored. Pass a formula with metadata, or a design alone."
        )
    if design.n_samples != n_samples:
        raise ValueError(
            f"{function}: the data have {_count(n_samples, 'sample')} but the design was built "
            f"for {design.n_samples}. Build the design from the metadata of these samples."
        )
    if sample_names is not None:
        names_data = list(sample_names)
        names_design = list(design.sample_names)
        if names_data != names_design:
            if len(set(names_data)) == len(names_data) and set(names_data) == set(names_design):
                raise ValueError(
                    f"{function}: the sample names of the data and of the design are the same "
                    "names in another order. The rows of the design follow the metadata it was "
                    "built from; build the design from the metadata of the data, in its order."
                )
            differing = [
                f"'{a}' against '{b}'" for a, b in zip(names_data, names_design) if a != b
            ][:3]
            raise ValueError(
                f"{function}: the sample names of the data are not those the design was built "
                f"from (the data against the design: {', '.join(differing)}). Build the design "
                "from the metadata of these samples."
            )
    return design


# =============================================================================
# Building a design
# =============================================================================


@dataclass(eq=False)
class _Column:
    """One fixed-effect column as the formula wrote it. Compared by identity."""

    values: np.ndarray
    name: str
    term: str | None  # None for the intercept


def _build(formula, metadata, on_redundant: str) -> Design:
    """build_design() without the warnings."""
    if not isinstance(metadata, pd.DataFrame):
        raise TypeError(f"metadata must be a pandas DataFrame; got {type(metadata).__name__}.")
    if isinstance(formula, Formula):
        formula_text = formula.original
    elif isinstance(formula, str):
        formula_text = formula.strip()
    else:
        raise TypeError(f"formula must be text or a dreampy Formula; got {type(formula).__name__}.")

    run = _Runner(formula_text, on_redundant if isinstance(on_redundant, str) else "drop")

    # ---- Stage 1: the setting and the column names ---------------------------
    if not isinstance(on_redundant, str) or on_redundant not in _SETTINGS:
        run.stop("unknown_setting", value=repr(on_redundant))
    not_text = [column for column in metadata.columns if not isinstance(column, str)]
    if not_text:
        run.stop("column_names_not_text", names=", ".join(repr(column) for column in not_text))
    columns = list(metadata.columns)

    # ---- Stage 2: the formula -------------------------------------------------
    given = Formula(formula_text, columns=columns)
    fixed_variables = list(given.fixed_terms)
    grouping_variables = list(given.grouping_variables)
    n_samples = len(metadata)
    if n_samples == 0:
        run.stop("no_samples")

    # ---- Stage 3: the variables the formula uses ------------------------------
    _check_variables(run, given, metadata, columns)

    # ---- Stage 4: grouping levels ---------------------------------------------
    at_fault = []
    for group in grouping_variables:
        n_levels = int(metadata[group].nunique())
        if n_levels >= n_samples:
            at_fault.append(f"'{group}' has {_count(n_levels, 'level')}")
    if at_fault:
        run.stop(
            "grouping_one_level_per_sample",
            samples=_count(n_samples, "sample"),
            details="; ".join(at_fault),
        )

    # ---- Stage 5: the columns as written --------------------------------------
    written, single_valued = _columns_as_written(given, metadata)
    if not written:
        run.stop("no_fixed_column", left="", reported="")
    names_written = [column.name for column in written]
    _check_coefficient_names(run, written)

    # ---- Stage 6: rewrites of the fixed columns -------------------------------
    for variable, count in single_valued.items():
        run.rewrite("constant_variable", subjects=(variable,), name=variable, count=count)
    kept_columns, basis = _remove_redundant_columns(run, written)
    for variable in fixed_variables:
        own = [column for column in written if column.term == variable]
        if own and not any(column in kept_columns for column in own) and own[0].name in run.dropped:
            # Every column of the variable went; list the variable itself too.
            run.dropped.setdefault(variable, run.dropped[own[0].name])
    if not kept_columns:
        run.refuse_rewrites_if_asked()
        run.stop(
            "no_fixed_column",
            left=" left",
            reported=" Cleaning reported: " + "; ".join(run.rewrites) + ".",
        )

    X = np.column_stack([column.values for column in kept_columns]).astype(np.float64)
    coef_names = tuple(column.name for column in kept_columns)
    term_of_column = tuple(column.term for column in kept_columns)
    kept_fixed = [variable for variable in fixed_variables if variable in term_of_column]

    # ---- Stage 7: warnings on the fixed columns -------------------------------
    _warn_nearly_collinear(run, X, coef_names, term_of_column)

    # ---- Stage 8: rewrites of the random effects ------------------------------
    kept_groups = _keep_random_effects(
        run, given, metadata, grouping_variables, X, term_of_column, kept_fixed, basis
    )
    if grouping_variables and not kept_groups:
        run.rewrite("no_random_effect_left")
    run.refuse_rewrites_if_asked()

    # ---- Stage 9: the number of samples ---------------------------------------
    if n_samples <= len(coef_names):
        _stop_for_too_few_samples(run, n_samples, list(coef_names), names_written)

    # ---- The design -----------------------------------------------------------
    labels = {term.variables[0]: term.label for term in given.terms if term.kind != "intercept"}
    parts = [] if given.has_intercept else ["0"]
    for term in given.terms:
        if (term.kind == "fixed" and term.variables[0] in kept_fixed) or (
            term.kind == "random" and term.group in kept_groups
        ):
            parts.append(labels[term.variables[0]])
    cleaned = Formula("~ " + (" + ".join(parts) if parts else "1"), columns=columns)

    Z, block_sizes, grouping_levels, grouping_index = _random_part(metadata, kept_groups)
    sample_names = np.array(metadata.index.to_numpy(), copy=True)

    return Design(
        formula=cleaned,
        formula_given=given,
        X=_read_only(X),
        coef_names=coef_names,
        term_of_column=term_of_column,
        has_intercept=given.has_intercept,
        Z=Z,
        block_sizes=block_sizes,
        grouping_names=tuple(kept_groups) if kept_groups else None,
        grouping_levels=grouping_levels,
        grouping_index=grouping_index,
        sample_names=_read_only(sample_names),
        n_samples=n_samples,
        messages=tuple(run.messages),
        dropped=MappingProxyType(dict(run.dropped)),
        is_mixed=bool(kept_groups),
        on_redundant=on_redundant,
        factor_levels=_factor_levels(metadata, kept_fixed, names_written, coef_names),
    )


def _factor_levels(
    metadata: pd.DataFrame, kept_fixed: list[str], names_written: list[str], coef_names: tuple
) -> Mapping[str, tuple]:
    """
    The levels of each categorical fixed variable that has a column in the design.

    A level is listed when it has a column, or when it is the reference: the
    first level of a variable that was coded without a column for it. A level
    whose column was removed is not listed.
    """
    levels_of: dict[str, tuple] = {}
    for variable in kept_fixed:
        column = metadata[variable]
        if _is_numeric(column):
            continue
        levels, _ = _levels_and_codes(column)
        in_design = []
        for position, level in enumerate(levels):
            name = f"{variable}_{level}"
            is_reference = position == 0 and name not in names_written
            if is_reference or name in coef_names:
                in_design.append(level)
        levels_of[variable] = tuple(in_design)
    return MappingProxyType(levels_of)


# =============================================================================
# Stage 3: the variables
# =============================================================================


def _is_date_like(value) -> bool:
    return isinstance(
        value,
        (
            datetime.date,
            datetime.time,
            datetime.timedelta,
            np.datetime64,
            np.timedelta64,
            pd.Period,
        ),
    )


def _kind_of_value(value) -> str:
    """The kind of one value, for telling whether a column mixes kinds."""
    if isinstance(value, str):
        return "text"
    if isinstance(value, (bool, np.bool_)):
        return "boolean"
    if isinstance(value, numbers.Number):
        return "number"
    if _is_date_like(value):
        return "date"
    return type(value).__name__


def _is_numeric(column: pd.Series) -> bool:
    """True if the variable enters the design as one numeric column."""
    return pd.api.types.is_numeric_dtype(column.dtype) and not isinstance(
        column.dtype, pd.CategoricalDtype
    )


def _check_variables(run: _Runner, given: Formula, metadata: pd.DataFrame, columns: list) -> None:
    """
    Stop on a variable of the formula that cannot be used as it is.

    In order: a column name that is not unique; missing values; dates; values
    of mixed type; an unsupported type; values that are not finite; one
    variable as a fixed term and a grouping variable. Each check reports every
    variable at fault.
    """
    variables = list(given.variables)

    duplicated = [variable for variable in variables if columns.count(variable) > 1]
    if duplicated:
        run.stop("column_name_duplicated", names=_quoted(duplicated))

    n_samples = len(metadata)
    missing = []
    for variable in variables:
        n_missing = int(metadata[variable].isna().sum())
        if n_missing > 0:
            missing.append(f"'{variable}' ({n_missing} of {n_samples} samples)")
    if missing:
        run.stop("missing_values", details=", ".join(missing))

    dates, mixed, unsupported, not_finite = [], [], [], []
    for variable in variables:
        column = metadata[variable]
        dtype = column.dtype
        if (
            pd.api.types.is_datetime64_any_dtype(dtype)
            or pd.api.types.is_timedelta64_dtype(dtype)
            or isinstance(dtype, pd.PeriodDtype)
        ):
            dates.append(variable)
            continue
        if pd.api.types.is_complex_dtype(dtype):
            unsupported.append(f"'{variable}' holds complex numbers")
            continue
        if _is_numeric(column):
            values = column.to_numpy(dtype=float)
            n_bad = int((~np.isfinite(values)).sum())
            if n_bad:
                not_finite.append(f"'{variable}' ({n_bad} of {n_samples} samples)")
            continue

        # Categorical or text: every value must be of one kind.
        if isinstance(dtype, pd.CategoricalDtype):
            values = list(column.cat.remove_unused_categories().cat.categories)
        else:
            values = list(column.to_numpy(dtype=object))
        kinds = sorted({_kind_of_value(value) for value in values})
        if kinds == ["date"]:
            dates.append(variable)
        elif len(kinds) > 1:
            mixed.append(f"'{variable}' ({', '.join(kinds)})")
        elif kinds and kinds[0] not in ("text", "number", "boolean"):
            unsupported.append(f"'{variable}' holds values of type {kinds[0]}")

    if dates:
        run.stop("date_column", names=_quoted(dates))
    if mixed:
        run.stop("mixed_types", details=", ".join(mixed))
    if unsupported:
        run.stop("unsupported_type", details="; ".join(unsupported))
    if not_finite:
        run.stop("not_finite", details=", ".join(not_finite))

    both = [variable for variable in given.fixed_terms if variable in given.grouping_variables]
    if both:
        run.stop("fixed_and_grouping", names=_quoted(both))


# =============================================================================
# Stage 5: the columns as written
# =============================================================================


def _levels_and_codes(column: pd.Series) -> tuple[list, np.ndarray]:
    """
    The levels of a categorical or text variable, and each sample's level.

    Levels of a pandas Categorical keep their order, without those that have
    no sample. Other values are sorted. The first level is the reference.
    """
    if isinstance(column.dtype, pd.CategoricalDtype):
        categorical = column.cat.remove_unused_categories().array
    else:
        categorical = pd.Categorical(column.to_numpy(dtype=object))
    return list(categorical.categories), np.asarray(categorical.codes)


def _columns_as_written(
    given: Formula, metadata: pd.DataFrame
) -> tuple[list[_Column], dict[str, int]]:
    """
    Code the fixed part of a formula, before anything is removed.

    Returns
    -------
    written : list of _Column
        The intercept if there is one, then the columns of each fixed
        variable in the order of the formula. A numeric or boolean variable
        is one column. A categorical or text variable is reference coded,
        except that without an intercept the first such variable has a column
        for every level.
    single_valued : dict of str to int
        The fixed variables with one unique value that an intercept or the
        reference coding already carries, with that count. They have no
        column in `written` and are removed with a message. A single-valued
        variable in a formula without an intercept is not among them when it
        is numeric, or is the factor that carries every level: its column is
        an intercept under another name, and stays.
    """
    n_samples = len(metadata)
    written: list[_Column] = []
    single_valued: dict[str, int] = {}

    if given.has_intercept:
        written.append(_Column(np.ones(n_samples), "(Intercept)", None))

    # Without an intercept, exactly one factor carries a column for every level.
    full_coding_pending = not given.has_intercept

    for variable in given.fixed_terms:
        column = metadata[variable]
        n_unique = int(column.nunique())

        if _is_numeric(column):
            if n_unique < 2 and given.has_intercept:
                single_valued[variable] = n_unique
                continue
            written.append(_Column(column.to_numpy(dtype=float), variable, variable))
            continue

        levels, codes = _levels_and_codes(column)
        full_coding = full_coding_pending
        full_coding_pending = False
        if n_unique < 2 and not full_coding:
            single_valued[variable] = n_unique
            continue
        for position, level in enumerate(levels):
            if position == 0 and not full_coding:
                continue
            indicator = (codes == position).astype(float)
            written.append(_Column(indicator, f"{variable}_{level}", variable))

    return written, single_valued


def _check_coefficient_names(run: _Runner, written: list[_Column]) -> None:
    """Stop if two columns as written would have the same coefficient name."""
    sources: dict[str, list[str]] = {}
    for column in written:
        source = "the intercept" if column.term is None else f"'{column.term}'"
        sources.setdefault(column.name, []).append(source)
    collisions = [
        f"'{name}' (from {' and '.join(dict.fromkeys(origins))})"
        if len(set(origins)) > 1
        else f"'{name}' (twice from {origins[0]})"
        for name, origins in sources.items()
        if len(origins) > 1
    ]
    if collisions:
        run.stop("coefficient_names_collide", details="; ".join(collisions))


# =============================================================================
# Stage 6: the rank of the fixed columns
# =============================================================================


def _unit(values: np.ndarray) -> np.ndarray | None:
    """The column scaled to unit length, or None if every value is zero."""
    largest = float(np.max(np.abs(values))) if values.size else 0.0
    if largest == 0.0:
        return None
    scaled = values / largest
    return scaled / np.linalg.norm(scaled)


def _leftover(basis: np.ndarray, unit_column: np.ndarray) -> np.ndarray:
    """
    What is left of a unit column after projection on an orthonormal basis.

    The projection is made twice, so that the result is accurate when almost
    nothing is left.
    """
    if basis.shape[1] == 0:
        return unit_column
    left = unit_column - basis @ (basis.T @ unit_column)
    return left - basis @ (basis.T @ left)


def _remove_redundant_columns(
    run: _Runner, written: list[_Column]
) -> tuple[list[_Column], np.ndarray]:
    """
    Remove each column that adds nothing to the columns kept before it.

    Columns are scaled to unit length, so the scale of a covariate cannot make
    another column look redundant, and are taken in the order of the formula,
    so the later column is the one removed. A column is redundant when what
    is left of it after projection on the columns already kept is shorter than
    RANK_TOLERANCE.

    Returns
    -------
    kept : list of _Column
        The columns that stay, in order.
    basis : np.ndarray, shape (n_samples, len(kept))
        An orthonormal basis of the columns kept.
    """
    n_samples = len(written[0].values)
    basis = np.empty((n_samples, 0))
    kept: list[_Column] = []
    kept_units: list[np.ndarray] = []

    for column in written:
        unit_column = _unit(column.values)
        if unit_column is None:
            run.rewrite("zero_column", subjects=(column.name,), name=column.name)
            continue

        left = _leftover(basis, unit_column)
        length = float(np.linalg.norm(left))
        if length >= RANK_TOLERANCE:
            basis = np.column_stack([basis, left / length])
            kept.append(column)
            kept_units.append(unit_column)
            continue

        # Redundant. Name the earlier columns it is a combination of.
        weights = np.linalg.lstsq(np.column_stack(kept_units), unit_column, rcond=None)[0]
        involved = [
            earlier
            for earlier, weight in zip(kept, weights)
            if abs(weight) > 1e-6 * float(np.max(np.abs(weights)))
        ]
        others = _quoted([earlier.name for earlier in involved])
        spread = float(np.ptp(column.values))
        is_constant = len(involved) == 1 and float(np.ptp(involved[0].values)) == 0.0
        if is_constant and spread > 0.0:
            run.rewrite(
                "constant_for_its_size",
                subjects=(column.name,),
                name=column.name,
                tolerance=RANK_TOLERANCE,
                others=others,
            )
        else:
            run.rewrite(
                "redundant_column", subjects=(column.name,), name=column.name, others=others
            )

    return kept, basis


# =============================================================================
# Stage 7: nearly collinear columns
# =============================================================================


def _warn_nearly_collinear(
    run: _Runner, X: np.ndarray, coef_names: tuple, term_of_column: tuple
) -> None:
    """Report columns of different terms whose correlation is within 1e-3 of 1."""
    centred = X - X.mean(axis=0)
    lengths = np.linalg.norm(centred, axis=0)
    varying = [
        index
        for index in range(X.shape[1])
        if term_of_column[index] is not None and lengths[index] > 0.0
    ]
    for position, first in enumerate(varying):
        for second in varying[position + 1 :]:
            if term_of_column[first] == term_of_column[second]:
                continue
            correlation = float(
                centred[:, first] @ centred[:, second] / (lengths[first] * lengths[second])
            )
            if abs(correlation) > 1.0 - NEAR_COLLINEAR_TOLERANCE:
                run.warn(
                    "nearly_collinear",
                    first=coef_names[first],
                    second=coef_names[second],
                    correlation=correlation,
                )


# =============================================================================
# Stage 8: the random effects
# =============================================================================


def _members(metadata: pd.DataFrame, group: str) -> tuple[np.ndarray, np.ndarray]:
    """
    The members of a grouping variable and each sample's member.

    Returns
    -------
    levels : np.ndarray
        The distinct labels, sorted, in the type they have in the metadata.
    index : np.ndarray of int, shape (n_samples,)
        The position in `levels` of each sample's label.
    """
    values = metadata[group].to_numpy()
    if values.dtype.kind not in "biufUS":
        values = values.astype(object)
    levels, index = np.unique(values, return_inverse=True)
    return levels, np.asarray(index, dtype=np.intp).reshape(-1)


def _within(basis: np.ndarray, indicators: np.ndarray) -> bool:
    """True if every indicator column lies within the space of the basis."""
    for position in range(indicators.shape[1]):
        unit_column = _unit(indicators[:, position])
        if unit_column is None:
            continue
        if float(np.linalg.norm(_leftover(basis, unit_column))) >= RANK_TOLERANCE:
            return False
    return True


def _orthonormal(columns: list[np.ndarray], n_samples: int) -> np.ndarray:
    """An orthonormal basis of some columns, by the rule of _remove_redundant_columns."""
    basis = np.empty((n_samples, 0))
    for values in columns:
        unit_column = _unit(values)
        if unit_column is None:
            continue
        left = _leftover(basis, unit_column)
        length = float(np.linalg.norm(left))
        if length >= RANK_TOLERANCE:
            basis = np.column_stack([basis, left / length])
    return basis


def _keep_random_effects(
    run: _Runner,
    given: Formula,
    metadata: pd.DataFrame,
    grouping_variables: list[str],
    X: np.ndarray,
    term_of_column: tuple,
    kept_fixed: list[str],
    basis: np.ndarray,
) -> list[str]:
    """
    Decide which random effects stay. Each test is on the whole grouping variable.

    A random effect is removed when its grouping variable has one level; has
    the same groups as a grouping variable already kept; or has indicator
    columns that all lie within the space of the fixed-effect columns, in
    which case the fixed effects already separate its groups and its variance
    cannot be estimated. No column of one variable is compared with a column
    of another.

    Returns
    -------
    list of str
        The grouping variables kept, in the order of the formula.
    """
    n_samples = X.shape[0]
    label_of = {term.group: term.label for term in given.terms if term.kind == "random"}
    kept: list[str] = []
    index_of: dict[str, np.ndarray] = {}

    for group in grouping_variables:
        term = label_of[group]
        levels, index = _members(metadata, group)

        if len(levels) < 2:
            run.rewrite("grouping_one_level", subjects=(group,), term=term, count=len(levels))
            continue

        same = None
        for earlier in kept:
            pairs = set(zip(index_of[earlier].tolist(), index.tolist()))
            if len(pairs) == len(levels) == int(index_of[earlier].max()) + 1:
                same = earlier
                break
        if same is not None:
            run.rewrite("grouping_identical", subjects=(group,), term=term, other=label_of[same])
            continue

        indicators = np.zeros((n_samples, len(levels)))
        indicators[np.arange(n_samples), index] = 1.0
        if _within(basis, indicators):
            # Name the fixed term that absorbs it, if one does so alone.
            alone = None
            for variable in kept_fixed:
                own = [
                    X[:, position]
                    for position, owner in enumerate(term_of_column)
                    if owner is None or owner == variable
                ]
                if _within(_orthonormal(own, n_samples), indicators):
                    alone = variable
                    break
            if alone is not None:
                run.rewrite(
                    "grouping_within_one_fixed_term", subjects=(group,), term=term, fixed=alone
                )
            else:
                run.rewrite(
                    "grouping_within_fixed_effects",
                    subjects=(group,),
                    term=term,
                    fixed=_quoted(kept_fixed),
                )
            continue

        kept.append(group)
        index_of[group] = index

    return kept


def _random_part(metadata: pd.DataFrame, groups: list[str]):
    """
    Z, the block sizes, and the members of each grouping variable kept.

    Returns four Nones for a design without a random effect.
    """
    if not groups:
        return None, None, None, None

    n_samples = len(metadata)
    blocks = []
    levels_of: dict[str, np.ndarray] = {}
    index_of: dict[str, np.ndarray] = {}
    for group in groups:
        levels, index = _members(metadata, group)
        block = np.zeros((n_samples, len(levels)))
        block[np.arange(n_samples), index] = 1.0
        blocks.append(block)
        levels_of[group] = _read_only(levels.copy())
        index_of[group] = _read_only(index.copy())

    return (
        _read_only(np.hstack(blocks)),
        tuple(len(levels_of[group]) for group in groups),
        MappingProxyType(levels_of),
        MappingProxyType(index_of),
    )


# =============================================================================
# Stage 9: the number of samples
# =============================================================================


def _stop_for_too_few_samples(
    run: _Runner, n_samples: int, coef_names: list[str], names_written: list[str]
) -> None:
    """
    Stop because the samples do not outnumber the fixed-effect columns.

    With n samples and p columns the residual degrees of freedom are n - p.
    At n <= p the model reproduces every feature exactly and no residual
    variance can be estimated. The message gives both counts and the columns;
    if anything was removed or reported, also the columns as written and what
    was reported. With too few samples, columns are removed until the two
    counts are equal, and which ones go depends only on their order.
    """
    rest = ""
    dropped_something = names_written != coef_names
    if dropped_something:
        rest += (
            f" The design had {_count(len(names_written), 'column')} before cleaning: "
            f"{_quoted(names_written)}."
        )
    if run.messages:
        rest += " Cleaning reported: " + "; ".join(run.messages) + "."
    if dropped_something:
        rest += (
            " With this few samples, which columns cleaning drops is arbitrary; the list is "
            "not a recommendation."
        )
    rest += " Remove terms from the formula, or add samples."
    run.stop(
        "too_few_samples",
        columns=_count(len(coef_names), "fixed-effect column"),
        samples=_count(n_samples, "sample"),
        names=_quoted(coef_names),
        rest=rest,
    )


# =============================================================================
# Small helpers
# =============================================================================


def _count(number: int, noun: str) -> str:
    """'1 sample', '3 samples'."""
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


def _quoted(names) -> str:
    """\"'a', 'b', 'c'\"."""
    return ", ".join(f"'{name}'" for name in names)


def _read_only(array: np.ndarray) -> np.ndarray:
    """The array, marked read-only."""
    array.flags.writeable = False
    return array


# =============================================================================
# Exports
# =============================================================================

__all__ = [
    "CHECKS",
    "NEAR_COLLINEAR_TOLERANCE",
    "RANK_TOLERANCE",
    "Check",
    "Design",
    "DesignWarning",
    "build_design",
    "build_model_matrices",
]

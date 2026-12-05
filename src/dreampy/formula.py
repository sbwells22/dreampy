"""
Formula parsing for dreampy.

This module is the one place where a model formula is read. It provides:

- Term: one term of a formula
- Formula: a parsed formula
- validate_formula(): check a formula against metadata, as fitting would

Supported syntax: ``~ x1 + x2 + (1|group)``.

- Fixed terms are names of metadata columns.
- A random term is a random intercept, ``(1|group)``.
- ``0``, ``-1`` and a trailing ``- 1`` remove the intercept. ``1`` asks for it,
  which is also the default. Where a formula does both, removal wins.
- A name in backticks is taken whole, so a column whose name holds ``+``,
  ``:``, parentheses or the like can be used: ``~ `a+b` + (1|`donor id`)``.

Interactions, transformations, random slopes and nested grouping are not
supported and raise an error.

A formula is parsed in two stages. Splitting cuts the text after the tilde at
every ``+`` outside parentheses and backticks, and needs no metadata.
Resolving gives each piece a meaning, and depends on the column names: the
piece ``cell-type`` is a column if there is one of that name, and otherwise a
request to remove a term. Checks that need the values of the metadata (missing
values, constant or redundant terms, and so on) are in ``design.py``.
"""

import difflib
import re
from collections.abc import Iterable
from dataclasses import dataclass

# A piece that ends in "- 1", for example "disease - 1" or "-1".
_TRAILING_MINUS_ONE = re.compile(r"(.*?)\s*-\s*1", re.DOTALL)

# A name that can be written without backticks: a letter, an underscore or a
# dot, followed by letters, digits, underscores and dots.
_BARE_NAME = re.compile(r"(?:[^\W\d]|\.)[\w.]*")

# Unquoted, these always control the intercept and are never read as columns.
_INTERCEPT_CONTROLS = frozenset({"0", "1", "-1"})

# Characters that cannot be part of an unquoted name when no column names are
# given to match against. A hyphen is not among them: see Formula.
_OPERATOR_CHARACTERS = frozenset(":*|()/^%`~")

_EXAMPLE = "'~ treatment + (1|donor)'"


class _SyntaxProblem(ValueError):
    """A fault in the structure of a formula, found while splitting it."""


@dataclass(frozen=True)
class Term:
    """
    One term of a formula. A term cannot be changed after it is built.

    Attributes
    ----------
    kind : str
        "intercept" for the intercept control, "fixed" for a fixed effect,
        "random" for a random effect.
    variables : tuple of str
        The metadata columns the term uses. Empty for the intercept control;
        the column for a fixed term; the grouping variable for a random
        intercept. A tuple, so that an interaction can be represented later.
    label : str
        The term in normal form: "0" or "1"; the column name, in backticks if
        it needs them; "(1|group)".
    source : str
        The text of the term as it was written.
    expression : tuple of Term, or None
        For a random term, what varies by group: for "(1|group)", the
        intercept alone. None for other kinds.
    group : str, or None
        For a random term, the grouping variable. None for other kinds.
    """

    kind: str
    variables: tuple[str, ...]
    label: str
    source: str
    expression: tuple["Term", ...] | None = None
    group: str | None = None


class Formula:
    """
    A parsed model formula. A formula cannot be changed after it is built.

    Parameters
    ----------
    formula : str
        The formula, for example "~ treatment + age + (1|donor)". A left-hand
        side is recorded and otherwise ignored.
    columns : iterable of str, optional
        The column names of the metadata. If given, every variable must be
        one of them, and a piece that matches a column name exactly is that
        column, whatever characters it holds (other than a top-level "+",
        which always separates terms). If not given, nothing is looked up: a
        piece that holds no operator other than "-" is taken as a name, and
        only a trailing "- 1" is read as an operator.

    Attributes
    ----------
    original : str
        The formula as given, without surrounding whitespace.
    response : str or None
        The text left of the tilde, if any.
    terms : tuple of Term
        The intercept control first, then the fixed and random terms in the
        order they were written. A term written twice appears once.
    has_intercept : bool
        False if the formula removes the intercept.
    resolved : bool
        True if column names were given, so every variable is known to be a
        column.

    Raises
    ------
    TypeError
        If the formula is not text.
    ValueError
        If the formula is empty, has no tilde or more than one, has
        parentheses that do not balance or a backtick that is not closed, or
        holds a term that cannot be used. All the terms that cannot be used
        are reported together.

    Notes
    -----
    Normal form, given by to_string(): "0" leads when the intercept is
    removed; "1" is written only when nothing else is; a random intercept is
    "(1|group)"; a name is in backticks only if it needs them. Two formulas
    with the same normal form are equal.

    Unquoted "0", "1" and "-1" always control the intercept. A column with
    such a name is written in backticks.

    A column whose name holds a backtick cannot be quoted. It can be used
    unquoted if the name matches exactly and holds no "+".

    Examples
    --------
    >>> f = Formula("~ treatment + age + (1|donor)")
    >>> f.fixed_terms
    ('treatment', 'age')
    >>> f.random_terms
    (('1', 'donor'),)
    >>> f.has_random_effects()
    True
    >>> Formula("~ age - 1").to_string()
    '~ 0 + age'
    """

    __slots__ = ("_normal_form", "has_intercept", "original", "resolved", "response", "terms")

    def __init__(self, formula: str, columns: Iterable[str] | None = None):
        if not isinstance(formula, str):
            raise TypeError(
                f"A formula must be text, for example {_EXAMPLE}; got {type(formula).__name__}."
            )
        original = formula.strip()
        column_list = None if columns is None else list(columns)

        response, terms, has_intercept = _parse(original, column_list)

        set_field = object.__setattr__
        set_field(self, "original", original)
        set_field(self, "response", response)
        set_field(self, "terms", terms)
        set_field(self, "has_intercept", has_intercept)
        set_field(self, "resolved", column_list is not None)
        set_field(self, "_normal_form", _normal_form(terms, has_intercept))

    def __setattr__(self, name, value):
        raise AttributeError("A Formula cannot be changed after it is built.")

    def __delattr__(self, name):
        raise AttributeError("A Formula cannot be changed after it is built.")

    @property
    def fixed_terms(self) -> tuple[str, ...]:
        """The variables of the fixed terms, in order. No intercept control."""
        return tuple(term.variables[0] for term in self.terms if term.kind == "fixed")

    @property
    def random_terms(self) -> tuple[tuple[str, str], ...]:
        """The random terms as (expression, grouping variable) pairs, e.g. ("1", "donor")."""
        return tuple(
            (" + ".join(part.label for part in term.expression), term.group)
            for term in self.terms
            if term.kind == "random"
        )

    @property
    def grouping_variables(self) -> tuple[str, ...]:
        """The grouping variables of the random terms, in order."""
        return tuple(term.group for term in self.terms if term.kind == "random")

    @property
    def variables(self) -> tuple[str, ...]:
        """Every metadata column the formula uses, once, in order of first use."""
        seen: dict[str, None] = {}
        for term in self.terms:
            for variable in term.variables:
                seen.setdefault(variable, None)
        return tuple(seen)

    def has_random_effects(self) -> bool:
        """True if the formula has at least one random term."""
        return any(term.kind == "random" for term in self.terms)

    def to_string(self) -> str:
        """The formula in normal form."""
        return self._normal_form

    def __str__(self) -> str:
        return self._normal_form

    def __repr__(self) -> str:
        return f"Formula('{self._normal_form}')"

    def __eq__(self, other):
        if not isinstance(other, Formula):
            return NotImplemented
        return self._normal_form == other._normal_form

    def __hash__(self):
        return hash(self._normal_form)


def validate_formula(formula, metadata, on_redundant: str = "drop") -> Formula:
    """
    Check a formula against metadata exactly as fitting would.

    Runs the checks that fit_models() and estimate_weights() run before they
    fit anything, and raises what they would raise.

    Parameters
    ----------
    formula : str or Formula
        The formula.
    metadata : pd.DataFrame
        Sample metadata, one row per sample.
    on_redundant : {"drop", "raise"}
        What to do where a term or a column would be removed as redundant:
        "drop" removes it and warns, as fitting does by default; "raise"
        makes it an error.

    Returns
    -------
    Formula
        The formula as written, parsed against the columns of the metadata.
        The formula after any redundant term has been removed is on the
        design that build_design() returns.

    Raises
    ------
    ValueError
        Whatever build_design() raises for this formula and metadata.
    """
    # Imported here because design.py imports this module.
    from .design import build_design

    text = formula.original if isinstance(formula, Formula) else formula
    build_design(text, metadata, on_redundant=on_redundant)
    return Formula(text, columns=metadata.columns)


# =============================================================================
# Private helpers
# =============================================================================


def _parse(original: str, columns: list | None) -> tuple[str | None, tuple[Term, ...], bool]:
    """
    Parse a formula.

    Parameters
    ----------
    original : str
        The formula, without surrounding whitespace.
    columns : list or None
        Column names of the metadata, or None to look nothing up.

    Returns
    -------
    response : str or None
        The text left of the tilde, if any.
    terms : tuple of Term
        The intercept control, then the fixed and random terms in order.
    has_intercept : bool
        False if the formula removes the intercept.
    """
    if not original:
        raise ValueError(
            f"The formula is empty. Write the model after a tilde, for example {_EXAMPLE}."
        )

    try:
        sides = _split_top_level(original, "~")
    except _SyntaxProblem as problem:
        raise ValueError(f"Formula '{original}' cannot be used: {problem}") from None

    if len(sides) == 1:
        raise ValueError(
            f"Formula '{original}' has no '~'. Write the model after a tilde, "
            f"for example '~ {original}'."
        )
    if len(sides) > 2:
        raise ValueError(
            f"Formula '{original}' has more than one '~'. A formula has one tilde, "
            "with the model to its right."
        )

    response = sides[0].strip() or None
    body = sides[1].strip()
    if not body:
        raise ValueError(
            f"Formula '{original}' is empty: nothing follows the '~'. "
            "Use '~ 1' for a model with an intercept only."
        )

    column_set = None if columns is None else set(columns)

    def is_column(text: str) -> bool:
        # An unquoted intercept control is never a column.
        return column_set is not None and text in column_set and text not in _INTERCEPT_CONTROLS

    remove_intercept = False
    found: list[Term] = []
    fixed_seen: set[str] = set()
    groups_seen: set[str] = set()
    problems: list[str] = []

    def add_fixed(name: str, source: str) -> None:
        if name not in fixed_seen:
            fixed_seen.add(name)
            found.append(Term(kind="fixed", variables=(name,), label=_label(name), source=source))

    # The text as a whole balanced, but one side of the tilde need not: in
    # "a( ~ b)" each side has a parenthesis the other side closes.
    try:
        pieces = _split_top_level(body, "+")
    except _SyntaxProblem as problem:
        raise ValueError(f"Formula '{original}' cannot be used: {problem}") from None
    if not any(piece.strip() for piece in pieces):
        raise ValueError(
            f"Formula '{original}' is empty: no term follows the '~'. "
            "Use '~ 1' for a model with an intercept only."
        )

    for raw_piece in pieces:
        piece = raw_piece.strip()
        if not piece:
            continue

        # 1. A name in backticks is taken whole.
        quoted = _whole_quoted_name(piece)
        if quoted is not None:
            if not quoted:
                problems.append(f"'{piece}': a quoted name is empty.")
            elif column_set is not None and quoted not in column_set:
                problems.append(_not_a_column(quoted, columns))
            else:
                add_fixed(quoted, piece)
            continue

        # 2. A trailing "- 1" removes the intercept, unless what we have is
        #    itself a column name. "-1" alone ends here as an empty term.
        term = piece
        while not is_column(term):
            match = _TRAILING_MINUS_ONE.fullmatch(term)
            if match is None:
                break
            remove_intercept = True
            term = match.group(1).strip()

        # 3. The intercept controls.
        if not term or term == "1":
            continue
        if term == "0":
            remove_intercept = True
            continue

        # 4. A column, matched exactly.
        if is_column(term):
            add_fixed(term, piece)
            continue

        # 5. A random term, "(expression | group)".
        random_parts = _random_term_parts(term)
        if random_parts is not None:
            expression, group_text = random_parts
            if expression != "1":
                shown = group_text or "group"
                problems.append(
                    f"'{term}': only random intercepts are supported, written '(1|{shown})'. "
                    "Random slopes are not implemented."
                )
                continue
            group, problem = _resolve_group(group_text, columns, column_set)
            if problem is not None:
                problems.append(f"'{term}': the grouping variable cannot be used. {problem}")
            elif group not in groups_seen:
                groups_seen.add(group)
                found.append(
                    Term(
                        kind="random",
                        variables=(group,),
                        label=f"(1|{_label(group)})",
                        source=piece,
                        expression=(Term(kind="intercept", variables=(), label="1", source="1"),),
                        group=group,
                    )
                )
            continue

        # 6. Without column names, anything free of operators is a name.
        if column_set is None and not (_OPERATOR_CHARACTERS & set(term)):
            add_fixed(term, piece)
            continue

        # 7. Otherwise the term cannot be used.
        problems.append(_describe_unusable_term(term, columns))

    if problems:
        message = f"Formula '{original}' cannot be used:\n" + "\n".join(
            f"  - {problem}" for problem in problems
        )
        if columns is not None:
            message += f"\nAvailable metadata columns: {columns}"
        raise ValueError(message)

    control = "0" if remove_intercept else "1"
    intercept = Term(kind="intercept", variables=(), label=control, source=control)
    return response, (intercept, *found), not remove_intercept


def _normal_form(terms: tuple[Term, ...], has_intercept: bool) -> str:
    """The formula text in normal form. See the Notes of Formula."""
    parts = [] if has_intercept else ["0"]
    parts.extend(term.label for term in terms if term.kind != "intercept")
    if not parts:
        return "~ 1"
    return "~ " + " + ".join(parts)


def _label(name: str) -> str:
    """A column name as it is written in normal form: bare if it can be, else in backticks."""
    if _BARE_NAME.fullmatch(name) or "`" in name:
        # A name that holds a backtick cannot be quoted; it is left as it is.
        return name
    return f"`{name}`"


def _split_top_level(text: str, separator: str) -> list[str]:
    """
    Split text at a separator character that is outside parentheses and backticks.

    "a + `b+c` + (1|d)" split at "+" gives ["a ", " `b+c` ", " (1|d)"].

    Raises
    ------
    _SyntaxProblem
        If the parentheses do not balance or a backtick is not closed.
    """
    pieces: list[str] = []
    current: list[str] = []
    depth = 0
    in_backticks = False

    for char in text:
        if char == "`":
            in_backticks = not in_backticks
        elif not in_backticks:
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth < 0:
                    raise _SyntaxProblem(
                        "its parentheses do not balance: a ')' has no '(' before it."
                    )
            elif char == separator and depth == 0:
                pieces.append("".join(current))
                current = []
                continue
        current.append(char)

    if in_backticks:
        raise _SyntaxProblem("a backtick is opened and not closed.")
    if depth != 0:
        raise _SyntaxProblem("its parentheses do not balance: a '(' is not closed.")

    pieces.append("".join(current))
    return pieces


def _whole_quoted_name(text: str) -> str | None:
    """The name inside the backticks if the text is one quoted name and nothing else, else None."""
    if len(text) >= 2 and text[0] == "`" and text[-1] == "`" and "`" not in text[1:-1]:
        return text[1:-1]
    return None


def _random_term_parts(term: str) -> tuple[str, str] | None:
    """
    Split "(expression | group)" into its two sides.

    Returns None if the term is not one pair of parentheses around text with
    a "|" in it. Everything after the first "|" is the group, so "(1||g)" and
    "(1|a|b)" come back with a group that the caller will refuse.
    """
    if len(term) < 2 or term[0] != "(" or term[-1] != ")":
        return None

    # The opening parenthesis must be the one the last character closes:
    # "(a) + (b)" never reaches here, but "(a)(b)" could.
    depth = 0
    in_backticks = False
    for position, char in enumerate(term):
        if char == "`":
            in_backticks = not in_backticks
        elif not in_backticks:
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0 and position != len(term) - 1:
                    return None

    try:
        sides = _split_top_level(term[1:-1], "|")
    except _SyntaxProblem:
        return None
    if len(sides) < 2:
        return None
    return sides[0].strip(), "|".join(sides[1:]).strip()


def _resolve_group(
    group_text: str, columns: list | None, column_set: set | None
) -> tuple[str | None, str | None]:
    """
    Turn the text right of the "|" into a grouping variable.

    Returns
    -------
    group : str or None
        The grouping variable, or None if the text cannot be used.
    problem : str or None
        Why it cannot be used, or None.
    """
    if not group_text:
        return None, "Nothing follows the '|'."

    quoted = _whole_quoted_name(group_text)
    if quoted is not None:
        if not quoted:
            return None, "A quoted name is empty."
        if column_set is not None and quoted not in column_set:
            return None, _not_a_column(quoted, columns)
        return quoted, None

    if column_set is not None:
        if group_text in column_set:
            return group_text, None
        return None, _describe_unusable_group(group_text, columns)

    if _OPERATOR_CHARACTERS & set(group_text) or "+" in group_text:
        return None, _describe_unusable_group(group_text, columns)
    return group_text, None


def _describe_unusable_group(group_text: str, columns: list | None) -> str:
    """Explain why the text right of the "|" is not a usable grouping variable."""
    if "|" in group_text:
        return f"'{group_text}': '||' and a second '|' are not supported."
    if "/" in group_text or ":" in group_text:
        return (
            f"'{group_text}': nested grouping, written with '/' or ':', is not supported. "
            "Use one metadata column as the grouping variable."
        )
    return _describe_unusable_term(group_text, columns)


def _has_top_level_minus(term: str) -> bool:
    """True if the term contains a '-' that is outside parentheses and backticks."""
    depth = 0
    in_backticks = False
    for char in term:
        if char == "`":
            in_backticks = not in_backticks
        elif not in_backticks:
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
            elif char == "-" and depth == 0:
                return True
    return False


def _not_a_column(name: str, columns: list | None) -> str:
    """The message for a name that is not a metadata column, with close matches."""
    message = f"'{name}' is not a column in the metadata."
    candidates = [column for column in columns or [] if isinstance(column, str)]
    close = difflib.get_close_matches(name, candidates, n=3, cutoff=0.6)
    if close:
        message += " Did you mean " + " or ".join(f"'{c}'" for c in close) + "?"
    return message


def _describe_unusable_term(term: str, columns: list | None) -> str:
    """Explain why a piece of a formula that is not a metadata column cannot be used."""
    if "`" in term:
        return (
            f"'{term}': a quoted name must be the whole term. "
            "Put the backticks around the whole column name and nothing else."
        )
    if _has_top_level_minus(term):
        return (
            f"'{term}': removing a term with '-' is not supported. "
            "Only '- 1' (no intercept) is recognised."
        )
    if "(" in term or ")" in term:
        return (
            f"'{term}': transformations and function calls are not supported. "
            "Compute the transformed variable as a new metadata column and use that column."
        )
    if ":" in term or "*" in term:
        return f"'{term}': interaction terms are not supported."
    if "|" in term:
        return f"'{term}': a random effect must be written in parentheses, for example '(1|donor)'."
    if "/" in term or "^" in term or "%" in term:
        return f"'{term}': the operators '/', '^' and '%in%' are not supported."
    if "~" in term:
        return f"'{term}': a '~' cannot be part of a term."
    return _not_a_column(term, columns)


# =============================================================================
# Exports
# =============================================================================

__all__ = [
    "Formula",
    "Term",
    "validate_formula",
]

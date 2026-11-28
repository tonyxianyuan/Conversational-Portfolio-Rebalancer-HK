"""The single table of cross-field rules for structured constraints.

A constraint's ``type`` decides whether a ``target`` is required and what kind of
name it must be, which ``unit`` the value is expressed in, and whether the value
must be a whole number. Those four facts live in one table below and nowhere
else: the JSON Schema checks structure only, and duplicating these rules as
``if``/``then`` clauses would create a second source of truth that drifts.

``NumericConstraint``'s model validator calls :func:`check_constraint_shape`, so
adding a constraint type without a row fails the completeness test instead of
sneaking through validation.
"""

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

# Error prefix used to carry the offending field name out of a pydantic
# ``model_validator``, whose validation error location stops at the constraint.
FIELD_PREFIX: Final = "field:"

TICKER_PATTERN: Final = re.compile(r"^[A-Z0-9.-]{1,20}$")
FACTOR_NAMES: Final = frozenset(
    {"growth", "value", "momentum", "quality", "low_volatility", "size"}
)


class TargetKind(StrEnum):
    """What a constraint's ``target`` must name."""

    TICKER = "ticker"
    SECTOR = "sector"
    FACTOR = "factor"


@dataclass(frozen=True)
class ConstraintRule:
    """The cross-field obligations of one constraint type."""

    requires_target: bool
    target_kind: TargetKind | None
    unit: str | None
    integer_value: bool


class ConstraintShapeError(ValueError):
    """A cross-field constraint violation carrying the offending field name."""

    def __init__(self, field: str, message: str) -> None:
        self.field = field
        self.detail = message
        super().__init__(f"{FIELD_PREFIX}{field}: {message}")


# One row per constraint type: the 18 numeric types plus EXCLUDE_TICKER, which
# the table lists for completeness even though it carries no unit or value.
CONSTRAINT_RULES: dict[str, ConstraintRule] = {
    "MIN_POSITION_WEIGHT": ConstraintRule(True, TargetKind.TICKER, "DECIMAL", False),
    "MAX_POSITION_WEIGHT": ConstraintRule(True, TargetKind.TICKER, "DECIMAL", False),
    "MIN_SECTOR_WEIGHT": ConstraintRule(True, TargetKind.SECTOR, "DECIMAL", False),
    "MAX_SECTOR_WEIGHT": ConstraintRule(True, TargetKind.SECTOR, "DECIMAL", False),
    "MAX_SECTOR_ACTIVE_WEIGHT": ConstraintRule(
        True, TargetKind.SECTOR, "DECIMAL", False
    ),
    "MIN_EXPECTED_RETURN": ConstraintRule(False, None, "DECIMAL", False),
    "MAX_VOLATILITY": ConstraintRule(False, None, "DECIMAL", False),
    "MIN_BETA": ConstraintRule(False, None, "DECIMAL", False),
    "MAX_BETA": ConstraintRule(False, None, "DECIMAL", False),
    "MAX_TRACKING_ERROR": ConstraintRule(False, None, "DECIMAL", False),
    "MAX_TURNOVER": ConstraintRule(False, None, "DECIMAL", False),
    "MAX_TRADES": ConstraintRule(False, None, "COUNT", True),
    "MIN_CASH_WEIGHT": ConstraintRule(False, None, "DECIMAL", False),
    "MAX_CASH_WEIGHT": ConstraintRule(False, None, "DECIMAL", False),
    "MAX_TOP5_WEIGHT": ConstraintRule(False, None, "DECIMAL", False),
    "MIN_FACTOR_EXPOSURE": ConstraintRule(True, TargetKind.FACTOR, "DECIMAL", False),
    "MAX_FACTOR_EXPOSURE": ConstraintRule(True, TargetKind.FACTOR, "DECIMAL", False),
    "MAX_REALIZED_GAIN_HKD": ConstraintRule(False, None, "HKD", False),
    "EXCLUDE_TICKER": ConstraintRule(True, TargetKind.TICKER, None, False),
}


def _check_target(
    constraint_type: str,
    target: str | None,
    target_kind: TargetKind | None,
) -> None:
    if target is None or not target.strip():
        raise ConstraintShapeError(
            "target",
            f"{constraint_type} requires a {target_kind} target",
        )
    if target_kind is TargetKind.FACTOR and target not in FACTOR_NAMES:
        raise ConstraintShapeError(
            "target",
            f"{constraint_type} target must be one of the six factor names",
        )
    if target_kind is TargetKind.TICKER and not TICKER_PATTERN.fullmatch(target):
        raise ConstraintShapeError(
            "target",
            f"{constraint_type} target must be an upper-case ticker",
        )


def check_constraint_shape(
    *,
    constraint_type: str,
    target: str | None,
    unit: str | None,
    value: float | None,
) -> None:
    """Raise :class:`ConstraintShapeError` if the constraint shape is invalid."""

    rule = CONSTRAINT_RULES[constraint_type]
    if rule.requires_target:
        _check_target(constraint_type, target, rule.target_kind)
    elif target is not None:
        raise ConstraintShapeError(
            "target",
            f"{constraint_type} carries no target",
        )

    if rule.unit is not None and unit != rule.unit:
        raise ConstraintShapeError(
            "unit",
            f"{constraint_type} requires unit {rule.unit}",
        )

    if rule.integer_value and value is not None and not float(value).is_integer():
        raise ConstraintShapeError(
            "value",
            f"{constraint_type} requires a whole-number value",
        )

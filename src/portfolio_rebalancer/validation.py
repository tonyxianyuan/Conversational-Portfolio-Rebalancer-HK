"""Validate untrusted JSON documents against schemas and typed models."""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from typing import cast

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, best_match
from jsonschema.exceptions import ValidationError as SchemaValidationError
from pydantic import ValidationError

from portfolio_rebalancer.codes import ErrorCode
from portfolio_rebalancer.constraint_rules import CONSTRAINT_RULES, ConstraintShapeError
from portfolio_rebalancer.models import (
    BoundaryModel,
    BoundaryPolicyError,
    CalculationConfig,
    Diagnostic,
    MarketData,
    PortfolioState,
    UserObjective,
)

_SCHEMA_BUNDLE = files("portfolio_rebalancer.schemas")


@dataclass(frozen=True)
class ValidatedInputs:
    """The four input documents after successful boundary validation."""

    portfolio_state: PortfolioState
    market_data: MarketData
    user_objective: UserObjective
    calculation_config: CalculationConfig


@dataclass(frozen=True)
class InputError:
    """Validation failure with stable codes and document-relative paths."""

    errors: tuple[Diagnostic, ...]


@lru_cache(maxsize=4)
def _validator(schema_filename: str) -> Draft202012Validator:
    # Resources are resolved from the installed package so a built wheel works
    # outside the source tree.
    schema_text = (_SCHEMA_BUNDLE / schema_filename).read_text(encoding="utf-8")
    schema = json.loads(schema_text)
    return Draft202012Validator(schema, format_checker=FormatChecker())


def _public_path_parts(parts: Sequence[object]) -> list[object]:
    """Drop a client-supplied map key from a diagnostic's field path.

    ``benchmark.weights`` and ``benchmark.sector_exposures`` are keyed by
    tickers and sector names, and ``return_series.rows[i].returns`` is keyed by
    ticker. Those keys are input values: the message keeps them so the caller
    can locate the field, while the path stops at the container because field
    paths are logged.
    """

    public = list(parts)
    for index, part in enumerate(public):
        if (
            part == "benchmark"
            and index + 2 < len(public)
            and public[index + 1] in {"weights", "sector_exposures"}
        ):
            return public[: index + 2]
        if (
            part == "return_series"
            and index + 3 < len(public)
            and public[index + 1] == "rows"
            and public[index + 3] == "returns"
        ):
            return public[: index + 4]
    return public


def _format_field_path(parts: Sequence[object]) -> str | None:
    path = ""
    for part in parts:
        if isinstance(part, int):
            path += f"[{part}]"
        else:
            if path:
                path += "."
            path += str(part)
    return path or None


def _schema_error_code(error: SchemaValidationError) -> ErrorCode:
    validator = error.validator
    if validator == "required":
        return ErrorCode.REQUIRED_FIELD_MISSING
    if validator == "additionalProperties":
        return ErrorCode.UNEXPECTED_FIELD
    if validator == "type":
        return ErrorCode.INVALID_FIELD_TYPE
    if validator in {
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
    }:
        return ErrorCode.FIELD_VALUE_OUT_OF_RANGE
    if validator in {
        "minItems",
        "maxItems",
        "minLength",
        "maxLength",
        "minProperties",
        "maxProperties",
    }:
        return ErrorCode.FIELD_SIZE_LIMIT_EXCEEDED
    if validator in {"format", "pattern"}:
        return ErrorCode.INVALID_FIELD_FORMAT
    return ErrorCode.INVALID_FIELD_VALUE


def _pydantic_error_code(error_type: str) -> ErrorCode:
    if error_type == "missing":
        return ErrorCode.REQUIRED_FIELD_MISSING
    if error_type == "extra_forbidden":
        return ErrorCode.UNEXPECTED_FIELD
    if error_type.endswith("_type"):
        return ErrorCode.INVALID_FIELD_TYPE
    if error_type in {
        "greater_than",
        "greater_than_equal",
        "less_than",
        "less_than_equal",
    }:
        return ErrorCode.FIELD_VALUE_OUT_OF_RANGE
    if error_type in {"too_short", "too_long"}:
        return ErrorCode.FIELD_SIZE_LIMIT_EXCEEDED
    if error_type in {
        "string_pattern_mismatch",
        "date_parsing",
        "datetime_parsing",
        "date_from_datetime_parsing",
        "datetime_from_date_parsing",
        "timezone_aware",
    }:
        return ErrorCode.INVALID_FIELD_FORMAT
    return ErrorCode.INVALID_FIELD_VALUE


def _value_at_path(payload: object, path: Sequence[object]) -> object:
    current = payload
    for part in path:
        if isinstance(part, int):
            if not isinstance(current, list) or not 0 <= part < len(current):
                return None
            current = current[part]
        else:
            if not isinstance(current, dict) or part not in current:
                return None
            current = current[part]
    return current


def _select_oneof_error(
    error: SchemaValidationError,
    payload: object,
) -> SchemaValidationError:
    raw_constraint = _value_at_path(payload, error.absolute_path)
    branch_index = (
        1
        if isinstance(raw_constraint, dict)
        and raw_constraint.get("type") == "EXCLUDE_TICKER"
        else 0
    )
    branch_errors = [
        candidate
        for candidate in error.context
        if candidate.schema_path and candidate.schema_path[0] == branch_index
    ]
    candidates = branch_errors or list(error.context)
    for candidate in candidates:
        final_path_part = list(candidate.absolute_path)[-1:]
        if (
            candidate.validator in {"const", "enum", "type"}
            and final_path_part in (["type"], ["hard"])
        ):
            return candidate
    return cast("SchemaValidationError", best_match(candidates))


def _schema_diagnostic(
    error: SchemaValidationError,
    document_name: str,
    payload: object,
) -> Diagnostic:
    if error.validator == "oneOf" and error.context:
        error = _select_oneof_error(error, payload)

    path_parts = list(error.absolute_path)
    if error.validator == "required":
        match = re.fullmatch(r"'([^']+)' is a required property", error.message)
        if match:
            path_parts.append(match.group(1))
    # The unexpected key is client text, and field paths are logged, so the
    # path stops at the object that carried it; the message still names it.

    return Diagnostic(
        code=_schema_error_code(error),
        message=f"{document_name}: {error.message}",
        field_path=_format_field_path(_public_path_parts(path_parts)),
    )


def _pydantic_diagnostic(error: dict[str, object], document_name: str) -> Diagnostic:
    error_type = str(error["type"])
    path_parts = list(cast("tuple[int | str, ...]", error["loc"]))

    # A cross-field rule knows which field it rejected, but a pydantic
    # model-level error stops at the constraint, so the field is appended here
    # to keep the path precise to structured_constraints[i].<field>.
    context = error.get("ctx")
    cause = context.get("error") if isinstance(context, dict) else None
    if isinstance(cause, BoundaryPolicyError):
        return Diagnostic(
            code=cause.code,
            message=f"{document_name}: {cause.detail}",
            field_path=cause.path,
        )
    if isinstance(cause, ConstraintShapeError):
        # A discriminated union appends the tag to the location; drop it so the
        # path matches the document rather than the union machinery.
        if path_parts and str(path_parts[-1]) in CONSTRAINT_RULES:
            path_parts.pop()
        return Diagnostic(
            code=ErrorCode.INVALID_CONSTRAINT_SHAPE,
            message=f"{document_name}: {cause.detail}",
            field_path=_format_field_path([*path_parts, cause.field]),
        )

    if error_type == "extra_forbidden" and path_parts:
        # Pydantic appends the unexpected key name; it is client text and must
        # not reach a logged field path.
        path_parts.pop()
    return Diagnostic(
        code=_pydantic_error_code(error_type),
        message=f"{document_name}: {error['msg']}",
        field_path=_format_field_path(_public_path_parts(path_parts)),
    )


def _soft_constraint_errors(payload: object) -> list[Diagnostic]:
    if not isinstance(payload, dict):
        return []
    constraints = payload.get("structured_constraints")
    if not isinstance(constraints, list):
        return []

    errors: list[Diagnostic] = []
    for index, constraint in enumerate(constraints):
        if isinstance(constraint, dict) and constraint.get("hard") is False:
            errors.append(
                Diagnostic(
                    code=ErrorCode.SOFT_CONSTRAINT_UNSUPPORTED,
                    message=(
                        "user_objective: soft constraints are unsupported in V1; "
                        "hard must be true."
                    ),
                    field_path=f"structured_constraints[{index}].hard",
                )
            )
    return errors


def _validate_document[ModelT: BoundaryModel](
    model_type: type[ModelT],
    schema_filename: str,
    document_name: str,
    payload: object,
) -> ModelT | list[Diagnostic]:
    try:
        raw_schema_errors = list(_validator(schema_filename).iter_errors(payload))
    except SchemaError as error:
        return [
            Diagnostic(
                code=ErrorCode.CONTRACT_SCHEMA_ERROR,
                message=f"{document_name}: {error.message}",
                field_path=None,
            )
        ]
    diagnostics = [
        _schema_diagnostic(error, document_name, payload)
        for error in raw_schema_errors
    ]
    if document_name == "user_objective":
        soft_errors = _soft_constraint_errors(payload)
        soft_paths = {error.field_path for error in soft_errors}
        diagnostics = [
            error for error in diagnostics if error.field_path not in soft_paths
        ] + soft_errors
    if diagnostics:
        return sorted(
            diagnostics,
            key=lambda error: (error.field_path or "", error.code, error.message),
        )

    try:
        document_json = json.dumps(payload, allow_nan=False)
        return model_type.model_validate_json(document_json)
    except ValidationError as error:
        return [
            _pydantic_diagnostic(cast("dict[str, object]", item), document_name)
            for item in error.errors()
        ]
    except (TypeError, ValueError) as error:
        return [
            Diagnostic(
                code=ErrorCode.INVALID_JSON_DOCUMENT,
                message=f"{document_name}: {error}",
                field_path=None,
            )
        ]


def _unknown_ticker_errors(
    portfolio: PortfolioState,
    market: MarketData,
) -> list[Diagnostic]:
    """Report positions that market data does not price.

    Correlation coverage is a separate concern: a matrix may legitimately cover
    the held universe only, and its shape is validated in P1.3a.
    """

    priced = {asset.ticker for asset in market.assets}
    return [
        Diagnostic(
            code=ErrorCode.UNKNOWN_TICKER,
            message=(
                f"portfolio_state: {position.ticker} is held at "
                f"positions[{index}].ticker but absent from market_data.assets"
            ),
            field_path=f"positions[{index}].ticker",
        )
        for index, position in enumerate(portfolio.positions)
        if position.ticker not in priced
    ]


def validate_inputs(
    portfolio_state: object,
    market_data: object,
    user_objective: object,
    calculation_config: object,
) -> ValidatedInputs | InputError:
    """Validate all four documents without performing financial processing."""

    portfolio_result = _validate_document(
        PortfolioState,
        "portfolio_state.schema.json",
        "portfolio_state",
        portfolio_state,
    )
    market_result = _validate_document(
        MarketData,
        "market_data.schema.json",
        "market_data",
        market_data,
    )
    objective_result = _validate_document(
        UserObjective,
        "user_objective.schema.json",
        "user_objective",
        user_objective,
    )
    config_result = _validate_document(
        CalculationConfig,
        "calculation_config.schema.json",
        "calculation_config",
        calculation_config,
    )

    results = (portfolio_result, market_result, objective_result, config_result)
    errors = [
        diagnostic
        for result in results
        if isinstance(result, list)
        for diagnostic in result
    ]
    if errors:
        return InputError(errors=tuple(errors))

    portfolio = cast("PortfolioState", portfolio_result)
    market = cast("MarketData", market_result)

    unknown_ticker_errors = _unknown_ticker_errors(portfolio, market)
    if unknown_ticker_errors:
        return InputError(errors=tuple(unknown_ticker_errors))

    return ValidatedInputs(
        portfolio_state=portfolio,
        market_data=market,
        user_objective=cast("UserObjective", objective_result),
        calculation_config=cast("CalculationConfig", config_result),
    )

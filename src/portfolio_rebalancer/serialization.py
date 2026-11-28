"""Assemble minimal responses and validate them against the output schema."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import datetime
from functools import lru_cache
from importlib.resources import files

from jsonschema import Draft202012Validator, FormatChecker

from portfolio_rebalancer.models import Diagnostic

_SCHEMA_BUNDLE = files("portfolio_rebalancer.schemas")
RESPONSE_SCHEMA_NAME = "rebalancing_response.schema.json"


class ResponseValidationError(ValueError):
    """Raised when an internally assembled response violates its contract."""


@lru_cache(maxsize=1)
def _response_validator() -> Draft202012Validator:
    # Resources are resolved from the installed package so a built wheel works
    # outside the source tree.
    schema_text = (_SCHEMA_BUNDLE / RESPONSE_SCHEMA_NAME).read_text(encoding="utf-8")
    schema = json.loads(schema_text)
    return Draft202012Validator(schema, format_checker=FormatChecker())


def _timestamp(data_timestamp: datetime | None) -> str | None:
    if data_timestamp is None:
        return None
    value = data_timestamp.isoformat()
    return value.removesuffix("+00:00") + "Z" if value.endswith("+00:00") else value


def _minimal_response(
    *,
    status: str,
    data_timestamp: datetime | None,
    assumptions: list[str],
    warnings: Sequence[Diagnostic],
    errors: Sequence[Diagnostic] | None,
    rationale: str,
) -> dict[str, object]:
    return {
        "status": status,
        "data_timestamp": _timestamp(data_timestamp),
        "assumptions": assumptions,
        "warnings": [asdict(warning) for warning in warnings],
        "proposed_trades": [],
        "pre_post_metrics": None,
        "sector_exposures_pre_post": None,
        "factor_exposures": None,
        "realized_gain_loss_summary": None,
        "constraint_compliance_check": None,
        "execution_notes": None,
        "one_paragraph_rationale": rationale,
        "constraint_relaxation_proposal": None,
        "errors": (
            None if errors is None else [asdict(error) for error in errors]
        ),
    }


def build_input_error_response(
    errors: Sequence[Diagnostic],
) -> dict[str, object]:
    """Build a minimal INPUT_ERROR response without financial results."""

    if not errors:
        raise ValueError("INPUT_ERROR responses require at least one diagnostic")
    return _minimal_response(
        status="INPUT_ERROR",
        data_timestamp=None,
        assumptions=[],
        warnings=[],
        errors=errors,
        rationale=(
            "One or more input documents failed boundary validation; no "
            "rebalancing calculation was performed and no trades are proposed."
        ),
    )


def build_placeholder_response(
    data_timestamp: datetime | None,
) -> dict[str, object]:
    """Build the explicit Phase 1 placeholder for successfully validated input."""

    placeholder = Diagnostic(
        code="PHASE1_PLACEHOLDER",
        message=(
            "DATA_INSUFFICIENT is a Phase 1 placeholder because downstream "
            "processing is not implemented; it is not a market-data finding."
        ),
        field_path=None,
    )
    return _minimal_response(
        status="DATA_INSUFFICIENT",
        data_timestamp=data_timestamp,
        assumptions=[
            "Only boundary validation ran; no normalization or rebalancing "
            "calculation was performed."
        ],
        warnings=[placeholder],
        errors=None,
        rationale=(
            "The four inputs passed boundary validation, but this Phase 1 "
            "vertical slice intentionally stops before normalization and all "
            "financial calculations; DATA_INSUFFICIENT is an explicit "
            "placeholder status rather than a determination about data quality."
        ),
    )


def serialize_response(response: Mapping[str, object]) -> str:
    """Validate a response against the public schema and serialize it as JSON."""

    validation_errors = list(_response_validator().iter_errors(response))
    if validation_errors:
        details = "; ".join(
            f"{list(error.absolute_path)}: {error.message}"
            for error in validation_errors
        )
        raise ResponseValidationError(details)
    return json.dumps(response, indent=2, ensure_ascii=False, allow_nan=False) + "\n"

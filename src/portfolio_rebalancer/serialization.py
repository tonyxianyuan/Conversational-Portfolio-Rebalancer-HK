"""Assemble minimal responses and validate them against the output schema."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from decimal import Decimal
from functools import lru_cache
from importlib.resources import files

from jsonschema import Draft202012Validator, FormatChecker

from portfolio_rebalancer.codes import ErrorCode
from portfolio_rebalancer.models import Diagnostic
from portfolio_rebalancer.relaxation import Relaxation, RelaxationProposal

_SCHEMA_BUNDLE = files("portfolio_rebalancer.schemas")
RESPONSE_SCHEMA_NAME = "rebalancing_response.schema.json"


class ResponseValidationError(ValueError):
    """Raised when an internally assembled response violates its contract.

    ``failures`` holds one ``"<path>: <message>"`` string per schema violation
    so the caller can report where the assembly went wrong instead of printing
    a traceback.
    """

    def __init__(self, failures: Sequence[str]) -> None:
        self.failures = tuple(failures)
        super().__init__("; ".join(self.failures))


@lru_cache(maxsize=1)
def _response_validator() -> Draft202012Validator:
    # Resources are resolved from the installed package so a built wheel works
    # outside the source tree.
    schema_text = (_SCHEMA_BUNDLE / RESPONSE_SCHEMA_NAME).read_text(encoding="utf-8")
    schema = json.loads(schema_text)
    return Draft202012Validator(schema, format_checker=FormatChecker())


def _timestamp(data_timestamp: datetime | None) -> str | None:
    """Serialise an aware timestamp as a UTC ``Z`` value.

    Input offsets are normalised rather than echoed: ``+08:00`` becomes the
    equivalent ``Z`` instant, and microseconds are kept when present. The
    boundary models guarantee awareness, so no local-time fallback exists.
    """

    if data_timestamp is None:
        return None
    utc_value = data_timestamp.astimezone(UTC)
    iso_value = utc_value.isoformat()
    return iso_value.removesuffix("+00:00") + "Z"


def earliest_timestamp(*candidates: datetime | None) -> datetime | None:
    """Return the earliest non-null input timestamp, or ``None`` if all are null.

    ``data_timestamp`` identifies the oldest data a proposal relies on, so it
    is the minimum across the input documents rather than one document's time.
    """

    known = [candidate for candidate in candidates if candidate is not None]
    return min(known) if known else None


def _minimal_response(
    *,
    status: str,
    data_timestamp: datetime | None,
    assumptions: list[str],
    warnings: Sequence[Diagnostic],
    errors: Sequence[Diagnostic] | None,
    rationale: str,
    proposal: dict[str, object] | None = None,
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
        "constraint_relaxation_proposal": proposal,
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
    *,
    assumptions: Sequence[str] = (),
    warnings: Sequence[Diagnostic] = (),
) -> dict[str, object]:
    """Build the explicit Phase 1 placeholder for a normalized input set."""

    placeholder = Diagnostic(
        code=ErrorCode.PHASE1_PLACEHOLDER,
        message=(
            "pipeline stops after normalization; optimization is not implemented"
        ),
        field_path=None,
    )
    return _minimal_response(
        status="DATA_INSUFFICIENT",
        data_timestamp=data_timestamp,
        assumptions=list(assumptions),
        # Every non-OK status except INFEASIBLE must carry errors, so the
        # placeholder diagnostic lives in `errors`. Normalization warnings are
        # carried in `warnings`, which stays empty when there are none.
        warnings=warnings,
        errors=[placeholder],
        rationale=(
            "The four inputs passed boundary validation and normalization, but "
            "this Phase 1 vertical slice intentionally stops before constraint "
            "parsing and optimization; DATA_INSUFFICIENT is an explicit "
            "placeholder status rather than a determination about data quality."
        ),
    )


def build_pipeline_failure_response(
    *,
    status: str,
    errors: Sequence[Diagnostic],
    data_timestamp: datetime | None,
    assumptions: Sequence[str] = (),
    proposal: RelaxationProposal | None = None,
) -> dict[str, object]:
    """Build a non-OK response for a normalization, numerical, or feasibility stop.

    Assumptions still belong on a failure: a caller who receives an error may
    retry, and the cost assumption must not quietly disappear between the two
    responses. ``proposal`` is only ever set for ``INFEASIBLE``, which §4.8 makes
    the one status that explains how to proceed.
    """

    if not errors:
        raise ValueError("pipeline failures require at least one diagnostic")
    return _minimal_response(
        status=status,
        data_timestamp=data_timestamp,
        assumptions=list(assumptions),
        warnings=[],
        errors=errors,
        proposal=build_relaxation_proposal(proposal),
        rationale=(
            f"The request stopped before any rebalancing calculation with status "
            f"{status}; no trades are proposed."
        ),
    )


def _plain(value: Decimal) -> str:
    """Render a Decimal without the trailing zeros the snapping quantum adds."""

    return format(value.normalize(), "f")


def _direction(item: Relaxation) -> str:
    return "Raising" if item.proposed_limit > item.original_limit else "Lowering"


def build_relaxation_proposal(
    proposal: RelaxationProposal | None,
) -> dict[str, object] | None:
    """Render the §4.8 object in the shape the response schema requires."""

    if proposal is None:
        return None
    return {
        "infeasible_constraint_ids": list(proposal.infeasible_constraint_ids),
        "explanation": proposal.explanation,
        "relaxations": [
            {
                "constraint_id": item.constraint_id,
                "original_limit": float(item.original_limit),
                "proposed_limit": float(item.proposed_limit),
                "unit": None if item.unit is None else item.unit.value,
                "rationale": (
                    f"{_direction(item)} {item.constraint_id} is the smallest "
                    "change relative to its own limit that clears every "
                    "violation."
                ),
                "expected_impact": (
                    f"{item.constraint_id} may then move from "
                    f"{_plain(item.original_limit)} to "
                    f"{_plain(item.proposed_limit)}."
                ),
            }
            for item in proposal.relaxations
        ],
        "minimum_relaxation_basis": proposal.minimum_relaxation_basis,
        "requires_user_approval": proposal.requires_user_approval,
    }


def build_output_validation_failure_response(
    failures: Sequence[str],
) -> dict[str, object]:
    """Build the minimal response used when an assembled response is invalid.

    The failure paths are copied into ``errors`` so a reviewer can see which
    part of the contract the assembly broke; nothing from the rejected response
    body is echoed.
    """

    details = "; ".join(failures) if failures else "unspecified contract violation"
    return _minimal_response(
        status="OUTPUT_VALIDATION_FAILED",
        data_timestamp=None,
        assumptions=[],
        warnings=[],
        errors=[
            Diagnostic(
                code=ErrorCode.OUTPUT_VALIDATION_FAILED,
                message=f"assembled response violated the contract at: {details}",
                field_path=None,
            )
        ],
        rationale=(
            "The internally assembled response did not satisfy the published "
            "contract, so it was replaced by this minimal failure response. No "
            "rebalancing result is available and no trades are proposed."
        ),
    )


def serialize_response(response: Mapping[str, object]) -> str:
    """Validate a response against the public schema and serialize it as JSON."""

    validation_errors = list(_response_validator().iter_errors(response))
    if validation_errors:
        raise ResponseValidationError(
            [
                f"{'/'.join(str(part) for part in error.absolute_path) or '$'}: "
                f"{error.message}"
                for error in validation_errors
            ]
        )
    return json.dumps(response, indent=2, ensure_ascii=False, allow_nan=False) + "\n"

"""Local four-file entry point: inputs in, a schema-valid response out."""

import argparse
import json
import logging
import math
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from portfolio_rebalancer.codes import ErrorCode
from portfolio_rebalancer.constraints import (
    ParsedConstraint,
    check_text_agreement,
    parse_objective_text,
)
from portfolio_rebalancer.discrete import RoundedPortfolio, allocate
from portfolio_rebalancer.execution import execution_plan
from portfolio_rebalancer.feasibility import (
    FeasibilityContext,
    assess_feasibility,
    build_context,
    constraints_from_objective,
    exclusion_conflicts,
)
from portfolio_rebalancer.gains import realized_gain_loss
from portfolio_rebalancer.logging_config import (
    configure_logging,
    new_request_id,
)
from portfolio_rebalancer.metrics import (
    analyse,
    build_inputs,
    post_trade_book,
    pre_trade_book,
)
from portfolio_rebalancer.models import (
    CalculationConfig,
    Diagnostic,
    ObjectiveType,
    PipelineFailure,
)
from portfolio_rebalancer.normalization import (
    ASSUMPTION_ZERO_COSTS,
    NormalizedState,
    normalize,
)
from portfolio_rebalancer.optimization import build_problem, solve
from portfolio_rebalancer.relaxation import propose, propose_unlocated
from portfolio_rebalancer.serialization import (
    ResponseValidationError,
    build_input_error_response,
    build_ok_response,
    build_output_validation_failure_response,
    build_pipeline_failure_response,
    earliest_timestamp,
    serialize_response,
)
from portfolio_rebalancer.validation import InputError, ValidatedInputs, validate_inputs
from portfolio_rebalancer.verification import (
    RepairAbandoned,
    VerifiedProposal,
    verify_with_repair,
)

_LOGGER = logging.getLogger(__name__)

# The contract fixes four input documents per call.
INPUT_DOCUMENT_COUNT = 4

# Upload guard, not a data-quality rule: it bounds how much memory one request
# can consume before any parsing happens. Per-document shape and value limits
# live in the schemas.
MAX_INPUT_BYTES = 8 * 1024 * 1024

# Last-resort document used when even the OUTPUT_VALIDATION_FAILED response is
# rejected. It must stay schema-valid on its own, so it carries every required
# key and no derived values.
_FIXED_FALLBACK_RESPONSE: dict[str, object] = {
    "status": "OUTPUT_VALIDATION_FAILED",
    "data_timestamp": None,
    "assumptions": [],
    "warnings": [],
    "proposed_trades": [],
    "pre_post_metrics": None,
    "sector_exposures_pre_post": None,
    "factor_exposures": None,
    "realized_gain_loss_summary": None,
    "constraint_compliance_check": None,
    "execution_notes": None,
    "one_paragraph_rationale": (
        "The response could not be validated against the published contract and "
        "no usable result was produced; no trades are proposed."
    ),
    "constraint_relaxation_proposal": None,
    "errors": [
        {
            "code": str(ErrorCode.OUTPUT_VALIDATION_FAILED),
            "message": "response validation failed and the fixed fallback was used",
            "field_path": None,
        }
    ],
}
_FIXED_FALLBACK_JSON = (
    json.dumps(_FIXED_FALLBACK_RESPONSE, indent=2, ensure_ascii=False) + "\n"
)


def _reject_non_finite_constant(value: str) -> float:
    raise ValueError(f"non-finite JSON number {value} is not allowed")


def _cost_assumptions(config: CalculationConfig) -> tuple[str, ...]:
    """Return the assumption a missing cost configuration implies."""

    if config.transaction_costs is None:
        return (ASSUMPTION_ZERO_COSTS,)
    return ()


def _parse_finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite JSON number is not allowed")
    return number


def _read_documents(
    paths: dict[str, Path],
    max_input_bytes: int,
) -> tuple[dict[str, object], list[Diagnostic]]:
    documents: dict[str, object] = {}
    errors: list[Diagnostic] = []

    for document_name, path in paths.items():
        try:
            # Read one byte past the cap so an oversized file is detectable
            # without loading the whole thing.
            with path.open("rb") as handle:
                raw_bytes = handle.read(max_input_bytes + 1)
        except OSError as error:
            errors.append(
                Diagnostic(
                    code=ErrorCode.FILE_READ_ERROR,
                    message=f"{document_name}: unable to read {path.name}: {error}",
                    field_path=None,
                )
            )
            continue

        if len(raw_bytes) > max_input_bytes:
            errors.append(
                Diagnostic(
                    code=ErrorCode.INPUT_TOO_LARGE,
                    message=(
                        f"{document_name}: {path.name} exceeds the "
                        f"{max_input_bytes} byte input limit."
                    ),
                    field_path=None,
                )
            )
            continue

        try:
            # utf-8-sig tolerates a byte-order mark, which some editors emit.
            text = raw_bytes.decode("utf-8-sig")
        except UnicodeError as error:
            errors.append(
                Diagnostic(
                    code=ErrorCode.FILE_READ_ERROR,
                    message=f"{document_name}: unable to read {path.name}: {error}",
                    field_path=None,
                )
            )
            continue

        try:
            documents[document_name] = json.loads(
                text,
                parse_constant=_reject_non_finite_constant,
                parse_float=_parse_finite_float,
            )
        except json.JSONDecodeError as error:
            errors.append(
                Diagnostic(
                    code=ErrorCode.INVALID_JSON,
                    message=(
                        f"{document_name}: invalid JSON at line {error.lineno}, "
                        f"column {error.colno}."
                    ),
                    field_path=None,
                )
            )
        except ValueError as error:
            errors.append(
                Diagnostic(
                    code=ErrorCode.INVALID_JSON,
                    message=f"{document_name}: {error}",
                    field_path=None,
                )
            )

    return documents, errors


def run_from_files(
    portfolio_state_path: Path,
    market_data_path: Path,
    user_objective_path: Path,
    calculation_config_path: Path,
    *,
    max_input_bytes: int = MAX_INPUT_BYTES,
    now: datetime | None = None,
) -> str:
    """Read four JSON files and return a schema-valid Phase 1 response."""

    paths = {
        "portfolio_state": portfolio_state_path,
        "market_data": market_data_path,
        "user_objective": user_objective_path,
        "calculation_config": calculation_config_path,
    }
    documents, read_errors = _read_documents(paths, max_input_bytes)
    if read_errors:
        return serialize_response(build_input_error_response(read_errors))

    result = validate_inputs(
        portfolio_state=documents["portfolio_state"],
        market_data=documents["market_data"],
        user_objective=documents["user_objective"],
        calculation_config=documents["calculation_config"],
    )
    if isinstance(result, InputError):
        return serialize_response(build_input_error_response(result.errors))

    timestamp = earliest_timestamp(
        result.portfolio_state.as_of,
        result.market_data.as_of,
    )
    cost_assumptions = _cost_assumptions(result.calculation_config)

    # The text channel is a boundary check, so it runs before anything is
    # normalized: §4.0 ranks an ambiguous or conflicting request above every
    # later rule.
    parsed = parse_objective_text(
        result.user_objective.text,
        sector_names={asset.sector for asset in result.market_data.assets},
        tickers=[asset.ticker for asset in result.market_data.assets],
    )
    if isinstance(parsed, PipelineFailure):
        return serialize_response(
            build_pipeline_failure_response(
                status=parsed.status,
                errors=parsed.diagnostics,
                data_timestamp=timestamp,
                assumptions=cost_assumptions,
            )
        )
    disagreement = check_text_agreement(parsed, result.user_objective)
    if disagreement is not None:
        return serialize_response(
            build_pipeline_failure_response(
                status=disagreement.status,
                errors=disagreement.diagnostics,
                data_timestamp=timestamp,
                assumptions=cost_assumptions,
            )
        )

    moment = now if now is not None else datetime.now(UTC)
    if moment.tzinfo is None or moment.utcoffset() is None:
        # A naive clock would break every timestamp comparison downstream, so it
        # is rejected here instead of being passed to normalization.
        return serialize_response(
            build_pipeline_failure_response(
                status="INPUT_ERROR",
                errors=(
                    Diagnostic(
                        code=ErrorCode.INVALID_CLOCK,
                        message="now must be timezone-aware",
                        field_path=None,
                    ),
                ),
                data_timestamp=timestamp,
                assumptions=cost_assumptions,
            )
        )

    normalized = normalize(result, now=moment)
    if isinstance(normalized, PipelineFailure):
        return serialize_response(
            build_pipeline_failure_response(
                status=normalized.status,
                errors=normalized.diagnostics,
                data_timestamp=timestamp,
                assumptions=cost_assumptions,
            )
        )

    constraints = (
        constraints_from_objective(result.user_objective) or parsed.constraints
    )
    context = build_context(
        normalized.portfolio,
        result,
        covariance=normalized.covariance,
    )
    # §4.0 rule 1 outranks rule 2: a request that contradicts itself is refused
    # as input, before the feasibility checks get to call it infeasible.
    conflicts = exclusion_conflicts(
        constraints,
        tolerance=context.tolerance,
        field_path=(
            "structured_constraints"
            if result.user_objective.structured_constraints
            else "text"
        ),
    )
    if conflicts:
        return serialize_response(
            build_pipeline_failure_response(
                status="INPUT_ERROR",
                errors=conflicts,
                data_timestamp=timestamp,
                assumptions=(*cost_assumptions, *normalized.assumptions),
            )
        )

    report = assess_feasibility(constraints, context)
    if report.violations or report.unknowns:
        # §4.0: a proven contradiction (rule 2) outranks a constraint that
        # cannot be evaluated (rule 3), so violations decide the status first.
        return serialize_response(
            build_pipeline_failure_response(
                status="INFEASIBLE" if report.violations else "DATA_INSUFFICIENT",
                errors=report.diagnostics(),
                data_timestamp=timestamp,
                assumptions=(*cost_assumptions, *normalized.assumptions),
                proposal=propose(constraints, context),
            )
        )

    return _propose(
        normalized,
        result,
        constraints,
        context,
        data_timestamp=timestamp,
        assumptions=(*cost_assumptions, *normalized.assumptions),
        warnings=normalized.warnings,
        objective=_stated_objective(result, parsed.objective_type),
    )


def _stated_objective(
    result: ValidatedInputs,
    parsed: ObjectiveType | None,
) -> ObjectiveType | PipelineFailure:
    """Return the objective both channels agree on, or refuse the request.

    ``structured`` and ``text`` are two ways to say the same thing, so a
    disagreement is a request that needs restating rather than a value to pick.
    Choosing one silently would optimize an objective the caller may not have
    meant, which is the failure mode §4.0 rule 1 exists to prevent.
    """

    structured = result.user_objective.objective_type
    if structured is not None and parsed is not None and structured is not parsed:
        return PipelineFailure(
            status="INPUT_ERROR",
            diagnostics=(
                Diagnostic(
                    code=ErrorCode.CONSTRAINT_TEXT_MISMATCH,
                    message=(
                        "user_objective: objective_type states "
                        f"{structured.value} but the objective text states "
                        f"{parsed.value}; the two channels must agree"
                    ),
                    field_path="objective_type",
                ),
            ),
        )
    chosen = structured if structured is not None else parsed
    if chosen is None:
        return PipelineFailure(
            status="INPUT_ERROR",
            diagnostics=(
                Diagnostic(
                    code=ErrorCode.INVALID_FIELD_VALUE,
                    message=(
                        "user_objective: no objective was stated in either "
                        "objective_type or the objective text"
                    ),
                    field_path="objective_type",
                ),
            ),
        )
    return chosen


def _propose(
    normalized: NormalizedState,
    result: ValidatedInputs,
    constraints: Sequence[ParsedConstraint],
    context: FeasibilityContext,
    *,
    data_timestamp: datetime | None,
    assumptions: Sequence[str],
    warnings: Sequence[Diagnostic],
    objective: ObjectiveType | PipelineFailure,
) -> str:
    """Solve, round, recheck, and answer — or say why no answer is owed."""

    if isinstance(objective, PipelineFailure):
        return serialize_response(
            build_pipeline_failure_response(
                status=objective.status,
                errors=objective.diagnostics,
                data_timestamp=data_timestamp,
                assumptions=assumptions,
            )
        )

    def resolve(
        candidate: tuple[ParsedConstraint, ...],
    ) -> RoundedPortfolio | PipelineFailure:
        """Run the whole chain for one candidate limit set."""

        built = build_problem(normalized, result, candidate, objective)
        if isinstance(built, PipelineFailure):
            return built
        solved = solve(built, result.calculation_config.optimization)
        if isinstance(solved, PipelineFailure):
            return solved
        return allocate(normalized, result, solved, candidate)

    outcome = verify_with_repair(normalized, result, constraints, resolve)
    if isinstance(outcome, PipelineFailure):
        # An INFEASIBLE verdict owes §4.8 an object even when the analytic
        # search finds nothing to relax: a solver can prove limits clash where
        # no single constraint look contradicts the data.
        return serialize_response(
            build_pipeline_failure_response(
                status=outcome.status,
                errors=outcome.diagnostics,
                data_timestamp=data_timestamp,
                assumptions=assumptions,
                proposal=(
                    propose(constraints, context) or propose_unlocated(constraints)
                    if outcome.status == "INFEASIBLE"
                    else None
                ),
            )
        )
    if isinstance(outcome, RepairAbandoned):
        return serialize_response(
            build_pipeline_failure_response(
                status=outcome.failure.status,
                errors=outcome.failure.diagnostics,
                data_timestamp=data_timestamp,
                assumptions=assumptions,
                proposal=outcome.proposal,
            )
        )
    assert isinstance(outcome, VerifiedProposal), outcome
    repaired = (
        " One stated limit was tightened by the amount the rounded book "
        "overshot it and the target was solved again, which is what the "
        "compliance check requires before a proposal may be issued."
        if outcome.repairs
        else ""
    )
    analysis = analyse(
        pre_trade_book(normalized.portfolio),
        post_trade_book(outcome.book),
        build_inputs(normalized, result),
    )
    return serialize_response(
        build_ok_response(
            trades=outcome.rounded.trades,
            report=outcome.report,
            data_timestamp=data_timestamp,
            assumptions=(*assumptions,),
            warnings=_unique((*warnings, *analysis.diagnostics)),
            rounding=result.calculation_config.rounding,
            analysis=analysis,
            gains=realized_gain_loss(result, outcome.rounded),
            execution=execution_plan(result, outcome.rounded),
            note=repaired,
        )
    )


def _unique(diagnostics: Sequence[Diagnostic]) -> tuple[Diagnostic, ...]:
    """Keep one line per condition, so a shared absence is not reported twice."""

    seen: set[tuple[str, str, str | None]] = set()
    ordered: list[Diagnostic] = []
    for item in diagnostics:
        key = (item.code.value, item.message, item.field_path)
        if key in seen:
            continue
        seen.add(key)
        ordered.append(item)
    return tuple(ordered)


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate four portfolio-rebalancing input files. In Phase 1, "
            "valid inputs return an explicit DATA_INSUFFICIENT placeholder."
        )
    )
    parser.add_argument("portfolio_state", type=Path)
    parser.add_argument("market_data", type=Path)
    parser.add_argument("user_objective", type=Path)
    parser.add_argument("calculation_config", type=Path)
    return parser


def _fallback_output(error: ResponseValidationError) -> tuple[str, int]:
    """Return JSON plus an exit code for a response that failed its contract.

    The first attempt keeps the real contract paths. If that minimal response is
    itself rejected, a hard-coded document is written so stdout still carries
    schema-valid JSON, and the exit code marks the degraded path.
    """

    try:
        return (
            serialize_response(
                build_output_validation_failure_response(error.failures)
            ),
            0,
        )
    except ResponseValidationError:
        return _FIXED_FALLBACK_JSON, 2


def _summarise(output: str) -> tuple[str, int, str | None]:
    """Return status, error count, and first error code from a response body.

    Logging reads its own response summary rather than the raw documents, which
    is what keeps tickers, sector names, and objective text out of the logs.
    """

    payload = json.loads(output)
    if not isinstance(payload, dict):
        return "UNKNOWN", 0, None

    status = payload.get("status")
    errors = payload.get("errors")
    error_count = len(errors) if isinstance(errors, list) else 0
    code: str | None = None
    if isinstance(errors, list) and errors:
        first = errors[0]
        if isinstance(first, dict) and isinstance(first.get("code"), str):
            code = first["code"]
    return (status if isinstance(status, str) else "UNKNOWN"), error_count, code


def _log_completed(request_id: str, started: float, output: str) -> None:
    """Emit the single per-call summary record."""

    status, error_count, code = _summarise(output)
    _LOGGER.info(
        "validation_completed",
        extra={
            "request_id": request_id,
            "status": status,
            "duration_ms": round((time.perf_counter() - started) * 1000, 3),
            "code": code,
            "document_count": INPUT_DOCUMENT_COUNT,
            "error_count": error_count,
        },
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the local CLI and always write JSON to stdout.

    Exit codes: ``0`` when a contract-valid response was written (whatever its
    status), ``2`` when even the failure response was rejected and the fixed
    document had to be used.
    """

    configure_logging()
    request_id = new_request_id()
    started = time.perf_counter()
    args = _argument_parser().parse_args(argv)
    try:
        output = run_from_files(
            args.portfolio_state,
            args.market_data,
            args.user_objective,
            args.calculation_config,
        )
    except ResponseValidationError as error:
        output, exit_code = _fallback_output(error)
        _log_completed(request_id, started, output)
        sys.stdout.write(output)
        return exit_code
    _log_completed(request_id, started, output)
    sys.stdout.write(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

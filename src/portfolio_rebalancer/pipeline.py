"""Orchestrate the stages of one request: inputs in, one response object out.

The pipeline owns the wiring and contains no financial formula of its own. It
runs the stages in the order `Agent.md` §4.0 ranks them — validation, objective
text and agreement, normalization, self-contradiction, feasibility,
optimization with one bounded repair, verification, metrics, realized gain/loss,
execution planning and response assembly — and returns the response dictionary
before serialization. File I/O and schema validation of the assembled response
belong to the CLI entry point in ``api.py``.

Every stage communicates through typed values: the four boundary models, the
normalized state, the constraint set, the solver result, the rounded portfolio,
the verified proposal, and the analysis objects. A failure status is returned
as a response dictionary rather than raised; nothing here prints, writes files,
or reaches a broker.
"""

import logging
import time
from collections.abc import Sequence
from datetime import UTC, datetime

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
from portfolio_rebalancer.logging_config import new_request_id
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
    canonical_diagnostics,
)
from portfolio_rebalancer.money import to_decimal
from portfolio_rebalancer.normalization import (
    ASSUMPTION_ZERO_COSTS,
    NormalizedState,
    normalize,
)
from portfolio_rebalancer.optimization import build_problem, solve
from portfolio_rebalancer.relaxation import propose, propose_unlocated
from portfolio_rebalancer.serialization import (
    ResponseValidationError,
    build_check_report,
    build_input_error_response,
    build_ok_response,
    build_pipeline_failure_response,
    earliest_timestamp,
)
from portfolio_rebalancer.validation import (
    InputError,
    ValidatedInputs,
    validate_inputs,
)
from portfolio_rebalancer.verification import (
    RepairAbandoned,
    VerifiedProposal,
    verify_with_repair,
)

_LOGGER = logging.getLogger(__name__)


def _codes(diagnostics: Sequence[Diagnostic]) -> list[str]:
    """Return the distinct diagnostic codes for a log line, never messages."""

    return sorted({item.code.value for item in diagnostics})


def _field_paths(diagnostics: Sequence[Diagnostic]) -> list[str]:
    """Return distinct field paths for a log line; paths carry no input values."""

    return sorted(
        {item.field_path for item in diagnostics if item.field_path is not None}
    )


def _emit(
    request_id: str,
    event: str,
    started: float,
    **fields: object,
) -> None:
    """Emit one structured stage record: ids, counts, codes and field paths only."""

    _LOGGER.info(
        event,
        extra={
            "request_id": request_id,
            "duration_ms": round((time.perf_counter() - started) * 1000, 3),
            **fields,
        },
    )


def _cost_assumptions(config: CalculationConfig) -> tuple[str, ...]:
    """Return the assumption a missing cost configuration implies."""

    if config.transaction_costs is None:
        return (ASSUMPTION_ZERO_COSTS,)
    return ()


def _exception_failure(
    *,
    status: str,
    code: ErrorCode,
    error: BaseException,
    data_timestamp: datetime | None,
    assumptions: Sequence[str],
    warnings: Sequence[Diagnostic] = (),
    stage: str,
) -> dict[str, object]:
    """Map an unexpected stage exception to a fail-closed response.

    Only the exception class name is reported: an exception message can carry
    client values (a ticker, an amount, objective text) and must never become
    a response field. The traceback does not leave the process, and the caller
    receives a stable public status with a diagnostic code. Local debugging
    keeps the exception class name and the stage label.
    """

    return build_pipeline_failure_response(
        status=status,
        errors=(
            Diagnostic(
                code=code,
                message=(
                    f"{stage}: a stage raised {type(error).__name__}; no "
                    "result is available and no trades are proposed"
                ),
                field_path=None,
            ),
        ),
        data_timestamp=data_timestamp,
        assumptions=assumptions,
        warnings=warnings,
    )


def run_pipeline(
    *,
    portfolio_state: object,
    market_data: object,
    user_objective: object,
    calculation_config: object,
    now: datetime | None = None,
    request_id: str | None = None,
) -> dict[str, object]:
    """Run every stage for one request and return the response dictionary.

    A stage's own contract failures are returned as response dictionaries by
    the stage. An unexpected exception escaping a stage is mapped here to a
    fixed public status without echoing its message or traceback:

    - ``ResponseValidationError`` / ``ValueError`` / ``TypeError``: an
      internal contract or assembly defect -> ``OUTPUT_VALIDATION_FAILED``;
    - ``ArithmeticError`` (including decimal ``InvalidOperation`` and
      ``OverflowError``): a failed numerical invariant -> ``NUMERICAL_ERROR``.

    Neither mapping can produce an ``OK`` response or a trade list. Every
    stage record shares one request id and carries only counts, codes, and
    field paths; no input value, message, or objective text reaches the log.
    """

    active_request_id = request_id or new_request_id()
    started = time.perf_counter()
    try:
        result = validate_inputs(
            portfolio_state=portfolio_state,
            market_data=market_data,
            user_objective=user_objective,
            calculation_config=calculation_config,
        )
    except (TypeError, ValueError) as error:
        _emit(
            active_request_id,
            "stage_completed",
            started,
            stage="validation",
            status="OUTPUT_VALIDATION_FAILED",
            error_count=1,
            error_class=type(error).__name__,
        )
        return _exception_failure(
            status="OUTPUT_VALIDATION_FAILED",
            code=ErrorCode.OUTPUT_VALIDATION_FAILED,
            error=error,
            data_timestamp=None,
            assumptions=(),
            stage="validation",
        )
    if isinstance(result, InputError):
        _emit(
            active_request_id,
            "stage_completed",
            started,
            stage="validation",
            status="INPUT_ERROR",
            document_count=4,
            error_count=len(result.errors),
            codes=_codes(result.errors),
            field_paths=_field_paths(result.errors),
        )
        return build_input_error_response(result.errors)

    timestamp = earliest_timestamp(
        result.portfolio_state.as_of, result.market_data.as_of
    )
    cost_assumptions = _cost_assumptions(result.calculation_config)
    _emit(
        active_request_id,
        "stage_completed",
        started,
        stage="validation",
        status="OK",
        document_count=4,
        error_count=0,
        codes=[],
        field_paths=[],
    )
    warnings_sink: list[Diagnostic] = []
    try:
        return _run_validated(
            result,
            now=now,
            timestamp=timestamp,
            cost_assumptions=cost_assumptions,
            request_id=active_request_id,
            warnings_sink=warnings_sink,
        )
    except ResponseValidationError as error:
        error_class = type(error).__name__
        response = _exception_failure(
            status="OUTPUT_VALIDATION_FAILED",
            code=ErrorCode.OUTPUT_VALIDATION_FAILED,
            error=error,
            data_timestamp=timestamp,
            assumptions=cost_assumptions,
            warnings=tuple(warnings_sink),
            stage="response assembly",
        )
    except ArithmeticError as error:
        error_class = type(error).__name__
        response = _exception_failure(
            status="NUMERICAL_ERROR",
            code=ErrorCode.METRIC_NOT_FINITE,
            error=error,
            data_timestamp=timestamp,
            assumptions=cost_assumptions,
            warnings=tuple(warnings_sink),
            stage="numerical processing",
        )
    except (TypeError, ValueError) as error:
        error_class = type(error).__name__
        response = _exception_failure(
            status="OUTPUT_VALIDATION_FAILED",
            code=ErrorCode.OUTPUT_VALIDATION_FAILED,
            error=error,
            data_timestamp=timestamp,
            assumptions=cost_assumptions,
            warnings=tuple(warnings_sink),
            stage="response assembly",
        )
    _emit(
        active_request_id,
        "stage_failed",
        started,
        stage="exception_mapping",
        status=response["status"],
        error_class=error_class,
    )
    return response


def _run_validated(
    result: ValidatedInputs,
    *,
    now: datetime | None,
    timestamp: datetime | None,
    cost_assumptions: Sequence[str],
    request_id: str,
    warnings_sink: list[Diagnostic],
) -> dict[str, object]:
    """Run the stages after boundary validation for an accepted input set.

    ``warnings_sink`` receives the normalization warnings as soon as they
    exist, so an exception mapped later can still keep them on its response.
    """

    # The text channel is a boundary check, so it runs before anything is
    # normalized: §4.0 ranks an ambiguous or conflicting request above every
    # later rule.
    started = time.perf_counter()
    parsed = parse_objective_text(
        result.user_objective.text,
        sector_names={asset.sector for asset in result.market_data.assets},
        tickers=[asset.ticker for asset in result.market_data.assets],
    )
    if isinstance(parsed, PipelineFailure):
        _emit(
            request_id,
            "stage_completed",
            started,
            stage="objective_text",
            status=parsed.status,
            constraint_count=0,
            error_count=len(parsed.diagnostics),
            codes=_codes(parsed.diagnostics),
            field_paths=_field_paths(parsed.diagnostics),
        )
        return build_pipeline_failure_response(
            status=parsed.status,
            errors=parsed.diagnostics,
            data_timestamp=timestamp,
            assumptions=cost_assumptions,
        )
    disagreement = check_text_agreement(parsed, result.user_objective)
    stage_status = "OK" if disagreement is None else disagreement.status
    stage_errors = () if disagreement is None else disagreement.diagnostics
    _emit(
        request_id,
        "stage_completed",
        started,
        stage="objective_text",
        status=stage_status,
        constraint_count=len(parsed.constraints),
        error_count=len(stage_errors),
        codes=_codes(stage_errors),
        field_paths=_field_paths(stage_errors),
    )
    if disagreement is not None:
        return build_pipeline_failure_response(
            status=disagreement.status,
            errors=disagreement.diagnostics,
            data_timestamp=timestamp,
            assumptions=cost_assumptions,
        )

    # §4.0 rule 1 also covers a request that states no objective: refuse it
    # here, before normalization or feasibility can report a lower rule.
    started = time.perf_counter()
    objective = _stated_objective(result, parsed.objective_type)
    if isinstance(objective, PipelineFailure):
        _emit(
            request_id,
            "stage_completed",
            started,
            stage="objective_agreement",
            status=objective.status,
            error_count=len(objective.diagnostics),
            codes=_codes(objective.diagnostics),
            field_paths=_field_paths(objective.diagnostics),
        )
        return build_pipeline_failure_response(
            status=objective.status,
            errors=objective.diagnostics,
            data_timestamp=timestamp,
            assumptions=cost_assumptions,
        )
    _emit(
        request_id,
        "stage_completed",
        started,
        stage="objective_agreement",
        status="OK",
        error_count=0,
        codes=[],
        field_paths=[],
    )

    # §4.0 rule 1 outranks every later rule: a request that contradicts itself
    # is refused as input before normalization can fail on data or a matrix.
    constraints = (
        constraints_from_objective(result.user_objective) or parsed.constraints
    )
    started = time.perf_counter()
    conflicts = exclusion_conflicts(
        constraints,
        tolerance=to_decimal(
            result.calculation_config.numerical_tolerances.constraint
        ),
        field_path=(
            "structured_constraints"
            if result.user_objective.structured_constraints
            else "text"
        ),
    )
    if conflicts:
        _emit(
            request_id,
            "stage_completed",
            started,
            stage="feasibility",
            status="INPUT_ERROR",
            constraint_count=len(constraints),
            violation_count=0,
            unknown_count=0,
            error_count=len(conflicts),
            codes=_codes(conflicts),
            field_paths=_field_paths(conflicts),
        )
        return build_pipeline_failure_response(
            status="INPUT_ERROR",
            errors=conflicts,
            data_timestamp=timestamp,
            assumptions=cost_assumptions,
        )

    moment = now if now is not None else datetime.now(UTC)
    if moment.tzinfo is None or moment.utcoffset() is None:
        # A naive clock would break every timestamp comparison downstream, so it
        # is rejected here instead of being passed to normalization.
        _emit(
            request_id,
            "stage_completed",
            started,
            stage="normalization",
            status="INPUT_ERROR",
            error_count=1,
            codes=[ErrorCode.INVALID_CLOCK.value],
            field_paths=[],
        )
        return build_pipeline_failure_response(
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

    started = time.perf_counter()
    normalized = normalize(result, now=moment)
    if isinstance(normalized, PipelineFailure):
        _emit(
            request_id,
            "stage_completed",
            started,
            stage="normalization",
            status=normalized.status,
            warning_count=len(normalized.warnings),
            error_count=len(normalized.diagnostics),
            codes=_codes(normalized.diagnostics),
            field_paths=_field_paths(normalized.diagnostics),
        )
        return build_pipeline_failure_response(
            status=normalized.status,
            errors=normalized.diagnostics,
            data_timestamp=timestamp,
            assumptions=cost_assumptions,
            warnings=normalized.warnings,
        )
    _emit(
        request_id,
        "stage_completed",
        started,
        stage="normalization",
        status="OK",
        assumption_count=len(normalized.assumptions),
        warning_count=len(normalized.warnings),
        error_count=0,
        codes=_codes(normalized.warnings),
        field_paths=_field_paths(normalized.warnings),
    )
    warnings_sink.extend(normalized.warnings)
    resolved = normalized.inputs

    context = build_context(
        normalized.portfolio,
        resolved,
        covariance=normalized.covariance,
    )
    started = time.perf_counter()
    report = assess_feasibility(constraints, context)
    feasibility_status = (
        "INFEASIBLE"
        if report.violations
        else "DATA_INSUFFICIENT"
        if report.unknowns
        else "OK"
    )
    feasibility_errors = (
        report.diagnostics() if report.violations or report.unknowns else ()
    )
    _emit(
        request_id,
        "stage_completed",
        started,
        stage="feasibility",
        status=feasibility_status,
        constraint_count=len(constraints),
        violation_count=len(report.violations),
        unknown_count=len(report.unknowns),
        error_count=len(feasibility_errors),
        codes=_codes(feasibility_errors),
        field_paths=_field_paths(feasibility_errors),
    )
    if report.violations or report.unknowns:
        # §4.0: a proven contradiction (rule 2) outranks a constraint that
        # cannot be evaluated (rule 3), so violations decide the status first.
        return build_pipeline_failure_response(
            status=feasibility_status,
            errors=report.diagnostics(),
            data_timestamp=timestamp,
            assumptions=normalized.assumptions,
            warnings=normalized.warnings,
            proposal=propose(constraints, context),
        )

    return _propose(
        normalized,
        resolved,
        constraints,
        context,
        data_timestamp=timestamp,
        assumptions=normalized.assumptions,
        warnings=normalized.warnings,
        warnings_sink=warnings_sink,
        objective=objective,
        request_id=request_id,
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
    warnings_sink: list[Diagnostic],
    objective: ObjectiveType,
    request_id: str,
) -> dict[str, object]:
    """Solve, round, recheck, and answer — or say why no answer is owed."""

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

    started = time.perf_counter()
    outcome = verify_with_repair(normalized, result, constraints, resolve)
    if isinstance(outcome, PipelineFailure):
        _emit(
            request_id,
            "stage_completed",
            started,
            stage="verification",
            status=outcome.status,
            trade_count=0,
            check_count=0,
            repair_count=0,
            error_count=len(outcome.diagnostics),
            codes=_codes(outcome.diagnostics),
            field_paths=_field_paths(outcome.diagnostics),
        )
        # An INFEASIBLE verdict owes §4.8 an object even when the analytic
        # search finds nothing to relax: a solver can prove limits clash where
        # no single constraint look contradicts the data.
        return build_pipeline_failure_response(
            status=outcome.status,
            errors=outcome.diagnostics,
            data_timestamp=data_timestamp,
            assumptions=assumptions,
            warnings=warnings,
            proposal=(
                propose(constraints, context) or propose_unlocated(constraints)
                if outcome.status == "INFEASIBLE"
                else None
            ),
        )
    if isinstance(outcome, RepairAbandoned):
        _emit(
            request_id,
            "stage_completed",
            started,
            stage="verification",
            status=outcome.failure.status,
            trade_count=0,
            check_count=0,
            repair_count=0,
            error_count=len(outcome.failure.diagnostics),
            codes=_codes(outcome.failure.diagnostics),
            field_paths=_field_paths(outcome.failure.diagnostics),
        )
        return build_pipeline_failure_response(
            status=outcome.failure.status,
            errors=outcome.failure.diagnostics,
            data_timestamp=data_timestamp,
            assumptions=assumptions,
            warnings=warnings,
            proposal=outcome.proposal,
        )
    assert isinstance(outcome, VerifiedProposal), outcome
    repaired = (
        " One stated limit was tightened by the amount the rounded book "
        "overshot it and the target was solved again, which is what the "
        "compliance check requires before a proposal may be issued."
        if outcome.repairs
        else ""
    )
    _emit(
        request_id,
        "stage_completed",
        started,
        stage="verification",
        status="OK",
        trade_count=len(outcome.rounded.trades),
        check_count=len(outcome.report.checks),
        repair_count=outcome.repairs,
        error_count=0,
        codes=[],
        field_paths=[],
    )
    started = time.perf_counter()
    analysis = analyse(
        pre_trade_book(normalized.portfolio),
        post_trade_book(outcome.book),
        build_inputs(normalized, result),
    )
    warnings_sink.extend(analysis.diagnostics)
    gains = realized_gain_loss(result, outcome.rounded)
    warnings_sink.extend(gains.warnings)
    execution = execution_plan(result, outcome.rounded)
    all_warnings = canonical_diagnostics(
        (*warnings, *analysis.diagnostics, *gains.warnings)
    )
    response = build_ok_response(
        trades=outcome.rounded.trades,
        report=outcome.report,
        data_timestamp=data_timestamp,
        assumptions=assumptions,
        warnings=all_warnings,
        rounding=result.calculation_config.rounding,
        analysis=analysis,
        gains=gains,
        execution=execution,
        objective=objective.value,
        note=repaired,
    )
    _emit(
        request_id,
        "stage_completed",
        started,
        stage="analysis",
        status="OK",
        metric_count=len(analysis.metrics.values),
        sector_count=len(analysis.sectors.rows),
        factor_count=len(analysis.factors.rows),
        lot_count=len(gains.lots),
        order_count=len(execution.order_sequence),
        warning_count=len(all_warnings),
        codes=_codes(all_warnings),
        field_paths=_field_paths(all_warnings),
    )
    return response


def run_preflight(
    *,
    portfolio_state: object,
    market_data: object,
    user_objective: object,
    calculation_config: object,
    now: datetime | None = None,
    request_id: str | None = None,
) -> dict[str, object]:
    """Validate and normalize one request without solving or proposing trades.

    This is the ``--check-only`` preflight: boundary validation, then
    normalization (freshness, reported-weight reconciliation, risk derivation,
    and covariance-structure checks). It deliberately stops there — objective
    text is not parsed, feasibility is not assessed, nothing is solved or
    verified, and no analysis is computed — so a successful report means the
    input files are structurally valid and normalizable, not that a proposal
    exists. Stage records share one request id and carry counts, codes, and
    field paths only, never input values.
    """

    active_request_id = request_id or new_request_id()
    started = time.perf_counter()
    try:
        result = validate_inputs(
            portfolio_state=portfolio_state,
            market_data=market_data,
            user_objective=user_objective,
            calculation_config=calculation_config,
        )
    except (TypeError, ValueError) as error:
        _emit(
            active_request_id,
            "stage_completed",
            started,
            stage="validation",
            status="OUTPUT_VALIDATION_FAILED",
            error_count=1,
            error_class=type(error).__name__,
        )
        return build_check_report(
            status="OUTPUT_VALIDATION_FAILED",
            data_timestamp=None,
            errors=(
                Diagnostic(
                    code=ErrorCode.OUTPUT_VALIDATION_FAILED,
                    message=(
                        "validation: a stage raised "
                        f"{type(error).__name__}; no result is available and "
                        "no trades are proposed"
                    ),
                    field_path=None,
                ),
            ),
        )
    if isinstance(result, InputError):
        _emit(
            active_request_id,
            "stage_completed",
            started,
            stage="validation",
            status="INPUT_ERROR",
            document_count=4,
            error_count=len(result.errors),
            codes=_codes(result.errors),
            field_paths=_field_paths(result.errors),
        )
        return build_check_report(
            status="INPUT_ERROR",
            data_timestamp=None,
            errors=result.errors,
        )

    timestamp = earliest_timestamp(
        result.portfolio_state.as_of, result.market_data.as_of
    )
    cost_assumptions = _cost_assumptions(result.calculation_config)
    _emit(
        active_request_id,
        "stage_completed",
        started,
        stage="validation",
        status="OK",
        document_count=4,
        error_count=0,
        codes=[],
        field_paths=[],
    )

    moment = now if now is not None else datetime.now(UTC)
    if moment.tzinfo is None or moment.utcoffset() is None:
        _emit(
            active_request_id,
            "stage_completed",
            started,
            stage="normalization",
            status="INPUT_ERROR",
            error_count=1,
            codes=[ErrorCode.INVALID_CLOCK.value],
            field_paths=[],
        )
        return build_check_report(
            status="INPUT_ERROR",
            data_timestamp=timestamp,
            assumptions=cost_assumptions,
            errors=(
                Diagnostic(
                    code=ErrorCode.INVALID_CLOCK,
                    message="now must be timezone-aware",
                    field_path=None,
                ),
            ),
        )

    started = time.perf_counter()
    try:
        normalized = normalize(result, now=moment)
    except ArithmeticError as error:
        _emit(
            active_request_id,
            "stage_failed",
            started,
            stage="exception_mapping",
            status="NUMERICAL_ERROR",
            error_class=type(error).__name__,
        )
        return build_check_report(
            status="NUMERICAL_ERROR",
            data_timestamp=timestamp,
            assumptions=cost_assumptions,
            errors=(
                Diagnostic(
                    code=ErrorCode.METRIC_NOT_FINITE,
                    message=(
                        "numerical processing: a stage raised "
                        f"{type(error).__name__}; no result is available and "
                        "no trades are proposed"
                    ),
                    field_path=None,
                ),
            ),
        )
    except (TypeError, ValueError) as error:
        _emit(
            active_request_id,
            "stage_failed",
            started,
            stage="exception_mapping",
            status="OUTPUT_VALIDATION_FAILED",
            error_class=type(error).__name__,
        )
        return build_check_report(
            status="OUTPUT_VALIDATION_FAILED",
            data_timestamp=timestamp,
            assumptions=cost_assumptions,
            errors=(
                Diagnostic(
                    code=ErrorCode.OUTPUT_VALIDATION_FAILED,
                    message=(
                        "normalization: a stage raised "
                        f"{type(error).__name__}; no result is available and "
                        "no trades are proposed"
                    ),
                    field_path=None,
                ),
            ),
        )
    if isinstance(normalized, PipelineFailure):
        _emit(
            active_request_id,
            "stage_completed",
            started,
            stage="normalization",
            status=normalized.status,
            warning_count=len(normalized.warnings),
            error_count=len(normalized.diagnostics),
            codes=_codes(normalized.diagnostics),
            field_paths=_field_paths(normalized.diagnostics),
        )
        return build_check_report(
            status=normalized.status,
            data_timestamp=timestamp,
            assumptions=cost_assumptions,
            warnings=normalized.warnings,
            errors=normalized.diagnostics,
        )
    _emit(
        active_request_id,
        "stage_completed",
        started,
        stage="normalization",
        status="OK",
        assumption_count=len(normalized.assumptions),
        warning_count=len(normalized.warnings),
        error_count=0,
        codes=_codes(normalized.warnings),
        field_paths=_field_paths(normalized.warnings),
    )
    return build_check_report(
        status="OK",
        data_timestamp=timestamp,
        assumptions=normalized.assumptions,
        warnings=normalized.warnings,
    )

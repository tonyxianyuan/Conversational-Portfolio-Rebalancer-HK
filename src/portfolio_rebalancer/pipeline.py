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
from portfolio_rebalancer.normalization import (
    ASSUMPTION_ZERO_COSTS,
    NormalizedState,
    normalize,
)
from portfolio_rebalancer.optimization import build_problem, solve
from portfolio_rebalancer.relaxation import propose, propose_unlocated
from portfolio_rebalancer.serialization import (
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


def _cost_assumptions(config: CalculationConfig) -> tuple[str, ...]:
    """Return the assumption a missing cost configuration implies."""

    if config.transaction_costs is None:
        return (ASSUMPTION_ZERO_COSTS,)
    return ()


def run_pipeline(
    *,
    portfolio_state: object,
    market_data: object,
    user_objective: object,
    calculation_config: object,
    now: datetime | None = None,
) -> dict[str, object]:
    """Run every stage for one request and return the response dictionary."""

    result = validate_inputs(
        portfolio_state=portfolio_state,
        market_data=market_data,
        user_objective=user_objective,
        calculation_config=calculation_config,
    )
    if isinstance(result, InputError):
        return build_input_error_response(result.errors)

    timestamp = earliest_timestamp(
        result.portfolio_state.as_of, result.market_data.as_of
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
        return build_pipeline_failure_response(
            status=parsed.status,
            errors=parsed.diagnostics,
            data_timestamp=timestamp,
            assumptions=cost_assumptions,
        )
    disagreement = check_text_agreement(parsed, result.user_objective)
    if disagreement is not None:
        return build_pipeline_failure_response(
            status=disagreement.status,
            errors=disagreement.diagnostics,
            data_timestamp=timestamp,
            assumptions=cost_assumptions,
        )

    moment = now if now is not None else datetime.now(UTC)
    if moment.tzinfo is None or moment.utcoffset() is None:
        # A naive clock would break every timestamp comparison downstream, so it
        # is rejected here instead of being passed to normalization.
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

    normalized = normalize(result, now=moment)
    if isinstance(normalized, PipelineFailure):
        return build_pipeline_failure_response(
            status=normalized.status,
            errors=normalized.diagnostics,
            data_timestamp=timestamp,
            assumptions=cost_assumptions,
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
        return build_pipeline_failure_response(
            status="INPUT_ERROR",
            errors=conflicts,
            data_timestamp=timestamp,
            assumptions=(*cost_assumptions, *normalized.assumptions),
        )

    report = assess_feasibility(constraints, context)
    if report.violations or report.unknowns:
        # §4.0: a proven contradiction (rule 2) outranks a constraint that
        # cannot be evaluated (rule 3), so violations decide the status first.
        return build_pipeline_failure_response(
            status="INFEASIBLE" if report.violations else "DATA_INSUFFICIENT",
            errors=report.diagnostics(),
            data_timestamp=timestamp,
            assumptions=(*cost_assumptions, *normalized.assumptions),
            proposal=propose(constraints, context),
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
) -> dict[str, object]:
    """Solve, round, recheck, and answer — or say why no answer is owed."""

    if isinstance(objective, PipelineFailure):
        return build_pipeline_failure_response(
            status=objective.status,
            errors=objective.diagnostics,
            data_timestamp=data_timestamp,
            assumptions=assumptions,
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
        return build_pipeline_failure_response(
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
    if isinstance(outcome, RepairAbandoned):
        return build_pipeline_failure_response(
            status=outcome.failure.status,
            errors=outcome.failure.diagnostics,
            data_timestamp=data_timestamp,
            assumptions=assumptions,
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
    analysis = analyse(
        pre_trade_book(normalized.portfolio),
        post_trade_book(outcome.book),
        build_inputs(normalized, result),
    )
    gains = realized_gain_loss(result, outcome.rounded)
    return build_ok_response(
        trades=outcome.rounded.trades,
        report=outcome.report,
        data_timestamp=data_timestamp,
        assumptions=assumptions,
        warnings=canonical_diagnostics(
            (*warnings, *analysis.diagnostics, *gains.warnings)
        ),
        rounding=result.calculation_config.rounding,
        analysis=analysis,
        gains=gains,
        execution=execution_plan(result, outcome.rounded),
        objective=objective.value,
        note=repaired,
    )

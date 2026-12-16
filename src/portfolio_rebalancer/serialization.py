"""Assemble the response envelope and validate it against the output schema."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal
from functools import lru_cache
from importlib.resources import files

from jsonschema import Draft202012Validator, FormatChecker

from portfolio_rebalancer.codes import ErrorCode
from portfolio_rebalancer.discrete import Trade
from portfolio_rebalancer.execution import ExecutionPlan
from portfolio_rebalancer.gains import GainLossSummary, LotRelief
from portfolio_rebalancer.metrics import (
    Analysis,
    FactorRow,
    MetricComparison,
    SectorRow,
)
from portfolio_rebalancer.models import (
    ConstraintUnit,
    Diagnostic,
    Rounding,
    canonical_diagnostics,
)
from portfolio_rebalancer.money import round_measured
from portfolio_rebalancer.relaxation import Relaxation, RelaxationProposal
from portfolio_rebalancer.verification import Check, ComplianceReport

_SCHEMA_BUNDLE = files("portfolio_rebalancer.schemas")
RESPONSE_SCHEMA_NAME = "rebalancing_response.schema.json"
CHECK_REPORT_SCHEMA_NAME = "check_report.schema.json"

# The rationale prints percentages to two decimal places, so that is also the
# precision at which it decides whether anything moved.
_PERCENT_DECIMALS = 2


class ResponseValidationError(ValueError):
    """Raised when an internally assembled response violates its contract.

    ``failures`` holds one ``"<path>: <message>"`` string per schema violation
    so the caller can report where the assembly went wrong instead of printing
    a traceback.
    """

    def __init__(self, failures: Sequence[str]) -> None:
        self.failures = tuple(failures)
        super().__init__("; ".join(self.failures))


def _validator_for(schema_name: str) -> Draft202012Validator:
    # Resources are resolved from the installed package so a built wheel works
    # outside the source tree.
    schema_text = (_SCHEMA_BUNDLE / schema_name).read_text(encoding="utf-8")
    schema = json.loads(schema_text)
    return Draft202012Validator(schema, format_checker=FormatChecker())


@lru_cache(maxsize=1)
def _response_validator() -> Draft202012Validator:
    return _validator_for(RESPONSE_SCHEMA_NAME)


@lru_cache(maxsize=1)
def _check_report_validator() -> Draft202012Validator:
    return _validator_for(CHECK_REPORT_SCHEMA_NAME)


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


def _money(value: Decimal, decimals: int) -> float:
    """Render an HKD amount at the configured decimals, half-up (Agent.md §5)."""

    return float(value.quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP))


def _weight(value: Decimal, decimals: int) -> float:
    """Render a fraction at the configured decimals, half-even (Agent.md §5)."""

    return float(
        value.quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_EVEN)
    )


def _measured(value: float | None, decimals: int) -> float | None:
    """Render a computed number, half-even, keeping ``None`` as the answer.

    The rounding rule itself lives in ``money.round_measured`` so that a stage
    which must decide something about a published statistic applies the same
    arithmetic as the stage that publishes it.
    """

    if value is None:
        return None
    return round_measured(value, decimals)


def _metric_payload(block: MetricComparison, decimals: int) -> dict[str, object]:
    return {
        "pre": _measured(block.pre, decimals),
        "post": _measured(block.post, decimals),
        "delta": _measured(block.delta, decimals),
        "unit": block.unit,
        "method": block.method,
    }


def _factor_payload(row: FactorRow, decimals: int) -> dict[str, object]:
    return {
        "pre": _measured(row.pre, decimals),
        "post": _measured(row.post, decimals),
        "delta": _measured(row.delta, decimals),
        "coverage_pre": _measured(row.coverage_pre, decimals),
        "coverage_post": _measured(row.coverage_post, decimals),
        "method": row.method,
    }


def _lot_payload(row: LotRelief, money_decimals: int) -> dict[str, object]:
    return {
        "ticker": row.ticker,
        "lot_id": row.lot_id,
        "sale_shares": row.sale_shares,
        "proceeds_hkd": _money(row.proceeds_hkd, money_decimals),
        "cost_basis_hkd": _money(row.cost_basis_hkd, money_decimals),
        "realized_gain_loss_hkd": _money(row.realized_gain_loss_hkd, money_decimals),
        "holding_period_days": row.holding_period_days,
    }


def _gain_loss_payload(
    summary: GainLossSummary,
    money_decimals: int,
) -> dict[str, object]:
    return {
        "status": summary.status,
        "lots": [_lot_payload(row, money_decimals) for row in summary.lots],
        "total_realized_gain_loss_hkd": (
            None
            if summary.total_realized_gain_loss_hkd is None
            else _money(summary.total_realized_gain_loss_hkd, money_decimals)
        ),
        # Hong Kong does not tax capital gains on disposals, so this is false by
        # law rather than by configuration, and no tax amount is invented.
        "taxes_applicable": summary.taxes_applicable,
        "assumptions": list(summary.assumptions),
        "warnings": [asdict(warning) for warning in summary.warnings],
    }


def _execution_payload(
    plan: ExecutionPlan,
    money_decimals: int,
    metric_decimals: int,
) -> dict[str, object]:
    return {
        "order_sequence": list(plan.order_sequence),
        "liquidity_flags": [
            {
                "ticker": flag.ticker,
                "flag": flag.flag,
                "average_daily_volume_20d": flag.average_daily_volume_20d,
                "trade_to_adv_ratio": _measured(
                    flag.trade_to_adv_ratio, metric_decimals
                ),
                "reason": flag.reason,
            }
            for flag in plan.liquidity_flags
        ],
        "orders": [
            {
                "ticker": order.ticker,
                "recommended_order_type": order.recommended_order_type,
                "limit_price_hkd": (
                    None
                    if order.limit_price_hkd is None
                    else _money(order.limit_price_hkd, money_decimals)
                ),
                "reason": order.reason,
            }
            for order in plan.orders
        ],
        "human_review_required": plan.human_review_required,
        "execution_disclaimer": plan.execution_disclaimer,
    }


def _trade_payload(
    trade: Trade,
    money_decimals: int,
    weight_decimals: int,
    *,
    has_checks: bool,
) -> dict[str, object]:
    amount = _money(trade.notional_hkd, money_decimals)
    share = (abs(trade.percent_of_portfolio_delta) * 100).quantize(
        Decimal("0.01"), rounding=ROUND_HALF_EVEN
    )
    closing = (
        "lowest-deviation plan that fits the legal lot sizes and satisfies "
        "every stated limit."
        if has_checks
        else "lowest-deviation plan that fits the legal lot sizes; no hard "
        "constraints were stated."
    )
    return {
        "ticker": trade.ticker,
        "action": trade.action,
        "share_count": trade.share_count,
        "notional_hkd": amount,
        "percent_of_portfolio_delta": _weight(
            trade.percent_of_portfolio_delta, weight_decimals
        ),
        "rationale": (
            f"{trade.action} {trade.share_count} {trade.ticker} shares for "
            f"{amount} HKD, {share}% of pre-trade portfolio value, as part of the "
            f"{closing}"
        ),
    }


def _check_payload(
    check: Check,
    money_decimals: int,
    weight_decimals: int,
) -> dict[str, object]:
    if check.unit is ConstraintUnit.HKD:
        decimals, render = money_decimals, _money
    elif check.unit is ConstraintUnit.COUNT:
        # A count of trades is whole; six decimal places would misdescribe it.
        decimals, render = 0, _money
    else:
        decimals, render = weight_decimals, _weight
    return {
        "constraint_id": check.constraint_id,
        "description": check.description,
        "result": check.result,
        "post_trade_value": (
            None
            if check.post_trade_value is None
            else render(check.post_trade_value, decimals)
        ),
        "limit": None if check.limit is None else render(check.limit, decimals),
        "buffer": None if check.buffer is None else render(check.buffer, decimals),
        "unit": None if check.unit is None else check.unit.value,
        "evidence": check.evidence,
        "rechecked_after_rounding": True,
    }


def build_ok_response(
    *,
    trades: Sequence[Trade],
    report: ComplianceReport,
    data_timestamp: datetime | None,
    assumptions: Sequence[str],
    warnings: Sequence[Diagnostic],
    rounding: Rounding,
    analysis: Analysis,
    gains: GainLossSummary,
    execution: ExecutionPlan,
    objective: str | None,
    note: str = "",
) -> dict[str, object]:
    """Assemble the complete ``OK`` envelope around the rounded, rechecked book.

    Every analysis section is required: the metrics, sector and factor blocks,
    the realised gain/loss summary and the execution notes describe the same
    rounded book as the trades and the recheck. An empty object is never
    published for a part that was not computed — an unavailable individual
    figure is ``null`` inside its block with a warning naming the condition,
    while the block itself is always present. Requiring the three analysis
    objects (rather than defaulting them to ``None``) means a caller cannot
    accidentally emit an ``OK`` whose analysis is missing or half-assembled.
    An ``OK`` status is refused unless every check passed, because a proposal
    that is knowingly non-compliant is exactly what §4.6 forbids.

    Warnings are put through the canonical ordering here, so the published
    array is a function of the facts and not of which stage happened to append
    first.
    """

    if not report.all_satisfied:
        raise ValueError("an OK response requires every constraint to have passed")
    response = {
        **_minimal_response(
            status="OK",
            data_timestamp=data_timestamp,
            assumptions=list(assumptions),
            warnings=canonical_diagnostics(warnings),
            errors=None,
            rationale=_ok_rationale(
                trades,
                report,
                analysis=analysis,
                rounding=rounding,
                objective=objective,
            )
            + note,
        ),
        "proposed_trades": [
            _trade_payload(
                trade,
                rounding.money_decimals,
                rounding.weight_decimals,
                has_checks=bool(report.checks),
            )
            for trade in trades
        ],
        "pre_post_metrics": {
            name: _metric_payload(block, rounding.metric_decimals)
            for name, block in analysis.metrics.values.items()
        },
        "sector_exposures_pre_post": [
            {
                "sector": row.sector,
                "pre": _measured(row.pre, rounding.weight_decimals),
                "post": _measured(row.post, rounding.weight_decimals),
                "benchmark": _measured(row.benchmark, rounding.weight_decimals),
                "pre_delta_vs_benchmark": _measured(
                    row.pre_delta_vs_benchmark, rounding.weight_decimals
                ),
                "post_delta_vs_benchmark": _measured(
                    row.post_delta_vs_benchmark, rounding.weight_decimals
                ),
                "delta": _measured(row.delta, rounding.weight_decimals),
            }
            for row in analysis.sectors.rows
        ],
        "factor_exposures": {
            name: _factor_payload(row, rounding.weight_decimals)
            for name, row in analysis.factors.rows.items()
        },
        "realized_gain_loss_summary": _gain_loss_payload(
            gains, rounding.money_decimals
        ),
        "constraint_compliance_check": {
            "all_satisfied": True,
            "rechecked_after_rounding": True,
            "checks": [
                _check_payload(
                    check, rounding.money_decimals, rounding.weight_decimals
                )
                for check in report.checks
            ],
        },
        "execution_notes": _execution_payload(
            execution, rounding.money_decimals, rounding.metric_decimals
        ),
    }
    return response


def _percent(value: float, decimals: int) -> float:
    """Round a published decimal to a percentage at ``decimals`` places.

    The prose prints percentages, so it has to decide "did this move?" at the
    precision it prints. Testing the 6-decimal decimal against the 2-decimal
    sentence produced clauses like "volatility rises from 12.16% to 12.16%".
    """

    return round_measured(value * 100.0, decimals)


@dataclass(frozen=True)
class _SectorMove:
    """One sector's move, already printed: what the sentence will say."""

    sector: str
    opening: float
    closing: float


def _largest_sector_move(
    rows: Sequence[SectorRow],
    decimals: int,
) -> _SectorMove | None:
    """The sector whose printed percentage moved most, or ``None`` if none did.

    The ranking uses the printed figures, not the raw weights: 0.1001 to 0.1203
    and 0.0 to 0.0202 both print as a 2.02-point move, and ranking on the raw
    difference would pick whichever floated higher while the sentence showed
    two equal moves. The difference is taken in whole hundredths of a point, so
    12.03 - 10.01 and 2.02 - 0.00 are the same integer and a real tie stays a
    tie instead of becoming 2.0199999999999996. Ties go to the alphabetically
    first sector, so the same book always yields the same sentence.
    """

    moves: list[tuple[int, str, float, float]] = []
    for row in rows:
        before = _measured(row.pre, decimals)
        after = _measured(row.post, decimals)
        if before is None or after is None:
            continue
        opening = _percent(before, _PERCENT_DECIMALS)
        closing = _percent(after, _PERCENT_DECIMALS)
        moved = abs(round(closing * 100) - round(opening * 100))
        if moved == 0:
            continue
        moves.append((moved, row.sector, opening, closing))
    if not moves:
        return None
    moves.sort(key=lambda item: (-item[0], item[1]))
    _, sector, opening, closing = moves[0]
    return _SectorMove(sector=sector, opening=opening, closing=closing)


def _exposure_clause(analysis: Analysis | None, rounding: Rounding) -> str:
    """Name the risk and exposure moves, or say which were unchanged.

    ``Agent.md`` §4.9 requires the material exposure change in the paragraph; a
    reader should not have to diff two objects to find it. Every figure quoted
    is one the response already publishes, rounded to the two decimal places
    the sentence actually prints, so the clause cannot announce a move that its
    own numbers contradict - and "unchanged" is only ever said about a figure
    that was actually computed. A volatility the response publishes as null is
    absent, not steady.
    """

    if analysis is None:
        return ""
    clauses: list[str] = []
    measured: list[str] = []
    volatility = analysis.metrics.values.get("volatility")
    if volatility is not None:
        before = _measured(volatility.pre, rounding.metric_decimals)
        after = _measured(volatility.post, rounding.metric_decimals)
        if before is not None and after is not None:
            measured.append("derived annual volatility")
            opening = _percent(before, _PERCENT_DECIMALS)
            closing = _percent(after, _PERCENT_DECIMALS)
            if opening != closing:
                direction = "rises" if closing > opening else "falls"
                clauses.append(
                    f"derived annual volatility {direction} from "
                    f"{opening:.2f}% to {closing:.2f}%"
                )
    if analysis.sectors.rows:
        measured.append("the sector mix")
    sector = _largest_sector_move(analysis.sectors.rows, rounding.weight_decimals)
    if sector is not None:
        clauses.append(
            f"the largest sector move is {sector.sector} from "
            f"{sector.opening:.2f}% to {sector.closing:.2f}% of value"
        )
    if not clauses:
        if not measured:
            return ""
        return (
            f" After rounding, {' and '.join(measured)} "
            f"{'is' if len(measured) == 1 else 'are'} unchanged at the "
            "precision this sentence prints."
        )
    if len(clauses) == 1:
        return f" After rounding, {clauses[0]}."
    return f" After rounding, {clauses[0]} and {clauses[1]}."


def _ok_rationale(
    trades: Sequence[Trade],
    report: ComplianceReport,
    *,
    analysis: Analysis | None = None,
    rounding: Rounding,
    objective: str | None = None,
) -> str:
    """One paragraph stating what was done and what is not being claimed.

    ``Agent.md`` §4.9 fixes the contents: the objective, the rounded trades,
    the material risk and exposure change, the compliance result, and the tax
    and data limits. Each clause is derived; a clause with nothing to say is
    dropped rather than padded with a claim the arithmetic does not support.
    """

    stated = f"The stated objective is {objective}. " if objective else ""
    if trades:
        gestures = "; ".join(
            f"{trade.action} {trade.share_count} {trade.ticker}" for trade in trades
        )
        move = f"The rounded plan is to {gestures}"
        if report.checks:
            # A SELL may clear the odd lot the position already carries, so the
            # lot rule is not "every instruction is a whole number of board lots".
            sizing = (
                " Each side is sized in whole board lots, with a SELL also able to "
                "clear the odd lot the position already carries, so every "
                "instruction fits the position as closely as a legal lot allows, "
                f"and the book stays inside all {len(report.checks)} stated "
                "limit(s) after rounding, which the compliance check re-derives "
                "from the rounded shares rather than from the continuous target."
            )
        else:
            sizing = (
                " Each side is sized in whole board lots, with a SELL also able to "
                "clear the odd lot the position already carries, so every "
                "instruction fits the position as closely as a legal lot allows; "
                "no hard constraints were stated, so no limit was evaluated and "
                "the rounded book is re-derived from its shares before the "
                "proposal is issued."
            )
    else:
        move = "No trade improves the post-trade book over the current holdings"
        if report.checks:
            sizing = (
                f" The book stays inside all {len(report.checks)} stated limit(s) "
                "after rounding, which the compliance check re-derives from the "
                "current holdings rather than from a target."
            )
        else:
            sizing = (
                " No hard constraints were stated, so no limit was evaluated and "
                "the current holdings are re-derived from their shares."
            )
    return (
        f"{stated}{move}.{sizing}"
        f"{_exposure_clause(analysis, rounding)}"
        " These are decision support only: no order was sent and a human must "
        "review the list before acting on it. Hong Kong does not tax capital "
        "gains, so no tax amount is modelled, and no performance is promised."
    )


def build_pipeline_failure_response(
    *,
    status: str,
    errors: Sequence[Diagnostic],
    data_timestamp: datetime | None,
    assumptions: Sequence[str] = (),
    warnings: Sequence[Diagnostic] = (),
    proposal: RelaxationProposal | None = None,
) -> dict[str, object]:
    """Build a non-OK response for a normalization, numerical, or feasibility stop.

    Assumptions still belong on a failure: a caller who receives an error may
    retry, and the cost assumption must not quietly disappear between the two
    responses. ``warnings`` produced by stages that already ran are kept for the
    same reason: a stale-data or reported-weight warning stays a fact about the
    request even when a later stage stops it. A warning whose condition the
    errors already carry is dropped so one missing datum is not reported in both
    channels. ``proposal`` is only ever set for ``INFEASIBLE``, which §4.8 makes
    the one status that explains how to proceed.
    """

    if not errors:
        raise ValueError("pipeline failures require at least one diagnostic")
    error_codes = {item.code for item in errors}
    kept_warnings = [
        item for item in warnings if item.code not in error_codes
    ]
    return _minimal_response(
        status=status,
        data_timestamp=data_timestamp,
        assumptions=list(assumptions),
        warnings=canonical_diagnostics(kept_warnings),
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


def build_check_report(
    *,
    status: str,
    data_timestamp: datetime | None,
    assumptions: Sequence[str] = (),
    warnings: Sequence[Diagnostic] = (),
    errors: Sequence[Diagnostic] | None = None,
) -> dict[str, object]:
    """Assemble a ``--check-only`` preflight report without any proposal.

    ``status`` is ``OK`` only when boundary validation and normalization both
    passed. The report never carries trades; its status describes the input
    files, not a rebalancing plan, and no solver has run.
    """

    if status == "OK":
        if errors is not None:
            raise ValueError("an OK check report cannot carry errors")
    elif not errors:
        raise ValueError("a non-OK check report requires at least one diagnostic")
    return {
        "mode": "check_only",
        "status": status,
        "data_timestamp": _timestamp(data_timestamp),
        "assumptions": list(assumptions),
        "warnings": [asdict(item) for item in canonical_diagnostics(warnings)],
        "errors": None if errors is None else [asdict(item) for item in errors],
        "proposed_trades": [],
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


def _serialize_against(
    validator: Draft202012Validator,
    payload: Mapping[str, object],
) -> str:
    validation_errors = list(validator.iter_errors(payload))
    if validation_errors:
        raise ResponseValidationError(
            [
                f"{'/'.join(str(part) for part in error.absolute_path) or '$'}: "
                f"{error.message}"
                for error in validation_errors
            ]
        )
    return json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def serialize_response(response: Mapping[str, object]) -> str:
    """Validate a response against the public schema and serialize it as JSON."""

    return _serialize_against(_response_validator(), response)


def serialize_check_report(report: Mapping[str, object]) -> str:
    """Validate a preflight report against its schema and serialize it as JSON."""

    return _serialize_against(_check_report_validator(), report)

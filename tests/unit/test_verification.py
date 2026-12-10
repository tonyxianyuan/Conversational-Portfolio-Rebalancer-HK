"""P3.3: the recheck, and what happens when it fails.

The point of this stage is that it does not believe anything upstream, so the
tests here never accept the optimizer's or the allocator's word: the post-trade
book is recomputed in the test as well, and the numbers the checks report are
compared with the test's own arithmetic. The repair loop is then exercised on
both paths — a second, tighter attempt that is accepted, and the bounded give-up
that must arrive with an empty trade list and a proposal instead of trades
nobody agreed to.
"""

import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np

from portfolio_rebalancer.codes import ErrorCode
from portfolio_rebalancer.constraints import ParsedConstraint
from portfolio_rebalancer.discrete import RoundedPortfolio, allocate
from portfolio_rebalancer.models import (
    ConstraintUnit,
    Diagnostic,
    ObjectiveType,
    PipelineFailure,
)
from portfolio_rebalancer.normalization import NormalizedState, normalize
from portfolio_rebalancer.optimization import ContinuousSolution
from portfolio_rebalancer.validation import ValidatedInputs, validate_inputs
from portfolio_rebalancer.verification import (
    ComplianceReport,
    RepairAbandoned,
    VerifiedProposal,
    post_trade_state,
    verify,
    verify_with_repair,
)

ROOT = Path(__file__).resolve().parents[2]
VALID_DIR = ROOT / "examples" / "valid_minimal"
NOW = datetime(2026, 11, 27, 21, 0, tzinfo=UTC)


def _document(name: str) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((VALID_DIR / name).read_text(encoding="utf-8"))
    return loaded


def _state(*, benchmark: bool = False) -> tuple[NormalizedState, ValidatedInputs]:
    portfolio = _document("portfolio_state.json")
    if not benchmark:
        del portfolio["benchmark"]
    validated = validate_inputs(
        portfolio,
        _document("market_data.json"),
        _document("user_objective.json"),
        _document("calculation_config.json"),
    )
    assert isinstance(validated, ValidatedInputs), validated
    state = normalize(validated, now=NOW)
    assert isinstance(state, NormalizedState), state
    return state, validated


def _target(state: NormalizedState, weights: list[float]) -> ContinuousSolution:
    return ContinuousSolution(
        objective=ObjectiveType.MINIMIZE_VOLATILITY,
        tickers=state.portfolio.universe.tickers,
        weights=np.array(weights, dtype=np.float64),
        cash_weight=1.0 - sum(weights),
        solver="CLARABEL",
        method="test",
    )


def _allocate(
    state: NormalizedState,
    validated: ValidatedInputs,
    weights: list[float],
    constraints: list[ParsedConstraint] | None = None,
) -> RoundedPortfolio:
    outcome = allocate(
        state, validated, _target(state, weights), constraints or []
    )
    assert isinstance(outcome, RoundedPortfolio), outcome
    return outcome


def _constraint(
    identifier: str,
    constraint_type: str,
    value: str,
    target: str | None = None,
    unit: ConstraintUnit = ConstraintUnit.DECIMAL,
) -> ParsedConstraint:
    return ParsedConstraint(
        id=identifier,
        type=constraint_type,  # type: ignore[arg-type]
        target=target,
        value=Decimal(value),
        unit=unit,
        source_text="test clause",
    )


def _price(validated: ValidatedInputs, ticker: str) -> Decimal:
    asset = next(a for a in validated.market_data.assets if a.ticker == ticker)
    return Decimal(str(asset.price_hkd))


def test_the_recomputed_book_matches_the_trade_list() -> None:
    """Every share and every dollar in the recheck traces back to a trade."""

    state, validated = _state()
    rounded = _allocate(state, validated, [0.45, 0.45, 0.10])
    rebuilt = post_trade_state(validated, rounded)
    assert not isinstance(rebuilt, PipelineFailure), rebuilt

    before = {p.ticker: p.shares for p in state.portfolio.positions}
    for trade in rounded.trades:
        moved = trade.share_count if trade.action == "BUY" else -trade.share_count
        assert trade.notional_hkd == _price(validated, trade.ticker) * trade.share_count
        before[trade.ticker] = before.get(trade.ticker, 0) + moved
    assert rebuilt.shares == tuple(before[ticker] for ticker in rebuilt.tickers)

    held = sum(
        (
            _price(validated, ticker) * shares
            for ticker, shares in zip(
                rebuilt.tickers, rebuilt.shares, strict=True
            )
        ),
        Decimal(0),
    )
    assert rebuilt.nav_hkd == held + rebuilt.cash_hkd
    assert rebuilt.nav_hkd == rounded.nav_hkd
    assert abs(
        sum(rebuilt.weights.values(), Decimal(0)) + rebuilt.cash_weight - 1
    ) < Decimal("1e-15")


def test_a_doctored_total_value_is_refused() -> None:
    """The allocator's own figure is a claim, and the recheck tests the claim."""

    state, validated = _state()
    rounded = _allocate(state, validated, [0.45, 0.45, 0.10])
    doctored = RoundedPortfolio(
        tickers=rounded.tickers,
        shares=rounded.shares,
        cash_hkd=rounded.cash_hkd,
        nav_hkd=rounded.nav_hkd + 1,
        fees_hkd=rounded.fees_hkd,
        trades=rounded.trades,
    )

    outcome = post_trade_state(validated, doctored)

    assert isinstance(outcome, PipelineFailure)
    assert outcome.status == "NUMERICAL_ERROR"
    assert outcome.diagnostics[0].code is ErrorCode.BUDGET_IDENTITY_VIOLATED


def test_a_limit_the_allocator_never_saw_is_still_checked() -> None:
    """A constraint the integer program did not receive is not a free pass.

    The book is rounded without the limit, so the only way the recheck can tell
    the truth is to evaluate it itself — and it reports the rounded weight, not
    the continuous target it was asked to approach.
    """

    state, validated = _state()
    rounded = _allocate(state, validated, [0.45, 0.45, 0.10])
    limits = [_constraint("C1", "MAX_POSITION_WEIGHT", "0.45", target="BBB")]

    report = verify(state, validated, limits, rounded)
    assert isinstance(report, ComplianceReport), report
    check = report.checks[0]

    held = next(
        shares
        for ticker, shares in zip(rounded.tickers, rounded.shares, strict=True)
        if ticker == "BBB"
    )
    expected = _price(validated, "BBB") * held / rounded.nav_hkd
    assert check.result == "FAIL"
    assert check.post_trade_value == expected
    assert check.limit == Decimal("0.45")
    assert check.buffer == check.limit - expected
    assert abs(check.post_trade_value - Decimal("0.4882053969934945")) < Decimal(
        "1e-15"
    )
    assert report.all_satisfied is False


def test_checks_come_back_in_canonical_order() -> None:
    state, validated = _state()
    rounded = _allocate(state, validated, [0.45, 0.45, 0.10])
    limits = [
        _constraint("C10", "MAX_CASH_WEIGHT", "0.90"),
        _constraint("C2", "MAX_CASH_WEIGHT", "0.90"),
        _constraint("C1", "MIN_CASH_WEIGHT", "0.0"),
    ]

    report = verify(state, validated, limits, rounded)

    assert isinstance(report, ComplianceReport), report
    assert [check.constraint_id for check in report.checks] == ["C1", "C2", "C10"]
    assert report.all_satisfied is True


def test_a_check_without_its_data_is_unknown_and_not_zero() -> None:
    """No benchmark means no active weight — and zero is a number, not a blank."""

    state, validated = _state()
    rounded = _allocate(state, validated, [0.45, 0.45, 0.10])
    limits = [_constraint("C1", "MAX_SECTOR_ACTIVE_WEIGHT", "0.05", target="tech")]

    report = verify(state, validated, limits, rounded)

    assert isinstance(report, ComplianceReport), report
    check = report.checks[0]
    assert check.result == "UNKNOWN"
    assert check.post_trade_value is None
    assert report.all_satisfied is False
    assert [item.code for item in report.unknown_diagnostics()] == [
        ErrorCode.CHECK_NOT_RECHECKABLE
    ]


def test_a_tighter_second_attempt_is_accepted() -> None:
    """The repair asks for a less demanding target, and the second book is kept.

    Both books are prepared rather than solved, because the allocator already
    enforces every linear limit at lot level — a post-rounding failure of those
    is not constructible on this fixture. What is under test here is the loop:
    one attempt, a strictly tighter limit, and the acceptance of what came back.
    """

    state, validated = _state()
    asked: list[Decimal] = []

    def resolve(
        candidate: tuple[ParsedConstraint, ...],
    ) -> RoundedPortfolio | PipelineFailure:
        limit = candidate[0].value
        assert limit is not None
        asked.append(limit)
        weights = [0.60, 0.20, 0.20] if limit >= Decimal("0.55") else [0.40, 0.30, 0.20]
        return _allocate(state, validated, weights)

    outcome = verify_with_repair(
        state,
        validated,
        [_constraint("C1", "MAX_POSITION_WEIGHT", "0.55", target="AAA")],
        resolve,
    )

    assert isinstance(outcome, VerifiedProposal), outcome
    assert outcome.repairs == 1
    assert outcome.report.all_satisfied is True

    # One attempt, and the retry was asked for exactly the stated limit less the
    # overshoot it just measured: enough to leave room, not a different request.
    overshoot = post_trade_state(
        validated, _allocate(state, validated, [0.60, 0.20, 0.20])
    )
    assert not isinstance(overshoot, PipelineFailure)
    assert asked == [
        Decimal("0.55"),
        Decimal("0.55")
        - (overshoot.weight("AAA") - Decimal("0.55"))
        - Decimal("0.000001"),
    ]


def test_a_give_up_reports_infeasible_with_no_trades_and_a_proposal() -> None:
    """A realised-gain cap cannot be met by asking the target to be cheaper.

    The limit is not on the continuous program, so tightening it leaves the
    rounded book unchanged; the attempt is spent and the verdict is INFEASIBLE
    with a proposal naming the value the book actually reached. No trade list
    travels with it, because the book that failed is not the user's answer.
    """

    state, validated = _state()

    def resolve(
        candidate: tuple[ParsedConstraint, ...],
    ) -> RoundedPortfolio | PipelineFailure:
        return _allocate(state, validated, [0.0, 0.45, 0.45])

    outcome = verify_with_repair(
        state,
        validated,
        [
            _constraint(
                "C1",
                "MAX_REALIZED_GAIN_HKD",
                "1000",
                unit=ConstraintUnit.HKD,
            )
        ],
        resolve,
    )

    assert isinstance(outcome, RepairAbandoned), outcome
    assert outcome.failure.status == "INFEASIBLE"
    assert outcome.failure.diagnostics[0].code is ErrorCode.CONSTRAINTS_INFEASIBLE
    proposal = outcome.proposal
    assert proposal is not None
    assert proposal.infeasible_constraint_ids == ("C1",)
    assert proposal.requires_user_approval is True
    relaxation = proposal.relaxations[0]
    assert relaxation.original_limit == Decimal("1000")
    assert relaxation.proposed_limit == Decimal("2000.01")
    assert relaxation.unit is ConstraintUnit.HKD


def test_a_check_that_cannot_be_rechecked_is_data_insufficient() -> None:
    """Rule 3, not rule 2: nothing contradicted itself, data was missing."""

    state, validated = _state()

    def resolve(
        candidate: tuple[ParsedConstraint, ...],
    ) -> RoundedPortfolio | PipelineFailure:
        return _allocate(state, validated, [0.45, 0.45, 0.10])

    outcome = verify_with_repair(
        state,
        validated,
        [_constraint("C1", "MAX_SECTOR_ACTIVE_WEIGHT", "0.05", target="tech")],
        resolve,
    )

    assert isinstance(outcome, RepairAbandoned), outcome
    assert outcome.failure.status == "DATA_INSUFFICIENT"
    assert outcome.failure.diagnostics[0].code is ErrorCode.CHECK_NOT_RECHECKABLE
    assert outcome.proposal is None


def test_a_failing_resolve_is_returned_untouched() -> None:
    state, validated = _state()

    def resolve(
        candidate: tuple[ParsedConstraint, ...],
    ) -> RoundedPortfolio | PipelineFailure:
        return PipelineFailure(
            status="INFEASIBLE",
            diagnostics=(
                Diagnostic(
                    code=ErrorCode.CONSTRAINTS_INFEASIBLE,
                    message="the integer program found no legal lot combination",
                    field_path="structured_constraints",
                ),
            ),
        )

    outcome = verify_with_repair(state, validated, [], resolve)

    assert isinstance(outcome, PipelineFailure)
    assert outcome.status == "INFEASIBLE"

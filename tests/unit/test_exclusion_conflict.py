"""An exclusion plus a positive floor on the same ticker is refused as input.

``EXCLUDE_TICKER`` fixes a weight at zero, so a floor above zero on that ticker
cannot hold in any portfolio. §4.0 rule 1 ranks a self-contradictory request
above mutually contradictory hard constraints, so this is ``INPUT_ERROR`` with no
relaxation proposal: the request is what needs restating, not one of its limits.
"""

import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from portfolio_rebalancer.api import run_from_files
from portfolio_rebalancer.codes import ErrorCode
from portfolio_rebalancer.constraints import ParsedConstraint
from portfolio_rebalancer.feasibility import (
    FeasibilityContext,
    assess_feasibility,
    exclusion_conflicts,
)
from portfolio_rebalancer.models import ConstraintUnit

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = ROOT / "examples"
NOW = datetime(2026, 11, 27, 21, 0, tzinfo=UTC)
TOLERANCE = Decimal("0.000001")
INPUT_FILENAMES = (
    "portfolio_state.json",
    "market_data.json",
    "user_objective.json",
    "calculation_config.json",
)



def _errors(response: dict[str, object]) -> list[dict[str, object]]:
    errors = response["errors"]
    assert isinstance(errors, list)
    return [error for error in errors if isinstance(error, dict)]


def _codes(response: dict[str, object]) -> list[str]:
    return [str(error["code"]) for error in _errors(response)]


def _constraint(
    identifier: str,
    constraint_type: str,
    target: str | None,
    value: str | None,
) -> ParsedConstraint:
    return ParsedConstraint(
        id=identifier,
        type=constraint_type,  # type: ignore[arg-type]
        target=target,
        value=None if value is None else Decimal(value),
        unit=None if value is None else ConstraintUnit.DECIMAL,
        source_text=identifier,
    )


def _excluded(ticker: str = "AAA") -> ParsedConstraint:
    return _constraint("C1", "EXCLUDE_TICKER", ticker, None)


# ---------------------------------------------------------------------------
# The rule itself
# ---------------------------------------------------------------------------


def test_a_floor_above_zero_on_an_excluded_ticker_is_a_conflict() -> None:
    conflicts = exclusion_conflicts(
        [_excluded(), _constraint("C2", "MIN_POSITION_WEIGHT", "AAA", "0.20")],
        tolerance=TOLERANCE,
    )

    assert [item.code for item in conflicts] == [
        ErrorCode.CONSTRAINT_SELF_CONTRADICTION
    ]
    message = conflicts[0].message
    assert "C1 excludes AAA" in message
    assert "C2 requires a minimum weight of 0.20" in message
    assert "held at weight 0" in message


@pytest.mark.parametrize(
    "limit",
    [
        _constraint("C2", "MAX_POSITION_WEIGHT", "AAA", "0.50"),
        _constraint("C2", "MIN_POSITION_WEIGHT", "AAA", "0.00"),
        _constraint("C2", "MIN_POSITION_WEIGHT", "AAA", "0.000001"),
    ],
)
def test_zero_weight_satisfies_maxima_and_zero_floors(
    limit: ParsedConstraint,
) -> None:
    # A maximum is satisfied by zero, and a floor of exactly the constraint
    # tolerance is met by zero within that tolerance, so neither contradicts.
    assert exclusion_conflicts([_excluded(), limit], tolerance=TOLERANCE) == ()


def test_a_floor_on_another_ticker_is_not_a_conflict() -> None:
    floor = _constraint("C2", "MIN_POSITION_WEIGHT", "BBB", "0.20")

    assert exclusion_conflicts([_excluded(), floor], tolerance=TOLERANCE) == ()


def test_a_floor_without_any_exclusion_is_not_a_conflict() -> None:
    floor = _constraint("C1", "MIN_POSITION_WEIGHT", "AAA", "0.20")

    assert exclusion_conflicts([floor], tolerance=TOLERANCE) == ()


def test_the_tightest_floor_is_the_one_cited() -> None:
    constraints = [
        _excluded(),
        _constraint("C2", "MIN_POSITION_WEIGHT", "AAA", "0.10"),
        _constraint("C3", "MIN_POSITION_WEIGHT", "AAA", "0.30"),
    ]

    conflicts = exclusion_conflicts(constraints, tolerance=TOLERANCE)

    assert len(conflicts) == 1
    assert "C3 requires a minimum weight of 0.30" in conflicts[0].message


def test_each_excluded_ticker_reports_its_own_conflict() -> None:
    constraints = [
        _constraint("C1", "EXCLUDE_TICKER", "AAA", None),
        _constraint("C2", "EXCLUDE_TICKER", "BBB", None),
        _constraint("C3", "MIN_POSITION_WEIGHT", "BBB", "0.10"),
        _constraint("C4", "MIN_POSITION_WEIGHT", "AAA", "0.20"),
    ]

    conflicts = exclusion_conflicts(constraints, tolerance=TOLERANCE)

    assert [item.message.split(" excludes")[0] for item in conflicts] == [
        "user_objective: C1",
        "user_objective: C2",
    ]


def test_the_field_path_comes_from_the_caller() -> None:
    constraints = [
        _excluded(),
        _constraint("C2", "MIN_POSITION_WEIGHT", "AAA", "0.20"),
    ]

    conflicts = exclusion_conflicts(
        constraints,
        tolerance=TOLERANCE,
        field_path="text",
    )

    assert [item.field_path for item in conflicts] == ["text"]


# ---------------------------------------------------------------------------
# Through the pipeline (§4.0 rule 1, not rule 2)
# ---------------------------------------------------------------------------


def _paths(group: str) -> tuple[Path, Path, Path, Path]:
    return tuple(EXAMPLES_DIR / group / name for name in INPUT_FILENAMES)  # type: ignore[return-value]


def _run_with_objective(
    objective: dict[str, object],
    directory: Path,
) -> dict[str, object]:
    paths = list(_paths("valid_minimal"))
    paths[2] = directory / "user_objective.json"
    paths[2].write_text(json.dumps(objective), encoding="utf-8")
    return json.loads(run_from_files(*paths, now=NOW))  # type: ignore[no-any-return]


def test_structured_exclusion_conflict_is_an_input_error(tmp_path: Path) -> None:
    response = _run_with_objective(
        {
            "text": (
                "Maximize the Sharpe ratio, exclude AAA, and keep AAA at least 20%."
            ),
            "objective_type": "MAXIMIZE_SHARPE",
            "structured_constraints": [
                {
                    "id": "C1",
                    "type": "EXCLUDE_TICKER",
                    "target": "AAA",
                    "hard": True,
                    "source_text": "exclude AAA",
                },
                {
                    "id": "C2",
                    "type": "MIN_POSITION_WEIGHT",
                    "target": "AAA",
                    "value": 0.20,
                    "unit": "DECIMAL",
                    "hard": True,
                    "source_text": "keep AAA at least 20%",
                },
            ],
        },
        tmp_path,
    )

    assert response["status"] == "INPUT_ERROR"
    assert _codes(response) == ["CONSTRAINT_SELF_CONTRADICTION"]
    assert _errors(response)[0]["field_path"] == "structured_constraints"
    message = str(_errors(response)[0]["message"])
    assert "C1" in message and "C2" in message
    assert response["proposed_trades"] == []
    # An input error is not an infeasibility, so §4.8 has nothing to propose.
    assert response["constraint_relaxation_proposal"] is None


def test_text_exclusion_conflict_is_an_input_error(tmp_path: Path) -> None:
    # No structured channel: the conflict arrives through the prose alone.
    response = _run_with_objective(
        {
            "text": (
                "Maximize the Sharpe ratio. Exclude AAA and keep AAA at least 20%."
            ),
            "objective_type": "MAXIMIZE_SHARPE",
            "structured_constraints": [],
        },
        tmp_path,
    )

    assert response["status"] == "INPUT_ERROR"
    assert _codes(response) == ["CONSTRAINT_SELF_CONTRADICTION"]
    assert _errors(response)[0]["field_path"] == "text"
    assert response["constraint_relaxation_proposal"] is None


def test_an_exclusion_alone_still_passes_the_boundary_check(tmp_path: Path) -> None:
    # The guard must not fire on a consistent exclusion: AAA is held today, so
    # the request merely asks to sell it, which Phase 3 will price.
    response = _run_with_objective(
        {
            "text": "Maximize the Sharpe ratio and exclude BBB.",
            "objective_type": "MAXIMIZE_SHARPE",
            "structured_constraints": [
                {
                    "id": "C1",
                    "type": "EXCLUDE_TICKER",
                    "target": "BBB",
                    "hard": True,
                    "source_text": "exclude BBB",
                }
            ],
        },
        tmp_path,
    )

    assert response["status"] != "INPUT_ERROR"


# ---------------------------------------------------------------------------
# An exclusion pins the position to zero for every check that needs data
# ---------------------------------------------------------------------------


def _context(
    *,
    betas: dict[str, Decimal] | None = None,
    factor_scores: dict[str, dict[str, float]] | None = None,
) -> FeasibilityContext:
    return FeasibilityContext(
        tickers=("AAA", "BBB", "CCC"),
        weights={
            "AAA": Decimal("0.30"),
            "BBB": Decimal("0.30"),
            "CCC": Decimal("0.30"),
        },
        cash_weight=Decimal("0.10"),
        tolerance=TOLERANCE,
        sectors={
            "AAA": "Technology",
            "BBB": "Health Care",
            "CCC": "Financials",
        },
        betas=betas or {},
        factor_scores=factor_scores or {},
    )


def test_an_exclusion_shrinks_what_a_sector_can_reach() -> None:
    constraints = [
        _excluded(),
        _constraint("C2", "MIN_SECTOR_WEIGHT", "Technology", "0.50"),
    ]

    report = assess_feasibility(constraints, _context())

    assert [violation.message for violation in report.violations] == [
        "sector Technology: minimum weight 0.50 exceeds the 0 its members can "
        "reach together"
    ]
    # The exclusion is part of the evidence: it is why the sector is empty.
    assert set(report.violations[0].constraint_ids) == {"C1", "C2"}


def test_a_sector_floor_the_exclusion_leaves_room_for_passes() -> None:
    constraints = [
        _excluded(),
        _constraint("C2", "MIN_SECTOR_WEIGHT", "Health Care", "0.30"),
    ]

    assert assess_feasibility(constraints, _context()).violations == ()


def test_a_sector_cap_does_not_cite_an_excluded_member_as_holding() -> None:
    # The excluded member contributes nothing, so citing it in "what its members
    # must hold" would name a constraint that is not the problem.
    constraints = [
        _constraint("C1", "EXCLUDE_TICKER", "CCC", None),
        _constraint("C2", "MAX_SECTOR_WEIGHT", "Health Care", "0.10"),
        _constraint("C3", "MIN_POSITION_WEIGHT", "BBB", "0.30"),
    ]

    report = assess_feasibility(constraints, _context())

    assert [violation.constraint_ids for violation in report.violations] == [
        ("C2", "C3")
    ]


def test_a_beta_ceiling_cannot_borrow_exposure_from_an_excluded_name() -> None:
    # AAA is the only low-beta name. With cash capped at 20% the remaining 80%
    # must carry beta 1, so 0.80 is the lowest reachable beta.
    constraints = [
        _excluded(),
        _constraint("C2", "MAX_BETA", None, "0.70"),
        _constraint("C3", "MAX_CASH_WEIGHT", None, "0.20"),
    ]

    report = assess_feasibility(
        constraints,
        _context(
            betas={
                "AAA": Decimal("0.5"),
                "BBB": Decimal("1.0"),
                "CCC": Decimal("1.0"),
            }
        ),
    )

    assert [violation.message for violation in report.violations] == [
        "maximum beta 0.70 is below the lowest beta 0.800 the bounds allow"
    ]


def test_a_factor_floor_cannot_be_met_through_an_excluded_name() -> None:
    constraints = [
        _excluded(),
        _constraint("C2", "MIN_FACTOR_EXPOSURE", "growth", "0.50"),
    ]

    report = assess_feasibility(
        constraints,
        _context(
            factor_scores={
                ticker: {"growth": 0.9 if ticker == "AAA" else 0.1}
                for ticker in ("AAA", "BBB", "CCC")
            }
        ),
    )

    assert [violation.message for violation in report.violations] == [
        "minimum growth exposure 0.50 is above the highest 0.1 the bounds allow"
    ]


def test_a_held_exclusion_becomes_a_forced_trade() -> None:
    # AAA is held at 30%; excluding it makes one trade unavoidable.
    constraints = [
        _excluded(),
        _constraint("C2", "MAX_TRADES", None, "0"),
    ]

    report = assess_feasibility(constraints, _context())

    assert [violation.message for violation in report.violations] == [
        "maximum trade count 0 is below the 1 holdings that already sit outside "
        "their bounds"
    ]


def test_a_held_exclusion_counts_as_forced_turnover() -> None:
    # Selling 30% is 0.30 of one-way turnover, so a 5% budget cannot hold.
    constraints = [
        _excluded(),
        _constraint("C2", "MAX_TURNOVER", None, "0.05"),
    ]

    report = assess_feasibility(constraints, _context())

    assert [violation.message for violation in report.violations] == [
        "maximum turnover 0.05 is below the 0.15 one-way turnover the moved "
        "holdings already require"
    ]


def test_a_sector_floor_blocked_by_an_exclusion_is_infeasible_with_a_relaxation(
    tmp_path: Path,
) -> None:
    response = _run_with_objective(
        {
            "text": (
                "Maximize the Sharpe ratio, exclude AAA, and keep Technology at "
                "least 50%."
            ),
            "objective_type": "MAXIMIZE_SHARPE",
            "structured_constraints": [
                {
                    "id": "C1",
                    "type": "EXCLUDE_TICKER",
                    "target": "AAA",
                    "hard": True,
                    "source_text": "exclude AAA",
                },
                {
                    "id": "C2",
                    "type": "MIN_SECTOR_WEIGHT",
                    "target": "Technology",
                    "value": 0.50,
                    "unit": "DECIMAL",
                    "hard": True,
                    "source_text": "keep Technology at least 50%",
                },
            ],
        },
        tmp_path,
    )

    # This one is a data-dependent contradiction, so it is INFEASIBLE (§4.0 rule
    # 2), with the sector floor offered for relaxation and the exclusion untouched.
    assert response["status"] == "INFEASIBLE"
    assert _codes(response) == ["CONSTRAINTS_INFEASIBLE"]
    proposal = response["constraint_relaxation_proposal"]
    assert isinstance(proposal, dict)
    assert proposal["infeasible_constraint_ids"] == ["C1", "C2"]
    relaxations = proposal["relaxations"]
    assert isinstance(relaxations, list)
    assert [item["constraint_id"] for item in relaxations] == ["C2"]
    assert relaxations[0]["proposed_limit"] == 0.0

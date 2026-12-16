"""Named regression tests for every closed historical finding ID (R/G/X/Y/Z/A).

The IDs are self-contained; the behaviour they pin lives in the versioned
contract and in this test suite, not in any untracked planning file. Each test
carries the item ID it guards. They are deliberately small: each one
re-asserts the corrected behaviour through the narrowest public surface that
proves the fix is still in place, so a later refactor that reopens an item
fails a test named after it.
"""

import copy
import json
import subprocess
import tomllib
from datetime import UTC, datetime
from decimal import Decimal
from importlib.resources import files
from pathlib import Path
from typing import Any, get_type_hints

import numpy as np
import pytest
from jsonschema import Draft202012Validator, FormatChecker

from portfolio_rebalancer import api, execution
from portfolio_rebalancer.api import main, run_from_files
from portfolio_rebalancer.codes import ErrorCode
from portfolio_rebalancer.constraints import ParsedConstraint
from portfolio_rebalancer.feasibility import (
    FeasibilityContext,
    check_risk_bounds,
)
from portfolio_rebalancer.models import (
    Asset,
    ConstraintUnit,
    CorrelationMatrix90d,
    Diagnostic,
    NumericalTolerances,
    PipelineFailure,
)
from portfolio_rebalancer.money import (
    round_measured,
    round_money,
    round_weight,
    to_decimal,
)
from portfolio_rebalancer.normalization import (
    NormalizedState,
    Universe,
    build_universe,
    check_freshness,
    normalize,
)
from portfolio_rebalancer.numerical import (
    CorrelationArray,
    CovarianceResult,
    NumericalQualityReport,
    PSDReport,
    build_covariance,
    check_psd,
    validate_correlation,
)
from portfolio_rebalancer.relaxation import propose, propose_unlocated
from portfolio_rebalancer.serialization import (
    build_output_validation_failure_response,
    serialize_response,
)
from portfolio_rebalancer.validation import (
    InputError,
    ValidatedInputs,
    validate_inputs,
)

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = ROOT / "examples"
GOLDEN_DIR = ROOT / "tests" / "golden"
SCHEMAS_DIR = ROOT / "schemas"
INPUT_FILENAMES = (
    "portfolio_state.json",
    "market_data.json",
    "user_objective.json",
    "calculation_config.json",
)
DOCUMENT_INDEX = {
    "portfolio_state": 0,
    "market_data": 1,
    "user_objective": 2,
    "calculation_config": 3,
}
NOW = datetime(2026, 11, 27, 21, 0, tzinfo=UTC)
TOLERANCES = NumericalTolerances(
    weight_sum=1e-8,
    constraint=1e-8,
    matrix_psd=1e-10,
)
RELAXATION_TOLERANCE = Decimal("0.00000001")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def _document(group: str, filename: str) -> dict[str, Any]:
    return _load(EXAMPLES_DIR / group / filename)


def _golden(name: str) -> dict[str, Any]:
    return _load(GOLDEN_DIR / name)


def _paths(group: str) -> tuple[Path, Path, Path, Path]:
    group_dir = EXAMPLES_DIR / group
    return (
        group_dir / INPUT_FILENAMES[0],
        group_dir / INPUT_FILENAMES[1],
        group_dir / INPUT_FILENAMES[2],
        group_dir / INPUT_FILENAMES[3],
    )


def _run(
    tmp_path: Path,
    overrides: dict[str, dict[str, Any]],
    *,
    group: str = "valid_minimal",
    now: datetime | None = NOW,
    max_input_bytes: int | None = None,
    request_id: str | None = None,
) -> str:
    paths = list(_paths(group))
    for document_name, document in overrides.items():
        index = DOCUMENT_INDEX[document_name]
        path = tmp_path / INPUT_FILENAMES[index]
        path.write_text(json.dumps(document), encoding="utf-8")
        paths[index] = path
    limit = api.MAX_INPUT_BYTES if max_input_bytes is None else max_input_bytes
    return run_from_files(
        paths[0],
        paths[1],
        paths[2],
        paths[3],
        max_input_bytes=limit,
        now=now,
        request_id=request_id,
    )


def _run_response(
    tmp_path: Path,
    overrides: dict[str, dict[str, Any]],
    *,
    group: str = "valid_minimal",
    now: datetime | None = NOW,
) -> dict[str, Any]:
    output = _run(tmp_path, overrides, group=group, now=now)
    response: dict[str, Any] = json.loads(output)
    return response


def _errors(schema_name: str, instance: object) -> list[str]:
    schema = json.loads((SCHEMAS_DIR / schema_name).read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    return [
        f"{'/'.join(str(part) for part in error.absolute_path) or '$'}: "
        f"{error.message}"
        for error in validator.iter_errors(instance)
    ]


def _validate(
    *,
    portfolio: dict[str, Any] | None = None,
    market: dict[str, Any] | None = None,
    objective: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
) -> ValidatedInputs | InputError:
    return validate_inputs(
        portfolio
        if portfolio is not None
        else _document("valid_minimal", "portfolio_state.json"),
        market
        if market is not None
        else _document("valid_minimal", "market_data.json"),
        objective
        if objective is not None
        else _document("valid_minimal", "user_objective.json"),
        config
        if config is not None
        else _document("valid_minimal", "calculation_config.json"),
    )


def _normalize(
    *,
    portfolio: dict[str, Any] | None = None,
    market: dict[str, Any] | None = None,
) -> NormalizedState | PipelineFailure:
    validated = _validate(portfolio=portfolio, market=market)
    assert isinstance(validated, ValidatedInputs)
    return normalize(validated, now=NOW)


def _constraint(
    identifier: str,
    constraint_type: str,
    value: str | None = None,
    *,
    target: str | None = None,
) -> ParsedConstraint:
    return ParsedConstraint(
        id=identifier,
        type=constraint_type,  # type: ignore[arg-type]
        target=target,
        value=None if value is None else Decimal(value),
        unit=None if value is None else ConstraintUnit.DECIMAL,
        source_text="regression clause",
    )


def _asset(ticker: str, volatility: float | None) -> Asset:
    return Asset(
        ticker=ticker,
        price_hkd=100.0,
        beta=1.0,
        sector="Technology",
        board_lot_size=100,
        volatility_annual=volatility,
    )


def _relaxation_context() -> FeasibilityContext:
    return FeasibilityContext(
        tickers=("AAA", "BBB", "CCC"),
        weights={
            "AAA": Decimal("0.40"),
            "BBB": Decimal("0.30"),
            "CCC": Decimal("0.20"),
        },
        cash_weight=Decimal("0.10"),
        tolerance=RELAXATION_TOLERANCE,
        sectors={"AAA": "Technology", "BBB": "Technology", "CCC": "Financials"},
    )


def _diagonal_covariance() -> CovarianceResult:
    return CovarianceResult(
        tickers=("AAA", "BBB", "CCC"),
        values=np.eye(3) * 0.04,
        report=NumericalQualityReport(
            n_assets=3,
            min_eigenvalue=0.04,
            max_eigenvalue=0.04,
            condition_number=1.0,
            max_off_diagonal_correlation=0.0,
        ),
    )


def _structured_error_codes(response: dict[str, Any]) -> list[str]:
    errors = response["errors"]
    assert isinstance(errors, list)
    return [str(error["code"]) for error in errors]


# ---------------------------------------------------------------------------
# R1-R7 (Phase 1 remediation backlog)
# ---------------------------------------------------------------------------


def test_r1_wheel_bundle_carries_schemas_and_console_script() -> None:
    bundle = files("portfolio_rebalancer.schemas")
    names = sorted(
        item.name for item in bundle.iterdir() if item.name.endswith(".schema.json")
    )
    assert len(names) == 6

    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert config["project"]["scripts"]["rebalance"] == "portfolio_rebalancer.api:main"
    artifacts = config["tool"]["hatch"]["build"]["targets"]["wheel"]["artifacts"]
    assert "src/portfolio_rebalancer/schemas/*.schema.json" in artifacts


def test_r2_data_timestamp_is_the_earlier_of_the_two_inputs(tmp_path: Path) -> None:
    market = _document("valid_minimal", "market_data.json")
    market["as_of"] = "2026-11-27T20:00:00Z"

    response = _run_response(tmp_path, {"market_data": market})

    assert response["status"] == "OK"
    assert response["data_timestamp"] == "2026-11-27T20:00:00Z"


def test_r3_data_insufficient_requires_errors() -> None:
    golden = _golden("data_insufficient_insufficient_data.json")
    assert golden["status"] == "DATA_INSUFFICIENT"
    assert golden["errors"], (
        "a DATA_INSUFFICIENT response must carry at least one error"
    )

    mutated = copy.deepcopy(golden)
    mutated["errors"] = None
    assert _errors("rebalancing_response.schema.json", mutated)


def test_r4_oversized_input_is_rejected_before_parsing(tmp_path: Path) -> None:
    portfolio = _document("valid_minimal", "portfolio_state.json")
    portfolio["padding"] = "x" * 4096

    response: dict[str, Any] = json.loads(
        _run(tmp_path, {"portfolio_state": portfolio}, max_input_bytes=2048)
    )

    assert response["status"] == "INPUT_ERROR"
    assert _structured_error_codes(response) == ["INPUT_TOO_LARGE"]


def test_r5_non_utc_as_of_is_normalised_to_utc_z(tmp_path: Path) -> None:
    portfolio = _document("valid_minimal", "portfolio_state.json")
    portfolio["as_of"] = "2026-11-28T05:00:00+08:00"

    response = _run_response(tmp_path, {"portfolio_state": portfolio})

    assert response["status"] == "OK"
    assert response["data_timestamp"] == "2026-11-27T21:00:00Z"


def test_r6_soft_constraints_are_rejected_as_unsupported() -> None:
    objective = _document("invalid_input", "user_objective_soft_constraint.json")

    result = _validate(objective=objective)

    assert isinstance(result, InputError)
    expected = (ErrorCode.SOFT_CONSTRAINT_UNSUPPORTED, "structured_constraints[0].hard")
    assert expected in {(error.code, error.field_path) for error in result.errors}


def test_r7_example_readme_has_no_us_dollar_or_wash_sale_wording() -> None:
    readme = (EXAMPLES_DIR / "README.md").read_text(encoding="utf-8")
    assert "Hong Kong dollars (HKD)" in readme
    assert "USD" not in readme
    assert "wash" not in readme.lower()

    readme = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    assert "multi-currency portfolios" in readme


# ---------------------------------------------------------------------------
# G1-G13 (Phase 1 review gaps)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("constraint", "expected_path"),
    [
        (
            {
                "id": "C1",
                "type": "MAX_TRADES",
                "value": 5,
                "unit": "DECIMAL",
                "hard": True,
            },
            "structured_constraints[0].unit",
        ),
        (
            {
                "id": "C1",
                "type": "MAX_POSITION_WEIGHT",
                "value": 0.2,
                "unit": "DECIMAL",
                "hard": True,
            },
            "structured_constraints[0].target",
        ),
        (
            {
                "id": "C1",
                "type": "MIN_FACTOR_EXPOSURE",
                "target": "mystery",
                "value": 0.1,
                "unit": "DECIMAL",
                "hard": True,
            },
            "structured_constraints[0].target",
        ),
    ],
)
def test_g1_cross_field_constraint_rules_are_enforced(
    constraint: dict[str, object],
    expected_path: str,
) -> None:
    objective = _document("valid_minimal", "user_objective.json")
    objective["structured_constraints"] = [constraint]

    result = _validate(objective=objective)

    assert isinstance(result, InputError)
    assert (ErrorCode.INVALID_CONSTRAINT_SHAPE, expected_path) in {
        (error.code, error.field_path) for error in result.errors
    }


def test_g2_duplicate_tickers_and_unpriced_holdings_are_rejected() -> None:
    portfolio = _document("valid_minimal", "portfolio_state.json")
    positions = portfolio["positions"]
    assert isinstance(positions, list)
    positions.append(copy.deepcopy(positions[0]))
    duplicate_position = _validate(portfolio=portfolio)
    assert isinstance(duplicate_position, InputError)
    assert (
        ErrorCode.DUPLICATE_TICKER,
        f"positions[{len(positions) - 1}].ticker",
    ) in {(error.code, error.field_path) for error in duplicate_position.errors}

    market = _document("valid_minimal", "market_data.json")
    assets = market["assets"]
    assert isinstance(assets, list)
    assets.append(copy.deepcopy(assets[0]))
    duplicate_asset = _validate(market=market)
    assert isinstance(duplicate_asset, InputError)
    assert (
        ErrorCode.DUPLICATE_TICKER,
        f"assets[{len(assets) - 1}].ticker",
    ) in {(error.code, error.field_path) for error in duplicate_asset.errors}

    unpriced = _document("valid_minimal", "portfolio_state.json")
    unpriced["positions"][0]["ticker"] = "ZZZ"
    unknown = _validate(portfolio=unpriced)
    assert isinstance(unknown, InputError)
    assert (ErrorCode.UNKNOWN_TICKER, "positions[0].ticker") in {
        (error.code, error.field_path) for error in unknown.errors
    }


def test_g3_normalized_values_are_decimal_not_binary_float() -> None:
    state = _normalize()

    assert isinstance(state, NormalizedState)
    portfolio = state.portfolio
    assert isinstance(portfolio.nav_hkd, Decimal)
    assert isinstance(portfolio.cash_hkd, Decimal)
    for position in portfolio.positions:
        assert isinstance(position.price_hkd, Decimal)
        assert isinstance(position.market_value_hkd, Decimal)
        assert isinstance(position.weight, Decimal)
    assert to_decimal(0.1) == Decimal("0.1")
    assert to_decimal(0.1) != Decimal(0.1)


def test_g4_board_lot_size_is_required_and_never_defaulted() -> None:
    market = _document("valid_minimal", "market_data.json")
    del market["assets"][0]["board_lot_size"]

    result = _validate(market=market)

    assert isinstance(result, InputError)
    assert "assets[0].board_lot_size" in {
        error.field_path for error in result.errors
    }


def test_g5_warnings_carry_no_input_values(tmp_path: Path) -> None:
    portfolio = _document("valid_minimal", "portfolio_state.json")
    portfolio["positions"][0]["reported_weight"] = 0.9

    response = _run_response(tmp_path, {"portfolio_state": portfolio})

    warnings = [
        item
        for item in response["warnings"]
        if item["code"] == "REPORTED_WEIGHT_MISMATCH"
    ]
    assert response["status"] == "OK"
    assert len(warnings) == 1
    assert warnings[0]["field_path"] == "positions[0].reported_weight"
    assert "AAA" not in warnings[0]["message"]
    assert not any(character.isdigit() for character in warnings[0]["message"])


def test_g6_cli_logs_carry_a_request_id_and_no_values(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = main([str(path) for path in _paths("valid_minimal")])
    captured = capsys.readouterr()
    records: list[dict[str, Any]] = [
        json.loads(line) for line in captured.err.splitlines() if line.strip()
    ]

    assert exit_code == 0
    assert records
    request_ids = {record["request_id"] for record in records}
    assert len(request_ids) == 1
    assert next(iter(request_ids)).startswith("req_")
    assert any(record["event"] == "validation_completed" for record in records)
    for leaked in ("AAA", "BBB", "CCC", "Technology", "10000"):
        assert leaked not in captured.err


def test_g7_render_failure_becomes_output_validation_failed() -> None:
    output, exit_code = api._render_payload({"status": "OK"})
    response: dict[str, Any] = json.loads(output)

    assert exit_code == 0
    assert response["status"] == "OUTPUT_VALIDATION_FAILED"
    assert _structured_error_codes(response) == ["OUTPUT_VALIDATION_FAILED"]
    assert _errors("rebalancing_response.schema.json", response) == []
    assert "Traceback" not in output


def test_g8_correlation_shape_symmetry_and_psd_are_validated() -> None:
    matrix_payload = _document("valid_minimal", "market_data.json")[
        "correlation_matrix_90d"
    ]
    asymmetric_payload = copy.deepcopy(matrix_payload)
    asymmetric_payload["values"][0][1] = 0.9
    asymmetric = CorrelationMatrix90d.model_validate_json(
        json.dumps(asymmetric_payload)
    )
    asymmetric_result = validate_correlation(asymmetric, TOLERANCES)
    assert isinstance(asymmetric_result, PipelineFailure)
    assert asymmetric_result.diagnostics[0].code is ErrorCode.INVALID_CORRELATION_MATRIX

    non_square = CorrelationMatrix90d.model_construct(
        tickers=["AAA", "BBB", "CCC"],
        values=[[1.0, 0.25], [0.25, 1.0]],
    )
    non_square_result = validate_correlation(non_square, TOLERANCES)
    assert isinstance(non_square_result, PipelineFailure)
    assert (
        non_square_result.diagnostics[0].code is ErrorCode.INVALID_CORRELATION_MATRIX
    )

    indefinite = CorrelationArray(
        tickers=("AAA", "BBB", "CCC"),
        values=np.asarray(
            [
                [1.0, 0.99, -0.99],
                [0.99, 1.0, 0.99],
                [-0.99, 0.99, 1.0],
            ],
            dtype=np.float64,
        ),
    )
    psd_result = check_psd(indefinite, float(TOLERANCES.matrix_psd))
    assert isinstance(psd_result, PipelineFailure)
    assert psd_result.diagnostics[0].code is ErrorCode.MATRIX_NOT_PSD


def test_g9_reported_weight_mismatch_warns_without_changing_weights() -> None:
    portfolio = _document("valid_minimal", "portfolio_state.json")
    portfolio["positions"][0]["reported_weight"] = 0.9

    state = _normalize(portfolio=portfolio)

    assert isinstance(state, NormalizedState)
    assert [warning.code for warning in state.warnings] == [
        ErrorCode.REPORTED_WEIGHT_MISMATCH
    ]
    assert state.warnings[0].field_path == "positions[0].reported_weight"
    holding = next(
        position for position in state.portfolio.positions if position.ticker == "AAA"
    )
    assert holding.weight == holding.market_value_hkd / state.portfolio.nav_hkd

    clean = _normalize()
    assert isinstance(clean, NormalizedState)
    assert clean.warnings == ()


@pytest.mark.parametrize(
    ("schema_name", "keyword", "reader"),
    [
        (
            "portfolio_state.schema.json",
            "maxItems",
            ("positions", 501),
        ),
        (
            "portfolio_state.schema.json",
            "maxLength",
            ("cost_lots_lot_id", 201),
        ),
        (
            "market_data.schema.json",
            "maxItems",
            ("return_rows", 3001),
        ),
        (
            "user_objective.schema.json",
            "maxLength",
            ("objective_text", 2001),
        ),
        (
            "user_objective.schema.json",
            "maxItems",
            ("constraints", 51),
        ),
        (
            "portfolio_state.schema.json",
            "maxProperties",
            ("benchmark_weights", 501),
        ),
    ],
)
def test_g10_schema_bounds_have_a_one_past_the_limit_counterexample(
    schema_name: str,
    keyword: str,
    reader: tuple[str, int],
) -> None:
    kind, size = reader
    if kind == "positions":
        document = _document("valid_minimal", "portfolio_state.json")
        template = document["positions"][0]
        document["positions"] = [
            {**copy.deepcopy(template), "ticker": f"T{index:04d}"}
            for index in range(size)
        ]
    elif kind == "cost_lots_lot_id":
        document = _document("valid_minimal", "portfolio_state.json")
        template = document["positions"][0]["cost_lots"][0]
        document["positions"][0]["cost_lots"] = [
            {**copy.deepcopy(template), "lot_id": "L" * size}
        ]
    elif kind == "return_rows":
        document = _document("valid_minimal", "market_data.json")
        template = document["return_series"]["rows"][0]
        document["return_series"]["rows"] = [
            copy.deepcopy(template) for _ in range(size)
        ]
    elif kind == "objective_text":
        document = _document("valid_minimal", "user_objective.json")
        document["text"] = "x" * size
    elif kind == "constraints":
        document = _document("valid_minimal", "user_objective.json")
        template = document["structured_constraints"][0]
        document["structured_constraints"] = [
            {**copy.deepcopy(template), "id": f"C{index:04d}"}
            for index in range(size)
        ]
    else:
        document = _document("valid_minimal", "portfolio_state.json")
        document["benchmark"]["weights"] = {
            f"B{index:04d}": 0.001 for index in range(size)
        }

    schema = json.loads((SCHEMAS_DIR / schema_name).read_text(encoding="utf-8"))
    keywords = {
        error.validator for error in Draft202012Validator(schema).iter_errors(document)
    }
    assert keyword in keywords


def test_g11_metric_unit_and_order_sequence_are_constrained() -> None:
    exemplar = _golden("documented_response_exemplar.json")

    bad_unit = copy.deepcopy(exemplar)
    bad_unit["pre_post_metrics"]["expected_return"]["unit"] = "PERCENT"
    assert _errors("rebalancing_response.schema.json", bad_unit)

    bad_sequence = copy.deepcopy(exemplar)
    bad_sequence["execution_notes"]["order_sequence"] = ["HOLD AAA"]
    assert _errors("rebalancing_response.schema.json", bad_sequence)

    duplicate_sequence = copy.deepcopy(exemplar)
    duplicate_sequence["execution_notes"]["order_sequence"] = ["SELL AAA", "SELL AAA"]
    assert _errors("rebalancing_response.schema.json", duplicate_sequence)


def test_g12_diagnostic_codes_are_a_closed_enumeration() -> None:
    golden = _golden("input_error_invalid_input.json")
    bad = copy.deepcopy(golden)
    bad["errors"][0]["code"] = "not_a_code"
    assert _errors("rebalancing_response.schema.json", bad)

    hints = get_type_hints(Diagnostic)
    assert hints["code"] is ErrorCode


def test_g13_root_schema_mirror_matches_the_packaged_bundle_byte_for_byte() -> None:
    bundle = files("portfolio_rebalancer.schemas")
    packaged = sorted(
        item.name for item in bundle.iterdir() if item.name.endswith(".schema.json")
    )
    mirror = sorted(path.name for path in SCHEMAS_DIR.glob("*.schema.json"))

    assert packaged == mirror
    for name in packaged:
        assert (bundle / name).read_bytes() == (SCHEMAS_DIR / name).read_bytes()


# ---------------------------------------------------------------------------
# X1-X7 (residuals reported after T14)
# ---------------------------------------------------------------------------


def _local_document(name: str) -> str:
    path = ROOT / name
    if not path.is_file():
        pytest.skip(f"{name} is local-only and absent from a public checkout")
    return path.read_text(encoding="utf-8")


def test_x1_contract_documents_and_the_plan_stay_local_and_untracked() -> None:
    result = subprocess.run(
        ["git", "ls-files"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    tracked = set(result.stdout.splitlines())
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8")

    for name in (
        "Agent.md",
        "Architecture.md",
        "Engineering-Standards.md",
        "Plan.md",
    ):
        assert name not in tracked
        assert f"/{name}" in ignored


def test_x2_output_validation_failure_has_its_own_code_and_minimal_response() -> None:
    output_code = str(ErrorCode.OUTPUT_VALIDATION_FAILED)
    contract_code = str(ErrorCode.CONTRACT_SCHEMA_ERROR)
    assert output_code != contract_code

    response = build_output_validation_failure_response(["$: missing status"])
    assert response["status"] == "OUTPUT_VALIDATION_FAILED"
    errors = response["errors"]
    assert isinstance(errors, list)
    assert errors[0]["code"] == "OUTPUT_VALIDATION_FAILED"
    serialised: dict[str, Any] = json.loads(serialize_response(response))
    assert serialised["status"] == "OUTPUT_VALIDATION_FAILED"


def test_x3_agent_document_defines_priority_order_as_evaluation_precedence() -> None:
    agent = _local_document("Agent.md")
    assert '"Priority order" here means the fixed precedence' in agent


def test_x4_example_readme_says_cost_lots_not_tax_lots() -> None:
    readme = (EXAMPLES_DIR / "README.md").read_text(encoding="utf-8")
    assert "cost lots" in readme.lower()
    assert "tax lots" not in readme.lower()


def test_x5_runtime_never_reads_a_markdown_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_open = Path.open
    original_read_text = Path.read_text

    def guarded_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.suffix.lower() == ".md":
            raise AssertionError(f"runtime read of {self.name}")
        return original_open(self, *args, **kwargs)

    def guarded_read_text(self: Path, *args: Any, **kwargs: Any) -> str:
        if self.suffix.lower() == ".md":
            raise AssertionError(f"runtime read of {self.name}")
        return original_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    monkeypatch.setattr(Path, "read_text", guarded_read_text)

    response: dict[str, Any] = json.loads(
        run_from_files(*_paths("valid_minimal"), now=NOW)
    )
    assert response["status"] == "OK"


def test_x6_weights_and_metrics_round_half_even_money_rounds_half_up() -> None:
    assert round_weight(Decimal("0.125"), 2) == Decimal("0.12")
    assert round_weight(Decimal("0.135"), 2) == Decimal("0.14")
    assert round_money(Decimal("0.125"), 2) == Decimal("0.13")
    assert round_money(Decimal("-0.125"), 2) == Decimal("-0.13")
    assert round_measured(0.125, 2) == 0.12
    agent_path = ROOT / "Agent.md"
    if agent_path.is_file():
        agent = agent_path.read_text(encoding="utf-8")
        assert "half-even" in agent
        assert "half-up" in agent


def test_x7_pydantic_is_pinned_and_shape_errors_keep_precise_paths() -> None:
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "pydantic==2.14.4" in config["project"]["dependencies"]

    objective = _document("valid_minimal", "user_objective.json")
    objective["structured_constraints"] = [
        {"id": "C1", "type": "MAX_TRADES", "value": 5, "unit": "DECIMAL", "hard": True}
    ]
    result = _validate(objective=objective)
    assert isinstance(result, InputError)
    assert [(error.code, error.field_path) for error in result.errors] == [
        (ErrorCode.INVALID_CONSTRAINT_SHAPE, "structured_constraints[0].unit")
    ]


# ---------------------------------------------------------------------------
# Y1-Y9 (Phase 1 acceptance review)
# ---------------------------------------------------------------------------


def test_y1_covariance_axes_follow_the_universe_not_the_supplied_order() -> None:
    matrix = CorrelationArray(
        tickers=("CCC", "AAA", "BBB"),
        values=np.asarray(
            [
                [1.0, 0.30, 0.20],
                [0.30, 1.0, 0.25],
                [0.20, 0.25, 1.0],
            ],
            dtype=np.float64,
        ),
    )
    assets = [_asset("AAA", 0.2), _asset("BBB", 0.3), _asset("CCC", 0.4)]

    result = build_covariance(matrix, assets, ("AAA", "BBB", "CCC"))
    assert isinstance(result, CovarianceResult)
    assert result.tickers == ("AAA", "BBB", "CCC")
    assert result.values[0, 0] == pytest.approx(0.04)
    assert result.values[1, 1] == pytest.approx(0.09)
    assert result.values[2, 2] == pytest.approx(0.16)
    assert result.values[0, 2] == pytest.approx(0.30 * 0.2 * 0.4)

    subset = CorrelationArray(
        tickers=("AAA", "BBB"),
        values=np.asarray([[1.0, 0.25], [0.25, 1.0]], dtype=np.float64),
    )
    failure = build_covariance(subset, assets, ("AAA", "BBB", "CCC"))
    assert isinstance(failure, PipelineFailure)
    assert failure.status == "DATA_INSUFFICIENT"
    assert failure.diagnostics[0].code is ErrorCode.CORRELATION_UNIVERSE_MISMATCH


def test_y2_sector_map_covers_unheld_universe_assets() -> None:
    portfolio = _document("valid_minimal", "portfolio_state.json")
    portfolio["positions"] = [portfolio["positions"][0]]
    validated = _validate(portfolio=portfolio)
    assert isinstance(validated, ValidatedInputs)

    universe = build_universe(validated)

    assert isinstance(universe, Universe)
    assert universe.tickers == ("AAA", "BBB", "CCC")
    assert set(universe.sector_by_ticker) == {"AAA", "BBB", "CCC"}
    assert universe.sector_by_ticker["CCC"] == "Financials"


def test_y3_correlation_structure_is_validated_even_without_volatilities() -> None:
    market = _document("valid_minimal", "market_data.json")
    for asset_document in market["assets"]:
        asset_document["volatility_annual"] = None
    market["correlation_matrix_90d"]["values"][0][1] = 0.9

    outcome = _normalize(market=market)

    assert isinstance(outcome, PipelineFailure)
    assert outcome.status == "NUMERICAL_ERROR"
    assert outcome.diagnostics[0].code is ErrorCode.INVALID_CORRELATION_MATRIX


def test_y4_naive_clock_is_refused_at_the_api_boundary(tmp_path: Path) -> None:
    config = _document("valid_minimal", "calculation_config.json")
    config["data_policy"]["max_data_age_seconds"] = 86400

    response: dict[str, Any] = json.loads(
        _run(
            tmp_path,
            {"calculation_config": config},
            now=datetime(2026, 11, 27, 21, 0),
        )
    )

    assert response["status"] == "INPUT_ERROR"
    assert _structured_error_codes(response) == ["INVALID_CLOCK"]
    assert response["errors"][0]["message"] == "now must be timezone-aware"


def test_y5_failure_response_keeps_the_zero_cost_assumption(tmp_path: Path) -> None:
    config = _document("valid_minimal", "calculation_config.json")
    del config["transaction_costs"]
    config["data_policy"]["max_data_age_seconds"] = 86400

    response: dict[str, Any] = json.loads(
        _run(
            tmp_path,
            {"calculation_config": config},
            now=datetime(2026, 11, 27, 21, 0),
        )
    )

    assert response["status"] == "INPUT_ERROR"
    assert any(
        "Transaction costs are assumed to be zero" in assumption
        for assumption in response["assumptions"]
    )


def test_y6_a_holding_outside_the_universe_is_refused_by_an_assertion() -> None:
    validated = _validate()
    assert isinstance(validated, ValidatedInputs)
    bad_position = validated.portfolio_state.positions[0].model_copy(
        update={"ticker": "ZZZ"}
    )
    bad_portfolio = validated.portfolio_state.model_copy(
        update={"positions": [bad_position]}
    )
    corrupted = ValidatedInputs(
        portfolio_state=bad_portfolio,
        market_data=validated.market_data,
        user_objective=validated.user_objective,
        calculation_config=validated.calculation_config,
    )

    with pytest.raises(AssertionError, match="absent from market data"):
        build_universe(corrupted)


def test_y7_psd_gate_and_covariance_construction_agree() -> None:
    array = CorrelationArray(
        tickers=("AAA", "BBB"),
        values=np.asarray([[1.0, 0.25], [0.25, 1.0]], dtype=np.float64),
    )

    report = check_psd(array, 1e-10)
    assert isinstance(report, PSDReport)
    assets = [_asset("AAA", 0.2), _asset("BBB", 0.3)]
    built = build_covariance(array, assets, ("AAA", "BBB"))
    assert isinstance(built, CovarianceResult)
    assert built.values[0, 0] == pytest.approx(0.04)

    indefinite = CorrelationArray(
        tickers=("AAA", "BBB"),
        values=np.asarray([[1.0, 1.5], [1.5, 1.0]], dtype=np.float64),
    )
    rejected = check_psd(indefinite, 1e-10)
    assert isinstance(rejected, PipelineFailure)
    assert rejected.diagnostics[0].code is ErrorCode.MATRIX_NOT_PSD


def test_y8_tracking_distance_counts_the_benchmark_cash_leg() -> None:
    context = FeasibilityContext(
        tickers=("AAA", "BBB", "CCC"),
        weights={
            "AAA": Decimal("0.40"),
            "BBB": Decimal("0.30"),
            "CCC": Decimal("0.20"),
        },
        cash_weight=Decimal("0.10"),
        tolerance=RELAXATION_TOLERANCE,
        covariance=_diagonal_covariance(),
        benchmark_weights={
            "AAA": Decimal("0.60"),
            "BBB": Decimal("0.30"),
            "CCC": Decimal("0.05"),
        },
        betas={
            "AAA": Decimal("1.0"),
            "BBB": Decimal("1.2"),
            "CCC": Decimal("0.8"),
        },
        factor_scores={
            "AAA": {"value": 0.9},
            "BBB": {"value": 0.2},
            "CCC": {"value": 0.5},
        },
    )
    constraints = [
        _constraint("C1", "MIN_CASH_WEIGHT", "0.50"),
        _constraint("C2", "MAX_TRACKING_ERROR", "0.01"),
    ]

    outcome = check_risk_bounds(constraints, context)

    assert [violation.constraint_ids for violation in outcome.violations] == [("C2",)]


def test_y9_stale_warning_names_fields_without_values_or_the_limit() -> None:
    config = _document("valid_minimal", "calculation_config.json")
    config["data_policy"]["max_data_age_seconds"] = 3600
    config["data_policy"]["allow_stale_data"] = True
    validated = _validate(config=config)
    assert isinstance(validated, ValidatedInputs)

    outcome = check_freshness(validated, datetime(2026, 11, 28, 3, 0, tzinfo=UTC))

    assert not isinstance(outcome, PipelineFailure)
    assert [warning.code for warning in outcome] == [ErrorCode.STALE_DATA]
    message = outcome[0].message
    assert "portfolio_state.as_of" in message
    assert "market_data.as_of" in message
    assert "3600" not in message
    assert not any(character.isdigit() for character in message)


# ---------------------------------------------------------------------------
# Z1-Z5 (Phase 2 acceptance review)
# ---------------------------------------------------------------------------


def test_z1_exclusion_plus_floor_is_an_input_error_not_a_relaxation(
    tmp_path: Path,
) -> None:
    objective = {
        "text": "Maximize the Sharpe ratio, exclude AAA, and keep AAA at least 20%.",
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
    }

    response = _run_response(tmp_path, {"user_objective": objective})

    assert response["status"] == "INPUT_ERROR"
    assert _structured_error_codes(response) == ["CONSTRAINT_SELF_CONTRADICTION"]
    assert response["constraint_relaxation_proposal"] is None
    assert response["proposed_trades"] == []


def test_z2_ok_golden_carries_rechecked_compliance_and_rationale() -> None:
    golden = _golden("ok_valid_minimal.json")
    assert golden["status"] == "OK"
    check = golden["constraint_compliance_check"]
    assert check["all_satisfied"] is True
    assert check["rechecked_after_rounding"] is True
    assert check["checks"]
    assert {item["result"] for item in check["checks"]} == {"PASS"}
    rationale = golden["one_paragraph_rationale"]
    assert "re-derives from the rounded shares" in rationale
    assert "a human must review" in rationale


def test_z3_three_independent_conflicts_propose_no_relaxation_with_a_basis() -> None:
    constraints = [
        _constraint("C1", "MIN_POSITION_WEIGHT", "0.55", target="AAA"),
        _constraint("C2", "MAX_POSITION_WEIGHT", "0.50", target="AAA"),
        _constraint("C3", "MIN_POSITION_WEIGHT", "0.50", target="BBB"),
        _constraint("C4", "MAX_POSITION_WEIGHT", "0.45", target="BBB"),
        _constraint("C5", "MIN_POSITION_WEIGHT", "0.30", target="CCC"),
        _constraint("C6", "MAX_POSITION_WEIGHT", "0.25", target="CCC"),
    ]

    proposal = propose(constraints, _relaxation_context())

    assert proposal is not None
    assert proposal.relaxations == ()
    assert "No single change and no candidate pair" in proposal.minimum_relaxation_basis
    assert proposal.requires_user_approval is True


def test_z4_unlocated_solver_infeasibility_still_yields_a_proposal() -> None:
    constraints = [
        _constraint("C1", "MAX_CASH_WEIGHT", "0"),
        _constraint("C2", "MAX_VOLATILITY", "0.13"),
    ]

    proposal = propose_unlocated(constraints)

    assert proposal.infeasible_constraint_ids == ("C1", "C2")
    assert proposal.relaxations == ()
    assert proposal.requires_user_approval is True
    assert "no supported value is proposed" in proposal.minimum_relaxation_basis


def test_z5_sector_floor_blocked_by_an_exclusion_relaxes_the_floor(
    tmp_path: Path,
) -> None:
    objective = {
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
    }

    response = _run_response(tmp_path, {"user_objective": objective})

    assert response["status"] == "INFEASIBLE"
    assert _structured_error_codes(response) == ["CONSTRAINTS_INFEASIBLE"]
    proposal = response["constraint_relaxation_proposal"]
    assert isinstance(proposal, dict)
    assert proposal["infeasible_constraint_ids"] == ["C1", "C2"]
    relaxations = proposal["relaxations"]
    assert isinstance(relaxations, list)
    assert [item["constraint_id"] for item in relaxations] == ["C2"]
    assert relaxations[0]["proposed_limit"] == 0.0


# ---------------------------------------------------------------------------
# A1-A6 (residuals after Phase 4)
# ---------------------------------------------------------------------------


def test_a1_realized_summary_states_its_gross_proceeds_basis() -> None:
    summary = _golden("ok_valid_minimal.json")["realized_gain_loss_summary"]

    assert summary["taxes_applicable"] is False
    assert sorted(summary) == [
        "assumptions",
        "lots",
        "status",
        "taxes_applicable",
        "total_realized_gain_loss_hkd",
        "warnings",
    ]
    assert any(
        "gross trade notional" in line and "not netted" in line
        for line in summary["assumptions"]
    )


def test_a2_rationale_names_the_objective_the_volatility_move_and_the_sector() -> None:
    rationale = _golden("ok_valid_minimal.json")["one_paragraph_rationale"]

    assert "The stated objective is MAXIMIZE_SHARPE" in rationale
    assert "derived annual volatility rises from 12.16% to 13.86%" in rationale
    assert "the largest sector move is Financials" in rationale


def test_a3_thin_trade_cutoff_is_a_disclosed_constant_not_a_config_field() -> None:
    assert execution.THIN_TRADE_TO_ADV == 0.10
    config_schema = (SCHEMAS_DIR / "calculation_config.schema.json").read_text(
        encoding="utf-8"
    )
    assert "adv" not in config_schema.lower()
    assert "thin" not in config_schema.lower()


def test_a4_order_sequence_and_universe_share_the_same_500_entry_cap() -> None:
    response_schema = json.loads(
        (SCHEMAS_DIR / "rebalancing_response.schema.json").read_text(encoding="utf-8")
    )
    market_schema = json.loads(
        (SCHEMAS_DIR / "market_data.schema.json").read_text(encoding="utf-8")
    )

    order_sequence = response_schema["$defs"]["executionNotes"]["properties"][
        "order_sequence"
    ]
    assert order_sequence["maxItems"] == 500
    assert market_schema["properties"]["assets"]["maxItems"] == 500


def test_a5_documented_exemplar_stays_a_valid_illustrative_document() -> None:
    exemplar = _golden("documented_response_exemplar.json")

    assert _errors("rebalancing_response.schema.json", exemplar) == []
    live = _golden("ok_valid_minimal.json")
    assert exemplar["proposed_trades"] != live["proposed_trades"]
    order_keys = {"ticker", "recommended_order_type", "limit_price_hkd", "reason"}
    assert exemplar["execution_notes"]["orders"]
    for order in exemplar["execution_notes"]["orders"]:
        assert order_keys <= set(order)
    metrics = exemplar["pre_post_metrics"]
    for name in ("expected_return", "volatility", "sharpe_ratio"):
        assert "method" in metrics[name]


def test_a6_sortino_and_drawdown_use_only_the_four_supplied_periods() -> None:
    market = _document("valid_minimal", "market_data.json")
    assert len(market["return_series"]["rows"]) == 4

    metrics = _golden("ok_valid_minimal.json")["pre_post_metrics"]
    assert metrics["sortino_ratio"]["pre"] == pytest.approx(9.987313)
    assert metrics["sortino_ratio"]["post"] == pytest.approx(5.456271)
    assert metrics["max_drawdown_estimate"]["pre"] == pytest.approx(0.000634)
    assert metrics["max_drawdown_estimate"]["post"] == pytest.approx(0.001172)
    assert "downside deviation" in metrics["sortino_ratio"]["method"]
    assert "aligned supplied" in metrics["sortino_ratio"]["method"]

    readme = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    assert "four daily rows" in readme
    assert "statistically illustrative" in readme
    agent_path = ROOT / "Agent.md"
    if agent_path.is_file():
        agent = " ".join(agent_path.read_text(encoding="utf-8").split())
        assert "shipped fixture has four daily rows" in agent

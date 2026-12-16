"""``--check-only`` preflight: validate and normalize, report, propose nothing.

The preflight report has its own schema (``check_report.schema.json``) because
it is not a rebalancing response: it never carries a proposal, a compliance
check, or analysis. Success means the four files passed boundary validation
and normalization, not that a feasible plan exists.
"""

import copy
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator, FormatChecker

from portfolio_rebalancer import api as api_module
from portfolio_rebalancer import pipeline as pipeline_module
from portfolio_rebalancer.api import main, run_check_from_files
from portfolio_rebalancer.codes import ErrorCode
from portfolio_rebalancer.models import Diagnostic
from portfolio_rebalancer.pipeline import run_preflight
from portfolio_rebalancer.serialization import (
    ResponseValidationError,
    build_check_report,
    serialize_check_report,
)

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = ROOT / "examples"
CHECK_REPORT_SCHEMA_PATH = ROOT / "schemas" / "check_report.schema.json"
RESPONSE_SCHEMA_PATH = ROOT / "schemas" / "rebalancing_response.schema.json"
INPUT_FILENAMES = (
    "portfolio_state.json",
    "market_data.json",
    "user_objective.json",
    "calculation_config.json",
)
NOW = datetime(2026, 11, 27, 21, 0, tzinfo=UTC)


def _paths(fixture: str) -> tuple[Path, Path, Path, Path]:
    portfolio_state, market_data, user_objective, calculation_config = (
        EXAMPLES_DIR / fixture / name for name in INPUT_FILENAMES
    )
    return (portfolio_state, market_data, user_objective, calculation_config)


def _check(paths: tuple[Path, ...]) -> dict[str, Any]:
    assert len(paths) == len(INPUT_FILENAMES)
    report: dict[str, Any] = json.loads(
        run_check_from_files(
            paths[0], paths[1], paths[2], paths[3], now=NOW
        )
    )
    assert _errors(report) == []
    return report


def _validator(path: Path) -> Draft202012Validator:
    schema = json.loads(path.read_text(encoding="utf-8"))
    return Draft202012Validator(schema, format_checker=FormatChecker())


def _errors(report: object, path: Path = CHECK_REPORT_SCHEMA_PATH) -> list[object]:
    return list(_validator(path).iter_errors(report))


def _documents(fixture: str = "valid_minimal") -> dict[str, dict[str, Any]]:
    base = EXAMPLES_DIR / fixture
    return {
        name: json.loads((base / name).read_text(encoding="utf-8"))
        for name in INPUT_FILENAMES
    }


def _write(documents: dict[str, dict[str, Any]], tmp_path: Path) -> list[Path]:
    paths = []
    for name in INPUT_FILENAMES:
        path = tmp_path / name
        path.write_text(json.dumps(documents[name]), encoding="utf-8")
        paths.append(path)
    return paths


def test_preflight_for_valid_minimal_is_ok_with_no_trades() -> None:
    report = _check(_paths("valid_minimal"))

    assert report["mode"] == "check_only"
    assert report["status"] == "OK"
    assert report["errors"] is None
    assert report["data_timestamp"] == "2026-11-27T21:00:00Z"
    assert report["warnings"] == []
    assert report["proposed_trades"] == []
    assert "check" not in report, "the report must not impersonate a proposal"


def test_preflight_reports_validation_errors_without_proposing_trades() -> None:
    report = _check(_paths("invalid_input"))

    assert report["status"] == "INPUT_ERROR"
    assert report["data_timestamp"] is None
    assert report["warnings"] == []
    assert report["proposed_trades"] == []
    assert {error["field_path"] for error in report["errors"]} == {
        "positions[0].shares",
        "base_currency",
    }


def test_preflight_reports_normalization_warnings(tmp_path: Path) -> None:
    documents = _documents()
    documents["portfolio_state.json"]["positions"][0]["reported_weight"] = 0.9
    paths = tuple(_write(documents, tmp_path))

    report = _check(paths)

    assert report["status"] == "OK"
    assert [warning["code"] for warning in report["warnings"]] == [
        "REPORTED_WEIGHT_MISMATCH"
    ]
    assert report["proposed_trades"] == []


def test_preflight_reports_a_normalization_failure(tmp_path: Path) -> None:
    documents = _documents()
    documents["market_data.json"]["correlation_matrix_90d"]["values"][0][1] = 0.9

    report = _check(tuple(_write(documents, tmp_path)))

    assert report["status"] == "NUMERICAL_ERROR"
    assert report["proposed_trades"] == []
    assert [error["code"] for error in report["errors"]] == [
        "INVALID_CORRELATION_MATRIX"
    ]
    assert report["data_timestamp"] == "2026-11-27T21:00:00Z"


def test_preflight_derives_risk_inputs_and_never_calls_the_solver(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    documents = _documents()
    del documents["market_data.json"]["correlation_matrix_90d"]
    for asset in documents["market_data.json"]["assets"]:
        del asset["beta"]

    def fail_solve(*args: object, **kwargs: object) -> object:
        raise AssertionError("--check-only must not solve")

    monkeypatch.setattr(pipeline_module, "solve", fail_solve)
    paths = tuple(_write(documents, tmp_path))

    report = _check(paths)

    assert report["status"] == "OK"
    assert report["proposed_trades"] == []
    assert any(
        "correlation_matrix_90d was derived" in item
        for item in report["assumptions"]
    )
    assert any("Beta was derived" in item for item in report["assumptions"])


def test_preflight_read_error_becomes_an_input_error_report(tmp_path: Path) -> None:
    paths = list(_paths("valid_minimal"))
    paths[0] = tmp_path / "missing.json"

    report = _check(tuple(paths))

    assert report["status"] == "INPUT_ERROR"
    assert report["data_timestamp"] is None
    assert [error["code"] for error in report["errors"]] == ["FILE_READ_ERROR"]
    assert report["proposed_trades"] == []


def test_preflight_rejects_a_naive_clock_with_an_input_error() -> None:
    documents = _documents()

    report = run_preflight(
        portfolio_state=documents["portfolio_state.json"],
        market_data=documents["market_data.json"],
        user_objective=documents["user_objective.json"],
        calculation_config=documents["calculation_config.json"],
        now=datetime(2026, 11, 27, 21, 0),
    )

    assert _errors(report) == []
    assert report["status"] == "INPUT_ERROR"
    errors = report["errors"]
    assert isinstance(errors, list)
    assert [error["code"] for error in errors] == ["INVALID_CLOCK"]
    assert report["proposed_trades"] == []


def test_cli_check_only_prints_the_report_and_logs_without_values(
    capsys: Any,
) -> None:
    exit_code = main(["--check-only", *map(str, _paths("valid_minimal"))])
    captured = capsys.readouterr()
    report = json.loads(captured.out)

    assert exit_code == 0
    assert _errors(report) == []
    assert report["status"] == "OK"
    assert report["proposed_trades"] == []

    records = [
        json.loads(line)
        for line in captured.err.splitlines()
        if line.strip()
    ]
    assert records
    request_ids = {record["request_id"] for record in records}
    assert len(request_ids) == 1
    assert records[-1]["event"] == "validation_completed"
    assert records[-1]["status"] == "OK"
    assert records[-1]["document_count"] == 4
    assert {record.get("stage") for record in records if "stage" in record} == {
        "validation",
        "normalization",
    }
    assert "AAA" not in captured.out
    assert "AAA" not in captured.err


def test_cli_without_check_only_still_prints_a_rebalancing_response(
    capsys: Any,
) -> None:
    exit_code = main([*map(str, _paths("valid_minimal"))])
    captured = capsys.readouterr()
    response = json.loads(captured.out)

    assert exit_code == 0
    assert _errors(response, RESPONSE_SCHEMA_PATH) == []
    assert response["status"] == "OK"
    assert response["proposed_trades"]


def test_check_report_builder_refuses_status_error_mismatches() -> None:
    error = Diagnostic(
        code=ErrorCode.INVALID_FIELD_VALUE,
        message="bad value",
        field_path="field",
    )

    try:
        build_check_report(status="OK", data_timestamp=NOW, errors=(error,))
    except ValueError as exc:
        assert "OK check report" in str(exc)
    else:
        raise AssertionError("an OK report with errors must be refused")

    try:
        build_check_report(status="INPUT_ERROR", data_timestamp=None)
    except ValueError as exc:
        assert "requires at least one diagnostic" in str(exc)
    else:
        raise AssertionError("a non-OK report without errors must be refused")


def test_check_report_schema_rejects_trades_and_illegal_combinations() -> None:
    valid = build_check_report(status="OK", data_timestamp=NOW)
    assert _errors(valid) == []

    with_trade = copy.deepcopy(valid)
    with_trade["proposed_trades"] = [
        {
            "ticker": "AAA",
            "action": "BUY",
            "share_count": 100,
            "notional_hkd": 1.0,
            "percent_of_portfolio_delta": 0.0,
            "rationale": "x",
        }
    ]
    assert _errors(with_trade)

    ok_with_errors = copy.deepcopy(valid)
    ok_with_errors["errors"] = [
        {"code": "INPUT_ERROR", "message": "x", "field_path": None}
    ]
    assert _errors(ok_with_errors)

    error_without_errors = build_check_report(
        status="INPUT_ERROR",
        data_timestamp=None,
        errors=(
            Diagnostic(
                code=ErrorCode.INVALID_FIELD_VALUE,
                message="bad value",
                field_path="field",
            ),
        ),
    )
    assert _errors(error_without_errors) == []
    error_without_errors["errors"] = None
    assert _errors(error_without_errors)

    assert serialize_check_report(valid).endswith("\n")


def test_preflight_reports_a_non_psd_matrix_as_numerical_error(
    tmp_path: Path,
) -> None:
    documents = _documents()
    documents["market_data.json"]["correlation_matrix_90d"]["values"] = [
        [1.0, 0.9, 0.9],
        [0.9, 1.0, -0.9],
        [0.9, -0.9, 1.0],
    ]

    report = _check(tuple(_write(documents, tmp_path)))

    assert report["status"] == "NUMERICAL_ERROR"
    assert report["proposed_trades"] == []
    assert [error["code"] for error in report["errors"]] == ["MATRIX_NOT_PSD"]
    assert report["errors"][0]["field_path"] == "correlation_matrix_90d.values"


def test_preflight_reports_data_insufficient_for_an_uncovered_series(
    tmp_path: Path,
) -> None:
    documents = _documents()
    market = documents["market_data.json"]
    del market["correlation_matrix_90d"]
    for asset in market["assets"]:
        del asset["beta"]
    for row in market["return_series"]["rows"]:
        del row["returns"]["CCC"]

    report = _check(tuple(_write(documents, tmp_path)))

    assert report["status"] == "DATA_INSUFFICIENT"
    assert report["data_timestamp"] == "2026-11-27T21:00:00Z"
    assert report["proposed_trades"] == []
    assert [error["code"] for error in report["errors"]] == [
        "MISSING_RETURN_SERIES"
    ]
    assert report["errors"][0]["field_path"] == "return_series"


def test_preflight_does_not_parse_objective_text_or_check_feasibility(
    tmp_path: Path,
) -> None:
    infeasible = _check(_paths("infeasible_constraints"))
    assert infeasible["status"] == "OK"
    assert infeasible["proposed_trades"] == []

    documents = _documents()
    documents["user_objective.json"] = {"text": "please make it nicer"}
    report = _check(tuple(_write(documents, tmp_path)))

    assert report["status"] == "OK"
    assert report["errors"] is None
    assert report["proposed_trades"] == []


def test_preflight_accepts_two_complete_rows_for_derivation(tmp_path: Path) -> None:
    documents = _documents()
    market = documents["market_data.json"]
    del market["correlation_matrix_90d"]
    for asset in market["assets"]:
        del asset["beta"]
    market["return_series"]["rows"] = [
        {"date": "2026-11-26", "returns": {"AAA": 0.01, "BBB": 0.006, "CCC": 0.002}},
        {"date": "2026-11-27", "returns": {"AAA": -0.01, "BBB": -0.006, "CCC": -0.002}},
    ]

    report = _check(tuple(_write(documents, tmp_path)))

    assert report["status"] == "OK"
    assert any("2 complete rows" in item for item in report["assumptions"])


def test_preflight_records_the_zero_cost_assumption_once(tmp_path: Path) -> None:
    documents = _documents()
    del documents["calculation_config.json"]["transaction_costs"]

    report = _check(tuple(_write(documents, tmp_path)))

    assert report["status"] == "OK"
    assert (
        report["assumptions"].count(
            "Transaction costs are assumed to be zero because no cost "
            "configuration was supplied."
        )
        == 1
    )


def test_preflight_maps_a_validation_exception_without_leaking_it(
    monkeypatch: Any,
) -> None:
    def fail_validate(*args: object, **kwargs: object) -> object:
        raise TypeError("secret-client-value")

    monkeypatch.setattr(pipeline_module, "validate_inputs", fail_validate)
    documents = _documents()

    report = run_preflight(
        portfolio_state=documents["portfolio_state.json"],
        market_data=documents["market_data.json"],
        user_objective=documents["user_objective.json"],
        calculation_config=documents["calculation_config.json"],
        now=NOW,
    )

    assert _errors(report) == []
    assert report["status"] == "OUTPUT_VALIDATION_FAILED"
    assert report["data_timestamp"] is None
    assert report["proposed_trades"] == []
    errors = report["errors"]
    assert isinstance(errors, list)
    assert [error["code"] for error in errors] == ["OUTPUT_VALIDATION_FAILED"]
    assert "secret-client-value" not in json.dumps(report)


@pytest.mark.parametrize(
    ("error_type", "status", "code"),
    [
        (ValueError, "OUTPUT_VALIDATION_FAILED", "OUTPUT_VALIDATION_FAILED"),
        (TypeError, "OUTPUT_VALIDATION_FAILED", "OUTPUT_VALIDATION_FAILED"),
        (ArithmeticError, "NUMERICAL_ERROR", "METRIC_NOT_FINITE"),
    ],
)
def test_preflight_maps_normalization_exceptions_with_the_timestamp(
    monkeypatch: Any,
    error_type: type[Exception],
    status: str,
    code: str,
) -> None:
    def fail_normalize(*args: object, **kwargs: object) -> object:
        raise error_type("secret-client-value")

    monkeypatch.setattr(pipeline_module, "normalize", fail_normalize)
    documents = _documents()

    report = run_preflight(
        portfolio_state=documents["portfolio_state.json"],
        market_data=documents["market_data.json"],
        user_objective=documents["user_objective.json"],
        calculation_config=documents["calculation_config.json"],
        now=NOW,
    )

    assert _errors(report) == []
    assert report["status"] == status
    assert report["data_timestamp"] == "2026-11-27T21:00:00Z"
    assert report["proposed_trades"] == []
    errors = report["errors"]
    assert isinstance(errors, list)
    assert [error["code"] for error in errors] == [code]
    assert "secret-client-value" not in json.dumps(report)


def test_fixed_check_fallback_is_schema_valid() -> None:
    assert _errors(api_module._FIXED_CHECK_FALLBACK_RESPONSE) == []
    assert api_module._FIXED_CHECK_FALLBACK_RESPONSE["status"] == (
        "OUTPUT_VALIDATION_FAILED"
    )
    assert json.loads(api_module._FIXED_CHECK_FALLBACK_JSON) == (
        api_module._FIXED_CHECK_FALLBACK_RESPONSE
    )


def test_cli_check_only_falls_back_when_the_report_fails_serialization(
    monkeypatch: Any,
    capsys: Any,
) -> None:
    def fail_serialize(payload: dict[str, object]) -> str:
        raise ResponseValidationError(["rejected preflight report"])

    monkeypatch.setattr(api_module, "serialize_check_report", fail_serialize)

    exit_code = main(["--check-only", *map(str, _paths("valid_minimal"))])
    captured = capsys.readouterr()

    assert exit_code == 2
    assert captured.out == api_module._FIXED_CHECK_FALLBACK_JSON
    assert _errors(json.loads(captured.out)) == []


def test_check_from_files_falls_back_when_preflight_raises(
    monkeypatch: Any,
) -> None:
    def fail_preflight(*args: object, **kwargs: object) -> object:
        raise RuntimeError("secret-client-value")

    monkeypatch.setattr(api_module, "run_preflight", fail_preflight)

    output = run_check_from_files(*_paths("valid_minimal"), now=NOW)

    assert output == api_module._FIXED_CHECK_FALLBACK_JSON
    assert "secret-client-value" not in output


def test_build_check_report_rejects_an_explicit_empty_errors_sequence() -> None:
    with pytest.raises(ValueError, match="OK check report"):
        build_check_report(status="OK", data_timestamp=NOW, errors=())
    with pytest.raises(ValueError, match="OK check report"):
        build_check_report(status="OK", data_timestamp=NOW, errors=[])

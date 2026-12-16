"""The Phase 1 file entry point must always emit schema-valid JSON."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator, FormatChecker

from portfolio_rebalancer import api, pipeline
from portfolio_rebalancer.api import main, run_from_files
from portfolio_rebalancer.codes import ErrorCode
from portfolio_rebalancer.models import Diagnostic
from portfolio_rebalancer.serialization import (
    ResponseValidationError,
    build_input_error_response,
    serialize_response,
)

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = ROOT / "examples"
RESPONSE_SCHEMA_PATH = ROOT / "schemas" / "rebalancing_response.schema.json"
INPUT_FILENAMES = (
    "portfolio_state.json",
    "market_data.json",
    "user_objective.json",
    "calculation_config.json",
)


def _paths(group: str) -> tuple[Path, Path, Path, Path]:
    group_path = EXAMPLES_DIR / group
    return (
        group_path / INPUT_FILENAMES[0],
        group_path / INPUT_FILENAMES[1],
        group_path / INPUT_FILENAMES[2],
        group_path / INPUT_FILENAMES[3],
    )


def _assert_valid_response(response: object) -> None:
    schema = json.loads(RESPONSE_SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    errors = list(validator.iter_errors(response))
    assert not errors, f"Invalid response: {errors}"


def test_valid_files_return_a_rechecked_proposal() -> None:
    response = json.loads(run_from_files(*_paths("valid_minimal")))

    _assert_valid_response(response)
    assert response["status"] == "OK"
    assert response["warnings"] == []
    assert response["errors"] is None
    assert response["data_timestamp"] == "2026-11-27T21:00:00Z"
    assert response["constraint_relaxation_proposal"] is None
    check = response["constraint_compliance_check"]
    assert check["all_satisfied"] is True
    assert check["rechecked_after_rounding"] is True
    assert {item["result"] for item in check["checks"]} == {"PASS"}


def test_invalid_files_return_schema_valid_input_error() -> None:
    response = json.loads(run_from_files(*_paths("invalid_input")))

    _assert_valid_response(response)
    assert response["status"] == "INPUT_ERROR"
    assert response["data_timestamp"] is None
    assert response["proposed_trades"] == []
    assert {error["field_path"] for error in response["errors"]} == {
        "positions[0].shares",
        "base_currency",
    }
    assert {error["code"] for error in response["errors"]} == {
        "FIELD_VALUE_OUT_OF_RANGE",
        "INVALID_FIELD_VALUE",
    }


def test_malformed_json_returns_schema_valid_input_error(tmp_path: Path) -> None:
    paths = list(_paths("valid_minimal"))
    malformed_path = tmp_path / "user_objective.json"
    malformed_path.write_text('{"text": ', encoding="utf-8")
    paths[2] = malformed_path

    response = json.loads(run_from_files(*paths))

    _assert_valid_response(response)
    assert response["status"] == "INPUT_ERROR"
    assert response["errors"][0]["code"] == "INVALID_JSON"


def test_missing_file_returns_schema_valid_input_error(tmp_path: Path) -> None:
    paths = list(_paths("valid_minimal"))
    paths[0] = tmp_path / "missing.json"

    response = json.loads(run_from_files(*paths))

    _assert_valid_response(response)
    assert response["status"] == "INPUT_ERROR"
    assert response["errors"][0]["code"] == "FILE_READ_ERROR"


def test_output_schema_validation_rejects_missing_required_key() -> None:
    response = build_input_error_response(
        [
            Diagnostic(
                code=ErrorCode.INVALID_FIELD_VALUE,
                message="base_currency must be HKD",
                field_path="base_currency",
            )
        ]
    )
    del response["status"]

    with pytest.raises(ResponseValidationError):
        serialize_response(response)


@pytest.mark.parametrize("non_finite", ["NaN", "Infinity", "-Infinity", "1e999"])
def test_non_finite_numbers_return_schema_valid_input_error(
    tmp_path: Path,
    non_finite: str,
) -> None:
    paths = list(_paths("valid_minimal"))
    source = (EXAMPLES_DIR / "valid_minimal" / "portfolio_state.json").read_text(
        encoding="utf-8"
    )
    paths[0] = tmp_path / "portfolio_state.json"
    paths[0].write_text(
        source.replace('"cash_hkd": 10000.0', f'"cash_hkd": {non_finite}'),
        encoding="utf-8",
    )

    response = json.loads(run_from_files(*paths))

    _assert_valid_response(response)
    assert response["status"] == "INPUT_ERROR"
    assert response["errors"][0]["code"] == "INVALID_JSON"


def test_byte_order_mark_is_tolerated(tmp_path: Path) -> None:
    paths = list(_paths("valid_minimal"))
    source = (EXAMPLES_DIR / "valid_minimal" / "portfolio_state.json").read_text(
        encoding="utf-8"
    )
    paths[0] = tmp_path / "portfolio_state.json"
    paths[0].write_text("\ufeff" + source, encoding="utf-8")

    response = json.loads(run_from_files(*paths))

    _assert_valid_response(response)
    assert response["status"] == "OK"


def test_main_emits_a_schema_valid_proposal(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = main([str(path) for path in _paths("valid_minimal")])

    response = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    _assert_valid_response(response)
    assert response["status"] == "OK"
    assert response["errors"] is None


def test_data_timestamp_takes_the_earlier_input(tmp_path: Path) -> None:
    paths = list(_paths("valid_minimal"))
    market = (EXAMPLES_DIR / "valid_minimal" / "market_data.json").read_text(
        encoding="utf-8"
    )
    paths[1] = tmp_path / "market_data.json"
    paths[1].write_text(
        market.replace(
            '"as_of": "2026-11-27T21:00:00Z"',
            '"as_of": "2026-11-27T20:00:00Z"',
        ),
        encoding="utf-8",
    )

    response = json.loads(run_from_files(*paths))

    _assert_valid_response(response)
    assert response["data_timestamp"] == "2026-11-27T20:00:00Z"


def test_non_utc_offset_is_normalised_to_z(tmp_path: Path) -> None:
    paths = list(_paths("valid_minimal"))
    portfolio = (EXAMPLES_DIR / "valid_minimal" / "portfolio_state.json").read_text(
        encoding="utf-8"
    )
    paths[0] = tmp_path / "portfolio_state.json"
    paths[0].write_text(
        portfolio.replace(
            '"as_of": "2026-11-27T21:00:00Z"',
            '"as_of": "2026-11-28T05:00:00+08:00"',
        ),
        encoding="utf-8",
    )

    response = json.loads(run_from_files(*paths))

    _assert_valid_response(response)
    assert response["data_timestamp"] == "2026-11-27T21:00:00Z"


def test_oversized_input_is_rejected_before_parsing(tmp_path: Path) -> None:
    paths = list(_paths("valid_minimal"))
    oversized = tmp_path / "portfolio_state.json"
    # 3 KB of valid JSON, above the 2 KB cap used by this test.
    oversized.write_text(
        json.dumps({"padding": "x" * 3072})[:-1] + ',"padding2":"y"}\n',
        encoding="utf-8",
    )
    paths[0] = oversized

    response = json.loads(run_from_files(*paths, max_input_bytes=2048))

    _assert_valid_response(response)
    assert response["status"] == "INPUT_ERROR"
    assert response["errors"][0]["code"] == "INPUT_TOO_LARGE"
    assert response["errors"][0]["field_path"] is None
    assert str(2048) in response["errors"][0]["message"]
    assert "xxxx" not in response["errors"][0]["message"]


def test_output_validation_failure_is_reported_instead_of_raised(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def broken_response(*_: object, **__: object) -> dict[str, object]:
        return {"status": "OK"}

    monkeypatch.setattr(pipeline, "build_ok_response", broken_response)

    exit_code = api.main([str(path) for path in _paths("valid_minimal")])
    captured = capsys.readouterr()

    response = json.loads(captured.out)
    _assert_valid_response(response)
    assert response["status"] == "OUTPUT_VALIDATION_FAILED"
    assert response["errors"][0]["code"] == "OUTPUT_VALIDATION_FAILED"
    # The real contract violation is carried through, not a traceback.
    assert "required property" in response["errors"][0]["message"]
    assert exit_code == 0
    assert "Traceback" not in captured.err


def test_structured_log_records_are_complete_and_value_free(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = api.main([str(path) for path in _paths("valid_minimal")])
    captured = capsys.readouterr()

    records = [
        json.loads(line) for line in captured.err.splitlines() if line.strip()
    ]
    assert exit_code == 0
    assert records, "the CLI must emit at least one structured log record"

    record = records[-1]
    assert record["event"] == "validation_completed"
    assert record["status"] == "OK"
    assert record["document_count"] == 4
    assert record["error_count"] == 0
    assert record["code"] is None
    assert record["request_id"].startswith("req_")
    assert isinstance(record["duration_ms"], float)
    assert record["level"] == "INFO"
    assert record["module"] == "api"
    assert str(record["ts"]).endswith("Z")

    for leaked in ("AAA", "BBB", "Technology", "Maximize the Sharpe", "10000"):
        assert leaked not in captured.err

    # stdout stays pure JSON: the log never shares that channel.
    assert json.loads(captured.out)["status"] == "OK"


NOW = datetime(2026, 11, 27, 21, 0, tzinfo=UTC)


@pytest.mark.parametrize("example", ["valid_minimal"])
def test_normalized_examples_return_a_proposal(example: str) -> None:
    response = json.loads(run_from_files(*_paths(example), now=NOW))

    _assert_valid_response(response)
    assert response["status"] == "OK"
    assert response["assumptions"], "normalization always registers assumptions"
    assert response["warnings"] == []
    assert response["proposed_trades"], "a rounded plan is the point of the call"


def test_missing_volatility_stops_the_request_without_a_number() -> None:
    response = json.loads(run_from_files(*_paths("insufficient_data"), now=NOW))

    _assert_valid_response(response)
    assert response["status"] == "DATA_INSUFFICIENT"
    # A failure carries the reason once, in `errors`; `warnings` stays empty so
    # the same missing datum is not reported in both channels.
    assert [error["code"] for error in response["errors"]] == ["MISSING_VOLATILITY"]
    assert response["errors"][0]["field_path"] == "assets"
    assert response["warnings"] == []
    assert response["proposed_trades"] == []
    assert response["constraint_compliance_check"] is None


def test_zero_cost_assumption_is_recorded_when_costs_are_absent(
    tmp_path: Path,
) -> None:
    paths = list(_paths("valid_minimal"))
    config = json.loads(
        (EXAMPLES_DIR / "valid_minimal" / "calculation_config.json").read_text(
            encoding="utf-8"
        )
    )
    del config["transaction_costs"]
    paths[3] = tmp_path / "calculation_config.json"
    paths[3].write_text(json.dumps(config), encoding="utf-8")

    response = json.loads(run_from_files(*paths, now=NOW))

    _assert_valid_response(response)
    assert (
        response["assumptions"].count(
            "Transaction costs are assumed to be zero because no cost "
            "configuration was supplied."
        )
        == 1
    )


def test_naive_clock_is_rejected_instead_of_raising(tmp_path: Path) -> None:
    paths = list(_paths("valid_minimal"))
    config = json.loads(
        (EXAMPLES_DIR / "valid_minimal" / "calculation_config.json").read_text(
            encoding="utf-8"
        )
    )
    del config["transaction_costs"]
    config["data_policy"]["max_data_age_seconds"] = 86400
    paths[3] = tmp_path / "calculation_config.json"
    paths[3].write_text(json.dumps(config), encoding="utf-8")

    response = json.loads(
        run_from_files(*paths, now=datetime(2026, 11, 27, 21, 0))
    )

    _assert_valid_response(response)
    assert response["status"] == "INPUT_ERROR"
    assert [error["code"] for error in response["errors"]] == ["INVALID_CLOCK"]
    assert response["errors"][0]["message"] == "now must be timezone-aware"
    assert response["errors"][0]["field_path"] is None
    # The failure response carries the same cost assumption as a success would.
    assert (
        "Transaction costs are assumed to be zero because no cost "
        "configuration was supplied." in response["assumptions"]
    )

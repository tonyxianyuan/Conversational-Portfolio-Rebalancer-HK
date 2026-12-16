"""Omitted risk inputs derive from the return series, or fail closed.

P6.2: a prices-plus-returns file with no correlation matrix and no beta still
produces a full proposal, because normalization derives both from the supplied
simple daily returns. A supplied value always wins, and a series that cannot
support a requested statistic returns ``DATA_INSUFFICIENT`` rather than zero.
"""

import copy
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator, FormatChecker

from portfolio_rebalancer.api import run_from_files
from portfolio_rebalancer.codes import ErrorCode
from portfolio_rebalancer.models import (
    MarketData,
    PipelineFailure,
    ReturnSeries,
)
from portfolio_rebalancer.normalization import (
    NormalizedState,
    normalize,
    resolve_risk_inputs,
)
from portfolio_rebalancer.numerical import (
    DerivedRiskStatistics,
    derive_risk_statistics,
)
from portfolio_rebalancer.validation import InputError, ValidatedInputs, validate_inputs

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = ROOT / "examples"
RESPONSE_SCHEMA_PATH = ROOT / "schemas" / "rebalancing_response.schema.json"
INPUT_FILENAMES = (
    "portfolio_state.json",
    "market_data.json",
    "user_objective.json",
    "calculation_config.json",
)
NOW = datetime(2026, 11, 27, 21, 0, tzinfo=UTC)

# The valid_minimal fixture's four complete rows, in universe order (AAA, BBB,
# CCC), with the reference statistics computed from first principles.
FIXTURE_ROWS = (
    {"AAA": 0.004, "BBB": -0.002, "CCC": 0.001},
    {"AAA": -0.006, "BBB": 0.003, "CCC": -0.002},
    {"AAA": 0.008, "BBB": 0.001, "CCC": 0.004},
    {"AAA": 0.002, "BBB": -0.004, "CCC": 0.003},
)
FIXTURE_CORRELATION = (
    (1.0, -0.40059637, 0.89871703),
    (-0.40059637, 1.0, -0.52678658),
    (0.89871703, -0.52678658, 1.0),
)
FIXTURE_BETAS = (2.21428571, -0.10714286, 0.89285714)


def _documents(fixture: str = "valid_minimal") -> dict[str, dict[str, Any]]:
    base = EXAMPLES_DIR / fixture
    return {
        name: json.loads((base / name).read_text(encoding="utf-8"))
        for name in INPUT_FILENAMES
    }


def _without_risk_inputs(
    documents: dict[str, dict[str, Any]],
    *,
    keep_matrix: bool,
    keep_betas: bool,
) -> None:
    market = documents["market_data.json"]
    if not keep_matrix:
        del market["correlation_matrix_90d"]
    if not keep_betas:
        for asset in market["assets"]:
            del asset["beta"]


def _series(rows: list[dict[str, Any]]) -> ReturnSeries:
    return ReturnSeries.model_validate_json(
        json.dumps(
            {
                "frequency": "DAILY",
                "return_type": "SIMPLE",
                "rows": [
                    {"date": f"2026-11-{day:02d}", "returns": row}
                    for day, row in enumerate(rows, start=20)
                ],
            }
        )
    )


def _validated(documents: dict[str, dict[str, Any]]) -> ValidatedInputs:
    result = validate_inputs(
        documents["portfolio_state.json"],
        documents["market_data.json"],
        documents["user_objective.json"],
        documents["calculation_config.json"],
    )
    assert isinstance(result, ValidatedInputs), result
    return result


def _pipeline_failure(outcome: object) -> PipelineFailure:
    assert isinstance(outcome, PipelineFailure), outcome
    return outcome


def _statistics(outcome: object) -> DerivedRiskStatistics:
    assert isinstance(outcome, DerivedRiskStatistics), outcome
    return outcome


def _run(documents: dict[str, dict[str, Any]], tmp_path: Path) -> dict[str, Any]:
    paths = []
    for name in INPUT_FILENAMES:
        path = tmp_path / name
        path.write_text(json.dumps(documents[name]), encoding="utf-8")
        paths.append(path)
    payload: dict[str, Any] = json.loads(
        run_from_files(*paths, now=NOW)
    )
    return payload


def _response_errors(response: object) -> list[object]:
    schema = json.loads(RESPONSE_SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    return list(validator.iter_errors(response))


def test_derive_statistics_matches_hand_computed_correlation_and_betas() -> None:
    statistics = _statistics(
        derive_risk_statistics(
            _series(list(FIXTURE_ROWS)),
            ("AAA", "BBB", "CCC"),
            derive_correlation=True,
            derive_betas=True,
        )
    )

    assert statistics.complete_rows == 4
    assert statistics.correlation is not None
    assert statistics.betas is not None
    for actual_row, expected_row in zip(
        statistics.correlation, FIXTURE_CORRELATION, strict=True
    ):
        assert actual_row == pytest.approx(expected_row, abs=1e-8)
    assert statistics.betas == pytest.approx(FIXTURE_BETAS, abs=1e-8)
    # A correlation matrix has unit diagonal exactly, not approximately.
    assert all(row[index] == 1.0 for index, row in enumerate(statistics.correlation))


def test_incomplete_rows_and_extra_tickers_do_not_change_the_statistics() -> None:
    rows = [
        *FIXTURE_ROWS,
        {"AAA": 0.5, "BBB": -0.5},  # missing CCC: not complete
        {"CCC": 0.9},  # missing two universe tickers: not complete
    ]
    with_extra = [dict(row, ZZZ=0.75) for row in FIXTURE_ROWS]
    base = _statistics(
        derive_risk_statistics(
            _series(list(FIXTURE_ROWS)),
            ("AAA", "BBB", "CCC"),
            derive_correlation=True,
            derive_betas=True,
        )
    )
    partial = _statistics(
        derive_risk_statistics(
            _series(rows),
            ("AAA", "BBB", "CCC"),
            derive_correlation=True,
            derive_betas=True,
        )
    )
    extra = _statistics(
        derive_risk_statistics(
            _series(with_extra),
            ("AAA", "BBB", "CCC"),
            derive_correlation=True,
            derive_betas=True,
        )
    )

    def flattened(
        statistics: DerivedRiskStatistics,
    ) -> list[float]:
        assert statistics.correlation is not None
        return [
            value
            for row in statistics.correlation
            for value in row
        ]

    assert partial.complete_rows == 4
    assert flattened(partial) == pytest.approx(flattened(base))
    assert partial.betas == pytest.approx(base.betas)
    assert flattened(extra) == pytest.approx(flattened(base))
    assert extra.betas == pytest.approx(base.betas)


def test_derive_statistics_refuses_a_series_missing_a_universe_ticker() -> None:
    rows = [
        {key: value for key, value in row.items() if key != "CCC"}
        for row in FIXTURE_ROWS
    ]

    failure = _pipeline_failure(
        derive_risk_statistics(
            _series(rows),
            ("AAA", "BBB", "CCC"),
            derive_correlation=True,
            derive_betas=True,
        )
    )

    assert failure.status == "DATA_INSUFFICIENT"
    assert [error.code for error in failure.diagnostics] == [
        ErrorCode.MISSING_RETURN_SERIES
    ]
    assert failure.diagnostics[0].field_path == "return_series"
    assert "CCC" in failure.diagnostics[0].message


def test_derive_statistics_requires_at_least_two_complete_rows() -> None:
    rows = [
        {"AAA": 0.004, "BBB": -0.002, "CCC": 0.001},
        {"AAA": -0.006, "BBB": 0.003},
        {"BBB": 0.002},
    ]

    failure = _pipeline_failure(
        derive_risk_statistics(
            _series(rows),
            ("AAA", "BBB", "CCC"),
            derive_correlation=True,
            derive_betas=True,
        )
    )

    assert failure.status == "DATA_INSUFFICIENT"
    assert [error.code for error in failure.diagnostics] == [
        ErrorCode.MISSING_RETURN_SERIES
    ]
    assert failure.diagnostics[0].message


def test_zero_variance_asset_blocks_correlation_not_beta_only() -> None:
    rows = [
        {"AAA": 0.001, "BBB": -0.002, "CCC": 0.001},
        {"AAA": 0.001, "BBB": 0.003, "CCC": -0.002},
        {"AAA": 0.001, "BBB": 0.001, "CCC": 0.004},
        {"AAA": 0.001, "BBB": -0.004, "CCC": 0.003},
    ]

    correlation_failure = _pipeline_failure(
        derive_risk_statistics(
            _series(rows),
            ("AAA", "BBB", "CCC"),
            derive_correlation=True,
            derive_betas=False,
        )
    )
    beta_only = _statistics(
        derive_risk_statistics(
            _series(rows),
            ("AAA", "BBB", "CCC"),
            derive_correlation=False,
            derive_betas=True,
        )
    )

    assert correlation_failure.status == "DATA_INSUFFICIENT"
    assert [error.code for error in correlation_failure.diagnostics] == [
        ErrorCode.MISSING_RETURN_SERIES
    ]
    assert "AAA" in correlation_failure.diagnostics[0].message
    assert beta_only.correlation is None
    assert beta_only.betas is not None
    assert beta_only.betas[0] == pytest.approx(0.0, abs=1e-12)


def test_zero_variance_equal_weighted_market_blocks_beta_derivation() -> None:
    rows = [
        {"AAA": 0.01, "BBB": -0.01, "CCC": 0.0},
        {"AAA": -0.02, "BBB": 0.01, "CCC": 0.01},
        {"AAA": 0.005, "BBB": -0.005, "CCC": 0.0},
    ]

    failure = _pipeline_failure(
        derive_risk_statistics(
            _series(rows),
            ("AAA", "BBB", "CCC"),
            derive_correlation=False,
            derive_betas=True,
        )
    )

    assert failure.status == "DATA_INSUFFICIENT"
    assert [error.code for error in failure.diagnostics] == [
        ErrorCode.MISSING_RETURN_SERIES
    ]
    assert failure.diagnostics[0].message


def test_market_data_model_refuses_omission_without_a_return_series() -> None:
    market = _documents()["market_data.json"]
    del market["correlation_matrix_90d"]
    del market["return_series"]

    with pytest.raises(Exception, match="return_series is required"):
        MarketData.model_validate_json(json.dumps(market))

    market_without_beta = _documents()["market_data.json"]
    del market_without_beta["return_series"]
    del market_without_beta["assets"][0]["beta"]
    with pytest.raises(Exception, match="return_series is required"):
        MarketData.model_validate_json(json.dumps(market_without_beta))


def test_boundary_validation_requires_a_series_for_omitted_risk() -> None:
    documents = _documents()
    _without_risk_inputs(documents, keep_matrix=False, keep_betas=False)
    del documents["market_data.json"]["return_series"]

    result = validate_inputs(
        documents["portfolio_state.json"],
        documents["market_data.json"],
        documents["user_objective.json"],
        documents["calculation_config.json"],
    )

    assert isinstance(result, InputError)
    assert [(error.code, error.field_path) for error in result.errors] == [
        (ErrorCode.REQUIRED_FIELD_MISSING, "return_series")
    ]


def test_normalization_derives_omitted_matrix_and_betas() -> None:
    documents = _documents()
    _without_risk_inputs(documents, keep_matrix=False, keep_betas=False)

    state = normalize(_validated(documents), now=NOW)

    assert isinstance(state, NormalizedState), state
    resolved = state.inputs.market_data
    assert resolved.correlation_matrix_90d is not None
    assert resolved.correlation_matrix_90d.tickers == ["AAA", "BBB", "CCC"]
    for actual_row, expected_row in zip(
        resolved.correlation_matrix_90d.values, FIXTURE_CORRELATION, strict=True
    ):
        assert actual_row == pytest.approx(list(expected_row), abs=1e-8)
    assert [
        asset.require_beta() for asset in resolved.assets
    ] == pytest.approx(list(FIXTURE_BETAS), abs=1e-8)
    assert state.covariance is not None
    assert any(
        "correlation_matrix_90d was derived" in item for item in state.assumptions
    )
    assert any("Beta was derived for 3 asset" in item for item in state.assumptions)
    assert not any("derived" in warning.message for warning in state.warnings)


def test_supplied_risk_values_win_over_the_return_series() -> None:
    documents = _documents()
    market = documents["market_data.json"]
    supplied_matrix = copy.deepcopy(market["correlation_matrix_90d"])
    supplied_betas = [asset["beta"] for asset in market["assets"]]
    for row in market["return_series"]["rows"]:
        row["returns"] = {"AAA": 0.9, "BBB": -0.9, "CCC": 0.5}

    result = resolve_risk_inputs(_validated(documents), ("AAA", "BBB", "CCC"))

    assert not isinstance(result, PipelineFailure), result
    resolved, assumptions = result
    assert assumptions == ()
    assert resolved.market_data.correlation_matrix_90d is not None
    assert (
        resolved.market_data.correlation_matrix_90d.values
        == supplied_matrix["values"]
    )
    assert [asset.beta for asset in resolved.market_data.assets] == supplied_betas


def test_only_the_omitted_risk_input_is_derived() -> None:
    matrix_only = _documents()
    _without_risk_inputs(matrix_only, keep_matrix=True, keep_betas=False)
    supplied_matrix = copy.deepcopy(
        matrix_only["market_data.json"]["correlation_matrix_90d"]
    )
    state = normalize(_validated(matrix_only), now=NOW)
    assert isinstance(state, NormalizedState), state
    assert state.inputs.market_data.correlation_matrix_90d is not None
    assert (
        state.inputs.market_data.correlation_matrix_90d.values
        == supplied_matrix["values"]
    )
    assert (
        sum("Beta was derived" in item for item in state.assumptions) == 1
    )
    assert any("Position weights are computed" in item for item in state.assumptions)
    assert not any(
        "correlation_matrix_90d was derived" in item for item in state.assumptions
    )

    beta_only = _documents()
    _without_risk_inputs(beta_only, keep_matrix=False, keep_betas=True)
    supplied_betas = [
        asset["beta"] for asset in beta_only["market_data.json"]["assets"]
    ]
    beta_state = normalize(_validated(beta_only), now=NOW)
    assert isinstance(beta_state, NormalizedState), beta_state
    assert [
        asset.beta for asset in beta_state.inputs.market_data.assets
    ] == supplied_betas
    assert beta_state.inputs.market_data.correlation_matrix_90d is not None
    assert (
        sum(
            "correlation_matrix_90d was derived" in item
            for item in beta_state.assumptions
        )
        == 1
    )
    assert any(
        "Position weights are computed" in item
        for item in beta_state.assumptions
    )
    assert not any("Beta was derived" in item for item in beta_state.assumptions)


def test_prices_plus_returns_without_matrix_or_beta_produces_a_proposal(
    tmp_path: Path,
) -> None:
    documents = _documents()
    _without_risk_inputs(documents, keep_matrix=False, keep_betas=False)

    response = _run(documents, tmp_path)

    assert _response_errors(response) == []
    assert response["status"] == "OK"
    assert response["errors"] is None
    assert response["proposed_trades"]
    for section in (
        "pre_post_metrics",
        "sector_exposures_pre_post",
        "factor_exposures",
        "realized_gain_loss_summary",
        "constraint_compliance_check",
        "execution_notes",
    ):
        assert response[section] is not None, section
    assumptions = response["assumptions"]
    assert any("correlation_matrix_90d was derived" in item for item in assumptions)
    assert any("Beta was derived" in item for item in assumptions)
    assert "supplied or derived" in response["pre_post_metrics"]["beta"]["method"]
    assert (
        "supplied or derived"
        in response["pre_post_metrics"]["volatility"]["method"]
    )


def test_uncovered_return_series_for_omitted_risk_is_data_insufficient(
    tmp_path: Path,
) -> None:
    documents = _documents()
    _without_risk_inputs(documents, keep_matrix=False, keep_betas=False)
    for row in documents["market_data.json"]["return_series"]["rows"]:
        del row["returns"]["CCC"]

    response = _run(documents, tmp_path)

    assert _response_errors(response) == []
    assert response["status"] == "DATA_INSUFFICIENT"
    assert response["proposed_trades"] == []
    assert response["constraint_relaxation_proposal"] is None
    assert [error["code"] for error in response["errors"]] == [
        "MISSING_RETURN_SERIES"
    ]
    assert response["errors"][0]["field_path"] == "return_series"
    assert "CCC" in response["errors"][0]["message"]
    assert response["pre_post_metrics"] is None


def test_beta_only_derivation_keeps_a_supplied_matrix_and_returns_a_proposal(
    tmp_path: Path,
) -> None:
    documents = _documents()
    _without_risk_inputs(documents, keep_matrix=True, keep_betas=False)

    response = _run(documents, tmp_path)

    assert _response_errors(response) == []
    assert response["status"] == "OK"
    assert response["proposed_trades"]
    assert any("Beta was derived" in item for item in response["assumptions"])
    assert not any(
        "correlation_matrix_90d was derived" in item
        for item in response["assumptions"]
    )
    assert response["pre_post_metrics"]["beta"]["pre"] == pytest.approx(
        0.458188, abs=1e-6
    )


def test_two_complete_rows_are_enough_for_a_finite_derivation() -> None:
    rows = [
        {"AAA": 0.01, "BBB": 0.006, "CCC": 0.002},
        {"AAA": -0.01, "BBB": -0.006, "CCC": -0.002},
    ]

    statistics = _statistics(
        derive_risk_statistics(
            _series(rows),
            ("AAA", "BBB", "CCC"),
            derive_correlation=True,
            derive_betas=True,
        )
    )

    assert statistics.complete_rows == 2
    assert statistics.correlation is not None
    flattened = [value for row in statistics.correlation for value in row]
    assert flattened == pytest.approx([1.0] * 9, abs=1e-12)
    assert statistics.betas == pytest.approx(
        (0.01 / 0.006, 1.0, 0.002 / 0.006), abs=1e-9
    )


def test_derived_beta_outside_the_contract_range_is_data_insufficient(
    tmp_path: Path,
) -> None:
    documents = _documents()
    _without_risk_inputs(documents, keep_matrix=False, keep_betas=False)
    documents["market_data.json"]["return_series"]["rows"] = [
        {"date": "2026-11-26", "returns": {"AAA": 0.5, "BBB": -0.5, "CCC": 0.002}},
        {"date": "2026-11-27", "returns": {"AAA": -0.5, "BBB": 0.5, "CCC": 0.0}},
    ]

    state = normalize(_validated(documents), now=NOW)
    failure = _pipeline_failure(state)
    assert failure.status == "DATA_INSUFFICIENT"
    assert [error.code for error in failure.diagnostics] == [
        ErrorCode.MISSING_RETURN_SERIES
    ]
    assert failure.diagnostics[0].field_path == "return_series"
    assert "[-10, 10]" in failure.diagnostics[0].message

    response = _run(documents, tmp_path)
    assert _response_errors(response) == []
    assert response["status"] == "DATA_INSUFFICIENT"
    assert response["proposed_trades"] == []
    assert [error["code"] for error in response["errors"]] == [
        "MISSING_RETURN_SERIES"
    ]
    assert response["errors"][0]["field_path"] == "return_series"


def test_extreme_derived_betas_do_not_block_supplied_ones(
    tmp_path: Path,
) -> None:
    documents = _documents()
    _without_risk_inputs(documents, keep_matrix=False, keep_betas=True)
    market = documents["market_data.json"]
    market["assets"][0]["beta"] = 1.0
    market["assets"][1]["beta"] = -1.0
    del market["assets"][2]["beta"]
    market["return_series"]["rows"] = [
        {"date": "2026-11-26", "returns": {"AAA": 0.5, "BBB": -0.5, "CCC": 0.002}},
        {"date": "2026-11-27", "returns": {"AAA": -0.5, "BBB": 0.5, "CCC": 0.0}},
    ]

    state = normalize(_validated(documents), now=NOW)
    assert isinstance(state, NormalizedState), state
    assert [asset.beta for asset in state.inputs.market_data.assets][:2] == [
        1.0,
        -1.0,
    ]
    assert state.inputs.market_data.assets[2].beta == pytest.approx(3.0, abs=1e-9)

    response = _run(documents, tmp_path)
    assert _response_errors(response) == []
    assert response["status"] == "OK"


def test_mixed_per_asset_derivation_keeps_supplied_betas(
    tmp_path: Path,
) -> None:
    documents = _documents()
    market = documents["market_data.json"]
    del market["correlation_matrix_90d"]
    supplied = [asset["beta"] for asset in market["assets"][1:]]
    del market["assets"][0]["beta"]

    state = normalize(_validated(documents), now=NOW)
    assert isinstance(state, NormalizedState), state
    resolved = state.inputs.market_data
    assert resolved.assets[0].beta == pytest.approx(FIXTURE_BETAS[0], abs=1e-8)
    assert [asset.beta for asset in resolved.assets[1:]] == supplied
    assert any("Beta was derived for 1 asset" in item for item in state.assumptions)
    assert any(
        "correlation_matrix_90d was derived" in item for item in state.assumptions
    )

    response = _run(documents, tmp_path)
    assert _response_errors(response) == []
    assert response["status"] == "OK"
    assert response["proposed_trades"]
    assert "supplied or derived" in response["pre_post_metrics"]["beta"]["method"]

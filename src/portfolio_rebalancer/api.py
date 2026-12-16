"""Local four-file entry point: inputs in, a schema-valid response out.

This module owns the boundary side effects — reading the four JSON files with
the input-size cap, validating the assembled response against the published
schema, serialising it to stdout, and writing the one structured log record to
stderr. The stage wiring lives in ``pipeline.py``.
"""

import argparse
import json
import logging
import math
import sys
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from portfolio_rebalancer.codes import ErrorCode
from portfolio_rebalancer.logging_config import configure_logging, new_request_id
from portfolio_rebalancer.models import Diagnostic
from portfolio_rebalancer.pipeline import run_pipeline, run_preflight
from portfolio_rebalancer.serialization import (
    ResponseValidationError,
    build_check_report,
    build_input_error_response,
    build_output_validation_failure_response,
    serialize_check_report,
    serialize_response,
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

# Last-resort check report used only when even a preflight report would fail
# its own schema, or when an unexpected exception escapes `--check-only`.
_FIXED_CHECK_FALLBACK_RESPONSE: dict[str, object] = {
    "mode": "check_only",
    "status": "OUTPUT_VALIDATION_FAILED",
    "data_timestamp": None,
    "assumptions": [],
    "warnings": [],
    "errors": [
        {
            "code": str(ErrorCode.OUTPUT_VALIDATION_FAILED),
            "message": "preflight validation failed and the fixed fallback was used",
            "field_path": None,
        }
    ],
    "proposed_trades": [],
}
_FIXED_CHECK_FALLBACK_JSON = (
    json.dumps(_FIXED_CHECK_FALLBACK_RESPONSE, indent=2, ensure_ascii=False) + "\n"
)


def _reject_non_finite_constant(value: str) -> float:
    raise ValueError(f"non-finite JSON number {value} is not allowed")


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


def _render_check_payload(payload: dict[str, object]) -> tuple[str, int]:
    """Validate and serialise a preflight report; a violation is degraded."""

    try:
        return serialize_check_report(payload), 0
    except ResponseValidationError:
        return _FIXED_CHECK_FALLBACK_JSON, 2


def _render_payload(payload: dict[str, object]) -> tuple[str, int]:
    """Validate and serialise a response; a contract violation becomes a status.

    A first contract violation is answered by the minimal
    ``OUTPUT_VALIDATION_FAILED`` response carrying the real contract paths; if
    even that response is rejected, the fixed document is returned with exit
    code 2 so the degraded path is visible.
    """

    try:
        return serialize_response(payload), 0
    except ResponseValidationError as error:
        return _fallback_output(error)


def _respond(
    documents: dict[str, object],
    *,
    now: datetime | None,
    request_id: str,
) -> tuple[str, int]:
    """Run the pipeline and render its response; never raise past this point.

    The pipeline maps known stage exceptions (arithmetic, contract, value) to
    statuses. This final boundary catches anything else a future change might
    raise and returns the schema-valid fixed fallback with exit code 2, so no
    traceback reaches a caller and no exception message is echoed.
    """

    try:
        payload = run_pipeline(
            portfolio_state=documents["portfolio_state"],
            market_data=documents["market_data"],
            user_objective=documents["user_objective"],
            calculation_config=documents["calculation_config"],
            now=now,
            request_id=request_id,
        )
        return _render_payload(payload)
    except Exception:  # noqa: BLE001 - last-resort boundary, see docstring
        return _FIXED_FALLBACK_JSON, 2


def _respond_check(
    documents: dict[str, object],
    *,
    now: datetime | None,
    request_id: str,
) -> tuple[str, int]:
    """Run the validation-and-normalization preflight; never raise past here."""

    try:
        payload = run_preflight(
            portfolio_state=documents["portfolio_state"],
            market_data=documents["market_data"],
            user_objective=documents["user_objective"],
            calculation_config=documents["calculation_config"],
            now=now,
            request_id=request_id,
        )
        return _render_check_payload(payload)
    except Exception:  # noqa: BLE001 - last-resort boundary, see docstring
        return _FIXED_CHECK_FALLBACK_JSON, 2


def run_from_files(
    portfolio_state_path: Path,
    market_data_path: Path,
    user_objective_path: Path,
    calculation_config_path: Path,
    *,
    max_input_bytes: int = MAX_INPUT_BYTES,
    now: datetime | None = None,
    request_id: str | None = None,
) -> str:
    """Read four JSON files and return a schema-valid response string."""

    active_request_id = request_id or new_request_id()
    paths = {
        "portfolio_state": portfolio_state_path,
        "market_data": market_data_path,
        "user_objective": user_objective_path,
        "calculation_config": calculation_config_path,
    }
    documents, read_errors = _read_documents(paths, max_input_bytes)
    if read_errors:
        return _render_payload(build_input_error_response(read_errors))[0]
    return _respond(documents, now=now, request_id=active_request_id)[0]


def run_check_from_files(
    portfolio_state_path: Path,
    market_data_path: Path,
    user_objective_path: Path,
    calculation_config_path: Path,
    *,
    max_input_bytes: int = MAX_INPUT_BYTES,
    now: datetime | None = None,
    request_id: str | None = None,
) -> str:
    """Read four JSON files and return a schema-valid preflight report string.

    The preflight validates and normalizes the files and proposes no trades;
    it does not solve, verify, or analyze. Read failures become the report's
    ``INPUT_ERROR`` diagnostics.
    """

    active_request_id = request_id or new_request_id()
    paths = {
        "portfolio_state": portfolio_state_path,
        "market_data": market_data_path,
        "user_objective": user_objective_path,
        "calculation_config": calculation_config_path,
    }
    documents, read_errors = _read_documents(paths, max_input_bytes)
    if read_errors:
        output, _ = _render_check_payload(
            build_check_report(
                status="INPUT_ERROR",
                data_timestamp=None,
                errors=read_errors,
            )
        )
        return output
    return _respond_check(documents, now=now, request_id=active_request_id)[0]


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate four portfolio-rebalancing input files and print one "
            "schema-valid JSON response. Decision support only: no order is "
            "sent."
        )
    )
    parser.add_argument("portfolio_state", type=Path)
    parser.add_argument("market_data", type=Path)
    parser.add_argument("user_objective", type=Path)
    parser.add_argument("calculation_config", type=Path)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help=(
            "validate and normalize the four files, print the diagnostics, "
            "and stop without proposing trades"
        ),
    )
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

    With ``--check-only`` stdout carries a ``check_only`` preflight report
    (schema ``check_report``) instead of a rebalancing response. Exit codes:
    ``0`` when a contract-valid document was written (whatever its status),
    ``2`` when even that document was rejected and the fixed fallback had to
    be used.
    """

    configure_logging()
    request_id = new_request_id()
    started = time.perf_counter()
    args = _argument_parser().parse_args(argv)
    paths = {
        "portfolio_state": args.portfolio_state,
        "market_data": args.market_data,
        "user_objective": args.user_objective,
        "calculation_config": args.calculation_config,
    }
    documents, read_errors = _read_documents(paths, MAX_INPUT_BYTES)
    if args.check_only:
        if read_errors:
            output, exit_code = _render_check_payload(
                build_check_report(
                    status="INPUT_ERROR",
                    data_timestamp=None,
                    errors=read_errors,
                )
            )
        else:
            output, exit_code = _respond_check(
                documents, now=None, request_id=request_id
            )
    elif read_errors:
        output, exit_code = _render_payload(build_input_error_response(read_errors))
    else:
        output, exit_code = _respond(documents, now=None, request_id=request_id)
    _log_completed(request_id, started, output)
    sys.stdout.write(output)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

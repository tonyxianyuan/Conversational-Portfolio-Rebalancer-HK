"""Local four-file entry point for the Phase 1 validation slice."""

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path

from portfolio_rebalancer.models import Diagnostic
from portfolio_rebalancer.serialization import (
    build_input_error_response,
    build_placeholder_response,
    earliest_timestamp,
    serialize_response,
)
from portfolio_rebalancer.validation import InputError, validate_inputs

# Upload guard, not a data-quality rule: it bounds how much memory one request
# can consume before any parsing happens. Per-document shape and value limits
# live in the schemas.
MAX_INPUT_BYTES = 8 * 1024 * 1024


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
                    code="FILE_READ_ERROR",
                    message=f"{document_name}: unable to read {path.name}: {error}",
                    field_path=None,
                )
            )
            continue

        if len(raw_bytes) > max_input_bytes:
            errors.append(
                Diagnostic(
                    code="INPUT_TOO_LARGE",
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
                    code="FILE_READ_ERROR",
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
                    code="INVALID_JSON",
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
                    code="INVALID_JSON",
                    message=f"{document_name}: {error}",
                    field_path=None,
                )
            )

    return documents, errors


def run_from_files(
    portfolio_state_path: Path,
    market_data_path: Path,
    user_objective_path: Path,
    calculation_config_path: Path,
    *,
    max_input_bytes: int = MAX_INPUT_BYTES,
) -> str:
    """Read four JSON files and return a schema-valid Phase 1 response."""

    paths = {
        "portfolio_state": portfolio_state_path,
        "market_data": market_data_path,
        "user_objective": user_objective_path,
        "calculation_config": calculation_config_path,
    }
    documents, read_errors = _read_documents(paths, max_input_bytes)
    if read_errors:
        return serialize_response(build_input_error_response(read_errors))

    result = validate_inputs(
        portfolio_state=documents["portfolio_state"],
        market_data=documents["market_data"],
        user_objective=documents["user_objective"],
        calculation_config=documents["calculation_config"],
    )
    if isinstance(result, InputError):
        return serialize_response(build_input_error_response(result.errors))

    response = build_placeholder_response(
        earliest_timestamp(
            result.portfolio_state.as_of,
            result.market_data.as_of,
        )
    )
    return serialize_response(response)


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate four portfolio-rebalancing input files. In Phase 1, "
            "valid inputs return an explicit DATA_INSUFFICIENT placeholder."
        )
    )
    parser.add_argument("portfolio_state", type=Path)
    parser.add_argument("market_data", type=Path)
    parser.add_argument("user_objective", type=Path)
    parser.add_argument("calculation_config", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the local CLI; a produced decision response exits successfully."""

    args = _argument_parser().parse_args(argv)
    output = run_from_files(
        args.portfolio_state,
        args.market_data,
        args.user_objective,
        args.calculation_config,
    )
    sys.stdout.write(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

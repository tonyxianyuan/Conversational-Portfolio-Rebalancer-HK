"""The closed set of diagnostic codes carried in ``warnings`` and ``errors``.

A code is part of the public contract: callers branch on it, so a typo must be a
type error rather than a silently new code. ``Diagnostic.code`` is typed with
this enum, and the response schema additionally constrains the wire format to
``^[A-Z][A-Z0-9_]*$`` so a free string cannot slip through serialisation.

Statuses (``OK``, ``INPUT_ERROR``, ...) are a different vocabulary and are not
listed here.
"""

from enum import StrEnum


class ErrorCode(StrEnum):
    """Every diagnostic code the system may emit."""

    # Document structure, as reported by the JSON Schema layer.
    REQUIRED_FIELD_MISSING = "REQUIRED_FIELD_MISSING"
    UNEXPECTED_FIELD = "UNEXPECTED_FIELD"
    INVALID_FIELD_TYPE = "INVALID_FIELD_TYPE"
    FIELD_VALUE_OUT_OF_RANGE = "FIELD_VALUE_OUT_OF_RANGE"
    FIELD_SIZE_LIMIT_EXCEEDED = "FIELD_SIZE_LIMIT_EXCEEDED"
    INVALID_FIELD_FORMAT = "INVALID_FIELD_FORMAT"
    INVALID_FIELD_VALUE = "INVALID_FIELD_VALUE"

    # Transport and parse failures before any document semantics run.
    INVALID_JSON = "INVALID_JSON"
    INVALID_JSON_DOCUMENT = "INVALID_JSON_DOCUMENT"
    FILE_READ_ERROR = "FILE_READ_ERROR"
    INPUT_TOO_LARGE = "INPUT_TOO_LARGE"

    # Benchmark reconciliation (normalization stage).
    BENCHMARK_UNKNOWN_TICKER = "BENCHMARK_UNKNOWN_TICKER"
    BENCHMARK_WEIGHT_SUM_INVALID = "BENCHMARK_WEIGHT_SUM_INVALID"
    BENCHMARK_SECTOR_MISMATCH = "BENCHMARK_SECTOR_MISMATCH"

    # Boundary rules that the typed layer owns.
    SOFT_CONSTRAINT_UNSUPPORTED = "SOFT_CONSTRAINT_UNSUPPORTED"
    INVALID_CONSTRAINT_SHAPE = "INVALID_CONSTRAINT_SHAPE"
    DUPLICATE_TICKER = "DUPLICATE_TICKER"
    UNKNOWN_TICKER = "UNKNOWN_TICKER"
    CONSTRAINT_SELF_CONTRADICTION = "CONSTRAINT_SELF_CONTRADICTION"

    # Objective-text parsing (Agent.md §3.5).
    UNSUPPORTED_PHRASE = "UNSUPPORTED_PHRASE"
    AMBIGUOUS_PHRASE = "AMBIGUOUS_PHRASE"
    CONSTRAINT_TEXT_MISMATCH = "CONSTRAINT_TEXT_MISMATCH"
    MALFORMED_RANGE = "MALFORMED_RANGE"

    # Freshness and reconciliation (normalization stage).
    INVALID_CLOCK = "INVALID_CLOCK"
    TIMESTAMP_SKEW = "TIMESTAMP_SKEW"
    STALE_DATA = "STALE_DATA"
    REPORTED_WEIGHT_MISMATCH = "REPORTED_WEIGHT_MISMATCH"

    # Portfolio arithmetic (normalization stage).
    ZERO_NAV = "ZERO_NAV"
    BUDGET_IDENTITY_VIOLATED = "BUDGET_IDENTITY_VIOLATED"

    # Numerical invariants (numerical stage).
    CONSTRAINTS_INFEASIBLE = "CONSTRAINTS_INFEASIBLE"
    MISSING_BENCHMARK = "MISSING_BENCHMARK"
    MISSING_FACTOR_EXPOSURE = "MISSING_FACTOR_EXPOSURE"
    INVALID_CORRELATION_MATRIX = "INVALID_CORRELATION_MATRIX"
    MATRIX_NOT_PSD = "MATRIX_NOT_PSD"
    MISSING_VOLATILITY = "MISSING_VOLATILITY"
    MISSING_EXPECTED_RETURN = "MISSING_EXPECTED_RETURN"
    MISSING_COST_LOT = "MISSING_COST_LOT"
    CHECK_NOT_RECHECKABLE = "CHECK_NOT_RECHECKABLE"
    CORRELATION_UNIVERSE_MISMATCH = "CORRELATION_UNIVERSE_MISMATCH"

    # Metrics (Phase 4). An absent input is unavailable, never zero.
    MISSING_RETURN_SERIES = "MISSING_RETURN_SERIES"
    ZERO_DENOMINATOR = "ZERO_DENOMINATOR"
    METRIC_NOT_FINITE = "METRIC_NOT_FINITE"

    # Optimization stage.
    OPTIMIZATION_FAILED = "OPTIMIZATION_FAILED"
    SOLVER_RESULT_INVALID = "SOLVER_RESULT_INVALID"

    # Contract and lifecycle conditions.
    CONTRACT_SCHEMA_ERROR = "CONTRACT_SCHEMA_ERROR"
    OUTPUT_VALIDATION_FAILED = "OUTPUT_VALIDATION_FAILED"

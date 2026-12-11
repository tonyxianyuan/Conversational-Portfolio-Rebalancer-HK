"""Typed boundary models for the four versioned input documents."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from typing import Annotated, ClassVar, Literal

from pydantic import (
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from portfolio_rebalancer.codes import ErrorCode
from portfolio_rebalancer.constraint_rules import check_constraint_shape


def _coerce_integral_number(value: object) -> object:
    """Accept integral floats such as ``100.0``, exactly as JSON Schema does.

    JSON Schema draft 2020-12 treats any number with a zero fractional part as
    an ``integer``, but pydantic strict mode rejects ``100.0`` for ``int``.
    Without this coercion the schema would accept a document that the typed
    model refuses, turning a valid input into a false rejection.
    """

    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


Ticker = Annotated[str, StringConstraints(pattern=r"^[A-Z0-9.-]{1,20}$")]
ShortText = Annotated[str, StringConstraints(min_length=1, max_length=100)]
UnitInterval = Annotated[float, Field(ge=0, le=1)]
SchemaInt = Annotated[int, BeforeValidator(_coerce_integral_number)]
CorrelationRow = Annotated[
    list[Annotated[float, Field(ge=-1, le=1)]],
    Field(max_length=500),
]


class TickerPolicyError(ValueError):
    """A duplicate or unknown ticker, carrying its stable code and document path."""

    def __init__(self, code: ErrorCode, path: str, detail: str) -> None:
        self.code = code
        self.path = path
        self.detail = detail
        super().__init__(f"{path}: {detail}")


def _duplicate_ticker_error(
    tickers: Sequence[str],
    prefix: str,
) -> TickerPolicyError | None:
    """Return the first repeated ticker as a path-precise policy error."""

    first_seen: dict[str, int] = {}
    for index, ticker in enumerate(tickers):
        if ticker in first_seen:
            return TickerPolicyError(
                code=ErrorCode.DUPLICATE_TICKER,
                path=f"{prefix}[{index}].ticker",
                detail=(
                    f"{ticker} repeats {prefix}[{first_seen[ticker]}].ticker; "
                    "each ticker may appear once"
                ),
            )
        first_seen[ticker] = index
    return None


@dataclass(frozen=True)
class Diagnostic:
    """A stable, serializable validation diagnostic."""

    code: ErrorCode
    message: str
    field_path: str | None


def distinct_diagnostics(items: Sequence[Diagnostic]) -> tuple[Diagnostic, ...]:
    """Keep the first occurrence of each condition, so one absence is one line.

    Two metrics can depend on the same missing input, and a warning repeated per
    metric would read as several problems. The key is the whole diagnostic, not
    just its code: two different conditions may share a code and are still two
    lines.
    """

    seen: set[tuple[str, str, str | None]] = set()
    ordered: list[Diagnostic] = []
    for item in items:
        key = (item.code.value, item.message, item.field_path)
        if key in seen:
            continue
        seen.add(key)
        ordered.append(item)
    return tuple(ordered)


PipelineStatus = Literal[
    "INPUT_ERROR",
    "INFEASIBLE",
    "DATA_INSUFFICIENT",
    "OPTIMIZATION_FAILED",
    "NUMERICAL_ERROR",
]


@dataclass(frozen=True)
class PipelineFailure:
    """A stage outcome that must become a non-OK response.

    Every normalization and numerical stage returns either its value or this
    type, so no layer invents a private failure shape and the API has a single
    thing to translate into a response.
    """

    status: PipelineStatus
    diagnostics: tuple[Diagnostic, ...]


class BoundaryModel(BaseModel):
    """Strict JSON model configuration shared by all input documents."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
    )
    non_nullable_optional_fields: ClassVar[tuple[str, ...]] = ()

    @model_validator(mode="after")
    def reject_explicit_null_optional_fields(self) -> "BoundaryModel":
        for field_name in self.non_nullable_optional_fields:
            explicit_null = getattr(self, field_name, None) is None
            if field_name in self.model_fields_set and explicit_null:
                raise ValueError(f"{field_name} does not allow explicit null")
        return self


class FactorExposures(BoundaryModel):
    growth: float | None = None
    value: float | None = None
    momentum: float | None = None
    quality: float | None = None
    low_volatility: float | None = None
    size: float | None = None


class CostLot(BoundaryModel):
    lot_id: ShortText
    acquisition_date: date
    quantity: SchemaInt = Field(gt=0)
    unit_cost_hkd: float = Field(ge=0)


class Position(BoundaryModel):
    non_nullable_optional_fields = ("factor_exposures", "cost_lots")

    ticker: Ticker
    shares: SchemaInt = Field(ge=0)
    reported_weight: float | None = Field(default=None, ge=0, le=1)
    factor_exposures: FactorExposures | None = None
    cost_lots: list[CostLot] | None = Field(default=None, max_length=200)


class Benchmark(BoundaryModel):
    non_nullable_optional_fields = ("sector_exposures",)

    name: ShortText
    weights: dict[str, UnitInterval] = Field(min_length=1, max_length=500)
    sector_exposures: dict[str, UnitInterval] | None = Field(
        default=None,
        max_length=100,
    )


class ReportedRiskMetrics(BoundaryModel):
    expected_return: float | None = None
    volatility: float | None = None
    sharpe_ratio: float | None = None
    sortino_ratio: float | None = None
    max_drawdown_estimate: float | None = None
    tracking_error_vs_benchmark: float | None = None
    beta: float | None = None
    concentration_risk: float | None = None


class PortfolioState(BoundaryModel):
    non_nullable_optional_fields = ("benchmark", "reported_risk_metrics")

    schema_version: Literal["1.0.0"]
    as_of: AwareDatetime
    base_currency: Literal["HKD"]
    cash_hkd: float = Field(ge=0)
    positions: list[Position] = Field(min_length=1, max_length=500)
    benchmark: Benchmark | None = None
    reported_risk_metrics: ReportedRiskMetrics | None = None

    @model_validator(mode="after")
    def reject_duplicate_position_tickers(self) -> "PortfolioState":
        error = _duplicate_ticker_error(
            [position.ticker for position in self.positions],
            "positions",
        )
        if error is not None:
            raise error
        return self


class Asset(BoundaryModel):
    non_nullable_optional_fields = ("factor_exposures",)

    ticker: Ticker
    price_hkd: float = Field(gt=0)
    beta: float = Field(ge=-10, le=10)
    sector: ShortText
    expected_return_annual: float | None = Field(default=None, ge=-1, le=1)
    volatility_annual: float | None = Field(default=None, gt=0, le=5)
    average_daily_volume_20d: float | None = Field(default=None, ge=0)
    spread_bps: float | None = Field(default=None, ge=0, le=1000)
    board_lot_size: SchemaInt = Field(ge=1)
    factor_exposures: FactorExposures | None = None


class CorrelationMatrix90d(BoundaryModel):
    tickers: list[Annotated[str, StringConstraints(max_length=20)]] = Field(
        min_length=1,
        max_length=500,
    )
    values: list[CorrelationRow] = Field(max_length=500)

    @field_validator("tickers")
    @classmethod
    def tickers_must_be_unique(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("tickers must contain unique values")
        return value


class ReturnSeriesRow(BoundaryModel):
    date: date
    returns: dict[str, Annotated[float, Field(ge=-1, le=1)]] = Field(
        min_length=1,
        max_length=500,
    )


class ReturnSeries(BoundaryModel):
    frequency: Literal["DAILY"]
    return_type: Literal["SIMPLE"]
    rows: list[ReturnSeriesRow] = Field(min_length=2, max_length=3000)


class MarketData(BoundaryModel):
    non_nullable_optional_fields = ("return_series",)

    schema_version: Literal["1.0.0"]
    as_of: AwareDatetime
    assets: list[Asset] = Field(min_length=1, max_length=500)
    correlation_matrix_90d: CorrelationMatrix90d
    return_series: ReturnSeries | None = None

    @model_validator(mode="after")
    def reject_duplicate_asset_tickers(self) -> "MarketData":
        error = _duplicate_ticker_error(
            [asset.ticker for asset in self.assets],
            "assets",
        )
        if error is not None:
            raise error
        return self


class ObjectiveType(StrEnum):
    MINIMIZE_VOLATILITY = "MINIMIZE_VOLATILITY"
    MAXIMIZE_SHARPE = "MAXIMIZE_SHARPE"
    MINIMIZE_TRACKING_ERROR = "MINIMIZE_TRACKING_ERROR"
    TARGET_RETURN = "TARGET_RETURN"
    MINIMIZE_TURNOVER = "MINIMIZE_TURNOVER"


NumericConstraintType = Literal[
    "MIN_POSITION_WEIGHT",
    "MAX_POSITION_WEIGHT",
    "MIN_SECTOR_WEIGHT",
    "MAX_SECTOR_WEIGHT",
    "MAX_SECTOR_ACTIVE_WEIGHT",
    "MIN_EXPECTED_RETURN",
    "MAX_VOLATILITY",
    "MIN_BETA",
    "MAX_BETA",
    "MAX_TRACKING_ERROR",
    "MAX_TURNOVER",
    "MAX_TRADES",
    "MIN_CASH_WEIGHT",
    "MAX_CASH_WEIGHT",
    "MAX_TOP5_WEIGHT",
    "MIN_FACTOR_EXPOSURE",
    "MAX_FACTOR_EXPOSURE",
    "MAX_REALIZED_GAIN_HKD",
]


class ConstraintUnit(StrEnum):
    DECIMAL = "DECIMAL"
    HKD = "HKD"
    COUNT = "COUNT"


class NumericConstraint(BoundaryModel):
    non_nullable_optional_fields = ("target", "source_text")

    id: ShortText
    type: NumericConstraintType
    target: Annotated[str, StringConstraints(max_length=100)] | None = None
    value: float
    unit: ConstraintUnit
    hard: Literal[True]
    source_text: Annotated[str, StringConstraints(max_length=2000)] | None = None

    @model_validator(mode="after")
    def check_cross_field_shape(self) -> "NumericConstraint":
        """Enforce the type/target/unit/value rules from the single rule table."""

        check_constraint_shape(
            constraint_type=self.type,
            target=self.target,
            unit=self.unit.value,
            value=self.value,
        )
        return self


class ExclusionConstraint(BoundaryModel):
    non_nullable_optional_fields = ("source_text",)

    id: ShortText
    type: Literal["EXCLUDE_TICKER"]
    target: Annotated[str, StringConstraints(max_length=20)]
    hard: Literal[True]
    source_text: Annotated[str, StringConstraints(max_length=2000)] | None = None


StructuredConstraint = Annotated[
    NumericConstraint | ExclusionConstraint,
    Field(discriminator="type"),
]


class UserObjective(BoundaryModel):
    non_nullable_optional_fields = ("objective_type", "structured_constraints")

    text: Annotated[str, StringConstraints(min_length=1, max_length=2000)]
    objective_type: ObjectiveType | None = None
    structured_constraints: list[StructuredConstraint] | None = Field(
        default=None,
        max_length=50,
    )


class DataPolicy(BoundaryModel):
    max_input_timestamp_skew_seconds: SchemaInt = Field(ge=0)
    max_data_age_seconds: SchemaInt | None = Field(default=None, ge=0)
    allow_stale_data: bool


class Rounding(BoundaryModel):
    money_decimals: SchemaInt = Field(ge=0, le=6)
    weight_decimals: SchemaInt = Field(ge=0, le=10)
    metric_decimals: SchemaInt = Field(ge=0, le=10)


class NumericalTolerances(BoundaryModel):
    weight_sum: float = Field(gt=0, le=0.1)
    constraint: float = Field(gt=0, le=0.1)
    matrix_psd: float = Field(gt=0, le=0.1)


class Solver(StrEnum):
    CLARABEL = "CLARABEL"
    SCS = "SCS"
    OSQP = "OSQP"
    HIGHS = "HIGHS"
    SCIPY = "SCIPY"


class Optimization(BoundaryModel):
    solver: Solver
    max_iterations: SchemaInt | None = Field(default=None, ge=1, le=1000000)


class TransactionCosts(BoundaryModel):
    stamp_duty_bps: float = Field(ge=0, le=1000)
    trading_fee_bps: float = Field(ge=0, le=1000)
    sfc_levy_bps: float = Field(ge=0, le=1000)
    frc_levy_bps: float = Field(ge=0, le=1000)
    other_fee_bps: float = Field(ge=0, le=1000)
    fixed_hkd_per_trade: float = Field(ge=0)
    min_trade_notional_hkd: float = Field(ge=0)


class CalculationConfig(BoundaryModel):
    non_nullable_optional_fields = ("transaction_costs",)

    data_policy: DataPolicy
    annualization_factor: SchemaInt = Field(ge=1, le=366)
    risk_free_rate_annual: float = Field(ge=-1, le=1)
    sortino_mar_annual: float = Field(ge=-1, le=1)
    rounding: Rounding
    numerical_tolerances: NumericalTolerances
    optimization: Optimization
    transaction_costs: TransactionCosts | None = None

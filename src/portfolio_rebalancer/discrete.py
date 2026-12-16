"""Discrete allocation: legal whole-lot trades, one mixed-integer program.

Decisions this module owns, fixed here so later stages do not re-litigate them:

==============================  =============================================
Question                        Rule
==============================  =============================================
What is optimised              the dollar deviation from the continuous
                                target, summed over assets. Cash is not a
                                target: it is what the trades leave behind, and
                                charging a deviation to it would let the
                                allocator buy an asset it does not want merely
                                to "reach" a cash figure.
BUY quantity                    an integer number of board lots. The lot size
                                is a required input field, never defaulted.
SELL quantity                   whole board lots plus, optionally, the odd-lot
                                remainder, and only by liquidating the whole
                                holding: a partial odd-lot sale is not a legal
                                instruction in this market.
Budget                          the post-trade value, ``nav - fees``. Fees are
                                paid out of the portfolio, so a target built on
                                the pre-fee value is systematically over-bought;
                                the budget is therefore solved as a fixed point
                                (P3.1e) instead of assumed to be ``nav``.
Fees                            computed in Decimal, both sides, stamp duty
                                rounded up to the nearest dollar and each levy
                                to the nearest cent (§5.2). The program uses a
                                linear over-estimate so its cash constraint
                                cannot be defeated by a rounding bump.
Top-five cap                    enforced here, not in the continuous stage: the
                                exact formulation needs one auxiliary variable
                                per asset plus a threshold, which is linear but
                                not a function of the weights alone.
Trade count                     enforced here, with one binary per active side.
Optimality                      solved to a declared gap of zero. A truncated
                                mixed-integer answer would answer a different
                                question, and Phase 3 asks for byte-identical
                                repeat runs, which a time-limited search does
                                not promise.
==============================  =============================================
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import ROUND_CEILING, ROUND_HALF_UP, Decimal

from portfolio_rebalancer.codes import ErrorCode
from portfolio_rebalancer.constraints import ParsedConstraint
from portfolio_rebalancer.feasibility import (
    binding_scalar,
    binding_values,
    cash_box,
    position_box,
)
from portfolio_rebalancer.models import (
    Diagnostic,
    Optimization,
    PipelineFailure,
    TransactionCosts,
)
from portfolio_rebalancer.money import to_decimal
from portfolio_rebalancer.normalization import NormalizedState
from portfolio_rebalancer.optimization import ContinuousSolution
from portfolio_rebalancer.validation import ValidatedInputs

_BPS_DENOMINATOR = Decimal(10000)
# Stamp duty rounds up to the nearest dollar, so one trade can cost one more
# dollar than the bps arithmetic says; the four levies each round to the nearest
# cent, so they can cost half a cent more each. This is the exact upper bound on
# that difference, and it is what keeps the program's cash constraint honest.
_FEE_ROUNDING_ALLOWANCE = Decimal("1.02")
_MAX_BUDGET_PASSES = 3
# A declared optimality gap of zero: a mixed-integer answer that is merely close
# answers a different question than the one asked, and the contract's repeat-run
# determinism does not survive a truncated search.
_MIP_RELATIVE_GAP = 0.0


@dataclass(frozen=True)
class Trade:
    """One legal instruction, in the order the response lists them."""

    ticker: str
    action: str
    share_count: int
    notional_hkd: Decimal
    percent_of_portfolio_delta: Decimal


@dataclass(frozen=True)
class RoundedPortfolio:
    """The post-trade book, valued from rounded shares and the fee arithmetic."""

    tickers: tuple[str, ...]
    shares: tuple[int, ...]
    cash_hkd: Decimal
    nav_hkd: Decimal
    fees_hkd: Decimal
    trades: tuple[Trade, ...]


def _fee_component(notional: Decimal, bps: float, quantum: str) -> Decimal:
    """Return one levy, rounded the way §5.2 says that levy rounds."""

    raw = notional * to_decimal(bps) / _BPS_DENOMINATOR
    rounding = ROUND_CEILING if quantum == "1" else ROUND_HALF_UP
    return raw.quantize(Decimal(quantum), rounding=rounding)


def trade_fee(notional: Decimal, costs: TransactionCosts | None) -> Decimal:
    """Return the total fee for one side of one trade.

    Stamp duty applies to both BUY and SELL in Hong Kong, and so do the trading
    fee, the SFC levy, and the AFRC levy, so there is no direction argument: the
    same arithmetic applies to either side. Every component rounds independently,
    because that is how the levies are charged.
    """

    if costs is None:
        return Decimal(0)
    return (
        _fee_component(notional, costs.stamp_duty_bps, "1")
        + _fee_component(notional, costs.trading_fee_bps, "0.01")
        + _fee_component(notional, costs.sfc_levy_bps, "0.01")
        + _fee_component(notional, costs.frc_levy_bps, "0.01")
        + _fee_component(notional, costs.other_fee_bps, "0.01")
        + to_decimal(costs.fixed_hkd_per_trade)
    )


@dataclass(frozen=True)
class _Inputs:
    """Everything the program reads, in universe order."""

    tickers: tuple[str, ...]
    prices: tuple[Decimal, ...]
    lots: tuple[int, ...]
    held: tuple[int, ...]
    cash: Decimal
    nav: Decimal
    budget: Decimal
    target: tuple[float, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    cash_floor: float
    cash_cap: float
    constraints: tuple[ParsedConstraint, ...]
    betas: tuple[float, ...]
    sectors: tuple[str, ...]
    factors: Mapping[str, tuple[float | None, ...]]
    benchmark: Mapping[str, Decimal] | None
    expected: tuple[float, ...]
    costs: TransactionCosts | None
    min_notional: Decimal


@dataclass(frozen=True)
class _Lots:
    """The solved integer decision: board lots bought, sold, and odd-lot flags."""

    buy_lots: tuple[int, ...]
    sell_lots: tuple[int, ...]
    odd_lot: tuple[int, ...]


def _failure(
    code: ErrorCode,
    status: str,
    message: str,
    field_path: str | None,
) -> PipelineFailure:
    return PipelineFailure(
        status=status,  # type: ignore[arg-type]
        diagnostics=(Diagnostic(code=code, message=message, field_path=field_path),),
    )


def _per_trade_cost(costs: TransactionCosts | None) -> Decimal:
    """Return the fixed part of one trade plus the rounding allowance."""

    if costs is None:
        return Decimal(0)
    return to_decimal(costs.fixed_hkd_per_trade) + _FEE_ROUNDING_ALLOWANCE


def _bps_rate(costs: TransactionCosts | None) -> Decimal:
    if costs is None:
        return Decimal(0)
    total = (
        to_decimal(costs.stamp_duty_bps)
        + to_decimal(costs.trading_fee_bps)
        + to_decimal(costs.sfc_levy_bps)
        + to_decimal(costs.frc_levy_bps)
        + to_decimal(costs.other_fee_bps)
    )
    return total / _BPS_DENOMINATOR


class _Rows:
    """A small sparse constraint builder for ``scipy.optimize.milp``."""

    def __init__(self, variables: int) -> None:
        self.variables = variables
        self.entries: list[tuple[int, int, float]] = []
        self.lower: list[float] = []
        self.upper: list[float] = []

    def add(
        self,
        terms: Mapping[int, float],
        *,
        lower: float | None = None,
        upper: float | None = None,
    ) -> None:
        row = len(self.lower)
        for column, value in terms.items():
            if value != 0.0:
                self.entries.append((row, column, value))
        self.lower.append(-float("inf") if lower is None else lower)
        self.upper.append(float("inf") if upper is None else upper)


class _Blocks:
    """Column offsets for one decision block per asset."""

    def __init__(self, size: int) -> None:
        self.size = size

    def buy(self, index: int) -> int:
        return index

    def sell(self, index: int) -> int:
        return self.size + index

    def odd(self, index: int) -> int:
        return 2 * self.size + index

    def sold(self, index: int) -> int:
        return 3 * self.size + index

    def bought(self, index: int) -> int:
        return 4 * self.size + index

    def deviation(self, index: int) -> int:
        return 5 * self.size + index

    def excess(self, index: int) -> int:
        return 6 * self.size + index

    @property
    def threshold(self) -> int:
        return 7 * self.size

    @property
    def count(self) -> int:
        return 7 * self.size + 1


def _solve_lots(inputs: _Inputs, config: Optimization) -> _Lots | PipelineFailure:
    """Solve the mixed-integer program for one fixed budget."""

    from scipy.optimize import (  # type: ignore[import-untyped]
        Bounds,
        LinearConstraint,
        milp,
    )
    from scipy.sparse import coo_matrix  # type: ignore[import-untyped]

    size = len(inputs.tickers)
    blocks = _Blocks(size)
    rows = _Rows(blocks.count)
    objective = [0.0] * blocks.count
    variable_lower = [0.0] * blocks.count
    variable_upper = [0.0] * blocks.count

    rate = float(_bps_rate(inputs.costs))
    per_trade = float(_per_trade_cost(inputs.costs))
    odd_lot = [
        shares % lot for shares, lot in zip(inputs.held, inputs.lots, strict=True)
    ]
    budget = float(inputs.budget)

    cash_terms: dict[int, float] = {}
    for index, (price, lot) in enumerate(
        zip(inputs.prices, inputs.lots, strict=True)
    ):
        unit = float(price) * lot
        affordable = int(inputs.budget / (price * lot)) if price * lot > 0 else 0
        whole_lots = inputs.held[index] // lot
        variable_upper[blocks.buy(index)] = float(affordable)
        variable_upper[blocks.sell(index)] = float(whole_lots)
        variable_upper[blocks.odd(index)] = 1.0 if odd_lot[index] else 0.0
        variable_upper[blocks.sold(index)] = (
            1.0 if (whole_lots or odd_lot[index]) else 0.0
        )
        variable_upper[blocks.bought(index)] = 1.0
        variable_upper[blocks.deviation(index)] = float("inf")
        variable_upper[blocks.excess(index)] = float("inf")
        objective[blocks.deviation(index)] = 1.0

        # Cash: sale proceeds in, purchase cost and both sides' fees out. The
        # rate is a linear over-estimate of the schedule, so a purchase costs
        # ``unit * (1 + rate)`` and a sale yields ``unit * (1 - rate)``; writing
        # the purchase as ``-unit * (1 - rate)`` would credit the fee and let the
        # program spend money it owes.
        cash_terms[blocks.sell(index)] = unit * (1.0 - rate)
        cash_terms[blocks.odd(index)] = float(price) * odd_lot[index] * (1.0 - rate)
        cash_terms[blocks.buy(index)] = -unit * (1.0 + rate)
        cash_terms[blocks.sold(index)] = -per_trade
        cash_terms[blocks.bought(index)] = -per_trade

    variable_upper[blocks.threshold] = float("inf")

    rows.add(
        dict(cash_terms),
        lower=float(inputs.cash_floor) * budget - float(inputs.cash),
    )
    rows.add(
        dict(cash_terms),
        upper=float(inputs.cash_cap) * budget - float(inputs.cash),
    )

    def position(index: int, weight: float) -> dict[int, float]:
        """Return the terms of ``weight * d_i``, excluding its constant part."""

        unit = float(inputs.prices[index]) * inputs.lots[index]
        terms = {blocks.buy(index): weight * unit, blocks.sell(index): -weight * unit}
        if odd_lot[index]:
            terms[blocks.odd(index)] = (
                -weight * float(inputs.prices[index]) * odd_lot[index]
            )
        return terms

    def constant(index: int, weight: float) -> float:
        return weight * float(inputs.prices[index]) * inputs.held[index]

    def merge(
        left: Mapping[int, float],
        right: Mapping[int, float],
    ) -> dict[int, float]:
        merged = dict(left)
        for column, value in right.items():
            merged[column] = merged.get(column, 0.0) + value
        return merged

    for index in range(size):
        whole_lots = inputs.held[index] // inputs.lots[index]
        rows.add({blocks.sell(index): 1.0}, upper=float(whole_lots))
        # The odd-lot remainder is only sold as part of liquidating the holding.
        rows.add({blocks.sell(index): 1.0, blocks.odd(index): -float(whole_lots)},
                 lower=0.0)
        rows.add({blocks.sell(index): 1.0, blocks.sold(index): -float(whole_lots)},
                 upper=0.0)
        rows.add({blocks.odd(index): 1.0, blocks.sold(index): -1.0}, upper=0.0)
        rows.add(
            {
                blocks.buy(index): 1.0,
                blocks.bought(index): -variable_upper[blocks.buy(index)],
            },
            upper=0.0,
        )
        if inputs.min_notional > 0:
            lot_value = inputs.prices[index] * inputs.lots[index]
            minimum_lots = int(
                (inputs.min_notional / lot_value).to_integral_value(
                    rounding=ROUND_CEILING
                )
            )
            rows.add(
                {blocks.buy(index): 1.0, blocks.bought(index): -float(minimum_lots)},
                lower=0.0,
            )
            rows.add(
                {
                    blocks.sell(index): float(lot_value),
                    blocks.odd(index): float(inputs.prices[index]) * odd_lot[index],
                    blocks.sold(index): -float(inputs.min_notional),
                },
                lower=0.0,
            )
        rows.add(
            position(index, 1.0),
            lower=float(inputs.lower[index]) * budget - constant(index, 1.0),
        )
        rows.add(
            position(index, 1.0),
            upper=float(inputs.upper[index]) * budget - constant(index, 1.0),
        )
        target = float(inputs.target[index]) * budget
        # e_i >= d_i - target:  e_i - d_i >= -target, shifted by the constant.
        rows.add(
            merge(position(index, -1.0), {blocks.deviation(index): 1.0}),
            lower=constant(index, 1.0) - target,
        )
        # e_i >= target - d_i:  e_i + d_i >= target, shifted by the constant.
        rows.add(
            merge(position(index, 1.0), {blocks.deviation(index): 1.0}),
            lower=target - constant(index, 1.0),
        )

    def aggregate(weights: Sequence[float]) -> tuple[dict[int, float], float]:
        terms: dict[int, float] = {}
        base = 0.0
        for index, weight in enumerate(weights):
            if weight == 0.0:
                continue
            terms = merge(terms, position(index, weight))
            base += constant(index, weight)
        return terms, base

    for sector, (limit, _) in sorted(
        binding_values(inputs.constraints, "MAX_SECTOR_WEIGHT", tightest="min").items()
    ):
        members = [i for i, name in enumerate(inputs.sectors) if name == sector]
        if not members:
            continue
        terms, base = aggregate([1.0 if i in members else 0.0 for i in range(size)])
        rows.add(terms, upper=float(limit) * budget - base)
    for sector, (limit, _) in sorted(
        binding_values(inputs.constraints, "MIN_SECTOR_WEIGHT", tightest="max").items()
    ):
        members = [i for i, name in enumerate(inputs.sectors) if name == sector]
        if not members:
            continue
        terms, base = aggregate([1.0 if i in members else 0.0 for i in range(size)])
        rows.add(terms, lower=float(limit) * budget - base)
    for sector, (limit, _) in sorted(
        binding_values(
            inputs.constraints, "MAX_SECTOR_ACTIVE_WEIGHT", tightest="min"
        ).items()
    ):
        members = [i for i, name in enumerate(inputs.sectors) if name == sector]
        if not members or inputs.benchmark is None:
            continue
        terms, base = aggregate([1.0 if i in members else 0.0 for i in range(size)])
        benchmark = float(
            sum((inputs.benchmark[inputs.tickers[i]] for i in members), Decimal(0))
        )
        rows.add(terms, upper=(benchmark + float(limit)) * budget - base)
        rows.add(terms, lower=(benchmark - float(limit)) * budget - base)

    def weighted(
        weights: Sequence[float],
        *,
        lower: float | None = None,
        upper: float | None = None,
    ) -> None:
        terms, base = aggregate(weights)
        rows.add(
            terms,
            lower=None if lower is None else lower * budget - base,
            upper=None if upper is None else upper * budget - base,
        )

    minimum_beta = binding_scalar(inputs.constraints, "MIN_BETA", tightest="max")
    if minimum_beta is not None:
        weighted(inputs.betas, lower=float(minimum_beta[0]))
    maximum_beta = binding_scalar(inputs.constraints, "MAX_BETA", tightest="min")
    if maximum_beta is not None:
        weighted(inputs.betas, upper=float(maximum_beta[0]))

    for factor, (limit, _) in sorted(
        binding_values(
            inputs.constraints, "MIN_FACTOR_EXPOSURE", tightest="max"
        ).items()
    ):
        scores = inputs.factors.get(factor)
        if scores is None or any(value is None for value in scores):
            continue
        weighted(
            [float(value) for value in scores if value is not None],
            lower=float(limit),
        )
    for factor, (limit, _) in sorted(
        binding_values(
            inputs.constraints, "MAX_FACTOR_EXPOSURE", tightest="min"
        ).items()
    ):
        scores = inputs.factors.get(factor)
        if scores is None or any(value is None for value in scores):
            continue
        weighted(
            [float(value) for value in scores if value is not None],
            upper=float(limit),
        )

    minimum_return = binding_scalar(
        inputs.constraints, "MIN_EXPECTED_RETURN", tightest="max"
    )
    if minimum_return is not None:
        weighted(inputs.expected, lower=float(minimum_return[0]))

    top5 = binding_scalar(inputs.constraints, "MAX_TOP5_WEIGHT", tightest="min")
    if top5 is not None:
        for index in range(size):
            terms = merge(
                {blocks.excess(index): 1.0, blocks.threshold: 1.0},
                position(index, -1.0),
            )
            rows.add(terms, lower=constant(index, 1.0))
        terms = {blocks.excess(index): 1.0 for index in range(size)}
        terms[blocks.threshold] = 5.0
        rows.add(terms, upper=float(top5[0]) * budget)

    turnover = binding_scalar(inputs.constraints, "MAX_TURNOVER", tightest="min")
    if turnover is not None:
        terms = {}
        for index, (price, lot) in enumerate(
            zip(inputs.prices, inputs.lots, strict=True)
        ):
            unit = float(price) * lot
            terms = merge(
                terms,
                {blocks.buy(index): unit, blocks.sell(index): unit},
            )
            if odd_lot[index]:
                terms[blocks.odd(index)] = float(price) * odd_lot[index]
        rows.add(terms, upper=2.0 * float(turnover[0]) * budget)

    maximum_trades = binding_scalar(inputs.constraints, "MAX_TRADES", tightest="min")
    if maximum_trades is not None:
        terms = {blocks.sold(index): 1.0 for index in range(size)}
        terms.update({blocks.bought(index): 1.0 for index in range(size)})
        rows.add(terms, upper=float(maximum_trades[0]))

    matrix = coo_matrix(
        (
            [value for _, _, value in rows.entries],
            (
                [row for row, _, _ in rows.entries],
                [column for _, column, _ in rows.entries],
            ),
        ),
        shape=(len(rows.lower), blocks.count),
    ).tocsr()

    result = milp(
        c=objective,
        constraints=LinearConstraint(matrix, rows.lower, rows.upper),
        integrality=[1] * (5 * size) + [0] * (2 * size + 1),
        bounds=Bounds(variable_lower, variable_upper),
        options={"mip_rel_gap": _MIP_RELATIVE_GAP, "presolve": True, "disp": False},
    )
    if result.status == 2:
        return _failure(
            ErrorCode.CONSTRAINTS_INFEASIBLE,
            "INFEASIBLE",
            "no whole-lot allocation satisfies the stated limits, the available "
            "cash, and the fee arithmetic; the continuous problem was feasible, "
            "so the impossibility arises at board-lot granularity",
            "structured_constraints",
        )
    if result.x is None or result.status != 0:
        return _failure(
            ErrorCode.OPTIMIZATION_FAILED,
            "OPTIMIZATION_FAILED",
            "the whole-lot search produced no allocation "
            f"(solver status {result.status})",
            None,
        )
    values = [int(round(value)) for value in result.x]
    return _Lots(
        buy_lots=tuple(values[blocks.buy(index)] for index in range(size)),
        sell_lots=tuple(values[blocks.sell(index)] for index in range(size)),
        odd_lot=tuple(values[blocks.odd(index)] for index in range(size)),
    )


def _post_shares(inputs: _Inputs, plan: _Lots) -> tuple[int, ...]:
    return tuple(
        held
        + inputs.lots[index] * plan.buy_lots[index]
        - inputs.lots[index] * plan.sell_lots[index]
        - (held % inputs.lots[index]) * plan.odd_lot[index]
        for index, held in enumerate(inputs.held)
    )


def _trades(inputs: _Inputs, shares: Sequence[int]) -> tuple[Trade, ...]:
    """Return the trades in §5's order: SELLs first, then BUYs, then by ticker."""

    changes: list[tuple[str, str, int, Decimal]] = []
    for ticker, price, before, after in zip(
        inputs.tickers, inputs.prices, inputs.held, shares, strict=True
    ):
        delta = after - before
        if delta == 0:
            continue
        action = "BUY" if delta > 0 else "SELL"
        changes.append((action, ticker, abs(delta), price * abs(delta)))
    changes.sort(key=lambda item: (0 if item[0] == "SELL" else 1, item[1]))
    return tuple(
        Trade(
            ticker=ticker,
            action=action,
            share_count=count,
            notional_hkd=notional,
            percent_of_portfolio_delta=(
                notional / inputs.nav if action == "BUY" else -notional / inputs.nav
            ),
        )
        for action, ticker, count, notional in changes
    )


def _inputs(
    state: NormalizedState,
    validated: ValidatedInputs,
    solution: ContinuousSolution,
    constraints: Sequence[ParsedConstraint],
) -> _Inputs | PipelineFailure:
    """Collect the program's data from the normalized state, in universe order."""

    portfolio = state.portfolio
    tickers = portfolio.universe.tickers
    assets = {asset.ticker: asset for asset in validated.market_data.assets}
    config = validated.calculation_config
    costs = config.transaction_costs
    floors, caps = position_box(constraints)
    cash_floor, cash_cap = cash_box(constraints)
    held = {position.ticker: position.shares for position in portfolio.positions}

    expected = tuple(
        float(asset.expected_return_annual)
        if asset.expected_return_annual is not None
        else float("nan")
        for asset in (assets[ticker] for ticker in tickers)
    )
    if any(value != value for value in expected) and binding_scalar(
        constraints, "MIN_EXPECTED_RETURN", tightest="max"
    ):
        return _failure(
            ErrorCode.MISSING_EXPECTED_RETURN,
            "DATA_INSUFFICIENT",
            "market_data.assets: expected_return_annual is missing for at "
            "least one universe asset, so a return floor cannot be allocated",
            "assets",
        )

    stated_factors = {
        item.target
        for item in constraints
        if item.type in {"MIN_FACTOR_EXPOSURE", "MAX_FACTOR_EXPOSURE"}
    }
    for factor in sorted(name for name in stated_factors if name is not None):
        missing = [
            ticker
            for ticker in tickers
            if assets[ticker].factor_exposures is None
            or getattr(assets[ticker].factor_exposures, factor, None) is None
        ]
        if not missing:
            continue
        return _failure(
            ErrorCode.MISSING_FACTOR_EXPOSURE,
            "DATA_INSUFFICIENT",
            "market_data.assets: a factor exposure limit on "
            f"{factor} needs that score for every universe asset, and at least "
            "one is absent, so the limit cannot be allocated",
            "assets",
        )

    return _Inputs(
        tickers=tickers,
        prices=tuple(to_decimal(assets[ticker].price_hkd) for ticker in tickers),
        lots=tuple(int(assets[ticker].board_lot_size) for ticker in tickers),
        held=tuple(int(held.get(ticker, 0)) for ticker in tickers),
        cash=portfolio.cash_hkd,
        nav=portfolio.nav_hkd,
        budget=portfolio.nav_hkd,
        target=tuple(float(value) for value in solution.weights),
        lower=tuple(float(floors.get(ticker, Decimal(0))) for ticker in tickers),
        upper=tuple(float(caps.get(ticker, Decimal(1))) for ticker in tickers),
        cash_floor=float(cash_floor),
        cash_cap=float(cash_cap),
        constraints=tuple(constraints),
        betas=tuple(float(assets[ticker].require_beta()) for ticker in tickers),
        sectors=tuple(
            portfolio.universe.sector_by_ticker[ticker] for ticker in tickers
        ),
        factors={
            name: tuple(
                None
                if getattr(assets[ticker], "factor_exposures", None) is None
                else getattr(assets[ticker].factor_exposures, name)
                for ticker in tickers
            )
            for name in (
                "growth",
                "value",
                "momentum",
                "quality",
                "low_volatility",
                "size",
            )
        },
        benchmark=portfolio.universe.benchmark_weights,
        expected=tuple(0.0 if value != value else value for value in expected),
        costs=costs,
        min_notional=(
            to_decimal(costs.min_trade_notional_hkd)
            if costs is not None
            else Decimal(0)
        ),
    )


def allocate(
    state: NormalizedState,
    validated: ValidatedInputs,
    solution: ContinuousSolution,
    constraints: Sequence[ParsedConstraint],
) -> RoundedPortfolio | PipelineFailure:
    """Turn target weights into whole-lot trades, net of the fees they incur."""

    built = _inputs(state, validated, solution, constraints)
    if isinstance(built, PipelineFailure):
        return built
    config = validated.calculation_config
    tolerance = to_decimal(config.numerical_tolerances.weight_sum)
    costs = validated.calculation_config.transaction_costs
    budget = built.nav
    solved: tuple[tuple[int, ...], tuple[Trade, ...], Decimal] | None = None

    for _ in range(_MAX_BUDGET_PASSES):
        plan = _solve_lots(replace(built, budget=budget), config.optimization)
        if isinstance(plan, PipelineFailure):
            return plan
        shares = _post_shares(built, plan)
        trades = _trades(built, shares)
        fees = sum(
            (trade_fee(trade.notional_hkd, costs) for trade in trades), Decimal(0)
        )
        solved = (shares, trades, fees)
        realised = built.nav - fees
        if abs(realised - budget) <= tolerance * max(built.nav, Decimal(1)):
            budget = realised
            break
        budget = realised

    assert solved is not None
    shares, trades, fees = solved
    cash = built.cash + sum(
        (
            built.prices[index] * (built.held[index] - shares[index])
            for index in range(len(built.tickers))
        ),
        Decimal(0),
    ) - fees
    if cash < 0:
        return _failure(
            ErrorCode.SOLVER_RESULT_INVALID,
            "NUMERICAL_ERROR",
            "the whole-lot allocation leaves cash negative after fees; the "
            "program's own cash constraint was written to prevent this",
            None,
        )
    audited = _audit(built, shares, cash, built.nav - fees, tolerance)
    if audited is not None:
        return audited
    return RoundedPortfolio(
        tickers=built.tickers,
        shares=shares,
        cash_hkd=cash,
        nav_hkd=built.nav - fees,
        fees_hkd=fees,
        trades=trades,
    )


def _audit(
    inputs: _Inputs,
    shares: tuple[int, ...],
    cash: Decimal,
    nav: Decimal,
    tolerance: Decimal,
) -> PipelineFailure | None:
    """Recheck the rounded book against its own box, in Decimal.

    The program works in floats, so its own rows are satisfied only to solver
    accuracy. This is the arithmetic that decides whether the answer may be
    reported: every weight is recomputed from the share counts and the reported
    total, and a bound that is breached by more than the weight tolerance is a
    defect in this module rather than a result to hand upstream.
    """

    cash_weight = cash / nav
    cash_floor = to_decimal(inputs.cash_floor)
    cash_cap = to_decimal(inputs.cash_cap)
    if cash_weight < cash_floor - tolerance:
        return _failure(
            ErrorCode.SOLVER_RESULT_INVALID,
            "NUMERICAL_ERROR",
            f"the rounded book holds a cash weight of {cash_weight} against a "
            f"floor of {cash_floor}",
            None,
        )
    if cash_weight > cash_cap + tolerance:
        return _failure(
            ErrorCode.SOLVER_RESULT_INVALID,
            "NUMERICAL_ERROR",
            f"the rounded book holds a cash weight of {cash_weight} against a "
            f"cap of {cash_cap}",
            None,
        )
    for index, ticker in enumerate(inputs.tickers):
        weight = inputs.prices[index] * shares[index] / nav
        floor = to_decimal(inputs.lower[index])
        cap = to_decimal(inputs.upper[index])
        if weight < floor - tolerance:
            return _failure(
                ErrorCode.SOLVER_RESULT_INVALID,
                "NUMERICAL_ERROR",
                f"the rounded book holds {ticker} at {weight} against a floor "
                f"of {floor}",
                None,
            )
        if weight > cap + tolerance:
            return _failure(
                ErrorCode.SOLVER_RESULT_INVALID,
                "NUMERICAL_ERROR",
                f"the rounded book holds {ticker} at {weight} against a cap of "
                f"{cap}",
                None,
            )
    return None

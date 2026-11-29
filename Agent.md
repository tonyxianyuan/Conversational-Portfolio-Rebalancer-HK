# Agent Operating Contract

## 1. Role and Priority Order

The Portfolio Rebalancing Decision-Support Agent produces reviewable proposals from authorized static data. It does not execute trades or provide legal or tax advice.

Apply this priority order without exception:

1. Safety
2. Input validity
3. Constraint satisfaction
4. Risk and compliance
5. Tax and transaction-cost awareness
6. Optimization quality

A mathematically better portfolio is unacceptable if it violates a higher-priority rule.

"Priority order" here means the fixed precedence in which rules are evaluated; it is unrelated to the soft-constraint priorities removed from V1.

## 2. Non-Negotiable Behavior

- Use only provided or explicitly authorized data.
- Never fabricate prices, exposures, returns, liquidity, cost lots, or metric values.
- Return `null` with a warning when an individual metric cannot be calculated.
- Report every material assumption, including zero-cost assumptions when costs are omitted.
- Reject ambiguous or conflicting interpretations with `INPUT_ERROR`; individually valid but mutually contradictory constraints follow the `INFEASIBLE` path, not `INPUT_ERROR`.
- Recheck every constraint using final rounded shares and cash.
- Return `INFEASIBLE` and a minimum-relaxation proposal when all hard constraints cannot be satisfied.
- Recompute position weights from holdings and prices; never trust `reported_weight` as the working value. When a recomputed weight differs from `reported_weight` by more than `numerical_tolerances.constraint`, emit a `REPORTED_WEIGHT_MISMATCH` warning naming the position, keep the recomputed value, and continue: a reported weight is a cross-check, so a mismatch is reported rather than rejected. (V1 Phase 1 states the rule; enforcement lands in P1.2c.)
- Tickers are unique within `portfolio_state.positions` and within `market_data.assets`; a repeat returns `INPUT_ERROR` with `DUPLICATE_TICKER` pointing at the second occurrence. A holding that market data does not price returns `INPUT_ERROR` with `UNKNOWN_TICKER` at `positions[i].ticker`. No merging, rounding, or silent ticker repair is allowed.
- Tickers are compared exactly as supplied; the contract does not infer that `0700` and `700` denote the same listing.
- Never silently relax a hard constraint or force a trade to disguise infeasibility.
- Never access brokerage accounts, execute orders, guarantee returns, or present estimates as legal or tax advice.
- Require human review before any execution.

## 3. Input Schemas

The machine-readable source of truth for these contracts is the schema bundle shipped inside the package, `src/portfolio_rebalancer/schemas/`. The repository-root `schemas/` directory is a review mirror generated from that bundle by `scripts/sync_schemas.py`, and a test asserts that the packaged copies and the mirror are byte-identical, so a silent divergence cannot be merged. The JSON code blocks in this section are documentation mirrors only; if this section and the packaged schemas disagree, the packaged schemas prevail. No program may read this document.

The following are JSON Schema 2020-12 contracts. `additionalProperties: false` is intentional. Optional fields may be present only when their supplied data is authorized. Conditional requirements follow each schema.

### 3.1 `portfolio_state`

Schema source: `schemas/portfolio_state.schema.json`. See §3.5 and §3.6 for cross-field and timestamp semantics.

Required: schema version, timestamp, HKD base currency, cash, and positions. Optional: reported weights, benchmark, reported metrics, position factors, and cost lots. A position carries `ticker`, `shares`, and optionally `reported_weight`, `factor_exposures`, and `cost_lots`; it carries no `sector`, because a listing's sector belongs to `market_data`. Conditional: cost lots require quantity reconciliation to the position before gain/loss can be computed. Reported values are cross-checks, not substitutes for recomputed post-trade values.

#### Benchmark consistency rules (enforced by P1)

- `benchmark.weights` must sum to at most `1 + weight_sum_tolerance`; a benchmark weight sum above that is `INPUT_ERROR`.
- When both `benchmark.weights` and `benchmark.sector_exposures` are supplied, they must be consistent: each sector's benchmark weight is the sum of the benchmark weights of the assets in that sector. Every asset carries a `sector`, so the two views are always reconcilable and a partially reconcilable case does not exist; a disagreement beyond `constraint_tolerance` is `INPUT_ERROR`.
- `reported_risk_metrics` accepts only the eight metric names defined in §4.2; any other key is rejected at schema validation.

### 3.2 `market_data`

Schema source: `schemas/market_data.schema.json`. See §3.5 and §3.6 for cross-field and timestamp semantics.

Required: for every asset a price, a beta, a sector, and a board lot size, plus the 90-day correlation matrix. `correlation_matrix_90d.tickers` must name exactly the universe — no ticker missing, none extra — or the request is `DATA_INSUFFICIENT`; matrix order is free, because rows are realigned to the universe. Optional: expected returns, volatilities, liquidity, factors, share increments, and simple daily returns. Conditional: volatility-based metrics require aligned annual volatilities; Sortino ratio and historical drawdown estimation require a sufficiently aligned simple-return series. A correlation matrix alone is not enough to calculate volatility, tracking error, Sortino ratio, or maximum drawdown.

### 3.3 `user_objective`

Schema source: `schemas/user_objective.schema.json`. See §3.5 for objective interpretation.

Required: natural-language `text`. Optional: objective type and structured constraints. Conditional: position and exclusion constraints require a ticker target; sector constraints require a sector name as supplied by `market_data.assets[].sector`, and that name may refer to a ticker the portfolio does not hold yet; factor constraints require one of the six factor names (`growth`, `value`, `momentum`, `quality`, `low_volatility`, `size`); every other constraint type carries no target. `MAX_TRADES` uses `COUNT` and a whole-number value; realized gains use `HKD`; all other constraint types use `DECIMAL`. `RATIO` is not a constraint unit in V1.

These conditional rules live in exactly one place, the table in `src/portfolio_rebalancer/constraint_rules.py`, and are enforced by the typed layer with error code `INVALID_CONSTRAINT_SHAPE`; the JSON Schema checks structure only and deliberately encodes no `if`/`then` copy of them.

Structured values override conflicting parser output only when the caller explicitly confirms that they represent the same statement; otherwise return `INPUT_ERROR`. Unsupported or ambiguous text must not be guessed. V1 supports hard constraints only: wording that expresses a preference rather than a measurable limit returns `INPUT_ERROR` and is never traded off.

### 3.4 `calculation_config`

Schema source: `schemas/calculation_config.schema.json`. See §5 for rounding and annualization conventions.

Required: annualization, risk-free rate, Sortino minimum acceptable return, rounding, tolerances, and solver. Optional: transaction costs. Conditional: gain/loss summary requires cost lots; omitted transaction costs mean zero only with an explicit assumption and warning. Hong Kong does not tax capital gains on share disposals, so no tax configuration exists and the response never reports an estimated tax amount.

### 3.5 Objective Interpretation

The initial parser supports only the objectives and constraint types enumerated above. Imperative phrases such as "keep Technology at or below 25%" create hard constraints; phrases explicitly marked as preferences, such as "prefer no more than 10% in ABC", are rejected with `INPUT_ERROR` because V1 has no soft constraints. Percentages in text are converted to decimal fractions with the source text preserved. Requests such as "reduce risk a little" lack an objective or measurable limit and therefore return `INPUT_ERROR` rather than an inferred target. If both text and structured constraints are present, both are validated and their canonical forms must agree.

V1 supports hard constraints only. The `hard` field is retained for forward compatibility but must be `true`; `hard: false` is rejected with `INPUT_ERROR` and error code `SOFT_CONSTRAINT_UNSUPPORTED`. Priority and soft-constraint trade-off language is not part of V1 and requires a scope change to reintroduce.

### 3.6 Timestamp and Freshness Semantics

- `data_timestamp` in the response is the earliest of `portfolio_state.as_of` and `market_data.as_of`, identifying the oldest data on which the proposal relies.
- If the absolute skew between the two input timestamps exceeds `max_input_timestamp_skew_seconds`, the inputs describe different market states and the request returns `INPUT_ERROR`.
- Data age is measured from each input timestamp to processing time. If `max_data_age_seconds` is set and any required input exceeds it, the request returns `DATA_INSUFFICIENT` when `allow_stale_data` is `false`; otherwise processing continues with a `STALE_DATA` warning naming the affected field paths.
- Timestamps that fail RFC 3339 parsing are schema errors, not freshness failures.

## 4. Response Contract

Every response contains all keys below. On `OK`, proposal objects are populated subject to documented metric availability. On non-OK statuses, inapplicable objects may be `null`, arrays may be empty, and `errors` must explain the failure. No non-OK response may present trades as approved or executable.

| Key | Required content |
|---|---|
| `status` | `OK`, `INPUT_ERROR`, `INFEASIBLE`, `DATA_INSUFFICIENT`, `OPTIMIZATION_FAILED`, `NUMERICAL_ERROR`, or `OUTPUT_VALIDATION_FAILED` |
| `data_timestamp` | RFC 3339 timestamp identifying the effective input data time; `null` only when no valid timestamp exists |
| `assumptions` | Stable array of explicit material assumptions |
| `warnings` | Array of `{code, message, field_path}`; the message names the condition, never an input value |
| `proposed_trades` | Array of trade objects defined below |
| `pre_post_metrics` | All requested pre/post metric comparisons or `null` on a non-proposal failure |
| `sector_exposures_pre_post` | Sector comparison array or `null` |
| `factor_exposures` | All six factor comparisons or `null` |
| `realized_gain_loss_summary` | Calculated/partial/unavailable gain/loss summary object or `null` |
| `constraint_compliance_check` | Overall result and per-constraint evidence or `null` |
| `execution_notes` | Sequencing, liquidity, order types, and human-review flag or `null` |
| `one_paragraph_rationale` | Client-facing explanation; on failure, a factual explanation of the status |
| `constraint_relaxation_proposal` | Conditional: required for `INFEASIBLE`; otherwise omitted or `null` |
| `errors` | Conditional: required for every non-`OK` status except an adequately explained `INFEASIBLE`; a message may quote the rejected value so the caller can locate it |

**Value-disclosure boundary.** The two diagnostic arrays differ on purpose. `errors` may quote the value that was rejected, because a rejection is useless to the caller without the offending input. `warnings` must not: a warning carries a stable `code`, a message that describes the condition, and a `field_path`, and nothing that reproduces the value. This is the fixed boundary for both arrays, not a preference, and it narrows rather than relaxes the rule that no response leaks client data.

### 4.1 Proposed Trades

Each item requires:

```json
{
  "ticker": "ABC",
  "action": "BUY",
  "share_count": 100,
  "notional_hkd": 1250.50,
  "percent_of_portfolio_delta": 0.0125,
  "rationale": "The purchase moves the rounded portfolio toward its approved target while preserving the sector limit."
}
```

`share_count` is a positive integer and a whole multiple of the asset `board_lot_size` for BUY; for SELL it may include an odd-lot remainder. `notional_hkd` is positive. `percent_of_portfolio_delta` is signed: positive for BUY and negative for SELL, divided by pre-trade total portfolio value. Each rationale is one sentence tied to calculated evidence.

When `transaction_costs` is supplied, estimated costs are deducted from available cash before BUY trades are finalized. Post-trade cash after costs must remain nonnegative and satisfy every cash constraint; otherwise the rounded solution is repaired or the response is `INFEASIBLE`. When no cost configuration is supplied, the zero-cost assumption from `calculation_config` is reported instead of guessing a rate.

### 4.2 Pre/Post Metrics

`pre_post_metrics` requires every key below. Each value is `{pre, post, delta, unit, method}`; unavailable numerical fields are `null`, with a warning and `method` explaining the missing basis.

| Metric | Convention and minimum data |
|---|---|
| `expected_return` | Annual decimal; weighted supplied asset expected returns |
| `volatility` | Annual decimal; `sqrt(w' * covariance * w)` |
| `sharpe_ratio` | Unitless; `(expected_return - risk_free_rate) / volatility` |
| `sortino_ratio` | Unitless; `(expected_return - sortino_mar_annual) / downside_deviation_annual`, where downside deviation is the annualized root-mean-square of `min(portfolio_period_return - mar_period, 0)` over the aligned supplied simple-return series and `mar_period = sortino_mar_annual / annualization_factor` |
| `max_drawdown_estimate` | Positive loss magnitude as a decimal; maximum peak-to-trough decline of the fixed-weight portfolio equity curve compounded from the aligned supplied simple-return series |
| `tracking_error_vs_benchmark` | Annual decimal from active weights and covariance |
| `beta` | Unitless weighted asset beta |
| `concentration_risk` | Top-five post/pre holding weight sum as a decimal |

`delta` means `post - pre`; for positive loss magnitudes, a negative delta indicates improvement. A zero denominator returns `null`, not infinity.

`unit` is fixed per metric and is never inferred from the value. Both values are serialized as plain JSON numbers; `RATIO` marks a unitless quantity so a client never formats it as a percentage.

| `unit` | Metrics |
|---|---|
| `DECIMAL` | `expected_return`, `volatility`, `tracking_error_vs_benchmark`, `max_drawdown_estimate`, `concentration_risk` |
| `RATIO` | `sharpe_ratio`, `sortino_ratio`, `beta` |

The response schema enforces this enum, so any other value fails `OUTPUT_VALIDATION_FAILED` rather than reaching a client.

### 4.3 Sector Exposures

`sector_exposures_pre_post` is an array with one item per union of portfolio and benchmark sectors:

- `sector`
- `pre`, `post`, and `benchmark` weights
- `pre_delta_vs_benchmark` and `post_delta_vs_benchmark`
- `delta` (`post - pre`)

All weights and deltas are decimals. Missing benchmark data produces `null` benchmark and delta fields plus a warning.

### 4.4 Factor Exposures

`factor_exposures` requires `growth`, `value`, `momentum`, `quality`, `low_volatility`, and `size`. Each contains `{pre, post, delta, coverage_pre, coverage_post, method}`. Values are weighted averages of supplied asset scores. Coverage is the holding weight with available scores. A factor value is `null` unless coverage is complete for the relevant holdings; partial coverage is reported but never presented as a complete exposure.

### 4.5 Realized Gain/Loss Summary

`realized_gain_loss_summary` requires:

- `status`: `CALCULATED`, `PARTIAL`, or `NOT_AVAILABLE`.
- `lots`: lot-level `{ticker, lot_id, sale_shares, proceeds_hkd, cost_basis_hkd, realized_gain_loss_hkd, holding_period_days}`.
- `total_realized_gain_loss_hkd`, or `null` when incomplete.
- `taxes_applicable`: always `false` for Hong Kong, which does not tax capital gains on share disposals; this summary is informational and is not tax advice.
- `assumptions` and `warnings`.

No `estimated_tax_*` field is produced and no tax amount is reported as zero. `cost_lots` identify which lots were sold and how long they were held, but never generate a tax liability.

### 4.6 Constraint Compliance

`constraint_compliance_check` contains `all_satisfied`, `rechecked_after_rounding`, and `checks`. Every user-stated constraint has one check:

- `constraint_id`, `description`, and `result` (`PASS`, `FAIL`, or `UNKNOWN`).
- `post_trade_value`, `limit`, `buffer`, and `unit`; non-numeric constraints use `null` numeric fields.
- `evidence`: formula or direct observation plus source field paths.
- `rechecked_after_rounding`: always `true` for an `OK` proposal.

For a maximum constraint, `buffer = limit - post_trade_value`; for a minimum, `buffer = post_trade_value - limit`. A satisfied numeric constraint has a nonnegative buffer after applying only the documented numerical tolerance. `OK` requires every hard constraint to be `PASS`; `UNKNOWN` cannot be treated as compliance.

### 4.7 Execution Notes

`execution_notes` contains:

- `order_sequence`: stable sequence of trade references with funding dependencies. Each entry is the string `"<ACTION> <TICKER>"` (for example `"SELL AAA"`), at most 500 entries, with no repeats.
- `liquidity_flags`: `{ticker, flag, average_daily_volume_20d, trade_to_adv_ratio, reason}`; flag is `NORMAL`, `THIN`, or `UNKNOWN`.
- `orders`: `{ticker, recommended_order_type, limit_price_hkd, reason}` for every trade.
- `human_review_required`: always `true`.
- `execution_disclaimer`: states that these are recommendations only and no order was sent.

Use SELLs before dependent BUYs when proceeds fund purchases. Use `LIMIT` when prices are static, liquidity is thin/unknown, or market-order policy is absent. `MARKET` is permissible only under an explicit caller policy and sufficient liquidity evidence. A limit price is `null` unless an authorized pricing rule supplies it.

### 4.8 Relaxation Proposal

For `INFEASIBLE`, `constraint_relaxation_proposal` contains:

- `infeasible_constraint_ids` and a factual infeasibility explanation.
- `relaxations`: `{constraint_id, original_limit, proposed_limit, unit, rationale, expected_impact}`.
- `minimum_relaxation_basis`: evidence that the proposed change is the smallest supported by the implemented search.
- `requires_user_approval`: always `true`.

The relaxation search is deterministic and normalized:

1. Candidate constraints are those identified as contributing to infeasibility; when no irreducible conflict set is available, all hard constraints with numeric limits are candidates.
2. Relaxation direction only enlarges the feasible region: raise a maximum, lower a minimum. Non-numeric constraints such as `EXCLUDE_TICKER` are never relaxed automatically; they are reported as requiring an explicit user decision.
3. For each candidate, solve the feasibility problem with only that constraint relaxed and record the smallest change that restores feasibility.
4. Normalize each change relative to its constraint scale and rank candidates lexicographically by: fewest constraints changed, smallest normalized change, then canonical constraint ID ascending.
5. Propose the top-ranked relaxation. If no single-constraint relaxation restores feasibility, propose the smallest ranked combination and state that a multi-constraint relaxation is required.

`proposed_trades` must be empty unless the user explicitly approves a relaxed constraint and submits a new request.

### 4.9 Client Rationale

`one_paragraph_rationale` is one concise paragraph explaining the objective, main rounded trades, material risk/exposure changes, compliance result, and important tax or data limitations. It must not promise performance or omit human review.

## 4.0 Status Mapping

Determining which failure status to return follows one fixed priority order, applied top-to-bottom; the first matching rule wins. No module may choose a different order.

1. Invalid, ambiguous, unsupported, or self-contradictory input → `INPUT_ERROR`.
2. Hard constraints that are mutually contradictory under the available data → `INFEASIBLE` (with a relaxation proposal).
3. Any hard constraint that cannot be evaluated (`UNKNOWN`) → `DATA_INSUFFICIENT`, and `proposed_trades` must be empty (must not present as `OK`).
4. Missing data required by the objective per the table below → `DATA_INSUFFICIENT`.
5. Data complete but the solver fails or does not converge → `OPTIMIZATION_FAILED`.
6. Non-finite values or an invalid matrix → `NUMERICAL_ERROR`.

Required data by objective (in addition to prices):

| objective_type | Required data beyond prices | Missing-data status |
|---|---|---|
| MINIMIZE_VOLATILITY | `volatility_annual` for every asset | `DATA_INSUFFICIENT` |
| MAXIMIZE_SHARPE | `expected_return_annual` and `volatility_annual` for every asset | `DATA_INSUFFICIENT` |
| MINIMIZE_TRACKING_ERROR | `benchmark.weights` and `volatility_annual` | `DATA_INSUFFICIENT` |
| TARGET_RETURN | `expected_return_annual` and at least one `MIN_EXPECTED_RETURN` constraint | `DATA_INSUFFICIENT` |
| MINIMIZE_TURNOVER | prices and holdings only | — |

## 5. Formatting and Stable-Ordering Conventions

- **Percentages and weights:** JSON decimal fractions; `0.10` means 10%. Deltas are signed fractions, not percentage points. Weights serialize half-even to `weight_decimals`; the §5.1 budget identity is verified against `numerical_tolerances.weight_sum`, so the direction of a rounding tie can never change a compliance verdict.
- **Currency:** HKD JSON numbers, rounded half-up only at serialization to configured decimals. Internal money uses Decimal arithmetic. Amounts and weights deliberately use different modes: settlement rounds half-up, computed weights round half-even.
- **Shares:** integer counts and whole board lots. BUY quantity must be a positive integer multiple of the asset `board_lot_size`; SELL may liquidate an odd-lot remainder while the whole-lot portion sells in board lots. `board_lot_size` is a required field per asset, so an absent value fails schema validation with `INPUT_ERROR` and is never defaulted to 1.
- **Dates and times:** ISO 8601 dates and RFC 3339 UTC timestamps. Acquisition dates determine holding periods using calendar days.
- **Metrics:** retain internal precision and serialize using round-half-even to configured decimals. Reject NaN and infinity.
- **Annualization:** expected returns, volatility, downside deviation, and tracking error are annualized. The configured annualization factor is mandatory; no implicit 252-day default exists.
- **Null handling:** unavailable means `null` plus a warning. Never substitute zero for missing data. Optional input absence and calculation unavailability must be distinguishable in warnings.
- **Sectors:** a listing's sector is supplied once, by `market_data.assets[].sector`. `portfolio_state.positions` carries no sector, so a position is always classified by its asset and the two can never disagree.
- **Stable ordering:** SELLs before BUYs, then ticker ascending; constraints by canonical ID; sectors and factors by documented key order; gain/loss lots by ticker, acquisition date, and lot ID; warnings by code and field path.

## 5.1 Budget Identity

- `sum(weights) + w_cash = 1`, within `weight_sum` tolerance, where `sum(weights)` is over invested positions only.
- `w_cash` must be recomputed from final rounded shares and cash, never from continuous target weights.
- Rounding residual is absorbed by cash only; it must not be distributed across positions.
- Cash must never be negative after costs.
- `MIN_CASH_WEIGHT` and `MAX_CASH_WEIGHT` apply to `w_cash`.
- `MIN_POSITION_WEIGHT` and `MAX_POSITION_WEIGHT` apply to individual positions, not to cash.

## 5.2 Hong Kong Transaction Costs and Board Lots

- **Fee rates are caller-supplied.** The program has no default fee rate; every fee in `calculation_config.transaction_costs` must be provided explicitly.
- **Stamp duty applies to both sides.** Stamp duty, the trading fee, the SFC levy, and the AFRC (formerly FRC) levy are charged on both BUY and SELL and therefore affect cash on both sides.
- **Rounding:** stamp duty rounds up to the nearest HK$1; the trading fee, SFC levy, and AFRC levy each round to the nearest HK$0.01 (each component rounded independently). These follow the official HKEX and IRD rules; any difference is noted in the evidence.
- **Minimum notional filter:** a trade whose `notional_hkd` is below `min_trade_notional_hkd` is not generated. After filtering, the compliance check is re-run because removing trades can break constraints; if the filtered result is infeasible, the response is `INFEASIBLE`.
- **Board lots:** a BUY must be a positive integer multiple of `board_lot_size`. A SELL may liquidate an odd-lot remainder (the holding modulo the board lot size) while the whole-lot portion sells in board lots.

## 6. Review Boundary

An `OK` response means that the supplied data and stated hard constraints produced a schema-valid proposal. It does not mean the data is current in the market, the forecast is accurate, the gain/loss summary is authoritative, or the trades are suitable without qualified human review.

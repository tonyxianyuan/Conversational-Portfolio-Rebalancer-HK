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

Required: for every asset a price, a sector, and a board lot size. Risk inputs: a 90-day correlation matrix is required unless `return_series` supplies it, and each asset's `beta` is required unless `return_series` supplies it; a supplied `correlation_matrix_90d` or `beta` always wins over a derived value. Derivation uses only *complete rows* — rows that carry a return for every universe ticker; a row missing a universe asset is dropped whole, extra tickers in a row are ignored, and at least two complete rows must exist. The derived matrix is the sample Pearson correlation of the complete rows with a unit diagonal; a derived beta is the slope of the asset's returns against the equal-weighted average return of the universe on those rows, because the contract supplies no benchmark return series. A ticker that never appears in the series, fewer than two complete rows, a zero-variance ticker for a derived correlation, or a zero-variance equal-weighted market leg for a derived beta makes the omitted value unavailable: the request is `DATA_INSUFFICIENT` with `MISSING_RETURN_SERIES`, and no value is replaced by zero. A derived beta outside the contract range [-10, 10] is refused the same way rather than clipped or accepted, because the schema bounds a supplied `beta` to that range. When anything is derived, `assumptions` records the derivation and the number of complete rows used. A file that omits `correlation_matrix_90d` or any `beta` must supply `return_series`; omitting the series too is `INPUT_ERROR` (`REQUIRED_FIELD_MISSING` at `return_series`). `correlation_matrix_90d.tickers` must name exactly the universe — no ticker missing, none extra — or the request is `DATA_INSUFFICIENT`; matrix order is free, because rows are realigned to the universe. Optional: expected returns, volatilities, liquidity, factors, and simple daily returns. Conditional: volatility-based metrics require aligned annual volatilities; Sortino ratio and historical drawdown estimation require a sufficiently aligned simple-return series. A correlation matrix alone is not enough to calculate volatility, tracking error, Sortino ratio, or maximum drawdown.

### 3.3 `user_objective`

Schema source: `schemas/user_objective.schema.json`. See §3.5 for objective interpretation.

Required: natural-language `text`. Optional: objective type and structured constraints. Conditional: position and exclusion constraints require a ticker target; sector constraints require a sector name as supplied by `market_data.assets[].sector`, and that name may refer to a ticker the portfolio does not hold yet; factor constraints require one of the six factor names (`growth`, `value`, `momentum`, `quality`, `low_volatility`, `size`); every other constraint type carries no target. `MAX_TRADES` uses `COUNT` and a whole-number value; realized gains use `HKD`; all other constraint types use `DECIMAL`. `RATIO` is not a constraint unit in V1.

These conditional rules live in exactly one place, the table in `src/portfolio_rebalancer/constraint_rules.py`, and are enforced by the typed layer with error code `INVALID_CONSTRAINT_SHAPE`; the JSON Schema checks structure only and deliberately encodes no `if`/`then` copy of them.

Structured values override conflicting parser output only when the caller explicitly confirms that they represent the same statement; otherwise return `INPUT_ERROR`. Unsupported or ambiguous text must not be guessed. V1 supports hard constraints only: wording that expresses a preference rather than a measurable limit returns `INPUT_ERROR` and is never traded off.

### 3.4 `calculation_config`

Schema source: `schemas/calculation_config.schema.json`. See §5 for rounding and annualization conventions.

Required: annualization, risk-free rate, Sortino minimum acceptable return, rounding, tolerances, and solver. Optional: transaction costs. Conditional: gain/loss summary requires cost lots; omitted transaction costs mean zero only with an explicit assumption and warning. Hong Kong does not tax capital gains on share disposals, so no tax configuration exists and the response never reports an estimated tax amount.

### 3.5 Objective Interpretation

The parser implements a **closed grammar**: the only text it accepts is the finite set of patterns in the tables below. A clause that matches no pattern returns `INPUT_ERROR`; the parser never guesses, infers, or approximates an unstated number. The grammar is English-only and matching is case-insensitive, with targets canonicalised as defined below. V1 supports hard constraints only: wording that expresses a preference rather than a measurable limit returns `INPUT_ERROR` and is never traded off. The `hard` field is retained for forward compatibility but must be `true`; `hard: false` is rejected with `INPUT_ERROR` and error code `SOFT_CONSTRAINT_UNSUPPORTED`.

#### Clause segmentation

`text` is segmented into clauses on semicolons, on full stops and commas that are followed by whitespace or by the end of the text, and on the connectors `while` and `and`. The lookahead is what keeps a decimal point (`0.3`), a thousands separator (`500,000`), and a dotted ticker (`0700.HK`) inside one clause. The range construct `between <pct> and <pct>` is recognised before segmentation, so its `and` is never a separator. A leading `also` left in a clause is dropped. Every clause must match exactly one objective pattern or one constraint pattern (a range clause yields two constraints from one pattern). A clause that matches none — including pleasantries, prose, and non-English text — returns `INPUT_ERROR`.

#### Lexical forms

| Form | Accepted spelling | Canonical value |
|---|---|---|
| `<pct>` | an integer or decimal literal immediately followed by `%`, or by the word `percent` | the literal divided by 100 (unit `DECIMAL`) |
| `<num>` | a signed integer or decimal literal, no `%` | the literal as-is (unit `DECIMAL`) |
| `<hkd>` | `HKD` or `HK$` followed by an integer or decimal literal with optional `,` thousands separators | the literal as-is (unit `HKD`) |
| `<n>` | an unsigned integer literal | the literal as-is (unit `COUNT`) |

Rules: a bare `$` is ambiguous and returns `INPUT_ERROR`; written-out numbers are unsupported except the fixed alias `top five`; negative `<pct>` and `<hkd>` literals are rejected, while `<num>` may be negative; percentages are not range-checked at parse time (feasibility judges them). British and American spellings are equivalent (`minimise`/`minimize`, `maximise`/`maximize`, `realised`/`realized`).

#### Direction keywords

All bounds are **inclusive**; the wording does not change inclusivity, and the boundary case is judged with the tolerances in §3.4.

- `<max>` = `at most` | `no more than` | `not more than` | `at or below` | `below` | `under` | `up to` | `less than` — or the verb forms `cap <target> at`, `limit <target> to`. A prepositional `at` in front of a comparison is optional, so `at no more than` reads the same as `no more than`.
- `<min>` = `at least` | `no less than` | `not less than` | `at or above` | `above` | `minimum of` | `more than`, with the same optional `at`.

A range phrase `between <pct-a> and <pct-b>` on one target yields the pair `<min> = <pct-a>`, `<max> = <pct-b>`; it is malformed and returns `INPUT_ERROR` unless `<pct-a> < <pct-b>`.

#### Unit discipline

The unit marker is mandatory and type-specific: weight, return, volatility, tracking-error, turnover, cash, and top-5 constraints require `<pct>`; beta and factor-exposure constraints require `<num>`; `MAX_TRADES` requires `<n> trades`; `MAX_REALIZED_GAIN_HKD` requires `<hkd>`. A clause whose number carries the wrong or a missing marker (for example `keep AAA below 0.5` or `beta below 120%`) returns `INPUT_ERROR`.

#### Target resolution

A constraint subject is resolved in this order:

1. If the clause names the subject with the word `sector` (for example `Technology sector`), the target is a sector and the name must be supplied by `market_data.assets[].sector`.
2. Otherwise the subject token is compared, case-insensitively, against the supplied sector names and, upper-cased, against the supplied universe tickers. Exactly one match wins.
3. If both match — a sector name that is also a supplied ticker — the clause returns `INPUT_ERROR`, and the caller can disambiguate with the word `sector`.
4. If neither matches, the token is accepted as a ticker when it is ticker-shaped after upper-casing (`^[A-Z0-9.-]{1,20}$`), so an exclusion may name an unheld ticker; otherwise the clause returns `INPUT_ERROR`.

Sector names are compared against the supplied list rather than against a name shape, because every alphabetic word is ticker-shaped once upper-cased; a shape test alone would make every sector clause ambiguous. A `<factor>` target is one of the six factor names (`growth`, `value`, `momentum`, `quality`, `low_volatility`, `size`), matched case-insensitively with spaces and underscores interchangeable (`low volatility` → `low_volatility`), and is recognised only inside the factor-exposure template, so the bare words `growth` or `value` never parse as factors.

#### Constraint phrase table

Templates use `[...]` for optional words. `<bound>` is `<min>` or `<max>` per the type's direction.

| Canonical type | Template | Target | Unit | Canonical example → parsed value |
|---|---|---|---|---|
| `MIN_POSITION_WEIGHT` | `[keep\|hold\|maintain] <ticker> [at] <min> <pct> [of the portfolio]` | ticker | DECIMAL | `hold AAA at least 20% of the portfolio` → `AAA`, `0.20` |
| `MAX_POSITION_WEIGHT` | `[keep] <ticker> [at] <max> <pct> [of the portfolio]` | ticker | DECIMAL | `AAA at or below 50%` → `AAA`, `0.50` |
| `MIN_SECTOR_WEIGHT` | `<sector> [sector] [at] <min> <pct> [of the portfolio]` | sector | DECIMAL | `Technology at least 10%` → `Technology`, `0.10` |
| `MAX_SECTOR_WEIGHT` | `[keep] <sector> [sector] [at] <max> <pct> [of the portfolio]` | sector | DECIMAL | `keep Technology at or below 45% of the portfolio` → `Technology`, `0.45` |
| `MAX_SECTOR_ACTIVE_WEIGHT` | `<sector> active weight <max> <pct>` | sector | DECIMAL | `Financials active weight at most 5%` → `Financials`, `0.05` |
| `MIN_EXPECTED_RETURN` | `expected return [of] <min> <pct>` | — | DECIMAL | `expected return of at least 8%` → `0.08` |
| `MAX_VOLATILITY` | `[portfolio] volatility <max> <pct>` | — | DECIMAL | `volatility below 15%` → `0.15` |
| `MIN_BETA` | `[portfolio] beta <min> <num>` | — | DECIMAL | `beta at least 0.8` → `0.8` |
| `MAX_BETA` | `[portfolio] beta <max> <num>` | — | DECIMAL | `beta no more than 1.2` → `1.2` |
| `MAX_TRACKING_ERROR` | `tracking error <max> <pct>` | — | DECIMAL | `tracking error at most 3%` → `0.03` |
| `MAX_TURNOVER` | `turnover <max> <pct>` | — | DECIMAL | `turnover under 20%` → `0.20` |
| `MAX_TRADES` | `<max> <n> trade[s]` | — | COUNT | `no more than 10 trades` → `10` |
| `MIN_CASH_WEIGHT` | `[keep\|hold] <min> <pct> in cash` or `cash <min> <pct>` | — | DECIMAL | `keep at least 5% in cash` → `0.05` |
| `MAX_CASH_WEIGHT` | `cash <max> <pct>` or `[keep] <max> <pct> in cash` | — | DECIMAL | `cash at most 30%` → `0.30` |
| `MAX_TOP5_WEIGHT` | `top 5 [positions] <max> <pct> [in total]` (`top 5`, `top-5`, `top five`) | — | DECIMAL | `top 5 at most 60% in total` → `0.60` |
| `MIN_FACTOR_EXPOSURE` | `<factor> [factor] exposure <min> <num>` | factor | DECIMAL | `quality factor exposure at least 0.3` → `quality`, `0.3` |
| `MAX_FACTOR_EXPOSURE` | `<factor> [factor] exposure <max> <num>` | factor | DECIMAL | `momentum exposure at most 0.6` → `momentum`, `0.6` |
| `MAX_REALIZED_GAIN_HKD` | `[realized\|realised] gains <max> <hkd>` | — | HKD | `realized gains at most HKD 500,000` → `500000` |
| `EXCLUDE_TICKER` | `exclude <ticker>` or `do not [buy\|hold\|trade] <ticker>` | ticker | — | `exclude 0700.HK` → `0700.HK` |

#### Objective phrase table

| Canonical objective | Template |
|---|---|
| `MINIMIZE_VOLATILITY` | `minimize\|minimise [portfolio] volatility` |
| `MAXIMIZE_SHARPE` | `maximize\|maximise [the] Sharpe [ratio]` |
| `MINIMIZE_TRACKING_ERROR` | `minimize\|minimise tracking error` |
| `TARGET_RETURN` | `target [an annual\|a] return of <pct>` — yields the objective **plus** a `MIN_EXPECTED_RETURN` constraint at `<pct>/100`; a target phrase without `<pct>` returns `INPUT_ERROR` |
| `MINIMIZE_TURNOVER` | `minimize\|minimise turnover` |

A text may carry an objective alone, constraints alone, or both. A text with neither matches no clause pattern and returns `INPUT_ERROR`.

#### Unsupported and ambiguous wording

The following always return `INPUT_ERROR`, never an inferred value:

| Wording | Reason |
|---|---|
| `prefer`, `ideally`, `if possible`, `try to` | preference, not a hard constraint |
| `a little`, `somewhat`, `roughly`, `about`, `reasonable` | no measurable limit |
| `risk` without the word `volatility` (for example `reduce risk a little`) | ambiguous quantity |
| `Sharpe above 1.2` and other Sharpe-bound phrasing | no such constraint type exists |
| `$500,000` without the `HK` marker | ambiguous currency |
| a subject that is both a supplied sector name and a supplied ticker | ambiguous target |
| `between 20% and 10%` | malformed range |
| `no more than 10.5 trades` | non-integral count |
| non-English text | grammar is English-only |

#### Canonical form, duplicates, and agreement

Every parsed clause is reduced to the canonical form `(type, target, value, unit)` with the target canonicalised (ticker upper-cased, sector in the supplied spelling, factor in snake_case) and `<pct>` already divided by 100; the matched substring is preserved as `source_text`. Identical canonical constraints from one text are merged; constraints sharing `(type, target)` with different values are all kept in source order and judged in feasibility. If both text and structured constraints are present, the two sets are compared as canonical forms, ignoring `id` and `source_text`; structured values override conflicting parser output only when the caller explicitly confirms that they represent the same statement, and any other disagreement returns `INPUT_ERROR`.

### 3.6 Timestamp and Freshness Semantics

- `data_timestamp` in the response is the earliest of `portfolio_state.as_of` and `market_data.as_of`, identifying the oldest data on which the proposal relies.
- If the absolute skew between the two input timestamps exceeds `max_input_timestamp_skew_seconds`, the inputs describe different market states and the request returns `INPUT_ERROR`.
- Data age is measured from each input timestamp to processing time. If `max_data_age_seconds` is set and any required input exceeds it, the request returns `DATA_INSUFFICIENT` when `allow_stale_data` is `false`; otherwise processing continues with a `STALE_DATA` warning naming the affected field paths.
- Timestamps that fail RFC 3339 parsing are schema errors, not freshness failures.

## 4. Response Contract

Every response contains all keys below. On `OK`, proposal objects are populated subject to documented metric availability. On non-OK statuses, inapplicable objects may be `null`, arrays may be empty, and `errors` must explain the failure. No non-OK response may present trades as approved or executable. Warnings produced before a stop (for example `STALE_DATA` or `REPORTED_WEIGHT_MISMATCH`) stay on a non-OK response unless the same condition is already stated in `errors`.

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

**Schema-enforced status conditionals.** The response schema encodes the status rules above with JSON Schema `if`/`then`, so an illegal status-and-field combination fails validation instead of reaching a caller: `OK` carries `errors: null`, no relaxation proposal, a timestamp, non-null analysis sections, `constraint_compliance_check.all_satisfied: true`, `rechecked_after_rounding: true`, and `human_review_required: true`; a non-`OK` response carries no proposed trades, a null compliance check, and null analysis objects; only `INFEASIBLE` carries a `constraint_relaxation_proposal`, with `requires_user_approval: true`; every non-`OK` status other than `INFEASIBLE` carries a non-empty `errors` array; and every status reached after input validation carries a timestamp (only `INPUT_ERROR` and `OUTPUT_VALIDATION_FAILED` may have `data_timestamp: null`, because no valid timestamp may exist at that point).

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

Every post value is computed from the rounded book that §4.6 rechecked, never from the continuous target: the response must describe the portfolio the client would actually hold.

`delta` means `post - pre`; for positive loss magnitudes, a negative delta indicates improvement. A zero denominator returns `null`, not infinity. Where a risk input may be derived from `return_series`, the `method` text says "supplied or derived" so a derived beta or correlation matrix is not reported as supplied.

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

`factor_exposures` requires `growth`, `value`, `momentum`, `quality`, `low_volatility`, and `size`. Each contains `{pre, post, delta, coverage_pre, coverage_post, method}`. A value is the weight of the book exposed to the factor: the sum of each held asset's weight times its supplied score, with the cash leg contributing zero. It is deliberately not divided by the covered weight — the same summed figure is what a `MIN_FACTOR_EXPOSURE` or `MAX_FACTOR_EXPOSURE` limit is checked against, so a cash-diluted book cannot publish one number and be graded on another. Coverage is the holding weight with available scores, reported beside the value so a reader can see how much of the book the figure describes. A factor value is `null` unless coverage is complete for the relevant holdings; partial coverage is reported but never presented as a complete exposure.

### 4.5 Realized Gain/Loss Summary

`realized_gain_loss_summary` requires:

- `status`: `CALCULATED`, `PARTIAL`, or `NOT_AVAILABLE`.
- `lots`: lot-level `{ticker, lot_id, sale_shares, proceeds_hkd, cost_basis_hkd, realized_gain_loss_hkd, holding_period_days}`.
- `total_realized_gain_loss_hkd`, or `null` when incomplete.
- `taxes_applicable`: always `false` for Hong Kong, which does not tax capital gains on share disposals; this summary is informational and is not tax advice.
- `assumptions` and `warnings`.

No `estimated_tax_*` field is produced and no tax amount is reported as zero. `cost_lots` identify which lots were sold and how long they were held, but never generate a tax liability.

### 4.6 Constraint Compliance

`constraint_compliance_check` contains `all_satisfied`, `rechecked_after_rounding`, and `checks`. Every user-stated constraint has one check; a request that states no hard constraints publishes `checks: []` with `all_satisfied: true` (vacuously), and its rationale says no limit was evaluated rather than claiming a limit was met:

- `constraint_id`, `description`, and `result` (`PASS`, `FAIL`, or `UNKNOWN`).
- `post_trade_value`, `limit`, `buffer`, and `unit`; non-numeric constraints use `null` numeric fields.
- `evidence`: formula or direct observation plus source field paths.
- `rechecked_after_rounding`: always `true` for an `OK` proposal.

For a maximum constraint, `buffer = limit - post_trade_value`; for a minimum, `buffer = post_trade_value - limit`. A satisfied numeric constraint has a nonnegative buffer after applying only the documented numerical tolerance. `OK` requires every hard constraint to be `PASS`; `UNKNOWN` cannot be treated as compliance.

A check that fails after rounding is not immediately a verdict. One bounded repair attempt asks for a marginally less demanding target — a failing maximum is tightened by the amount the rounded book overshot it — and rechecks; if that does not clear every check, the response is `INFEASIBLE` with an empty `proposed_trades` and a §4.8 proposal naming the value the rounded book actually reached. Tightening is not relaxing: the stated limit is still the limit, nothing the user forbade is admitted, and no approval is implied. A check whose data is absent at this stage is `UNKNOWN`, which §4.0 rule 3 turns into `DATA_INSUFFICIENT`.

### 4.7 Execution Notes

`execution_notes` contains:

- `order_sequence`: stable sequence of trade references with funding dependencies. Each entry is the string `"<ACTION> <TICKER>"` (for example `"SELL AAA"`), at most 500 entries, with no repeats. One entry per distinct action-and-ticker: two trades in the same name and direction are one instruction for the summed shares.
- `liquidity_flags`: `{ticker, flag, average_daily_volume_20d, trade_to_adv_ratio, reason}`; flag is `NORMAL`, `THIN`, or `UNKNOWN`. One entry per traded ticker, in ticker order, covering both sides when a name is sold and bought: liquidity is a property of the name, not of a direction, because both legs go through the same book.
- `orders`: `{ticker, recommended_order_type, limit_price_hkd, reason}`, one per entry of `order_sequence` and in the same order.
- `human_review_required`: always `true`.
- `execution_disclaimer`: states that these are recommendations only and no order was sent.

Use SELLs before dependent BUYs when proceeds fund purchases. Use `LIMIT` when prices are static, liquidity is thin/unknown, or market-order policy is absent. `MARKET` is permissible only under an explicit caller policy and sufficient liquidity evidence. A limit price is `null` unless an authorized pricing rule supplies it.

The sequence states an order, not a funding proof. It puts the whole of the sale proceeds ahead of the purchases that may depend on them, and it claims nothing further: a sell whose rounded proceeds do not cover its own levies is a charge rather than a credit, and a sale settles on its own schedule, so a book that begins with less cash than the plan spends can still run down partway through even with every sell worked first. What does follow is conditional — given that every sell credits, the sell block only raises the running balance and the buy block only lowers it, so the running balance never falls below the smaller of the opening balance and the final one. Which of the two is the low point depends on the plan: the final balance when the plan spends at least everything the sells raise, the opening balance when it does not. A plan with nonnegative opening cash and nonnegative final cash therefore has no intermediate shortfall, but the ordering is a bound of that shape rather than permission to spend money the account does not yet hold. Neither the credit nor the settlement timing is assumed; both are for the reader to check against their own fee schedule.

This version implements the narrowest reading of that rule, because neither policy exists in `calculation_config`: every recommendation is `LIMIT`, every `limit_price_hkd` is `null`, and the reason states which of the three conditions applies. The liquidity cutoff is disclosed rather than implied — a trade whose shares exceed 10% of the supplied `average_daily_volume_20d` is `THIN`, one within the cutoff is `NORMAL`, and one with no usable volume (absent, zero, or not a finite number) is `UNKNOWN`; absent volume is never read as liquid. `trade_to_adv_ratio` is that comparison as a decimal fraction of one day's volume — `0.25` is a quarter of a day, never a percentage — reported at the configured metric precision. The flag is decided on the published figure, not on a more precise one, so a ratio that prints as exactly `0.10` reads `NORMAL` instead of contradicting its own flag. Two cases keep the verdict and withhold the figure: a ratio too large to state is `null` rather than an infinity, so `THIN` may appear with a null ratio, and the reason says why.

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
4. Normalize each change as `|proposed − original| / |original|`, so a weight, an HKD amount, and a trade count are comparable without a per-unit yardstick; a zero original has no scale and uses the absolute change. Rank candidates lexicographically by: fewest constraints changed, smallest normalized change, then canonical constraint ID ascending (numeric, so `C9` precedes `C10`).
5. Propose the top-ranked relaxation. If no single-constraint relaxation restores feasibility, propose the smallest ranked combination and state that a multi-constraint relaxation is required.

`proposed_trades` must be empty unless the user explicitly approves a relaxed constraint and submits a new request.

### 4.9 Client Rationale

`one_paragraph_rationale` is one concise paragraph explaining the objective, main rounded trades, material risk/exposure changes, compliance result, and important tax or data limitations. It must not promise performance or omit human review.

### 4.10 Check-Only Preflight Report

`--check-only` runs boundary validation and normalization only and prints one report conforming to `schemas/check_report.schema.json`, not to `rebalancing_response.schema.json`. The report carries `mode` (always `"check_only"`), `status`, `data_timestamp`, `assumptions`, `warnings`, `errors`, and `proposed_trades` (always `[]`). Preflight never parses `user_objective.text`, never evaluates feasibility, and never calls the solver, so its status set is `OK`, `INPUT_ERROR`, `DATA_INSUFFICIENT`, `NUMERICAL_ERROR`, or `OUTPUT_VALIDATION_FAILED`; `INFEASIBLE` and `OPTIMIZATION_FAILED` are never preflight statuses. `OK` means the four documents passed validation and normalized successfully, including any derived risk input; it does not assert that the objective parses, that the risk data the objective needs is present, or that a feasible proposal exists. On `OK`, `errors` is `null` and `data_timestamp` is present; every other status carries a non-empty `errors` array. `assumptions` carries the normalization assumptions plus the zero-cost assumption when costs were omitted and any derived-risk assumption, each recorded once; `warnings` follows the §4 value-disclosure boundary. A stage exception inside validation (`TypeError`/`ValueError`) is mapped in the report itself as `OUTPUT_VALIDATION_FAILED`; an exception inside normalization is mapped as `OUTPUT_VALIDATION_FAILED` for `TypeError`/`ValueError`/`ResponseValidationError` or `NUMERICAL_ERROR` for `ArithmeticError`, naming only the stage and exception class. Any other exception escaping the pipeline boundary, or a report that fails its own schema, yields the fixed `OUTPUT_VALIDATION_FAILED` report with exit code 2. Stderr logging keeps the same one-request-id, value-free records as a full run, ending with the `validation_completed` summary record.

## 4.0 Status Mapping

Determining which failure status to return follows one fixed priority order, applied top-to-bottom; the first matching rule wins. No module may choose a different order.

1. Invalid, ambiguous, unsupported, or self-contradictory input → `INPUT_ERROR`. This includes an objective stated two ways that disagree: `objective_type` and the objective text must name the same objective, and a request that states none is refused rather than guessed.
2. Hard constraints that are mutually contradictory under the available data → `INFEASIBLE` (with a relaxation proposal).
3. Any hard constraint that cannot be evaluated (`UNKNOWN`) → `DATA_INSUFFICIENT`, and `proposed_trades` must be empty (must not present as `OK`).
4. Missing data required by the objective per the table below → `DATA_INSUFFICIENT`.
5. Data complete but the solver fails or does not converge → `OPTIMIZATION_FAILED`.
6. Non-finite values or an invalid matrix → `NUMERICAL_ERROR`.

Rule 1 covers a request that contradicts itself before any market data is consulted — specifically, excluding a ticker while also requiring a minimum weight above zero in it. An excluded position is held at weight 0, so no admissible portfolio satisfies both, and the disagreement is between two statements the client made rather than between a limit and the data. It is therefore `INPUT_ERROR` and carries no relaxation proposal: §4.8 would otherwise offer to weaken a limit when the request itself needs restating, and an exclusion may only be changed by an explicit user decision. A maximum on an excluded ticker, or a floor of zero, is satisfied at weight 0 and is not an error.

Rule 2 covers the consequences that appear only once the supplied data is read. An exclusion is a position pinned to zero, and every check that needs the universe or the covariance treats it as one: a sector's reachable weight omits that member, a beta or factor extreme cannot borrow exposure from it, tracking distance counts the benchmark leg the portfolio cannot match, and holding it becomes a forced sale counted in turnover and in the trade count. When such a consequence puts a stated limit out of reach, the request is `INFEASIBLE` and the relaxation moves that limit — never the exclusion, for the same reason as above.

Required data by objective (in addition to prices):

| objective_type | Required data beyond prices | Missing-data status |
|---|---|---|
| MINIMIZE_VOLATILITY | `volatility_annual` for every asset | `DATA_INSUFFICIENT` |
| MAXIMIZE_SHARPE | `expected_return_annual` and `volatility_annual` for every asset | `DATA_INSUFFICIENT` |
| MINIMIZE_TRACKING_ERROR | `benchmark.weights` and `volatility_annual` | `DATA_INSUFFICIENT` |
| TARGET_RETURN | `expected_return_annual` and at least one `MIN_EXPECTED_RETURN` constraint | `DATA_INSUFFICIENT` |
| MINIMIZE_TURNOVER | prices and holdings only | — |

**What the objective allocates.** The optimizer chooses weights for the whole budget, cash included, and the cash leg carries zero return and zero variance. Cash is therefore bounded only by `MIN_CASH_WEIGHT` and `MAX_CASH_WEIGHT`. An unbounded cash leg gives `MINIMIZE_VOLATILITY` its literal answer — the riskless leg is the only zero-variance item, so it absorbs the portfolio — and a client who wants to stay invested says so with a cash cap. No stage assumes full investment on the client's behalf, because assuming it would be an unstated preference.

**Boundary enforcement.** A stage exception that escapes assembly is mapped to a fixed public status: `ArithmeticError` to `NUMERICAL_ERROR` (`METRIC_NOT_FINITE`), `ResponseValidationError`, `ValueError`, or `TypeError` to `OUTPUT_VALIDATION_FAILED`, and any other unexpected exception is caught at the CLI boundary and answered with the fixed schema-valid `OUTPUT_VALIDATION_FAILED` document and exit code 2. Diagnostics produced by this mapping name only the stage and exception class, never the exception message. Every request carries one `request_id`; structured logs on standard error carry codes, counts, field paths, status, and duration only, never input values or diagnostic messages.

## 5. Formatting and Stable-Ordering Conventions

- **Percentages and weights:** JSON decimal fractions; `0.10` means 10%. Deltas are signed fractions, not percentage points. Weights serialize half-even to `weight_decimals`; the §5.1 budget identity is verified against `numerical_tolerances.weight_sum`, so the direction of a rounding tie can never change a compliance verdict.
- **Currency:** HKD JSON numbers, rounded half-up only at serialization to configured decimals. Internal money uses Decimal arithmetic. Amounts and weights deliberately use different modes: settlement rounds half-up, computed weights round half-even.
- **Shares:** integer counts and whole board lots. BUY quantity must be a positive integer multiple of the asset `board_lot_size`; SELL may liquidate an odd-lot remainder while the whole-lot portion sells in board lots. `board_lot_size` is a required field per asset, so an absent value fails schema validation with `INPUT_ERROR` and is never defaulted to 1.
- **Dates and times:** ISO 8601 dates and RFC 3339 UTC timestamps. Acquisition dates determine holding periods using calendar days.
- **Metrics:** retain internal precision and serialize using round-half-even to `metric_decimals`. Reject NaN and infinity. Sector weights, factor values, and factor coverage are weights rather than metrics and serialize at `weight_decimals`. A delta is computed from the unrounded pre and post values and then rounded independently, so a published delta is never the difference of two published numbers that were already rounded.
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

## 7. Known Limitations

These are released, disclosed limitations of the current implementation, not defects to be discovered later. Each is visible in the response where it matters.

- **No tax modelling.** Hong Kong does not tax capital gains on share disposals, so `realized_gain_loss_summary` is informational and no tax amount is estimated or reported as zero.
- **Realized gain/loss uses gross proceeds.** The summary's `proceeds_hkd` is the gross trade notional; statutory fees are reported on each trade and are not netted into the summary. The basis is stated in the summary's own `assumptions`.
- **Caller-supplied costs.** Transaction-cost parameters have no defaults; when `transaction_costs` is absent the zero-cost assumption is registered explicitly rather than guessed.
- **Derived risk inputs.** When `correlation_matrix_90d` or a `beta` is omitted, normalization derives it from complete rows of the supplied simple daily return series (see §3.2); a supplied value still wins, and a derived beta outside [-10, 10] is refused rather than clipped. The two-complete-row floor is a derivability requirement, not a statistical-adequacy guarantee: a short series yields noisy sample correlations and betas, and the response's `assumptions` state how many complete rows were used. Volatilities, expected returns, and liquidity are never derived from the series.
- **Return-series sample size.** `sortino_ratio` and `max_drawdown_estimate` are only as informative as the supplied return series. The shipped fixture has four daily rows, so its published ratios are arithmetically correct but statistically illustrative; the `method` text states what was computed, not how many periods were used.
- **Fixed liquidity cutoff and no pricing policy.** The 10% trade-to-20-day-average-volume cutoff is the disclosed policy constant `execution.THIN_TRADE_TO_ADV`, not a configuration field. Every recommendation is `LIMIT` with a `null` limit price because no market-order or pricing policy exists.
- **Bounded relaxation search.** The minimum-relaxation search considers single-limit changes and pairs only. When three or more independent conflicts leave no single change or pair clearing every violation, the proposal names the conflicts with an empty `relaxations` list and a basis stating why no value is proposed. A solver-proven conflict the analytic checks cannot locate likewise names every numeric limit as a candidate and proposes no value.
- **Preflight is not a plan.** `--check-only` stops after validation and normalization; its `OK` report means the files are well-formed and any omitted risk inputs were derivable, not that the constraints are feasible or a proposal exists. A full run is needed for that.
- **Illustrative fixture.** A hand-written illustrative output exists only in the repository's development tests and is not shipped in the wheel or source distribution; it is not the result of a live run, and live outcomes are pinned to the other goldens from actual responses.

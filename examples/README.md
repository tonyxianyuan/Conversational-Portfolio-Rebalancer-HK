# Synthetic Examples

All fixtures are synthetic and contain no real client or market data. Each directory contains the four input documents defined by the versioned schemas under `schemas/`: `portfolio_state.json`, `market_data.json`, `user_objective.json`, and `calculation_config.json`.

| Directory | Purpose | Expected schema-validation outcome | Expected final status |
|---|---|---|---|
| `valid_minimal/` | Smallest complete, internally consistent input set with benchmark, cost lots, factors, liquidity, and a simple return series | All four inputs pass | `OK` with fully populated metrics, gain/loss summary, and compliance evidence |
| `invalid_input/` | `portfolio_state.json` has a negative share count for AAA and a `base_currency` other than HKD | Portfolio schema validation fails | `INPUT_ERROR` before any financial processing |
| `infeasible_constraints/` | Individually valid hard constraints `MIN_POSITION_WEIGHT(AAA)=0.20` and `MAX_POSITION_WEIGHT(AAA)=0.10` contradict each other | All four inputs pass | `INFEASIBLE` with a minimum-relaxation proposal; no trades are proposed |
| `insufficient_data/` | `market_data.json` supplies only prices, betas, and the correlation matrix; no volatilities, expected returns, or return series, while the objective requires volatility | All four inputs pass | `DATA_INSUFFICIENT` because the covariance matrix cannot be constructed for the requested objective |

## Preparing a file from a real market-data export

The fixtures above are synthetic. The four JSON documents are the entire
interface: a program outside this repository may fetch or export market data,
but it must hand over files shaped like the schemas under `schemas/`, because
the CLI reads nothing else. This section lists what a vendor export typically
does not carry, so a file can be prepared from this guide alone. Copy
`valid_minimal/` as a working starting point.

Rules that apply to all four files:

- UTF-8 JSON, each file at most 8 MiB. Unknown keys are rejected
  (`additionalProperties: false`), so drop extra export columns instead of
  passing them through.
- `portfolio_state.json` and `market_data.json` must carry
  `"schema_version": "1.0.0"`.
- Tickers are compared exactly as supplied: uppercase letters, digits, `.` and
  `-`, 1–20 characters. Lowercase letters are rejected by the schema rather
  than folded to uppercase, and `0700` and `700` are different listings. Use
  one spelling everywhere — assets, positions, benchmark weights, return rows,
  and constraint targets.
- Timestamps are RFC 3339 instants such as `2026-11-27T21:00:00Z`. The
  response's `data_timestamp` is the earlier of `portfolio_state.as_of` and
  `market_data.as_of`; their absolute difference may not exceed
  `calculation_config.data_policy.max_input_timestamp_skew_seconds`.

### `market_data.json`

Required at the top: `schema_version`, `as_of`, and `assets` (1–500 entries).
Each asset needs four fields:

| Field | Rule | Typical vendor export |
|---|---|---|
| `ticker` | ticker string | present |
| `price_hkd` | number > 0, Hong Kong dollars | present, but must be adjusted |
| `sector` | 1–100 characters | usually absent — add from a security master |
| `board_lot_size` | integer ≥ 1 | usually absent — add per listing |

`board_lot_size` is never defaulted to 1, and `sector` classifies both the
holding and any sector constraint, so both must be supplied for every asset.

**Prices must be split-adjusted.** `price_hkd` values the holdings and sizes
every trade, and the tool does not detect or apply corporate actions. When a
vendor export carries raw historical prices across a split, bonus issue, or
rights issue, convert prices, position share counts, and cost-lot quantities
and unit costs to one consistent adjusted basis before building the files. A
raw price paired with an older share count is a data error the schema cannot
see.

Optional per-asset fields are omitted (or `null` where the schema allows it)
rather than guessed when unavailable:

- `beta`: risk input (below), within [-10, 10]; omit it, do not write `null`.
- `expected_return_annual`, `volatility_annual`: annual decimal fractions, for
  example `0.09` for 9% and `0.22` for 22%, within [-1, 1] and (0, 5]
  respectively. These are never derived from the return series; supply them
  when the objective needs them.
- `average_daily_volume_20d` (shares per day, ≥ 0) and `spread_bps` (0–1000):
  optional liquidity context. Absent volume is flagged `UNKNOWN`, never treated
  as liquid.
- `factor_exposures`: the six keys `growth`, `value`, `momentum`, `quality`,
  `low_volatility`, `size`, each a number or `null`.

#### Risk inputs: correlation matrix, beta, or return series

Three shapes are accepted. Normalization derives only omitted values; a
supplied value always wins.

1. **Supplied matrix and betas.** `correlation_matrix_90d` holds `tickers`
   (must name exactly the universe — no asset missing, none extra; order is
   free) and `values` (square symmetric matrix, unit diagonal, entries in
   [-1, 1], positive semidefinite within `numerical_tolerances.matrix_psd`).
   Every asset carries `beta`. A matrix that is not square, not symmetric, or
   lacks a unit diagonal fails as `NUMERICAL_ERROR` (`INVALID_CORRELATION_MATRIX`);
   one that fails the semidefiniteness tolerance fails as `NUMERICAL_ERROR`
   (`MATRIX_NOT_PSD`).
2. **Return series only.** Omit `correlation_matrix_90d` and every `beta`, and
   supply `return_series`; both are derived from the same simple daily returns.
3. **Mixed.** Supply whichever matrix or betas you trust and the series for the
   rest; the supplied values are kept.

`return_series` has the shape
`{"frequency": "DAILY", "return_type": "SIMPLE", "rows": [...]}` with 2–3000
rows. Each row is `{"date": "YYYY-MM-DD", "returns": {"TICKER": value, ...}}`.
Write rows in ascending date order, because Sortino ratio and maximum drawdown
compound them in the order supplied. Use simple decimal fractions rather than
percentages (`0.004` is +0.4%, `-0.006` is -0.6%, each within [-1, 1]), and
keep every ticker's entries on the same row.

Derivation uses only **complete rows** — rows that carry a return for every
universe asset. A row missing any universe ticker is dropped whole; extra
tickers are ignored. At least two complete rows must exist and every universe
ticker must appear. The derived correlation matrix is the sample Pearson
correlation over the complete rows with a unit diagonal; a derived beta is the
slope of the asset's returns against the equal-weighted average return of the
universe, because the contract has no benchmark return series. Fewer than two
complete rows, a ticker that never appears, a zero-variance asset return column
when a matrix is derived, or a zero-variance equal-weighted market leg when
beta is derived gives `DATA_INSUFFICIENT` with `MISSING_RETURN_SERIES` — never
a zero. A derived beta outside the contract range [-10, 10] is refused the
same way rather than clipped or accepted: supply that beta explicitly or a
longer return series. Two rows is only a derivability floor, not a statistical
guarantee:
supply a history comparable to the 90-day horizon the matrix is named for, and
supply `beta` directly if you need betas against a specific index rather than
the equal-weighted universe. Omitting the matrix or a beta without any
`return_series` is `INPUT_ERROR` (`REQUIRED_FIELD_MISSING` at `return_series`).

Volatility, expected returns, factor exposures, and liquidity are not derived
from the series. The return series is also the only basis for `sortino_ratio`
and `max_drawdown_estimate`; without it those metrics are `null` with a
warning.

#### What the objective requires

| `objective_type` | Data beyond prices and holdings |
|---|---|
| `MINIMIZE_VOLATILITY` | `volatility_annual` for every asset |
| `MAXIMIZE_SHARPE` | `expected_return_annual` and `volatility_annual` for every asset |
| `MINIMIZE_TRACKING_ERROR` | `benchmark.weights` and `volatility_annual` for every asset |
| `TARGET_RETURN` | `expected_return_annual` for every asset and a `MIN_EXPECTED_RETURN` constraint |
| `MINIMIZE_TURNOVER` | none |

A required value that is absent returns `DATA_INSUFFICIENT` naming the missing
field (`MISSING_VOLATILITY`, `MISSING_EXPECTED_RETURN`, `MISSING_BENCHMARK`).
Covariance needs a volatility for every asset, so a correlation matrix alone
never turns on volatility-based metrics.

### `portfolio_state.json`

Required: `schema_version`, `as_of`, `base_currency` (must be exactly `"HKD"`;
any other value is rejected), `cash_hkd` (number ≥ 0, HKD), and `positions`
(1–500 entries). Each position requires `ticker` and `shares` (integer ≥ 0). A
position ticker absent from `market_data.assets` is `UNKNOWN_TICKER`; a
repeated ticker is `DUPLICATE_TICKER`.

Optional:

- `reported_weight`: a cross-check only. The tool recomputes the weight from
  holdings and prices and keeps the recomputed value; when the two differ by
  more than the constraint tolerance it emits a `REPORTED_WEIGHT_MISMATCH`
  warning rather than rejecting the file.
- `cost_lots`: needed only for `realized_gain_loss_summary`. Each lot requires
  `lot_id`, `acquisition_date` (YYYY-MM-DD), `quantity` (> 0), and
  `unit_cost_hkd` (≥ 0). Lot quantities for a position may cover fewer shares
  than `shares` — a sell reaching uncovered shares makes the summary `PARTIAL`
  or `NOT_AVAILABLE` with `MISSING_COST_LOT`, while a proposal can still be
  produced — and they may not total more than `shares`
  (`COST_LOT_QUANTITY_MISMATCH`). An `acquisition_date` after
  `portfolio_state.as_of` is rejected (`COST_LOT_ACQUISITION_DATE`). Omit the
  field when you have no lot data.
- `benchmark`: `name` and `weights` (asset tickers → weights in [0, 1], at
  most one plus the weight-sum tolerance in total; an unknown ticker is
  `BENCHMARK_UNKNOWN_TICKER`). Optional `sector_exposures` must equal the
  per-sector sums of those weights or the request is `INPUT_ERROR`.
- `reported_risk_metrics` and per-position `factor_exposures`: accepted and
  validated for compatibility, but currently ignored — the tool calculates
  metrics and factor exposures from `market_data`, and these fields never
  replace the calculated values.

### `user_objective.json`

Required: `text`, an English sentence that must match the closed grammar and
the exact unit markers in `Agent.md` §3.5 (`20%`, `0.8`, `HKD 500,000`,
`10 trades`), with `and`, commas, semicolons, and full stops separating
clauses. Wording that expresses a preference or a vague quantity returns
`INPUT_ERROR`; the parser never guesses.

Optional: `objective_type` — one of `MINIMIZE_VOLATILITY`, `MAXIMIZE_SHARPE`,
`MINIMIZE_TRACKING_ERROR`, `TARGET_RETURN`, `MINIMIZE_TURNOVER`; when supplied
it must name the objective the text states. `structured_constraints`: each
entry carries `id`, `type`, `value`, `unit`, `hard: true`, optional
`source_text`, and a `target` only for position, sector, factor, and exclusion
constraints. Units are `DECIMAL` for every numeric type except `MAX_TRADES`
(`COUNT`) and `MAX_REALIZED_GAIN_HKD` (`HKD`); `EXCLUDE_TICKER` carries only
its ticker target. Structured constraints must agree with the text, and a
disagreement is `INPUT_ERROR` rather than an override. The simplest way to
author an objective is `text` alone, or `text` plus `objective_type`, letting
the parser produce the constraints.

### `calculation_config.json`

Every setting is caller-supplied; nothing is defaulted. Required:

- `annualization_factor` (integer 1–366, e.g. `252`), `risk_free_rate_annual`
  and `sortino_mar_annual` (annual decimal fractions),
- `data_policy`: `max_input_timestamp_skew_seconds` (integer ≥ 0),
  `max_data_age_seconds` (integer ≥ 0 or `null`), `allow_stale_data` (boolean),
- `rounding`: `money_decimals` (0–6), `weight_decimals` (0–10),
  `metric_decimals` (0–10),
- `numerical_tolerances`: `weight_sum`, `constraint`, `matrix_psd` (each > 0
  and ≤ 0.1),
- `optimization`: `solver` — one of `CLARABEL`, `SCS`, `OSQP`, `HIGHS`,
  `SCIPY` — and optional `max_iterations` (integer ≥ 1 or `null`).

Optional `transaction_costs`: when the object is present, all seven keys are
required — `stamp_duty_bps`, `trading_fee_bps`, `sfc_levy_bps`, `frc_levy_bps`,
`other_fee_bps` (each ≥ 0, in basis points: `10.0` is 0.1%), plus
`fixed_hkd_per_trade` and `min_trade_notional_hkd` (each ≥ 0). When it is
absent, zero costs are assumed and that assumption is recorded in the
response. The fee values in `valid_minimal/` are synthetic placeholders
illustrating the Hong Kong statutory components, not defaults; enter your own
schedule.

### Checking files before a run

`--check-only` validates and normalizes the four files and prints a preflight
report instead of a proposal, so a real file can be tested before committing
to a run:

```bash
uv run rebalance --check-only \
  path/to/portfolio_state.json \
  path/to/market_data.json \
  path/to/user_objective.json \
  path/to/calculation_config.json
```

The report follows `check_report.schema.json`: `mode` is `"check_only"`,
`proposed_trades` is always `[]`, and `status` is `OK` only when validation and
normalization (including any derivation) succeeded. `OK` here does not mean
the constraints are feasible or that a plan exists — preflight never parses
the objective or calls the solver, so `INFEASIBLE` and `OPTIMIZATION_FAILED`
are never preflight statuses. Failure statuses are `INPUT_ERROR`,
`DATA_INSUFFICIENT`, `NUMERICAL_ERROR`, and `OUTPUT_VALIDATION_FAILED`, each
with at least one diagnostic in `errors` carrying `code`, `message`, and
`field_path`. `warnings` report conditions such as a `REPORTED_WEIGHT_MISMATCH`
or stale data; `assumptions` include any zero-cost and derivation notes. Exit
code `0` means a schema-valid report was printed; exit code `2` means the fixed
fallback report was used instead (argparse also exits `2` for a malformed
command line, printing usage rather than JSON).

Fix the `field_path` entries and rerun until the report is `OK`. `OK` is
necessary but not sufficient for a proposal: preflight does not parse
`user_objective.text` and does not check which risk data the objective needs,
so a later full run can still return `INPUT_ERROR` (for example, objective
text outside the grammar), `DATA_INSUFFICIENT` (for example, a volatility the
objective requires; preflight only reports `MISSING_VOLATILITY` as a warning),
`INFEASIBLE`, or an optimization failure. Drop `--check-only` for the
rebalancing response.

### Common rejections

| What happened | Report / response |
|---|---|
| A required asset field (`board_lot_size`), `schema_version`, or `base_currency` is missing or malformed | `INPUT_ERROR` |
| Matrix or a beta omitted with no `return_series` | `INPUT_ERROR` / `REQUIRED_FIELD_MISSING` at `return_series` |
| Return series too short, missing a universe ticker, or a zero-variance leg blocks a derived value | `DATA_INSUFFICIENT` / `MISSING_RETURN_SERIES` |
| Supplied matrix not square, not symmetric, or lacking a unit diagonal | `NUMERICAL_ERROR` / `INVALID_CORRELATION_MATRIX` |
| Supplied matrix not positive semidefinite within `matrix_psd` | `NUMERICAL_ERROR` / `MATRIX_NOT_PSD` |
| Matrix tickers do not name exactly the universe | `DATA_INSUFFICIENT` / `CORRELATION_UNIVERSE_MISMATCH` |
| A derived beta falls outside the contract range [-10, 10] | `DATA_INSUFFICIENT` / `MISSING_RETURN_SERIES` |
| Objective needs volatility or expected return that no asset supplies | `DATA_INSUFFICIENT` / `MISSING_VOLATILITY` or `MISSING_EXPECTED_RETURN` |
| Position ticker absent from market data, or duplicate ticker | `INPUT_ERROR` / `UNKNOWN_TICKER` or `DUPLICATE_TICKER` |
| Objective text outside the closed grammar, wrong unit marker, or text/structured disagreement | `INPUT_ERROR` |
| `portfolio_state.as_of` and `market_data.as_of` differ by more than the configured skew | `INPUT_ERROR` |
| Unknown extra key anywhere | `INPUT_ERROR` / `UNEXPECTED_FIELD` |
| File unreadable or over 8 MiB, or invalid JSON | `INPUT_ERROR` / `FILE_READ_ERROR`, `INPUT_TOO_LARGE`, or `INVALID_JSON` |
| `reported_weight` disagrees with the recomputed weight | not an error: warning `REPORTED_WEIGHT_MISMATCH` |

## Hong Kong market conventions

- All monetary values are in Hong Kong dollars (HKD); the base currency is `HKD`.
- `market_data.assets[].board_lot_size` is required per asset. BUY quantities must be integer multiples of the board lot size; SELL may liquidate an odd-lot remainder (the holding modulo the board lot size) while whole-lot portions sell in board lots. `board_lot_size` is a required field per asset, so an absent value fails schema validation with `INPUT_ERROR` and is never defaulted to 1.
- Hong Kong does not tax capital gains on share disposals. The response carries `realized_gain_loss_summary` (informational) rather than a tax estimate; no `estimated_tax_*` field is produced and no tax amount is reported as zero.
- Transaction costs are caller-supplied and must not be defaulted. The synthetic fee values below are illustrative placeholders, not production rates.

### Statutory fee rates (verified 2026-11-28)

| Fee | Rate | Both sides | Rounding | Effective | Source |
|---|---|---|---|---|---|
| Stamp duty | 10 bps (0.1%) | yes | round up to nearest HK$1 | 2023-11-17 | https://www.gov.hk/en/residents/taxes/stamp/stamp_duty_rates.htm |
| Trading fee | 0.565 bps (0.00565%) | yes | nearest cent (HK$0.01) | 2023-01-01 | https://www.hkex.com.hk/services/rules-and-forms-and-fees/fees/securities-(hong-kong)/trading/transaction |
| SFC transaction levy | 0.27 bps (0.0027%) | yes | nearest cent (HK$0.01) | 2014-11-01 | https://www.hkex.com.hk/services/rules-and-forms-and-fees/fees/securities-(hong-kong)/trading/transaction |
| AFRC (formerly FRC) transaction levy | 0.015 bps (0.00015%) | yes | nearest cent (HK$0.01) | 2022-01-01 | https://www.hkex.com.hk/services/rules-and-forms-and-fees/fees/securities-(hong-kong)/trading/transaction |

Corroborating official sources: IRD https://www.ird.gov.hk/eng/faq/sdu.htm; AFRC levy ordinance Cap. 588 Schedule 7 https://www.hklii.org/en/legis/ord/588/sch7.

Notes:

- Schema-validation outcomes and final-status outcomes are both enforced by the repository's development test suite, which is excluded from the published artifacts. The fixtures keep stable expectations: `valid_minimal` returns `OK`, `invalid_input` returns `INPUT_ERROR`, `infeasible_constraints` returns `INFEASIBLE`, and `insufficient_data` returns `DATA_INSUFFICIENT`.
- Do not replace these fixtures with real holdings, real market data, or personal information; use synthetic or explicitly authorized data only.

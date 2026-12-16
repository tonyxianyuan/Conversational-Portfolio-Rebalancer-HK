# Synthetic Examples

All fixtures are synthetic and contain no real client or market data. Each directory contains the four input documents defined by the versioned schemas under `schemas/`: `portfolio_state.json`, `market_data.json`, `user_objective.json`, and `calculation_config.json`.

| Directory | Purpose | Expected schema-validation outcome | Expected final status |
|---|---|---|---|
| `valid_minimal/` | Smallest complete, internally consistent input set with benchmark, cost lots, factors, liquidity, and a simple return series | All four inputs pass | `OK` with fully populated metrics, gain/loss summary, and compliance evidence |
| `invalid_input/` | `portfolio_state.json` has a negative share count for AAA and a `base_currency` other than HKD | Portfolio schema validation fails | `INPUT_ERROR` before any financial processing |
| `infeasible_constraints/` | Individually valid hard constraints `MIN_POSITION_WEIGHT(AAA)=0.20` and `MAX_POSITION_WEIGHT(AAA)=0.10` contradict each other | All four inputs pass | `INFEASIBLE` with a minimum-relaxation proposal; no trades are proposed |
| `insufficient_data/` | `market_data.json` supplies only prices, betas, and the correlation matrix; no volatilities, expected returns, or return series, while the objective requires volatility | All four inputs pass | `DATA_INSUFFICIENT` because the covariance matrix cannot be constructed for the requested objective |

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

- Schema-validation outcomes and final-status outcomes are both enforced by the test suite (`tests/unit/`, `tests/integration/`). The fixtures keep stable expectations: `valid_minimal` returns `OK`, `invalid_input` returns `INPUT_ERROR`, `infeasible_constraints` returns `INFEASIBLE`, and `insufficient_data` returns `DATA_INSUFFICIENT`.
- Do not replace these fixtures with real holdings, real market data, or personal information; use synthetic or explicitly authorized data only.

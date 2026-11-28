# Synthetic Examples

All fixtures are synthetic and contain no real client or market data. Each directory contains the four input documents defined by the versioned schemas under `schemas/`: `portfolio_state.json`, `market_data.json`, `user_objective.json`, and `calculation_config.json`.

| Directory | Purpose | Expected schema-validation outcome | Expected final status (implemented in later phases) |
|---|---|---|---|
| `valid_minimal/` | Smallest complete, internally consistent input set with benchmark, tax lots, factors, liquidity, and a simple return series | All four inputs pass | `OK` with fully populated metrics, tax estimate, and compliance evidence |
| `invalid_input/` | `portfolio_state.json` has a negative share count for AAA and a missing `sector` for BBB | Portfolio schema validation fails | `INPUT_ERROR` before any financial processing |
| `infeasible_constraints/` | Individually valid hard constraints `MIN_POSITION_WEIGHT(AAA)=0.20` and `MAX_POSITION_WEIGHT(AAA)=0.10` contradict each other | All four inputs pass | `INFEASIBLE` with a minimum-relaxation proposal; no trades are proposed |
| `insufficient_data/` | `market_data.json` supplies only prices, betas, and the correlation matrix; no volatilities, expected returns, or return series, while the objective requires volatility | All four inputs pass | `DATA_INSUFFICIENT` because the covariance matrix cannot be constructed for the requested objective |

Notes:

- Schema-validation outcomes are enforced by Phase 0 tests. Final-status outcomes are forward references for Phases 1-5 and are documented here so fixtures keep stable expectations as modules are implemented.
- Do not replace these fixtures with real holdings, real market data, or personal information; use synthetic or explicitly authorized data only.

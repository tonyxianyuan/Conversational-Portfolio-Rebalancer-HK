# Conversational Portfolio Rebalancer

A local, JSON-based decision-support tool for rebalancing a long-only Hong Kong
equity portfolio expressed in HKD. It reads four static JSON files, validates
them against versioned JSON Schemas, and prints one schema-valid JSON response:
either a whole-board-lot rebalancing proposal with pre/post risk analysis, or a
precise status explaining why no proposal was produced.

**Decision support only. Not investment, legal, or tax advice. No order is
sent, no broker is contacted, and a human must review any proposal before
acting on it.** The tool does not promise performance and does not manage
money.

## Scope

- Inputs: `portfolio_state.json`, `market_data.json`, `user_objective.json`,
  and `calculation_config.json` (see `schemas/`).
- Output: one response conforming to `rebalancing_response.schema.json`, with
  status `OK`, `INFEASIBLE`, or a failure status (`INPUT_ERROR`,
  `DATA_INSUFFICIENT`, `OPTIMIZATION_FAILED`, `NUMERICAL_ERROR`,
  `OUTPUT_VALIDATION_FAILED`).
- Preflight: `rebalance --check-only` validates and normalizes the same four
  files and prints a report conforming to `check_report.schema.json` instead
  of a proposal (see `examples/README.md`).
- Hong Kong long-only equities in HKD: whole board lots for buys and
  whole-lot portions of sells (an odd-lot remainder may be sold), caller
  supplied transaction costs, hard constraints only, no capital-gains tax
  modelling, no short selling, leverage, derivatives, or multi-currency
  portfolios.
- Out of scope: user interfaces, databases, cloud services, broker
  connectivity, automatic execution, market-data fetching, and any
  free-form conversational LLM integration inside this package.

## Install and run

Requires Python 3.12–3.14 and `uv`.

```bash
uv sync --locked
uv run rebalance \
  examples/valid_minimal/portfolio_state.json \
  examples/valid_minimal/market_data.json \
  examples/valid_minimal/user_objective.json \
  examples/valid_minimal/calculation_config.json
```

The response is written to standard output; structured log records are written
to standard error. Exit code `0` means a contract-valid response was printed
(whatever its status). Exit code `2` means no contract-valid response was
written: the CLI used the fixed degraded fallback after an unexpected exception
escaped, or after even the failure response failed schema validation; argparse
also exits `2` for a malformed command line, printing usage instead of JSON.

To validate and normalize the four files and see their diagnostics without
asking for a proposal, add `--check-only`:

```bash
uv run rebalance --check-only \
  examples/valid_minimal/portfolio_state.json \
  examples/valid_minimal/market_data.json \
  examples/valid_minimal/user_objective.json \
  examples/valid_minimal/calculation_config.json
```

The preflight report uses `check_report.schema.json`: `mode` is `"check_only"`,
`proposed_trades` is always empty, and `status` is `OK`, `INPUT_ERROR`,
`DATA_INSUFFICIENT`, `NUMERICAL_ERROR`, or `OUTPUT_VALIDATION_FAILED`. `OK`
means boundary validation and normalization succeeded (including any derived
risk input); preflight never parses the objective or calls the solver, so it
does not report `INFEASIBLE` or `OPTIMIZATION_FAILED` and does not promise a
feasible proposal exists (a full run can still return `INPUT_ERROR` for
unparseable objective text or `DATA_INSUFFICIENT` for risk data the objective
needs). Exit codes are the same, including the fixed fallback report with exit
code `2` when even the report fails its schema; argparse exits `2` with usage
text for a malformed command line.

Build and install the wheel if you need the CLI outside the source tree:

```bash
uv build
uv pip install dist/portfolio_rebalancer-0.1.0-py3-none-any.whl
rebalance <four JSON paths>
```

## Examples

`examples/README.md` documents four synthetic fixture sets and their expected
outcomes, and includes a conformance guide for preparing the four files from a
real market-data export (including split-adjusted prices and the risk-input
options):

| Fixture | Outcome |
|---|---|
| `valid_minimal` | `OK` with a rechecked whole-lot proposal |
| `invalid_input` | `INPUT_ERROR` before any financial processing |
| `infeasible_constraints` | `INFEASIBLE` with a minimum-relaxation proposal, no trades |
| `insufficient_data` | `DATA_INSUFFICIENT` with the missing datum named in `errors` |

## Known limitations

- **Taxes and basis:** Hong Kong does not tax capital gains, so
  `realized_gain_loss_summary` is informational and no tax estimate is modelled
  or reported as zero. Its proceeds are gross trade notional; fees are reported
  per trade and are not netted into the summary (the summary's own assumptions
  state this).
- **Costs:** transaction costs are caller-supplied and never defaulted; when no
  cost configuration is supplied, a zero-cost assumption is recorded in
  `assumptions`.
- **Derived risk inputs:** `correlation_matrix_90d` and per-asset `beta` may be
  omitted when `return_series` covers the universe; normalization derives the
  omitted value from complete rows of simple daily returns (sample Pearson
  correlations; beta against the equal-weighted universe return) and records
  the derivation in `assumptions`. A supplied value always wins. Two complete
  rows is a derivability floor, not a statistical guarantee; see
  `examples/README.md` for preparing a real-data file.
- **Return-series sample size:** Sortino ratio and max drawdown are only as
  informative as the supplied return series. The shipped fixture has four
  daily rows, so its ratios are arithmetically correct but statistically
  illustrative, not evidence of performance.
- **Liquidity:** the 10% trade-to-20-day-average-volume cutoff is a disclosed
  fixed policy constant, not a configuration field. Recommendations are
  `LIMIT` orders with no limit price, because no pricing policy is defined.
- **Feasibility search:** the minimum-relaxation search considers single
  constraint changes and pairs, not larger combinations. When no single change
  or pair clears every violation, the proposal says so and proposes no value.
  A solver-proven conflict the analytic checks cannot locate names every numeric
  limit as a candidate and likewise proposes no value.
- **Illustrative examples:** the synthetic fixtures are documentation aids.
  A hand-written illustrative response exists only in the repository's
  development tests and is not shipped in the wheel or source distribution;
  live outcomes are pinned from actual responses by the test suite.

## Development

```bash
uv run ruff check src tests scripts
uv run mypy src tests
uv run pytest
uv run python scripts/check_reproducibility.py   # fresh locked environment
```

Tests under `tests/` are development scaffolding and are excluded from the
published wheel and source distribution; git history retains them. The
behavioural contract lives in `Agent.md`, architecture in `Architecture.md`,
and implementation rules in `Engineering-Standards.md`.

## License

MIT — see `LICENSE`. Runtime dependencies include Apache-2.0 licensed
packages (for example cvxpy, osqp, clarabel). They are installed as separate
third-party distributions, and the wheel and source distribution published
from this repository bundle no binary or source from them, so no Apache-2.0
NOTICE is redistributed in the current artifacts. If a future artifact ever
bundles, vendors, or ships a binary built from those projects, that artifact
must reproduce their Apache-2.0 NOTICE and attribution, and this condition
must be re-checked before such a release.

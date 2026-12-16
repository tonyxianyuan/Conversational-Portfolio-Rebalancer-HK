# Conversational Portfolio Rebalancer

**Say what you want in plain English; get back a mathematically verified, whole-board-lot rebalancing plan for a Hong Kong equity portfolio — with every number computed, checked, and schema-validated in code.**

[![Python 3.12–3.14](https://img.shields.io/badge/Python-3.12%E2%80%933.14-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![uv](https://img.shields.io/badge/deps-uv.lock-DE5FE9?style=flat-square&logo=uv&logoColor=white)](https://docs.astral.sh/uv/)
[![Pydantic v2](https://img.shields.io/badge/Pydantic-v2-E92063?style=flat-square&logo=pydantic&logoColor=white)](https://docs.pydantic.dev/)
[![CVXPY](https://img.shields.io/badge/CVXPY-convex%20optimization-2E7D32?style=flat-square)](https://www.cvxpy.org/)
[![JSON Schema 2020-12](https://img.shields.io/badge/JSON%20Schema-2020--12-475569?style=flat-square)](https://json-schema.org/draft/2020-12)
![Market](https://img.shields.io/badge/market-HK%20equities%20%C2%B7%20HKD-B91C1C?style=flat-square)
![Tests](https://img.shields.io/badge/tests-793-2E7D32?style=flat-square)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](LICENSE)

> **Decision support only.** No order is sent, no broker is contacted, no performance is promised, and a human must review every proposal before acting on it.

---

## Overview & Motivation

A portfolio drifts. Winners grow past their target weights, sector concentration creeps up, and a book that started balanced ends up taking risk nobody chose. Manual rebalancing is harder than it looks: Hong Kong listings trade in board lots of different sizes, stamp duty and three statutory levies apply on both sides of a trade, and constraints interact — capping Technology at 45% can collide with a 50% single-name cap once whole lots and fees are accounted for.

Most "AI portfolio" demos stop at a fluent paragraph. This project does the opposite: it treats the natural-language objective as **untrusted input to a deterministic financial engine**.

- **Language in.** A user writes an objective such as *"Maximize the Sharpe ratio while keeping Technology at or below 45% of the portfolio and AAA at or below 50%."* A deterministic, closed-grammar parser turns it into canonical typed constraints; anything outside the grammar is refused with `INPUT_ERROR` rather than guessed.
- **Math in code.** Feasibility is proven analytically first. A convex optimiser finds continuous targets, a mixed-integer program rounds them into legal whole-lot trades net of fees, and every stated constraint is re-derived from the final rounded shares — never from the continuous weights.
- **Evidence out.** One JSON document, validated against JSON Schema 2020-12, carries pre/post risk metrics, sector and factor tilts, FIFO lot-level gain/loss, liquidity flags, compliance buffers, and an `INFEASIBLE` path that proposes the smallest constraint relaxation instead of forcing a trade.

There is no LLM call anywhere in the runtime path. The "conversational" layer is an auditable grammar, and the AI-engineering discipline lives in the contracts that govern the build: a behavioural contract (`Agent.md`), a module-boundary document (`Architecture.md`), and implementation standards (`Engineering-Standards.md`).

---

## Demo & Sample Output

<!-- Maintainer: drop a terminal recording or screenshot at assets/demo.gif and uncomment the line below.
![Demo](./assets/demo.gif)
-->

### Run the bundled fixture

```bash
uv run rebalance \
  examples/valid_minimal/portfolio_state.json \
  examples/valid_minimal/market_data.json \
  examples/valid_minimal/user_objective.json \
  examples/valid_minimal/calculation_config.json
```

### Input — natural-language objective (`examples/valid_minimal/user_objective.json`)

```json
{
  "text": "Maximize the Sharpe ratio while keeping Technology at or below 45% of the portfolio and AAA at or below 50%.",
  "objective_type": "MAXIMIZE_SHARPE",
  "structured_constraints": [
    {"id": "C1", "type": "MAX_SECTOR_WEIGHT", "target": "Technology", "value": 0.45, "unit": "DECIMAL", "hard": true, "source_text": "keeping Technology at or below 45% of the portfolio"},
    {"id": "C2", "type": "MAX_POSITION_WEIGHT", "target": "AAA", "value": 0.50, "unit": "DECIMAL", "hard": true, "source_text": "AAA at or below 50%"}
  ]
}
```

### Output — abridged from `tests/golden/ok_valid_minimal.json`

The response is printed to `stdout`; structured logs go to `stderr`. Every key below matches the shipped golden file (synthetic fixture data, real engine output). Each metric object in the full response also carries `unit` and a `method` string naming its formula and data basis.

```json
{
  "status": "OK",
  "data_timestamp": "2026-11-27T21:00:00Z",
  "proposed_trades": [
    {
      "ticker": "CCC", "action": "SELL", "share_count": 1000,
      "notional_hkd": 80000.0, "percent_of_portfolio_delta": -0.390244,
      "rationale": "SELL 1000 CCC shares for 80000.0 HKD, 39.02% of pre-trade portfolio value, as part of the lowest-deviation plan that fits the legal lot sizes and satisfies every stated limit."
    },
    {
      "ticker": "AAA", "action": "BUY", "share_count": 500,
      "notional_hkd": 75000.0, "percent_of_portfolio_delta": 0.365854,
      "rationale": "BUY 500 AAA shares for 75000.0 HKD, 36.59% of pre-trade portfolio value, as part of the lowest-deviation plan that fits the legal lot sizes and satisfies every stated limit."
    }
  ],
  "pre_post_metrics": {
    "expected_return":            {"pre": 0.055366, "post": 0.068837, "delta":  0.013471},
    "volatility":                 {"pre": 0.121592, "post": 0.138640, "delta":  0.017048},
    "sharpe_ratio":               {"pre": 0.208615, "post": 0.280128, "delta":  0.071513},
    "sortino_ratio":              {"pre": 9.987313, "post": 5.456271, "delta": -4.531042},
    "max_drawdown_estimate":      {"pre": 0.000634, "post": 0.001172, "delta":  0.000538},
    "tracking_error_vs_benchmark":{"pre": 0.068075, "post": 0.045309, "delta": -0.022767},
    "beta":                       {"pre": 0.860976, "post": 0.873888, "delta":  0.012912},
    "concentration_risk":         {"pre": 0.951220, "post": 0.927590, "delta": -0.023629}
  },
  "constraint_compliance_check": {
    "all_satisfied": true,
    "rechecked_after_rounding": true,
    "checks": [
      {
        "constraint_id": "C1",
        "description": "Technology sector at or below 0.45.",
        "result": "PASS",
        "post_trade_value": 0.439385,
        "limit": 0.45,
        "buffer": 0.010615,
        "unit": "DECIMAL",
        "evidence": "Sector weight is the sum of its members' post-trade weights (AAA).",
        "rechecked_after_rounding": true
      }
    ]
  },
  "execution_notes": {
    "order_sequence": ["SELL CCC", "BUY AAA"],
    "human_review_required": true,
    "execution_disclaimer": "These are recommendations for human review: no order was sent, no broker was contacted, and nothing in this response executes a trade."
  },
  "one_paragraph_rationale": "The stated objective is MAXIMIZE_SHARPE. The rounded plan is to SELL 1000 CCC; BUY 500 AAA. Each side is sized in whole board lots, with a SELL also able to clear the odd lot the position already carries, so every instruction fits the position as closely as a legal lot allows, and the book stays inside all 2 stated limit(s) after rounding, which the compliance check re-derives from the rounded shares rather than from the continuous target. After rounding, derived annual volatility rises from 12.16% to 13.86% and the largest sector move is Financials from 39.02% to 0.00% of value. These are decision support only: no order was sent and a human must review the list before acting on it. Hong Kong does not tax capital gains, so no tax amount is modelled, and no performance is promised.",
  "errors": null
}
```

### When the constraints cannot hold together

From `tests/golden/infeasible_constraints.json` (`MIN_POSITION_WEIGHT(AAA) = 20%` and `MAX_POSITION_WEIGHT(AAA) = 10%`):

```json
{
  "status": "INFEASIBLE",
  "proposed_trades": [],
  "constraint_relaxation_proposal": {
    "infeasible_constraint_ids": ["C1", "C2"],
    "explanation": "C1, C2 cannot hold together: AAA: minimum weight 0.2 exceeds the maximum weight 0.1",
    "relaxations": [
      {
        "constraint_id": "C1",
        "original_limit": 0.2,
        "proposed_limit": 0.1,
        "unit": "DECIMAL",
        "rationale": "Lowering C1 is the smallest change relative to its own limit that clears every violation.",
        "expected_impact": "C1 may then move from 0.2 to 0.1."
      }
    ],
    "minimum_relaxation_basis": "Single-constraint search: 2 tried, 2 cleared every violation; C1 needed the smallest change relative to its own limit (0.5000).",
    "requires_user_approval": true
  }
}
```

No trade list is ever produced for an infeasible request; the user approves a relaxation and resubmits.

### Bundled fixtures

| Fixture | What it tests | Status |
|---|---|---|
| `examples/valid_minimal/` | Complete, internally consistent inputs | `OK` |
| `examples/invalid_input/` | Negative shares, wrong currency, out-of-range beta, soft constraint (+4 variants) | `INPUT_ERROR` |
| `examples/infeasible_constraints/` | Valid but mutually contradictory hard limits | `INFEASIBLE` + relaxation proposal |
| `examples/insufficient_data/` | Correlation supplied, volatility absent, volatility objective requested | `DATA_INSUFFICIENT` |

`examples/README.md` is a conformance guide for preparing the four files from a real vendor export (split adjustment, board lots, sectors, risk-input options, HK statutory fee table).

---

## Key Features

### 1. Natural-language constraint engine

| Capability | Detail |
|---|---|
| Closed-grammar parser | Deterministic clause segmentation and pattern matching (`constraints.py`); grammar is English-only and case-insensitive. Unknown, vague, or out-of-grammar text returns `INPUT_ERROR` with a stable code. |
| 19 constraint types | Position/sector/cash weights, sector active weight, expected return, volatility, beta, tracking error, turnover, trade count, top-5 concentration, six factor exposures, max realized gain in HKD, ticker exclusion. |
| 5 objectives | `MINIMIZE_VOLATILITY`, `MAXIMIZE_SHARPE`, `MINIMIZE_TRACKING_ERROR`, `TARGET_RETURN`, `MINIMIZE_TURNOVER`. |
| Two-channel agreement | Objective and constraints may be given as free text, structured JSON, or both; the two channels must agree exactly or the request is refused (`CONSTRAINT_TEXT_MISMATCH`). |
| Unit discipline | Percentages, bare decimals, `HKD` amounts, and trade counts each require their own marker (`45%`, `0.8`, `HKD 500,000`, `10 trades`). Missing or wrong markers are rejected. |
| Unit tests on the grammar | Parsing, rejection, extraction, and agreement suites live in `tests/unit/test_constraints_*.py` and `test_text_channel.py`. |

### 2. Risk analytics & pre/post comparison

| Area | Implemented |
|---|---|
| Pre/post metrics | `expected_return`, `volatility`, `sharpe_ratio`, `sortino_ratio`, `max_drawdown_estimate`, `tracking_error_vs_benchmark`, `beta`, `concentration_risk` — each with `pre`, `post`, `delta`, `unit`, and a `method` string. Post values come from the rounded book, never the continuous target. |
| Sector exposures | Per-sector `pre`, `post`, `benchmark`, benchmark deltas, and `post - pre`, across the union of portfolio and benchmark sectors. |
| Factor tilts | All six factors (`growth`, `value`, `momentum`, `quality`, `low_volatility`, `size`) with pre/post values and explicit coverage; partial coverage never publishes a value as complete. |
| Risk inputs | Supplied 90-day correlation matrix and betas, or derived from complete rows of a supplied simple daily return series. Supplied values always win; matrices are checked for shape, symmetry, unit diagonal, and positive semidefiniteness. |
| Missing data is visible | Unavailable metrics are `null` with a warning and an explanatory `method` — never zero. |

### 3. Optimisation & whole-lot execution

| Stage | Implementation |
|---|---|
| Continuous problem | CVXPY convex model with an explicit cash leg (zero return, zero variance); PyPortfolioOpt `EfficientFrontier` sits behind a narrow adapter for supported objectives. Solvers: `CLARABEL`, `SCS`, `OSQP`, `HIGHS`, `SCIPY` (caller-selected). |
| Discrete allocation | Mixed-integer program via `scipy.optimize.milp` (HiGHS): minimises dollar deviation from the continuous target subject to board-lot multiples, odd-lot sell rules, fees, cash, top-5 cap, and trade count. Zero declared optimality gap for repeatable output. |
| Fees & cash | Fees are computed in `Decimal` on both sides (stamp duty rounded up to HK$1; levies to HK$0.01); cash budget is solved as a fixed point so the portfolio never spends cash it does not have after fees. |
| Rounding safety | Post-trade state is rebuilt from final share counts and checked from scratch; a failure triggers one bounded repair solve, then `INFEASIBLE`. Compliance is never waived to keep a trade list. |
| Money precision | `Decimal` for money, lots, and share increments (`money.py`); controlled conversion to floating point only for numerical arrays. |

### 4. Hong Kong market, tax & execution awareness

| Concern | Behaviour |
|---|---|
| Board lots | Required per asset (`board_lot_size`), never defaulted. BUYs are whole-lot multiples; SELLs may liquidate an existing odd-lot remainder in full. |
| Capital gains | Hong Kong does not tax capital gains on share disposals, so no tax amount is modelled or reported as zero. |
| Lot-level realized P&L | FIFO relief by acquisition date then lot id; reports proceeds, cost basis, realized gain/loss, and holding period per lot (`CALCULATED`, `PARTIAL`, or `NOT_AVAILABLE`). Informational only. |
| Statutory costs | Caller supplies `stamp_duty_bps`, `trading_fee_bps`, `sfc_levy_bps`, `frc_levy_bps`, `other_fee_bps`, `fixed_hkd_per_trade`, and `min_trade_notional_hkd`. No defaults; omitted costs are recorded as an explicit zero-cost assumption. |
| Execution notes | SELL-before-BUY funding sequence, liquidity flags (`NORMAL`, `THIN`, `UNKNOWN`) against the 20-day average daily volume at a disclosed 10% cutoff, `LIMIT` recommendations when no pricing policy exists, and `human_review_required: true`. |

### 5. Guardrails & infeasibility handling

- **Analytic feasibility before optimisation.** Contradictory floors/caps and budget conflicts are proven without calling a solver, returning `INFEASIBLE` with evidence.
- **Compliance buffer per constraint.** Each check carries `result`, `post_trade_value`, `limit`, `buffer`, and `evidence`; `OK` requires every hard constraint to be `PASS`.
- **Minimum-relaxation proposals.** For `INFEASIBLE` requests, a deterministic search over single-constraint changes and pairs proposes the smallest normalized relaxation, with `requires_user_approval: true`. Non-numeric constraints such as `EXCLUDE_TICKER` are never relaxed automatically.
- **Fail-closed status contract.** A prioritised status mapping (`INPUT_ERROR` → `INFEASIBLE` → `DATA_INSUFFICIENT` → `OPTIMIZATION_FAILED` → `NUMERICAL_ERROR`) ensures no failure path can emit an apparently approved trade list.
- **Schema-enforced responses.** Output is validated against `rebalancing_response.schema.json` before printing; a contract violation degrades to a fixed, schema-valid `OUTPUT_VALIDATION_FAILED` document.
- **Preflight mode.** `--check-only` validates and normalises the four files and prints a `check_report` without parsing the objective or calling a solver.
- **Privacy by construction.** Logs are single-line JSON on `stderr` with counts, codes, and field paths only — never tickers, holdings, objective text, or diagnostic messages.

---

## System Architecture & Data Flow

Source: [`diagram.md`](diagram.md) (generated with gitdiagram). Each node is a real module in `src/portfolio_rebalancer/`.

```mermaid
flowchart TD

subgraph group_boundary["Input and contracts"]
  node_api["Request API<br/>[api.py]"]
  node_validation["Input validation<br/>[validation.py]"]
  node_models["Typed inputs<br/>[models.py]"]
  node_normalization["Portfolio normalization<br/>[normalization.py]"]
  node_numerical["Risk numerics<br/>[numerical.py]"]
end

subgraph group_decision["Decision and allocation"]
  node_pipeline["Request pipeline<br/>[pipeline.py]"]
  node_objective["Objective parsing<br/>[constraints.py]"]
  node_rules["Constraint rules"]
  node_feasibility["Feasibility checks<br/>[feasibility.py]"]
  node_optimization["Continuous optimizer<br/>[optimization.py]"]
  node_discrete["Whole-lot allocation<br/>[discrete.py]"]
  node_relaxation["Constraint relaxation<br/>[relaxation.py]"]
end

subgraph group_assessment["Portfolio assessment"]
  node_verification["Trade verification<br/>[verification.py]"]
  node_metrics["Risk metrics<br/>[metrics.py]"]
  node_gains["Realized gains<br/>[gains.py]"]
  node_execution["Trade instructions<br/>[execution.py]"]
  node_money["Money primitives<br/>[money.py]"]
end

subgraph group_output["Response"]
  node_codes["Diagnostic codes<br/>[codes.py]"]
  node_serialization["Response serialization<br/>[serialization.py]"]
end

node_caller(("JSON caller"))

node_caller -->|"submits JSON"| node_api
node_api -->|"runs request"| node_pipeline
node_api -->|"serializes response"| node_serialization
node_pipeline -->|"validates inputs"| node_validation
node_pipeline -->|"parses objective"| node_objective
node_pipeline -->|"normalizes portfolio"| node_normalization
node_pipeline -->|"checks feasibility"| node_feasibility
node_pipeline -->|"optimizes weights"| node_optimization
node_pipeline -->|"rounds trades"| node_discrete
node_pipeline -->|"rechecks trades"| node_verification
node_pipeline -->|"computes metrics"| node_metrics
node_pipeline -->|"computes gains"| node_gains
node_pipeline -->|"plans execution"| node_execution
node_pipeline -->|"assembles response"| node_serialization
node_normalization -->|"derives risk inputs"| node_numerical
node_validation -->|"creates typed inputs"| node_models
node_objective -->|"applies constraint rules"| node_rules
node_pipeline -->|"searches relaxations"| node_relaxation
node_serialization -->|"encodes diagnostics"| node_codes
node_metrics -.-> node_numerical
node_caller -.->|"requests preflight"| node_api

classDef toneNeutral fill:#f8fafc,stroke:#334155,stroke-width:1.5px,color:#0f172a
classDef toneBlue fill:#dbeafe,stroke:#2563eb,stroke-width:1.5px,color:#172554
classDef toneAmber fill:#fef3c7,stroke:#d97706,stroke-width:1.5px,color:#78350f
classDef toneMint fill:#dcfce7,stroke:#16a34a,stroke-width:1.5px,color:#14532d
classDef toneRose fill:#ffe4e6,stroke:#e11d48,stroke-width:1.5px,color:#881337
classDef toneIndigo fill:#e0e7ff,stroke:#4f46e5,stroke-width:1.5px,color:#312e81
class node_api,node_validation,node_models,node_normalization,node_numerical toneBlue
class node_pipeline,node_objective,node_rules,node_feasibility,node_optimization,node_discrete,node_relaxation toneAmber
class node_verification,node_metrics,node_gains,node_execution,node_money toneMint
class node_codes,node_serialization toneRose
class node_caller toneIndigo
```

### Request lifecycle (`pipeline.py`)

1. **Boundary validation** — `api.py` reads four JSON files (8 MiB cap each, non-finite numbers rejected); `validation.py` checks each against its schema and Pydantic model.
2. **Objective parsing & agreement** — `constraints.py` parses `user_objective.text`; structured constraints and text must resolve to the same canonical objective and limits.
3. **Normalization** — `normalization.py` fixes the ticker universe, recomputes weights from holdings and cash, checks data freshness; `numerical.py` derives omitted correlation/beta values and validates the covariance model.
4. **Feasibility** — `feasibility.py` proves contradictions analytically; `relaxation.py` builds the proposed relaxation when infeasible.
5. **Optimisation** — `optimization.py` solves the valid convex problem for continuous target weights, including an explicit cash leg.
6. **Whole-lot allocation** — `discrete.py` solves the integer program with fees, lots, cash constraints, top-5 cap, and trade count.
7. **Verification & repair** — `verification.py` rebuilds the book from rounded shares and re-evaluates every constraint; at most one tightening repair is attempted.
8. **Analysis** — `metrics.py`, `gains.py`, and `execution.py` compute pre/post analytics, lot-level gains, and order instructions from the verified rounded book.
9. **Serialization** — `serialization.py` assembles the envelope, validates it against the response schema, and `api.py` writes JSON to stdout plus one log record per stage to stderr.

### Status vocabulary

| Status | Meaning |
|---|---|
| `OK` | A complete proposal was produced and every hard constraint passed after rounding |
| `INPUT_ERROR` | Malformed, ambiguous, unsupported, or self-contradictory input |
| `INFEASIBLE` | Hard constraints cannot all hold under the supplied data; carries a relaxation proposal |
| `DATA_INSUFFICIENT` | Required risk input or market datum is missing for the objective or a constraint |
| `OPTIMIZATION_FAILED` | Solver failure or non-convergence after valid input |
| `NUMERICAL_ERROR` | Non-finite values or invalid risk matrices |
| `OUTPUT_VALIDATION_FAILED` | Assembled response failed the published contract |

Exit code `0` means a contract-valid document was printed (whatever its status); exit code `2` means only the fixed fallback could be printed or the command line was malformed.

### Design invariants

- **Deterministic finance, isolated language.** Only typed constraints enter the optimiser; rationale text is generated from calculated evidence and cannot alter it.
- **Rounded shares are authoritative.** Metrics, compliance, gains, and execution plans are all derived from final share counts and final cash.
- **Fail closed.** Ambiguity, infeasibility, or missing data produces an explicit status; no silent relaxation or guessed value.
- **Explicit assumptions.** Zero-cost defaults, derived risk inputs, and data freshness decisions are recorded in `assumptions`.
- **Stable contracts.** Six versioned JSON Schemas live inside the package; the root `schemas/` directory is a byte-identical review mirror checked by tests.

---

## Project Structure

```text
.
├── src/portfolio_rebalancer/
│   ├── api.py                  # CLI boundary: argument parsing, 8 MiB cap, stdout JSON, stderr logs, --check-only
│   ├── pipeline.py             # Stage orchestration, failure-to-status mapping, preflight entry point
│   ├── validation.py           # JSON Schema 2020-12 + Pydantic boundary validation
│   ├── models.py               # Typed boundary and internal models
│   ├── constraint_rules.py     # Single table of cross-field rules for structured constraints
│   ├── constraints.py          # Closed-grammar objective parser and canonical constraint forms
│   ├── normalization.py        # Ticker universe, weight recomputation, freshness and assumptions
│   ├── numerical.py            # Correlation/covariance checks and derivation from return series
│   ├── feasibility.py          # Analytic contradiction checks before any solver call
│   ├── relaxation.py           # Minimum-relaxation search for infeasible requests
│   ├── optimization.py         # Continuous convex optimisation (CVXPY / PyPortfolioOpt adapter)
│   ├── discrete.py             # Whole-board-lot allocation as a SciPy HiGHS mixed-integer program
│   ├── verification.py         # Post-trade recheck from rounded shares plus one bounded repair
│   ├── metrics.py              # Pre/post risk metrics, sector exposures, six-factor exposures
│   ├── gains.py                # FIFO lot-level realized gain/loss (informational, Hong Kong)
│   ├── execution.py            # Order sequencing, liquidity flags, order-type recommendations
│   ├── money.py                # Decimal money and weight primitives
│   ├── serialization.py        # Response assembly and output-schema validation
│   ├── codes.py                # Closed enum of diagnostic codes
│   ├── logging_config.py       # Value-free structured JSON logging on stderr
│   ├── py.typed                # PEP 561 marker (strict mypy)
│   └── schemas/                # Packaged JSON Schemas: 4 inputs, response, check report
├── schemas/                    # Review mirror generated by scripts/sync_schemas.py (byte-identical)
├── examples/
│   ├── valid_minimal/          # → OK
│   ├── invalid_input/          # → INPUT_ERROR (+ four invalid variants)
│   ├── infeasible_constraints/ # → INFEASIBLE with relaxation proposal
│   ├── insufficient_data/      # → DATA_INSUFFICIENT
│   └── README.md               # Conformance guide for real data exports and HK fee conventions
├── tests/
│   ├── unit/                   # Grammar, numerics, feasibility, optimisation, allocation, metrics, logging
│   ├── integration/            # End-to-end fixture outcomes
│   ├── regression/             # One named test per resolved defect
│   ├── packaging/              # Wheel and sdist contents
│   └── golden/                 # Pinned complete responses, one per outcome
├── scripts/
│   ├── sync_schemas.py         # Regenerates root schemas/ from the packaged bundle
│   └── check_reproducibility.py# Fresh venv, locked install, pip check, Ruff, mypy strict, pytest
├── Agent.md                    # Behavioural contract: inputs, grammar, response contract, limitations
├── Architecture.md             # Module responsibilities, data flow, design decisions
├── Engineering-Standards.md    # Coding, testing, logging, and security rules
├── diagram.md                  # Source for the architecture diagram above
├── pyproject.toml              # Pinned dependencies, tool configuration, console script
├── uv.lock                     # Locked dependency graph
├── LICENSE                     # MIT
└── README.md
```

---

## Getting Started

### Prerequisites

- **Python 3.12–3.14**
- **[uv](https://docs.astral.sh/uv/)** (dependency and environment manager)
- **No API keys, no `.env` file, and no network access are required.** The CLI reads only the four JSON files passed to it, and no environment variables are read anywhere in `src/`.

### Install

```bash
git clone https://github.com/tonyxianyuan/Conversational-Portfolio-Rebalancer-HK.git
cd Conversational-Portfolio-Rebalancer-HK
uv sync --locked
```

### Run a rebalancing request

```bash
uv run rebalance \
  examples/valid_minimal/portfolio_state.json \
  examples/valid_minimal/market_data.json \
  examples/valid_minimal/user_objective.json \
  examples/valid_minimal/calculation_config.json
```

The response JSON is written to `stdout`; structured log lines are written to `stderr`.

### Validate files without solving (`--check-only`)

```bash
uv run rebalance --check-only \
  examples/valid_minimal/portfolio_state.json \
  examples/valid_minimal/market_data.json \
  examples/valid_minimal/user_objective.json \
  examples/valid_minimal/calculation_config.json
```

This prints a `check_report` (`mode: "check_only"`, always `proposed_trades: []`): schema validation, normalization, and any risk-input derivation. It does not parse the objective or check feasibility.

### Run the other fixtures

```bash
# INFEASIBLE: contradictory hard constraints, returns a minimum-relaxation proposal
uv run rebalance \
  examples/infeasible_constraints/portfolio_state.json \
  examples/infeasible_constraints/market_data.json \
  examples/infeasible_constraints/user_objective.json \
  examples/infeasible_constraints/calculation_config.json

# DATA_INSUFFICIENT: volatility objective with no volatilities supplied
uv run rebalance \
  examples/insufficient_data/portfolio_state.json \
  examples/insufficient_data/market_data.json \
  examples/insufficient_data/user_objective.json \
  examples/insufficient_data/calculation_config.json
```

### Install as a wheel

```bash
uv build
uv pip install dist/portfolio_rebalancer-0.1.0-py3-none-any.whl
rebalance <portfolio_state.json> <market_data.json> <user_objective.json> <calculation_config.json>
```

### Development checks

```bash
uv run ruff check src tests scripts
uv run mypy src tests                                  # strict mode
uv run pytest                                          # unit, integration, regression, packaging, golden
uv run python scripts/check_reproducibility.py         # clean locked environment, full check suite
```

---

## Engineering Trade-offs & Future Roadmap

| Area | Today (implemented) | Trade-off accepted | Planned direction |
|---|---|---|---|
| Natural-language understanding | Deterministic closed grammar with 19 constraint types and 5 objectives; anything else is `INPUT_ERROR` | No paraphrase or synonym tolerance; phrasing must follow the grammar | A provider-agnostic LLM parser adapter that emits the same canonical constraint types, isolated behind the existing parsing boundary; deterministic validation and financial modules stay unchanged |
| Optimisation | CVXPY convex model plus a zero-gap MILP rounding stage; feasibility proved analytically first | Convex objectives only; non-convex preferences are expressed as hard limits | Additional solver-backed constraint forms and sensitivity output (e.g. cost of each binding limit); deterministic guarantees preserved |
| Portfolio & market data | Four static JSON documents, schema-versioned; split-adjusted prices, board lots, sectors, factors, and return series supplied by the caller | No live feeds, no Excel import; the caller prepares files per `examples/README.md` | Import adapters (market-data APIs, CSV/Excel exports) that produce the same four contracts, with the existing validators untouched |
| Tax & execution | FIFO lot relief, informational gain/loss (HK has no capital gains tax), caller-supplied statutory fee schedule, liquidity flags, `LIMIT` recommendations, SELL-before-BUY sequence | No tax modelling by design; no limit-price policy; no broker connectivity | Jurisdiction-specific tax modules where applicable; a configurable pricing policy for limit prices; brokerage execution behind an explicit human-approval gate |
| Research & validation | 793 tests across unit, integration, regression, packaging, and golden suites; locked, reproducible environment check | Fixtures are synthetic and illustrative, not performance evidence | Backtesting engine for walk-forward evaluation of rebalancing policies, with transaction-cost and lot-size realism |
| AI engineering process | Three versioned contract documents (`Agent.md`, `Architecture.md`, `Engineering-Standards.md`) govern behaviour, boundaries, and quality gates | More upfront documentation than a typical prototype | Keep contracts as the executable specification when the LLM-fronted interface is added |

### Disclosed limitations (visible in the response where relevant)

- **No tax modelling.** Hong Kong does not tax capital gains on share disposals; `realized_gain_loss_summary` is informational, proceeds are gross trade notional, and no `estimated_tax_*` field exists.
- **Caller-supplied costs.** No fee rate has a default; absent `transaction_costs` records a zero-cost assumption.
- **Derived risk inputs.** Omitted correlation matrices and betas are derived only from complete rows of `return_series` (minimum two rows is a derivability floor, not a statistical guarantee); a derived beta outside `[-10, 10]` is refused rather than clipped.
- **Short return series.** Sortino ratio and max drawdown are only as informative as the supplied series; the bundled fixture has four daily rows.
- **Fixed liquidity cutoff and no pricing policy.** The 10% trade-to-20-day-average-volume threshold is a disclosed policy constant, and every recommendation is `LIMIT` with a `null` limit price.
- **Bounded relaxation search.** Single-constraint changes and pairs are searched; when no single change or pair clears every violation, the proposal says so and proposes no value.
- **Preflight is not a plan.** `--check-only` success does not imply the objective parses or a feasible proposal exists.
- **US-style wash-sale rules are out of scope.** The engine targets Hong Kong long-only equities in HKD; short selling, leverage, derivatives, and multi-currency portfolios are not supported.

---

## Disclaimer

This project is for **educational and research purposes only**. It is a decision-support tool that produces reviewable proposals from data supplied by its caller. It does not constitute investment, legal, tax, or accounting advice, is not a registered investment adviser or licensed corporation, and does not manage money. It does not fetch live market data, contact any broker, or execute any order. No performance is promised or implied, and all outputs require review by a qualified professional before any action is taken.

---

## License & Documentation

Licensed under the [MIT License](LICENSE). Runtime dependencies include Apache-2.0 licensed packages (for example `cvxpy`, `osqp`, `clarabel`), installed as separate distributions; see `LICENSE` and the packaging notes in the repository history for attribution details.

- [`Agent.md`](Agent.md) — behavioural contract: schemas, grammar, status mapping, response fields
- [`Architecture.md`](Architecture.md) — module boundaries, numerical reliability, security considerations
- [`Engineering-Standards.md`](Engineering-Standards.md) — coding, testing, logging, and release rules
- [`examples/README.md`](examples/README.md) — fixture guide and real-data conformance notes
- [`diagram.md`](diagram.md) — architecture diagram source (Mermaid)

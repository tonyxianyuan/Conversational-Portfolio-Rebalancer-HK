<div align="center">

[English](README.md) | [简体中文](README.zh-CN.md)

</div>

# Conversational Portfolio Rebalancer

**State your objective in plain English; get back a mathematically verified, whole-board-lot rebalancing plan for a Hong Kong equity portfolio — with every figure computed, verified, and schema-validated in code.**

[![Python 3.12–3.14](https://img.shields.io/badge/Python-3.12%E2%80%933.14-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![uv](https://img.shields.io/badge/deps-uv.lock-DE5FE9?style=flat-square&logo=uv&logoColor=white)](https://docs.astral.sh/uv/)
[![Pydantic v2](https://img.shields.io/badge/Pydantic-v2-E92063?style=flat-square&logo=pydantic&logoColor=white)](https://docs.pydantic.dev/)
[![CVXPY](https://img.shields.io/badge/CVXPY-convex%20optimization-2E7D32?style=flat-square)](https://www.cvxpy.org/)
[![JSON Schema 2020-12](https://img.shields.io/badge/JSON%20Schema-2020--12-475569?style=flat-square)](https://json-schema.org/draft/2020-12)
![Market](https://img.shields.io/badge/market-HK%20equities%20%C2%B7%20HKD-B91C1C?style=flat-square)
![Tests](https://img.shields.io/badge/tests-793-2E7D32?style=flat-square)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](LICENSE)

> **Decision support only.** Not investment, legal, or tax advice. No orders are routed, no broker is contacted, no performance is guaranteed, and every proposal requires human review prior to execution.

---

## Overview & Motivation

Portfolios drift. Outperformers outgrow their target weights, sector concentration creeps upward, and a balanced book gradually takes on unintended risk. Manual rebalancing is harder than it appears: Hong Kong equities trade in issuer-specific board lots, stamp duty and three statutory levies apply to both sides of a trade, and constraints interact — capping Technology at 45% can conflict with a 50% single-name cap once whole lots and transaction costs are factored in.

Most "AI portfolio" demos stop at a fluent paragraph. This project takes the opposite approach: it treats the natural-language objective as **untrusted input to a deterministic financial engine**.

- **Language in.** A user states an objective such as *"Maximize the Sharpe ratio while keeping Technology at or below 45% of the portfolio and AAA at or below 50%."* A deterministic, closed-grammar parser translates it into canonical, typed constraints; anything outside the grammar is rejected with `INPUT_ERROR` rather than guessed.
- **Math in code.** Feasibility is established analytically first. A convex optimizer computes continuous targets, a mixed-integer program rounds them into valid whole-lot trades net of fees, and every stated constraint is re-evaluated directly from the final rounded shares — never from continuous weights.
- **Evidence out.** A single JSON document, validated against JSON Schema 2020-12, reports pre/post risk metrics, sector and factor tilts, FIFO lot-level gains and losses, liquidity flags, compliance buffers, and an `INFEASIBLE` path that proposes the smallest constraint relaxation instead of forcing a trade.

No LLM is invoked anywhere on the runtime path. The conversational interface is backed by an auditable grammar, while engineering rigor lives in executable artifacts: versioned JSON Schemas, deterministic tests, and a locked, reproducible build.

---

## Demo & Sample Output

![Demo: running the bundled fixture and streaming the schema-valid response](./assets/demo.gif)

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

### Output — abridged from the pinned `OK` golden response

The response is written to `stdout`; structured logs are emitted to `stderr`. Every key below matches the shipped golden file (synthetic fixture inputs, real engine output). Each metric object in the full response also carries a `unit` and a `method` string documenting its formula and data basis.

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

### Handling conflicting constraints

From the pinned `INFEASIBLE` golden response (`MIN_POSITION_WEIGHT(AAA) = 20%` and `MAX_POSITION_WEIGHT(AAA) = 10%`):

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

No trade list is ever generated for an infeasible request; the user must approve a proposed relaxation and resubmit.

### Bundled fixtures

| Fixture                            | What it tests                                                                     | Status                             |
| ---------------------------------- | --------------------------------------------------------------------------------- | ---------------------------------- |
| `examples/valid_minimal/`          | Complete, internally consistent inputs                                            | `OK`                               |
| `examples/invalid_input/`          | Negative shares, wrong currency, out-of-range beta, soft constraint (+4 variants) | `INPUT_ERROR`                      |
| `examples/infeasible_constraints/` | Valid yet mutually contradictory hard limits                                      | `INFEASIBLE` + relaxation proposal |
| `examples/insufficient_data/`      | Correlation supplied, volatility omitted, volatility objective requested          | `DATA_INSUFFICIENT`                |

See [`examples/README.md`](examples/README.md) for a conformance guide on preparing these four files from a real vendor export (split adjustments, board lots, sector classifications, risk-input options, and the HK statutory fee schedule).

---

## Key Features


### 1. Natural-language constraint engine

| Capability             | Detail                                                                                                                                                                                                                         |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Closed-grammar parser  | Deterministic clause segmentation and pattern matching (`constraints.py`); English-only and case-insensitive. Unrecognized, ambiguous, or out-of-grammar text fails with `INPUT_ERROR` and a stable diagnostic code.           |
| 19 constraint types    | Position, sector, and cash weights; sector active weight; expected return; volatility; beta; tracking error; turnover; trade count; top-5 concentration; six factor exposures; maximum realized gain in HKD; ticker exclusion. |
| 5 objectives           | `MINIMIZE_VOLATILITY`, `MAXIMIZE_SHARPE`, `MINIMIZE_TRACKING_ERROR`, `TARGET_RETURN`, `MINIMIZE_TURNOVER`.                                                                                                                     |
| Two-channel agreement  | Objectives and constraints may be supplied as free text, structured JSON, or both; when both are present, they must agree exactly or the request is rejected (`CONSTRAINT_TEXT_MISMATCH`).                                     |
| Strict unit discipline | Percentages, bare decimals, `HKD` amounts, and trade counts each require explicit markers (`45%`, `0.8`, `HKD 500,000`, `10 trades`). Missing or mismatched markers are rejected.                                              |
| Grammar test coverage  | Parsing, rejection, extraction, and two-channel agreement suites reside in `tests/unit/test_constraints_*.py` and `test_text_channel.py`.                                                                                      |

### 2. Risk analytics & pre/post comparison

| Area                           | Implemented                                                                                                                                                                                                                                                                                                             |
| ------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Pre/post metrics               | `expected_return`, `volatility`, `sharpe_ratio`, `sortino_ratio`, `max_drawdown_estimate`, `tracking_error_vs_benchmark`, `beta`, and `concentration_risk` — each with `pre`, `post`, `delta`, `unit`, and a `method` string. Post-trade figures are always derived from the rounded book, never the continuous target. |
| Sector exposures               | Per-sector `pre`, `post`, `benchmark`, benchmark deltas, and `post - pre` across the union of portfolio and benchmark sectors.                                                                                                                                                                                          |
| Factor tilts                   | All six factors (`growth`, `value`, `momentum`, `quality`, `low_volatility`, `size`) with pre/post exposures and explicit coverage reporting; partial coverage is never surfaced as complete.                                                                                                                           |
| Risk inputs                    | Accepts a supplied 90-day correlation matrix and betas, or derives them from complete rows of a supplied simple daily return series. Supplied values always take precedence; matrices are validated for shape, symmetry, unit diagonal, and positive semidefiniteness.                                                  |
| Explicit missing-data handling | Unavailable metrics are emitted as `null` alongside a warning and an explanatory `method` string — never coerced to zero.                                                                                                                                                                                               |

### 3. Optimization & whole-lot execution

| Stage               | Implementation                                                                                                                                                                                                                                                                   |
| ------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Continuous problem  | CVXPY convex formulation with an explicit cash leg (zero return, zero variance); PyPortfolioOpt `EfficientFrontier` sits behind a narrow adapter for supported objectives. Caller-selectable solvers: `CLARABEL`, `SCS`, `OSQP`, `HIGHS`, `SCIPY`.                               |
| Discrete allocation | Mixed-integer program via `scipy.optimize.milp` (HiGHS) minimizing dollar deviation from continuous targets subject to board-lot multiples, odd-lot liquidation rules, fees, cash, top-5 cap, and trade count. Solved with a zero declared optimality gap for repeatable output. |
| Fees & cash         | Fees are calculated in `Decimal` on both sides (stamp duty rounded up to HK$1; levies to HK$0.01); the cash budget is solved as a fixed point so the portfolio never overspends available cash net of fees.                                                                      |
| Rounding safety     | Post-trade state is reconstructed from final share counts and re-verified from scratch; any breach triggers at most one bounded repair solve before returning `INFEASIBLE`. Compliance is never waived to preserve a trade list.                                                 |
| Money precision     | `Decimal` arithmetic for monetary amounts, lots, and share increments (`money.py`); conversion to floating point is restricted strictly to numerical arrays.                                                                                                                     |

### 4. Hong Kong market, tax & execution awareness

| Concern                 | Behavior                                                                                                                                                                                                                                           |
| ----------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Board lots              | Required per asset (`board_lot_size`), never defaulted. BUYs execute in whole-lot multiples; SELLs may liquidate an existing odd-lot remainder in full.                                                                                            |
| Capital gains           | Hong Kong levies no capital gains tax on equity disposals; accordingly, no tax liability is modeled or reported as zero.                                                                                                                           |
| Lot-level realized P\&L | FIFO lot relief ordered by acquisition date, then lot ID; reports proceeds, cost basis, realized gain/loss, and holding period per lot (`CALCULATED`, `PARTIAL`, or `NOT_AVAILABLE`). Informational only.                                          |
| Statutory costs         | Caller supplies `stamp_duty_bps`, `trading_fee_bps`, `sfc_levy_bps`, `frc_levy_bps`, `other_fee_bps`, `fixed_hkd_per_trade`, and `min_trade_notional_hkd`. No defaults are assumed; omitted costs are logged explicitly as a zero-cost assumption. |
| Execution notes         | SELL-before-BUY funding sequence, liquidity flags (`NORMAL`, `THIN`, `UNKNOWN`) against 20-day average daily volume at a disclosed 10% threshold, `LIMIT` recommendations when no pricing policy is configured, and `human_review_required: true`. |

### 5. Guardrails & infeasibility handling

- **Pre-solver analytic feasibility.** Contradictory bounds and budget conflicts are proved analytically before invoking any solver, returning `INFEASIBLE` with structured evidence.
- **Per-constraint compliance buffers.** Every check reports `result`, `post_trade_value`, `limit`, `buffer`, and `evidence`; an `OK` status requires every hard constraint to report `PASS`.
- **Minimum-relaxation proposals.** For `INFEASIBLE` requests, a deterministic search over single-constraint and pairwise adjustments proposes the smallest normalized relaxation, flagged with `requires_user_approval: true`. Non-numeric constraints such as `EXCLUDE_TICKER` are never relaxed automatically.
- **Fail-closed status contract.** A prioritized status hierarchy (`INPUT_ERROR` → `INFEASIBLE` → `DATA_INSUFFICIENT` → `OPTIMIZATION_FAILED` → `NUMERICAL_ERROR`) guarantees no failure path can emit a seemingly valid trade list.
- **Schema-enforced responses.** Every payload is validated against `rebalancing_response.schema.json` before output; any contract violation falls back to a static, schema-valid `OUTPUT_VALIDATION_FAILED` document.
- **Preflight mode.** `--check-only` validates and normalizes the four input files and emits a `check_report` without parsing the objective or invoking a solver.
- **Privacy by construction.** Structured single-line JSON logs on `stderr` record only counts, codes, and field paths — never tickers, holdings, objective text, or diagnostic values.

---


## System Architecture & Data Flow

Every node corresponds to an actual module in `src/portfolio_rebalancer/`.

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

1. **Boundary validation** — `api.py` reads the four JSON files (8 MiB cap each; non-finite numbers rejected); `validation.py` validates each file against its JSON Schema and Pydantic model.
2. **Objective parsing & agreement** — `constraints.py` parses `user_objective.text`; structured constraints and free text must resolve to the exact same canonical objective and limits.
3. **Normalization** — `normalization.py` fixes the ticker universe, recomputes weights from holdings and cash, and checks data freshness; `numerical.py` derives omitted correlation/beta values and validates the covariance model.
4. **Feasibility** — `feasibility.py` proves contradictions analytically; `relaxation.py` constructs a minimum-relaxation proposal when infeasible.
5. **Optimization** — `optimization.py` solves the convex program for continuous target weights, including an explicit cash leg.
6. **Whole-lot allocation** — `discrete.py` solves the mixed-integer program subject to fees, board lots, cash constraints, top-5 cap, and trade count.
7. **Verification & repair** — `verification.py` reconstructs the portfolio from rounded shares and re-evaluates every constraint; at most one bounded tightening repair pass is attempted.
8. **Assessment** — `metrics.py`, `gains.py`, and `execution.py` compute pre/post analytics, lot-level realized gains, and order instructions from the verified rounded book.
9. **Serialization** — `serialization.py` assembles the envelope and validates it against the response schema; `api.py` writes JSON to `stdout` and emits one structured log record per stage to `stderr`.

### Status vocabulary

| Status | Meaning |
|---|---|
| `OK` | A complete proposal was generated and every hard constraint passed after rounding |
| `INPUT_ERROR` | Malformed, ambiguous, unsupported, or self-contradictory input |
| `INFEASIBLE` | Hard constraints cannot hold simultaneously under the supplied data; includes a relaxation proposal |
| `DATA_INSUFFICIENT` | Required risk input or market datum is missing for the requested objective or constraint |
| `OPTIMIZATION_FAILED` | Solver failure or non-convergence on valid input |
| `NUMERICAL_ERROR` | Non-finite values or invalid risk matrices |
| `OUTPUT_VALIDATION_FAILED` | Assembled response failed to satisfy the published output contract |

Exit code `0` indicates that a contract-valid document was emitted (regardless of its status); exit code `2` indicates that only the static fallback document could be written or that CLI arguments were malformed.

### Design invariants

- **Deterministic finance, isolated language.** Only typed constraints reach the optimizer; rationale prose is synthesized from computed evidence and cannot alter numerical outputs.
- **Rounded shares are authoritative.** Metrics, compliance checks, realized gains, and execution plans are all derived from final share counts and post-trade cash.
- **Fail closed.** Ambiguity, infeasibility, or missing data yields an explicit error status — never silent relaxations or inferred values.
- **Explicit assumptions.** Zero-cost defaults, derived risk inputs, and data freshness decisions are transparently recorded in `assumptions`.
- **Stable contracts.** Six versioned JSON Schemas are bundled inside the package; the root `schemas/` directory is a byte-identical review mirror verified by automated tests.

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
│   ├── optimization.py         # Continuous convex optimization (CVXPY / PyPortfolioOpt adapter)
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
│   ├── unit/                   # Grammar, numerics, feasibility, optimization, allocation, metrics, logging
│   ├── integration/            # End-to-end fixture outcomes
│   ├── regression/             # One named test per resolved defect
│   ├── packaging/              # Wheel and sdist contents
│   └── golden/                 # Pinned complete responses, one per outcome
├── scripts/
│   ├── sync_schemas.py         # Regenerates root schemas/ from the packaged bundle
│   └── check_reproducibility.py# Fresh venv, locked install, pip check, Ruff, mypy strict, pytest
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
- **No API keys, `.env` files, or network access required.** The CLI reads solely from the four JSON files passed on the command line, and no environment variables are accessed anywhere in `src/`.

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

The JSON response is printed to `stdout`; structured log lines are written to `stderr`.

### Validate files without solving (`--check-only`)

```bash
uv run rebalance --check-only \
  examples/valid_minimal/portfolio_state.json \
  examples/valid_minimal/market_data.json \
  examples/valid_minimal/user_objective.json \
  examples/valid_minimal/calculation_config.json
```

This outputs a `check_report` conforming to `check_report.schema.json` (`mode: "check_only"`, always `proposed_trades: []`), covering schema validation, normalization, and any risk-input derivation. It does not parse the objective or evaluate feasibility.

### Run the remaining fixtures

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
| Natural-language understanding | Deterministic closed grammar supporting 19 constraint types and 5 objectives; all other phrasing yields `INPUT_ERROR` | No paraphrase or synonym tolerance; phrasing must conform to the grammar | Provider-agnostic LLM parser adapter emitting the same canonical constraint types, isolated behind the existing parsing boundary while keeping validation and financial engines unchanged |
| Optimization | CVXPY convex formulation paired with a zero-gap MILP rounding stage; feasibility proved analytically first | Convex objectives only; non-convex preferences must be expressed as hard limits | Additional solver-backed constraint forms and sensitivity diagnostics (e.g., shadow cost of binding limits) while preserving deterministic guarantees |
| Portfolio & market data | Four schema-versioned static JSON documents; split-adjusted prices, board lots, sectors, factors, and return series supplied by the caller | No live market feeds or direct Excel ingestion; callers prepare inputs per `examples/README.md` | Ingestion adapters (market-data APIs, CSV/Excel exports) producing the same four contracts with existing validators untouched |
| Tax & execution | FIFO lot relief, informational gain/loss (HK has no capital gains tax), caller-supplied statutory fee schedule, liquidity flags, `LIMIT` recommendations, and SELL-before-BUY sequencing | No tax modeling by design; no limit-price policy; no broker connectivity | Jurisdiction-specific tax modules where applicable, configurable limit-pricing policies, and brokerage execution gated behind explicit human approval |
| Research & validation | 793 tests spanning unit, integration, regression, packaging, and golden suites; locked, reproducible environment verification | Fixtures are synthetic and illustrative rather than empirical performance evidence | Walk-forward backtesting engine to evaluate rebalancing policies with realistic transaction costs and board-lot constraints |
| AI engineering process | Versioned JSON Schemas, deterministic tests, and a locked build serve as the executable specification | Higher upfront validation and test overhead than a typical prototype | Retain these contracts as the executable specification when introducing an LLM-fronted interface |

### Known limitations (surfaced in the response where relevant)

- **No tax modeling.** Hong Kong does not tax capital gains on equity disposals; no tax estimate is modeled or reported as zero, and `realized_gain_loss_summary` is purely informational: proceeds reflect gross trade notional and no `estimated_tax_*` field is emitted.
- **Caller-supplied costs.** No fee rate carries a default; omitting `transaction_costs` records an explicit zero-cost assumption.
- **Derived risk inputs.** Omitted correlation matrices and betas are derived solely from complete rows of `return_series` (the two-row minimum is a mathematical derivability floor, not a guarantee of statistical significance); any derived beta outside `[-10, 10]` is rejected rather than clipped.
- **Short return series.** Sortino ratio and max drawdown are only as informative as the supplied return history; the bundled fixture contains four daily rows, making its published ratios arithmetically exact yet statistically illustrative rather than performance evidence.
- **Fixed liquidity threshold and no pricing policy.** The 10% trade-to-20-day-average-volume threshold is a disclosed policy constant, and every order recommendation defaults to `LIMIT` with a `null` limit price.
- **Bounded relaxation search.** The search evaluates single-constraint adjustments and pairs, not larger combinations; when neither a single change nor a pair resolves all violations, the proposal states so explicitly without proposing values.
- **Preflight is not a plan.** A passing `--check-only` run does not guarantee that the objective parses or that a feasible rebalancing plan exists.
- **US-style wash-sale rules are out of scope.** The engine targets Hong Kong long-only equities denominated in HKD; short selling, leverage, derivatives, and multi-currency portfolios are unsupported.
- **Illustrative fixture.** A hand-written illustrative response exists solely in the repository's development tests and is excluded from the wheel and source distributions. It is not produced by a live run; all runtime outcomes are verified against pinned golden files captured from actual engine runs.

---

## Disclaimer

This project is provided for **educational and research purposes only**. It is a decision-support tool that generates reviewable proposals from caller-supplied data. It does not constitute investment, legal, tax, or accounting advice; it is not a registered investment adviser or licensed corporation, and it does not manage capital. It does not fetch live market data, connect to any broker, or execute orders. No investment performance is promised or implied, and all outputs require review by a qualified professional before any action is taken.

---

## License & Documentation

Licensed under the [MIT License](LICENSE). Runtime dependencies include Apache-2.0 licensed packages (such as `cvxpy`, `osqp`, and `clarabel`), installed as separate third-party distributions. The wheel and source distribution published from this repository bundle neither binaries nor source code from those packages, so no Apache-2.0 NOTICE is redistributed in the current artifacts. Should a future artifact bundle, vendor, or ship binaries built from those projects, it must reproduce their Apache-2.0 NOTICE and attribution, and this requirement must be re-verified prior to release.

- [`examples/README.md`](examples/README.md) — fixture guide and real-data conformance notes
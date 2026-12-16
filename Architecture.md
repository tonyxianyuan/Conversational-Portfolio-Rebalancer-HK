# System Architecture

## 1. Purpose and Boundaries

The system is a local, deterministic decision-support pipeline for portfolio rebalancing. It accepts authorized static JSON, calculates a proposal or explains infeasibility, and returns schema-valid JSON. A caller may provide a minimal CLI wrapper, but there is no interactive UI or service infrastructure.

The system does not fetch market data, persist client records, call brokers, place orders, or execute trades. It does not treat natural-language output as financial evidence. All numerical decisions are produced and verified in code.

## 2. Inputs and Outputs

### Inputs

- `portfolio_state`: holdings, optional tax lots, benchmark, and supplied exposures.
- `market_data`: prices, betas, correlations, and optional authorized risk, factor, return-series, and liquidity data.
- `user_objective`: natural-language text and optional structured constraints.
- `calculation_config`: explicit annualization, rounding, numerical, optimization, cost, and conditional tax settings.

Field requirements and units are owned by `Agent.md`.

### Outputs

A single JSON response containing a public status, assumptions, warnings, proposal and analysis objects, and compliance evidence. If constraints are infeasible, the response contains a minimum-relaxation proposal rather than forced trades. Invalid input or processing failure returns a stable non-OK status without presenting an untrusted proposal. With `--check-only`, the output is instead a schema-valid preflight report (`check_report`) carrying status, timestamp, assumptions, warnings, errors, and an empty trade list.

## 3. Main Data Flow

```mermaid
flowchart LR
    A[JSON Input] --> B[Input Validation]
    B --> C[Data Normalization]
    C --> D[Constraint Parsing]
    D --> E[Feasibility Check]
    E -->|Feasible| F[Rebalancing Optimization]
    E -->|Infeasible| R[Minimum Relaxation Proposal]
    F --> G[Rounded Trade Generation]
    G --> H[Risk and Pre/Post Metrics]
    H --> I[Tax-Lot Analysis]
    I --> J[Execution Planning]
    J --> K[Output Validation]
    R --> K
    K --> L[JSON Response]
```

A post-rounding constraint failure returns to Rounded Trade Generation for a deterministic repair attempt, followed by Feasibility Checking for a complete recheck. If no legal repair exists, the response is `INFEASIBLE`; it never bypasses compliance verification. Under `--check-only`, the flow stops after Data Normalization: constraint parsing, feasibility, optimization, and every later stage are skipped, and the preflight report is assembled and validated instead.

## 4. Modules

| Module | Responsibility | Inputs and outputs | Dependencies | Failure conditions |
|---|---|---|---|---|
| Input Validation | Authenticate structure, not truth; reject malformed, conflicting, non-finite, or unsupported input | Four JSON objects → typed boundary models or field errors | Pydantic, JSON Schema | Schema failure, unresolved input conflict, unsupported version |
| Data Normalization | Align ticker universes and timestamps; recompute values and weights; construct covariance inputs | Typed inputs → normalized internal state and assumptions | NumPy, pandas | Missing required prices, ticker mismatch, stale data, invalid covariance matrix |
| Constraint Parsing | Convert supported natural language and structured input into canonical constraints | Objective text and structured constraints → typed constraints or ambiguity error | Parser rules; no financial solver | Ambiguous phrase, unknown constraint, unit mismatch, conflicting source values |
| Feasibility Checking | Check analytical bounds and solver-independent contradictions before optimization | Normalized state and constraints → feasibility evidence or relaxation request | NumPy; linear checks | Impossible weight/cash bounds, contradictory limits, unavailable feasibility evidence |
| Rebalancing or Optimization | Solve the approved objective through a narrow optimizer adapter | Feasible problem → continuous target weights | PyPortfolioOpt, CVXPY, SciPy | Solver failure, non-convergence, non-finite solution, unsupported objective |
| Rounded Trade Generation | Convert target weights to legal whole-lot BUY/SELL trades, net of the fees they incur | Target weights, prices, holdings, cash, fee schedule → rounded trades, post-trade cash and fees | Decimal money arithmetic; mixed-integer program (SciPy HiGHS) | Overselling, insufficient cash after fees, no legal whole-lot solution |
| Post-Trade Verification | Re-derive the rounded book and recheck every stated constraint from it, then repair once or refuse | Rounded trades, constraint set, market data → compliance report, or `INFEASIBLE` with a relaxation proposal | Decimal money arithmetic; no solver, no continuous target | A limit failing after rounding, a book that does not reconcile with its own trade list, a check whose data is absent |
| Risk and Pre/Post Metrics | Recalculate pre/post metrics, benchmark and sector deltas, and factor exposures — the post column from the rounded book that verification just rechecked | Round-trip books and market inputs → metrics, exposures, and one diagnostic per absent input | NumPy; no solver | Missing metric input, zero denominator, non-finite result, partial factor coverage |
| Tax-Lot Analysis | Relieve the sold lots first-in-first-out and report realized gain/loss per lot; no tax is computed, because Hong Kong does not tax capital gains on share disposals | Rounded sells, cost lots, prices, portfolio as-of date → lot-level summary, or `PARTIAL`/`NOT_AVAILABLE` | Decimal calculations; the same relief the realized-gain cap uses | Missing or short cost lots |
| Execution Planning | Recommend a funding-aware sequence, liquidity flags, and order types without executing anything | Rounded trades and supplied volume → sequence, flags, order notes, review flag | Normalized state and rounded trades | Liquidity evidence absent (flagged `UNKNOWN`, never liquid), no authorised order-type or pricing policy (so `LIMIT` with a null price) |
| Pipeline Orchestrator | Wire the stages in fixed §4.0 precedence order and collect stage evidence into one response payload; map escaping stage exceptions to fixed failure statuses without echoing exception text; run the `--check-only` preflight (validation and normalization only, no objective parsing or solver) | Four validated documents, injected clock, request ID → response payload or preflight report payload | All stage modules; `serialization`; `logging_config` | Any stage failure (mapped per Agent.md §4.0 boundary enforcement) |
| Output Validation and Serialization | Assemble stable JSON, validate it against the response schema (or the `check_report` schema under `--check-only`), and prevent non-finite or unverified output; the CLI boundary reads the four files with the size cap, writes the document to stdout, and logs one summary record to stderr | Internal response or preflight report → public JSON | Pydantic, JSON Schema, `importlib.resources` bundled schemas | Required field absent, invalid enum, NaN/Infinity, compliance evidence missing, unreadable or oversized input |

The public orchestrator lives in `pipeline.py`: `run_pipeline` runs validation → normalization → constraint parsing/agreement → feasibility → optimization → discrete allocation → verification/repair → metrics and analysis → response assembly and returns a response dictionary without serializing; `run_preflight` stops after validation and normalization and assembles the `check_report` payload. `api.py` owns the boundary side effects: file reads with `MAX_INPUT_BYTES`, serialization against the bundled response or check-report schema, stdout output, the fixed fallback document with exit code 2, logging configuration, the `validation_completed` summary record, and the `--check-only` switch (`run_check_from_files` exposes the same preflight from four file paths); pipeline stage records share that request id. `relaxation.py` owns the feasibility-relaxation search used by the infeasible branch. The orchestrator contains no financial formulas.

## 5. External Libraries and Services

| Dependency | Current role |
|---|---|
| Python 3.12–3.14 | Runtime range (`requires-python >=3.12,<3.15`); 3.14 is the development runtime |
| PyPortfolioOpt 1.6.0 | Continuous optimization and discrete-allocation building blocks behind an internal adapter |
| Pydantic 2.14.4 | Typed boundary and internal models |
| JSON Schema 2020-12 / `jsonschema` 4.26.0 | Versioned contract validation; the six schemas (four input contracts, the rebalancing response, and the preflight check report) ship inside the package and are mirrored byte-for-byte to `schemas/` |
| NumPy 2.5.5, pandas 3.1.1, SciPy 1.18.1 | Array, alignment, statistical, and numerical operations |
| CVXPY 1.9.3 and installed open-source solvers | Optimization backend selected per supported problem |
| pytest, Ruff, mypy, pip-audit; uv | Development verification and locked-environment build/install only |

Direct dependencies are pinned exactly in `pyproject.toml` and locked in `uv.lock`; `scripts/check_reproducibility.py` installs the lock into a throwaway environment and runs the full check suite.

No external service is required for the current pipeline. Provider-specific LLM integration is deferred. A future parser provider must be explicitly authorized, schema-constrained, and replaceable without changing financial modules.

## 6. Key Design Decisions

1. **Deterministic finance, isolated language handling.** Constraint parsing may interpret language, but only typed constraints enter the optimizer. Rationales read calculated evidence and cannot alter it.
2. **Canonical internal models.** Modules exchange typed models rather than raw dictionaries. Public JSON is converted only at boundaries.
3. **Schema and semantic validation are separate.** A schema-valid request can still be stale, contradictory, non-PSD, or financially insufficient.
4. **Rounded shares are authoritative.** Metrics and compliance are calculated from the final share counts, not from continuous target weights.
5. **Fail closed on ambiguity and infeasibility.** The system returns `INPUT_ERROR` or `INFEASIBLE`; it does not invent interpretations or relax hard constraints silently.
6. **Money and rounding are explicit.** Decimal arithmetic is used for money, lots, and share increments; numerical optimization uses floating-point arrays at a controlled conversion boundary.
7. **Missing metrics remain missing.** Correlation-only input cannot supply every requested risk metric. Unsupported calculations return `null` with warnings as specified in `Agent.md`.
8. **Minimal adapter surface.** PyPortfolioOpt is isolated so another optimizer can be introduced only through an approved scope change.

## 7. Quality Considerations

### Maintainability and Testability

Each module has one responsibility and a narrow interface. Financial calculations are pure functions wherever practical. Solver calls, parsing, and serialization are separated so tests can use analytical fixtures without mocking the entire pipeline. Phase gates and verification requirements are owned by `Plan.md` and `Engineering-Standards.md`.

### Numerical Reliability

- Require a square, symmetric correlation matrix with unit diagonal and aligned tickers.
- Check positive semidefiniteness using an explicit tolerance; do not silently repair material defects.
- Derive covariance from asset volatilities and correlations using `cov(i,j) = corr(i,j) * vol(i) * vol(j)`.
- Reject NaN and infinity at input, solver, and serialization boundaries.
- Use explicit annualization factors and risk-free-rate units.
- Recompute all constraints after rounding and after any repair trade.
- Treat small solver residuals separately from material constraint violations.

### Security and Privacy

Treat all JSON and objective text as untrusted. Enforce input-size and collection limits at the boundary, allow only authorized fields, and avoid dynamic code evaluation. Logs contain request IDs, statuses, timings, counts, codes, and field paths — never full portfolios, tax lots, diagnostic messages, secrets, or objective text. The JSON formatter in `logging_config.py` emits one stderr record per stage plus a summary with a fixed key whitelist; stdout carries only the response JSON. Synthetic or authorized test data only. No secrets are required for the deterministic baseline.

## 8. Deferred Infrastructure

UI, databases, cloud services, microservices, real-time feeds, broker APIs, automatic execution, persistent audit stores, and provider-specific agent frameworks remain deferred. They must not be added as placeholders or hidden dependencies.

## 9. Release Scope and Known Limitations

The published wheel and source distribution exclude `tests/` and agent tooling; git history retains the tests. Behavioural known limitations are owned by `Agent.md` §7 (no tax modelling, gross-proceeds gain summary, caller-supplied costs, derived risk inputs, return-series sample size, fixed liquidity cutoff with no pricing policy, bounded relaxation search, preflight stops before feasibility, illustrative exemplar). The user-facing summary lives in `README.md`.

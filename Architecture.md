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

A single JSON response containing a public status, assumptions, warnings, proposal and analysis objects, and compliance evidence. If constraints are infeasible, the response contains a minimum-relaxation proposal rather than forced trades. Invalid input or processing failure returns a stable non-OK status without presenting an untrusted proposal.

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

A post-rounding constraint failure returns to Rounded Trade Generation for a deterministic repair attempt, followed by Feasibility Checking for a complete recheck. If no legal repair exists, the response is `INFEASIBLE`; it never bypasses compliance verification.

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
| Output Validation | Assemble stable JSON, validate its schema, and prevent non-finite or unverified output | Internal response → public JSON response | Pydantic, JSON Schema | Required field absent, invalid enum, NaN/Infinity, compliance evidence missing |

The public orchestrator coordinates these modules but contains no financial formulas.

## 5. External Libraries and Services

| Dependency | Current role |
|---|---|
| Python 3.14 | Runtime selected for the initial implementation |
| PyPortfolioOpt 1.6.x | Continuous optimization and discrete-allocation building blocks behind an internal adapter |
| Pydantic 2.x | Typed boundary and internal models |
| JSON Schema 2020-12 / `jsonschema` | Versioned contract validation |
| NumPy, pandas, SciPy | Array, alignment, statistical, and numerical operations |
| CVXPY and installed open-source solvers | Optimization backend selected per supported problem |
| pytest, Ruff, mypy, pip-audit | Development verification only |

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

Treat all JSON and objective text as untrusted. Enforce input-size and collection limits at the boundary, allow only authorized fields, and avoid dynamic code evaluation. Logs contain request IDs, statuses, timings, and field paths—not full portfolios, tax lots, secrets, or objective text. Synthetic or authorized test data only. No secrets are required for the deterministic baseline.

## 8. Deferred Infrastructure

UI, databases, cloud services, microservices, real-time feeds, broker APIs, automatic execution, persistent audit stores, and provider-specific agent frameworks remain deferred. They must not be added as placeholders or hidden dependencies.

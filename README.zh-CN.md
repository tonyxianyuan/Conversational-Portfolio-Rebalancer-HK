<div align="center">

[English](README.md) | [简体中文](README.zh-CN.md)

</div>

# Conversational Portfolio Rebalancer（对话式投资组合再平衡引擎）

**用自然语言表述你的投资目标，获取经过数学验证、严格遵循港股整手规则的投资组合再平衡方案——每一项数据均由代码计算、复核并通过 Schema 校验。**

[![Python 3.12–3.14](https://img.shields.io/badge/Python-3.12%E2%80%933.14-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![uv](https://img.shields.io/badge/deps-uv.lock-DE5FE9?style=flat-square&logo=uv&logoColor=white)](https://docs.astral.sh/uv/)
[![Pydantic v2](https://img.shields.io/badge/Pydantic-v2-E92063?style=flat-square&logo=pydantic&logoColor=white)](https://docs.pydantic.dev/)
[![CVXPY](https://img.shields.io/badge/CVXPY-convex%20optimization-2E7D32?style=flat-square)](https://www.cvxpy.org/)
[![JSON Schema 2020-12](https://img.shields.io/badge/JSON%20Schema-2020--12-475569?style=flat-square)](https://json-schema.org/draft/2020-12)
![Market](https://img.shields.io/badge/market-HK%20equities%20%C2%B7%20HKD-B91C1C?style=flat-square)
![Tests](https://img.shields.io/badge/tests-793-2E7D32?style=flat-square)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](LICENSE)

> **仅供决策支持。** 本项目不构成投资、法律或税务建议。系统不会发送任何订单、不会连接任何券商、不承诺任何收益表现，且所有再平衡方案在执行前均须经过人工审核。

---

## 项目概述与动机

投资组合会随市场波动发生偏离：强势股的权重不断膨胀，行业集中度悄然攀升，原本均衡的持仓逐渐承担了非预期的风险。手动再平衡远比表面看起来复杂：港股标的各自拥有不同的每手股数（board lot），买卖双方均须缴纳印花税及三项法定征费，且各项约束之间彼此耦合——一旦计入整手取整与交易成本，将科技板块权重限制在 45% 以内就可能与单一标的 50% 的上限产生冲突。

大多数“AI 投顾”演示项目止步于生成一段流畅的文字。本项目反其道而行之，将自然语言目标视为**输入给确定性金融引擎的非受信任输入**：

- **语言输入：** 用户输入诸如 *"Maximize the Sharpe ratio while keeping Technology at or below 45% of the portfolio and AAA at or below 50%."*（最大化夏普比率，同时将科技板块权重控制在 45% 及以下，并将 AAA 持仓控制在 50% 及以下）的目标。确定性的封闭语法解析器会将其转换为规范的强类型约束；任何超出语法范围的表述都会直接返回 `INPUT_ERROR`，绝不臆测。
- **代码求解：** 首先通过解析方法验证约束可行性；随后由凸优化器求解连续目标权重，再通过混合整数规划（MILP）将其取整为扣除费用后的合法整手交易；最终所有声明的约束均基于**取整后的最终股数**重新核算，绝不直接沿用连续权重。
- **证据输出：** 系统输出一份通过 JSON Schema 2020-12 校验的完整 JSON 文档，包含调仓前后的风险指标对比、行业与因子敞口、先进先出（FIFO）批次级盈亏明细、流动性标记、合规缓冲值，以及在约束冲突时返回 `INFEASIBLE` 并给出最小松弛建议的路径（绝不强行生成违规交易）。

运行时路径中不包含任何大语言模型（LLM）调用。“对话式”交互层由可审计的语法提供支持，而工程严谨性则沉淀在可执行的交付物中：版本化的 JSON Schema、确定性测试集以及锁定依赖的可复现构建环境。

---

## 演示与输出示例

![演示：运行内置示例数据并流式输出符合 Schema 校验的响应](./assets/demo.gif)

### 运行内置示例数据

```bash
uv run rebalance \
  examples/valid_minimal/portfolio_state.json \
  examples/valid_minimal/market_data.json \
  examples/valid_minimal/user_objective.json \
  examples/valid_minimal/calculation_config.json
```

### 输入 — 自然语言目标（`examples/valid_minimal/user_objective.json`）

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

### 输出 — 节选自锁定的 `OK` 基准响应（Golden Response）

响应结果输出至 `stdout`，结构化日志输出至 `stderr`。以下所有字段均与仓库中随附的基准文件完全一致（采用合成示例输入，由真实引擎计算输出）。完整响应中的每个指标对象还包含 `unit`（单位）和 `method`（计算公式与数据依据说明）字段。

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

### 处理冲突约束

以下节选自锁定的 `INFEASIBLE` 基准响应（`MIN_POSITION_WEIGHT(AAA) = 20%` 与 `MAX_POSITION_WEIGHT(AAA) = 10%` 相互矛盾）：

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

对于不可行的请求，系统绝不会生成任何交易清单；用户必须确认并批准松弛建议后重新提交。

### 内置示例数据集

| 示例目录 | 测试场景 | 返回状态 |
|---|---|---|
| `examples/valid_minimal/` | 完整且内部一致的标准输入 | `OK` |
| `examples/invalid_input/` | 负股数、错误币种、超范围 Beta、软约束（另含 4 种变体） | `INPUT_ERROR` |
| `examples/infeasible_constraints/` | 格式合法但相互矛盾的硬性约束 | `INFEASIBLE` + 松弛建议 |
| `examples/insufficient_data/` | 提供了相关性矩阵但缺失波动率，且请求波动率目标 | `DATA_INSUFFICIENT` |

关于如何从真实行情供应商导出的数据中准备这四个输入文件（包括复权处理、每手股数、行业分类、风险输入选项及香港法定费率表），请参阅合规指南 [`examples/README.md`](examples/README.md)。

---

## 核心特性

### 1. 自然语言约束引擎

| 能力 | 说明 |
|---|---|
| 封闭语法解析器 | 基于确定性的子句切分与模式匹配（`constraints.py`）；仅支持英文且不区分大小写。无法识别、含糊或超出语法范围的文本将返回 `INPUT_ERROR` 及稳定的诊断错误码。 |
| 19 种约束类型 | 个股/行业/现金权重、行业主动权重、预期收益、波动率、Beta、跟踪误差、换手率、交易笔数、前五大持仓集中度、六大因子暴露、最大已实现收益（港元）及标的剔除。 |
| 5 种优化目标 | `MINIMIZE_VOLATILITY`（最小化波动率）、`MAXIMIZE_SHARPE`（最大化夏普比率）、`MINIMIZE_TRACKING_ERROR`（最小化跟踪误差）、`TARGET_RETURN`（目标收益）、`MINIMIZE_TURNOVER`（最小化换手率）。 |
| 双通道一致性校验 | 目标与约束可通过自由文本、结构化 JSON 或两者同时提供；当两者同时存在时，解析结果必须完全一致，否则请求将被拒绝（`CONSTRAINT_TEXT_MISMATCH`）。 |
| 严格单位规范 | 百分比、纯小数、港元（`HKD`）金额及交易笔数均须带有明确的单位标记（如 `45%`、`0.8`、`HKD 500,000`、`10 trades`），缺失或错配的标记均会被拒绝。 |
| 语法测试覆盖 | 解析、拒绝、提取及双通道一致性测试套件位于 `tests/unit/test_constraints_*.py` 与 `test_text_channel.py`。 |

### 2. 风险分析与调仓前后对比

| 模块 | 实现细节 |
|---|---|
| 调仓前后指标 | 涵盖 `expected_return`、`volatility`、`sharpe_ratio`、`sortino_ratio`、`max_drawdown_estimate`、`tracking_error_vs_benchmark`、`beta` 及 `concentration_risk`——每项均包含 `pre`、`post`、`delta`、`unit` 与 `method` 说明。调仓后指标一律基于取整后的实际持仓计算，绝不采用连续目标权重。 |
| 行业敞口 | 覆盖组合与基准行业的并集，逐行业输出 `pre`、`post`、`benchmark`、相对基准偏离度及 `post - pre` 变化量。 |
| 因子暴露 | 覆盖全部六大因子（`growth`、`value`、`momentum`、`quality`、`low_volatility`、`size`），提供调仓前后暴露值及明确的覆盖率说明；部分覆盖的数据绝不会被当作完整覆盖发布。 |
| 风险输入 | 支持直接传入 90 日相关性矩阵与 Beta，或从提供的日度简单收益率序列的完整行中推导。直接传入的数据始终优先；所有矩阵均会校验维度、对称性、单位对角线及半正定性。 |
| 显式缺失数据处理 | 无法计算的指标一律输出为 `null`，并附带警告信息与解释性 `method` 字符串，绝不静默填零。 |

### 3. 优化求解与整手执行

| 阶段 | 实现细节 |
|---|---|
| 连续优化问题 | 基于 CVXPY 的凸优化模型，显式包含现金腿（零收益、零方差）；针对支持的目标，通过轻量适配器接入 PyPortfolioOpt 的 `EfficientFrontier`。支持调用方选择求解器：`CLARABEL`、`SCS`、`OSQP`、`HIGHS`、`SCIPY`。 |
| 离散整手分配 | 通过 `scipy.optimize.milp`（HiGHS）构建混合整数规划模型，在满足每手股数倍数、碎股卖出规则、交易费用、现金约束、前五大持仓上限及交易笔数的前提下，最小化与连续目标之间的金额偏差。采用零最优间隙（zero optimality gap）设置以确保结果可复现。 |
| 费用与现金平衡 | 买卖双边费用均使用 `Decimal` 精确计算（印花税向上取整至 1 港元，征费取整至 0.01 港元）；现金预算通过不动点迭代求解，确保扣除费用后绝不透支可用现金。 |
| 取整安全复核 | 根据最终股数重建调仓后组合状态并从头复核所有约束；若发生违约，最多触发一次有界修复求解，若仍无法满足则返回 `INFEASIBLE`。绝不为保留交易清单而放宽合规底线。 |
| 货币精度 | 金额、手数及股数变动均采用 `Decimal` 算术运算（`money.py`），仅在进入数值计算数组时进行受控的浮点转换。 |

### 4. 港股市场、税务与执行感知

| 关注点 | 系统行为 |
|---|---|
| 每手股数（Board Lots） | 每只标的必须显式提供 `board_lot_size`，无默认值。买入（BUY）严格按整手倍数执行；卖出（SELL）允许一次性清仓现有持仓中的碎股余数。 |
| 资本利得税 | 香港对股票处置不征收资本利得税，因此系统不建模任何税额，也不会将其报告为零。 |
| 批次级已实现盈亏 | 按买入日期及批次 ID 顺序执行先进先出（FIFO）核销，逐批次报告成交额、成本基础、已实现盈亏及持有期限（状态为 `CALCULATED`、`PARTIAL` 或 `NOT_AVAILABLE`），仅供参考。 |
| 法定交易成本 | 由调用方传入 `stamp_duty_bps`、`trading_fee_bps`、`sfc_levy_bps`、`frc_levy_bps`、`other_fee_bps`、`fixed_hkd_per_trade` 及 `min_trade_notional_hkd`。无内置默认值，省略费用项将被显式记录为零成本假设。 |
| 执行说明 | 遵循“先卖后买”的资金顺序；基于 20 日日均成交量（披露 10% 阈值）标注流动性标记（`NORMAL`、`THIN`、`UNKNOWN`）；在未配置定价策略时默认建议限价单（`LIMIT`），并强制标注 `human_review_required: true`。 |

### 5. 护栏机制与不可行性处理

- **求解前解析可行性校验：** 在调用任何求解器之前，通过解析方法证明上下界冲突或预算矛盾，直接返回 `INFEASIBLE` 及结构化证据。
- **逐项约束合规缓冲：** 每项检查均报告 `result`、`post_trade_value`、`limit`、`buffer` 和 `evidence`；仅当所有硬性约束均为 `PASS` 时才返回 `OK`。
- **最小松弛建议：** 针对 `INFEASIBLE` 请求，系统对单约束调整及双约束组合执行确定性搜索，提出归一化变化幅度最小的松弛方案，并标注 `requires_user_approval: true`。诸如 `EXCLUDE_TICKER` 等非数值约束绝不会被自动松弛。
- **默认拒绝（Fail-Closed）状态契约：** 采用严格的状态优先级映射（`INPUT_ERROR` → `INFEASIBLE` → `DATA_INSUFFICIENT` → `OPTIMIZATION_FAILED` → `NUMERICAL_ERROR`），确保任何失败路径都不会输出看似有效的交易清单。
- **Schema 强制校验响应：** 输出前必须通过 `rebalancing_response.schema.json` 校验；若发生契约违约，将降级输出固定的、符合 Schema 的 `OUTPUT_VALIDATION_FAILED` 文档。
- **预检模式（Preflight）：** 使用 `--check-only` 仅对四个输入文件执行校验与归一化并输出 `check_report`，不解析投资目标，也不调用求解器。
- **隐私优先设计：** 输出至 `stderr` 的单行 JSON 日志仅记录计数、错误码与字段路径，绝不记录股票代码、持仓数量、目标文本或具体诊断数值。

---

## 系统架构与数据流

下图中的每个节点均对应 `src/portfolio_rebalancer/` 中的真实模块。

```mermaid
flowchart TD

subgraph group_boundary["输入与契约层"]
  node_api["请求 API<br/>[api.py]"]
  node_validation["输入校验<br/>[validation.py]"]
  node_models["强类型输入<br/>[models.py]"]
  node_normalization["组合归一化<br/>[normalization.py]"]
  node_numerical["风险数值计算<br/>[numerical.py]"]
end

subgraph group_decision["决策与分配层"]
  node_pipeline["请求流水线<br/>[pipeline.py]"]
  node_objective["目标解析<br/>[constraints.py]"]
  node_rules["约束规则表"]
  node_feasibility["可行性校验<br/>[feasibility.py]"]
  node_optimization["连续优化器<br/>[optimization.py]"]
  node_discrete["整手离散分配<br/>[discrete.py]"]
  node_relaxation["约束松弛搜索<br/>[relaxation.py]"]
end

subgraph group_assessment["组合评估层"]
  node_verification["交易复核<br/>[verification.py]"]
  node_metrics["风险指标<br/>[metrics.py]"]
  node_gains["已实现盈亏<br/>[gains.py]"]
  node_execution["交易指令规划<br/>[execution.py]"]
  node_money["高精度货币原语<br/>[money.py]"]
end

subgraph group_output["响应输出层"]
  node_codes["诊断错误码<br/>[codes.py]"]
  node_serialization["响应序列化<br/>[serialization.py]"]
end

node_caller(("JSON 调用方"))

node_caller -->|"提交 JSON"| node_api
node_api -->|"执行请求"| node_pipeline
node_api -->|"序列化响应"| node_serialization
node_pipeline -->|"校验输入"| node_validation
node_pipeline -->|"解析目标"| node_objective
node_pipeline -->|"归一化组合"| node_normalization
node_pipeline -->|"校验可行性"| node_feasibility
node_pipeline -->|"优化权重"| node_optimization
node_pipeline -->|"整手取整"| node_discrete
node_pipeline -->|"复核交易"| node_verification
node_pipeline -->|"计算指标"| node_metrics
node_pipeline -->|"计算盈亏"| node_gains
node_pipeline -->|"规划执行"| node_execution
node_pipeline -->|"组装响应"| node_serialization
node_normalization -->|"推导风险输入"| node_numerical
node_validation -->|"构建类型模型"| node_models
node_objective -->|"应用约束规则"| node_rules
node_pipeline -->|"搜索松弛方案"| node_relaxation
node_serialization -->|"编码诊断信息"| node_codes
node_metrics -.-> node_numerical
node_caller -.->|"请求预检"| node_api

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

### 请求生命周期（`pipeline.py`）

1. **边界校验** — `api.py` 读取四个 JSON 文件（单文件上限 8 MiB，拒绝非有限数值）；`validation.py` 依次使用 JSON Schema 与 Pydantic 模型校验每个文件。
2. **目标解析与一致性校验** — `constraints.py` 解析 `user_objective.text`；结构化约束与自由文本必须解析为完全相同的规范目标与限制条件。
3. **归一化处理** — `normalization.py` 锁定标的池、基于持仓与现金重算权重并检查数据时效性；`numerical.py` 推导缺失的相关性/Beta 值并校验协方差矩阵。
4. **可行性分析** — `feasibility.py` 通过解析方法证明约束矛盾；若不可行，由 `relaxation.py` 构建最小松弛建议。
5. **连续优化** — `optimization.py` 求解包含显式现金腿的凸优化问题，得出连续目标权重。
6. **整手离散分配** — `discrete.py` 求解混合整数规划，计入费用、每手股数、现金预算、前五大持仓上限及交易笔数约束。
7. **复核与修复** — `verification.py` 根据取整后的股数重建持仓并重新评估每项约束；若存在违约，最多尝试一次有界收紧修复。
8. **综合评估** — `metrics.py`、`gains.py` 与 `execution.py` 基于验证通过的取整持仓，计算调仓前后风险指标、批次级已实现盈亏及执行指令。
9. **序列化输出** — `serialization.py` 组装响应信封并依据输出 Schema 进行校验；`api.py` 将 JSON 写入 `stdout`，并向 `stderr` 输出各阶段的结构化日志记录。

### 状态码说明

| 状态 | 含义 |
|---|---|
| `OK` | 已生成完整再平衡方案，且所有硬性约束在整手取整后均通过校验 |
| `INPUT_ERROR` | 输入格式错误、存在歧义、不受支持或自相矛盾 |
| `INFEASIBLE` | 在当前数据下硬性约束无法同时满足；响应附带最小松弛建议 |
| `DATA_INSUFFICIENT` | 缺失所请求目标或约束必需的风险输入或行情数据 |
| `OPTIMIZATION_FAILED` | 输入有效，但求解器执行失败或未收敛 |
| `NUMERICAL_ERROR` | 出现非有限数值或无效的风险矩阵 |
| `OUTPUT_VALIDATION_FAILED` | 组装后的响应未能通过已发布的输出契约校验 |

进程退出码 `0` 表示已输出符合契约的 JSON 文档（无论业务状态为何）；退出码 `2` 表示仅能输出静态兜底文档，或命令行参数格式错误。

### 核心设计不变量

- **确定性金融计算，隔离自然语言层：** 仅强类型约束可进入优化器；文字版方案说明完全由计算结果生成，无法反向影响任何数值。
- **取整后股数为唯一权威基准：** 所有风险指标、合规校验、已实现盈亏及执行计划均基于最终股数与调仓后现金推导。
- **默认拒绝（Fail-Closed）：** 任何歧义、不可行或数据缺失均会返回明确的错误状态，绝不静默放宽约束或猜测数值。
- **显式假设记录：** 零成本默认项、推导出的风险输入及数据时效性判断均会透明地记录在 `assumptions` 字段中。
- **稳定契约：** 六份版本化 JSON Schema 随包内置；根目录下的 `schemas/` 为字节级一致的审阅镜像，并由自动化测试持续校验。

---

## 项目结构

```text
.
├── src/portfolio_rebalancer/
│   ├── api.py                  # CLI 边界：参数解析、8 MiB 限制、stdout JSON、stderr 日志、--check-only
│   ├── pipeline.py             # 阶段编排、失败到状态的映射、预检入口
│   ├── validation.py           # JSON Schema 2020-12 + Pydantic 边界校验
│   ├── models.py               # 边界与内部强类型数据模型
│   ├── constraint_rules.py     # 结构化约束的跨字段规则总表
│   ├── constraints.py          # 封闭语法目标解析器与规范约束形式
│   ├── normalization.py        # 标的池确定、权重重算、数据时效性与假设记录
│   ├── numerical.py            # 相关性/协方差校验及基于收益率序列的推导
│   ├── feasibility.py          # 求解器调用前的解析矛盾校验
│   ├── relaxation.py           # 不可行请求的最小松弛搜索
│   ├── optimization.py         # 连续凸优化（CVXPY / PyPortfolioOpt 适配器）
│   ├── discrete.py             # 基于 SciPy HiGHS 混合整数规划的整手分配
│   ├── verification.py         # 基于取整股数的调仓后复核及单次有界修复
│   ├── metrics.py              # 调仓前后风险指标、行业敞口及六大因子暴露
│   ├── gains.py                # 先进先出（FIFO）批次级已实现盈亏（港股仅供参考）
│   ├── execution.py            # 下单顺序、流动性标记及订单类型建议
│   ├── money.py                # Decimal 货币与权重原语
│   ├── serialization.py        # 响应组装与输出 Schema 校验
│   ├── codes.py                # 封闭的诊断错误码枚举
│   ├── logging_config.py       # 输出至 stderr 的无敏感值结构化 JSON 日志
│   ├── py.typed                # PEP 561 类型标记（严格 mypy 模式）
│   └── schemas/                # 内置 JSON Schema：4 个输入、响应及预检报告
├── schemas/                    # 由 scripts/sync_schemas.py 生成的审阅镜像（字节级一致）
├── examples/
│   ├── valid_minimal/          # → OK
│   ├── invalid_input/          # → INPUT_ERROR（另含 4 种非法变体）
│   ├── infeasible_constraints/ # → INFEASIBLE（附带松弛建议）
│   ├── insufficient_data/      # → DATA_INSUFFICIENT
│   └── README.md               # 真实数据导出与香港费率规范的合规指南
├── tests/
│   ├── unit/                   # 语法、数值、可行性、优化、分配、指标与日志单元测试
│   ├── integration/            # 端到端示例集成测试
│   ├── regression/             # 每个已修复缺陷对应一个具名回归测试
│   ├── packaging/              # Wheel 与源码分发包内容校验
│   └── golden/                 # 锁定的完整基准响应，覆盖各类结果
├── scripts/
│   ├── sync_schemas.py         # 从内置包重新同步根目录 schemas/
│   └── check_reproducibility.py# 全新虚拟环境、锁定安装、pip check、Ruff、mypy 严格模式、pytest
├── pyproject.toml              # 锁定依赖、工具配置及命令行脚本入口
├── uv.lock                     # 锁定的依赖图谱
├── LICENSE                     # MIT 许可证
└── README.md
```

---

## 快速开始

### 环境要求

- **Python 3.12–3.14**
- **[uv](https://docs.astral.sh/uv/)**（依赖与虚拟环境管理工具）
- **无需 API Key、无需 `.env` 文件，也无需联网。** CLI 仅读取命令行传入的四个 JSON 文件，`src/` 中不读取任何环境变量。

### 安装

```bash
git clone https://github.com/tonyxianyuan/Conversational-Portfolio-Rebalancer-HK.git
cd Conversational-Portfolio-Rebalancer-HK
uv sync --locked
```

### 运行再平衡请求

```bash
uv run rebalance \
  examples/valid_minimal/portfolio_state.json \
  examples/valid_minimal/market_data.json \
  examples/valid_minimal/user_objective.json \
  examples/valid_minimal/calculation_config.json
```

JSON 响应将输出至 `stdout`，结构化日志将输出至 `stderr`。

### 仅校验输入文件而不求解（`--check-only`）

```bash
uv run rebalance --check-only \
  examples/valid_minimal/portfolio_state.json \
  examples/valid_minimal/market_data.json \
  examples/valid_minimal/user_objective.json \
  examples/valid_minimal/calculation_config.json
```

该命令会输出符合 `check_report.schema.json` 的 `check_report`（`mode: "check_only"`，`proposed_trades` 恒为空数组 `[]`），覆盖 Schema 校验、归一化及风险输入推导，不执行目标解析与可行性检查。

### 运行其他示例场景

```bash
# INFEASIBLE：硬性约束相互矛盾，返回最小松弛建议
uv run rebalance \
  examples/infeasible_constraints/portfolio_state.json \
  examples/infeasible_constraints/market_data.json \
  examples/infeasible_constraints/user_objective.json \
  examples/infeasible_constraints/calculation_config.json

# DATA_INSUFFICIENT：请求波动率目标但未提供波动率数据
uv run rebalance \
  examples/insufficient_data/portfolio_state.json \
  examples/insufficient_data/market_data.json \
  examples/insufficient_data/user_objective.json \
  examples/insufficient_data/calculation_config.json
```

### 构建并安装为 Wheel 包

```bash
uv build
uv pip install dist/portfolio_rebalancer-0.1.0-py3-none-any.whl
rebalance <portfolio_state.json> <market_data.json> <user_objective.json> <calculation_config.json>
```

### 开发与质量检查

```bash
uv run ruff check src tests scripts
uv run mypy src tests                                  # 严格模式
uv run pytest                                          # 单元、集成、回归、打包及基准测试
uv run python scripts/check_reproducibility.py         # 纯净锁定环境下的全量检查套件
```

---

## 工程权衡与演进路线

| 领域 | 当前实现 | 接受的权衡 | 规划方向 |
|---|---|---|---|
| 自然语言理解 | 支持 19 种约束类型与 5 种目标的确定性封闭语法；其余表述均返回 `INPUT_ERROR` | 不支持同义改写或模糊措辞；表达必须符合语法规范 | 引入厂商无关的 LLM 解析适配器，将其隔离在现有解析边界之后并输出相同的规范约束类型，保持底层校验与金融引擎完全不变 |
| 优化求解 | CVXPY 凸优化模型配合零间隙 MILP 取整阶段；求解前先做解析可行性证明 | 仅支持凸目标函数；非凸偏好须表达为硬性约束 | 扩展更多求解器支持的约束形式及灵敏度诊断（如紧约束的影子成本），同时保持确定性保证 |
| 组合与行情数据 | 四份版本化静态 JSON 文档；复权价格、每手股数、行业、因子及收益率序列由调用方提供 | 无实时行情接入或 Excel 直接导入；调用方须按 `examples/README.md` 准备文件 | 开发数据接入适配器（行情 API、CSV/Excel 导出），生成相同的四份契约文件，复用现有校验器 |
| 税务与执行 | FIFO 批次核销、参考性盈亏计算（香港无资本利得税）、调用方传入法定费率表、流动性标记、`LIMIT` 建议及先卖后买顺序 | 设计上不做税务建模；无限价定价策略；无券商连接 | 按需扩展特定司法管辖区的税务模块、可配置的限价策略，以及置于显式人工审批门控之后的券商执行接口 |
| 研究与验证 | 793 项测试覆盖单元、集成、回归、打包及基准套件；支持锁定环境的可复现性校验 | 示例数据为合成说明数据，不构成实盘业绩证明 | 构建滚动回测（walk-forward）引擎，在真实交易成本与整手约束下评估再平衡策略表现 |
| AI 工程实践 | 版本化 JSON Schema、确定性测试与锁定构建共同构成可执行规范 | 前期校验与测试投入高于常规原型项目 | 在未来引入 LLM 前端交互层时，继续以现有契约作为可执行规范 |

### 已知局限（相关场景下会在响应中显式披露）

- **无税务建模：** 香港对股票处置不征收资本利得税；系统不估算税额，也不会将其报告为零。`realized_gain_loss_summary` 仅供参考，成交额为毛成交名义金额，且不输出任何 `estimated_tax_*` 字段。
- **调用方提供费率：** 任何费率均无内置默认值；省略 `transaction_costs` 将显式记录零成本假设。
- **风险输入推导：** 缺失的相关性矩阵与 Beta 仅从 `return_series` 的完整行中推导（两行数据仅为数学可推导下限，不代表统计学显著性）；推导出的 Beta 若超出 `[-10, 10]` 区间将被直接拒绝而非截断。
- **短收益率序列：** 索提诺比率与最大回撤的参考价值取决于传入的历史收益率长度；内置示例仅包含 4 个交易日的数据，因此其输出比率在算术上精确，但仅作统计演示，不构成业绩依据。
- **固定流动性阈值与无定价策略：** 成交量占 20 日日均成交量 10% 的阈值为公开披露的策略常量；所有订单建议均默认为 `LIMIT` 且限价为 `null`。
- **有界松弛搜索：** 搜索范围涵盖单约束调整与双约束组合，不涉及更大规模组合；若单约束或双约束调整均无法消除全部冲突，系统将如实说明且不提出具体数值。
- **预检不代表可行方案：** `--check-only` 通过仅代表数据格式与归一化合法，并不保证投资目标能够成功解析或存在可行的再平衡方案。
- **不适用美股洗售（Wash-Sale）规则：** 引擎专注于以港元计价的香港纯多头股票市场；不支持卖空、杠杆、衍生品及多币种组合。
- **示例基准说明：** 仓库开发测试中存在一份手写的说明性响应，但不会随 Wheel 或源码分发包发布。该文件并非实跑结果；所有运行时输出均通过真实引擎运行捕获的基准文件（golden files）进行锁定验证。

---

## 免责声明

本项目仅供**教育与研究用途**。它是一款基于调用方提供的数据生成可审阅方案的决策支持工具，不构成任何投资、法律、税务或会计建议；本项目并非持牌投资顾问或受监管机构，也不管理任何资金。系统不会拉取实时行情、不会连接任何券商，也不会执行任何交易订单。本项目不对任何投资表现作出承诺或暗示，所有输出结果在采取任何行动前均须经过合格专业人士的审核。

---

## 许可证与文档

本项目采用 [MIT 许可证](LICENSE) 开源。运行时依赖包含采用 Apache-2.0 许可证的第三方软件包（如 `cvxpy`、`osqp` 与 `clarabel`），它们作为独立的第三方分发包安装。本仓库发布的 Wheel 与源码分发包未打包或内嵌上述项目的任何二进制文件或源代码，因此当前产物中不重新分发 Apache-2.0 NOTICE 文件。若未来任何发行产物打包、内置或分发基于上述项目构建的二进制文件，必须按要求附带其 Apache-2.0 NOTICE 与归属声明，并在发布前重新核查该条件。

- [`examples/README.md`](examples/README.md) — 示例指南与真实数据合规说明
"""The client paragraph must state what §4.9 asks for, and nothing untrue.

The golden pins the wording for one book; these tests pin the rules the wording
follows, on books the shipped fixture does not produce - no trades, no analysis,
a single sector, and a move too small to print.
"""

from decimal import Decimal

from portfolio_rebalancer.discrete import Trade
from portfolio_rebalancer.metrics import (
    Analysis,
    FactorReport,
    MetricComparison,
    MetricsReport,
    SectorReport,
    SectorRow,
)
from portfolio_rebalancer.models import ConstraintUnit, Rounding
from portfolio_rebalancer.serialization import _ok_rationale
from portfolio_rebalancer.verification import Check, ComplianceReport

ROUNDING = Rounding(money_decimals=2, weight_decimals=6, metric_decimals=6)


def _sell() -> Trade:
    return Trade(
        ticker="CCC",
        action="SELL",
        share_count=1500,
        notional_hkd=Decimal("120000"),
        percent_of_portfolio_delta=Decimal("-0.585366"),
    )


def _report(count: int = 2) -> ComplianceReport:
    return ComplianceReport(
        checks=tuple(
            Check(
                constraint_id=f"C{index}",
                description="a stated limit",
                result="PASS",
                post_trade_value=Decimal("0.1"),
                limit=Decimal("0.5"),
                buffer=Decimal("0.4"),
                unit=ConstraintUnit.DECIMAL,
                evidence="re-derived from the rounded shares",
            )
            for index in range(1, count + 1)
        )
    )


def _sector(name: str, pre: float, post: float) -> SectorRow:
    return SectorRow(
        sector=name,
        pre=pre,
        post=post,
        benchmark=None,
        pre_delta_vs_benchmark=None,
        post_delta_vs_benchmark=None,
        delta=post - pre,
    )


def _analysis(
    *,
    volatility: tuple[float | None, float | None] | None = (0.12, 0.14),
    sectors: tuple[SectorRow, ...] = (),
) -> Analysis:
    values = {}
    if volatility is not None:
        pre, post = volatility
        values["volatility"] = MetricComparison(
            pre=pre,
            post=post,
            delta=None if pre is None or post is None else post - pre,
            unit="DECIMAL",
            method="a method",
        )
    return Analysis(
        metrics=MetricsReport(values=values, diagnostics=()),
        sectors=SectorReport(rows=sectors, diagnostics=()),
        factors=FactorReport(rows={}, diagnostics=()),
        diagnostics=(),
    )


def test_the_paragraph_names_the_objective_it_solved() -> None:
    text = _ok_rationale(
        (),
        _report(),
        analysis=_analysis(),
        rounding=ROUNDING,
        objective="MAXIMIZE_SHARPE",
    )

    assert text.startswith("The stated objective is MAXIMIZE_SHARPE.")


def test_an_objective_is_omitted_rather_than_left_blank() -> None:
    text = _ok_rationale((), _report(), analysis=_analysis(), rounding=ROUNDING)

    assert not text.startswith("The stated objective is .")
    assert "The stated objective" not in text


def test_no_trades_says_so_and_still_states_compliance() -> None:
    text = _ok_rationale((), _report(3), analysis=_analysis(), rounding=ROUNDING)

    assert "No trade improves the post-trade book" in text
    assert "all 3 stated limit(s)" in text
    # Nothing was bought or sold, so nothing may be described as sized.
    assert "BUY" not in text
    assert "SELL" not in text


def test_the_lot_rule_is_stated_without_claiming_every_instruction_is_lots() -> None:
    # discrete.py: a BUY is whole board lots, a SELL may also clear the odd lot
    # the position already carries. "Each instruction is a whole number of board
    # lots" is therefore false for an odd-lot sale.
    text = _ok_rationale(
        (_sell(),),
        _report(),
        analysis=_analysis(),
        rounding=ROUNDING,
    )

    assert "whole number of board lots" not in text
    assert "odd lot" in text


def test_without_an_analysis_the_paragraph_omits_the_exposure_clause() -> None:
    text = _ok_rationale((), _report(), analysis=None, rounding=ROUNDING)

    assert "volatility" not in text
    assert "sector move" not in text
    assert "Hong Kong does not tax capital gains" in text


def test_a_volatility_move_is_named_with_the_published_figures() -> None:
    text = _ok_rationale(
        (),
        _report(),
        analysis=_analysis(volatility=(0.121592, 0.13864)),
        rounding=ROUNDING,
    )

    assert "derived annual volatility rises from 12.16% to 13.86%" in text


def test_a_move_too_small_to_print_is_not_announced() -> None:
    # 0.121592 to 0.121604 differs at six decimal places but is 12.16% both
    # times. Deciding at the decimal precision while printing percentages
    # produced "rises from 12.16% to 12.16%".
    text = _ok_rationale(
        (),
        _report(),
        analysis=_analysis(volatility=(0.121592, 0.121604)),
        rounding=ROUNDING,
    )

    assert "rises" not in text
    assert "falls" not in text
    assert "unchanged at the precision this sentence prints" in text


def test_a_volatility_the_response_withholds_is_not_called_unchanged() -> None:
    # A missing covariance publishes volatility as null beside a warning. Calling
    # that "unchanged" would tell the client the risk held steady when the
    # response says nothing was measured at all.
    text = _ok_rationale(
        (),
        _report(),
        analysis=_analysis(volatility=(None, None)),
        rounding=ROUNDING,
    )

    assert "unchanged" not in text
    assert "volatility" not in text


def test_only_the_measured_column_is_named_as_unchanged() -> None:
    # Sectors were measured and did not move; volatility was not measured. The
    # sentence names the sector mix alone.
    text = _ok_rationale(
        (),
        _report(),
        analysis=_analysis(
            volatility=(None, None),
            sectors=(_sector("Financials", 0.4, 0.4),),
        ),
        rounding=ROUNDING,
    )

    assert "the sector mix is unchanged" in text
    assert "volatility" not in text


def test_a_sector_that_does_not_print_a_move_is_not_named() -> None:
    # Same trap on the sector side: 0.390244 to 0.390203 is 39.02% both times.
    text = _ok_rationale(
        (),
        _report(),
        analysis=_analysis(
            volatility=None,
            sectors=(_sector("Financials", 0.390244, 0.390203),),
        ),
        rounding=ROUNDING,
    )

    assert "largest sector move" not in text
    assert "unchanged at the precision this sentence prints" in text


def test_both_columns_unchanged_reads_as_a_plural() -> None:
    # Volatility was measured and held, and the sector mix was measured and
    # held, so both are named and the verb agrees with the list.
    text = _ok_rationale(
        (),
        _report(),
        analysis=_analysis(
            volatility=(0.12, 0.12),
            sectors=(_sector("Financials", 0.4, 0.4),),
        ),
        rounding=ROUNDING,
    )

    assert (
        "derived annual volatility and the sector mix are unchanged at the "
        "precision this sentence prints" in text
    )


def test_an_analysis_without_a_volatility_key_says_nothing_about_it() -> None:
    # The live envelope always carries the key, but the clause must key off the
    # measurement rather than off the map being populated.
    analysis = _analysis(volatility=None, sectors=())
    assert "volatility" not in analysis.metrics.values

    text = _ok_rationale((), _report(), analysis=analysis, rounding=ROUNDING)

    assert "volatility" not in text
    assert "unchanged" not in text


def test_a_sector_move_across_zero_is_ranked_by_its_size() -> None:
    # -1.00% to 1.00% is a 2.00-point move; ranking on the signed difference
    # would call it zero.
    text = _ok_rationale(
        (),
        _report(),
        analysis=_analysis(
            volatility=None,
            sectors=(
                _sector("Neg", -0.01, 0.01),
                _sector("Flat", 0.10, 0.11),
            ),
        ),
        rounding=ROUNDING,
    )

    assert "the largest sector move is Neg from -1.00% to 1.00% of value" in text


def test_a_tie_after_printing_goes_to_the_first_sector_by_name() -> None:
    # 0.1001 to 0.1203 and 0.0 to 0.0202 are both a 2.02-point move once
    # printed; ranking the raw weights would pick Zeta while the sentence showed
    # two equal moves.
    text = _ok_rationale(
        (),
        _report(),
        analysis=_analysis(
            volatility=None,
            sectors=(
                _sector("Zeta", 0.0, 0.0202),
                _sector("Alpha", 0.1001, 0.1203),
            ),
        ),
        rounding=ROUNDING,
    )

    assert "the largest sector move is Alpha" in text


def test_the_largest_sector_move_is_the_largest_after_printing() -> None:
    text = _ok_rationale(
        (),
        _report(),
        analysis=_analysis(
            volatility=None,
            sectors=(
                _sector("Technology", 0.073171, 0.439385),
                _sector("Financials", 0.390244, 0.0),
            ),
        ),
        rounding=ROUNDING,
    )

    # 39.02 points against 36.62 points.
    assert "the largest sector move is Financials from 39.02% to 0.00% of value" in (
        text
    )


def test_the_paragraph_always_refuses_performance_and_keeps_the_human() -> None:
    text = _ok_rationale((), _report(), analysis=_analysis(), rounding=ROUNDING)

    assert "no performance is promised" in text
    assert "a human must review the list" in text
    assert "no order was sent" in text

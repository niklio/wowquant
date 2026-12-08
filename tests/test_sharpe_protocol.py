import pytest

from wowquant.sharpe_protocol import prospective_sharpe_protocol


def test_prospective_sharpe_protocol_precommits_optional_stopping_guards():
    protocol=prospective_sharpe_protocol()

    assert protocol["automatic_promotion"] is False
    assert protocol["interim_complete_days"]==21
    assert protocol["interim_can_promote"] is False
    assert protocol["promotion_checkpoints_complete_days"]==[42,84]
    assert protocol["continuous_peeking_allowed"] is False
    assert sum(protocol["checkpoint_alpha_spending"].values())==pytest.approx(
        protocol["overall_one_sided_alpha"]
    )
    assert protocol["minimum_active_days_by_checkpoint"]=={
        "42":25,
        "84":50,
    }
    bootstrap=protocol["bootstrap_specification"]
    assert bootstrap["resamples"]==9999
    assert bootstrap["seed"]==73129
    assert bootstrap["paired_common_draws"] is True
    assert bootstrap["circular_blocks"] is True


def test_prospective_sharpe_protocol_keeps_turnover_out_of_primary_objective():
    protocol=prospective_sharpe_protocol()
    tie=protocol["turnover_tie_breaker"]

    assert "sharpe" in protocol["primary_selection_metric"]
    assert tie["metric"]=="verified_cash_turnover_fraction"
    assert tie["minimum_turnover_floor"] is None
    assert tie["can_override_inferior_sharpe"] is False
    assert tie["can_promote_against_champion"] is False
    assert tie["one_challenger_statistical_tie_action"]=="retain_champion"
    assert protocol["same_live_nav_required"] is True
    assert protocol["calendar_zero_return_days_remain_in_sharpe"] is True
    assert protocol["return_scope"]=="new_decision_tickets_only"
    assert protocol["inherited_holdings_pnl_in_scored_return"] is False


def test_prospective_sharpe_protocol_returns_independent_objects():
    first=prospective_sharpe_protocol()
    second=prospective_sharpe_protocol()

    first["promotion_checkpoints_complete_days"].append(126)
    first["turnover_tie_breaker"]["metric"]="modeled_turnover"

    assert second["promotion_checkpoints_complete_days"]==[42,84]
    assert second["turnover_tie_breaker"]["metric"]==(
        "verified_cash_turnover_fraction"
    )

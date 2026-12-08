"""Frozen governance for the prospective Champion/Challenger Sharpe test.

The current forward scorer does not promote portfolio policies.  This module
therefore describes the precommitted experiment boundary; it is serialized
with a challenger policy so changing the test restarts its evidence namespace.
"""


def prospective_sharpe_protocol():
    """Return a fresh JSON-serializable copy of the frozen promotion rules."""
    return {
        "schema":"wowquant-paired-sharpe-promotion-v1",
        "automatic_promotion":False,
        "primary_selection_metric":(
            "paired_selection_adjusted_out_of_sample_daily_sharpe"
        ),
        "return_basis":(
            "new-decision ticket daily net P&L divided by the same live "
            "opening NAV for Champion and Challenger"
        ),
        "return_scope":"new_decision_tickets_only",
        "inherited_holdings_pnl_in_scored_return":False,
        "inherited_state_role":(
            "the same live holdings and pending outputs constrain both "
            "selectors, but their legacy P&L is excluded from both paired "
            "returns"
        ),
        "same_live_nav_required":True,
        "calendar_zero_return_days_remain_in_sharpe":True,
        "interim_complete_days":21,
        "interim_can_promote":False,
        "interim_scope":[
            "collector_data_quality",
            "nonbinding_futility",
        ],
        "promotion_checkpoints_complete_days":[42,84],
        "continuous_peeking_allowed":False,
        "after_final_checkpoint":(
            "freeze the result; any later evaluation requires a new policy "
            "and experiment ID"
        ),
        "overall_one_sided_alpha":0.05,
        "checkpoint_alpha_spending":{
            "42":0.025,
            "84":0.025,
        },
        "paired_inference":(
            "paired circular moving-block basic bootstrap with a simultaneous "
            "max-statistic over the frozen policy family"
        ),
        "bootstrap_specification":{
            "resamples":9999,
            "rng":"numpy.random.default_rng",
            "seed":73129,
            "block_length_rule":"max(1, ceil(n_complete_days ** (1/3)))",
            "paired_common_draws":True,
            "circular_blocks":True,
            "delta_sharpe_lower_bound":(
                "observed_delta_sharpe minus the checkpoint 1-alpha "
                "quantile of the simultaneous maximum centered bootstrap "
                "delta-Sharpe error across the frozen challenger family"
            ),
            "absolute_sharpe_lower_bound":(
                "observed_challenger_sharpe minus the checkpoint 1-alpha "
                "quantile of its centered bootstrap Sharpe error"
            ),
        },
        "minimum_active_days_by_checkpoint":{
            "42":25,
            "84":50,
        },
        "active_day_definition":(
            "a fully matured policy day with positive verified cash turnover"
        ),
        "promotion_requirements":[
            "checkpoint-specific paired Challenger-minus-Champion Sharpe "
            "lower confidence bound is greater than zero",
            "checkpoint-specific absolute Challenger Sharpe lower confidence "
            "bound is greater than zero",
            "the active-day minimum is met separately by both policies",
            "Champion, Challenger and paired-difference daily returns are "
            "finite with nonzero variance",
            "all compared outcomes and required replacement-input evidence "
            "are mature and complete",
            "the predeclared CVaR and drawdown guard passes",
        ],
        "turnover_tie_breaker":{
            "metric":"verified_cash_turnover_fraction",
            "minimum_turnover_floor":None,
            "applies_only_if":(
                "multiple Challengers have each already passed every Sharpe "
                "promotion requirement and their paired Sharpe differences "
                "are statistically indistinguishable"
            ),
            "requires_comparable_risk":True,
            "can_override_inferior_sharpe":False,
            "can_promote_against_champion":False,
            "one_challenger_statistical_tie_action":"retain_champion",
        },
    }

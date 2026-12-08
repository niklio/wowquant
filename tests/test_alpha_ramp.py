from wowquant.live import prospective_alpha_control
from wowquant.store import config
from wowquant.working_inventory import WORKING_INVENTORY


def test_unvalidated_evidence_annotates_but_never_caps_or_blocks_plan():
    cfg=config()
    cfg.update(require_prospective_alpha=True)
    evidence={"passed":False,"complete_decision_blocks":0,
              "required_complete_blocks":21}
    plan=[{"cash_required":19_000,
           "cash_required_with_relist_reserve":1_000_000,
           "forecast":{}}]

    annotated,checks=prospective_alpha_control(
        evidence,plan,1_000_000,cfg
    )
    assert checks==[]
    assert annotated["execution_risk_policy"]=="unvalidated_monitoring"
    assert annotated["proposed_new_funding_gold"]==100
    assert annotated["prospective_evidence_is_execution_blocker"] is False
    assert plan[0]["forecast"]["prospective_validation_status"]=="unvalidated_monitoring"


def test_validated_or_disabled_monitoring_is_nonblocking():
    cfg=config()
    cfg.update(require_prospective_alpha=True)
    plan=[{"cash_required":1_000_000,"forecast":{}}]

    passed,checks=prospective_alpha_control({"passed":True},plan,1_000_000,cfg)
    assert checks==[] and passed["execution_risk_policy"]=="validated"
    assert plan[0]["forecast"]["prospective_validation_status"]=="validated"

    cfg["require_prospective_alpha"]=False
    disabled,checks=prospective_alpha_control({"passed":False},plan,1_000_000,cfg)
    assert checks==[] and disabled["execution_risk_policy"]=="prospective_monitoring_disabled"


def test_research_working_inventory_is_excluded_from_proposed_funding():
    cfg=config()
    plan=[
        {"strategy":"craft","cash_required":20_000,"forecast":{}},
        {"strategy":WORKING_INVENTORY,"cash_required":900_000,"forecast":{}},
    ]

    annotated,checks=prospective_alpha_control({"passed":False},plan,1_000_000,cfg)

    assert checks==[]
    assert annotated["proposed_new_funding_gold"]==2
    assert plan[1]["forecast"]["prospective_validation_status"] \
           =="working_inventory_research_only"

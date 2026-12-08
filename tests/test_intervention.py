from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from chargeback_prediction.cli import main
from chargeback_prediction.evaluation import CostModel, row_costs
from chargeback_prediction.evaluation.run import dispute_categories
from chargeback_prediction.features import build_features
from chargeback_prediction.intervention import (
    ACTIONS,
    SCORE_BANDS,
    Action,
    ActionResponse,
    CategoryMix,
    Driver,
    InterventionConfig,
    InterventionReport,
    LossKind,
    Outcome,
    PolicyName,
    RenewalTruth,
    ResponseModel,
    Scenario,
    Segment,
    action_shares_by_score,
    block_rule_actions,
    cheapest,
    default_beliefs,
    default_world,
    driver_of,
    expected_costs,
    loss_cost,
    realise,
    run_intervention,
)
from chargeback_prediction.intervention.report import (
    FIGURE,
    render_markdown,
    to_json,
    write_artifacts,
)
from chargeback_prediction.modeling import FeatureMatrix
from chargeback_prediction.reason_codes import DisputeCategory
from chargeback_prediction.synthetic import GeneratorConfig, generate, write_dataset
from chargeback_prediction.synthetic.generator import SyntheticDataset
from chargeback_prediction.synthetic.schema import Persona

COSTS = CostModel()
FRAUD, CONSUMER = DisputeCategory.FRAUD, DisputeCategory.CONSUMER
CHARGE, REMIND, STEP_UP, SKIP = (ACTIONS.index(a) for a in ACTIONS)


def _consumer(n: int) -> tuple[Segment, ...]:
    """Planner segments where every dispute is consumer-coded."""
    return (
        Segment(str(CONSUMER), CONSUMER, np.ones(n)),
        Segment(str(FRAUD), FRAUD, np.zeros(n)),
    )


# ---------------------------------------------------------------- effects


@pytest.mark.parametrize(
    ("persona", "disputed", "friendly", "expected"),
    [
        (Persona.GOOD, False, False, Driver.NONE),
        (Persona.FRAUDSTER, False, False, Driver.NONE),
        (Persona.FORGETFUL, True, True, Driver.FORGOTTEN),
        (Persona.FORGETFUL, True, False, Driver.BILLED_AFTER_CANCEL),
        (Persona.SERIAL_DISPUTER, True, True, Driver.SERIAL),
        (Persona.FRAUDSTER, True, False, Driver.STOLEN_CARD),
        (Persona.GOOD, True, False, Driver.SERVICE),
    ],
)
def test_driver_of(persona: Persona, disputed: bool, friendly: bool, expected: Driver) -> None:
    assert driver_of(persona, disputed=disputed, friendly_fraud=friendly) is expected


def test_action_response_validates() -> None:
    with pytest.raises(ValueError, match="avoid"):
        ActionResponse({"x": 1.5}, 0.0, LossKind.DECLINE, 0.0)
    with pytest.raises(ValueError, match="legit_loss"):
        ActionResponse({}, -0.1, LossKind.DECLINE, 0.0)
    with pytest.raises(ValueError, match="fee_usd"):
        ActionResponse({}, 0.0, LossKind.DECLINE, -1.0)
    with pytest.raises(KeyError, match="'y'"):
        ActionResponse({"x": 0.5}, 0.0, LossKind.DECLINE, 0.0).avoid_rate("y")


def test_scaled_caps_at_one_and_is_a_copy() -> None:
    r = ActionResponse({"a": 0.6, "b": 0.2}, 0.4, LossKind.CANCEL, 0.1)
    s = r.scaled(avoid=2.0, legit_loss=3.0)
    assert dict(s.avoid) == {"a": 1.0, "b": 0.4}
    assert s.legit_loss == 1.0
    assert r.avoid["a"] == 0.6


def test_response_model_requires_every_action_and_key() -> None:
    world = default_world()
    with pytest.raises(ValueError, match="no response for actions"):
        ResponseModel({Action.CHARGE: world[Action.CHARGE]}, ())
    with pytest.raises(ValueError, match="no avoid rate"):
        ResponseModel(world.responses, (*world.keys, "unknown"))


def test_default_models_cover_their_segments() -> None:
    world, beliefs = default_world(), default_beliefs()
    assert set(world.keys) == {str(d) for d in Driver} - {"none"}
    assert set(beliefs.keys) == {str(c) for c in DisputeCategory}
    for model in (world, beliefs):
        assert model[Action.CHARGE].legit_loss == 0.0
        assert all(v == 1.0 for v in model[Action.SKIP].avoid.values())
        assert model[Action.SKIP].fee_usd == COSTS.action_cost_usd
        assert model[Action.STEP_UP].liability_shift


def test_scenario_perturbs_only_the_named_actions() -> None:
    world = default_world()
    s = Scenario("x", remind_avoid=0.5, step_up_legit_loss=2.0).apply(world)
    assert s[Action.REMIND].avoid_rate("forgotten") == pytest.approx(0.275)
    assert s[Action.REMIND].legit_loss == world[Action.REMIND].legit_loss
    assert s[Action.STEP_UP].legit_loss == pytest.approx(0.30)
    assert s[Action.SKIP] == world[Action.SKIP]


def test_loss_cost_kinds() -> None:
    a = np.array([10.0, 100.0])
    np.testing.assert_allclose(loss_cost(LossKind.DECLINE, a, COSTS), COSTS.false_decline_cost(a))
    np.testing.assert_allclose(
        loss_cost(LossKind.CANCEL, a, COSTS), a * 0.8 + COSTS.customer_lifetime_value_usd
    )


# ----------------------------------------------------------------- policy


def test_expected_costs_by_hand() -> None:
    beliefs = default_beliefs()
    p, a = np.array([0.2]), np.array([100.0])
    segments = (
        Segment("consumer", CONSUMER, np.array([0.75])),
        Segment("fraud", FRAUD, np.array([0.25])),
    )
    got = expected_costs(beliefs, p, a, segments, COSTS)[0]
    cb = 100 * 0.75 + 25 + 20  # unrecovered amount + fee + handling
    fd = 100 * 0.8 + 0.15 * 120
    cancel = 100 * 0.8 + 120
    assert got[CHARGE] == pytest.approx(0.2 * cb)
    assert got[REMIND] == pytest.approx(
        0.02 + 0.2 * (0.75 * 0.5 + 0.25 * 0.9) * cb + 0.8 * 0.01 * cancel
    )
    # Fraud-coded disputes that get through a 3DS challenge cost only the handling.
    assert got[STEP_UP] == pytest.approx(
        0.15 + 0.2 * (0.75 * 0.5 * cb + 0.25 * 0.5 * 20) + 0.8 * 0.15 * fd
    )
    assert got[SKIP] == pytest.approx(0.10 + 0.8 * fd)


def test_expected_costs_validates() -> None:
    m = default_beliefs()
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        expected_costs(m, [1.2], [10.0], _consumer(1), COSTS)
    with pytest.raises(ValueError, match="equal length"):
        expected_costs(m, [0.1, 0.2], [10.0], _consumer(2), COSTS)
    with pytest.raises(ValueError, match="one entry per row"):
        expected_costs(m, [0.1], [10.0], _consumer(2), COSTS)


def test_planner_moves_from_charge_to_remind_to_skip_as_risk_rises() -> None:
    p = np.linspace(0, 1, 201)
    a = np.full(p.size, 149.99)
    chosen = cheapest(expected_costs(default_beliefs(), p, a, _consumer(p.size), COSTS))
    assert chosen[0] == CHARGE
    assert chosen[-1] == SKIP
    assert REMIND in chosen
    # Monotone: once the policy escalates it never steps back down.
    assert (np.diff(chosen) >= 0).all()


def test_with_only_charge_and_skip_the_planner_is_the_block_rule() -> None:
    rng = np.random.default_rng(0)
    p, a = rng.uniform(0, 1, 500), rng.choice([9.99, 149.99], 500)
    costs = expected_costs(default_beliefs(), p, a, _consumer(500), COSTS)
    two = cheapest(costs, allowed=(Action.CHARGE, Action.SKIP))
    np.testing.assert_array_equal(two, block_rule_actions(p, a, COSTS))


def test_cheapest_ties_go_to_the_earlier_action() -> None:
    assert cheapest(np.zeros((3, len(ACTIONS)))).tolist() == [CHARGE] * 3
    with pytest.raises(ValueError, match="at least one"):
        cheapest(np.zeros((1, 4)), allowed=())


def test_category_mix_bins_shrink_and_sum_to_one() -> None:
    scores = np.array([0.01] * 10 + [0.5] * 10)
    cats = ["consumer"] * 10 + ["fraud"] * 10
    mix = CategoryMix.fit(scores, cats, n_bins=2, prior_strength=0.0)
    np.testing.assert_allclose(mix.shares, [[1.0, 0.0], [0.0, 1.0]])
    shrunk = CategoryMix.fit(scores, cats, n_bins=2, prior_strength=10.0)
    np.testing.assert_allclose(shrunk.shares, [[0.75, 0.25], [0.25, 0.75]])
    w = shrunk.weights([0.0, 0.9])
    np.testing.assert_allclose(w[CONSUMER] + w[FRAUD], 1.0)
    assert w[CONSUMER][0] > w[CONSUMER][1]
    assert shrunk.bin_labels() == ("< 25.5%", "≥ 25.5%")
    assert len(shrunk.segments([0.1, 0.2])) == 2


def test_category_mix_validates() -> None:
    with pytest.raises(ValueError, match="at least one"):
        CategoryMix.fit([], [])
    with pytest.raises(ValueError, match="one category per score"):
        CategoryMix.fit([0.1], [])
    with pytest.raises(ValueError, match="n_bins"):
        CategoryMix.fit([0.1], ["fraud"], n_bins=0)


# --------------------------------------------------------------- simulate


def _truth(*rows: tuple[Driver, DisputeCategory | None]) -> RenewalTruth:
    return RenewalTruth(tuple(d for d, _ in rows), tuple(c for _, c in rows))


def test_truth_rejects_inconsistent_rows() -> None:
    with pytest.raises(ValueError, match="if and only if"):
        _truth((Driver.NONE, FRAUD))
    with pytest.raises(ValueError, match="align"):
        RenewalTruth((Driver.NONE,), ())


def test_realise_prices_every_outcome() -> None:
    world = default_world()
    truth = _truth(
        (Driver.NONE, None),
        (Driver.NONE, None),
        (Driver.FORGOTTEN, CONSUMER),
        (Driver.FORGOTTEN, CONSUMER),
        (Driver.SERIAL, FRAUD),
        (Driver.SERIAL, FRAUD),
    )
    a = np.full(6, 100.0)
    actions = np.array([REMIND, STEP_UP, REMIND, REMIND, STEP_UP, CHARGE])
    u = np.array([0.005, 0.5, 0.5, 0.6, 0.5, 0.0])
    r = realise(world, actions, truth, a, u, COSTS)
    cb = float(COSTS.chargeback_cost(100.0))
    assert r.outcomes == (
        Outcome.LOST,  # u < 1% reminder-induced cancellation
        Outcome.PAID,
        Outcome.AVOIDED,  # u < 55%: the forgetful customer cancels instead
        Outcome.DISPUTED,
        Outcome.SHIFTED,  # fraud-coded dispute after 3DS: issuer's liability
        Outcome.DISPUTED,
    )
    np.testing.assert_allclose(r.costs, [0.02 + 80 + 120, 0.15, 0.02, 0.02 + cb, 0.15 + 20, cb])
    assert r.action_counts() == {"charge": 1, "remind": 3, "step_up": 2, "skip": 0}
    assert r.outcome_counts()["disputed"] == 2


def test_charge_and_skip_match_the_evaluation_cost_model() -> None:
    """``realise`` agrees with ``cbp evaluate`` row costs for the two actions they share."""
    rng = np.random.default_rng(1)
    n = 300
    pool = (Driver.NONE, Driver.FORGOTTEN, Driver.STOLEN_CARD)
    drivers = [pool[k] for k in rng.choice(3, n, p=[0.9, 0.05, 0.05])]
    category = {Driver.NONE: None, Driver.FORGOTTEN: CONSUMER, Driver.STOLEN_CARD: FRAUD}
    truth = RenewalTruth(tuple(drivers), tuple(category[d] for d in drivers))
    a = rng.choice([9.99, 149.99], n)
    blocked = rng.random(n) < 0.3
    acts = np.where(blocked, SKIP, CHARGE)
    got = realise(default_world(), acts, truth, a, rng.random(n), COSTS).costs
    np.testing.assert_allclose(got, row_costs(truth.disputed, a, blocked, COSTS))


def test_common_random_numbers_make_avoidance_monotone() -> None:
    """A more effective reminder avoids a superset of the disputes a weaker one does."""
    n = 2_000
    truth = _truth(*[(Driver.FORGOTTEN, CONSUMER)] * n)
    u = np.random.default_rng(2).random(n)
    world = default_world()
    weak = Scenario("w", remind_avoid=0.5).apply(world)
    acts = np.full(n, REMIND)
    strong_out = realise(world, acts, truth, np.full(n, 10.0), u, COSTS).outcomes
    weak_out = realise(weak, acts, truth, np.full(n, 10.0), u, COSTS).outcomes
    for s, w in zip(strong_out, weak_out, strict=True):
        assert s is Outcome.AVOIDED or w is not Outcome.AVOIDED
    assert sum(o is Outcome.AVOIDED for o in strong_out) / n == pytest.approx(0.55, abs=0.03)


def test_oracle_segments_minimise_expected_world_cost() -> None:
    truth = _truth((Driver.NONE, None), (Driver.FORGOTTEN, CONSUMER), (Driver.STOLEN_CARD, FRAUD))
    world = default_world()
    y = truth.disputed.astype(float)
    a = np.full(3, 50.0)
    oracle = expected_costs(world, y, a, truth.oracle_segments(), COSTS)
    assert cheapest(oracle).tolist() == [CHARGE, SKIP, SKIP]
    # Any fixed action costs at least as much in expectation.
    best = oracle.min(axis=1).sum()
    assert all(best <= oracle[:, j].sum() for j in range(len(ACTIONS)))


def test_realise_validates() -> None:
    truth = _truth((Driver.NONE, None))
    with pytest.raises(ValueError, match="one entry per row"):
        realise(default_world(), [0, 0], truth, [1.0], [0.5], COSTS)
    with pytest.raises(ValueError, match="index ACTIONS"):
        realise(default_world(), [7], truth, [1.0], [0.5], COSTS)


# ------------------------------------------------------------- end to end


@pytest.fixture(scope="module")
def dataset() -> SyntheticDataset:
    # A long history so annual plans renew inside the training window too.
    return generate(GeneratorConfig(n_customers=4_000, days=900, seed=5))


@pytest.fixture(scope="module")
def report(dataset: SyntheticDataset) -> InterventionReport:
    table = build_features(dataset)
    return run_intervention(
        FeatureMatrix.from_table(table),
        dataset,
        dispute_categories(table),
        InterventionConfig(n_resamples=100),
    )


def test_report_accounts_for_every_renewal(report: InterventionReport) -> None:
    n = report.n_test_renewals
    assert set(report.policies) == set(PolicyName)
    for result in report.policies.values():
        assert sum(result.realised.action_counts().values()) == n
        assert sum(result.realised.outcome_counts().values()) == n
    charge = report[PolicyName.CHARGE_ALL]
    assert charge.realised.outcome_counts()["disputed"] == report.test_disputes
    assert charge.savings_per_1k.estimate == 0.0
    assert sum(r.n for r in report.drivers) == report.test_disputes


def test_report_matches_its_own_definitions(report: InterventionReport) -> None:
    charge, policy = report[PolicyName.CHARGE_ALL], report.intervention
    saving = 1_000 * (charge.total_cost - policy.total_cost) / report.n_test_renewals
    assert policy.savings_per_1k.estimate == pytest.approx(saving)
    block = report[PolicyName.BLOCK_RULE]
    assert report.vs_block_rule.estimate == pytest.approx(
        policy.savings_per_1k.estimate - block.savings_per_1k.estimate
    )
    assert report.scenarios[0].scenario.name == "as assumed"
    assert report.scenarios[0].intervention == policy.savings_per_1k
    # Perfect foresight is a lower bound on cost for every policy.
    floor = report[PolicyName.ORACLE].total_cost
    assert all(r.total_cost >= floor for r in report.policies.values())


def test_policy_uses_reminders_and_beats_charging_everyone(report: InterventionReport) -> None:
    counts = report.intervention.realised.action_counts()
    assert counts["remind"] > 0
    assert counts["skip"] > 0
    assert report.intervention.savings_per_1k.estimate > 0
    assert report[PolicyName.STEP_UP_ALL].savings_per_1k.high < 0
    bands = action_shares_by_score(report)
    assert len(bands.labels) == len(SCORE_BANDS) - 1
    assert bands.labels[0] == "0%–0.5%"
    assert bands.counts.sum() == report.n_test_renewals
    filled = bands.counts > 0
    np.testing.assert_allclose(bands.shares[filled].sum(axis=1), 1.0)
    np.testing.assert_allclose(bands.shares[~filled], 0.0)
    # The lowest band is charged; skipping happens only at the top.
    assert bands.shares[0, CHARGE] == 1.0
    top = np.flatnonzero(filled)[-1]
    assert bands.shares[top, SKIP] > 0
    with pytest.raises(ValueError, match="increasing"):
        action_shares_by_score(report, (0.5, 0.1))


def test_price_points_cover_the_plans(report: InterventionReport) -> None:
    prices = [r.amount_usd for r in report.price_points]
    assert prices == [9.99, 14.99, 19.99, 99.99, 149.99, 199.99]
    assert sum(r.n for r in report.price_points) == report.n_test_renewals
    assert all(r.n_train > 0 for r in report.price_points)
    assert not any("No training-window renewal" in c for c in report.caveats())


def test_short_history_flags_unseen_annual_renewals() -> None:
    ds = generate(GeneratorConfig(n_customers=2_500, seed=5))
    table = build_features(ds)
    report = run_intervention(
        FeatureMatrix.from_table(table),
        ds,
        dispute_categories(table),
        InterventionConfig(n_resamples=10, scenarios=()),
    )
    assert any(r.n_train == 0 for r in report.price_points)
    assert any("$149.99" in c for c in report.caveats())


def test_config_and_input_validation(dataset: SyntheticDataset) -> None:
    with pytest.raises(ValueError, match="n_resamples"):
        InterventionConfig(n_resamples=0)
    table = build_features(dataset)
    matrix = FeatureMatrix.from_table(table)
    with pytest.raises(ValueError, match="no dispute category"):
        run_intervention(matrix, dataset, {}, InterventionConfig(n_resamples=1))
    with pytest.raises(KeyError, match="not in the dataset"):
        run_intervention(
            matrix,
            dataclasses.replace(dataset, transactions=()),
            dispute_categories(table),
            InterventionConfig(n_resamples=1),
        )


# ------------------------------------------------------------ report + CLI


def test_artifacts_render_and_round_trip(report: InterventionReport, tmp_path: Path) -> None:
    paths = write_artifacts(report, tmp_path / "out")
    assert {p.name for p in paths.values()} == {"report.md", "intervention.json", FIGURE}
    assert paths["figure"].stat().st_size > 10_000
    md = paths["report"].read_text(encoding="utf-8")
    assert report.headline() in md
    for name in PolicyName:
        assert name.label in md
    assert "## If the assumed effects are wrong" in md
    assert "Forgotten subscription (friendly fraud)" in md
    assert render_markdown(report, figure=None).count("![") == 0
    data = json.loads(paths["metrics"].read_text(encoding="utf-8"))
    assert data == to_json(report)
    assert data["test_disputes"] == report.test_disputes
    assert set(data["policies"]) == {str(n) for n in PolicyName}
    assert data["policies"]["intervention"]["savings_per_1k"]["estimate"] == pytest.approx(
        report.intervention.savings_per_1k.estimate
    )
    assert data["world"]["remind"]["avoid"]["forgotten"] == 0.55


def test_cli_intervene(
    dataset: SyntheticDataset, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data, feats, out = tmp_path / "data", tmp_path / "features.csv", tmp_path / "out"
    write_dataset(dataset, data)
    build_features(dataset).write_csv(feats)
    args = ["intervene", "--data", str(data), "--features", str(feats), "--out", str(out)]
    assert main([*args, "--resamples", "20"]) == 0
    printed = capsys.readouterr().out
    assert "Intervention policy (four actions)" in printed
    assert "wrote" in printed
    assert (out / "report.md").exists()

    with pytest.raises(SystemExit):
        main(["intervene", "--data", str(data), "--features", str(tmp_path / "missing.csv")])
    assert "not found" in capsys.readouterr().err

from __future__ import annotations

import dataclasses
import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest

from chargeback_prediction.cli import main
from chargeback_prediction.modeling.models import ModelKind
from chargeback_prediction.representment import (
    ExhibitStatus,
    Readiness,
    ResponsePacket,
    assemble_all,
)
from chargeback_prediction.synthetic import GeneratorConfig, generate, write_dataset
from chargeback_prediction.synthetic.generator import SyntheticDataset
from chargeback_prediction.winrate import (
    FEATURE_NAMES,
    Action,
    OutcomeConfig,
    Policy,
    ReasonCodeBaseline,
    RepresentmentEconomics,
    RepresentmentOutcome,
    WinRateConfig,
    WinRateModel,
    WinRateReport,
    decide,
    evaluate,
    feature_matrix,
    featurize,
    fight_mask,
    simulate_outcomes,
    time_split,
)
from chargeback_prediction.winrate.decision import evaluate_policy, hindsight_fights
from chargeback_prediction.winrate.report import (
    FIGURE,
    headline,
    render_markdown,
    to_json,
    write_artifacts,
)

CONFIG = WinRateConfig(n_resamples=100)


@pytest.fixture(scope="module")
def dataset() -> SyntheticDataset:
    return generate(GeneratorConfig(n_customers=8_000, seed=11, days=1095))


@pytest.fixture(scope="module")
def packets(dataset: SyntheticDataset) -> list[ResponsePacket]:
    return assemble_all(dataset)


@pytest.fixture(scope="module")
def outcomes(
    dataset: SyntheticDataset, packets: list[ResponsePacket]
) -> dict[str, RepresentmentOutcome]:
    return simulate_outcomes(packets, dataset.disputes, OutcomeConfig(seed=3))


# ------------------------------------------------------------------ outcomes


def test_one_outcome_per_dispute_and_observed_only_where_fought(
    packets: list[ResponsePacket], outcomes: dict[str, RepresentmentOutcome]
) -> None:
    assert set(outcomes) == {p.dispute_id for p in packets}
    for o in outcomes.values():
        assert (o.won is not None) == o.represented
        assert o.won is None or o.won == o.would_win
        assert 0.0 < o.win_probability < 1.0
        assert o.resolved_at > o.filed_at


def test_outcomes_are_deterministic_and_independent_of_order(
    dataset: SyntheticDataset,
    packets: list[ResponsePacket],
    outcomes: dict[str, RepresentmentOutcome],
) -> None:
    again = simulate_outcomes(list(reversed(packets)), dataset.disputes, OutcomeConfig(seed=3))
    assert again == outcomes
    other = simulate_outcomes(packets, dataset.disputes, OutcomeConfig(seed=4))
    assert other != outcomes


def test_adverse_facts_and_strong_evidence_move_win_probability(
    packets: list[ResponsePacket], outcomes: dict[str, RepresentmentOutcome]
) -> None:
    adverse = [outcomes[p.dispute_id].win_probability for p in packets if p.adverse]
    clean = [outcomes[p.dispute_id].win_probability for p in packets if not p.adverse]
    assert adverse
    assert clean
    assert np.mean(adverse) < 0.2 * np.mean(clean)
    ready = [
        outcomes[p.dispute_id].win_probability for p in packets if p.readiness is Readiness.READY
    ]
    weak = [
        outcomes[p.dispute_id].win_probability for p in packets if p.readiness is Readiness.WEAK
    ]
    assert np.mean(ready) > np.mean(weak)


def test_every_readiness_is_sometimes_fought(
    packets: list[ResponsePacket], outcomes: dict[str, RepresentmentOutcome]
) -> None:
    for readiness in Readiness:
        group = [outcomes[p.dispute_id] for p in packets if p.readiness is readiness]
        if len(group) >= 100:
            assert any(o.represented for o in group), readiness


def test_unknown_dispute_is_rejected(
    dataset: SyntheticDataset, packets: list[ResponsePacket]
) -> None:
    with pytest.raises(KeyError, match="unknown dispute"):
        simulate_outcomes(packets[:3], dataset.disputes[:0])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"attach_probability": 1.5},
        {"issuer_noise_sd": -1.0},
        {"min_decision_days": 0},
        {"min_decision_days": 30, "max_decision_days": 20},
        {"represent_probability": dict.fromkeys(list(Readiness)[:2], 0.5)},
        {"represent_probability": {**dict.fromkeys(Readiness, 0.5), Readiness.WEAK: 0.0}},
    ],
)
def test_outcome_config_validation(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):  # noqa: PT011 - several distinct messages, all ValueError
        OutcomeConfig(**kwargs)  # type: ignore[arg-type]


def test_outcome_record_invariants(outcomes: dict[str, RepresentmentOutcome]) -> None:
    o = next(o for o in outcomes.values() if o.represented)
    with pytest.raises(ValueError, match="exactly when"):
        dataclasses.replace(o, won=None)
    with pytest.raises(ValueError, match="potential outcome"):
        dataclasses.replace(o, won=not o.would_win)


# ------------------------------------------------------------------ features


def test_feature_layout_is_stable_and_leak_free() -> None:
    assert len(set(FEATURE_NAMES)) == len(FEATURE_NAMES)
    assert not any("friendly" in n or "persona" in n for n in FEATURE_NAMES)


def test_featurize_encodes_reason_readiness_and_exhibits(packets: list[ResponsePacket]) -> None:
    p = next(p for p in packets if p.readiness is Readiness.NEEDS_ATTACHMENTS)
    row = dict(zip(FEATURE_NAMES, featurize(p), strict=True))
    assert row[f"reason[{p.reason.key}]"] == 1.0
    assert sum(v for k, v in row.items() if k.startswith("reason[")) == 1.0
    assert sum(v for k, v in row.items() if k.startswith("readiness[")) == 1.0
    assert row["readiness[needs_attachments]"] == 1.0
    for e in p.exhibits:
        assert row[f"{e.kind}[{e.status}]"] == 1.0
    required = [e for e in p.exhibits if e.required]
    share = sum(e.status is ExhibitStatus.FOUND for e in required) / len(required)
    assert row["required_found_share"] == pytest.approx(share)


def test_feature_matrix_shapes(packets: list[ResponsePacket]) -> None:
    assert feature_matrix(packets[:7]).shape == (7, len(FEATURE_NAMES))
    assert feature_matrix([]).shape == (0, len(FEATURE_NAMES))


# --------------------------------------------------------------------- split


def test_time_split_has_no_label_leakage(
    packets: list[ResponsePacket], outcomes: dict[str, RepresentmentOutcome]
) -> None:
    split = time_split(packets, outcomes, test_fraction=0.3)
    train = [outcomes[packets[i].dispute_id] for i in split.train]
    test = [outcomes[packets[i].dispute_id] for i in split.test]
    assert train
    assert test
    assert all(o.represented and o.resolved_at < split.cutoff for o in train)
    assert all(o.filed_at >= split.cutoff for o in test)
    assert split.dropped_unresolved > 0
    assert abs(len(test) / len(packets) - 0.3) < 0.02
    assert not set(split.train) & set(split.test)


@pytest.mark.parametrize("fraction", [0.0, 1.0, -0.2])
def test_time_split_rejects_bad_fraction(
    packets: list[ResponsePacket], outcomes: dict[str, RepresentmentOutcome], fraction: float
) -> None:
    with pytest.raises(ValueError, match="test_fraction"):
        time_split(packets, outcomes, test_fraction=fraction)


def test_time_split_rejects_missing_outcome_and_tiny_input(
    packets: list[ResponsePacket], outcomes: dict[str, RepresentmentOutcome]
) -> None:
    with pytest.raises(ValueError, match="no outcome"):
        time_split(packets[:5], {})
    with pytest.raises(ValueError, match="at least one"):
        time_split([], outcomes)
    with pytest.raises(ValueError, match="two packets"):
        time_split(packets[:1], outcomes)


# --------------------------------------------------------------------- model


def _train(
    packets: list[ResponsePacket], outcomes: dict[str, RepresentmentOutcome]
) -> tuple[list[ResponsePacket], list[RepresentmentOutcome]]:
    split = time_split(packets, outcomes)
    train_p = [packets[i] for i in split.train]
    return train_p, [outcomes[p.dispute_id] for p in train_p]


@pytest.mark.parametrize("kind", list(ModelKind))
def test_model_predicts_probabilities_that_track_the_truth(
    packets: list[ResponsePacket], outcomes: dict[str, RepresentmentOutcome], kind: ModelKind
) -> None:
    train_p, train_o = _train(packets, outcomes)
    model = WinRateModel(kind).fit(train_p, train_o)
    assert model.fitted
    assert model.training_rows == len(train_p)
    split = time_split(packets, outcomes)
    test_p = [packets[i] for i in split.test]
    pred = model.predict(test_p)
    truth = np.array([outcomes[p.dispute_id].win_probability for p in test_p])
    assert pred.shape == truth.shape
    assert ((pred >= 0) & (pred <= 1)).all()
    assert np.corrcoef(pred, truth)[0, 1] > 0.5
    assert model.predict_one(test_p[0]) == pytest.approx(pred[0])
    assert model.predict([]).shape == (0,)


def test_unfitted_model_refuses() -> None:
    model = WinRateModel()
    with pytest.raises(RuntimeError, match="not fitted"):
        model.predict([])
    with pytest.raises(RuntimeError, match="not fitted"):
        model.coefficients()
    with pytest.raises(RuntimeError, match="not fitted"):
        ReasonCodeBaseline().predict([])


def test_coefficients_are_linear_only_and_sensible(
    packets: list[ResponsePacket], outcomes: dict[str, RepresentmentOutcome]
) -> None:
    train_p, train_o = _train(packets, outcomes)
    coefs = WinRateModel(ModelKind.LOGREG).fit(train_p, train_o).coefficients()
    assert set(coefs) == set(FEATURE_NAMES)
    assert coefs["adverse_facts"] < 0 < coefs["required_found_share"]
    gbm = WinRateModel(ModelKind.GBM).fit(train_p, train_o)
    with pytest.raises(TypeError, match="logistic"):
        gbm.coefficients()


def test_fit_rejects_unusable_training_sets(
    packets: list[ResponsePacket], outcomes: dict[str, RepresentmentOutcome]
) -> None:
    train_p, train_o = _train(packets, outcomes)
    with pytest.raises(ValueError, match="at least 50"):
        WinRateModel().fit(train_p[:10], train_o[:10])
    with pytest.raises(ValueError, match="same length"):
        WinRateModel().fit(train_p[:100], train_o[:99])
    one_sided = [dataclasses.replace(o, won=False, would_win=False) for o in train_o]
    with pytest.raises(ValueError, match="wins and"):
        WinRateModel().fit(train_p, one_sided)
    accepted = next(o for o in outcomes.values() if not o.represented)
    with pytest.raises(ValueError, match="represented"):
        WinRateModel().fit(train_p[:60], [*train_o[:59], accepted])


def test_reason_code_baseline_is_smoothed_toward_the_overall_rate(
    packets: list[ResponsePacket], outcomes: dict[str, RepresentmentOutcome]
) -> None:
    train_p, train_o = _train(packets, outcomes)
    raw = ReasonCodeBaseline(prior_strength=0).fit(train_p, train_o)
    smooth = ReasonCodeBaseline(prior_strength=1e6).fit(train_p, train_o)
    overall = np.mean([bool(o.won) for o in train_o])
    assert np.allclose(smooth.predict(train_p), overall, atol=1e-3)
    assert len(set(np.round(raw.predict(train_p), 6))) > 1
    with pytest.raises(ValueError, match="prior_strength"):
        ReasonCodeBaseline(prior_strength=-1)


# ------------------------------------------------------------------ decision


def test_break_even_and_decision_agree() -> None:
    econ = RepresentmentEconomics(packet_ops_cost_usd=10, representment_fee_usd=10)
    assert float(econ.break_even(100)) == pytest.approx(0.2)
    assert float(econ.break_even(10)) == pytest.approx(2.0)  # no probability makes it worth it
    just_above = decide(0.21, 10_000, econ)
    just_below = decide(0.19, 10_000, econ)
    assert just_above.action is Action.FIGHT
    assert just_above.expected_net_usd > 0
    assert just_below.action is Action.ACCEPT
    assert just_below.expected_net_usd < 0
    assert "fight" in just_above.explain()
    assert "accept" in just_below.explain()
    assert decide(1.0, 1_000, econ).action is Action.ACCEPT


def test_recovery_share_raises_the_bar() -> None:
    full = RepresentmentEconomics(recovery_share=1.0)
    partial = RepresentmentEconomics(recovery_share=0.5)
    assert float(partial.break_even(100)) == pytest.approx(2 * float(full.break_even(100)))


def test_decision_validation() -> None:
    with pytest.raises(ValueError, match="p_win"):
        decide(1.2, 1_000)
    with pytest.raises(ValueError, match="amount"):
        decide(0.5, 0)
    with pytest.raises(ValueError, match="costs"):
        RepresentmentEconomics(packet_ops_cost_usd=-1)
    with pytest.raises(ValueError, match="recovery_share"):
        RepresentmentEconomics(recovery_share=0)


def test_fight_mask_matches_scalar_decisions() -> None:
    econ = RepresentmentEconomics()
    p = np.array([0.05, 0.4, 0.9, 0.9])
    amount = np.array([500.0, 20.0, 20.0, 400.0])
    mask = fight_mask(p, amount, econ)
    expected = [
        decide(float(pi), int(a * 100), econ).action is Action.FIGHT
        for pi, a in zip(p, amount, strict=True)
    ]
    assert mask.tolist() == expected


def test_policy_values_and_hindsight_bound() -> None:
    econ = RepresentmentEconomics(packet_ops_cost_usd=5, representment_fee_usd=5)
    won = np.array([True, False, True, True])
    amount = np.array([100.0, 100.0, 8.0, 50.0])
    fights = hindsight_fights(won, amount, econ)
    assert fights.tolist() == [True, False, False, True]  # the $8 win does not cover $10
    result = evaluate_policy(Policy.HINDSIGHT, fights, won, amount, econ)
    assert result.total_usd == pytest.approx(90 + 40)
    assert result.fight_share == 0.5
    everything = evaluate_policy(Policy.FIGHT_ALL, np.ones(4, bool), won, amount, econ)
    assert everything.total_usd == pytest.approx(90 - 10 - 2 + 40)
    assert evaluate_policy(Policy.ACCEPT_ALL, np.zeros(4, bool), won, amount, econ).total_usd == 0


# ----------------------------------------------------------------------- run


@pytest.fixture(scope="module")
def report(
    packets: list[ResponsePacket], outcomes: dict[str, RepresentmentOutcome]
) -> WinRateReport:
    return evaluate(packets, outcomes, CONFIG)


def test_model_is_better_calibrated_and_sharper_than_the_rate_card(report: WinRateReport) -> None:
    model, by_code, flat = report.scores
    assert model.log_loss < by_code.log_loss <= flat.log_loss + 1e-9
    assert model.auc > 0.7 > by_code.auc
    assert model.mae_vs_truth < by_code.mae_vs_truth
    assert model.ece < 0.1


def test_policy_ordering(report: WinRateReport) -> None:
    value = {p.policy: p.value_per_1k.estimate for p in report.policies}
    assert value[Policy.ACCEPT_ALL] == 0
    assert value[Policy.HINDSIGHT] >= max(value.values()) - 1e-9
    assert value[Policy.MODEL] > value[Policy.FIGHT_ALL]
    assert value[Policy.MODEL] > value[Policy.FIGHT_UNLESS_ADVERSE]
    model_row = next(p for p in report.policies if p.policy is Policy.MODEL)
    assert model_row.vs_model_per_1k is None
    for p in report.policies:
        if p.policy is not Policy.MODEL:
            assert p.vs_model_per_1k is not None
            assert p.vs_model_per_1k.estimate == pytest.approx(
                p.value_per_1k.estimate - model_row.value_per_1k.estimate, abs=1e-6
            )
    assert report.model_fights_vs_adverse == 0


def test_selection_check_covers_every_readiness(report: WinRateReport) -> None:
    assert set(report.represented_by_readiness) == set(Readiness)
    assert sum(t for _, t in report.represented_by_readiness.values()) > 0
    assert report.calibration_fought_only


def test_evaluation_is_deterministic(
    packets: list[ResponsePacket],
    outcomes: dict[str, RepresentmentOutcome],
    report: WinRateReport,
) -> None:
    assert to_json(evaluate(packets, outcomes, CONFIG)) == to_json(report)


def _model_fight_share(r: WinRateReport) -> float:
    return next(p for p in r.policies if p.policy is Policy.MODEL).fight_share


def test_more_expensive_fights_mean_fewer_fights(
    packets: list[ResponsePacket],
    outcomes: dict[str, RepresentmentOutcome],
    report: WinRateReport,
) -> None:
    pricey = dataclasses.replace(
        CONFIG, economics=RepresentmentEconomics(packet_ops_cost_usd=60, representment_fee_usd=40)
    )
    other = evaluate(packets, outcomes, pricey)
    assert _model_fight_share(other) < _model_fight_share(report)


# -------------------------------------------------------------------- report


def test_markdown_and_json(report: WinRateReport) -> None:
    text = render_markdown(report)
    for heading in ("## Economics", "## Probability quality", "## Policies", "## By reason code"):
        assert heading in text
    assert "What the model weighs" in text
    assert FIGURE in text
    assert headline(report) in text
    data = to_json(report)
    assert json.loads(json.dumps(data)) == data
    assert next(p["policy"] for p in data["policies"]) == "accept_all"


def test_gbm_report_has_no_coefficient_section(
    packets: list[ResponsePacket], outcomes: dict[str, RepresentmentOutcome]
) -> None:
    gbm = evaluate(packets, outcomes, dataclasses.replace(CONFIG, model=ModelKind.GBM))
    assert gbm.coefficients is None
    assert "What the model weighs" not in render_markdown(gbm)


def test_write_artifacts(report: WinRateReport, tmp_path: Path) -> None:
    paths = write_artifacts(report, tmp_path / "nested")
    assert all(p.exists() and p.stat().st_size > 0 for p in paths.values())
    assert paths["figure"].read_bytes().startswith(b"\x89PNG")


# ----------------------------------------------------------------------- cli


def test_cli_winrate_end_to_end(
    dataset: SyntheticDataset, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = tmp_path / "data"
    write_dataset(dataset, data)
    out = tmp_path / "out"
    code = main(["winrate", "--data", str(data), "--out", str(out), "--resamples", "50"])
    assert code == 0
    printed = capsys.readouterr().out
    assert "Expected value from the win-rate model" in printed
    assert "wrote" in printed
    assert (out / "report.md").exists()
    assert (out / "winrate.json").exists()


def test_cli_winrate_reports_missing_data_and_bad_options(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        main(["winrate", "--data", str(tmp_path / "nope")])
    assert "cbp generate" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["winrate", "--data", str(tmp_path), "--packet-cost", "-5"])


def test_cli_winrate_rejects_a_dataset_with_too_few_disputes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_dataset(generate(GeneratorConfig(n_customers=200, seed=1)), tmp_path)
    with pytest.raises(SystemExit):
        main(["winrate", "--data", str(tmp_path)])
    assert "at least" in capsys.readouterr().err


def test_resolved_dates_follow_the_response_deadline(
    packets: list[ResponsePacket], outcomes: dict[str, RepresentmentOutcome]
) -> None:
    for p in packets[:200]:
        o = outcomes[p.dispute_id]
        assert timedelta(days=20) <= o.resolved_at - p.respond_by <= timedelta(days=75)

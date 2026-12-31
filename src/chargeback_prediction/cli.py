"""Command-line entry point (``cbp``).

Subcommands, in pipeline order:

``cbp generate``  write a synthetic dataset as CSV tables
``cbp features``  build the point-in-time feature table from those CSVs (``--check-online``
                  replays them through the online store and checks batch/online parity)
``cbp train``     fit baseline models on a time-based split and write an evaluation report
``cbp evaluate``  cost-weighted evaluation with bootstrap intervals, and a model card
``cbp explain``   SHAP values and top risk factors per transaction for a trained model
``cbp reason``    risk rationale and representment strategy for disputed transactions
``cbp playbook``  backtest the representment playbook against the synthetic ground truth
``cbp evidence``  assemble representment evidence and a draft response packet per dispute
``cbp registry``  versioned models, champion/challenger promotion gate, rollback, shadow report
``cbp serve``     run the HTTP scoring service (``/v1/score``, ``/v1/explain``)
``cbp monitor``   score/feature drift and label-delayed calibration after the training date
``cbp backtest``  walk-forward retraining backtest and a data-backed retraining cadence
``cbp intervene`` pre-billing policy (charge, remind, step-up or skip each renewal), evaluated
                  on synthetic counterfactual outcomes
``cbp early-warning`` forecast the monthly Visa/Mastercard dispute ratios and warn before a
                  monitoring programme's threshold is reached
``cbp winrate``   win-rate model for representment: fight or accept each dispute by expected
                  recovery net of fees, priced against simpler rules
``cbp benchmark`` the baseline models on the public Kaggle chargeback dataset (you download it)
``cbp bench``     scoring latency (p50/p99) and feature-building speed against a budget
``cbp conformal`` conformal prediction sets: dispute-recall guarantees, their review-queue price,
                  and a month-by-month check that the guarantee still holds
``cbp adaptive``  backtest rolling and adaptive (ACI) conformal calibration against the static
                  window on walk-forward origins

``cbp demo`` runs the above except ``serve``, ``conformal`` and ``adaptive`` (both need a longer
history) on a fresh dataset, narrating each step.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from chargeback_prediction import __version__
from chargeback_prediction.backtest import BacktestConfig
from chargeback_prediction.benchmark.run import BenchmarkConfig
from chargeback_prediction.conformal.adaptive_run import AdaptiveConfig
from chargeback_prediction.conformal.run import ConformalConfig
from chargeback_prediction.conformal.triage import ReviewDesk
from chargeback_prediction.evaluation.bootstrap import DEFAULT_RESAMPLES
from chargeback_prediction.evaluation.costs import CostModel
from chargeback_prediction.evaluation.run import EvaluationConfig
from chargeback_prediction.explain.factors import DEFAULT_TOP_K
from chargeback_prediction.explain.run import DEFAULT_BACKGROUND_SIZE
from chargeback_prediction.features import (
    build_feature_frame,
    build_features,
    render_feature_table,
)
from chargeback_prediction.modeling import FeatureMatrix, ModelKind, TrainConfig, train_baselines
from chargeback_prediction.monitoring.monitor import MonitorConfig
from chargeback_prediction.perf.benchmark import PerfConfig
from chargeback_prediction.reason_codes import all_reason_codes
from chargeback_prediction.representment import DEFAULT_RESPONSE_DAYS
from chargeback_prediction.synthetic import GeneratorConfig, generate, read_dataset, write_dataset
from chargeback_prediction.winrate.decision import RepresentmentEconomics

if TYPE_CHECKING:
    from chargeback_prediction.registry import ModelRegistry
    from chargeback_prediction.segments import SegmentLabels

API_KEY_ENV = "CBP_LLM_API_KEY"
"""Environment variable holding the API key for ``--provider openai-compatible``."""


def _utc_date(value: str) -> datetime:
    try:
        return datetime.fromisoformat(value).replace(tzinfo=UTC)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid date {value!r}, expected YYYY-MM-DD") from None


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cbp",
        description="Score card transactions for chargeback risk (synthetic data only).",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("reason-codes", help="List the dispute reason codes the pipeline models.")

    defaults = GeneratorConfig()
    gen = sub.add_parser("generate", help="Generate a synthetic dataset as CSV files.")
    gen.add_argument("--out", type=Path, default=Path("data/synthetic"), help="output directory")
    gen.add_argument("--customers", type=int, default=defaults.n_customers)
    gen.add_argument("--seed", type=int, default=defaults.seed)
    gen.add_argument(
        "--start",
        type=_utc_date,
        default=defaults.start,
        help="start of the observation window, YYYY-MM-DD (UTC)",
    )
    gen.add_argument("--days", type=int, default=defaults.days, help="length of the window")

    feat = sub.add_parser(
        "features", help="Build the point-in-time feature table from a generated dataset."
    )
    feat.add_argument(
        "--data", type=Path, default=Path("data/synthetic"), help="directory of dataset CSVs"
    )
    feat.add_argument(
        "--out", type=Path, default=Path("data/features.csv"), help="feature table CSV to write"
    )
    feat.add_argument(
        "--engine",
        choices=["vectorized", "reference"],
        default="vectorized",
        help="vectorised numpy pipeline (default) or the one-row-at-a-time reference "
        "implementation it is tested against; both write the same table",
    )
    feat.add_argument(
        "--doc",
        action="store_true",
        help="print the documented feature table (docs/features.md) instead of building",
    )
    feat.add_argument(
        "--check-online",
        action="store_true",
        help="also replay the dataset through the online feature store and fail (exit 1) if "
        "any approved charge's features differ from the batch row (training/serving skew)",
    )

    train_defaults = TrainConfig()
    train = sub.add_parser(
        "train", help="Train baseline models on a time-based split and write an evaluation report."
    )
    train.add_argument(
        "--features", type=Path, default=Path("data/features.csv"), help="feature table CSV"
    )
    train.add_argument(
        "--out", type=Path, default=Path("artifacts/baseline"), help="artifact directory"
    )
    train.add_argument(
        "--test-fraction",
        type=float,
        default=train_defaults.test_fraction,
        help="share of mature rows (newest) held out for testing",
    )
    train.add_argument(
        "--gap-days",
        type=int,
        default=train_defaults.label_gap_days,
        help="days between train end and test start, so training labels are final",
    )
    train.add_argument(
        "--model",
        dest="models",
        action="append",
        choices=[k.value for k in ModelKind],
        help="model to train (repeatable; default: all)",
    )
    train.add_argument("--seed", type=int, default=train_defaults.seed)

    cost_defaults = CostModel()
    evl = sub.add_parser(
        "evaluate",
        help="Cost-weighted evaluation (chargebacks vs. false declines) and a model card.",
        description="Train the baselines on the same time split as `cbp train`, turn their "
        "scores into blocking policies and price them in dollars, with bootstrap intervals. "
        "Dollar defaults are illustrative; pass your own unit economics.",
    )
    evl.add_argument(
        "--features", type=Path, default=Path("data/features.csv"), help="feature table CSV"
    )
    evl.add_argument(
        "--out", type=Path, default=Path("artifacts/evaluation"), help="artifact directory"
    )
    evl.add_argument(
        "--model",
        dest="models",
        action="append",
        choices=[k.value for k in ModelKind],
        help="model to evaluate (repeatable; default: all)",
    )
    evl.add_argument(
        "--dispute-fee", type=float, default=cost_defaults.dispute_fee_usd, metavar="USD"
    )
    evl.add_argument(
        "--ops-cost", type=float, default=cost_defaults.ops_cost_per_dispute_usd, metavar="USD"
    )
    evl.add_argument(
        "--recovery-rate",
        type=float,
        default=cost_defaults.representment_recovery_rate,
        help="expected share of a disputed amount recovered by representment",
    )
    evl.add_argument("--margin", type=float, default=cost_defaults.gross_margin)
    evl.add_argument(
        "--churn-rate",
        type=float,
        default=cost_defaults.false_decline_churn_rate,
        help="probability a falsely declined subscriber churns",
    )
    evl.add_argument(
        "--ltv", type=float, default=cost_defaults.customer_lifetime_value_usd, metavar="USD"
    )
    evl.add_argument(
        "--action-cost", type=float, default=cost_defaults.action_cost_usd, metavar="USD"
    )
    evl.add_argument(
        "--review-budget",
        type=float,
        default=EvaluationConfig().review_budget,
        help="share of traffic the fixed-budget policy blocks",
    )
    evl.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES, help="bootstrap resamples")
    evl.add_argument("--seed", type=int, default=train_defaults.seed)
    evl.add_argument(
        "--data",
        type=Path,
        help="dataset directory the features were built from; adds per-segment results "
        "(network, BIN country, plan, tenure) and a worst-segments section to the model card",
    )

    exp = sub.add_parser(
        "explain",
        help="Explain a trained model: global SHAP importance and top factors per transaction.",
    )
    exp.add_argument(
        "--features", type=Path, default=Path("data/features.csv"), help="feature table CSV"
    )
    exp.add_argument(
        "--models", type=Path, default=Path("artifacts/baseline"), help="`cbp train` output dir"
    )
    exp.add_argument(
        "--model",
        choices=[k.value for k in ModelKind],
        default=ModelKind.LOGREG.value,
        help="which trained model to explain",
    )
    exp.add_argument(
        "--transaction-id",
        dest="transaction_ids",
        action="append",
        metavar="ID",
        help="explain this transaction and print its summary (repeatable); "
        "default: explain the whole test window and write a report",
    )
    exp.add_argument("--top-factors", type=int, default=DEFAULT_TOP_K, help="factors per row")
    exp.add_argument("--top-risky", type=int, default=20, help="highest-risk test rows to write up")
    exp.add_argument(
        "--background",
        type=int,
        default=DEFAULT_BACKGROUND_SIZE,
        help="training rows sampled as the SHAP background",
    )
    exp.add_argument(
        "--out", type=Path, default=Path("artifacts/explain"), help="artifact directory"
    )
    exp.add_argument("--seed", type=int, default=0)

    rsn = sub.add_parser(
        "reason",
        help="Write a risk rationale and representment strategy for disputed transactions.",
        description="Explain each disputed transaction with SHAP, apply the representment "
        "playbook, and have an LLM write the rationale (validated, with a deterministic "
        f"fallback). For --provider openai-compatible the API key is read from ${API_KEY_ENV}.",
    )
    rsn.add_argument(
        "--transaction-id",
        dest="transaction_ids",
        action="append",
        required=True,
        metavar="ID",
        help="disputed transaction to reason about (repeatable)",
    )
    rsn.add_argument(
        "--reason-code",
        metavar="NETWORK:CODE",
        help="e.g. visa:13.2; default: look up each transaction's dispute in --data",
    )
    rsn.add_argument(
        "--data", type=Path, default=Path("data/synthetic"), help="directory of dataset CSVs"
    )
    rsn.add_argument(
        "--features", type=Path, default=Path("data/features.csv"), help="feature table CSV"
    )
    rsn.add_argument(
        "--models", type=Path, default=Path("artifacts/baseline"), help="`cbp train` output dir"
    )
    rsn.add_argument(
        "--model",
        choices=[k.value for k in ModelKind],
        default=ModelKind.LOGREG.value,
        help="which trained model to explain",
    )
    rsn.add_argument(
        "--provider",
        choices=["mock", "openai-compatible"],
        default="mock",
        help="LLM provider (default: deterministic offline mock)",
    )
    rsn.add_argument("--llm-base-url", help="e.g. http://localhost:11434/v1")
    rsn.add_argument("--llm-model", help="model name for the provider")
    rsn.add_argument("--json", action="store_true", help="print one JSON object per transaction")

    pb = sub.add_parser(
        "playbook",
        help="Backtest the representment playbook on every dispute in a synthetic dataset.",
    )
    pb.add_argument(
        "--data", type=Path, default=Path("data/synthetic"), help="directory of dataset CSVs"
    )
    pb.add_argument(
        "--features", type=Path, default=Path("data/features.csv"), help="feature table CSV"
    )

    ev = sub.add_parser(
        "evidence",
        help="Assemble representment evidence and draft a response packet per dispute.",
        description="With --dispute-id, print (or write) the draft packet for each dispute. "
        "Without it, assemble every dispute and print readiness per reason code.",
    )
    ev.add_argument(
        "--data", type=Path, default=Path("data/synthetic"), help="directory of dataset CSVs"
    )
    ev.add_argument(
        "--dispute-id",
        dest="dispute_ids",
        action="append",
        metavar="ID",
        help="dispute to assemble (repeatable); default: summarise all disputes",
    )
    ev.add_argument(
        "--response-days",
        type=int,
        default=DEFAULT_RESPONSE_DAYS,
        help="days after filing the merchant has to respond (set to your acquirer's deadline)",
    )
    ev.add_argument("--json", action="store_true", help="print one JSON object per dispute")
    ev.add_argument(
        "--out", type=Path, help="write <dispute_id>.md per packet to this directory instead"
    )

    srv = sub.add_parser(
        "serve",
        help="Run the HTTP scoring service (FastAPI): /v1/score, /v1/explain, /docs.",
        description="Loads the model and its SHAP background once at startup. Unset options "
        "fall back to CBP_* environment variables (see docs/service.md). For an LLM-written "
        f"rationale set CBP_LLM_BASE_URL and CBP_LLM_MODEL (key in ${API_KEY_ENV}); otherwise "
        "the deterministic mock is used.",
    )
    srv.add_argument("--host", default="127.0.0.1", help="interface to bind (0.0.0.0 in Docker)")
    srv.add_argument("--port", type=int, default=8000)
    srv.add_argument("--models", type=Path, help="`cbp train` output dir [CBP_MODELS_DIR]")
    srv.add_argument(
        "--features", type=Path, help="feature table for the SHAP background [CBP_FEATURES]"
    )
    srv.add_argument(
        "--model", choices=[k.value for k in ModelKind], help="model to serve [CBP_MODEL]"
    )
    srv.add_argument(
        "--registry",
        type=Path,
        help="serve this registry's champion and shadow-score its challenger [CBP_REGISTRY]",
    )
    srv.add_argument(
        "--events",
        type=Path,
        help="dataset directory to replay into the online feature store, enabling "
        "/v1/score/authorization and /v1/events [CBP_EVENTS]",
    )

    _add_registry_parser(sub)

    mon_defaults = MonitorConfig()
    mon = sub.add_parser(
        "monitor",
        help="Drift (PSI) and label-delayed calibration checks on traffic after training.",
        description="Compare traffic that arrived after the model's training date with its "
        "training window, in fixed windows: score and feature PSI right away, and an "
        "observed-vs-expected dispute test once labels mature (see docs/monitoring.md).",
    )
    mon.add_argument(
        "--features",
        type=Path,
        default=Path("data/features.csv"),
        help="feature table the model was trained from (its training window is the reference)",
    )
    mon.add_argument(
        "--current",
        type=Path,
        help="feature table of the traffic to monitor (default: --features after the cutoff)",
    )
    mon.add_argument(
        "--models", type=Path, default=Path("artifacts/baseline"), help="`cbp train` output dir"
    )
    mon.add_argument("--model", choices=[k.value for k in ModelKind], default=ModelKind.LOGREG)
    mon.add_argument(
        "--out", type=Path, default=Path("artifacts/monitoring"), help="artifact directory"
    )
    mon.add_argument("--window-days", type=int, default=mon_defaults.window_days)
    mon.add_argument("--psi-warn", type=float, default=mon_defaults.psi_warn)
    mon.add_argument("--psi-alert", type=float, default=mon_defaults.psi_alert)
    mon.add_argument("--z-warn", type=float, default=mon_defaults.z_warn)
    mon.add_argument("--z-alert", type=float, default=mon_defaults.z_alert)
    mon.add_argument(
        "--fail-on",
        choices=["never", "warn", "alert"],
        default="never",
        help="exit with status 1 if the overall status reaches this level (for scheduled jobs)",
    )
    mon.add_argument(
        "--registry",
        type=Path,
        help="monitor this registry's champion (instead of --models/--model) and, if it is "
        "calibrated, the coverage of its prediction sets, which counts towards --fail-on",
    )
    mon.add_argument(
        "--data",
        type=Path,
        help="dataset directory of the monitored charges; adds calibration checks by network, "
        "BIN country, plan and tenure, which count towards --fail-on",
    )

    bt_defaults = BacktestConfig()
    bt = sub.add_parser(
        "backtest",
        help="Walk-forward backtest: retrain on a rolling origin and price retraining cadences.",
        description="Replay history as a sequence of training dates, each seeing only the "
        "labels that had arrived by then, and compare retraining cadences on ranking, "
        "calibration and dollars (see docs/backtest.md). Needs a long history: "
        "`cbp generate --days 1095` gives about two years of test windows.",
    )
    bt.add_argument(
        "--features", type=Path, default=Path("data/features.csv"), help="feature table CSV"
    )
    bt.add_argument(
        "--out", type=Path, default=Path("artifacts/backtest"), help="artifact directory"
    )
    bt.add_argument("--model", choices=[k.value for k in ModelKind], default=bt_defaults.model)
    bt.add_argument(
        "--cadence",
        dest="cadences",
        action="append",
        metavar="DAYS|never",
        help="retraining cadence to compare (repeatable; default: 30, 90, 180 and never)",
    )
    bt.add_argument(
        "--step-days",
        type=int,
        default=bt_defaults.step_days,
        help="test window length and spacing between training dates",
    )
    bt.add_argument(
        "--min-train-days",
        type=int,
        default=bt_defaults.min_train_days,
        help="history before the first training window closes",
    )
    bt.add_argument(
        "--train-window-days",
        type=int,
        help="train on only the latest N days at each origin (default: all history)",
    )
    bt.add_argument(
        "--retrain-cost",
        type=float,
        default=bt_defaults.retrain_cost_usd,
        metavar="USD",
        help="cost of training and shipping one model (illustrative default)",
    )
    bt.add_argument("--resamples", type=int, default=bt_defaults.n_resamples)
    bt.add_argument("--seed", type=int, default=bt_defaults.seed)

    iv = sub.add_parser(
        "intervene",
        help="Choose charge, remind, step-up or skip per renewal and evaluate it offline.",
        description="Fit a pre-billing intervention policy on training-window renewals and "
        "replay it on test-window renewals against synthetic counterfactual outcomes, next to "
        "the charge-or-skip rule and perfect foresight (see docs/intervention.md). Annual plans "
        "first renew after a year, so use a long history: `cbp generate --days 1095`.",
    )
    iv.add_argument("--data", type=Path, default=Path("data"), help="directory of dataset CSVs")
    iv.add_argument(
        "--features", type=Path, default=Path("data/features.csv"), help="feature table CSV"
    )
    iv.add_argument(
        "--out", type=Path, default=Path("artifacts/intervention"), help="artifact directory"
    )
    iv.add_argument("--model", choices=[k.value for k in ModelKind], default=ModelKind.LOGREG)
    iv.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES)
    iv.add_argument("--seed", type=int, default=0)

    ew = sub.add_parser(
        "early-warning",
        help="Forecast monthly network dispute ratios and warn before a threshold is crossed.",
        description="Forecast the next months' dispute counts and ratios for Visa VAMP and "
        "Mastercard ECM/HECM from the scores of charges still inside their dispute window, and "
        "backtest the forecast month by month (see docs/early-warning.md). The count floors "
        "need volume: `cbp generate --customers 60000 --days 1095`.",
    )
    ew.add_argument(
        "--data", type=Path, default=Path("data/synthetic"), help="directory of dataset CSVs"
    )
    ew.add_argument(
        "--out", type=Path, default=Path("artifacts/early-warning"), help="artifact directory"
    )
    ew.add_argument(
        "--as-of", type=_utc_date, help="forecast date, YYYY-MM-DD (default: end of the data)"
    )
    ew.add_argument("--horizon", type=int, default=3, help="months to forecast")
    ew.add_argument("--model", choices=[k.value for k in ModelKind], default=ModelKind.LOGREG)
    ew.add_argument(
        "--threshold",
        action="append",
        default=[],
        metavar="PROGRAMME=BPS:COUNT",
        help="override a programme's thresholds, e.g. visa_vamp=220:1500 (repeatable)",
    )
    ew.add_argument(
        "--no-recalibrate",
        action="store_true",
        help="do not correct the model by the disputes arriving on recent charges",
    )
    ew.add_argument("--no-backtest", action="store_true", help="forecast only")
    ew.add_argument("--seed", type=int, default=0)
    ew.add_argument(
        "--fail-on",
        choices=["never", "warn", "alert"],
        default="never",
        help="exit with status 1 if any forecast month reaches this level (for scheduled jobs)",
    )

    wr = sub.add_parser(
        "winrate",
        help="Predict representment win rates and decide which disputes to fight.",
        description="Simulate issuer rulings for the dataset's disputes, fit a win-rate model on "
        "the packets the merchant fought, and price fight-or-accept by expected recovery net of "
        "fees against simpler rules (see docs/winrate.md). Needs a few hundred disputes: "
        "`cbp generate --customers 20000 --days 1095`.",
    )
    wr.add_argument(
        "--data", type=Path, default=Path("data/synthetic"), help="directory of dataset CSVs"
    )
    wr.add_argument("--out", type=Path, default=Path("artifacts/winrate"), help="artifact dir")
    wr.add_argument("--model", choices=[k.value for k in ModelKind], default=ModelKind.LOGREG)
    wr.add_argument(
        "--test-fraction", type=float, default=0.3, help="latest share of disputes held out"
    )
    wr_defaults = RepresentmentEconomics()
    wr.add_argument(
        "--packet-cost",
        type=float,
        default=wr_defaults.packet_ops_cost_usd,
        metavar="USD",
        help="analyst cost of one representment (illustrative default)",
    )
    wr.add_argument(
        "--representment-fee",
        type=float,
        default=wr_defaults.representment_fee_usd,
        metavar="USD",
        help="per-representment fee charged by the acquirer (illustrative default)",
    )
    wr.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES)
    wr.add_argument("--seed", type=int, default=0)

    bm = sub.add_parser(
        "benchmark",
        help="Benchmark the baseline models on the public Kaggle chargeback dataset.",
        description="Run the baseline models on the Kaggle 'Predict Chargeback Frauds' "
        "dataset (kaggle.com/datasets/dmirandaalves/predict-chargeback-frauds-payment). "
        "Download and unzip it yourself; it is not redistributed with this repository. "
        "Reports hold aggregates only (see docs/benchmark.md).",
    )
    bm.add_argument("--data", type=Path, required=True, help="path to df.csv from the archive")
    bm.add_argument(
        "--out", type=Path, default=Path("artifacts/benchmark"), help="artifact directory"
    )
    bm.add_argument(
        "--test-days", type=int, default=BenchmarkConfig().test_days, help="test window length"
    )
    bm.add_argument(
        "--label-gap-days",
        type=int,
        default=0,
        help="days before the test window left out of training (chargebacks not yet arrived)",
    )
    bm.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES)
    bm.add_argument("--seed", type=int, default=0)

    cf = sub.add_parser(
        "conformal",
        help="Conformal prediction sets with dispute-recall guarantees.",
        description="Train on the oldest window, calibrate class-conditional conformal sets on "
        "the next, and measure coverage, review-queue size and cost on the newest, with a "
        "shuffled control and a month-by-month check (see docs/conformal.md). Two label gaps "
        "need a long history: `cbp generate --customers 20000 --days 1095`.",
    )
    cf_defaults = ConformalConfig()
    cf.add_argument(
        "--features", type=Path, default=Path("data/features.csv"), help="feature table CSV"
    )
    cf.add_argument(
        "--out", type=Path, default=Path("artifacts/conformal"), help="artifact directory"
    )
    cf.add_argument("--model", choices=[k.value for k in ModelKind], default=cf_defaults.model)
    cf.add_argument(
        "--alpha-dispute",
        type=float,
        default=cf_defaults.alpha_dispute,
        help="share of disputes allowed to fall outside their set (0.1 = 90%% recall)",
    )
    cf.add_argument("--alpha-clean", type=float, default=cf_defaults.alpha_clean)
    cf.add_argument("--test-fraction", type=float, default=cf_defaults.test_fraction)
    cf.add_argument("--calibration-fraction", type=float, default=cf_defaults.calibration_fraction)
    cf.add_argument("--label-gap-days", type=int, default=cf_defaults.label_gap_days)
    cf.add_argument(
        "--review-cost",
        type=float,
        default=cf_defaults.desk.cost_usd,
        metavar="USD",
        help="analyst cost per reviewed charge (illustrative default)",
    )
    cf.add_argument(
        "--review-accuracy",
        type=float,
        default=cf_defaults.desk.accuracy,
        help="chance the analyst makes the right call (illustrative default)",
    )
    cf.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES)
    cf.add_argument("--seed", type=int, default=0)
    cf.add_argument(
        "--fail-on-undercoverage",
        action="store_true",
        help="exit with status 1 if either class's coverage interval lies wholly below its "
        "target (for scheduled jobs)",
    )

    ad = sub.add_parser(
        "adaptive",
        help="Backtest static, rolling and adaptive (ACI) conformal calibration under drift.",
        description="Train once, then replay static, rolling, ACI and rolling+ACI calibration "
        "over walk-forward windows, using only labels matured by each window (see "
        "docs/adaptive.md). Needs a long history: `cbp generate --customers 20000 --days 1095`.",
    )
    ad_defaults = AdaptiveConfig()
    ad.add_argument(
        "--features", type=Path, default=Path("data/features.csv"), help="feature table CSV"
    )
    ad.add_argument(
        "--out", type=Path, default=Path("artifacts/adaptive"), help="artifact directory"
    )
    ad.add_argument("--model", choices=[k.value for k in ModelKind], default=ad_defaults.model)
    ad.add_argument("--alpha-dispute", type=float, default=ad_defaults.alpha_dispute)
    ad.add_argument("--alpha-clean", type=float, default=ad_defaults.alpha_clean)
    ad.add_argument("--gamma", type=float, default=ad_defaults.gamma, help="ACI step size")
    ad.add_argument("--min-train-days", type=int, default=ad_defaults.min_train_days)
    ad.add_argument(
        "--calibration-days",
        type=int,
        default=ad_defaults.calibration_days,
        help="width of the static and rolling calibration windows",
    )
    ad.add_argument("--step-days", type=int, default=ad_defaults.step_days)
    ad.add_argument("--label-gap-days", type=int, default=ad_defaults.label_gap_days)
    ad.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES)
    ad.add_argument("--seed", type=int, default=0)

    pf = sub.add_parser(
        "bench",
        help="Scoring latency (p50/p99) and batch feature speed, checked against a budget.",
        description="Generate synthetic data, train a model in-process and time the batch "
        "feature pipeline (vectorised vs. reference), the scorer, and the /v1/score and "
        "/v1/score:batch endpoints (in-process, no network). With --budget, exit 1 if any limit "
        "is missed (see perf/budget.toml and docs/performance.md).",
    )
    pf_defaults = PerfConfig()
    pf.add_argument("--customers", type=int, default=pf_defaults.customers)
    pf.add_argument("--seed", type=int, default=pf_defaults.seed)
    pf.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=list(pf_defaults.batch_sizes),
        help="rows per call (/v1/score caps at 1,000, /v1/score:batch at 50,000)",
    )
    pf.add_argument("--repeats", type=int, default=pf_defaults.repeats, help="timed calls per case")
    pf.add_argument("--warmup", type=int, default=pf_defaults.warmup)
    pf.add_argument(
        "--model", choices=[k.value for k in ModelKind], default=pf_defaults.model.value
    )
    pf.add_argument("--no-http", action="store_true", help="time only features and the scorer")
    pf.add_argument("--budget", type=Path, help="TOML budget; exit 1 if it is not met")
    pf.add_argument(
        "--out", type=Path, default=Path("artifacts/perf"), help="report.md/report.json directory"
    )

    demo = sub.add_parser(
        "demo",
        help="Run the whole pipeline end to end on fresh synthetic data, narrating each step.",
        description="Generate a dataset, build features, train, evaluate, then follow one "
        "dispute through explain, reason and evidence. Runs in --workdir (default: a temporary "
        "directory that is deleted afterwards). --record writes an asciinema cast, an animated "
        "SVG and a transcript of the run.",
    )
    demo.add_argument("--workdir", type=Path, help="keep the generated data and artifacts here")
    demo.add_argument("--customers", type=int, default=defaults.n_customers)
    demo.add_argument("--seed", type=int, default=defaults.seed)
    demo.add_argument(
        "--record", type=Path, metavar="DIR", help="write demo.cast, demo.svg, transcript.txt"
    )
    return parser


DEFAULT_REGISTRY = Path("artifacts/registry")


def _add_registry_parser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    from chargeback_prediction.registry import GateConfig

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--registry",
        type=Path,
        default=Path(os.environ.get("CBP_REGISTRY") or DEFAULT_REGISTRY),
        help=f"registry directory [CBP_REGISTRY, default {DEFAULT_REGISTRY}]",
    )
    reg = sub.add_parser(
        "registry",
        help="Versioned models with champion/challenger aliases, a promotion gate and rollback.",
        description="See docs/registry.md. Typical flow: `cbp train`, then `register` (the first "
        "version becomes champion, later ones challenger), serve with --registry to shadow-score "
        "the challenger, and `promote` once matured labels show it saves money.",
    )
    rsub = reg.add_subparsers(dest="registry_command", required=True)

    r = rsub.add_parser(
        "register",
        parents=[common],
        help="Add a `cbp train` model as a new version (champion if none, else challenger).",
    )
    r.add_argument(
        "--models", type=Path, default=Path("artifacts/baseline"), help="`cbp train` output dir"
    )
    r.add_argument("--model", choices=[k.value for k in ModelKind], default=ModelKind.LOGREG.value)
    r.add_argument(
        "--no-challenger",
        action="store_true",
        help="register only; leave the champion and challenger aliases alone",
    )

    rsub.add_parser("list", parents=[common], help="List versions and aliases.")

    cal = rsub.add_parser(
        "calibrate",
        parents=[common],
        help="Fit conformal thresholds for a version, so /v1/score serves prediction sets.",
        description="Calibrate on matured charges the model did not train on. The newest "
        "calibration of the champion is served after the service restarts. See "
        "docs/registry.md.",
    )
    cal.add_argument("--version", help="version to calibrate (default: the champion)")
    cal.add_argument(
        "--features",
        type=Path,
        default=Path("data/features.csv"),
        help="feature table with matured labels after the training data",
    )
    cal.add_argument(
        "--since",
        type=_utc_date,
        help="start of the calibration window (default: the version's training date)",
    )
    cal.add_argument(
        "--until",
        type=_utc_date,
        help="exclusive end of the window; later charges are left to test coverage",
    )
    cal.add_argument("--alpha-dispute", type=float, default=0.10, help="miss rate on disputes")
    cal.add_argument("--alpha-clean", type=float, default=0.10, help="miss rate on clean charges")

    gate = GateConfig()
    pr = rsub.add_parser(
        "promote",
        parents=[common],
        help="Run the promotion gate (paired bootstrap of cost savings) and promote on a pass.",
        description="Exit code 0 when the challenger was (or, with --dry-run, would be) "
        "promoted, 1 when the gate rejected it or lacked data, so a scheduled job can branch.",
    )
    pr.add_argument(
        "--features",
        type=Path,
        default=Path("data/features.csv"),
        help="feature table with matured labels after the training cutoff",
    )
    pr.add_argument("--version", help="version to promote (default: the challenger)")
    pr.add_argument(
        "--min-savings",
        type=float,
        default=gate.min_savings_per_1k,
        help="required lower bound on savings, $ per 1,000 charges",
    )
    pr.add_argument(
        "--level", type=float, default=gate.level, help="confidence level of the saving interval"
    )
    pr.add_argument("--min-disputes", type=int, default=gate.min_disputes)
    pr.add_argument("--resamples", type=int, default=gate.n_resamples)
    pr.add_argument("--seed", type=int, default=gate.seed)
    pr.add_argument("--dry-run", action="store_true", help="evaluate the gate, change nothing")
    pr.add_argument(
        "--force",
        action="store_true",
        help="promote even if the gate does not pass (recorded in the audit log)",
    )
    pr.add_argument("--json", action="store_true", help="print the gate result as JSON")

    rsub.add_parser(
        "rollback", parents=[common], help="Restore the champion the last promotion replaced."
    )

    sh = rsub.add_parser(
        "shadow-report",
        parents=[common],
        help="Summarise shadow scores: score drift and decisions that would flip.",
    )
    sh.add_argument("--log", type=Path, help="shadow JSONL (default: <registry>/shadow.jsonl)")


def _cmd_registry(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from chargeback_prediction.registry import ModelRegistry, RegistryError

    registry = ModelRegistry(args.registry)
    try:
        if args.registry_command == "register":
            return _registry_register(registry, args)
        if args.registry_command == "list":
            return _registry_list(registry)
        if args.registry_command == "promote":
            return _registry_promote(registry, args, parser)
        if args.registry_command == "rollback":
            restored = registry.rollback()
            print(f"champion is now {restored.version} ({restored.model_id})")
            _warn_if_uncalibrated(registry, restored.version)
            return 0
        if args.registry_command == "calibrate":
            return _registry_calibrate(registry, args)
        if args.registry_command == "shadow-report":
            return _registry_shadow_report(registry, args, parser)
    except FileNotFoundError as exc:
        parser.error(f"{exc.filename or exc} not found")
    except (RegistryError, ValueError) as exc:
        parser.error(str(exc))
    raise AssertionError(f"unhandled command {args.registry_command!r}")  # pragma: no cover


def _registry_register(registry: ModelRegistry, args: argparse.Namespace) -> int:
    kind = ModelKind(args.model)
    mv, created = registry.register_training_output(args.models, kind)
    verb = "registered" if created else "already registered as"
    print(f"{verb} {mv.version}  {mv.model_id}  features {mv.feature_fingerprint}")
    if args.no_challenger:
        return 0
    champion = registry.champion()
    if champion is None:
        registry.promote(mv.version)
        print(f"{mv.version} is the first champion")
    elif champion.version == mv.version:
        print(f"{mv.version} is already the champion")
    else:
        current = registry.challenger()
        if current is None or current.version != mv.version:
            registry.set_challenger(mv.version)
        print(f"{mv.version} is the challenger to {champion.version}")
    return 0


def _warn_if_uncalibrated(registry: ModelRegistry, version: str) -> None:
    """A new champion without thresholds silently stops serving sets; say so."""
    if registry.calibration(version) is None:
        print(
            f"note: {version} has no conformal calibration, so it serves no prediction sets; "
            f"run `cbp registry calibrate --version {version}`"
        )


def _registry_calibrate(registry: ModelRegistry, args: argparse.Namespace) -> int:
    from chargeback_prediction.conformal import calibrate_model
    from chargeback_prediction.registry import RegistryError

    champion = registry.champion()
    if args.version:
        mv = registry.get(args.version)
    elif champion is not None:
        mv = champion
    else:
        raise RegistryError("no champion yet; `cbp registry register` promotes the first model")
    calibration = calibrate_model(
        registry.load(mv.version),
        FeatureMatrix.read_csv(args.features),
        model_sha256=mv.sha256,
        train_end=mv.window.train_end,
        since=args.since or mv.window.cutoff,
        until=args.until,
        alpha_dispute=args.alpha_dispute,
        alpha_clean=args.alpha_clean,
    )
    created = registry.add_calibration(mv.version, calibration)
    p = calibration.predictor
    verb = "calibrated" if created else "unchanged"
    print(
        f"{verb} {mv.version} ({mv.model_id}): {calibration.calibration_id}\n"
        f"window {calibration.start:%Y-%m-%d} → {calibration.end:%Y-%m-%d}: "
        f"{p.n_dispute:,} disputed, {p.n_clean:,} clean\n"
        f"'dispute' in the set at score >= {p.dispute_cutoff:.4f} (target "
        f"{1 - p.alpha_dispute:.0%}); 'clean' at score <= {p.clean_cutoff:.4f} (target "
        f"{1 - p.alpha_clean:.0%})"
    )
    if p.is_trivial:
        print(
            "warning: too few calibration rows for a requested level, so one label is in "
            "every set; widen the window or raise alpha"
        )
    return 0


def _registry_list(registry: ModelRegistry) -> int:
    versions = registry.versions()
    if not versions:
        print(f"{registry.root} is empty; run `cbp registry register`")
        return 0
    roles = {v: a for a, v in registry.aliases().items()}
    print(
        f"{'version':<9}{'model':<22}{'features':<18}{'cutoff':<12}{'PR-AUC':>8}  "
        f"{'calibration':<18}alias"
    )
    for mv in versions:
        pr_auc = mv.metrics.get("pr_auc")
        calibration = registry.calibration(mv.version)
        print(
            f"{mv.version:<9}{mv.model_id:<22}{mv.feature_fingerprint:<18}"
            f"{mv.window.cutoff:%Y-%m-%d}  "
            f"{f'{pr_auc:.3f}' if pr_auc is not None else '—':>8}  "
            f"{calibration.calibration_id if calibration else '—':<18}{roles.get(mv.version, '')}"
        )
    return 0


def _registry_promote(
    registry: ModelRegistry, args: argparse.Namespace, parser: argparse.ArgumentParser
) -> int:
    from chargeback_prediction.registry import GateConfig, RegistryError, evaluate_promotion

    champion = registry.champion()
    candidate = registry.get(args.version) if args.version else registry.challenger()
    if candidate is None:
        raise RegistryError("no challenger set; pass --version or register a new model")
    if champion is None:
        raise RegistryError("no champion yet; `cbp registry register` promotes the first model")
    if candidate.version == champion.version:
        raise RegistryError(f"{candidate.version} is already the champion")
    try:
        matrix = FeatureMatrix.read_csv(args.features)
    except FileNotFoundError:
        parser.error(f"{args.features} not found; run `cbp features` first")
    config = GateConfig(
        min_savings_per_1k=args.min_savings,
        level=args.level,
        min_disputes=args.min_disputes,
        n_resamples=args.resamples,
        seed=args.seed,
    )
    result = evaluate_promotion(
        (champion, registry.load(champion.version)),
        (candidate, registry.load(candidate.version)),
        matrix,
        config,
    )
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(result.render())
    if args.dry_run:
        return 0 if result.passed else 1
    if result.passed or args.force:
        registry.promote(candidate.version, gate=result.to_dict(), forced=not result.passed)
        note = " (forced past the gate)" if not result.passed else ""
        print(f"\npromoted {candidate.version} to champion{note}; was {champion.version}")
        _warn_if_uncalibrated(registry, candidate.version)
        return 0
    return 1


def _registry_shadow_report(
    registry: ModelRegistry, args: argparse.Namespace, parser: argparse.ArgumentParser
) -> int:
    from chargeback_prediction.registry import read_shadow_log, summarize_shadow

    path = args.log or registry.root / "shadow.jsonl"
    if not path.exists():
        parser.error(f"{path} not found; serve with --registry and a challenger set first")
    summaries = summarize_shadow(read_shadow_log(path))
    if not summaries:
        print(f"{path} has no shadow records yet")
    for summary in summaries:
        print(summary.render())
    return 0


def _cmd_reason_codes() -> int:
    for rc in all_reason_codes():
        print(f"{rc.key:<16} {rc.category:<10} {rc.title}")
    return 0


def _cmd_generate(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    try:
        config = GeneratorConfig(
            n_customers=args.customers, seed=args.seed, start=args.start, days=args.days
        )
    except ValueError as exc:
        parser.error(str(exc))
    dataset = generate(config)
    paths = write_dataset(dataset, args.out)
    print(dataset.summary().render())
    print(f"\nwrote {len(paths)} tables to {args.out}/")
    return 0


def _cmd_features(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.doc:
        print(render_feature_table(), end="")
        return 0
    try:
        dataset = read_dataset(args.data)
    except FileNotFoundError as exc:
        parser.error(f"{exc.filename} not found; run `cbp generate` first")
    except ValueError as exc:
        parser.error(str(exc))
    table = (
        build_feature_frame(dataset).to_table()
        if args.engine == "vectorized"
        else build_features(dataset)
    )
    table.write_csv(args.out)
    mature = [row for row in table if row.label_mature]
    disputed = sum(row.disputed for row in mature)
    rate = disputed / len(mature) if mature else 0.0
    print(f"rows            {len(table):>8}  ({len(table.columns)} features)")
    print(f"mature labels   {len(mature):>8}  ({disputed} disputed, {rate:.2%})")
    print(f"observed until  {table.observed_until.isoformat()}")
    print(f"\nwrote {args.out}")
    if args.check_online:
        from chargeback_prediction.features.online import check_parity

        report = check_parity(dataset, table)
        print("\nonline vs. batch features")
        print(report.render(), end="")
        return 0 if report.ok else 1
    return 0


def _cmd_train(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    # Imported lazily: matplotlib adds noticeable startup time the other commands don't need.
    from chargeback_prediction.modeling.report import write_artifacts

    try:
        matrix = FeatureMatrix.read_csv(args.features)
    except FileNotFoundError:
        parser.error(f"{args.features} not found; run `cbp features` first")
    except ValueError as exc:
        parser.error(str(exc))
    try:
        config = TrainConfig(
            models=tuple(ModelKind(m) for m in (args.models or [k.value for k in ModelKind])),
            test_fraction=args.test_fraction,
            label_gap_days=args.gap_days,
            seed=args.seed,
        )
        report = train_baselines(matrix, config)
    except ValueError as exc:
        parser.error(str(exc))
    paths = write_artifacts(report, args.out)

    split, base = report.split, report.test_base_rate
    print(f"train  {len(split.train):>7} rows  {int(split.train.y.sum()):>5} disputes")
    print(f"test   {len(split.test):>7} rows  {int(split.test.y.sum()):>5} disputes  ({base:.2%})")
    print()
    top = report.evaluations[0].at_k[-1].budget
    print(f"{'model':<22}{'PR-AUC':>8}{'lift':>7}{'Brier':>9}{'ECE':>8}  P@{top:.0%}")
    for ev in report.evaluations:
        print(
            f"{ev.kind.label:<22}{ev.pr_auc:>8.3f}{ev.pr_auc / base:>6.1f}x"
            f"{ev.brier:>9.4f}{ev.ece:>8.4f}  {ev.at_k[-1].precision:.1%}"
        )
    print(
        f"\nwrote {paths['report']}, {paths['figure'].name}, metrics.json and models to {args.out}/"
    )
    return 0


def _cmd_evaluate(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from chargeback_prediction.evaluation import read_dispute_categories, run_evaluation
    from chargeback_prediction.evaluation.report import write_artifacts
    from chargeback_prediction.segments import segments_for_evaluation
    from chargeback_prediction.segments.report import render_model_card_section
    from chargeback_prediction.segments.report import write_artifacts as write_segment_artifacts

    try:
        matrix = FeatureMatrix.read_csv(args.features)
        categories = read_dispute_categories(args.features)
    except FileNotFoundError:
        parser.error(f"{args.features} not found; run `cbp features` first")
    except ValueError as exc:
        parser.error(str(exc))
    try:
        costs = CostModel(
            dispute_fee_usd=args.dispute_fee,
            ops_cost_per_dispute_usd=args.ops_cost,
            representment_recovery_rate=args.recovery_rate,
            gross_margin=args.margin,
            false_decline_churn_rate=args.churn_rate,
            customer_lifetime_value_usd=args.ltv,
            action_cost_usd=args.action_cost,
        )
        config = EvaluationConfig(
            costs=costs,
            review_budget=args.review_budget,
            n_resamples=args.resamples,
            seed=args.seed,
        )
        train_config = TrainConfig(
            models=tuple(ModelKind(m) for m in (args.models or [k.value for k in ModelKind])),
            seed=args.seed,
        )
        labels = _read_segment_labels(args.data, parser)
        report = run_evaluation(
            matrix, categories=categories, train_config=train_config, config=config
        )
        segments = segments_for_evaluation(report, labels) if labels is not None else None
    except ValueError as exc:
        parser.error(str(exc))
    paths = write_artifacts(report, args.out)
    if segments is not None:
        paths |= write_segment_artifacts(segments, args.out)
        with paths["model_card"].open("a", encoding="utf-8") as fh:
            fh.write("\n" + render_model_card_section(segments))

    base = report.approve_all
    print(
        f"test window: {base.n:,} charges, {base.disputes:,} disputes; "
        f"approve-all costs ${base.cost_per_1k:,.0f} per 1k charges"
    )
    print()
    print(f"{'model':<22}{'PR-AUC [95% CI]':>24}{'saved/1k [95% CI]':>24}{'blocked':>9}")
    for m in report.models:
        s = m.savings_per_1k
        saved = f"${s.estimate:,.0f} [${s.low:,.0f}, ${s.high:,.0f}]"
        print(
            f"{m.kind.label:<22}{m.pr_auc.format():>24}{saved:>24}"
            f"{m.expected_cost.block_rate:>9.2%}"
        )
    print(f"\nrecommended: {report.recommended().kind.label}")
    print(
        f"wrote {paths['report']}, {paths['model_card'].name}, {paths['figure'].name}, "
        f"{paths['metrics'].name}"
    )
    return 0


def _read_segment_labels(
    data_dir: Path | None, parser: argparse.ArgumentParser
) -> SegmentLabels | None:
    if data_dir is None:
        return None
    from chargeback_prediction.segments import SegmentLabels

    try:
        return SegmentLabels.read(data_dir)
    except FileNotFoundError as exc:
        parser.error(f"{exc.filename} not found; run `cbp generate` first")


def _cmd_explain(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from chargeback_prediction.explain import (
        ExplainConfig,
        explain_test_window,
        explain_transactions,
        load_model,
    )
    from chargeback_prediction.explain.run import write_artifacts

    kind = ModelKind(args.model)
    try:
        model = load_model(args.models, kind)
    except FileNotFoundError as exc:
        parser.error(f"{exc} not found; run `cbp train` first")
    try:
        matrix = FeatureMatrix.read_csv(args.features)
    except FileNotFoundError:
        parser.error(f"{args.features} not found; run `cbp features` first")
    except ValueError as exc:
        parser.error(str(exc))
    try:
        config = ExplainConfig(
            kind=kind,
            top_k=args.top_factors,
            background_size=args.background,
            top_risky=args.top_risky,
            seed=args.seed,
        )
        if args.transaction_ids:
            for explanation in explain_transactions(model, matrix, args.transaction_ids, config):
                print(explanation.summary())
            return 0
        report = explain_test_window(model, matrix, config)
    except KeyError as exc:
        parser.error(f"unknown transaction id {exc.args[0]!r}")
    except ValueError as exc:
        parser.error(str(exc))
    paths = write_artifacts(report, args.out)

    print(f"{kind.label}: explained {len(report.shap):,} test rows ", end="")
    print(f"(additivity error {report.shap.additivity_error():.1e} log-odds)\n")
    print(f"{'feature':<30}{'mean |SHAP|':>12}{'share':>8}")
    for imp in report.importance[:10]:
        print(f"{imp.feature:<30}{imp.mean_abs:>12.3f}{imp.share:>8.1%}")
    for imp in (i for i in report.importance if i.dominant):
        print(
            f"warning: {imp.feature} alone moves some rows' odds by ×{math.exp(imp.max_abs):,.0f}"
        )
    if report.riskiest:
        print("\nhighest-risk test transactions:")
        for explanation in report.riskiest[:3]:
            print(f"  {explanation.summary()}")
    print(f"\nwrote {paths['report'].name}, {paths['explanations'].name}, ", end="")
    print(f"{paths['importance'].name} to {args.out}/")
    return 0


def _cmd_reason(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from chargeback_prediction.explain import ExplainConfig, load_model
    from chargeback_prediction.reason_codes import ReasonCode
    from chargeback_prediction.reasoning import (
        LLMClient,
        MockLLM,
        OpenAICompatibleClient,
        RiskReasoner,
        build_contexts,
        dispute_reason_codes,
        parse_reason_code,
    )

    client: LLMClient
    if args.provider == "mock":
        client = MockLLM()
    else:
        if not args.llm_base_url or not args.llm_model:
            parser.error("--provider openai-compatible needs --llm-base-url and --llm-model")
        try:
            client = OpenAICompatibleClient(
                args.llm_base_url, args.llm_model, api_key=os.environ.get(API_KEY_ENV)
            )
        except ValueError as exc:
            parser.error(str(exc))

    ids: list[str] = list(dict.fromkeys(args.transaction_ids))
    reasons: dict[str, ReasonCode]
    try:
        if args.reason_code:
            code = parse_reason_code(args.reason_code)
            reasons = dict.fromkeys(ids, code)
        else:
            known = dispute_reason_codes(read_dataset(args.data).disputes)
            missing = [txn for txn in ids if txn not in known]
            if missing:
                parser.error(
                    f"no dispute on {missing[0]!r} in {args.data}; pass --reason-code to "
                    "reason about it anyway"
                )
            reasons = {txn: known[txn] for txn in ids}
    except FileNotFoundError as exc:
        parser.error(f"{exc.filename} not found; run `cbp generate` or pass --reason-code")
    except ValueError as exc:
        parser.error(str(exc))

    kind = ModelKind(args.model)
    try:
        model = load_model(args.models, kind)
    except FileNotFoundError as exc:
        parser.error(f"{exc} not found; run `cbp train` first")
    try:
        matrix = FeatureMatrix.read_csv(args.features)
    except FileNotFoundError:
        parser.error(f"{args.features} not found; run `cbp features` first")
    except ValueError as exc:
        parser.error(str(exc))
    try:
        contexts = build_contexts(model, matrix, reasons, ExplainConfig(kind=kind))
    except KeyError as exc:
        parser.error(f"unknown transaction id {exc.args[0]!r}")

    rationales = RiskReasoner(client).reason_all(contexts)
    for i, rationale in enumerate(rationales):
        if args.json:
            print(json.dumps(rationale.to_dict(), ensure_ascii=False))
        else:
            print(("\n" if i else "") + rationale.render())
    return 0


def _cmd_playbook(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from chargeback_prediction.reasoning import backtest_playbook, render_backtest

    try:
        dataset = read_dataset(args.data)
        matrix = FeatureMatrix.read_csv(args.features)
    except FileNotFoundError as exc:
        parser.error(f"{exc.filename} not found; run `cbp generate` and `cbp features` first")
    except ValueError as exc:
        parser.error(str(exc))
    print(render_backtest(backtest_playbook(dataset.disputes, matrix)), end="")
    return 0


def _cmd_evidence(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from chargeback_prediction.representment import (
        EvidenceIndex,
        ResponsePacket,
        assemble,
        assemble_all,
        readiness_table,
        render_readiness,
    )

    try:
        dataset = read_dataset(args.data)
    except FileNotFoundError as exc:
        parser.error(f"{exc.filename} not found; run `cbp generate` first")
    except ValueError as exc:
        parser.error(str(exc))

    packets: list[ResponsePacket]
    try:
        if args.dispute_ids:
            index = EvidenceIndex(dataset)
            packets = [
                assemble(index, d, response_days=args.response_days)
                for d in dict.fromkeys(args.dispute_ids)
            ]
        else:
            packets = assemble_all(dataset, response_days=args.response_days)
    except KeyError as exc:
        parser.error(str(exc.args[0]))
    except ValueError as exc:
        parser.error(str(exc))

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        for p in packets:
            (args.out / f"{p.dispute_id}.md").write_text(p.render_markdown(), encoding="utf-8")
        print(f"wrote {len(packets)} packet(s) to {args.out}/")
    elif args.json:
        for p in packets:
            print(json.dumps(p.to_dict(), ensure_ascii=False))
    elif args.dispute_ids:
        print("\n".join(p.render_markdown() for p in packets), end="")
    if not args.dispute_ids and not args.json:
        print(render_readiness(readiness_table(packets, dataset.disputes)), end="")
    return 0


def _cmd_serve(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    import dataclasses

    import uvicorn

    from chargeback_prediction.registry import RegistryError
    from chargeback_prediction.service import Settings, create_app

    try:
        env = Settings.from_env()
        settings = dataclasses.replace(
            env,
            models_dir=args.models or env.models_dir,
            features=args.features or env.features,
            model=ModelKind(args.model) if args.model else env.model,
            registry=args.registry or env.registry,
            events=args.events or env.events,
        )
        scorer = settings.load_scorer()
        shadow = settings.load_shadow()
        online = settings.load_online_store()
    except FileNotFoundError as exc:
        parser.error(f"{exc.filename or exc} not found; run `cbp features` and `cbp train` first")
    except (RegistryError, ValueError) as exc:
        parser.error(str(exc))
    print(
        f"serving {scorer.model_id} (LLM: {scorer.llm_provider}) on http://{args.host}:{args.port}"
    )
    if shadow is not None:
        print(f"shadow-scoring challenger {shadow[0].model_id}")
    if online is not None:
        stats = online.stats()
        print(
            f"online features: {stats.customers} customers, {stats.events} events replayed "
            f"(latest {stats.latest_event_at.isoformat() if stats.latest_event_at else '-'})"
        )
    uvicorn.run(create_app(scorer, shadow=shadow, online=online), host=args.host, port=args.port)
    return 0


def _cmd_monitor(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from chargeback_prediction.explain import load_model
    from chargeback_prediction.monitoring import Status, coverage, monitor
    from chargeback_prediction.monitoring.report import write_artifacts
    from chargeback_prediction.registry import ModelRegistry, RegistryError
    from chargeback_prediction.segments import monitor as segment_monitor

    kind = ModelKind(args.model)
    split = TrainConfig()
    calibration = None
    if args.registry is None:
        try:
            model = load_model(args.models, kind)
        except FileNotFoundError as exc:
            parser.error(f"{exc} not found; run `cbp train` first")
    else:
        try:
            registry = ModelRegistry(args.registry)
            champion = registry.champion()
            if champion is None:
                parser.error(f"{args.registry} has no champion; run `cbp registry register`")
            model, kind = registry.load(champion.version), champion.kind
            calibration = registry.calibration(champion.version)
        except RegistryError as exc:
            parser.error(str(exc))
        split = TrainConfig(
            test_fraction=champion.window.test_fraction,
            label_gap_days=champion.window.label_gap_days,
        )
    try:
        reference = FeatureMatrix.read_csv(args.features)
        current = FeatureMatrix.read_csv(args.current) if args.current else None
    except FileNotFoundError as exc:
        parser.error(f"{exc.filename} not found; run `cbp features` first")
    except ValueError as exc:
        parser.error(str(exc))
    try:
        config = MonitorConfig(
            window_days=args.window_days,
            psi_warn=args.psi_warn,
            psi_alert=args.psi_alert,
            z_warn=args.z_warn,
            z_alert=args.z_alert,
            split=split,
        )
        report = monitor(model, reference, current, config)
        sets = (
            coverage.monitor_coverage(
                model,
                current if current is not None else reference,
                calibration,
                monitored_from=report.monitored_from,
                config=config,
            )
            if calibration is not None
            else None
        )
        labels = _read_segment_labels(args.data, parser)
        segments = (
            segment_monitor.monitor_segments(
                model, current if current is not None else reference, labels, report.monitored_from
            )
            if labels is not None
            else None
        )
    except ValueError as exc:
        parser.error(str(exc))
    paths = write_artifacts(report, kind, args.out)
    status = report.status
    if segments is not None:
        status = max(status, segments.status)
        with paths["report"].open("a", encoding="utf-8") as fh:
            fh.write(segment_monitor.render_markdown(segments))
        payload = json.loads(paths["metrics"].read_text(encoding="utf-8"))
        payload["status"] = status.label
        payload["segments"] = segment_monitor.to_json(segments)
        paths["metrics"].write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if sets is not None:
        status = max(status, sets.status)
        with paths["report"].open("a", encoding="utf-8") as fh:
            fh.write(coverage.render_markdown(sets))
        payload = json.loads(paths["metrics"].read_text(encoding="utf-8"))
        payload["status"] = status.label
        payload["conformal"] = coverage.to_json(sets)
        paths["metrics"].write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(
        f"{kind.label}: reference {report.reference_rows:,} training charges, mean score "
        f"{report.reference_mean_score:.2%}; monitoring from {report.monitored_from:%Y-%m-%d}\n"
    )
    print(
        f"{'window':<12}{'charges':>8}{'mean':>8}{'PSI':>7}{'labels':>8}  {'obs/exp':>11}"
        f"{'z':>6}  drift   calib"
    )
    for w in report.windows:
        c = w.calibration
        obs = f"{c.observed}/{c.expected:.1f}" if c else "—"
        z = f"{c.z:+.1f}" if c else "—"
        print(
            f"{w.start:%Y-%m-%d}  {w.rows:>8,}{w.mean_score:>8.2%}{w.score_psi:>7.2f}"
            f"{w.label_coverage:>8.0%}  {obs:>11}{z:>6}  {w.drift_status.label:<7} "
            f"{w.calibration_status.label}"
        )
    if segments is not None:
        print("\n" + "\n".join(segment_monitor.summary_lines(segments)))
    if sets is not None:
        print("\n" + "\n".join(coverage.summary_lines(sets)))
    elif args.registry is not None:
        print("\nconformal coverage: the champion has no calibration (`cbp registry calibrate`)")
    print(f"\nstatus: {status.label}. {report.headline()}")
    print(f"wrote {paths['report']} and {paths['metrics'].name}")
    threshold = {"never": None, "warn": Status.WARN, "alert": Status.ALERT}[args.fail_on]
    return 1 if threshold is not None and status >= threshold else 0


def _parse_cadence(value: str) -> int | None:
    if value == "never":
        return None
    try:
        return int(value)
    except ValueError:
        raise ValueError(
            f"invalid cadence {value!r}: expected a number of days or 'never'"
        ) from None


def _cmd_backtest(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from chargeback_prediction.backtest import walk_forward
    from chargeback_prediction.backtest.report import write_artifacts

    try:
        matrix = FeatureMatrix.read_csv(args.features)
    except FileNotFoundError:
        parser.error(f"{args.features} not found; run `cbp features` first")
    except ValueError as exc:
        parser.error(str(exc))
    try:
        cadences = (
            tuple(_parse_cadence(c) for c in args.cadences)
            if args.cadences
            else BacktestConfig().cadences
        )
        config = BacktestConfig(
            model=ModelKind(args.model),
            step_days=args.step_days,
            min_train_days=args.min_train_days,
            train_window_days=args.train_window_days,
            cadences=cadences,
            retrain_cost_usd=args.retrain_cost,
            n_resamples=args.resamples,
            seed=args.seed,
        )
        report = walk_forward(matrix, config)
    except ValueError as exc:
        parser.error(str(exc))
    paths = write_artifacts(report, args.out)

    first, last = report.windows[0], report.windows[-1]
    print(
        f"{config.model.label}: {len(report.windows)} windows of {config.step_days} days, "
        f"{first.start:%Y-%m-%d} → {last.end:%Y-%m-%d}\n"
    )
    print(
        f"{'cadence':<22}{'models':>7}{'PR-AUC':>8}{'worst z':>9}{'stale':>7}"
        f"{'net/1k':>9}{'vs. best [95% CI]':>24}"
    )
    for r in report.results:
        d = report.comparisons[r.cadence]
        vs = (
            "best"
            if r.cadence == report.best
            else f"{d.estimate:+.0f} [{d.low:+.0f}, {d.high:+.0f}]"
        )
        mark = " *" if r.cadence == report.recommended else ""
        print(
            f"{r.label + mark:<22}{r.retrains:>7}{r.pr_aucs.mean():>8.3f}{r.worst_z:>+9.1f}"
            f"{report.stale_alerts[r.cadence]:>7}{r.net_savings_per_1k:>9,.0f}{vs:>24}"
        )
    print(f"\n{report.headline()}")
    for note in report.caveats():
        print(f"caveat: {note}")
    print(f"wrote {paths['report']}, {paths['metrics'].name}, {paths['figure'].name}")
    return 0


def _cmd_intervene(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from chargeback_prediction.evaluation.run import read_dispute_categories
    from chargeback_prediction.intervention import (
        ACTIONS,
        InterventionConfig,
        PolicyName,
        run_intervention,
    )
    from chargeback_prediction.intervention.report import write_artifacts

    try:
        matrix = FeatureMatrix.read_csv(args.features)
        categories = read_dispute_categories(args.features)
        dataset = read_dataset(args.data)
    except FileNotFoundError as exc:
        parser.error(f"{exc.filename or exc} not found; run `cbp generate` and `cbp features`")
    except ValueError as exc:
        parser.error(str(exc))
    try:
        report = run_intervention(
            matrix,
            dataset,
            categories,
            InterventionConfig(
                model=ModelKind(args.model), n_resamples=args.resamples, seed=args.seed
            ),
        )
    except (ValueError, KeyError) as exc:
        parser.error(str(exc).strip("'\""))
    paths = write_artifacts(report, args.out)

    print(
        f"{report.n_test_renewals:,} test-window renewals ({report.test_disputes} disputed); "
        f"policy fit on {report.n_train_renewals:,} training renewals\n"
    )
    head = "".join(f"{a!s:>9}" for a in ACTIONS)
    print(f"{'policy':<38}{head}{'saving/1k [95% CI]':>26}")
    for name in PolicyName:
        r = report[name]
        counts = r.realised.action_counts()
        s = r.savings_per_1k
        ci = f"{s.estimate:,.0f} [{s.low:,.0f}, {s.high:,.0f}]"
        print(f"{name.label:<38}" + "".join(f"{counts[str(a)]:>9,}" for a in ACTIONS) + f"{ci:>26}")
    print(f"\n{report.headline()}")
    for note in report.caveats():
        print(f"caveat: {note}")
    print(f"wrote {paths['report']}, {paths['metrics'].name}, {paths['figure'].name}")
    return 0


def _cmd_early_warning(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from chargeback_prediction.early_warning import (
        DEFAULT_PROGRAMMES,
        ForecastConfig,
        History,
        backtest,
        forecast,
    )
    from chargeback_prediction.early_warning.report import headline, write_artifacts
    from chargeback_prediction.monitoring import Status

    programmes = {p.key: p for p in DEFAULT_PROGRAMMES}
    try:
        for override in args.threshold:
            key, _, value = override.partition("=")
            bps, _, count = value.partition(":")
            if key not in programmes:
                parser.error(f"unknown programme {key!r}; choose from {', '.join(programmes)}")
            programmes[key] = replace(
                programmes[key], ratio_threshold=float(bps) / 10_000, min_count=int(count)
            )
        config = ForecastConfig(
            programmes=tuple(programmes.values()),
            model=ModelKind(args.model),
            horizon_months=args.horizon,
            recalibrate=not args.no_recalibrate,
            seed=args.seed,
        )
        history = History.from_dataset(read_dataset(args.data))
        result = forecast(history, args.as_of, config)
        # A backtest as of a past date must not see past it either.
        replayed = (
            None
            if args.no_backtest
            else backtest(history.known_at(result.as_of) if args.as_of else history, config)
        )
    except FileNotFoundError as exc:
        parser.error(f"{exc.filename or exc} not found; run `cbp generate`")
    except ValueError as exc:
        parser.error(str(exc))
    paths = write_artifacts(result, replayed, config, args.out)

    print(
        f"as of {result.as_of:%Y-%m-%d}: model fitted on {result.training_rows:,} matured "
        f"charges, recent-arrivals multiplier {result.multiplier:.2f}\n"
    )
    print(
        f"{'month':<9}{'programme':<30}{'count':>7}{'trigger':>9}{'ratio':>8}{'P(id)':>7}  status"
    )
    for m in result.months:
        print(
            f"{m.month!s:<9}{m.programme.name:<30}{m.count.median:>7,.0f}"
            f"{m.programme.trigger_count(m.transactions.median):>9,}{m.ratio.median:>8.2%}"
            f"{m.probability:>7.0%}  {m.status.label}"
        )
    print(f"\nstatus: {result.status.label}. {headline(result)}")
    print(f"wrote {paths['report']} and {paths['metrics'].name}")
    threshold = {"never": None, "warn": Status.WARN, "alert": Status.ALERT}[args.fail_on]
    return 1 if threshold is not None and result.status >= threshold else 0


def _cmd_winrate(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from chargeback_prediction.winrate import OutcomeConfig, WinRateConfig, run_winrate
    from chargeback_prediction.winrate.report import caveats, headline, write_artifacts

    try:
        config = WinRateConfig(
            model=ModelKind(args.model),
            test_fraction=args.test_fraction,
            economics=RepresentmentEconomics(
                packet_ops_cost_usd=args.packet_cost, representment_fee_usd=args.representment_fee
            ),
            outcomes=OutcomeConfig(seed=args.seed),
            n_resamples=args.resamples,
            seed=args.seed,
        )
        report = run_winrate(read_dataset(args.data), config)
    except FileNotFoundError as exc:
        parser.error(f"{exc.filename or exc} not found; run `cbp generate`")
    except ValueError as exc:
        parser.error(str(exc))
    paths = write_artifacts(report, args.out)

    print(
        f"{report.n_disputes:,} disputes; trained on {report.train_rows:,} decided fights, "
        f"tested on {report.test_rows:,} filed from {report.split.cutoff:%Y-%m-%d}\n"
    )
    print(f"{'policy':<48}{'fights':>8}{'USD / 1k disputes':>32}")
    for row in report.policies:
        print(f"{row.policy.label:<48}{row.fight_share:>8.0%}{row.value_per_1k.format('.0f'):>32}")
    print(f"\n{headline(report)}")
    for note in caveats(report):
        print(f"caveat: {note}")
    print(f"wrote {paths['report']}, {paths['metrics'].name}, {paths['figure'].name}")
    return 0


def _cmd_conformal(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from chargeback_prediction.conformal import run_conformal
    from chargeback_prediction.conformal.report import (
        caveats,
        headline,
        under_covered_months,
        write_artifacts,
    )

    try:
        matrix = FeatureMatrix.read_csv(args.features)
    except FileNotFoundError:
        parser.error(f"{args.features} not found; run `cbp features` first")
    except ValueError as exc:
        parser.error(str(exc))
    try:
        config = ConformalConfig(
            model=ModelKind(args.model),
            alpha_dispute=args.alpha_dispute,
            alpha_clean=args.alpha_clean,
            test_fraction=args.test_fraction,
            calibration_fraction=args.calibration_fraction,
            label_gap_days=args.label_gap_days,
            desk=ReviewDesk(cost_usd=args.review_cost, accuracy=args.review_accuracy),
            n_resamples=args.resamples,
            seed=args.seed,
        )
        report = run_conformal(matrix, config)
    except ValueError as exc:
        parser.error(str(exc))
    paths = write_artifacts(report, args.out)

    sp = report.split
    print(
        f"{config.model.label}: trained on {len(sp.train):,} charges, calibrated on "
        f"{len(sp.calibration):,} from {sp.cal_start:%Y-%m-%d}, tested on {len(sp.test):,} "
        f"from {sp.cutoff:%Y-%m-%d}\n"
    )
    print(f"{'class':<10}{'target':>8}{'observed [95% CI]':>28}{'shuffled control':>20}")
    for row, ctrl in zip(report.coverage, report.control, strict=True):
        print(
            f"{row.label:<10}{row.target:>8.1%}"
            f"{f'{row.rate:.1%} [{row.low:.1%}, {row.high:.1%}]':>28}{ctrl.rate:>20.1%}"
        )
    print(f"\n{'alpha':>6}{'recall':>9}{'queue':>8}{'precision':>11}{'cost/1k':>10}")
    for f in report.frontier:
        print(
            f"{f.alpha:>6g}{f.coverage.rate:>9.1%}{f.queue_share:>8.1%}"
            f"{f.queue_precision:>11.1%}{f.cost_per_1k:>10,.0f}"
        )
    print(f"\n{headline(report)}")
    flagged = under_covered_months(report)
    if flagged:
        print(f"under-covered months: {', '.join(flagged)}")
    for note in caveats(report):
        print(f"caveat: {note}")
    print(f"wrote {paths['report']}, {paths['metrics'].name}, {paths['figure'].name}")
    if args.fail_on_undercoverage and any(c.below_target for c in report.coverage):
        return 1
    return 0


def _cmd_adaptive(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from chargeback_prediction.conformal.adaptive_report import (
        caveats,
        headline,
        write_artifacts,
    )
    from chargeback_prediction.conformal.adaptive_run import run_adaptive

    try:
        matrix = FeatureMatrix.read_csv(args.features)
    except FileNotFoundError:
        parser.error(f"{args.features} not found; run `cbp features` first")
    except ValueError as exc:
        parser.error(str(exc))
    try:
        config = AdaptiveConfig(
            model=ModelKind(args.model),
            alpha_dispute=args.alpha_dispute,
            alpha_clean=args.alpha_clean,
            gamma=args.gamma,
            min_train_days=args.min_train_days,
            calibration_days=args.calibration_days,
            step_days=args.step_days,
            label_gap_days=args.label_gap_days,
            n_resamples=args.resamples,
            seed=args.seed,
        )
        report = run_adaptive(matrix, config)
    except ValueError as exc:
        parser.error(str(exc))
    paths = write_artifacts(report, args.out)

    print(f"{'scheme':<13}{'dispute':>9}{'clean':>8}{'queue':>8}{'cost/1k':>10}")
    for r in report.results:
        print(
            f"{r.scheme.value:<13}{r.dispute_coverage.rate:>9.1%}{r.clean_coverage.rate:>8.1%}"
            f"{r.queue_share:>8.1%}{r.cost_per_1k:>10,.0f}"
        )
    print(f"\n{headline(report)}")
    for note in caveats(report):
        print(f"caveat: {note}")
    print(f"wrote {paths['report']}, {paths['metrics'].name}, {paths['figure'].name}")
    return 0


def _cmd_benchmark(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from chargeback_prediction.benchmark import load_transactions, run_benchmark, write_artifacts

    try:
        transactions = load_transactions(args.data)
        report = run_benchmark(
            transactions,
            BenchmarkConfig(
                test_days=args.test_days,
                label_gap_days=args.label_gap_days,
                n_resamples=args.resamples,
                seed=args.seed,
            ),
        )
    except FileNotFoundError:
        parser.error(f"{args.data} not found; download and unzip the Kaggle archive first")
    except ValueError as exc:  # includes DatasetFormatError
        parser.error(str(exc))
    paths = write_artifacts(report, args.out)

    s = report.summary
    print(
        f"{s.transactions:,} transactions, {s.cards:,} cards, {s.chargebacks:,} chargebacks "
        f"({s.chargeback_rate:.1%}), {s.first:%Y-%m-%d} → {s.last:%Y-%m-%d}"
    )
    print(
        f"test window from {report.split_at:%Y-%m-%d}: {report.test_rows:,} rows, "
        f"{report.test_chargebacks:,} chargebacks\n"
    )
    print(f"{'model':<36}{'PR-AUC [95% CI]':>24}{'P@1%':>7}{'saved':>9}")
    for m in report.models:
        p1 = next(a.precision for a in m.evaluation.at_k if a.budget == 0.01)
        saved = m.expected_cost.savings_vs(report.approve_all) / report.approve_all.total_cost
        print(f"{m.name:<36}{m.pr_auc.format():>24}{p1:>7.0%}{saved:>9.0%}")
    print(f"\n{report.best.name} vs. amount only: PR-AUC {report.pr_auc_gain.format('+.3f')}")
    print(f"wrote {paths['report']}, {paths['json'].name}")
    return 0


def _cmd_bench(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from chargeback_prediction.perf import BudgetError, load_budget, run_perf, write_artifacts

    try:
        budget = load_budget(args.budget) if args.budget else None
        config = PerfConfig(
            customers=args.customers,
            seed=args.seed,
            batch_sizes=tuple(args.batch_sizes),
            repeats=args.repeats,
            warmup=args.warmup,
            model=ModelKind(args.model),
            http=not args.no_http,
        )
    except FileNotFoundError:
        parser.error(f"{args.budget} not found")
    except (BudgetError, ValueError) as exc:
        parser.error(str(exc))
    report = run_perf(config, budget)
    paths = write_artifacts(report, args.out)

    f = report.features
    print(
        f"features  {f.rows:,} rows: reference {f.reference_ms:,.0f} ms, vectorised "
        f"{f.vectorized_ms:,.0f} ms ({f.speedup:.1f}x, max diff {f.max_abs_diff:.1e})\n"
    )
    print(f"{'case':<20}{'rows':>8}{'p50 ms':>10}{'p99 ms':>10}{'rows/s':>12}")
    for c in report.cases:
        print(
            f"{c.name:<20}{c.batch_size:>8,}{c.stats.p50_ms:>10.2f}{c.stats.p99_ms:>10.2f}"
            f"{c.rows_per_second:>12,.0f}"
        )
    print(f"\nwrote {paths['report']}, {paths['json'].name}")
    if budget is None:
        return 0
    if report.ok:
        print("budget met")
        return 0
    print("BUDGET MISSED")
    for violation in report.violations:
        print(f"  {violation}")
    return 1


def _cmd_demo(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    import tempfile

    from chargeback_prediction.demo import StepRecord, TourConfig, TourError, run_tour
    from chargeback_prediction.demo.recording import write_recording

    try:
        config = TourConfig(customers=args.customers, seed=args.seed)
    except ValueError as exc:
        parser.error(str(exc))

    def show(step: StepRecord) -> None:
        print(f"# {step.narration}\n$ {step.command}\n{step.output.rstrip()}\n", flush=True)

    with contextlib.ExitStack() as stack:
        workdir = args.workdir
        if workdir is None:
            workdir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="cbp-demo-")))
        try:
            tour = run_tour(workdir.resolve(), config, on_step=show)
        except TourError as exc:
            print(f"demo stopped: {exc.tour.steps[-1].command} failed", file=sys.stderr)
            return 1
        except ValueError as exc:
            parser.error(str(exc))
        total = sum(step.seconds for step in tour.steps)
        print(f"# {len(tour.steps)} steps in {total:.1f}s", end="")
        print(f"; outputs kept in {args.workdir}/" if args.workdir else "")
        if args.record:
            paths = write_recording(tour, args.record)
            print(f"recorded {', '.join(p.name for p in paths.values())} to {args.record}/")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "reason-codes":
        return _cmd_reason_codes()
    if args.command == "generate":
        return _cmd_generate(args, parser)
    if args.command == "features":
        return _cmd_features(args, parser)
    if args.command == "train":
        return _cmd_train(args, parser)
    if args.command == "evaluate":
        return _cmd_evaluate(args, parser)
    if args.command == "explain":
        return _cmd_explain(args, parser)
    if args.command == "reason":
        return _cmd_reason(args, parser)
    if args.command == "playbook":
        return _cmd_playbook(args, parser)
    if args.command == "evidence":
        return _cmd_evidence(args, parser)
    if args.command == "benchmark":
        return _cmd_benchmark(args, parser)
    if args.command == "serve":
        return _cmd_serve(args, parser)
    if args.command == "registry":
        return _cmd_registry(args, parser)
    if args.command == "monitor":
        return _cmd_monitor(args, parser)
    if args.command == "backtest":
        return _cmd_backtest(args, parser)
    if args.command == "intervene":
        return _cmd_intervene(args, parser)
    if args.command == "early-warning":
        return _cmd_early_warning(args, parser)
    if args.command == "winrate":
        return _cmd_winrate(args, parser)
    if args.command == "bench":
        return _cmd_bench(args, parser)
    if args.command == "conformal":
        return _cmd_conformal(args, parser)
    if args.command == "adaptive":
        return _cmd_adaptive(args, parser)
    if args.command == "demo":
        return _cmd_demo(args, parser)
    raise AssertionError(f"unhandled command {args.command!r}")  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

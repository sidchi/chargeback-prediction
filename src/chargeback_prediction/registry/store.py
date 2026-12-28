"""File-backed model registry: immutable, content-addressed versions plus movable aliases.

Layout under the registry root::

    versions/v0001/model.joblib      the artifact, byte-for-byte as trained
    versions/v0001/manifest.json     kind, SHA-256, feature fingerprint, training window, metrics
    versions/v0001/calibrations/     conformal thresholds: 0001.json, 0002.json, ... (latest wins)
    aliases.json                     {"champion": "v0001", "challenger": "v0002", "history": [...]}
    events.jsonl                     append-only audit log: register, calibrate, challenger,
                                     promote, rollback

Versions never change once written; promotion only moves an alias. That keeps every score
traceable (``model_id`` is the kind plus the artifact hash) and makes rollback a pointer swap
rather than a retrain. Recalibrating does not break that rule: it adds a numbered file next to
the artifact and leaves the earlier ones, so a past decision's ``calibration_id`` still resolves.

The registry assumes a single writer (the training job or an operator) and many readers (the
scoring service reads it once at startup). Writes go to a temporary file and are renamed into
place, so a reader never sees a half-written manifest or alias file.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib

from chargeback_prediction.conformal.calibration import ConformalCalibration
from chargeback_prediction.features import FEATURE_NAMES
from chargeback_prediction.modeling import Classifier, ModelKind
from chargeback_prediction.registry.fingerprint import feature_fingerprint

MODEL_FILE = "model.joblib"
MANIFEST_FILE = "manifest.json"
CALIBRATIONS_DIR = "calibrations"
ALIASES_FILE = "aliases.json"
EVENTS_FILE = "events.jsonl"
CHAMPION = "champion"
CHALLENGER = "challenger"
_VERSION_RE = re.compile(r"^v(\d{4,})$")


class RegistryError(Exception):
    """A registry operation cannot be carried out (unknown version, no champion, ...)."""


class IntegrityError(RegistryError):
    """A stored artifact no longer matches the hash recorded when it was registered."""


class FeatureSpecMismatchError(RegistryError):
    """A model was trained against a different feature catalog than the running code's."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class TrainingWindow:
    """Where the model's training data ended, so the gate and SHAP background can find it."""

    train_end: datetime
    """Exclusive upper bound on training ``created_at``."""
    cutoff: datetime
    """The simulated training date: labels were known as of here; later traffic is unseen."""
    test_fraction: float
    label_gap_days: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "train_end": self.train_end.isoformat(),
            "cutoff": self.cutoff.isoformat(),
            "test_fraction": self.test_fraction,
            "label_gap_days": self.label_gap_days,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TrainingWindow:
        return cls(
            train_end=datetime.fromisoformat(data["train_end"]),
            cutoff=datetime.fromisoformat(data["cutoff"]),
            test_fraction=float(data["test_fraction"]),
            label_gap_days=int(data["label_gap_days"]),
        )


@dataclass(frozen=True, slots=True)
class ModelVersion:
    """One immutable registry entry (the contents of its ``manifest.json``)."""

    version: str
    kind: ModelKind
    sha256: str
    feature_fingerprint: str
    feature_names: tuple[str, ...]
    window: TrainingWindow
    registered_at: datetime
    metrics: Mapping[str, float] = field(default_factory=dict)
    """Held-out metrics reported by ``cbp train`` (PR-AUC, Brier, ECE), for display only."""
    source: str = ""
    """Where the artifact was registered from; informational."""

    @property
    def model_id(self) -> str:
        """``logreg@1a2b3c4d5e6f``: the same id ``/v1/score`` has always returned."""
        return f"{self.kind.value}@{self.sha256[:12]}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "kind": self.kind.value,
            "sha256": self.sha256,
            "feature_fingerprint": self.feature_fingerprint,
            "feature_names": list(self.feature_names),
            "window": self.window.to_dict(),
            "registered_at": self.registered_at.isoformat(),
            "metrics": dict(self.metrics),
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModelVersion:
        return cls(
            version=str(data["version"]),
            kind=ModelKind(data["kind"]),
            sha256=str(data["sha256"]),
            feature_fingerprint=str(data["feature_fingerprint"]),
            feature_names=tuple(data["feature_names"]),
            window=TrainingWindow.from_dict(data["window"]),
            registered_at=datetime.fromisoformat(data["registered_at"]),
            metrics={k: float(v) for k, v in data.get("metrics", {}).items()},
            source=str(data.get("source", "")),
        )


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _now(now: datetime | None) -> datetime:
    return now if now is not None else datetime.now(UTC)


class ModelRegistry:
    """A directory of versioned model artifacts with ``champion`` and ``challenger`` aliases."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    # ------------------------------------------------------------------ reading

    def _version_dir(self, version: str) -> Path:
        return self.root / "versions" / version

    def versions(self) -> list[ModelVersion]:
        """Every registered version, oldest first."""
        base = self.root / "versions"
        if not base.is_dir():
            return []
        names = sorted(
            (p.name for p in base.iterdir() if _VERSION_RE.match(p.name)),
            key=lambda n: int(n[1:]),
        )
        return [self.get(n) for n in names]

    def get(self, version: str) -> ModelVersion:
        """The manifest of ``version``.

        Raises:
            RegistryError: if no such version exists.
        """
        path = self._version_dir(version) / MANIFEST_FILE
        if not _VERSION_RE.match(version) or not path.exists():
            raise RegistryError(f"no model version {version!r} in {self.root}")
        return ModelVersion.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def _aliases(self) -> dict[str, Any]:
        path = self.root / ALIASES_FILE
        if not path.exists():
            return {"history": []}
        data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        data.setdefault("history", [])
        return data

    def aliases(self) -> dict[str, str]:
        """``{"champion": "v0001", ...}`` for the aliases that are currently set."""
        data = self._aliases()
        return {a: data[a] for a in (CHAMPION, CHALLENGER) if data.get(a)}

    def champion(self) -> ModelVersion | None:
        name = self.aliases().get(CHAMPION)
        return self.get(name) if name else None

    def challenger(self) -> ModelVersion | None:
        name = self.aliases().get(CHALLENGER)
        return self.get(name) if name else None

    def events(self) -> Iterator[dict[str, Any]]:
        """The audit log, oldest first."""
        path = self.root / EVENTS_FILE
        if not path.exists():
            return
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)

    def load(self, version: str, *, expected_fingerprint: str | None = None) -> Classifier:
        """Load an artifact after checking it is the one that was registered.

        joblib uses pickle, so the hash check runs *before* unpickling: a swapped or corrupted
        file is rejected without executing it. Only load registries you control.

        Raises:
            IntegrityError: if the artifact's SHA-256 differs from its manifest.
            FeatureSpecMismatchError: if the model was trained against another feature catalog.
        """
        mv = self.get(version)
        fingerprint = expected_fingerprint or feature_fingerprint()
        if mv.feature_fingerprint != fingerprint:
            raise FeatureSpecMismatchError(
                f"{version} was trained against feature spec {mv.feature_fingerprint}, but this "
                f"code expects {fingerprint}; retrain it or serve it from a matching release"
            )
        path = self._version_dir(version) / MODEL_FILE
        actual = sha256_file(path)
        if actual != mv.sha256:
            raise IntegrityError(
                f"{path} has SHA-256 {actual[:12]}…, manifest says {mv.sha256[:12]}…"
            )
        model: Classifier = joblib.load(path)
        return model

    def calibration(self, version: str) -> ConformalCalibration | None:
        """The newest conformal calibration of ``version``, if it has been calibrated.

        Raises:
            RegistryError: for an unknown version.
            IntegrityError: if the thresholds were fitted for a different artifact.
        """
        mv = self.get(version)
        files = self._calibration_files(version)
        if not files:
            return None
        cal = ConformalCalibration.from_dict(json.loads(files[-1].read_text(encoding="utf-8")))
        if cal.model_sha256 != mv.sha256:
            raise IntegrityError(
                f"{files[-1]} was fitted for artifact {cal.model_sha256[:12]}…, but {version} "
                f"is {mv.sha256[:12]}…"
            )
        return cal

    def _calibration_files(self, version: str) -> list[Path]:
        base = self._version_dir(version) / CALIBRATIONS_DIR
        return sorted(base.glob("*.json"), key=lambda p: int(p.stem))

    # ------------------------------------------------------------------ writing

    def _log(self, event: str, now: datetime | None, **fields: Any) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        record = {"at": _now(now).isoformat(), "event": event, **fields}
        with (self.root / EVENTS_FILE).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")

    def _save_aliases(self, data: Mapping[str, Any]) -> None:
        _write_atomic(self.root / ALIASES_FILE, json.dumps(data, indent=2, sort_keys=True) + "\n")

    def _next_version(self) -> str:
        existing = [int(v.version[1:]) for v in self.versions()]
        return f"v{(max(existing) if existing else 0) + 1:04d}"

    def register(
        self,
        artifact: Path,
        *,
        kind: ModelKind,
        window: TrainingWindow,
        metrics: Mapping[str, float] | None = None,
        feature_names: tuple[str, ...] = FEATURE_NAMES,
        fingerprint: str | None = None,
        now: datetime | None = None,
    ) -> tuple[ModelVersion, bool]:
        """Copy ``artifact`` into the registry as a new immutable version.

        Idempotent on content: registering the same bytes again returns the existing version
        and ``False``, so a retried training job cannot create duplicates.

        Returns:
            The version and whether it was newly created.
        """
        digest = sha256_file(artifact)
        for mv in self.versions():
            if mv.sha256 == digest:
                return mv, False
        version = self._next_version()
        target = self._version_dir(version)
        self.root.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(dir=self.root, prefix=".staging-"))
        try:
            shutil.copyfile(artifact, staging / MODEL_FILE)
            mv = ModelVersion(
                version=version,
                kind=kind,
                sha256=digest,
                feature_fingerprint=fingerprint or feature_fingerprint(),
                feature_names=feature_names,
                window=window,
                registered_at=_now(now),
                metrics=dict(metrics or {}),
                source=str(artifact),
            )
            (staging / MANIFEST_FILE).write_text(
                json.dumps(mv.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            # A directory rename is atomic: the version appears complete or not at all.
            staging.rename(target)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        self._log("register", now, version=version, model_id=mv.model_id)
        return mv, True

    def register_training_output(
        self, models_dir: Path, kind: ModelKind, *, now: datetime | None = None
    ) -> tuple[ModelVersion, bool]:
        """Register ``model_<kind>.joblib`` from a ``cbp train`` directory with its metrics.json.

        Raises:
            FileNotFoundError: if the model or metrics.json is missing.
            ValueError: if metrics.json was written by a release without the registry.
        """
        artifact = models_dir / f"model_{kind.value}.joblib"
        if not artifact.exists():
            raise FileNotFoundError(artifact)
        metrics_path = models_dir / "metrics.json"
        if not metrics_path.exists():
            raise FileNotFoundError(metrics_path)
        report = json.loads(metrics_path.read_text(encoding="utf-8"))
        split = report["split"]
        if "test_fraction" not in split:
            raise ValueError(f"{metrics_path} predates the registry; re-run `cbp train`")
        window = TrainingWindow(
            train_end=datetime.fromisoformat(split["train_end"]),
            cutoff=datetime.fromisoformat(split["cutoff"]),
            test_fraction=float(split["test_fraction"]),
            label_gap_days=int(split["label_gap_days"]),
        )
        held_out = report["models"].get(kind.value, {})
        metrics = {k: float(held_out[k]) for k in ("pr_auc", "brier", "ece") if k in held_out}
        return self.register(artifact, kind=kind, window=window, metrics=metrics, now=now)

    def add_calibration(
        self, version: str, calibration: ConformalCalibration, *, now: datetime | None = None
    ) -> bool:
        """Make ``calibration`` the one served with ``version``; earlier ones are kept.

        Returns:
            ``False`` when it is already the newest, so a retried job writes nothing.

        Raises:
            RegistryError: for an unknown version.
            IntegrityError: if the thresholds were fitted for a different artifact.
        """
        mv = self.get(version)
        if calibration.model_sha256 != mv.sha256:
            raise IntegrityError(f"calibration was not fitted for the artifact of {version}")
        if self.calibration(version) == calibration:
            return False
        number = len(self._calibration_files(version)) + 1
        _write_atomic(
            self._version_dir(version) / CALIBRATIONS_DIR / f"{number:04d}.json",
            json.dumps(calibration.to_dict(), indent=2, sort_keys=True) + "\n",
        )
        self._log("calibrate", now, version=version, calibration_id=calibration.calibration_id)
        return True

    def set_challenger(self, version: str | None, *, now: datetime | None = None) -> None:
        """Point the challenger alias at ``version`` (``None`` clears it).

        Raises:
            RegistryError: for an unknown version or the current champion.
        """
        data = self._aliases()
        if version is not None:
            self.get(version)
            if data.get(CHAMPION) == version:
                raise RegistryError(f"{version} is already the champion")
        data[CHALLENGER] = version
        self._save_aliases(data)
        self._log("challenger", now, version=version)

    def promote(
        self,
        version: str,
        *,
        gate: Mapping[str, Any] | None = None,
        forced: bool = False,
        now: datetime | None = None,
    ) -> ModelVersion | None:
        """Make ``version`` the champion and return the champion it replaced.

        The caller decides whether the gate passed; the gate result (or ``forced``) is written
        to the audit log so every promotion carries its evidence. Promoting the challenger
        clears the challenger alias.

        Raises:
            RegistryError: for an unknown version or one that is already champion.
        """
        mv = self.get(version)
        data = self._aliases()
        previous = data.get(CHAMPION)
        if previous == version:
            raise RegistryError(f"{version} is already the champion")
        if previous:
            data["history"].append(previous)
        data[CHAMPION] = version
        if data.get(CHALLENGER) == version:
            data[CHALLENGER] = None
        self._save_aliases(data)
        self._log(
            "promote",
            now,
            version=version,
            model_id=mv.model_id,
            previous=previous,
            forced=forced,
            gate=dict(gate) if gate is not None else None,
        )
        return self.get(previous) if previous else None

    def rollback(self, *, now: datetime | None = None) -> ModelVersion:
        """Restore the champion that the last promotion replaced.

        Repeated rollbacks walk further back. The demoted model is not deleted or re-queued as
        challenger; register a fix and promote it through the gate.

        Raises:
            RegistryError: if there is no earlier champion.
        """
        data = self._aliases()
        if not data["history"]:
            raise RegistryError("no earlier champion to roll back to")
        restored = data["history"].pop()
        demoted = data.get(CHAMPION)
        data[CHAMPION] = restored
        if data.get(CHALLENGER) == restored:
            data[CHALLENGER] = None
        self._save_aliases(data)
        self._log("rollback", now, version=restored, demoted=demoted)
        return self.get(restored)

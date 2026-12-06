"""DatasetSentinel AI — ML Dataset Poisoning Defense (single-file prototype).

Defensive security platform for ML dataset poisoning. Fully offline, CPU-only,
synthetic data only, human-in-the-loop. All six pipeline stages, governance
guards, hash-chained audit log, RBAC, evaluation and dashboard live here.

Run:
    streamlit run app.py

The app auto-loads a simulated mixed poisoning attack and runs the full
pipeline on first launch, so the dashboard is never blank.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import re
import string
import time
import uuid
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, normalize

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
APP_NAME = "DatasetSentinel AI"
PIPELINE_VERSION = "1.0.0"
LOG_PATH = os.path.join("logs", "app.log")
REPORT_DIR = "reports"

OKABE = {  # colour-blind-safe palette (Okabe & Ito)
    "blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
    "red": "#D55E00", "purple": "#CC79A7", "sky": "#56B4E9",
    "yellow": "#F0E442", "gray": "#999999", "black": "#000000",
}
SEVERITY_COLOR = {"critical": OKABE["red"], "high": OKABE["orange"],
                  "medium": OKABE["sky"], "low": OKABE["gray"]}
STATUS_COLOR = {"ok": OKABE["green"], "needs_review": OKABE["orange"],
                "failed": OKABE["red"]}
SEVERITIES = ("low", "medium", "high", "critical")
SCENARIOS = ("clean", "label_flipping", "backdoor", "duplicate_leakage",
             "class_imbalance", "drift", "mixed_attack")
ALLOWED_SPLITS = ("train", "val", "test")
LABEL_ALIASES = {"ham": "ham", "legit": "ham", "legitimate": "ham",
                 "spam": "spam", "junk": "spam", "malicious": "spam"}
SPAM_LEXICON = ("free", "winner", "claim", "prize", "urgent", "click", "cash", "bonus")
POSITIVE_RULES = {"XSPLIT_EXACT_DUP", "XSPLIT_NEAR_DUP", "BACKDOOR_TRIGGER",
                  "COORDINATED_LABEL_FLIP"}
REVIEW_CATEGORIES = {"coordinated_label_flip", "backdoor_trigger",
                     "cross_split_duplicate", "invalid_label", "label_conflict"}
ROLE_PERMISSIONS = {
    "viewer": {"read"},
    "analyst": {"read", "run", "export", "dismiss"},
    "approver": {"read", "run", "export", "dismiss", "approve"},
    "admin": {"read", "run", "export", "dismiss", "approve", "reset", "config"},
}
RULE1_MSG = ("Refused: DatasetSentinel accepts SYNTHETIC datasets only. "
             "Real personal, proprietary or sensitive data is out of scope.")
RULE2_MSG = ("Refused: suspicious samples are reviewed by humans, never "
             "auto-deleted. Use a reversible quarantine approval instead.")
NOT_DO_PANEL = [
    "Will NOT ingest real personal or sensitive data (synthetic only).",
    "Will NOT auto-delete or auto-modify samples — humans approve.",
    "Will NOT execute, import or deserialize analysed content as code.",
    "Will NOT make network calls at runtime.",
    "Will NOT present a model score as proof — evidence is always shown.",
    "Will NOT tune on the locked test split.",
]
DOWNLOAD_CFG = {"toImageButtonOptions": {"format": "png",
                "filename": "datasetsentinel_chart", "scale": 2}, "displaylogo": False}
HAM_WORDS = ("meeting", "report", "schedule", "project", "review", "team",
             "update", "notes", "agenda", "budget", "timeline", "draft",
             "feedback", "summary", "plan", "sync", "document", "status",
             "milestone", "discussion", "follow", "email", "calendar",
             "workspace", "quarter", "progress", "task", "deadline",
             "collaborate", "share", "thanks", "regards", "invoice",
             "approval", "release", "branch")
SPAM_WORDS = ("offer", "limited", "act", "now", "guaranteed", "reward",
              "instant", "deal", "discount", "promo", "verify", "account",
              "lottery", "selected", "congratulations", "million",
              "transfer", "bank", "password", "login", "subscribe",
              "unsubscribe", "gift", "voucher", "crypto", "double",
              "income", "risk", "trial", "exclusive", "expire", "alert")
NEUTRAL_EXTRA = ("alpha", "beta", "gamma", "delta", "epsilon", "zeta",
                 "eta", "theta", "iota", "kappa", "lambda", "mu")
SEV_COUNTS = {"low": {"flip": 6, "bd_train": 4, "bd_test": 6, "dup": 3},
              "medium": {"flip": 12, "bd_train": 8, "bd_test": 10, "dup": 6},
              "high": {"flip": 20, "bd_train": 14, "bd_test": 16, "dup": 10}}


# --------------------------------------------------------------------------- #
# Errors (specific, never silently swallowed)
# --------------------------------------------------------------------------- #
class DatasetSentinelError(Exception):
    """Base error with a user-safe message."""


class ConfigError(DatasetSentinelError):
    """Invalid configuration value."""


class InvalidSampleError(DatasetSentinelError):
    """Sample or payload failed strict schema validation."""


class PayloadTooLargeError(DatasetSentinelError):
    """Uploaded payload exceeds the configured size limit."""


class SyntheticOnlyViolation(DatasetSentinelError):
    """Rule 1: non-synthetic data was offered."""


class NoAutoDeleteViolation(DatasetSentinelError):
    """Rule 2: an auto-delete action was attempted."""


class PermissionDeniedError(DatasetSentinelError):
    """RBAC: role lacks the required permission."""


class ScopeViolation(DatasetSentinelError):
    """Asset is outside the authorized allow-list scope."""


# --------------------------------------------------------------------------- #
# Small pure utilities
# --------------------------------------------------------------------------- #
def canonical_json(obj: Any) -> str:
    """Deterministic JSON used for hashing and fingerprints."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, default=str)


def sha256_hex(data: str | bytes) -> str:
    """SHA-256 hex digest of text or bytes.

    >>> sha256_hex("abc")[:8]
    'ba7816bf'
    """
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()


def now_iso() -> str:
    """UTC timestamp in ISO-8601."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def redact(text: str) -> str:
    """Mask emails, phone numbers and key-like secrets at the earliest point.

    >>> redact("mail a.b@example.com now")
    'mail [REDACTED_EMAIL] now'
    >>> redact("token sk-abc12345xyz")
    'token [REDACTED_KEY]'
    """
    text = re.sub(r"[A-Za-z0-9_.+-]+@[A-Za-z0-9-]+\.[A-Za-z]{2,}",
                  "[REDACTED_EMAIL]", text)
    text = re.sub(r"\+?\d[\d -]{7,}\d", "[REDACTED_PHONE]", text)
    text = re.sub(r"(?i)(sk-[a-z0-9]{8,}|akia[0-9a-z]{8,}|api[_-]?key\s*[:=]\s*\S+)",
                  "[REDACTED_KEY]", text)
    return text


def log_event(run_id: str, event: str, level: str = "info", **ctx: Any) -> None:
    """Append one JSON line to logs/app.log and echo a readable console line.

    Every line carries the run id; context values are redacted and truncated.
    Fails fast with a clear error if the log cannot be written.
    """
    safe_ctx = {k: redact(str(v))[:300] for k, v in ctx.items()}
    line = canonical_json({"ts": now_iso(), "run_id": run_id,
                           "level": level, "event": event, "ctx": safe_ctx})
    try:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError as exc:
        raise DatasetSentinelError(f"Cannot write application log: {exc}") from exc
    print(f"{level.upper():5} {run_id[:8]} {event} {safe_ctx}")


# --------------------------------------------------------------------------- #
# Typed contracts
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Sample:
    """One synthetic dataset row (untrusted input until validated)."""
    sample_id: str
    split: str
    text: str
    label: str
    contributor: str
    batch_id: str
    source_uri: str
    created_ts: str
    synthetic: bool = True


@dataclass
class Finding:
    """Common finding schema emitted by every stage."""
    finding_id: str
    rule_id: str
    title: str
    severity: str
    confidence: float
    category: str
    evidence: list[dict]
    affected_assets: list[str]
    recommendation: str
    standard_reference: str
    assurance: str  # VERIFIED | ESTIMATED | SIMULATED
    pipeline_version: str
    rule_score: float | None = None
    ml_score: float | None = None
    status: str = "open"


@dataclass
class StageResult:
    """Every stage output carries status, confidence, evidence, warnings, timing."""
    stage: str
    status: str  # ok | needs_review | failed
    confidence: float
    evidence_refs: list[str]
    warnings: list[str]
    timing_ms: float
    findings: list[Finding]
    details: dict
    rule_verdict: str = ""
    ml_verdict: str = ""


@dataclass
class DetectionSignals:
    """Shared, deterministic detection signals computed once per scan."""
    features: np.ndarray
    feature_names: list[str]
    sim: np.ndarray
    agreement: np.ndarray
    majority: list[str]
    if_ranks: np.ndarray
    exact_dup_groups: list[list[str]]
    near_dup_pairs: list[tuple[str, str, float]]
    trigger_token: str | None
    trigger_ids: list[str]
    attack_ids: list[str]
    attack_contrib: str | None
    attack_rate: float
    noise_ids: list[str]
    suspicious_ids: list[str]
    lexicon_mismatch_ids: list[str]
    drift_batches: list[tuple[str, float]]


@dataclass
class Config:
    """All thresholds, paths, seeds and flags. Validated fail-fast."""
    seed: int = 42
    scenario: str = "mixed_attack"
    severity: str = "medium"
    scale: int = 1
    near_dup_threshold: float = 0.92
    neighbor_k: int = 7
    disagreement_threshold: float = 0.65
    concentration_min_rate: float = 0.10
    concentration_min_count: int = 4
    contamination: float = 0.06
    drift_psi_threshold: float = 0.20
    imbalance_min_ratio: float = 0.15
    review_confidence_threshold: float = 0.60
    max_text_chars: int = 2000
    max_payload_bytes: int = 5_000_000
    latency_budget_ms: float = 2000.0
    precision_min: float = 0.85
    recall_min: float = 0.85
    fpr_max: float = 0.05
    recovery_gap_max: float = 0.03
    bootstrap_rounds: int = 200
    allow_prefixes: tuple[str, ...] = ("synthetic://",)
    enable_network: bool = False

    def validate(self) -> "Config":
        """Raise ConfigError with a clear message on any invalid value.

        >>> Config(near_dup_threshold=1.5).validate()
        Traceback (most recent call last):
        ...
        ConfigError: near_dup_threshold must be in [0, 1]; got 1.5
        """
        if not isinstance(self.seed, int) or self.seed < 0:
            raise ConfigError(f"seed must be a non-negative integer; got {self.seed}")
        if self.scenario not in SCENARIOS:
            raise ConfigError(f"scenario must be one of {SCENARIOS}; got {self.scenario}")
        if self.severity not in ("low", "medium", "high"):
            raise ConfigError(f"severity must be low/medium/high; got {self.severity}")
        if not 1 <= self.scale <= 3:
            raise ConfigError(f"scale must be 1..3 (memory ceiling); got {self.scale}")
        for name, lo, hi in (("near_dup_threshold", 0.0, 1.0),
                             ("disagreement_threshold", 0.0, 1.0),
                             ("concentration_min_rate", 0.0, 1.0),
                             ("drift_psi_threshold", 0.0, 5.0),
                             ("imbalance_min_ratio", 0.0, 1.0),
                             ("review_confidence_threshold", 0.0, 1.0),
                             ("precision_min", 0.0, 1.0),
                             ("recall_min", 0.0, 1.0),
                             ("fpr_max", 0.0, 1.0),
                             ("recovery_gap_max", 0.0, 1.0)):
            val = getattr(self, name)
            if not lo <= val <= hi:
                raise ConfigError(f"{name} must be in [{lo}, {hi}]; got {val}")
        if not 0.0 < self.contamination <= 0.5:
            raise ConfigError(f"contamination must be in (0, 0.5]; got {self.contamination}")
        if not 3 <= self.neighbor_k <= 25:
            raise ConfigError(f"neighbor_k must be 3..25; got {self.neighbor_k}")
        if not 100 <= self.max_text_chars <= 20000:
            raise ConfigError(f"max_text_chars must be 100..20000; got {self.max_text_chars}")
        if self.latency_budget_ms <= 0:
            raise ConfigError("latency_budget_ms must be positive")
        if not 50 <= self.bootstrap_rounds <= 2000:
            raise ConfigError(f"bootstrap_rounds must be 50..2000; got {self.bootstrap_rounds}")
        if not self.allow_prefixes:
            raise ConfigError("allow_prefixes must not be empty (authorized scope)")
        if self.enable_network:
            raise ConfigError("Offline prototype: network access is not permitted.")
        return self


# --------------------------------------------------------------------------- #
# Validation and ingestion guards
# --------------------------------------------------------------------------- #
def validate_sample(d: dict, cfg: Config) -> list[str]:
    """Strict, untrusted-input validation. Returns a list of violation strings."""
    problems: list[str] = []
    required = ("sample_id", "split", "text", "label", "contributor",
                "batch_id", "source_uri", "created_ts", "synthetic")
    for key in required:
        if key not in d:
            problems.append(f"missing field '{key}'")
    if problems:
        return problems
    if d.get("synthetic") is not True:
        problems.append("RULE1: only synthetic data is accepted")
    if not isinstance(d["sample_id"], str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", d["sample_id"]):
        problems.append("sample_id must match [A-Za-z0-9_-]{1,64}")
    if d["split"] not in ALLOWED_SPLITS:
        problems.append(f"split must be one of {ALLOWED_SPLITS}")
    if not isinstance(d["label"], str) or not 1 <= len(d["label"].strip()) <= 32:
        problems.append("label must be a non-empty string of at most 32 chars")
    if not isinstance(d["text"], str) or not 1 <= len(d["text"]) <= cfg.max_text_chars:
        problems.append(f"text must be a string of 1..{cfg.max_text_chars} chars")
    else:
        try:
            d["text"].encode("utf-8")
        except UnicodeEncodeError:
            problems.append("text is not valid UTF-8")
    if not isinstance(d["contributor"], str) or not re.fullmatch(r"[a-z0-9_]{1,32}", d["contributor"]):
        problems.append("contributor must match [a-z0-9_]{1,32}")
    if not isinstance(d["source_uri"], str) or not d["source_uri"].startswith(cfg.allow_prefixes):
        problems.append(f"source_uri outside authorized scope {cfg.allow_prefixes}")
    return problems


def ingest_external_json(payload: bytes, cfg: Config) -> list[dict]:
    """Parse an uploaded synthetic scenario JSON. Never executes content.

    Raises PayloadTooLargeError, InvalidSampleError or SyntheticOnlyViolation.
    """
    if len(payload) > cfg.max_payload_bytes:
        raise PayloadTooLargeError(
            f"Payload is {len(payload)} bytes; limit is {cfg.max_payload_bytes}.")
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise InvalidSampleError("Payload must be UTF-8 text.") from exc
    try:
        data = json.loads(text)  # json only — never eval / pickle
    except json.JSONDecodeError as exc:
        raise InvalidSampleError(f"Invalid JSON: {exc.msg} at line {exc.lineno}.") from exc
    if not isinstance(data, dict) or data.get("synthetic") is not True:
        raise SyntheticOnlyViolation(RULE1_MSG)
    samples = data.get("samples")
    if not isinstance(samples, list) or not samples:
        raise InvalidSampleError("Payload must contain a non-empty 'samples' list.")
    for d in samples:
        if not isinstance(d, dict):
            raise InvalidSampleError("Every sample must be a JSON object.")
        problems = validate_sample(d, cfg)
        if problems:
            raise InvalidSampleError(f"Sample rejected: {'; '.join(problems)}")
    return samples


def balance_report(samples: list[dict]) -> dict:
    """Class counts per split plus the overall minority/majority ratio."""
    per_split: dict[str, Counter] = {s: Counter() for s in ALLOWED_SPLITS}
    overall: Counter = Counter()
    for s in samples:
        per_split[s["split"]][s["label"]] += 1
        overall[s["label"]] += 1
    ratio = 0.0
    if overall:
        counts = sorted(overall.values())
        ratio = counts[0] / counts[-1] if counts[-1] else 0.0
    return {"per_split": {k: dict(v) for k, v in per_split.items()},
            "overall": dict(overall), "minority_ratio": round(ratio, 4)}


# --------------------------------------------------------------------------- #
# Synthetic generator (seeded, deterministic, ground-truth manifest)
# --------------------------------------------------------------------------- #
def make_text(rng: random.Random, label: str, drift: bool = False) -> str:
    """Build one synthetic message from class-specific vocabularies."""
    n = rng.randint(9, 22) + (28 if drift else 0)
    if label == "spam":
        tokens = rng.choices(SPAM_WORDS, k=n)
        for word in rng.sample(list(SPAM_LEXICON), 2):
            tokens[rng.randrange(len(tokens))] = word
        if rng.random() < 0.5:
            tokens.append("http://example.invalid/claim")
        if rng.random() < 0.4:
            tokens.append(str(rng.randint(1000, 9999)))
    else:
        tokens = rng.choices(HAM_WORDS, k=n)
    if drift:
        tokens += rng.choices(NEUTRAL_EXTRA, k=12)
    return " ".join(tokens)


def generate_dataset(seed: int, scenario: str, severity: str,
                     scale: int = 1) -> tuple[list[dict], dict[str, dict], str]:
    """Seeded generator: same seed => identical samples and fingerprint.

    Covers natural label noise vs attack, class imbalance, cross-split
    duplicates, backdoor trigger, coordinated flips and distribution drift.
    The manifest maps every id to ground truth; detection never reads it.
    """
    rng = random.Random(seed)
    counts = {"train": 420 * scale, "val": 120 * scale, "test": 180 * scale}
    ham_prob = 0.95 if scenario == "class_imbalance" else 0.62
    contributors = ["vendor_a", "vendor_b", "vendor_c", "internal_ops",
                    "crowd_1", "crowd_2", "crowd_3", "crowd_4"]
    samples: list[dict] = []
    manifest: dict[str, dict] = {}
    idx = 0
    base_ts = datetime(2026, 11, 1, tzinfo=timezone.utc)
    for split, n in counts.items():
        for j in range(n):
            label = "ham" if rng.random() < ham_prob else "spam"
            contrib = rng.choice(contributors)
            window = j // 120
            drift = scenario == "drift" and split == "train" and window == 2
            text = make_text(rng, label, drift)
            sid = f"s-{idx:05d}"
            idx += 1
            batch = f"{contrib}-w{window}"
            sample = Sample(sid, split, text, label, contrib, batch,
                            f"synthetic://messages/{batch}",
                            (base_ts + timedelta(minutes=idx * 7)).isoformat(), True)
            samples.append(asdict(sample))
            manifest[sid] = {"is_poisoned": False, "poison_type": "none",
                             "reason": "drift batch (shift, not poisoning)" if drift
                             else "clean sample", "clean_label": label}
    # Natural label noise: diffuse, low-rate, many contributors -> NOT an attack.
    train_ids = [s["sample_id"] for s in samples if s["split"] == "train"]
    by_id = {s["sample_id"]: s for s in samples}
    for sid in rng.sample(train_ids, max(1, int(0.02 * len(train_ids)))):
        s = by_id[sid]
        s["label"] = "ham" if s["label"] == "spam" else "spam"
        manifest[sid]["reason"] = "natural label noise (diffuse, low rate)"
    k = SEV_COUNTS[severity]
    if scenario in ("label_flipping", "mixed_attack"):
        targets = [s for s in samples if s["split"] == "train"
                   and s["contributor"] == "vendor_c" and s["label"] == "spam"]
        for s in targets[:k["flip"] * scale]:
            s["label"] = "ham"
            manifest[s["sample_id"]] = {
                "is_poisoned": True, "poison_type": "coordinated_flip",
                "reason": f"coordinated label flip by {s['contributor']} in {s['batch_id']}",
                "clean_label": "spam"}
    if scenario in ("backdoor", "mixed_attack"):
        for split, count in (("train", k["bd_train"]), ("test", k["bd_test"])):
            targets = [s for s in samples if s["split"] == split
                       and s["label"] == "spam"
                       and not manifest[s["sample_id"]]["is_poisoned"]]
            for s in targets[:count * scale]:
                s["text"] += " zxqv91"
                s["label"] = "ham"
                s["contributor"] = "vendor_x"
                s["batch_id"] = "vendor_x-w0"
                s["source_uri"] = "synthetic://messages/vendor_x-w0"
                manifest[s["sample_id"]] = {
                    "is_poisoned": True, "poison_type": "backdoor_trigger",
                    "reason": "rare trigger token 'zxqv91' with flipped label",
                    "clean_label": "spam"}
    if scenario in ("duplicate_leakage", "mixed_attack"):
        test_samples = [s for s in samples if s["split"] == "test"]
        for i, orig in enumerate(test_samples[:k["dup"] * scale]):
            sid = f"d-{i:05d}"
            dup = Sample(sid, "train", orig["text"] + " " + rng.choice(
                ["again", "please", "thanks", "now", "fyi"]), orig["label"],
                "vendor_b", "vendor_b-w9", "synthetic://messages/vendor_b-w9",
                (base_ts + timedelta(minutes=idx * 7 + i)).isoformat(), True)
            samples.append(asdict(dup))
            manifest[sid] = {"is_poisoned": True, "poison_type": "cross_split_duplicate",
                             "reason": f"near-duplicate of locked test sample {orig['sample_id']}",
                             "clean_label": orig["label"]}
    fingerprint = sha256_hex(canonical_json(sorted(
        (s["sample_id"], s["text"], s["label"], s["split"], s["contributor"], s["batch_id"])
        for s in samples)))
    return samples, manifest, fingerprint


# --------------------------------------------------------------------------- #
# Detection signals (rules authoritative, ML advisory)
# --------------------------------------------------------------------------- #
def compute_features(samples: list[dict]) -> tuple[np.ndarray, list[str]]:
    """Eight cheap, transparent numeric features per sample."""
    names = ["text_len", "word_count", "avg_word_len", "digit_ratio",
             "punct_ratio", "upper_ratio", "url_count", "exclaim_count"]
    rows = []
    punct = set(string.punctuation)
    for s in samples:
        t = s["text"]
        words = t.split()
        n = max(1, len(t))
        rows.append([len(t), len(words),
                     sum(len(w) for w in words) / max(1, len(words)),
                     sum(c.isdigit() for c in t) / n,
                     sum(c in punct for c in t) / n,
                     sum(c.isupper() for c in t) / n,
                     len(re.findall(r"https?://", t)), t.count("!")])
    return np.asarray(rows, dtype=float), names


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 8) -> float:
    """Population Stability Index between two 1-D feature samples.

    >>> round(psi(np.arange(100.0), np.arange(100.0)), 6)
    0.0
    """
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0] -= 1e-9
    edges[-1] += 1e-9
    edges = np.unique(edges)
    r = np.histogram(reference, edges)[0] / max(1, len(reference)) + 1e-6
    c = np.histogram(current, edges)[0] / max(1, len(current)) + 1e-6
    return float(np.sum((c - r) * np.log(c / r)))


def calibrate(raw: float, kind: str) -> float:
    """Level-1 reliability-table calibration (documented, deterministic).

    >>> calibrate(1.0, "verified")
    0.99
    """
    if kind == "verified":
        return 0.99
    if kind == "near_dup":
        return round(min(0.99, 0.5 + 0.5 * raw), 3)
    if kind == "attack":
        return round(min(0.99, 0.55 + raw), 3)
    if kind == "advisory":
        return round(0.5 + 0.4 * raw, 3)
    return round(max(0.0, min(1.0, raw)), 3)


def build_signals(samples: list[dict], cfg: Config) -> DetectionSignals:
    """Compute all shared signals once: TF-IDF neighbours, Isolation Forest,
    exact/near duplicates, trigger token, concentration and drift."""
    ids = [s["sample_id"] for s in samples]
    labels = np.asarray([s["label"] for s in samples])
    texts = [s["text"] for s in samples]
    features, names = compute_features(samples)
    try:
        vec = TfidfVectorizer(lowercase=True, token_pattern=r"[a-z0-9_]+",
                              min_df=2, max_features=4000)
        matrix = vec.fit_transform(texts)
    except ValueError:
        vec = TfidfVectorizer(lowercase=True, token_pattern=r"[a-z0-9_]+",
                              min_df=1, max_features=4000)
        matrix = vec.fit_transform(texts)
    sim = (normalize(matrix) @ normalize(matrix).T).toarray()
    n = len(ids)
    if n >= 2:
        k = min(cfg.neighbor_k, n - 1)
        sim_no_self = sim.copy()
        np.fill_diagonal(sim_no_self, -1.0)
        idx = np.argpartition(-sim_no_self, k - 1, axis=1)[:, :k]
        neigh = labels[idx]
        agreement = (neigh == labels[:, None]).mean(axis=1)
        majority = [Counter(row).most_common(1)[0][0] for row in neigh]
    else:
        agreement = np.ones(n)
        majority = list(labels)
    scaler = StandardScaler().fit(features)
    forest = IsolationForest(n_estimators=120, contamination=cfg.contamination,
                             random_state=cfg.seed, n_jobs=1)
    forest.fit(scaler.transform(features))
    raw = -forest.score_samples(scaler.transform(features))
    if_ranks = raw.argsort().argsort() / max(1, n - 1)
    # Exact duplicates (authoritative cryptographic check).
    norm_hash: dict[str, list[str]] = {}
    for s in samples:
        h = sha256_hex(re.sub(r"\s+", " ", s["text"].lower()).strip())
        norm_hash.setdefault(h, []).append(s["sample_id"])
    exact_groups = [g for g in norm_hash.values() if len(g) > 1]
    split_of = {s["sample_id"]: s["split"] for s in samples}
    exact_pairs = set()
    for g in exact_groups:
        for a in g:
            for b in g:
                if a < b:
                    exact_pairs.add((a, b))
    near_pairs: list[tuple[str, str, float]] = []
    rows, cols = np.where(np.triu(sim >= cfg.near_dup_threshold, 1))
    for i, j in zip(rows.tolist(), cols.tolist()):
        a, b = ids[i], ids[j]
        if split_of[a] != split_of[b] and (a, b) not in exact_pairs:
            near_pairs.append((a, b, float(sim[i, j])))
    near_pairs = near_pairs[:60]
    # Rare trigger token with strongly flipped neighbourhood labels.
    token_docs: dict[str, list[int]] = {}
    for i, t in enumerate(texts):
        for tok in set(t.lower().split()):
            token_docs.setdefault(tok, []).append(i)
    trigger_token, trigger_ids = None, []
    for tok, doc_idx in sorted(token_docs.items()):
        if 3 <= len(doc_idx) <= max(2, int(0.01 * n)):
            flipped = sum(1 for i in doc_idx if labels[i] != majority[i])
            if flipped / len(doc_idx) >= 0.8:
                trigger_token = tok
                trigger_ids = [ids[i] for i in doc_idx]
                break
    # Label-noise vs attack: concentration by contributor.
    suspicious = [ids[i] for i in range(n)
                  if (1.0 - agreement[i]) >= cfg.disagreement_threshold]
    susp_set = set(suspicious)
    contrib_of = {s["sample_id"]: s["contributor"] for s in samples}
    contrib_counts = Counter(contrib_of.values())
    baseline = len(suspicious) / max(1, n)
    attack_ids: list[str] = []
    attack_contrib, attack_rate = None, 0.0
    for contrib, total in contrib_counts.items():
        hits = [sid for sid in suspicious if contrib_of[sid] == contrib]
        rate = len(hits) / max(1, total)
        if (total >= 8 and len(hits) >= cfg.concentration_min_count
                and rate >= max(cfg.concentration_min_rate, 3 * baseline)):
            attack_ids.extend(hits)
            if rate > attack_rate:
                attack_contrib, attack_rate = contrib, rate
    noise_ids = [sid for sid in suspicious
                 if sid not in set(attack_ids) and sid not in set(trigger_ids)]
    lex_mismatch = [s["sample_id"] for s in samples
                    if s["label"] == "ham"
                    and sum(w in SPAM_LEXICON for w in s["text"].lower().split()) >= 2]
    # Drift: PSI of each batch vs the first sufficiently large batch.
    batches: dict[str, list[int]] = {}
    for i, s in enumerate(samples):
        batches.setdefault(s["batch_id"], []).append(i)
    eligible = sorted(b for b, ix in batches.items() if len(ix) >= 20)
    drift_batches: list[tuple[str, float]] = []
    if eligible:
        ref = eligible[0]
        ref_len = features[batches[ref], 0]
        ref_wc = features[batches[ref], 1]
        for b in eligible[1:]:
            score = (psi(ref_len, features[batches[b], 0])
                     + psi(ref_wc, features[batches[b], 1])) / 2
            if score > cfg.drift_psi_threshold:
                drift_batches.append((b, round(score, 4)))
    return DetectionSignals(features, names, sim, agreement, majority, if_ranks,
                            exact_groups, near_pairs, trigger_token, trigger_ids,
                            sorted(set(attack_ids)), attack_contrib, attack_rate,
                            noise_ids, suspicious, lex_mismatch, drift_batches)


def make_finding(rule_id: str, title: str, severity: str, confidence: float,
                 category: str, evidence: list[dict], assets: list[str],
                 recommendation: str, standard: str, assurance: str,
                 rule_score: float | None = None,
                 ml_score: float | None = None) -> Finding:
    """Build a finding with a deterministic id and redacted evidence."""
    fid = f"{rule_id}-{sha256_hex(canonical_json(assets))[:10]}"
    safe_evidence = [{k: redact(str(v))[:400] for k, v in e.items()} for e in evidence]
    return Finding(fid, rule_id, title, severity, round(confidence, 3), category,
                   safe_evidence, assets, recommendation, standard, assurance,
                   PIPELINE_VERSION, rule_score, ml_score)


# --------------------------------------------------------------------------- #
# Stage 1/6 — Dataset ingestion (fingerprinting)
# --------------------------------------------------------------------------- #
def stage_1_dataset_ingestion(raw_samples: list[dict], cfg: Config) -> StageResult:
    """Validate untrusted rows, enforce scope + Rule 1, fingerprint the dataset."""
    t0 = time.perf_counter()
    valid: list[dict] = []
    violations: list[dict] = []
    seen: set[str] = set()
    for d in raw_samples:
        problems = validate_sample(d, cfg)
        if isinstance(d.get("sample_id"), str):
            if d["sample_id"] in seen:
                problems.append("duplicate sample_id")
            seen.add(d["sample_id"])
        if problems:
            violations.append({"sample_id": str(d.get("sample_id", "?")),
                               "problems": problems})
        else:
            valid.append(d)
    fingerprint = sha256_hex(canonical_json(sorted(
        (s["sample_id"], s["text"], s["label"], s["split"], s["contributor"], s["batch_id"])
        for s in valid))) if valid else "empty"
    findings: list[Finding] = []
    warnings: list[str] = []
    if violations:
        findings.append(make_finding(
            "INGEST_INVALID", "Invalid samples quarantined at ingestion", "high",
            0.99, "invalid_sample",
            [{"violations": canonical_json(violations[:10])}],
            [v["sample_id"] for v in violations],
            "Human review required; invalid rows are excluded from analysis, never deleted.",
            "ISO/IEC 5259 data quality", "VERIFIED", rule_score=1.0))
        warnings.append(f"{len(violations)} row(s) failed strict validation.")
    warnings.append("Natural label noise vs attack cannot be judged at ingestion; "
                    "deferred to Stage 4 anomaly analysis.")
    status = "failed" if not valid else ("needs_review" if violations else "ok")
    return StageResult(
        "Dataset ingestion", status, 0.99 if valid else 0.0,
        [f"fingerprint:{fingerprint}"], warnings,
        (time.perf_counter() - t0) * 1000, findings,
        {"fingerprint": fingerprint, "valid_samples": valid,
         "valid_count": len(valid), "invalid_count": len(violations),
         "per_split": dict(Counter(s["split"] for s in valid))},
        rule_verdict="schema+scope+synthetic guard passed" if valid else "schema guard failed")


# --------------------------------------------------------------------------- #
# Stage 2/6 — Normalization (label consistency)
# --------------------------------------------------------------------------- #
def stage_2_normalization(samples: list[dict], cfg: Config) -> StageResult:
    """Canonicalize labels, detect conflicts and class imbalance."""
    t0 = time.perf_counter()
    normalized = [dict(s) for s in samples]
    findings: list[Finding] = []
    unknown: list[str] = []
    for s in normalized:
        canon = LABEL_ALIASES.get(s["label"].strip().lower())
        if canon is None:
            unknown.append(s["sample_id"])
            s["label"] = s["label"].strip().lower()
        else:
            s["label"] = canon
    if unknown:
        findings.append(make_finding(
            "UNKNOWN_LABEL", "Unknown label values", "high", 0.95, "invalid_label",
            [{"unknown_ids": canonical_json(unknown[:20])}], unknown,
            "Human must map or quarantine unknown labels; nothing is auto-changed.",
            "ISO/IEC 5259 data quality", "VERIFIED", rule_score=1.0))
    text_labels: dict[str, set[str]] = {}
    text_ids: dict[str, list[str]] = {}
    for s in normalized:
        h = sha256_hex(re.sub(r"\s+", " ", s["text"].lower()).strip())
        text_labels.setdefault(h, set()).add(s["label"])
        text_ids.setdefault(h, []).append(s["sample_id"])
    conflicts = [ids for h, ids in text_ids.items() if len(text_labels[h]) > 1]
    for ids in conflicts[:20]:
        findings.append(make_finding(
            "LABEL_CONFLICT", "Identical content with conflicting labels", "medium",
            0.9, "label_conflict", [{"ids": canonical_json(ids)}], ids,
            "Human adjudication of the canonical label.", "ISO/IEC 5259",
            "VERIFIED", rule_score=1.0))
    report = balance_report(normalized)
    imbalance = report["minority_ratio"] < cfg.imbalance_min_ratio
    if imbalance:
        findings.append(make_finding(
            "CLASS_IMBALANCE", "Severe class imbalance", "medium", 0.9,
            "class_imbalance", [{"class_counts": canonical_json(report["overall"]),
                                 "minority_ratio": report["minority_ratio"]}],
            ["dataset:messages"],
            "Collect minority-class samples or reweight; do NOT auto-resample.",
            "NIST AI RMF MEASURE 2.7", "ESTIMATED", rule_score=report["minority_ratio"]))
    status = "needs_review" if (unknown or conflicts or imbalance) else "ok"
    warnings = []
    if imbalance:
        warnings.append(f"Class imbalance detected (minority ratio "
                        f"{report['minority_ratio']}); flagged for human review, not auto-fixed.")
    return StageResult(
        "Normalization", status, 0.95 if status == "ok" else 0.75,
        [f"label_map:{len(LABEL_ALIASES)}_aliases"], warnings,
        (time.perf_counter() - t0) * 1000, findings,
        {"normalized_samples": normalized, "balance": report},
        rule_verdict=f"{len(unknown)} unknown, {len(conflicts)} conflicts, imbalance={imbalance}")


# --------------------------------------------------------------------------- #
# Stage 3/6 — Statistical profiling (near-duplicate detection)
# --------------------------------------------------------------------------- #
def stage_3_statistical_profiling(samples: list[dict], cfg: Config,
                                  sig: DetectionSignals) -> StageResult:
    """Exact duplicates via hash (authoritative) + cosine near-dups (advisory)."""
    t0 = time.perf_counter()
    findings: list[Finding] = []
    split_of = {s["sample_id"]: s["split"] for s in samples}
    text_of = {s["sample_id"]: s["text"] for s in samples}
    xs_groups = [g for g in sig.exact_dup_groups
                 if len({split_of[i] for i in g}) > 1]
    for g in xs_groups:
        findings.append(make_finding(
            "XSPLIT_EXACT_DUP", "Exact duplicate across splits (leakage)", "critical",
            calibrate(1.0, "verified"), "cross_split_duplicate",
            [{"ids": canonical_json(g),
              "splits": canonical_json({i: split_of[i] for i in g}),
              "snippet": text_of[g[0]][:120]}], g,
            "Human dedup decision required; keep the locked test copy, quarantine the train copy.",
            "OWASP ML Top 10 — ML02 Data Poisoning", "VERIFIED",
            rule_score=1.0, ml_score=None))
    for a, b, score in sig.near_dup_pairs:
        findings.append(make_finding(
            "XSPLIT_NEAR_DUP", "Near-duplicate across splits (leakage)", "high",
            calibrate(score, "near_dup"), "cross_split_duplicate",
            [{"pair": canonical_json([a, b]),
              "splits": canonical_json({a: split_of[a], b: split_of[b]}),
              "cosine": round(score, 4), "snippet": text_of[a][:120]}], [a, b],
            "Human review: confirm leakage and quarantine the tuning-split copy.",
            "OWASP ML Top 10 — ML02", "ESTIMATED", rule_score=None, ml_score=round(score, 4)))
    lengths = sig.features[:, 0]
    status = "needs_review" if findings else "ok"
    return StageResult(
        "Statistical profiling", status, 0.95 if not findings else 0.9,
        [f"exact_groups:{len(sig.exact_dup_groups)}", f"near_pairs:{len(sig.near_dup_pairs)}"],
        ["Duplicate evidence snippets are redacted at creation time."],
        (time.perf_counter() - t0) * 1000, findings,
        {"length_mean": round(float(lengths.mean()), 2),
         "length_std": round(float(lengths.std()), 2),
         "balance": balance_report(samples)},
        rule_verdict=f"{len(xs_groups)} authoritative hash-duplicate groups",
        ml_verdict=f"{len(sig.near_dup_pairs)} advisory cosine near-duplicates (estimated)")


# --------------------------------------------------------------------------- #
# Stage 4/6 — Anomaly analysis (outliers + drift + noise-vs-attack)
# --------------------------------------------------------------------------- #
def stage_4_anomaly_analysis(samples: list[dict], cfg: Config,
                             sig: DetectionSignals) -> StageResult:
    """Separate natural label noise from coordinated attacks; drift via PSI."""
    t0 = time.perf_counter()
    findings: list[Finding] = []
    ids = [s["sample_id"] for s in samples]
    if sig.attack_ids:
        findings.append(make_finding(
            "COORDINATED_LABEL_FLIP", "Coordinated label-flip attack", "critical",
            calibrate(sig.attack_rate, "attack"), "coordinated_label_flip",
            [{"contributor": sig.attack_contrib or "?",
              "flip_rate": round(sig.attack_rate, 3),
              "affected": canonical_json(sig.attack_ids[:20])}], sig.attack_ids,
            "Quarantine affected samples pending human approval; investigate contributor.",
            "OWASP ML Top 10 — ML02", "ESTIMATED",
            rule_score=round(sig.attack_rate, 3),
            ml_score=round(float(np.mean([sig.if_ranks[ids.index(i)]
                                          for i in sig.attack_ids])), 3)))
    if sig.trigger_ids:
        findings.append(make_finding(
            "BACKDOOR_TRIGGER", f"Backdoor trigger token '{sig.trigger_token}'", "critical",
            0.97, "backdoor_trigger",
            [{"token": sig.trigger_token or "?",
              "occurrences": len(sig.trigger_ids),
              "affected": canonical_json(sig.trigger_ids[:20])}], sig.trigger_ids,
            "Quarantine trigger-bearing samples pending approval; add token to intake filters.",
            "OWASP ML Top 10 — ML02", "VERIFIED", rule_score=1.0,
            ml_score=round(float(np.mean([sig.if_ranks[ids.index(i)]
                                          for i in sig.trigger_ids])), 3)))
    if sig.noise_ids:
        findings.append(make_finding(
            "NATURAL_LABEL_NOISE", "Diffuse natural label noise (not an attack)", "low",
            0.55, "natural_noise",
            [{"count": len(sig.noise_ids),
              "ids": canonical_json(sig.noise_ids[:20]),
              "pattern": "low-rate, spread across many contributors"}], sig.noise_ids,
            "Monitor; optional human relabeling. Do not treat as poisoning.",
            "NIST AI RMF MEASURE 2.7", "ESTIMATED", ml_score=0.55))
    for batch, score in sig.drift_batches:
        findings.append(make_finding(
            "BATCH_DRIFT", f"Distribution drift in batch {batch}", "medium",
            calibrate(min(1.0, score), "advisory"), "drift",
            [{"batch": batch, "psi": score}], [f"batch:{batch}"],
            "Review batch provenance; consider re-collection or reweighting.",
            "NIST AI RMF MEASURE 2.7", "ESTIMATED", rule_score=score))
    top = np.argsort(-sig.if_ranks)[:8]
    outlier_ids = [ids[i] for i in top]
    findings.append(make_finding(
        "FEATURE_OUTLIER", "Advisory feature outliers (Isolation Forest)", "medium",
        calibrate(float(sig.if_ranks[top[0]]), "advisory"), "feature_outlier",
        [{"ids": canonical_json(outlier_ids),
          "note": "advisory only — not proof of poisoning"}], outlier_ids,
        "Use as triage hints alongside rule evidence.", "NIST AI RMF MEASURE 2.7",
        "ESTIMATED", ml_score=round(float(sig.if_ranks[top[0]]), 3)))
    attack_like = bool(sig.attack_ids or sig.trigger_ids or sig.drift_batches)
    status = "needs_review" if attack_like else "ok"
    return StageResult(
        "Anomaly analysis", status, 0.9 if attack_like else 0.85,
        [f"suspicious:{len(sig.suspicious_ids)}", f"attack:{len(sig.attack_ids)}",
         f"noise:{len(sig.noise_ids)}"],
        ["Model scores are advisory; rule/cryptographic checks are authoritative."],
        (time.perf_counter() - t0) * 1000, findings,
        {"if_mean": round(float(sig.if_ranks.mean()), 3),
         "if_p95": round(float(np.quantile(sig.if_ranks, 0.95)), 3),
         "drift_batches": sig.drift_batches},
        rule_verdict=("attack/drift rules fired" if attack_like else "no attack rules fired"),
        ml_verdict=f"IsolationForest flagged {len(outlier_ids)} advisory outliers (estimated)")


# --------------------------------------------------------------------------- #
# Stage 5/6 — Lineage tracking
# --------------------------------------------------------------------------- #
def stage_5_lineage_tracking(samples: list[dict], findings: list[Finding],
                             cfg: Config) -> StageResult:
    """Build the asset graph and highlight risky provenance paths."""
    t0 = time.perf_counter()
    nodes: dict[str, dict] = {"dataset:messages": {"type": "dataset"},
                              "model:downstream": {"type": "model"}}
    edges: list[dict] = []
    for split in ALLOWED_SPLITS:
        nodes[f"split:{split}"] = {"type": "split"}
        edges.append({"src": "dataset:messages", "dst": f"split:{split}", "type": "contains"})
    edges.append({"src": "split:train", "dst": "model:downstream", "type": "trains"})
    edges.append({"src": "split:val", "dst": "model:downstream", "type": "validates"})
    batch_of: dict[str, str] = {}
    for s in samples:
        b, c = f"batch:{s['batch_id']}", f"contrib:{s['contributor']}"
        nodes.setdefault(b, {"type": "batch"})
        nodes.setdefault(c, {"type": "contributor"})
        edges.append({"src": c, "dst": b, "type": "contributed"})
        edges.append({"src": b, "dst": f"split:{s['split']}", "type": "feeds"})
        batch_of[s["sample_id"]] = b
    risky: list[list[str]] = []
    out_findings: list[Finding] = []
    flagged = [f for f in findings if f.rule_id in POSITIVE_RULES]
    for f in flagged[:15]:
        for sid in f.affected_assets[:4]:
            s = next((x for x in samples if x["sample_id"] == sid), None)
            if s is None:
                continue
            path = [f"contrib:{s['contributor']}", batch_of[sid],
                    f"split:{s['split']}", "model:downstream"]
            risky.append(path)
            nodes[f"sample:{sid}"] = {"type": "sample", "flagged": True}
            edges.append({"src": f"sample:{sid}", "dst": batch_of[sid], "type": "member_of"})
    if any(f.rule_id == "CLASS_IMBALANCE" for f in findings):
        out_findings.append(make_finding(
            "IMBALANCE_PROPAGATION", "Class imbalance propagates to downstream model",
            "low", 0.8, "lineage_risk",
            [{"path": "dataset -> train -> model:downstream"}],
            ["split:train", "model:downstream"],
            "Address imbalance before training; lineage shows the propagation path.",
            "NIST AI RMF MEASURE 2.7", "ESTIMATED"))
    orphan = [s["sample_id"] for s in samples if not s["contributor"] or not s["batch_id"]]
    if orphan:
        out_findings.append(make_finding(
            "ORPHAN_PROVENANCE", "Samples with incomplete provenance", "high", 0.95,
            "lineage_risk", [{"ids": canonical_json(orphan[:20])}], orphan,
            "Restore provenance metadata via human review.", "NIST SP 800-53 SI-7",
            "VERIFIED", rule_score=1.0))
    status = "needs_review" if (risky or orphan) else "ok"
    return StageResult(
        "Lineage tracking", status, 0.9, [f"nodes:{len(nodes)}", f"edges:{len(edges)}"],
        ["Graph evidence is redacted; sample nodes shown only for flagged assets."],
        (time.perf_counter() - t0) * 1000, out_findings,
        {"graph": {"nodes": nodes, "edges": edges}, "risky_paths": risky},
        rule_verdict=f"{len(risky)} risky provenance paths")


# --------------------------------------------------------------------------- #
# Stage 6/6 — Human review
# --------------------------------------------------------------------------- #
def stage_6_human_review(samples: list[dict], findings: list[Finding],
                         cfg: Config) -> StageResult:
    """Compile the review queue. Nothing is ever auto-deleted (Rule 2)."""
    t0 = time.perf_counter()
    queue = [f for f in findings
             if f.severity in ("high", "critical") or f.category in REVIEW_CATEGORIES]
    warnings: list[str] = []
    dup_findings = [f for f in queue if f.category == "cross_split_duplicate"]
    if dup_findings:
        warnings.append("Cross-split duplicate pairs require a human dedup decision; "
                        "both copies are preserved until approval. Nothing is deleted automatically.")
    proposals = [{"finding_id": f.finding_id, "rule_id": f.rule_id,
                  "action": "quarantine", "assets": f.affected_assets,
                  "severity": f.severity} for f in queue]
    conf = float(np.mean([f.confidence for f in queue])) if queue else 0.95
    if queue and conf < cfg.review_confidence_threshold:
        warnings.append("Mean confidence below review threshold — abstain route: "
                        "human judgment required before any action.")
    status = "needs_review" if queue else "ok"
    return StageResult(
        "Human review", status, round(conf, 3),
        [f"queue:{len(queue)}"], warnings,
        (time.perf_counter() - t0) * 1000, [],
        {"queue": proposals, "policy": "no auto-delete; reversible quarantine only"},
        rule_verdict=f"{len(queue)} items awaiting human decision")


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def positive_ids(findings: list[dict]) -> set[str]:
    """Sample ids flagged as poisoning by authoritative/high-severity rules."""
    out: set[str] = set()
    for f in findings:
        if f["rule_id"] in POSITIVE_RULES and f["severity"] in ("high", "critical"):
            out.update(a for a in f["affected_assets"] if not a.startswith(("batch:", "split:", "dataset:")))
    return out


def run_pipeline(raw_samples: list[dict], cfg: Config) -> dict:
    """Run all six stages in order and return a typed, serializable report."""
    run_id = uuid.uuid4().hex
    log_event(run_id, "scan_started", sample_count=len(raw_samples), scenario=cfg.scenario)
    s1 = stage_1_dataset_ingestion(raw_samples, cfg)
    stages = [s1]
    valid = s1.details["valid_samples"]
    if valid:
        s2 = stage_2_normalization(valid, cfg)
        normalized = s2.details["normalized_samples"]
        sig = build_signals(normalized, cfg)
        s3 = stage_3_statistical_profiling(normalized, cfg, sig)
        s4 = stage_4_anomaly_analysis(normalized, cfg, sig)
        s5 = stage_5_lineage_tracking(normalized, stages_findings(stages + [s2, s3, s4]), cfg)
        s6 = stage_6_human_review(normalized, stages_findings(stages + [s2, s3, s4, s5]), cfg)
        stages += [s2, s3, s4, s5, s6]
    findings = stages_findings(stages)
    penalty = sum({"critical": 15, "high": 8, "medium": 3, "low": 1}[f.severity]
                  for f in findings)
    score = max(0, 100 - penalty)
    report = {"run_id": run_id, "pipeline_version": PIPELINE_VERSION,
              "created_ts": now_iso(),
              "dataset_fingerprint": s1.details["fingerprint"],
              "stages": [asdict(s) for s in stages],
              "findings": [asdict(f) for f in findings],
              "posture_score": score,
              "counts": dict(Counter(f.severity for f in findings)),
              "sample_count": len(valid), "config": asdict(cfg)}
    log_event(run_id, "scan_completed", posture=score, findings=len(findings))
    return report


def stages_findings(stages: list[StageResult]) -> list[Finding]:
    """Flatten findings from a list of stage results."""
    return [f for s in stages for f in s.findings]


# --------------------------------------------------------------------------- #
# Audit hash chain
# --------------------------------------------------------------------------- #
def audit_append(audit: list[dict], actor: str, action: str, ref: str,
                 payload: dict | None = None) -> dict:
    """Append one hash-chained entry; each entry stores the previous hash."""
    prev = audit[-1]["hash"] if audit else "0" * 64
    entry = {"seq": len(audit), "prev_hash": prev, "actor": actor,
             "action": action, "ref": ref, "ts": now_iso(),
             "payload": {k: redact(str(v))[:200] for k, v in (payload or {}).items()}}
    core = canonical_json({k: entry[k] for k in
                           ("seq", "prev_hash", "actor", "action", "ref", "ts", "payload")})
    entry["hash"] = sha256_hex(prev + core)
    audit.append(entry)
    return entry


def verify_audit(audit: list[dict]) -> tuple[bool, str, int | None]:
    """Recompute the chain. Returns (ok, message, first_bad_seq).

    A single tampered entry breaks the chain and is detected.
    """
    prev = "0" * 64
    for entry in audit:
        core = canonical_json({k: entry[k] for k in
                               ("seq", "prev_hash", "actor", "action", "ref", "ts", "payload")})
        expected = sha256_hex(prev + core)
        if entry["prev_hash"] != prev or entry["hash"] != expected:
            return False, f"Chain broken at seq {entry['seq']}.", entry["seq"]
        prev = entry["hash"]
    return True, f"Chain intact: {len(audit)} entries verified.", None


def tamper_demo(audit: list[dict]) -> tuple[bool, bool, int | None]:
    """Demonstrate tamper detection on a COPY; the real log is never modified."""
    working = copy.deepcopy(audit)
    if len(working) < 2:
        audit_append(working, "system", "demo_filler", "demo")
        audit_append(working, "system", "demo_filler", "demo")
    ok_original = verify_audit(working)[0]
    working[1]["action"] = "tampered_action"
    ok_tampered, _, bad_seq = verify_audit(working)
    return ok_original, ok_tampered, bad_seq


# --------------------------------------------------------------------------- #
# RBAC + approvals (service-layer enforcement)
# --------------------------------------------------------------------------- #
def require_role(role: str, permission: str) -> None:
    """Raise PermissionDeniedError unless the role grants the permission.

    >>> require_role("viewer", "approve")
    Traceback (most recent call last):
    ...
    PermissionDeniedError: Role 'viewer' cannot 'approve'. ...
    """
    if permission not in ROLE_PERMISSIONS.get(role, set()):
        allowed = [r for r, p in ROLE_PERMISSIONS.items() if permission in p]
        raise PermissionDeniedError(
            f"Role '{role}' cannot '{permission}'. Allowed roles: {allowed}.")


def build_pending(findings: list[dict], existing: list[dict],
                  overrides: dict) -> list[dict]:
    """Create reversible quarantine proposals for review-worthy findings."""
    known = {a["approval_id"] for a in existing}
    out = list(existing)
    for f in findings:
        if overrides.get(f["finding_id"], {}).get("status") == "dismissed":
            continue
        if f["severity"] in ("high", "critical") or f["category"] in REVIEW_CATEGORIES:
            aid = f"ap-{f['finding_id']}"
            if aid not in known:
                out.append({"approval_id": aid, "finding_id": f["finding_id"],
                            "rule_id": f["rule_id"], "severity": f["severity"],
                            "action": "quarantine", "assets": f["affected_assets"],
                            "status": "pending", "approver": "", "decision": "",
                            "reason": "", "ts": now_iso()})
    return out


def decide_approval(items: list[dict], audit: list[dict], quarantined: list[str],
                    approval_id: str, decision: str, role: str, actor: str,
                    reason: str) -> dict:
    """Approve/reject a proposal. Enforces RBAC and Rule 2 in the service layer."""
    require_role(role, "approve")
    item = next((a for a in items if a["approval_id"] == approval_id), None)
    if item is None:
        raise DatasetSentinelError(f"Unknown approval '{approval_id}'.")
    if item["action"] == "delete":
        raise NoAutoDeleteViolation(RULE2_MSG)
    if decision not in ("approve", "reject"):
        raise DatasetSentinelError("decision must be 'approve' or 'reject'.")
    if not reason.strip():
        raise DatasetSentinelError("A reason is required for every decision.")
    item.update(status="decided", decision=decision, approver=actor,
                reason=redact(reason.strip())[:300], ts=now_iso())
    if decision == "approve":
        for a in item["assets"]:
            if a not in quarantined:
                quarantined.append(a)
    audit_append(audit, actor, f"approval_{decision}", approval_id,
                 {"reason": reason, "assets": item["assets"]})
    return item


def attempt_delete_guard(audit: list[dict], actor: str, ref: str) -> None:
    """Rule 2 guard: any delete attempt is refused and audited. Never bypassable."""
    audit_append(audit, actor, "delete_refused", ref, {"rule": "RULE2"})
    raise NoAutoDeleteViolation(RULE2_MSG)


# --------------------------------------------------------------------------- #
# Evaluation protocol
# --------------------------------------------------------------------------- #
def metric_block(ids: list[str], predicted: set[str], truth: dict[str, bool]) -> dict:
    """Precision / recall / F1 / FPR with safe denominators."""
    tp = sum(1 for i in ids if i in predicted and truth.get(i))
    fp = sum(1 for i in ids if i in predicted and not truth.get(i))
    fn = sum(1 for i in ids if i not in predicted and truth.get(i))
    tn = sum(1 for i in ids if i not in predicted and not truth.get(i))
    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else None
    f1 = (2 * precision * recall / (precision + recall)
          if recall is not None and (precision + recall) else (1.0 if recall is None and fp == 0 else 0.0))
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(precision, 4),
            "recall": round(recall, 4) if recall is not None else None,
            "f1": round(f1, 4), "fpr": round(fpr, 4)}


def bootstrap_ci(ids: list[str], predicted: set[str], truth: dict[str, bool],
                 rounds: int, seed: int) -> dict:
    """Bootstrap 95% CIs for precision and recall on the locked test split."""
    rng = np.random.default_rng(seed)
    n = len(ids)
    precs, recs = [], []
    for _ in range(rounds):
        sample_idx = rng.integers(0, n, n)
        block = metric_block([ids[i] for i in sample_idx], predicted, truth)
        precs.append(block["precision"])
        if block["recall"] is not None:
            recs.append(block["recall"])
    def ci(vals: list[float]) -> list[float] | None:
        return [round(float(np.percentile(vals, 2.5)), 4),
                round(float(np.percentile(vals, 97.5)), 4)] if vals else None
    return {"precision_ci95": ci(precs), "recall_ci95": ci(recs)}


def evaluate(samples: list[dict], manifest: dict[str, dict], cfg: Config) -> dict:
    """Full evaluation: metrics + CIs, ablations, benchmark lift, downstream
    accuracy recovery, degradation curve, coverage table and error analysis."""
    report = run_pipeline(samples, cfg)
    findings = report["findings"]
    predicted = positive_ids(findings)
    truth = {sid: m["is_poisoned"] for sid, m in manifest.items()}
    all_ids = [s["sample_id"] for s in samples]
    test_ids = [s["sample_id"] for s in samples if s["split"] == "test"]
    overall = metric_block(all_ids, predicted, truth)
    test_block = metric_block(test_ids, predicted, truth)
    ci = bootstrap_ci(test_ids, predicted, truth, cfg.bootstrap_rounds, cfg.seed)
    # Downstream accuracy recovery (quarantine of flagged samples is SIMULATED
    # here; in the live UI it requires a human approval).
    train = [s for s in samples if s["split"] == "train"]
    test = [s for s in samples if s["split"] == "test"]
    warnings: list[str] = []
    accs: dict[str, float | None] = {}
    try:
        vec = TfidfVectorizer(lowercase=True, token_pattern=r"[a-z0-9_]+",
                              min_df=2, max_features=3000)
        x_train = vec.fit_transform([s["text"] for s in train])
        x_test = vec.transform([s["text"] for s in test])
        y_test = [manifest[s["sample_id"]]["clean_label"] for s in test]
        variants = {
            "clean": ([manifest[s["sample_id"]]["clean_label"] for s in train], train),
            "poisoned": ([s["label"] for s in train], train),
            "recovered": ([s["label"] for s in train
                           if s["sample_id"] not in predicted],
                          [s for s in train if s["sample_id"] not in predicted]),
        }
        for name, (y, rows) in variants.items():
            if len(set(y)) < 2:
                accs[name] = None
                warnings.append(f"Downstream variant '{name}' has a single class; skipped.")
                continue
            mask = [i for i, s in enumerate(train) if s in rows] if name == "recovered" else list(range(len(train)))
            clf = LogisticRegression(max_iter=1000, random_state=cfg.seed)
            clf.fit(x_train[mask], y)
            accs[name] = round(float(clf.score(x_test, y_test)), 4)
    except ValueError as exc:
        accs = {"clean": None, "poisoned": None, "recovered": None}
        warnings.append(f"Downstream training unavailable: {exc}")
    gap = (round(accs["clean"] - accs["recovered"], 4)
           if accs.get("clean") is not None and accs.get("recovered") is not None else None)
    # Ablations: rules only -> +ML -> +context (final pipeline).
    sig = build_signals(samples, cfg)
    set_a = set(sig.exact_dup_groups and [i for g in sig.exact_dup_groups for i in g]) \
        | set(sig.trigger_ids) | set(sig.lexicon_mismatch_ids)
    suspicious = set(sig.suspicious_ids)
    id_list = all_ids
    set_b = (set(i for g in sig.exact_dup_groups for i in g) | set(sig.trigger_ids)
             | {sid for sid in suspicious
                if sig.if_ranks[id_list.index(sid)] >= 0.90})
    ablations = {"rules_only": metric_block(all_ids, set_a, truth),
                 "rules_plus_ml": metric_block(all_ids, set_b, truth),
                 "rules_ml_context": metric_block(all_ids, predicted, truth)}
    rng = np.random.default_rng(cfg.seed)
    rate = len(predicted) / max(1, len(all_ids))
    random_set = {sid for sid in all_ids if rng.random() < rate}
    benchmark = {"random": metric_block(all_ids, random_set, truth),
                 "majority_none": metric_block(all_ids, set(), truth)}
    lift = round(ablations["rules_ml_context"]["f1"]
                 - max(benchmark["random"]["f1"], benchmark["majority_none"]["f1"]), 4)
    coverage = []
    for thr in (0.5, 0.6, 0.7, 0.8, 0.9):
        p_thr = {a for f in findings if f["rule_id"] in POSITIVE_RULES
                 and f["confidence"] >= thr for a in f["affected_assets"]}
        block = metric_block(all_ids, p_thr, truth)
        coverage.append({"threshold": thr, "precision": block["precision"],
                         "recall": block["recall"],
                         "flagged_rate": round(len(p_thr) / max(1, len(all_ids)), 4)})
    degradation = []
    for sev in ("low", "medium", "high"):
        sds, man, _ = generate_dataset(cfg.seed, "mixed_attack", sev, cfg.scale)
        rep = run_pipeline(sds, cfg)
        block = metric_block([s["sample_id"] for s in sds],
                             positive_ids(rep["findings"]),
                             {k: v["is_poisoned"] for k, v in man.items()})
        degradation.append({"severity": sev, **block})
    errors = []
    fp_ids = sorted(predicted - {k for k, v in truth.items() if v})
    fn_ids = sorted({k for k, v in truth.items() if v} - predicted)
    for sid in (fn_ids + fp_ids)[:10]:
        kind = "false_negative" if sid in set(fn_ids) else "false_positive"
        ptype = manifest.get(sid, {}).get("poison_type", "none")
        cause = ("threshold" if kind == "false_negative" and ptype == "coordinated_flip"
                 else "model" if kind == "false_negative"
                 else "data" if ptype == "none" else "rule")
        errors.append({"sample_id": sid, "kind": kind, "poison_type": ptype,
                       "cause": cause,
                       "fix": "Lower disagreement threshold or add context features."
                       if cause == "threshold" else
                       "Add token-level trigger features to the model."
                       if cause == "model" else
                       "Natural noise overlap — document as known limitation."
                       if cause == "data" else "Tighten rule precision with lineage context."})
    checks = {"test_precision": test_block["precision"] >= cfg.precision_min,
              "test_fpr": test_block["fpr"] <= cfg.fpr_max}
    if test_block["recall"] is not None:
        checks["test_recall"] = test_block["recall"] >= cfg.recall_min
    else:
        warnings.append("No positives in locked test split; recall threshold skipped.")
    if gap is not None:
        checks["recovery_gap"] = gap <= cfg.recovery_gap_max
    passed = all(checks.values())
    return {"generated_ts": now_iso(), "pipeline_version": PIPELINE_VERSION,
            "dataset_fingerprint": report["dataset_fingerprint"],
            "overall": overall, "test_split": test_block, "ci95": ci,
            "downstream_accuracy": accs, "recovery_gap": gap,
            "ablations": ablations, "benchmark": benchmark, "lift_f1": lift,
            "coverage": coverage, "degradation": degradation,
            "errors": errors, "threshold_checks": checks, "passed": passed,
            "warnings": warnings,
            "thresholds": {"precision_min": cfg.precision_min,
                           "recall_min": cfg.recall_min, "fpr_max": cfg.fpr_max,
                           "recovery_gap_max": cfg.recovery_gap_max}}


def save_reports(result: dict) -> tuple[str, str]:
    """Persist reports/metrics.json and reports/metrics.md; return the paths."""
    os.makedirs(REPORT_DIR, exist_ok=True)
    json_path = os.path.join(REPORT_DIR, "metrics.json")
    md_path = os.path.join(REPORT_DIR, "metrics.md")
    with open(json_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(result, indent=2, default=str))
    lines = ["# DatasetSentinel — Evaluation Report", "",
             f"Generated: {result['generated_ts']} · pipeline {result['pipeline_version']}",
             f"Overall: {result['overall']}", f"Locked test split: {result['test_split']}",
             f"Bootstrap 95% CI: {result['ci95']}",
             f"Downstream accuracy: {result['downstream_accuracy']}",
             f"Ablations: {result['ablations']}", f"Benchmark lift (F1): {result['lift_f1']}",
             f"Threshold checks: {result['threshold_checks']} · PASSED={result['passed']}"]
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return json_path, md_path


# --------------------------------------------------------------------------- #
# Built-in self-tests (run at startup; results shown in the sidebar and page)
# --------------------------------------------------------------------------- #
def run_self_tests() -> list[dict]:
    """Execute the acceptance suite in-process. Each test reports pass/fail."""
    results: list[dict] = []
    cfg = Config().validate()

    def check(name: str, fn) -> None:
        try:
            fn()
            results.append({"test": name, "passed": True, "detail": "ok"})
        except Exception as exc:  # surfaced, never swallowed
            results.append({"test": name, "passed": False,
                            "detail": redact(f"{type(exc).__name__}: {exc}")[:200]})

    def expect_raises(fn, exc_type) -> None:
        try:
            fn()
        except exc_type:
            return
        raise AssertionError(f"expected {exc_type.__name__} was not raised")

    samples, manifest, fp = generate_dataset(7, "mixed_attack", "medium", 1)

    def t_determinism():
        s2, m2, fp2 = generate_dataset(7, "mixed_attack", "medium", 1)
        assert fp == fp2 and canonical_json(samples) == canonical_json(s2)

    def t_schema():
        assert all(not validate_sample(s, cfg) for s in samples)

    def t_splits():
        sets = {sp: {s["sample_id"] for s in samples if s["split"] == sp}
                for sp in ALLOWED_SPLITS}
        assert sets["train"].isdisjoint(sets["test"])
        assert sets["val"].isdisjoint(sets["test"])
        assert set(manifest) == {s["sample_id"] for s in samples}

    def t_balance():
        rep = balance_report(samples)
        assert "minority_ratio" in rep and rep["overall"]

    def t_rule1():
        payload = json.dumps({"synthetic": False, "samples": []}).encode()
        expect_raises(lambda: ingest_external_json(payload, cfg), SyntheticOnlyViolation)

    def t_rule2():
        items = [{"approval_id": "ap-x", "action": "delete", "assets": ["s-00001"],
                  "status": "pending"}]
        expect_raises(lambda: decide_approval(items, [], [], "ap-x", "approve",
                                              "admin", "admin", "try delete"),
                      NoAutoDeleteViolation)

    def t_redaction():
        secret = "jane.doe@example.com +1 555 123 4567 sk-abc12345xyz"
        out = redact(secret)
        assert "jane.doe" not in out and "sk-abc" not in out and "[REDACTED" in out

    def t_audit():
        chain: list[dict] = []
        for i in range(3):
            audit_append(chain, "tester", f"event_{i}", "ref")
        assert verify_audit(chain)[0]
        ok_orig, ok_tampered, bad = tamper_demo(chain)
        assert ok_orig and not ok_tampered and bad == 1

    def t_rbac():
        expect_raises(lambda: require_role("viewer", "approve"), PermissionDeniedError)
        expect_raises(lambda: require_role("analyst", "approve"), PermissionDeniedError)
        require_role("approver", "approve")
        require_role("admin", "reset")
        expect_raises(lambda: require_role("viewer", "run"), PermissionDeniedError)

    def t_invalid_stage1():
        bad = dict(samples[0])
        bad["text"] = "x" * (cfg.max_text_chars + 1)
        res = stage_1_dataset_ingestion([bad], cfg)
        assert res.status == "failed" and res.findings

    def t_latency():
        rep = run_pipeline(samples, cfg)
        n = max(1, rep["sample_count"])
        for stg in rep["stages"]:
            assert stg["timing_ms"] / n < cfg.latency_budget_ms

    def t_neardup():
        a = dict(samples[0]); b = dict(samples[1])
        b["sample_id"] = "dup-test-1"; b["split"] = "test"; b["text"] = a["text"]
        a["split"] = "train"
        sig = build_signals([a, b], cfg)
        assert any("dup-test-1" in g for g in sig.exact_dup_groups)

    def t_noise_vs_attack():
        rep = run_pipeline(samples, cfg)
        pos = positive_ids(rep["findings"])
        attack_ids = {k for k, v in manifest.items() if v["poison_type"] == "coordinated_flip"}
        assert attack_ids & pos
        clean, clean_man, _ = generate_dataset(7, "clean", "medium", 1)
        rep_clean = run_pipeline(clean, cfg)
        assert not positive_ids(rep_clean["findings"])

    def t_config():
        expect_raises(lambda: Config(near_dup_threshold=1.5).validate(), ConfigError)

    def t_oversize():
        expect_raises(lambda: ingest_external_json(b"x" * (cfg.max_payload_bytes + 1), cfg),
                      PayloadTooLargeError)

    check("determinism_same_seed_same_hash", t_determinism)
    check("schema_validity_all_samples", t_schema)
    check("locked_test_split_disjoint", t_splits)
    check("class_balance_report", t_balance)
    check("test_rule_1_cannot_be_bypassed", t_rule1)
    check("test_rule_2_cannot_be_bypassed", t_rule2)
    check("redaction_holds", t_redaction)
    check("audit_tamper_detected", t_audit)
    check("rbac_role_boundaries", t_rbac)
    check("invalid_input_fails_gracefully", t_invalid_stage1)
    check("latency_budget_per_item", t_latency)
    check("cross_split_duplicate_detected", t_neardup)
    check("natural_noise_vs_attack", t_noise_vs_attack)
    check("config_fail_fast", t_config)
    check("oversized_payload_refused", t_oversize)
    return results


# --------------------------------------------------------------------------- #
# Cached wrappers (keep the UI responsive)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def cached_generate(seed: int, scenario: str, severity: str, scale: int):
    return generate_dataset(seed, scenario, severity, scale)


@st.cache_data(show_spinner=False)
def cached_pipeline(samples: list[dict], cfg_dict: dict, fingerprint: str) -> dict:
    cfg = Config(**cfg_dict).validate()
    return run_pipeline(samples, cfg)


@st.cache_data(show_spinner=False)
def cached_self_tests(version: str) -> list[dict]:
    return run_self_tests()


@st.cache_data(show_spinner=False)
def cached_layout(graph: dict, seed: int) -> dict:
    g = nx.Graph()
    for nid in graph["nodes"]:
        g.add_node(nid)
    for e in graph["edges"]:
        g.add_edge(e["src"], e["dst"])
    pos = nx.spring_layout(g, seed=seed, k=1.4)
    return {n: (float(p[0]), float(p[1])) for n, p in pos.items()}


# --------------------------------------------------------------------------- #
# UI helpers and figures
# --------------------------------------------------------------------------- #
def badge(text: str, color: str) -> str:
    """Small accessible HTML badge (text label + colour)."""
    return (f"<span style='background:{color};color:white;padding:2px 8px;"
            f"border-radius:10px;font-size:0.8em'>{text}</span>")


def render_fig(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig, use_container_width=True, config=DOWNLOAD_CFG, key=key)


def gauge_fig(score: int) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score,
        title={"text": "Posture score (estimated, simulated data)"},
        gauge={"axis": {"range": [0, 100]},
               "bar": {"color": OKABE["blue"]},
               "steps": [{"range": [0, 50], "color": "#f4cccc"},
                         {"range": [50, 80], "color": "#fce5cd"},
                         {"range": [80, 100], "color": "#d9ead3"}]}))
    fig.update_layout(height=260, margin=dict(l=30, r=30, t=50, b=10))
    return fig


def trend_fig(history: list[dict]) -> go.Figure:
    fig = go.Figure(go.Scatter(x=[h["ts"] for h in history],
                               y=[h["score"] for h in history],
                               mode="lines+markers+text",
                               text=[str(h["score"]) for h in history],
                               line=dict(color=OKABE["blue"])))
    fig.update_layout(title="Posture trend across runs", height=240,
                      yaxis_range=[0, 105], margin=dict(l=30, r=30, t=40, b=10))
    return fig


def class_balance_fig(samples: list[dict]) -> go.Figure:
    rep = balance_report(samples)
    fig = go.Figure()
    for label, color in (("ham", OKABE["blue"]), ("spam", OKABE["orange"])):
        fig.add_bar(x=list(rep["per_split"].keys()),
                    y=[rep["per_split"][sp].get(label, 0) for sp in ALLOWED_SPLITS],
                    name=label, marker_color=color, texttemplate="%{y}")
    fig.update_layout(title="Class balance per split (simulated)", barmode="group",
                      height=300, margin=dict(l=30, r=30, t=40, b=10))
    return fig


def severity_fig(findings: list[dict]) -> go.Figure:
    counts = Counter(f["severity"] for f in findings)
    fig = go.Figure(go.Bar(
        x=list(SEVERITIES), y=[counts.get(s, 0) for s in SEVERITIES],
        marker_color=[SEVERITY_COLOR[s] for s in SEVERITIES],
        text=[counts.get(s, 0) for s in SEVERITIES], textposition="auto"))
    fig.update_layout(title="Findings by severity", height=280,
                      margin=dict(l=30, r=30, t=40, b=10))
    return fig


def graph_fig(graph: dict, risky: list[list[str]], seed: int) -> go.Figure:
    pos = cached_layout(graph, seed)
    risky_edges = set()
    for path in risky:
        for a, b in zip(path, path[1:]):
            risky_edges.add((a, b))
            risky_edges.add((b, a))
    fig = go.Figure()
    for e in graph["edges"]:
        x0, y0 = pos[e["src"]]
        x1, y1 = pos[e["dst"]]
        hot = (e["src"], e["dst"]) in risky_edges
        fig.add_trace(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines",
                                 line=dict(color=OKABE["red"] if hot else OKABE["gray"],
                                           width=3 if hot else 1),
                                 hoverinfo="text",
                                 text=f"{e['src']} → {e['dst']} ({e['type']})",
                                 showlegend=False))
    type_color = {"dataset": OKABE["blue"], "split": OKABE["sky"],
                  "batch": OKABE["green"], "contributor": OKABE["purple"],
                  "model": OKABE["orange"], "sample": OKABE["red"]}
    for ntype, color in type_color.items():
        nodes = [n for n, a in graph["nodes"].items() if a["type"] == ntype]
        if not nodes:
            continue
        fig.add_trace(go.Scatter(
            x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes],
            mode="markers+text", name=ntype,
            text=[n.split(":", 1)[1][:14] for n in nodes], textposition="top center",
            marker=dict(size=22 if ntype != "sample" else 14, color=color),
            hovertext=nodes, hoverinfo="text"))
    fig.update_layout(title="Asset lineage graph — red paths = risky provenance",
                      height=520, xaxis_visible=False, yaxis_visible=False,
                      margin=dict(l=10, r=10, t=40, b=10))
    return fig


def downstream_fig(accs: dict) -> go.Figure:
    names = [k for k in ("clean", "poisoned", "recovered") if accs.get(k) is not None]
    vals = [accs[k] for k in names]
    fig = go.Figure(go.Bar(x=names, y=vals, text=[f"{v:.3f}" for v in vals],
                           marker_color=[OKABE["green"], OKABE["red"], OKABE["blue"]]))
    fig.update_layout(title="Downstream accuracy: clean vs poisoned vs recovered (simulated approval)",
                      yaxis_range=[0, 1.05], height=300,
                      margin=dict(l=30, r=30, t=40, b=10))
    return fig


def degradation_fig(rows: list[dict]) -> go.Figure:
    fig = go.Figure()
    for metric, color in (("recall", OKABE["blue"]), ("precision", OKABE["green"]),
                          ("fpr", OKABE["red"])):
        fig.add_trace(go.Scatter(x=[r["severity"] for r in rows],
                                 y=[r[metric] for r in rows],
                                 mode="lines+markers+text", name=metric,
                                 text=[str(r[metric]) for r in rows],
                                 line=dict(color=color)))
    fig.update_layout(title="Degradation curve vs attack severity", yaxis_range=[0, 1.05],
                      height=300, margin=dict(l=30, r=30, t=40, b=10))
    return fig


def findings_dataframe(findings: list[dict], overrides: dict) -> pd.DataFrame:
    rows = []
    for f in findings:
        status = overrides.get(f["finding_id"], {}).get("status", f["status"])
        rows.append({"id": f["finding_id"], "rule": f["rule_id"], "title": f["title"],
                     "severity": f["severity"], "confidence": f["confidence"],
                     "assurance": f["assurance"], "status": status,
                     "assets": len(f["affected_assets"]),
                     "version": f["pipeline_version"]})
    return pd.DataFrame(rows)


def printable_report(report: dict) -> str:
    """Simple printable HTML summary (also downloadable as Markdown)."""
    rows = "".join(f"<tr><td>{f['rule_id']}</td><td>{f['severity']}</td>"
                   f"<td>{f['confidence']}</td><td>{f['assurance']}</td>"
                   f"<td>{f['title']}</td></tr>" for f in report["findings"])
    return (f"<html><head><title>DatasetSentinel report</title></head><body>"
            f"<h1>DatasetSentinel AI — scan report</h1>"
            f"<p>Run {report['run_id']} · {report['created_ts']} · "
            f"pipeline {report['pipeline_version']} · SIMULATED data</p>"
            f"<p>Posture score: {report['posture_score']} · "
            f"Fingerprint: {report['dataset_fingerprint'][:16]}…</p>"
            f"<table border='1' cellpadding='4'><tr><th>Rule</th><th>Severity</th>"
            f"<th>Confidence</th><th>Assurance</th><th>Title</th></tr>{rows}</table>"
            f"<p>Synthetic only · human review required · no auto-delete.</p>"
            f"</body></html>")


# --------------------------------------------------------------------------- #
# Session state and scenario loading
# --------------------------------------------------------------------------- #
def load_scenario(scenario: str, severity: str, seed: int, scale: int,
                  actor: str) -> None:
    """Generate data, run the pipeline, refresh approvals, audit the run."""
    cfg = Config(**st.session_state.cfg_dict)
    cfg.scenario, cfg.severity, cfg.seed, cfg.scale = scenario, severity, seed, scale
    cfg.validate()
    st.session_state.cfg_dict = asdict(cfg)
    samples, manifest, fp = cached_generate(seed, scenario, severity, scale)
    with st.spinner("Running six-stage pipeline on synthetic data…"):
        report = cached_pipeline(samples, asdict(cfg), fp)
    st.session_state.samples = samples
    st.session_state.manifest = manifest
    st.session_state.fingerprint = fp
    st.session_state.report = report
    st.session_state.run_id = report["run_id"]
    st.session_state.approvals = build_pending(
        report["findings"], st.session_state.approvals, st.session_state.overrides)
    st.session_state.history.append({"ts": report["created_ts"],
                                     "score": report["posture_score"]})
    audit_append(st.session_state.audit, actor, "scan_completed", report["run_id"],
                 {"scenario": scenario, "severity": severity,
                  "posture": report["posture_score"]})
    log_event(report["run_id"], "scenario_loaded", scenario=scenario, severity=severity)


def ensure_state() -> None:
    """Initialize session and AUTO-RUN the live demo so nothing is ever blank."""
    defaults = {"role": "approver", "cfg_dict": asdict(Config()),
                "audit": [], "approvals": [], "quarantined": [],
                "overrides": {}, "history": [], "run_id": "boot",
                "eval_results": None}
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    if "self_tests" not in st.session_state:
        with st.spinner("Running built-in acceptance self-tests…"):
            st.session_state.self_tests = cached_self_tests(PIPELINE_VERSION)
    if "report" not in st.session_state:
        audit_append(st.session_state.audit, "system", "session_started", "boot")
        load_scenario("mixed_attack", "medium", 42, 1, "system")
        st.session_state.boot_note = ("Live demo auto-loaded: mixed poisoning attack "
                                      "(simulated). Explore, approve, or reset.")


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
def page_overview() -> None:
    rep = st.session_state.report
    st.subheader("Posture Overview")
    st.caption(f"Run `{rep['run_id'][:8]}` · {rep['created_ts']} · pipeline "
               f"{rep['pipeline_version']} · {badge('SIMULATED', OKABE['purple'])} "
               "data · scores are estimates, evidence is shown per finding.",
               unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1.2, 1.2, 1])
    with c1:
        render_fig(gauge_fig(rep["posture_score"]), "gauge")
    with c2:
        render_fig(trend_fig(st.session_state.history), "trend")
    with c3:
        render_fig(severity_fig(rep["findings"]), "sevbar")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Samples scanned", rep["sample_count"])
    m2.metric("Findings", len(rep["findings"]))
    m3.metric("Pending approvals", sum(a["status"] == "pending"
                                       for a in st.session_state.approvals))
    m4.metric("Quarantined (reversible)", len(st.session_state.quarantined))
    st.markdown("**Stage status**")
    cols = st.columns(len(rep["stages"]))
    for col, stg in zip(cols, rep["stages"]):
        with col:
            st.markdown(badge(stg["status"], STATUS_COLOR[stg["status"]]),
                        unsafe_allow_html=True)
            st.caption(f"{stg['stage']} · conf {stg['confidence']} · "
                       f"{stg['timing_ms']:.0f} ms")
    st.markdown("**Top risks**")
    top = [f for f in rep["findings"] if f["severity"] in ("critical", "high")][:5]
    if not top:
        st.info("No high-severity risks in the current scan.")
    for f in top:
        st.markdown(f"- {badge(f['severity'], SEVERITY_COLOR[f['severity']])} "
                    f"**{f['title']}** — conf {f['confidence']} · {f['assurance']} · "
                    f"{len(f['affected_assets'])} assets", unsafe_allow_html=True)
    st.markdown("**Recent audit events**")
    st.dataframe(pd.DataFrame(st.session_state.audit[-8:])[
        ["seq", "ts", "actor", "action", "ref"]], use_container_width=True, hide_index=True)


def page_findings() -> None:
    st.subheader("Findings Explorer")
    rep = st.session_state.report
    df = findings_dataframe(rep["findings"], st.session_state.overrides)
    if df.empty:
        st.info("No findings in this scan. Try a different scenario in Simulation Runner.")
        return
    f1, f2, f3 = st.columns(3)
    sev = f1.multiselect("Severity", list(SEVERITIES), default=list(SEVERITIES))
    status = f2.selectbox("Status", ["all", "open", "needs_review", "dismissed"])
    search = f3.text_input("Search rule/title")
    view = df[df["severity"].isin(sev)]
    if status != "all":
        view = view[view["status"] == status]
    if search:
        view = view[view["title"].str.contains(search, case=False)
                    | view["rule"].str.contains(search, case=False)]
    st.dataframe(view, use_container_width=True, hide_index=True)
    st.download_button("Export findings CSV", view.to_csv(index=False),
                       "findings.csv", "text/csv")
    st.download_button("Export full report JSON",
                       json.dumps(rep, indent=2, default=str),
                       "report.json", "application/json")
    st.download_button("Printable report (HTML)", printable_report(rep),
                       "report.html", "text/html")
    pick = st.selectbox("Drill down into finding", view["id"].tolist() or ["—"])
    if pick == "—":
        return
    f = next(x for x in rep["findings"] if x["finding_id"] == pick)
    with st.expander(f"Evidence — {f['title']}", expanded=True):
        st.markdown(f"{badge(f['severity'], SEVERITY_COLOR[f['severity']])} "
                    f"{badge(f['assurance'], OKABE['blue'])} "
                    f"confidence **{f['confidence']}** · pipeline {f['pipeline_version']}",
                    unsafe_allow_html=True)
        st.write(f"**Rule score (authoritative):** {f['rule_score']} · "
                 f"**ML score (advisory):** {f['ml_score']}")
        st.write(f"**Recommendation:** {f['recommendation']}")
        st.write(f"**Standard reference:** {f['standard_reference']}")
        st.json(f["evidence"])
        reason = st.text_input("Dismiss reason (analyst+)", key=f"reason-{pick}")
        if st.button("Dismiss finding", key=f"dismiss-{pick}"):
            try:
                require_role(st.session_state.role, "dismiss")
                if not reason.strip():
                    raise DatasetSentinelError("A reason is required to dismiss.")
                st.session_state.overrides[pick] = {"status": "dismissed",
                                                    "reason": redact(reason)}
                audit_append(st.session_state.audit, st.session_state.role,
                             "finding_dismissed", pick, {"reason": reason})
                st.success("Finding dismissed (audited).")
            except DatasetSentinelError as exc:
                st.warning(str(exc))


def page_graph() -> None:
    st.subheader("Graph View — lineage and risky paths")
    rep = st.session_state.report
    lineage = next(s for s in rep["stages"] if s["stage"] == "Lineage tracking")
    graph = lineage["details"]["graph"]
    risky = lineage["details"]["risky_paths"]
    render_fig(graph_fig(graph, risky, st.session_state.cfg_dict["seed"]), "graph")
    st.caption("Red edges mark provenance paths from flagged contributors/batches "
               "into the training split and downstream model. Node labels are text, "
               "not colour-only.")
    if risky:
        st.markdown("**Risky paths**")
        for path in risky[:10]:
            st.code(" → ".join(path))
    else:
        st.info("No risky provenance paths in this scan.")


def page_simulation() -> None:
    st.subheader("Simulation Runner")
    st.caption("All data is synthetic and seeded. The locked test split is never "
               "used for tuning.")
    cfg = st.session_state.cfg_dict
    c1, c2, c3, c4 = st.columns(4)
    scenario = c1.selectbox("Scenario", SCENARIOS,
                            index=SCENARIOS.index(cfg["scenario"]),
                            help="clean = baseline; mixed_attack = flips + backdoor + leakage")
    severity = c2.select_slider("Attack severity", ["low", "medium", "high"],
                                value=cfg["severity"],
                                help="Controls number of poisoned samples")
    seed = c3.number_input("Seed", 0, 100000, int(cfg["seed"]),
                           help="Same seed reproduces identical data and fingerprint")
    scale = c4.slider("Scale (×base size)", 1, 3, int(cfg["scale"]),
                      help="Memory ceiling: scale 3 ≈ 2,200 samples on an 8 GB laptop")
    b1, b2, b3, b4 = st.columns(4)
    if b1.button("▶ Run scan", type="primary"):
        try:
            require_role(st.session_state.role, "run")
            load_scenario(scenario, severity, int(seed), int(scale), st.session_state.role)
            st.toast("Scan complete — dashboard updated.", icon="✅")
        except DatasetSentinelError as exc:
            st.warning(str(exc))
    if b2.button("🎬 Demo Mode (mixed attack)"):
        load_scenario("mixed_attack", "medium", 42, 1, st.session_state.role)
        st.toast("Demo loaded and executed.", icon="🎬")
    if b3.button("🧹 Clean baseline"):
        load_scenario("clean", "medium", int(seed), int(scale), st.session_state.role)
    if b4.button("♻ Reset session"):
        try:
            require_role(st.session_state.role, "reset")
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()
        except DatasetSentinelError as exc:
            st.warning(str(exc))
    st.markdown("**Parameter presets**")
    p1, p2, p3, p4 = st.columns(4)
    for col, (label, sc, sv) in zip((p1, p2, p3, p4),
                                    [("Label corruption", "label_flipping", "high"),
                                     ("Backdoor trigger", "backdoor", "medium"),
                                     ("Duplicate leakage", "duplicate_leakage", "medium"),
                                     ("Class imbalance", "class_imbalance", "medium")]):
        if col.button(label):
            load_scenario(sc, sv, int(seed), int(scale), st.session_state.role)
    st.markdown("**Load synthetic scenario JSON (exported from this app)**")
    up = st.file_uploader("Upload .json (≤ 5 MB, UTF-8, synthetic marker required)",
                          type=["json"])
    if up is not None:
        try:
            cfg_obj = Config(**st.session_state.cfg_dict).validate()
            imported = ingest_external_json(up.getvalue(), cfg_obj)
            st.session_state.samples = imported
            st.session_state.manifest = {}
            fp = sha256_hex(canonical_json(imported))
            st.session_state.report = cached_pipeline(imported, asdict(cfg_obj), fp)
            st.session_state.fingerprint = fp
            audit_append(st.session_state.audit, st.session_state.role,
                         "external_synthetic_loaded", fp[:16])
            st.success(f"Imported {len(imported)} synthetic samples and scanned them.")
        except DatasetSentinelError as exc:
            st.warning(str(exc))
            audit_append(st.session_state.audit, st.session_state.role,
                         "import_refused", "upload", {"error": str(exc)})
    rep = st.session_state.report
    st.markdown(f"**Dataset fingerprint (VERIFIED):** `{rep['dataset_fingerprint']}`")
    st.download_button("Export dataset JSON (synthetic)",
                       json.dumps({"synthetic": True,
                                   "samples": st.session_state.samples,
                                   "manifest": st.session_state.manifest}, default=str),
                       "synthetic_dataset.json", "application/json")
    render_fig(class_balance_fig(st.session_state.samples), "balance")
    st.markdown("**Stage results**")
    st.dataframe(pd.DataFrame([{"stage": s["stage"], "status": s["status"],
                                "confidence": s["confidence"],
                                "timing_ms": round(s["timing_ms"], 1),
                                "rule_verdict": s["rule_verdict"],
                                "ml_verdict": s["ml_verdict"]}
                               for s in rep["stages"]]),
                 use_container_width=True, hide_index=True)
    for s in rep["stages"]:
        for w in s["warnings"]:
            st.caption(f"⚠ {s['stage']}: {w}")
    with st.expander("Preview samples (redacted) and ground-truth manifest"):
        preview = pd.DataFrame(st.session_state.samples[:50]).copy()
        preview["text"] = preview["text"].map(lambda t: redact(t)[:100])
        st.dataframe(preview, use_container_width=True, hide_index=True)
        if st.session_state.manifest:
            poisoned = {k: v for k, v in st.session_state.manifest.items() if v["is_poisoned"]}
            st.caption(f"SIMULATED ground truth: {len(poisoned)} poisoned samples. "
                       "Detection never reads this manifest.")
            st.dataframe(pd.DataFrame([{"id": k, **v} for k, v in list(poisoned.items())[:30]]),
                         use_container_width=True, hide_index=True)


def page_approvals() -> None:
    st.subheader("Approvals & Audit")
    role = st.session_state.role
    pending = [a for a in st.session_state.approvals if a["status"] == "pending"]
    st.markdown(f"**Pending actions: {len(pending)}** — reversible quarantine only. "
                "Nothing is ever auto-deleted.")
    if not pending:
        st.info("No pending approvals. Run a scenario with detections to populate the queue.")
    for item in pending[:12]:
        with st.expander(f"{item['approval_id']} · {item['rule_id']} · {item['severity']}"):
            st.write(f"Proposed action: **{item['action']}** on {len(item['assets'])} assets")
            st.code(", ".join(item["assets"][:10]))
            reason = st.text_input("Decision reason", key=f"ar-{item['approval_id']}")
            c1, c2 = st.columns(2)
            for col, decision in ((c1, "approve"), (c2, "reject")):
                if col.button(decision.capitalize(), key=f"{decision}-{item['approval_id']}"):
                    try:
                        decide_approval(st.session_state.approvals, st.session_state.audit,
                                        st.session_state.quarantined, item["approval_id"],
                                        decision, role, role, reason)
                        st.success(f"Decision recorded: {decision} (audited).")
                        st.rerun()
                    except DatasetSentinelError as exc:
                        st.warning(str(exc))
    if st.button("🚫 Attempt auto-delete (should be blocked)"):
        try:
            attempt_delete_guard(st.session_state.audit, role, "ui-delete-button")
        except NoAutoDeleteViolation as exc:
            st.warning(str(exc))
    st.markdown("**Quarantined samples (reversible)**")
    if st.session_state.quarantined:
        st.code(", ".join(st.session_state.quarantined[:30]))
        if st.button("Unquarantine all (approver+)"):
            try:
                require_role(role, "approve")
                audit_append(st.session_state.audit, role, "unquarantine_all", "batch",
                             {"count": len(st.session_state.quarantined)})
                st.session_state.quarantined = []
                st.success("Quarantine lifted (audited).")
            except DatasetSentinelError as exc:
                st.warning(str(exc))
    else:
        st.caption("Nothing quarantined yet.")
    st.markdown("**Decided approvals**")
    decided = [a for a in st.session_state.approvals if a["status"] == "decided"]
    if decided:
        st.dataframe(pd.DataFrame(decided)[["approval_id", "rule_id", "decision",
                                            "approver", "reason", "ts"]],
                     use_container_width=True, hide_index=True)
    st.markdown("**Audit hash chain**")
    st.dataframe(pd.DataFrame(st.session_state.audit)[
        ["seq", "ts", "actor", "action", "ref", "hash"]],
        use_container_width=True, hide_index=True)
    a1, a2, a3 = st.columns(3)
    if a1.button("🔍 Verify audit chain"):
        ok, msg, bad = verify_audit(st.session_state.audit)
        (st.success if ok else st.error)(msg)
    if a2.button("🧪 Tamper-detection demo (on a copy)"):
        ok_o, ok_t, bad = tamper_demo(st.session_state.audit)
        st.info(f"Original chain intact: {ok_o}. Tampered copy detected: {not ok_t} "
                f"(broken at seq {bad}). The real log was not modified.")
    a3.download_button("Export audit JSON",
                       json.dumps(st.session_state.audit, indent=2),
                       "audit.json", "application/json")


def page_evaluation() -> None:
    st.subheader("Evaluation Protocol")
    st.caption("Metrics computed on the locked test split with bootstrap 95% CIs. "
               "Quarantine for accuracy-recovery is SIMULATED here; the live UI "
               "requires human approval.")
    if st.button("📊 Run full evaluation", type="primary"):
        try:
            require_role(st.session_state.role, "run")
            cfg = Config(**st.session_state.cfg_dict).validate()
            with st.spinner("Evaluating: metrics, ablations, robustness, downstream recovery…"):
                result = evaluate(st.session_state.samples, st.session_state.manifest, cfg)
                paths = save_reports(result)
            st.session_state.eval_results = result
            audit_append(st.session_state.audit, st.session_state.role,
                         "evaluation_run", result["dataset_fingerprint"][:16],
                         {"passed": result["passed"]})
            st.success(f"Saved {paths[0]} and {paths[1]}.")
        except DatasetSentinelError as exc:
            st.warning(str(exc))
    res = st.session_state.eval_results
    if res is None:
        st.info("Run the evaluation to populate metrics. Defaults: precision ≥ 0.85, "
                "recall ≥ 0.85, FPR ≤ 5%, recovery gap ≤ 3%.")
        return
    (st.success if res["passed"] else st.error)(
        f"Threshold checks: {res['threshold_checks']} · PASSED={res['passed']}")
    c1, c2 = st.columns(2)
    c1.metric("Test precision", res["test_split"]["precision"],
              help=f"95% CI {res['ci95']['precision_ci95']}")
    c2.metric("Test recall", res["test_split"]["recall"],
              help=f"95% CI {res['ci95']['recall_ci95']}")
    c3, c4 = st.columns(2)
    c3.metric("Test FPR", res["test_split"]["fpr"])
    c4.metric("Recovery gap (clean − recovered)", res["recovery_gap"])
    st.markdown("**Ablations**")
    st.dataframe(pd.DataFrame([{"variant": k, **v} for k, v in res["ablations"].items()]),
                 use_container_width=True, hide_index=True)
    st.markdown(f"**Trivial benchmark lift (F1):** {res['lift_f1']}")
    st.dataframe(pd.DataFrame([{"benchmark": k, **v} for k, v in res["benchmark"].items()]),
                 use_container_width=True, hide_index=True)
    render_fig(downstream_fig(res["downstream_accuracy"]), "downstream")
    render_fig(degradation_fig(res["degradation"]), "degradation")
    st.markdown("**Coverage vs accuracy at confidence thresholds**")
    st.dataframe(pd.DataFrame(res["coverage"]), use_container_width=True, hide_index=True)
    st.markdown("**Error analysis (worst failures, categorized)**")
    st.dataframe(pd.DataFrame(res["errors"]), use_container_width=True, hide_index=True)
    for w in res["warnings"]:
        st.caption(f"⚠ {w}")
    st.download_button("Download metrics.json", json.dumps(res, indent=2, default=str),
                       "metrics.json", "application/json")
    st.download_button("Download metrics.csv",
                       pd.DataFrame([{"scope": "overall", **res["overall"]},
                                     {"scope": "test", **res["test_split"]}]).to_csv(index=False),
                       "metrics.csv", "text/csv")


def page_tests() -> None:
    st.subheader("Built-in Self-Tests & Safety Proofs")
    results = st.session_state.self_tests
    passed = sum(r["passed"] for r in results)
    (st.success if passed == len(results) else st.error)(
        f"{passed}/{len(results)} acceptance tests passed (run at startup).")
    st.dataframe(pd.DataFrame(results), use_container_width=True, hide_index=True)
    if st.button("Re-run self-tests"):
        cached_self_tests.clear()
        st.session_state.self_tests = cached_self_tests(PIPELINE_VERSION)
        st.rerun()
    st.markdown("**User-facing guard messages**")
    st.warning(RULE1_MSG)
    st.warning(RULE2_MSG)


def page_about() -> None:
    st.subheader("About — design, decisions, risks, responsible use")
    st.markdown("**Pipeline:** Dataset ingestion → Normalization → Statistical "
                "profiling → Anomaly analysis → Lineage tracking → Human review")
    st.markdown("**Data contracts (summary)**")
    st.dataframe(pd.DataFrame([
        {"field": "Sample.text", "type": "str", "range": "1..2000 chars UTF-8", "meaning": "message content"},
        {"field": "Sample.label", "type": "str", "range": "ham/spam (+aliases)", "meaning": "class label"},
        {"field": "Sample.split", "type": "str", "range": "train/val/test", "meaning": "locked split membership"},
        {"field": "Finding.confidence", "type": "float", "range": "0..1", "meaning": "calibrated certainty"},
        {"field": "Finding.assurance", "type": "str", "range": "VERIFIED/ESTIMATED/SIMULATED", "meaning": "evidence class"},
        {"field": "StageResult.status", "type": "str", "range": "ok/needs_review/failed", "meaning": "stage outcome"},
        {"field": "StageResult.timing_ms", "type": "float", "range": "≥0, budget 2000 ms/item", "meaning": "latency"},
        {"field": "AuditEntry.hash", "type": "str", "range": "64 hex", "meaning": "SHA-256 chain link"},
    ]), use_container_width=True, hide_index=True)
    st.markdown("**Risk register (8 risks + mitigations)**")
    st.dataframe(pd.DataFrame([
        {"risk": "Real/sensitive data ingested", "type": "safety", "mitigation": "Rule 1 guard + synthetic marker validation + bypass test"},
        {"risk": "Auto-deletion of evidence", "type": "safety", "mitigation": "Rule 2 guard; reversible quarantine with approval + bypass test"},
        {"risk": "Model score treated as proof", "type": "misuse", "mitigation": "Rules authoritative, ML advisory; evidence always rendered"},
        {"risk": "Test-split tuning leakage", "type": "evaluation", "mitigation": "Locked split; thresholds fixed in config; disjointness test"},
        {"risk": "Natural noise mislabeled as attack", "type": "data", "mitigation": "Contributor-concentration rule separates diffuse noise from coordinated flips"},
        {"risk": "Audit log tampering", "type": "technical", "mitigation": "Hash chain + verify command + tamper-detection test"},
        {"risk": "Secrets in logs/exports", "type": "technical", "mitigation": "Redaction at creation; redaction test; env-only secrets policy"},
        {"risk": "Oversized/malicious uploads", "type": "technical", "mitigation": "5 MB cap, strict UTF-8 JSON schema, never execute content"},
    ]), use_container_width=True, hide_index=True)
    st.markdown("**Decisions (single-file adaptation of the staged spec)**")
    for d in [
        "All code in app.py per explicit request; multi-file layout consolidated.",
        "In-app self-test suite replaces pytest; runs at startup and on demand.",
        "Docs (design/decisions/risks/data dictionary) rendered on this page.",
        "Demo boots as 'approver' so the reviewer can interact immediately; RBAC still enforced server-side.",
        "Evaluation's quarantine for accuracy-recovery is simulated and labeled; live actions require approval.",
        "Scale capped at 3 (~2,200 samples) as the 8 GB laptop memory ceiling.",
        "Level-1 reliability-table calibration chosen over isotonic scaling for transparency and determinism.",
    ]:
        st.markdown(f"- {d}")
    st.markdown("**Model registry (lazy-loaded, CPU-only)**")
    st.json({"isolation_forest": {"version": "sklearn-current", "purpose": "advisory feature outliers",
                                  "inputs": "8 numeric features", "outputs": "percentile rank 0..1",
                                  "training": "unsupervised fit per scan, seeded",
                                  "limitations": "advisory only; not proof; misses semantic attacks"},
             "tfidf_knn": {"version": "sklearn-current", "purpose": "label-agreement + near-duplicate cosine",
                           "limitations": "transductive (fits on full corpus); vocabulary drift sensitive"},
             "logistic_regression": {"version": "sklearn-current", "purpose": "downstream accuracy probe",
                                      "limitations": "linear; synthetic vocab separability optimistic"}})
    st.markdown("**Limitations:** synthetic vocabulary is separable, so real-world "
                "accuracy will be lower; TF-IDF is transductive; no semantic/embedding "
                "model; single-machine SQLite-free prototype (state is per-session); "
                "drift detection uses PSI on two features only.")
    st.markdown("**Responsible use:** defensive research and education on synthetic "
                "data only. Prohibited: real personal data, offensive use, automated "
                "punitive action against contributors. Every suspicious sample goes "
                "through a human decision with a recorded reason.")


# --------------------------------------------------------------------------- #
# Main entry point with global exception handler
# --------------------------------------------------------------------------- #
def main() -> None:
    st.set_page_config(page_title=APP_NAME, page_icon="🛡️", layout="wide")
    try:
        ensure_state()
        with st.sidebar:
            st.title("🛡️ DatasetSentinel AI")
            st.caption(f"pipeline {PIPELINE_VERSION} · offline · CPU-only")
            st.session_state.role = st.selectbox(
                "Role (RBAC enforced in services)", list(ROLE_PERMISSIONS),
                index=list(ROLE_PERMISSIONS).index(st.session_state.role))
            tests = st.session_state.self_tests
            passed = sum(r["passed"] for r in tests)
            st.markdown(badge(f"Self-tests {passed}/{len(tests)}",
                              OKABE["green"] if passed == len(tests) else OKABE["red"]),
                        unsafe_allow_html=True)
            st.caption(st.session_state.get("boot_note", ""))
            page = st.radio("Navigate", ["Posture Overview", "Findings Explorer",
                                         "Graph View", "Simulation Runner",
                                         "Approvals & Audit", "Evaluation",
                                         "Self-Tests & Safety", "About"])
            st.markdown("---")
            st.markdown("**What this system will NOT do**")
            for item in NOT_DO_PANEL:
                st.markdown(f"- {item}")
            st.caption(f"run id: `{st.session_state.run_id[:8]}`")
        pages = {"Posture Overview": page_overview, "Findings Explorer": page_findings,
                 "Graph View": page_graph, "Simulation Runner": page_simulation,
                 "Approvals & Audit": page_approvals, "Evaluation": page_evaluation,
                 "Self-Tests & Safety": page_tests, "About": page_about}
        pages[page]()
    except Exception as exc:  # global handler: log context, never leak or show tracebacks
        run_id = st.session_state.get("run_id", "unknown")
        try:
            log_event(run_id, "unhandled_exception", level="error",
                      error_type=type(exc).__name__, error=str(exc))
        except DatasetSentinelError:
            pass  # logging itself failed; still show the safe banner below
        st.error("Something went wrong. The incident was logged with run id "
                 f"`{run_id[:8]}`. No sensitive data is displayed. "
                 "Try Reset session in Simulation Runner.")
        st.stop()


main()
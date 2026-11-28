import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ztids.data import NSL_COLUMNS, Dataset, Split, load_nslkdd  # noqa: E402
from ztids.policy import ALLOW, BLOCK, STEP_UP, Policy, hybrid_policy, policy_metrics  # noqa: E402


def test_policy_rules():
    pol = Policy(p_step=0.5, p_block=0.9, a_step=0.8)
    p = np.array([0.1, 0.6, 0.95, 0.1, 0.6])
    a = np.array([0.1, 0.1, 0.10, 0.9, 0.99])
    assert pol.decide(p, a).tolist() == [ALLOW, STEP_UP, BLOCK, STEP_UP, STEP_UP]   # autoencoder never blocks


def test_hybrid_threshold_challenges_ten_percent_of_normals():
    a_norm = np.linspace(0, 1, 1001)
    pol = hybrid_policy(a_norm)
    assert abs((pol.decide(np.zeros_like(a_norm), a_norm) == STEP_UP).mean() - 0.10) < 0.01


def test_policy_metrics():
    y = np.array([1, 1, 0, 0])
    dec = np.array([BLOCK, ALLOW, ALLOW, BLOCK])
    m = policy_metrics(y, dec, np.array([0.9, 0.1, 0.2, 0.95]))
    assert m["detection_rate"] == 0.5 and m["pass_through"] == 0.5 and m["wrongful_block"] == 0.5


def _fake_nsl(path: Path, n: int, attacks, seed: int):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.random(n) for c in NSL_COLUMNS})
    df["protocol_type"] = rng.choice(["tcp", "udp", "icmp"], n)
    df["service"] = rng.choice(["http", "ftp", "smtp"], n)
    df["flag"] = rng.choice(["SF", "S0"], n)
    df["attack"] = rng.choice(attacks, n)
    df.loc[df["attack"] != "normal", "src_bytes"] += 5          # attacks are separable
    df["difficulty"] = 1
    df.to_csv(path, header=False, index=False)


def test_end_to_end_small(tmp_path):
    _fake_nsl(tmp_path / "KDDTrain+.txt", 600, ["normal", "neptune", "satan"], 0)
    _fake_nsl(tmp_path / "KDDTest+.txt", 300, ["normal", "neptune", "mscan"], 1)   # mscan = unseen
    ds = load_nslkdd(tmp_path)
    assert ds.unseen_attacks == {"mscan"}
    sys.path.insert(0, str(ROOT))
    from run import evaluate_dataset
    out, bundle, scores, samples = evaluate_dataset(ds, run_baselines=False, log=lambda *_: None)
    z = out["zero_trust"]["Hybrid (XGBoost + Autoencoder)"]
    assert 0 <= z["detection_rate"] <= 1 and z["roc_auc"] > 0.8
    assert len(scores) == 300 and {"p_xgb", "ae", "y"} <= set(scores.columns)
    assert len(samples) > 0

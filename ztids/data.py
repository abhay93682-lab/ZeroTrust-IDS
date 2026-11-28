"""Dataset loaders: NSL-KDD (primary) and UNSW-NB15 (validation)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

NSL_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land", "wrong_fragment", "urgent",
    "hot", "num_failed_logins", "logged_in", "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login",
    "count", "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "attack", "difficulty",
]
NSL_CATEGORICAL = ["protocol_type", "service", "flag"]

# Standard NSL-KDD attack -> category mapping (includes the attacks that appear only in KDDTest+).
NSL_CATEGORY = {
    "normal": "Normal",
    **{a: "DoS" for a in ["back", "land", "neptune", "pod", "smurf", "teardrop", "apache2", "mailbomb",
                          "processtable", "udpstorm"]},
    **{a: "Probe" for a in ["ipsweep", "nmap", "portsweep", "satan", "mscan", "saint"]},
    **{a: "R2L" for a in ["ftp_write", "guess_passwd", "imap", "multihop", "phf", "spy", "warezclient",
                          "warezmaster", "named", "sendmail", "snmpgetattack", "snmpguess", "worm", "xlock",
                          "xsnoop"]},
    **{a: "U2R" for a in ["buffer_overflow", "loadmodule", "perl", "rootkit", "httptunnel", "ps", "sqlattack",
                          "xterm"]},
}


@dataclass
class Split:
    X: pd.DataFrame
    y: pd.Series          # 1 = attack, 0 = normal
    attack: pd.Series     # attack name (or "normal")
    category: pd.Series   # attack category (or "Normal")


@dataclass
class Dataset:
    name: str
    train: Split
    test: Split
    categorical: list[str]
    unseen_attacks: set[str]   # attack names in test that never appear in train


def _find(root: Path, *names: str) -> Path:
    for n in names:
        hits = sorted(root.rglob(n))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"none of {names} under {root}")


def load_nslkdd(root: str | Path) -> Dataset:
    root = Path(root)
    tr = pd.read_csv(_find(root, "KDDTrain+.txt", "KDDTrain+.csv"), header=None, names=NSL_COLUMNS)
    te = pd.read_csv(_find(root, "KDDTest+.txt", "KDDTest+.csv"), header=None, names=NSL_COLUMNS)

    def split(df: pd.DataFrame) -> Split:
        attack = df["attack"].str.strip().str.rstrip(".")
        X = df.drop(columns=["attack", "difficulty"])
        return Split(X, (attack != "normal").astype(int), attack,
                     attack.map(NSL_CATEGORY).fillna("Other"))

    a, b = split(tr), split(te)
    return Dataset("NSL-KDD", a, b, NSL_CATEGORICAL, set(b.attack.unique()) - set(a.attack.unique()))


def load_unsw(root: str | Path) -> Dataset:
    root = Path(root)
    tr = pd.read_csv(_find(root, "UNSW_NB15_training-set.csv", "training-set.csv"))
    te = pd.read_csv(_find(root, "UNSW_NB15_testing-set.csv", "testing-set.csv"))

    def split(df: pd.DataFrame) -> Split:
        cat = df["attack_cat"].fillna("Normal").astype(str).str.strip().replace({"Backdoors": "Backdoor"})
        X = df.drop(columns=[c for c in ("id", "attack_cat", "label") if c in df.columns])
        return Split(X, df["label"].astype(int), cat, cat)

    a, b = split(tr), split(te)
    cats = [c for c in ("proto", "service", "state") if c in a.X.columns]
    return Dataset("UNSW-NB15", a, b, cats, set(b.attack.unique()) - set(a.attack.unique()))

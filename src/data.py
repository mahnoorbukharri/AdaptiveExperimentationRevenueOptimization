"""Data provenance, validation and stratified calibration/holdout split."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data/hillstrom.csv"
SHA256 = "0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece"
ARMS = ["No E-Mail", "Mens E-Mail", "Womens E-Mail"]
FEATURES = ["recency", "history", "mens", "womens", "newbie", "zip_code", "channel"]

def load_data(path=DATA_PATH):
    path = Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Dataset checksum mismatch. Obtain the original CSV; see data/README.md.")
    d = pd.read_csv(path)
    assert d.shape == (64000, 12)
    assert not d.isna().any().any()
    assert set(d.segment) == set(ARMS)
    assert all(set(d[c]) <= {0,1} for c in ["mens","womens","newbie","visit","conversion"])
    assert (d.spend >= 0).all() and (d.conversion == (d.spend > 0)).all()
    assert (d.conversion <= d.visit).all()
    d["zip_code"] = d.zip_code.replace({"Surburban":"Suburban"})
    d["arm"] = pd.Categorical(d.segment, categories=ARMS, ordered=True)
    return d

def split_data(d, seed=2027):
    return train_test_split(d, test_size=.5, stratify=d.arm, random_state=seed)

"""Fetch the five computer discussion groups."""

import pandas as pd
from sklearn.datasets import fetch_20newsgroups


def load(split):
    """Read stripped posts in their original train or test split.

    Args:
        split: Official train or test name.

    Returns:
        Posts with forum names for external evaluation.
    """
    groups = [
        "comp.graphics",
        "comp.os.ms-windows.misc",
        "comp.sys.ibm.pc.hardware",
        "comp.sys.mac.hardware",
        "comp.windows.x",
    ]
    data = fetch_20newsgroups(
        data_home="data/raw",
        subset=split,
        categories=groups,
        remove=("headers", "footers", "quotes"),
        shuffle=False,
    )
    return pd.DataFrame(
        {"text": data.data, "label": [data.target_names[i] for i in data.target]}
    )

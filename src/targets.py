import pandas as pd


LOST_TARGETS = [20, 40, 60]


def make_target(
    data: pd.DataFrame,
    lost_target: int = 40,
) -> pd.Series:

    if not 1 < lost_target < 100:
        raise ValueError("Invalid lost target")

    mapping = {
        "disqualified": 1,
        "lost": lost_target,
        "won": 100,
    }

    target = data["outcome"].map(mapping)

    if target.isna().any():
        raise ValueError("Unknown outcome")

    return target.astype(float)

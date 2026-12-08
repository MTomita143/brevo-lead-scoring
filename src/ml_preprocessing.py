import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.text_features import categorize_need


CATEGORICAL_FEATURES = [
    "country",
    "company_size",
    "industry",
    "job_title",
    "email_domain_type",
    "need_category",
]

NUMERICAL_FEATURES = [
    "contacts_in_account",
    "current_monthly_spend_eur",
]


def build_features(data: pd.DataFrame) -> pd.DataFrame:

    features = pd.DataFrame(index=data.index)

    for col in CATEGORICAL_FEATURES:

        if col == "need_category":
            continue

        features[col] = (
            data[col]
            .fillna("unknown")
            .astype(str)
            .str.strip()
            .str.lower()
            .replace("", "unknown")
        )

    features["need_category"] = data["need_free_text"].apply(
        lambda value: categorize_need(
            None if pd.isna(value) else str(value)
        )
    )

    for col in NUMERICAL_FEATURES:

        values = pd.to_numeric(
            data[col], errors="coerce"
        )

        features[col] = np.log1p(
            values.where(values >= 0)
        )

    return features


def make_preprocessor(scale=True):

    numerical_steps = [
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                add_indicator=True,
            ),
        ),
    ]

    if scale:
        numerical_steps.append(
            ("scaler", StandardScaler())
        )

    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                CATEGORICAL_FEATURES,
            ),
            (
                "numerical",
                Pipeline(numerical_steps),
                NUMERICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )

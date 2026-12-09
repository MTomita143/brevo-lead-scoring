import argparse
from pathlib import Path

import pandas as pd

from src.schemas import Lead
from src.service import (
    process_lead,
    initialize_classifier,
)
from src.database import init_db


def read_leads(path: str) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        sep=";",
        encoding="utf-8-sig",
    )

    df.columns = df.columns.str.strip()

    required = set(Lead.model_fields)
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing input columns: {sorted(missing)}"
        )

    return df.astype(object).where(pd.notna(df), None)


def row_to_lead(row: dict) -> Lead:
    # Explicit allowlist prevents target leakage.
    inputs = {
        key: row.get(key)
        for key in Lead.model_fields
    }

    return Lead.model_validate(inputs)


def run_batch(
    input_path: str,
    output_path: str,
) -> pd.DataFrame:

    init_db()
    initialize_classifier()

    df = read_leads(input_path)
    results = []

    for row in df.to_dict(orient="records"):
        lead = row_to_lead(row)
        result = process_lead(lead)

        results.append({
            **row,
            **result.model_dump(),
        })

    output = pd.DataFrame(results)

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    output.to_csv(path, index=False)

    print(f"Scored {len(output)} leads.")
    print(f"Saved results to {path}")

    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default="data/data.csv",
    )
    parser.add_argument(
        "--output",
        default="outputs/scored_leads.csv",
    )

    args = parser.parse_args()

    run_batch(args.input, args.output)

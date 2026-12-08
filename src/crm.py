import argparse
import os
import time

import requests
from dotenv import load_dotenv

from src.batch import read_leads
from src.database import (
    init_db,
    get_connection,
    get_latest_scores,
)



BASE_URL = "https://api.brevo.com/v3"

ATTRIBUTES = {
    "Fit Score": "number",
    "Score Version": "text",
    "Source Lead ID": "text",
}


class BrevoClient:

    def __init__(self):
        load_dotenv()

        api_key = os.getenv("BREVO_API_KEY")

        if not api_key:
            raise RuntimeError("BREVO_API_KEY is missing")

        self.session = requests.Session()

        self.session.headers.update({
            "api-key": api_key,
            "accept": "application/json",
            "Content-Type": "application/json",
        })

    def request(self, method, endpoint, **kwargs):

        url = f"{BASE_URL}{endpoint}"

        for attempt in range(5):

            response = self.session.request(
                method,
                url,
                timeout=15,
                **kwargs,
            )

            if response.status_code == 429:
                delay = response.headers.get("Retry-After", "2")

                try:
                    delay = float(delay)
                except ValueError:
                    delay = 2 ** attempt

                time.sleep(delay)
                continue

            if not response.ok:
                raise RuntimeError(
                    f"{method} {endpoint}: "
                    f"{response.status_code} {response.text}"
                )

            if not response.content:
                return None

            return response.json()

        raise RuntimeError("Brevo API rate limit exceeded")

    def get(self, endpoint, **kwargs):
        return self.request("GET", endpoint, **kwargs)

    def post(self, endpoint, **kwargs):
        return self.request("POST", endpoint, **kwargs)

    def patch(self, endpoint, **kwargs):
        return self.request("PATCH", endpoint, **kwargs)


def get_attribute_names(client):

    attributes = client.get("/crm/attributes/deals")

    return {
        attribute["label"]: attribute["internalName"]
        for attribute in attributes
    }


def setup_attributes(client):

    existing = get_attribute_names(client)

    for label, attribute_type in ATTRIBUTES.items():

        if label in existing:
            print(f"Attribute already exists: {label}")
            continue

        client.post(
            "/crm/attributes",
            json={
                "label": label,
                "attributeType": attribute_type,
                "objectType": "deals",
            },
        )

        print(f"Created attribute: {label}")

    attributes = get_attribute_names(client)

    return {
        label: attributes[label]
        for label in ATTRIBUTES
    }

def get_pipeline(client):

    pipeline_name = os.getenv("BREVO_PIPELINE_NAME", "Deals Pipeline")

    pipelines = client.get("/crm/pipeline/details/all")

    for pipeline in pipelines:

        if pipeline["pipeline_name"].strip().lower() == pipeline_name.strip().lower():

            stages = {
                stage["name"].strip().lower(): stage["id"]
                for stage in pipeline["stages"]
            }

            return pipeline["pipeline"], stages

    raise RuntimeError(f"Pipeline not found: {pipeline_name}")

def get_mapping(lead_id):

    with get_connection() as conn:

        row = conn.execute(
            """
            SELECT crm_deal_id
            FROM deal_mapping
            WHERE lead_id = ?
            """,
            (lead_id,),
        ).fetchone()

        return row["crm_deal_id"] if row else None


def save_mapping(lead_id, crm_deal_id):

    with get_connection() as conn:

        conn.execute(
            """
            INSERT INTO deal_mapping (
                lead_id,
                crm_deal_id
            )
            VALUES (?, ?)
            ON CONFLICT(lead_id)
            DO UPDATE SET
                crm_deal_id = excluded.crm_deal_id,
                synced_score_id = NULL
            """,
            (lead_id, crm_deal_id),
        )


def get_remote_mapping(client, lead_attribute):

    mapping = {}
    offset = 0
    limit = 50

    while True:

        response = client.get(
            "/crm/deals",
            params={
                "limit": limit,
                "offset": offset,
            },
        )

        items = response.get("items", [])

        for deal in items:

            attributes = deal.get("attributes", {})
            lead_id = attributes.get(lead_attribute)

            if lead_id:
                lead_id = str(lead_id)

                if lead_id in mapping:
                    raise RuntimeError(
                        f"Duplicate CRM deals for {lead_id}"
                    )

                mapping[lead_id] = deal["id"]

        if len(items) < limit:
            break

        offset += limit

    return mapping


def seed_deals(client, input_path, limit=None):

    attribute_names = setup_attributes(client)

    lead_attribute = attribute_names["Source Lead ID"]

    pipeline_id, stages = get_pipeline(client)

    remote_mapping = get_remote_mapping(
        client, lead_attribute
    )

    data = read_leads(input_path)

    data = data[
        data["deal_id"].notna()
        & data["outcome"].isin(["won", "lost"])
    ]

    if limit is not None:
        data = data.head(limit)

    created = 0
    skipped = 0

    for row in data.to_dict(orient="records"):

        lead_id = row["lead_id"]

        if lead_id in remote_mapping:

            crm_id = remote_mapping[lead_id]

            if get_mapping(lead_id) != crm_id:
                save_mapping(lead_id, crm_id)

            skipped += 1
            continue

        outcome = row["outcome"]

        company = row["company_name"] or "Unknown"

        response = client.post(
            "/crm/deals",
            json={
                "name": f"{company} - {lead_id}",
                "attributes": {
                    "pipeline": pipeline_id,
                    "deal_stage": stages[outcome],
                    lead_attribute: lead_id,
                },
            },
        )

        crm_id = response["id"]

        save_mapping(lead_id, crm_id)

        remote_mapping[lead_id] = crm_id

        created += 1

        print(f"Created: {lead_id} -> {crm_id}")

    print(
        f"Seed complete: "
        f"{created} created, {skipped} skipped"
    )


def sync_scores(client):

    names = get_attribute_names(client)

    remote_mapping = get_remote_mapping(
        client,
        names["Source Lead ID"],
    )

    scores = get_latest_scores()

    updated = 0
    unchanged = 0
    no_deal = 0

    for score in scores:

        lead_id = score["lead_id"]
        score_id = score["id"]

        crm_id = remote_mapping.get(lead_id)

        if crm_id is None:
            no_deal += 1
            continue

        if get_mapping(lead_id) != crm_id:
            save_mapping(lead_id, crm_id)

        with get_connection() as conn:

            mapping = conn.execute(
                """
                SELECT synced_score_id
                FROM deal_mapping
                WHERE lead_id = ?
                """,
                (lead_id,),
            ).fetchone()

        if mapping["synced_score_id"] == score_id:
            unchanged += 1
            continue

        client.patch(
            f"/crm/deals/{crm_id}",
            json={
                "attributes": {
                    names["Fit Score"]: score["score"],
                    names["Score Version"]: score["score_version"],
                },
            },
        )

        with get_connection() as conn:

            conn.execute(
                """
                UPDATE deal_mapping
                SET synced_score_id = ?
                WHERE lead_id = ?
                """,
                (score_id, lead_id),
            )

        updated += 1

        print(f"Synced: {lead_id} -> {score['score']}")

    print("\nSync complete")
    print(f"Updated: {updated}")
    print(f"Already synchronized: {unchanged}")
    print(f"No associated deal: {no_deal}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "command",
        choices=["setup", "seed", "sync"],
    )

    parser.add_argument(
        "--input",
        default="data/data.csv",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    init_db()
    client = BrevoClient()

    if args.command == "setup":
        print(setup_attributes(client))

    elif args.command == "seed":
        seed_deals(
            client,
            args.input,
            args.limit,
        )

    elif args.command == "sync":
        sync_scores(client)


if __name__ == "__main__":
    main()

"""
Rule based PII Masking
"""


import re


EMAIL_PATTERN = re.compile(
    r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}"
)

PHONE_PATTERN = re.compile(
    r"(?<!\w)\+?\d[\d\s().-]{6,}\d(?!\w)"
)

URL_PATTERN = re.compile(
    r"https?://[^\s]+|www\.[^\s]+",
    re.IGNORECASE,
)


def redact_text(
    text,
    known_entities=None,
    ner=None,
):

    if not text:
        return ""

    text = EMAIL_PATTERN.sub("[EMAIL]", text)
    text = URL_PATTERN.sub("[URL]", text)
    text = PHONE_PATTERN.sub("[PHONE]", text)

    for entity in sorted(
        known_entities or [],
        key=len,
        reverse=True,
    ):

        if not entity or not entity.strip():
            continue

        pattern = re.compile(
            rf"(?<!\w){re.escape(entity.strip())}(?!\w)",
            re.IGNORECASE,
        )

        text = pattern.sub("[ENTITY]", text)

    # Optional local named entity recognition.
    if ner is not None:

        entities = ner(text)

        for entity in sorted(
            entities,
            key=lambda e: e["start"],
            reverse=True,
        ):

            label = entity["entity_group"]

            if label not in {"PER", "PERSON", "ORG"}:
                continue

            replacement = (
                "[PERSON]"
                if label in {"PER", "PERSON"}
                else "[ORG]"
            )

            text = (
                text[:entity["start"]]
                + replacement
                + text[entity["end"]:]
            )

    return text

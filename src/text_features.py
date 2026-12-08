"""
Rule based text classigication

- Non-PRO inquiry
- Migration / Switching
- Advanced business needs
- Early-stage adoption
- General exploration
- Unknown
"""


import re


UNKNOWN = "Unknown / Other"

CATEGORY_RULES = {
    "Non-PRO inquiry": [
        r"account (?:was )?suspended",
        r"unblock",
        r"\bjob\b",
        r"\binternship\b",
        r"\bstudent\b",
        r"school project",
        r"university project",
        r"reseller",
        r"free plan only",
        r"technical support",
        r"login issue",
    ],
    "Migration / Switching": [
        r"migrat",
        r"switch(?:ing)? from",
        r"moving from",
        r"contract ends",
        r"contract expir",
        r"current (?:esp|provider)",
        r"mailchimp",
        r"klaviyo",
        r"replac(?:e|ing)",
    ],
    "Advanced business needs": [
        r"consolidat",
        r"abandoned cart",
        r"segmentation",
        r"transactional email",
        r"workflow",
        r"email\s*\+\s*sms",
        r"multichannel",
        r"omnichannel",
        r"crm integration",
        r"api integration",
    ],
    "Early-stage adoption": [
        r"first campaign",
        r"growing list",
        r"getting started",
        r"just starting",
        r"new business",
        r"first newsletter",
    ],
    "General exploration": [
        r"\bquote\b",
        r"\bpricing\b",
        r"interested in",
        r"explor",
        r"compar",
        r"not sure",
        r"learn more",
        r"more information",
        r"\bdemo\b",
    ],
}


def categorize_need(text: str | None) -> str:
    if text is None:
        return UNKNOWN

    text = text.lower().strip()

    if not text or text == "test":
        return UNKNOWN

    for category, patterns in CATEGORY_RULES.items():
        if any(re.search(pattern, text) for pattern in patterns):
            return category

    return UNKNOWN

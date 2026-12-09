from src.text_features import categorize_need
from src.redaction import redact_text


class HybridClassifier:

    def __init__(self, llm, strategy="broad"):

        if strategy not in {"strict", "broad"}:
            raise ValueError("Invalid hybrid strategy")

        self.llm = llm
        self.strategy = strategy

        self.fallback_categories = {
            "Unknown / Other",
        }

        if strategy == "broad":
            self.fallback_categories.add(
                "General exploration"
            )

    def classify(self, text):

        text = redact_text(text)

        rule_category = categorize_need(text)

        if not text.strip():
            return rule_category, False

        if rule_category in self.fallback_categories:

            return self.llm.classify(text), True

        return rule_category, False

    def __call__(self, text):

        category, _ = self.classify(text)

        return category

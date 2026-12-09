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


class StrictHybridClassifier:
    """Rule-first classification with local LLM fallback."""

    def __init__(self, llm=None):
        self.llm = llm

    def classify(self, text, known_entities=None):

        category = categorize_need(text)

        # Preserve known rule-based classifications.
        if category != "Unknown / Other":
            return category, "rules"

        # No meaningful input.
        if not text or not text.strip():
            return category, "rules"

        # Model unavailable or unusually long input.
        if self.llm is None or len(text) > 1000:
            return category, "fallback"

        try:

            category = self.llm.classify(
                text,
                known_entities=known_entities,
            )

            return category, "llm"

        except Exception as exc:

            import logging

            logging.getLogger(__name__).warning(
                "Semantic classification failed: %s",
                type(exc).__name__,
            )

            return "Unknown / Other", "fallback"

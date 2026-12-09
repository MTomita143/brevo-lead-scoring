from src.hybrid_classifier import StrictHybridClassifier


class MockLLM:

    def __init__(self):
        self.calls = 0

    def classify(self, text, known_entities=None):

        self.calls += 1

        return "Migration / Switching"


class FailingLLM:

    def classify(self, *args, **kwargs):

        raise RuntimeError("Simulated inference failure")


UNKNOWN_TEXT = "現在のメール配信サービスを変更したいです。"


def test_known_category_skips_llm():

    llm = MockLLM()
    classifier = StrictHybridClassifier(llm)

    category, route = classifier.classify(
        "Migrating from Mailchimp."
    )

    assert category == "Migration / Switching"
    assert route == "rules"
    assert llm.calls == 0


def test_unknown_category_uses_llm():

    llm = MockLLM()
    classifier = StrictHybridClassifier(llm)

    category, route = classifier.classify(
        UNKNOWN_TEXT
    )

    assert category == "Migration / Switching"
    assert route == "llm"
    assert llm.calls == 1


def test_unavailable_llm():

    classifier = StrictHybridClassifier(llm=None)

    category, route = classifier.classify(
        UNKNOWN_TEXT
    )

    assert category == "Unknown / Other"
    assert route == "fallback"


def test_inference_failure():

    classifier = StrictHybridClassifier(
        llm=FailingLLM()
    )

    category, route = classifier.classify(
        UNKNOWN_TEXT
    )

    assert category == "Unknown / Other"
    assert route == "fallback"


def test_empty_input_skips_llm():

    llm = MockLLM()
    classifier = StrictHybridClassifier(llm)

    category, route = classifier.classify("")

    assert category == "Unknown / Other"
    assert route == "rules"
    assert llm.calls == 0


def test_long_input_fallback():

    llm = MockLLM()
    classifier = StrictHybridClassifier(llm)

    category, route = classifier.classify(
        "あ" * 1001
    )

    assert category == "Unknown / Other"
    assert route == "fallback"
    assert llm.calls == 0

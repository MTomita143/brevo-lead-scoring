import logging
import os

from functools import lru_cache
from threading import Lock

from src.scoring import score_lead
from src.database import save_score


logger = logging.getLogger(__name__)

MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"

INFERENCE_LOCK = Lock()


def get_scoring_mode():

    mode = os.getenv(
        "SCORING_MODE",
        "rules",
    ).strip().lower()

    if mode not in {"rules", "hybrid"}:
        raise ValueError(
            f"Unsupported scoring mode: {mode}"
        )

    return mode


@lru_cache(maxsize=1)
def initialize_classifier():

    if get_scoring_mode() == "rules":
        return None

    from src.hybrid_classifier import (
        StrictHybridClassifier,
    )

    try:

        from src.local_ner import LocalNER
        from src.llm_classifier import LLMClassifier

        logger.info("Loading local NER model")

        ner = LocalNER(device="cpu")

        logger.info("Loading local LLM: %s", MODEL_NAME)

        llm = LLMClassifier(
            MODEL_NAME,
            ner=ner,
        )

        # Warm up both models before serving requests.
        llm.classify(
            "We need marketing automation."
        )

        logger.info("Hybrid classifier initialized")

        return StrictHybridClassifier(llm=llm)

    except Exception as exc:

        logger.warning(
            "Hybrid initialization failed: %s",
            type(exc).__name__,
        )

        return StrictHybridClassifier(llm=None)


def process_lead(lead):

    classifier = initialize_classifier()

    if classifier is None:

        result = score_lead(lead)

    else:

        route = "rules"

        def classify_text(text):

            nonlocal route

            known_entities = (
                [lead.company_name]
                if lead.company_name
                else []
            )

            with INFERENCE_LOCK:

                category, route = classifier.classify(
                    text,
                    known_entities=known_entities,
                )

            return category

        result = score_lead(
            lead,
            text_classifier=classify_text,
        )

        version = (
            "hybrid_v2_fallback"
            if route == "fallback"
            else "hybrid_v2"
        )

        result = result.model_copy(
            update={"score_version": version}
        )

    save_score(lead, result)

    return result

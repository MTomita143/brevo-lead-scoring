from gliner import GLiNER


NER_MODEL = "urchade/gliner_multi_pii-v1"


class LocalNER:

    def __init__(self, device="cpu"):

        self.model = GLiNER.from_pretrained(
            NER_MODEL
        ).to(device).eval()

    def __call__(self, text):

        if not text.strip():
            return []

        entities = self.model.predict_entities(
            text,
            ["person", "organization"],
            threshold=0.9,
        )

        return [
            {
                "start": entity["start"],
                "end": entity["end"],
                "entity_group": (
                    "PERSON"
                    if entity["label"] == "person"
                    else "ORG"
                ),
            }
            for entity in entities
        ]

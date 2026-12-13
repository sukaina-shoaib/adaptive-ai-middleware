import numpy as np

from intelligence_layer.config import LABELS

PATTERNS = (

    (

        np.arange(32)[:, None]

        >> np.arange(len(LABELS))

    ) & 1

).astype(int)

EVIDENCE_BATCH_SIZE = 4

class EvidenceClassifier:

    def __init__(self, model):

        self.model = model

    def classify(self, prompts):

        if not prompts:

            return []

        results = []

        for start in range(

            0,

            len(prompts),

            EVIDENCE_BATCH_SIZE

        ):

            batch = prompts[

                start:

                start + EVIDENCE_BATCH_SIZE

            ]

            output = self.model.predict_batch(
                batch
            )

            probabilities = np.asarray(

                output["v41_probabilities"],

                dtype=np.float64

            )

            vectors = np.asarray(

                output["v41_predictions"],

                dtype=int

            )

            states = np.asarray(

                output["state_probabilities"],

                dtype=np.float64

            )

            marginals = probabilities @ PATTERNS

            for index in range(len(batch)):

                results.append({

                    "text": batch[index],

                    "vector":

                        vectors[index].tolist(),

                    "marginals":

                        marginals[index].tolist(),

                    "state_probabilities":

                        states[index].tolist(),

                    "combination_confidence":

                        float(

                            probabilities[index].max()

                        )

                })

        return results

    def single_intent(self, result):

        if result is None:

            return None

        vector = np.asarray(
            result["vector"]
        )

        indices = np.flatnonzero(
            vector == 1
        )

        if len(indices) != 1:

            return None

        return int(indices[0])

    def classify_evidence(self, evidence):

        texts = []

        for item in evidence:

            if item["text"]:

                texts.append(item["text"])

            if item.get("object"):

                texts.append(item["object"])

        unique = list(
            dict.fromkeys(texts)
        )

        predictions = self.classify(unique)

        lookup = dict(
            zip(unique, predictions)
        )

        results = []

        for item in evidence:

            action_result = lookup.get(
                item["text"]
            )

            object_result = lookup.get(
                item.get("object")
            )

            action_intent = self.single_intent(
                action_result
            )

            object_intent = self.single_intent(
                object_result
            )

            agreement = (

                action_intent is not None

                and object_intent is not None

                and action_intent == object_intent

                and item["text"] != item.get("object")

            )

            action_score = (

                action_result["marginals"][
                    action_intent
                ]

                if action_intent is not None

                else 0.0

            )

            object_score = (

                object_result["marginals"][
                    object_intent
                ]

                if object_intent is not None

                else 0.0

            )

            result = dict(item)

            result.update({

                "intent_index": action_intent,

                "intent": (

                    LABELS[action_intent]

                    if action_intent is not None

                    else None

                ),

                "vector":

                    action_result["vector"],

                "marginals":

                    action_result["marginals"],

                "action_score":

                    float(action_score),

                "object_score":

                    float(object_score),

                "object_intent": (

                    LABELS[object_intent]

                    if object_intent is not None

                    else None

                ),

                "object_agreement":

                    bool(agreement),

                "object_prediction":

                    object_result

            })

            results.append(result)

        return results

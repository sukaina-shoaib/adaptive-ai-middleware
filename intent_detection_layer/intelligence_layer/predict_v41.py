import json
import joblib
import numpy as np

from .config import (
    LABELS,
    MODEL_DIR
)

from .predict_v40 import IntentPredictorV40

from .prohibition_aware_fusion import (
    predict_probabilities,
    decode_predictions
)

from .three_state_fusion import (
    marginal_probabilities
)

V41_MODEL_PATH = (
    MODEL_DIR
    / "prohibition_aware_fusion"
    / "model.joblib"
)

class IntentPredictorV41:

    def __init__(self):

        print("Loading existing V40 pipeline...")

        self.v40 = IntentPredictorV40()

        print("\nLoading V41 fusion model...")

        self.fusion = joblib.load(
            V41_MODEL_PATH
        )

        self.selected = self.fusion["selected"]

        if self.selected != "V41_p2.0_reg0.01":

            raise ValueError(
                "Unexpected V41 candidate: "
                + self.selected
            )

        if not self.fusion["development_improvement"]:

            raise ValueError(
                "V41 did not pass development acceptance."
            )

        assert list(
            self.fusion["labels"]
        ) == list(LABELS)

        self.weights = np.asarray(

            self.fusion["fusion_model"]["weights"],

            dtype=np.float64

        )

        assert self.weights.shape == (2,)

        assert np.isfinite(self.weights).all()

        assert np.all(self.weights >= 0)

        assert np.array_equal(

            self.fusion["calibration_ids"],

            self.v40.fusion["calibration_ids"]

        )

        assert np.array_equal(

            self.fusion["selection_ids"],

            self.v40.fusion["selection_ids"]

        )

        print("\nV41 selected candidate:", self.selected)

        print("Requested weight:", self.weights[0])

        print("Prohibition weight:", self.weights[1])

        print("V41 predictor ready.")

    def predict_batch(self, prompts):

        # Reuse the existing V40 pipeline.
        # No additional encoders are loaded.

        output = self.v40.predict_batch(
            prompts
        )

        base_probabilities = output[
            "v39_probabilities"
        ]

        state_probabilities = output[
            "state_probabilities"
        ]

        # Apply the new learned V41 weights
        v41_probabilities = predict_probabilities(

            base_probabilities,

            state_probabilities,

            self.weights

        )

        assert np.isfinite(
            v41_probabilities
        ).all()

        assert np.allclose(

            v41_probabilities.sum(axis=1),

            1.0,

            atol=1e-5

        )

        v41_predictions = decode_predictions(
            v41_probabilities
        )

        return {

            "v39_probabilities":
                base_probabilities,

            "state_probabilities":
                state_probabilities,

            "v40_probabilities":
                output["final_probabilities"],

            "v41_probabilities":
                v41_probabilities,

            "v39_predictions":
                output["v39_predictions"],

            "specialist_predictions":
                output["specialist_predictions"],

            "v40_predictions":
                output["final_predictions"],

            "v41_predictions":
                v41_predictions

        }

    def predict(self, prompt):

        output = self.predict_batch(
            [prompt]
        )

        vector = output[
            "v41_predictions"
        ][0]

        probabilities = output[
            "v41_probabilities"
        ][0]

        states = output[
            "state_probabilities"
        ][0]

        marginals = marginal_probabilities(

            output["v41_probabilities"]

        )[0]

        intents = [

            label

            for label, value in zip(
                LABELS,
                vector
            )

            if value == 1

        ]

        detected_prohibitions = [

            LABELS[index]

            for index in range(len(LABELS))

            if np.argmax(states[index]) == 2

        ]

        return {

            "prompt": prompt,

            "model": "V41",

            "fusion_candidate": self.selected,

            "intents": intents,

            "target_vector": vector.tolist(),

            "confidence": float(
                probabilities.max()
            ),

            "intent_probabilities": {

                label: float(
                    marginals[index]
                )

                for index, label in enumerate(LABELS)

            },

            "detected_prohibitions":
                detected_prohibitions,

            "state_probabilities": {

                label: {

                    "neutral": float(
                        states[index, 0]
                    ),

                    "requested": float(
                        states[index, 1]
                    ),

                    "prohibited": float(
                        states[index, 2]
                    )

                }

                for index, label in enumerate(LABELS)

            },

            "v39_vector": output[
                "v39_predictions"
            ][0].tolist(),

            "specialist_vector": output[
                "specialist_predictions"
            ][0].tolist(),

            "v40_vector": output[
                "v40_predictions"
            ][0].tolist()

        }

def main():

    predictor = IntentPredictorV41()

    while True:

        prompt = input(
            "\nEnter prompt: "
        ).strip()

        if prompt.lower() in [
            "exit",
            "quit"
        ]:

            break

        if not prompt:

            continue

        result = predictor.predict(
            prompt
        )

        print(
            json.dumps(
                result,
                indent=4,
                ensure_ascii=False
            )
        )

if __name__ == "__main__":

    main()

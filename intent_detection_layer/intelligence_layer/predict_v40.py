import joblib
import numpy as np

from .config import (
    LABELS,
    MODEL_DIR
)

from .predict import IntentPredictor

from .ensemble import final_prediction_probabilities

from .semantic_encoder import SemanticEncoder

from .three_state import (
    STATE_NAMES,
    predict_three_state
)

from .three_state_fusion import (
    fusion_probabilities,
    decode_fusion,
    marginal_probabilities
)

SPECIALIST_PATH = (
    MODEL_DIR
    / "three_state"
    / "model.joblib"
)

FUSION_PATH = (
    MODEL_DIR
    / "three_state_fusion"
    / "model.joblib"
)

class IntentPredictorV40:

    def __init__(self):

        print("Loading frozen V39 ensemble...")

        self.v39 = IntentPredictor()

        print("Loading three-state specialist...")

        self.specialist = joblib.load(
            SPECIALIST_PATH
        )

        print("Loading learned fusion model...")

        self.fusion = joblib.load(
            FUSION_PATH
        )

        self.selected = self.fusion["selected"]

        if self.selected != "joint_reg_0.01":

            raise ValueError(
                "Unexpected selected fusion model: "
                + self.selected
            )

        self.weights = np.asarray(

            self.fusion["fusion_model"]["weights"],

            dtype=np.float64

        )

        assert self.weights.shape == (2,)

        assert list(
            self.specialist["labels"]
        ) == list(LABELS)

        assert list(
            self.fusion["labels"]
        ) == list(LABELS)

        assert list(
            self.specialist["state_names"]
        ) == list(STATE_NAMES)

        print("Loading specialist encoder...")

        self.encoder = SemanticEncoder()

        print("\nSelected model:", self.selected)

        print("Requested weight:", self.weights[0])

        print("Prohibition weight:", self.weights[1])

        print("V40 intent predictor ready.")

    # Batch inference
    def predict_batch(self, prompts):

        if not prompts:

            raise ValueError(
                "No prompts provided."
            )

        if any(
            not isinstance(prompt, str)
            or not prompt.strip()
            for prompt in prompts
        ):

            raise ValueError(
                "Prompts must be non-empty strings."
            )

        # V39 combination probabilities
        base_representations = (

            self.v39.encoder.encode_many(
                prompts
            )

        )

        base_probabilities = (

            final_prediction_probabilities(

                prompts,

                base_representations,

                self.v39.bundle

            )

        )

        # V40 three-state probabilities
        representations = self.encoder.encode(
            prompts
        )

        state_probabilities = predict_three_state(

            prompts,

            representations,

            self.specialist

        )

        # Learned structured fusion
        final_probabilities = fusion_probabilities(

            base_probabilities,

            state_probabilities,

            self.weights

        )

        # Decode each model
        base_predictions = decode_fusion(

            base_probabilities

        )

        specialist_states = np.argmax(

            state_probabilities,

            axis=2

        )

        specialist_predictions = (

            specialist_states == 1

        ).astype(int)

        final_predictions = decode_fusion(

            final_probabilities

        )

        return {

            "v39_probabilities": base_probabilities,

            "state_probabilities": state_probabilities,

            "final_probabilities": final_probabilities,

            "v39_predictions": base_predictions,

            "specialist_predictions": specialist_predictions,

            "final_predictions": final_predictions

        }

    # Single-prompt inference
    def predict(self, prompt):

        result = self.predict_batch(
            [prompt]
        )

        vector = result[
            "final_predictions"
        ][0]

        base_vector = result[
            "v39_predictions"
        ][0]

        specialist_vector = result[
            "specialist_predictions"
        ][0]

        probabilities = result[
            "final_probabilities"
        ][0]

        states = result[
            "state_probabilities"
        ][0]

        marginals = marginal_probabilities(

            result["final_probabilities"]

        )[0]

        intents = [

            label

            for label, value in zip(
                LABELS,
                vector
            )

            if value == 1

        ]

        prohibited_intents = [

            LABELS[index]

            for index in range(len(LABELS))

            if np.argmax(states[index]) == 2

        ]

        return {

            "prompt": prompt,

            "model": "V40",

            "fusion_candidate": self.selected,

            "intents": intents,

            "target_vector": vector.tolist(),

            "confidence": float(
                probabilities.max()
            ),

            "intent_probabilities": {

                label: float(marginals[index])

                for index, label in enumerate(LABELS)

            },

            "detected_prohibitions": prohibited_intents,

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

            "v39_vector": base_vector.tolist(),

            "specialist_vector": specialist_vector.tolist()

        }

# Interactive testing
def main():

    predictor = IntentPredictorV40()

    while True:

        prompt = input("\nEnter prompt: ").strip()

        if prompt.lower() in ["exit", "quit"]:

            break

        if not prompt:

            continue

        result = predictor.predict(prompt)

        print("\nV39 vector:", result["v39_vector"])

        print(
            "Specialist vector:",
            result["specialist_vector"]
        )

        print(
            "Final V40 vector:",
            result["target_vector"]
        )

        print("\nDetected intents:", result["intents"])

        print(
            "Detected prohibitions:",
            result["detected_prohibitions"]
        )

        print(

            "Confidence:",

            round(result["confidence"] * 100, 2),

            "%"

        )

        print("\nFinal intent probabilities:")

        for label, probability in (
            result["intent_probabilities"].items()
        ):

            print(

                label,

                ":",

                round(probability * 100, 2),

                "%"

            )

        print("\nThree-state probabilities:")

        for label, states in (
            result["state_probabilities"].items()
        ):

            print("\n", label)

            for state, probability in states.items():

                print(

                    state,

                    ":",

                    round(probability * 100, 2),

                    "%"

                )

if __name__ == "__main__":

    main()

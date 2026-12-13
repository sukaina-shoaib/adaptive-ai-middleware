from .config import FINAL_MODEL_DIR, LABELS

from .expert_models import load_model_bundle

from .ensemble import final_prediction_probabilities

from .decoder import (
    PATTERNS,
    decode_predictions,
    get_intent_names
)

from .trained_model.final_v39.intent_detector import Encoder

class IntentPredictor:

    def __init__(self):

        self.bundle = load_model_bundle()

        self.encoder = Encoder(
            FINAL_MODEL_DIR / "encoder/model.onnx",
            FINAL_MODEL_DIR / "encoder/tokenizer.json"
        )

        print("Intent prediction model ready")

    def predict(self, prompt):

        if not isinstance(prompt, str):
            raise ValueError("Prompt must be text")

        if not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        prompts = [prompt]

        representations = self.encoder.encode_many(
            prompts
        )

        probabilities = final_prediction_probabilities(
            prompts,
            representations,
            self.bundle
        )

        vector = decode_predictions(
            probabilities
        )[0]

        intents = get_intent_names(vector)

        intent_probabilities = (
            probabilities[0] @ PATTERNS
        )

        confidence = float(
            probabilities[0].max()
        )

        result = {
            "prompt": prompt,
            "intents": intents,
            "target_vector": vector.tolist(),
            "confidence": confidence,
            "intent_probabilities": {
                label: float(probability)
                for label, probability in zip(
                    LABELS,
                    intent_probabilities
                )
            }
        }

        return result

if __name__ == "__main__":

    predictor = IntentPredictor()

    while True:

        prompt = input("\nEnter your prompt: ")

        if prompt.lower() == "exit":
            break

        if not prompt.strip():
            continue

        result = predictor.predict(prompt)

        print("Detected intents:", result["intents"])

        print("Target vector:", result["target_vector"])

        print(
            "Combination probability:",
            round(result["confidence"] * 100, 2),
            "%"
        )

        for label, probability in result[
            "intent_probabilities"
        ].items():

            print(
                label,
                ":",
                round(probability * 100, 2),
                "%"
            )

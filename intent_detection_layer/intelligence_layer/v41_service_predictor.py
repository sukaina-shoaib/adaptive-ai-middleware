from intelligence_layer.predict_v41 import IntentPredictorV41

class FinalIntentPredictor:

    def __init__(self):

        self.model = IntentPredictorV41()
        self.model_version = "V41"

    def predict(self, prompt):

        if not isinstance(prompt, str):
            raise ValueError("Prompt must be a string.")

        cleaned_prompt = prompt.strip()

        if not cleaned_prompt:
            raise ValueError("Prompt cannot be empty.")

        result = dict(
            self.model.predict(cleaned_prompt)
        )

        result["prompt"] = prompt
        result["model"] = self.model_version

        return result

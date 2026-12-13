import json
import joblib
import numpy as np

from .config import FINAL_MODEL_DIR, FINAL_MODEL_PATH

from .trained_model.final_v39.intent_detector import (
    expert_probability,
    sha256_file
)

def load_model_bundle():

    manifest_path = FINAL_MODEL_DIR / "manifest.json"

    with open(manifest_path, encoding="utf-8") as file:
        manifest = json.load(file)

    if manifest["candidate"] != "V_composed":
        raise ValueError("Incorrect final model")

    if not manifest.get("verified"):
        raise ValueError("Model export is not verified")

    # Verify copied model files
    for name, expected_hash in manifest["files_sha256"].items():

        path = FINAL_MODEL_DIR / name

        if sha256_file(path) != expected_hash:
            raise ValueError(f"File integrity error: {name}")

    bundle = joblib.load(FINAL_MODEL_PATH)

    assert len(bundle["experts"]) == 3

    print("Final model loaded successfully")

    return bundle

def predict_experts(prompts, representations, bundle):

    probabilities = []

    for expert in bundle["experts"]:

        prediction = expert_probability(
            prompts,
            representations,
            expert
        )

        probabilities.append(prediction)

    return np.stack(probabilities, axis=1)

if __name__ == "__main__":

    bundle = load_model_bundle()

    for expert in bundle["experts"]:
        print("Loaded expert:", expert["mode"])

    print("Expert loading test passed")

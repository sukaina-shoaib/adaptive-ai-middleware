import json
import numpy as np

from intelligence_layer.config import (
    PROJECT_DIR,
    RESULTS_DIR
)

from persistence_layer.dataset_repository import (
    load_dataset,
    load_external_dataset,
    normalize_text
)

from intelligence_layer.predict import IntentPredictor

from .metrics import (
    calculate_metrics,
    calculate_intent_type_accuracy,
    calculate_prohibition_metrics
)


def run_test():

    dataset_path = (
        PROJECT_DIR
        / "benchmarking"
        / "independent"
        / "test_dataset.json"
    )

    with open(
        dataset_path,
        encoding="utf-8"
    ) as file:

        dataset = json.load(file)

    # Check overlap with existing datasets
    old_prompts, _, _ = load_dataset()

    external_prompts, _ = load_external_dataset()

    existing = {
        normalize_text(prompt)
        for prompt in old_prompts + external_prompts
    }

    seen = set()

    for row in dataset:

        prompt = normalize_text(row["prompt"])

        if prompt in existing:

            raise ValueError(
                "Existing dataset overlap: "
                + row["prompt"]
            )

        if prompt in seen:

            raise ValueError(
                "Duplicate test prompt: "
                + row["prompt"]
            )

        seen.add(prompt)

    print("Exact overlap check passed.")

    predictor = IntentPredictor()

    actual = []
    predicted = []
    prohibited = []
    details = []

    for index, row in enumerate(dataset):

        result = predictor.predict(
            row["prompt"]
        )

        expected = row["target_vector"]

        prediction = result["target_vector"]

        correct = expected == prediction

        actual.append(expected)
        predicted.append(prediction)

        prohibited.append(
            row["prohibited_vector"]
        )

        details.append({
            "prompt": row["prompt"],
            "actual": expected,
            "predicted": prediction,
            "correct": correct,
            "prohibited": row["prohibited_vector"]
        })

        print("\nPrompt", index + 1)
        print(row["prompt"])

        print("Expected:", expected)
        print("Predicted:", prediction)

        if correct:
            print("Result: Correct")

        else:
            print("Result: Incorrect")

    actual = np.array(actual)
    predicted = np.array(predicted)
    prohibited = np.array(prohibited)

    results = calculate_metrics(
        actual,
        predicted
    )

    intent_types = calculate_intent_type_accuracy(
        actual,
        predicted
    )

    prohibition_results = (
        calculate_prohibition_metrics(
            actual,
            predicted,
            prohibited
        )
    )

    report = {
        "metrics": results,
        "intent_types": intent_types,
        "prohibition": prohibition_results,
        "predictions": details
    }

    print("\nFINAL TEST RESULTS")

    print("Total:", len(dataset))

    print(
        "Correct:",
        results["correct_predictions"]
    )

    print(
        "Accuracy:",
        round(
            results["exact_match_accuracy"] * 100,
            2
        ),
        "%"
    )

    print("\nProhibition results:")

    print(
        json.dumps(
            prohibition_results,
            indent=4
        )
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        RESULTS_DIR
        / "independent_test_results.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nResults saved:", output_path)


if __name__ == "__main__":

    run_test()

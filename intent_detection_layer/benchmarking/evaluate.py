import json
import time
import numpy as np
import matplotlib.pyplot as plt

from intelligence_layer.config import (
    LABELS,
    RESULTS_DIR,
    GRAPHS_DIR,
    PROCESSED_DATA_DIR
)

from persistence_layer.dataset_repository import (
    load_dataset,
    load_external_dataset
)

from intelligence_layer.predict import IntentPredictor

from intelligence_layer.ensemble import (
    final_prediction_probabilities
)

from intelligence_layer.decoder import (
    decode_predictions
)

from .metrics import (
    calculate_metrics,
    calculate_label_metrics,
    calculate_intent_type_accuracy,
    calculate_prohibition_metrics
)


# Historical V39 results for comparison
REFERENCE = {
    "internal": 567 / 621,
    "external": 156 / 200,
    "combined": 723 / 821
}


from persistence_layer.dataset_repository import load_partitions


# Predict prompts in small batches
def predict_dataset(predictor, prompts):

    predictions = []

    batch_size = 16

    total = len(prompts)

    for start in range(0, total, batch_size):

        batch = prompts[start:start + batch_size]

        representations = (
            predictor.encoder.encode_many(batch)
        )

        probabilities = (
            final_prediction_probabilities(
                batch,
                representations,
                predictor.bundle
            )
        )

        vectors = decode_predictions(
            probabilities
        )

        predictions.extend(vectors.tolist())

        completed = min(
            start + batch_size,
            total
        )

        print(f"Processed: {completed}/{total}")

    return np.array(predictions)


def print_metrics(name, metrics):

    print("\n" + "=" * 45)
    print(name.upper())
    print("=" * 45)

    print(
        "Evaluated records:",
        metrics["evaluated_records"]
    )

    print(
        "Correct predictions:",
        metrics["correct_predictions"]
    )

    print(
        "Incorrect predictions:",
        metrics["incorrect_predictions"]
    )

    print(
        "Exact match accuracy:",
        round(
            metrics["exact_match_accuracy"] * 100,
            2
        ),
        "%"
    )

    print(
        "Macro precision:",
        round(metrics["macro_precision"], 4)
    )

    print(
        "Macro recall:",
        round(metrics["macro_recall"], 4)
    )

    print(
        "Macro F1:",
        round(metrics["macro_f1"], 4)
    )

    print(
        "Micro F1:",
        round(metrics["micro_f1"], 4)
    )

    print(
        "Hamming loss:",
        round(metrics["hamming_loss"], 4)
    )


# Store incorrect predictions for error analysis
def save_errors(
    name,
    prompts,
    actual,
    predicted,
    prohibited
):

    errors = []

    for index in range(len(prompts)):

        if np.any(actual[index] == -1):
            continue

        if not np.array_equal(
            actual[index],
            predicted[index]
        ):

            errors.append({
                "prompt": prompts[index],

                "actual": actual[index].tolist(),

                "predicted": predicted[index].tolist(),

                "prohibited": prohibited[index].tolist()
            })

    path = RESULTS_DIR / f"{name}_errors.json"

    with open(path, "w", encoding="utf-8") as file:

        json.dump(
            errors,
            file,
            indent=4,
            ensure_ascii=False
        )


# Plot old and reproduced accuracy
def plot_accuracy(results):

    names = [
        "Internal",
        "External",
        "Combined"
    ]

    old = [
        REFERENCE[name.lower()] * 100
        for name in names
    ]

    current = [
        results[name.lower()][
            "exact_match_accuracy"
        ] * 100
        for name in names
    ]

    positions = np.arange(len(names))

    width = 0.35

    plt.figure(figsize=(9, 5))

    plt.bar(
        positions - width / 2,
        old,
        width,
        label="Original V39"
    )

    plt.bar(
        positions + width / 2,
        current,
        width,
        label="Clean project"
    )

    plt.xticks(positions, names)

    plt.ylabel("Accuracy (%)")
    plt.title("Original vs Reproduced V39 Accuracy")
    plt.ylim(0, 100)
    plt.legend()

    plt.tight_layout()

    plt.savefig(
        GRAPHS_DIR / "accuracy_comparison.png",
        dpi=300
    )

    plt.close()


# Plot precision, recall and F1 per label
def plot_label_metrics(results):

    precision = [
        results[label]["precision"]
        for label in LABELS
    ]

    recall = [
        results[label]["recall"]
        for label in LABELS
    ]

    f1 = [
        results[label]["f1"]
        for label in LABELS
    ]

    positions = np.arange(len(LABELS))

    width = 0.25

    plt.figure(figsize=(10, 5))

    plt.bar(
        positions - width,
        precision,
        width,
        label="Precision"
    )

    plt.bar(
        positions,
        recall,
        width,
        label="Recall"
    )

    plt.bar(
        positions + width,
        f1,
        width,
        label="F1-score"
    )

    plt.xticks(positions, LABELS)
    plt.ylim(0, 1)
    plt.ylabel("Score")

    plt.title("Combined Benchmark Label Metrics")

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        GRAPHS_DIR / "label_metrics.png",
        dpi=300
    )

    plt.close()


def evaluate():

    start_time = time.time()

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    GRAPHS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Loading datasets...")

    prompts, targets, prohibited = load_dataset()

    partitions = load_partitions()

    test_ids = np.array(
        partitions["test"]
    )

    # Internal testing data
    internal_prompts = [
        prompts[index] for index in test_ids
    ]

    internal_targets = targets[test_ids]

    internal_prohibited = prohibited[test_ids]

    # External testing data
    external_prompts, external_targets = (
        load_external_dataset()
    )

    # External prohibition annotations are unknown
    external_prohibited = np.full(
        external_targets.shape,
        -1
    )

    print("Loading frozen V39 model...")

    predictor = IntentPredictor()

    print("\nEvaluating internal dataset...")

    internal_predictions = predict_dataset(
        predictor,
        internal_prompts
    )

    print("\nEvaluating external dataset...")

    external_predictions = predict_dataset(
        predictor,
        external_prompts
    )

    # Combine the evaluation datasets
    combined_targets = np.vstack([
        internal_targets,
        external_targets
    ])

    combined_predictions = np.vstack([
        internal_predictions,
        external_predictions
    ])

    combined_prohibited = np.vstack([
        internal_prohibited,
        external_prohibited
    ])

    # Main evaluation metrics
    results = {
        "internal": calculate_metrics(
            internal_targets,
            internal_predictions
        ),

        "external": calculate_metrics(
            external_targets,
            external_predictions
        ),

        "combined": calculate_metrics(
            combined_targets,
            combined_predictions
        )
    }

    for name in [
        "internal",
        "external",
        "combined"
    ]:

        print_metrics(
            name,
            results[name]
        )

    # Per-label evaluation
    results["label_metrics"] = (
        calculate_label_metrics(
            combined_targets,
            combined_predictions
        )
    )

    # Single and multi-intent performance
    results["intent_type_metrics"] = {
        "internal": calculate_intent_type_accuracy(
            internal_targets,
            internal_predictions
        ),

        "external": calculate_intent_type_accuracy(
            external_targets,
            external_predictions
        ),

        "combined": calculate_intent_type_accuracy(
            combined_targets,
            combined_predictions
        )
    }

    # Negation and prohibition evaluation
    results["prohibition_metrics"] = (
        calculate_prohibition_metrics(
            internal_targets,
            internal_predictions,
            internal_prohibited
        )
    )

    print("\nPROHIBITION EVALUATION")

    for name, value in results[
        "prohibition_metrics"
    ].items():

        print(name, ":", value)

    print("\nSINGLE AND MULTI-INTENT RESULTS")

    print(
        json.dumps(
            results["intent_type_metrics"],
            indent=4
        )
    )

    # Save errors
    save_errors(
        "internal",
        internal_prompts,
        internal_targets,
        internal_predictions,
        internal_prohibited
    )

    save_errors(
        "external",
        external_prompts,
        external_targets,
        external_predictions,
        external_prohibited
    )

    # Compare against historical V39
    print("\nBENCHMARK COMPARISON")

    for name, old_accuracy in REFERENCE.items():

        current_accuracy = results[name][
            "exact_match_accuracy"
        ]

        difference = (
            current_accuracy - old_accuracy
        ) * 100

        print(
            name,
            "Original:",
            round(old_accuracy * 100, 2),
            "Current:",
            round(current_accuracy * 100, 2),
            "Difference:",
            round(difference, 4),
            "percentage points"
        )

    results["reference_accuracy"] = REFERENCE

    results["evaluation_seconds"] = (
        time.time() - start_time
    )

    # Save evaluation metrics
    output_path = (
        RESULTS_DIR / "final_model_metrics.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    # Save predictions for later comparison
    np.savez_compressed(
        RESULTS_DIR / "predictions.npz",

        internal_ids=test_ids,

        internal_targets=internal_targets,

        internal_predictions=internal_predictions,

        internal_prohibited=internal_prohibited,

        external_targets=external_targets,

        external_predictions=external_predictions
    )

    # Create benchmarking graphs
    plot_accuracy(results)

    plot_label_metrics(
        results["label_metrics"]
    )

    print("\nEvaluation completed.")

    print("Results saved:", RESULTS_DIR)

    print("Graphs saved:", GRAPHS_DIR)


if __name__ == "__main__":

    evaluate()

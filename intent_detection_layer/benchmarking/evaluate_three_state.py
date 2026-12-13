import json
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    hamming_loss
)

from intelligence_layer.config import (
    LABELS,
    MODEL_DIR,
    RESULTS_DIR,
    GRAPHS_DIR,
    PROCESSED_DATA_DIR
)

from persistence_layer.dataset_repository import (
    load_dataset,
    load_external_dataset
)

from intelligence_layer.predict_v40 import (
    IntentPredictorV40
)


MODEL_NAMES = [

    "V39",

    "Three_state",

    "V40_fusion"

]


# Read original data partitions
from persistence_layer.dataset_repository import load_partitions


# Select prompts by dataset index
def select_rows(values, ids):

    return [

        values[int(index)]

        for index in ids

    ]


# Run all three models
def predict_dataset(
    predictor,
    prompts
):

    predictions = {

        name: []

        for name in MODEL_NAMES

    }

    state_probabilities = []

    final_probabilities = []

    batch_size = 16

    for start in range(

        0,

        len(prompts),

        batch_size

    ):

        batch = prompts[

            start:start + batch_size

        ]

        result = predictor.predict_batch(
            batch
        )

        predictions["V39"].append(

            result["v39_predictions"]

        )

        predictions["Three_state"].append(

            result["specialist_predictions"]

        )

        predictions["V40_fusion"].append(

            result["final_predictions"]

        )

        state_probabilities.append(

            result["state_probabilities"]

        )

        final_probabilities.append(

            result["final_probabilities"]

        )

        print(

            "Processed:",

            min(

                start + batch_size,

                len(prompts)

            ),

            "/",

            len(prompts)

        )

    return {

        "predictions": {

            name: np.concatenate(
                batches,
                axis=0
            )

            for name, batches in predictions.items()

        },

        "state_probabilities": np.concatenate(

            state_probabilities,

            axis=0

        ),

        "final_probabilities": np.concatenate(

            final_probabilities,

            axis=0

        )

    }


# Evaluate requested intent classification
def calculate_metrics(
    actual,
    predicted,
    prohibited
):

    actual = np.asarray(actual)

    predicted = np.asarray(predicted)

    prohibited = np.asarray(prohibited)

    fully_known = np.all(

        actual != -1,

        axis=1

    )

    y_true = actual[fully_known]

    y_pred = predicted[fully_known]

    matches = np.all(

        y_true == y_pred,

        axis=1

    )

    cardinality = y_true.sum(axis=1)

    single = cardinality == 1

    multi = cardinality > 1

    negative_prompts = np.any(

        prohibited == 1,

        axis=1

    )

    violations = (

        (predicted == 1)

        &

        (prohibited == 1)

    )

    violated_prompts = np.any(

        violations,

        axis=1

    )

    negative_count = int(
        negative_prompts.sum()
    )

    violation_count = int(
        violated_prompts.sum()
    )

    compliance = (

        1 - violation_count / negative_count

        if negative_count > 0

        else None

    )

    negative_known = (

        negative_prompts

        & fully_known

    )

    negative_exact = (

        float(

            np.all(

                actual[negative_known]

                ==

                predicted[negative_known],

                axis=1

            ).mean()

        )

        if negative_known.any()

        else None

    )

    return {

        "records": len(y_true),

        "correct": int(matches.sum()),

        "incorrect": int((~matches).sum()),

        "exact_match_accuracy": float(
            matches.mean()
        ),

        "macro_precision": float(

            precision_score(

                y_true,

                y_pred,

                average="macro",

                zero_division=0

            )

        ),

        "macro_recall": float(

            recall_score(

                y_true,

                y_pred,

                average="macro",

                zero_division=0

            )

        ),

        "macro_f1": float(

            f1_score(

                y_true,

                y_pred,

                average="macro",

                zero_division=0

            )

        ),

        "micro_f1": float(

            f1_score(

                y_true,

                y_pred,

                average="micro",

                zero_division=0

            )

        ),

        "hamming_loss": float(

            hamming_loss(
                y_true,
                y_pred
            )

        ),

        "single_intent_records": int(
            single.sum()
        ),

        "single_intent_accuracy": (

            float(matches[single].mean())

            if single.any() else None

        ),

        "multi_intent_records": int(
            multi.sum()
        ),

        "multi_intent_accuracy": (

            float(matches[multi].mean())

            if multi.any() else None

        ),

        "negative_prompts": negative_count,

        "prohibition_violations": violation_count,

        "prohibited_labels_predicted": int(
            violations.sum()
        ),

        "prohibition_compliance": compliance,

        "exact_match_on_negative_prompts": negative_exact,

        "empty_predictions": int(

            (predicted.sum(axis=1) == 0).sum()

        )

    }


# Compare corrections and regressions
def compare_predictions(
    actual,
    base,
    improved
):

    known = np.all(

        actual != -1,

        axis=1

    )

    base_correct = np.all(

        actual[known] == base[known],

        axis=1

    )

    improved_correct = np.all(

        actual[known] == improved[known],

        axis=1

    )

    return {

        "both_correct": int(

            (base_correct & improved_correct).sum()

        ),

        "both_incorrect": int(

            (~base_correct & ~improved_correct).sum()

        ),

        "corrections": int(

            (~base_correct & improved_correct).sum()

        ),

        "regressions": int(

            (base_correct & ~improved_correct).sum()

        )

    }


# Save all incorrect predictions
def collect_errors(
    prompts,
    actual,
    prohibited,
    predictions
):

    errors = []

    for index, prompt in enumerate(prompts):

        expected = actual[index]

        if np.any(expected == -1):

            continue

        if np.array_equal(

            expected,

            predictions["V40_fusion"][index]

        ):

            continue

        errors.append({

            "prompt": prompt,

            "expected": expected.tolist(),

            "prohibited": prohibited[index].tolist(),

            "v39": predictions[
                "V39"
            ][index].tolist(),

            "three_state": predictions[
                "Three_state"
            ][index].tolist(),

            "v40_fusion": predictions[
                "V40_fusion"
            ][index].tolist()

        })

    return errors


# Print comparison table
def print_results(name, results):

    print("\n" + "=" * 85)

    print(name.upper())

    print("=" * 85)

    print(

        f"{'Model':<20}"

        f"{'Correct':>10}"

        f"{'Accuracy':>12}"

        f"{'Macro F1':>12}"

        f"{'Compliance':>14}"

    )

    print("-" * 85)

    for model, values in results.items():

        compliance = values[
            "prohibition_compliance"
        ]

        compliance_text = (

            f"{compliance * 100:.2f}%"

            if compliance is not None

            else "N/A"

        )

        print(

            f"{model:<20}"

            f"{values['correct']:>10}"

            f"{values['exact_match_accuracy'] * 100:>11.2f}%"

            f"{values['macro_f1'] * 100:>11.2f}%"

            f"{compliance_text:>14}"

        )


# Generate benchmark comparison graphs
def create_graphs(report):

    datasets = [

        "selection",

        "internal",

        "external",

        "combined"

    ]

    x = np.arange(len(datasets))

    width = 0.25

    plt.figure(figsize=(11, 6))

    for index, model in enumerate(MODEL_NAMES):

        values = [

            report[dataset][model][
                "exact_match_accuracy"
            ] * 100

            for dataset in datasets

        ]

        plt.bar(

            x + index * width,

            values,

            width,

            label=model

        )

    plt.xticks(

        x + width,

        [name.title() for name in datasets]

    )

    plt.ylabel("Exact Match Accuracy (%)")

    plt.ylim(0, 100)

    plt.title("V39 and V40 Accuracy Comparison")

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        GRAPHS_DIR / "v40_accuracy_comparison.png",

        dpi=150

    )

    plt.close()

    # Prohibition compliance graph
    datasets = ["selection", "internal"]

    x = np.arange(len(datasets))

    plt.figure(figsize=(9, 6))

    for index, model in enumerate(MODEL_NAMES):

        values = [

            report[dataset][model][
                "prohibition_compliance"
            ] * 100

            for dataset in datasets

        ]

        plt.bar(

            x + index * width,

            values,

            width,

            label=model

        )

    plt.xticks(

        x + width,

        [name.title() for name in datasets]

    )

    plt.ylabel("Prohibition Compliance (%)")

    plt.ylim(0, 100)

    plt.title("V39 and V40 Negation Compliance")

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        GRAPHS_DIR / "v40_prohibition_comparison.png",

        dpi=150

    )

    plt.close()


# Main benchmark evaluation
def evaluate():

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

    targets = np.asarray(targets)

    prohibited = np.asarray(prohibited)

    external_prompts, external_targets = (

        load_external_dataset()

    )

    external_targets = np.asarray(

        external_targets,

        dtype=int

    )

    external_prohibited = np.full(

        external_targets.shape,

        -1,

        dtype=int

    )

    partitions = load_partitions()

    selection_ids = np.asarray(

        partitions["selection"],

        dtype=int

    )

    internal_ids = np.asarray(

        partitions["test"],

        dtype=int

    )

    train_ids = np.asarray(

        partitions["full_train"],

        dtype=int

    )

    assert len(selection_ids) == 296

    assert len(internal_ids) == 639

    assert len(external_prompts) == 200

    assert not np.intersect1d(

        train_ids,

        internal_ids

    ).size

    assert not np.intersect1d(

        selection_ids,

        internal_ids

    ).size

    predictor = IntentPredictorV40()

    assert np.array_equal(

        predictor.fusion["selection_ids"],

        selection_ids

    )

    report = {}

    # Verify selection reproduction first
    print("\nEvaluating selection partition...")

    selection_output = predict_dataset(

        predictor,

        select_rows(prompts, selection_ids)

    )

    selection_predictions = selection_output[
        "predictions"
    ]

    reference_path = (

        MODEL_DIR

        / "three_state_fusion"

        / "selection_predictions.npz"

    )

    with np.load(

        reference_path,

        allow_pickle=False

    ) as reference:

        assert np.array_equal(

            selection_predictions["V39"],

            reference["V39"]

        ), "V39 selection reproduction failed."

        assert np.array_equal(

            selection_predictions["Three_state"],

            reference["V40"]

        ), "Specialist selection reproduction failed."

        assert np.array_equal(

            selection_predictions["V40_fusion"],

            reference[predictor.selected]

        ), "Fusion selection reproduction failed."

    print("\nSelection prediction reproduction passed.")

    report["selection"] = {

        name: calculate_metrics(

            targets[selection_ids],

            prediction,

            prohibited[selection_ids]

        )

        for name, prediction in
        selection_predictions.items()

    }

    # Evaluate internal benchmark
    internal_prompts = select_rows(

        prompts,

        internal_ids

    )

    internal_targets = targets[
        internal_ids
    ]

    internal_prohibited = prohibited[
        internal_ids
    ]

    print("\nEvaluating internal benchmark...")

    internal_output = predict_dataset(

        predictor,

        internal_prompts

    )

    internal_predictions = internal_output[
        "predictions"
    ]

    # Evaluate external benchmark
    print("\nEvaluating external benchmark...")

    external_output = predict_dataset(

        predictor,

        external_prompts

    )

    external_predictions = external_output[
        "predictions"
    ]

    # Verify frozen V39 against saved results
    with np.load(

        RESULTS_DIR / "predictions.npz",

        allow_pickle=False

    ) as reference:

        assert np.array_equal(

            internal_ids,

            reference["internal_ids"]

        )

        assert np.array_equal(

            internal_targets,

            reference["internal_targets"]

        )

        assert np.array_equal(

            internal_prohibited,

            reference["internal_prohibited"]

        )

        assert np.array_equal(

            external_targets,

            reference["external_targets"]

        )

        assert np.array_equal(

            internal_predictions["V39"],

            reference["internal_predictions"]

        ), "V39 internal predictions changed."

        assert np.array_equal(

            external_predictions["V39"],

            reference["external_predictions"]

        ), "V39 external predictions changed."

    print("\nFrozen V39 reproduction passed.")

    report["internal"] = {

        name: calculate_metrics(

            internal_targets,

            prediction,

            internal_prohibited

        )

        for name, prediction in
        internal_predictions.items()

    }

    report["external"] = {

        name: calculate_metrics(

            external_targets,

            prediction,

            external_prohibited

        )

        for name, prediction in
        external_predictions.items()

    }

    # Combined benchmark
    combined_targets = np.concatenate(

        [internal_targets, external_targets],

        axis=0

    )

    combined_prohibited = np.concatenate(

        [internal_prohibited, external_prohibited],

        axis=0

    )

    combined_predictions = {}

    report["combined"] = {}

    for name in MODEL_NAMES:

        prediction = np.concatenate(

            [

                internal_predictions[name],

                external_predictions[name]

            ],

            axis=0

        )

        combined_predictions[name] = prediction

        report["combined"][name] = calculate_metrics(

            combined_targets,

            prediction,

            combined_prohibited

        )

    # Paired comparison
    report["paired_comparison"] = {

        "internal": compare_predictions(

            internal_targets,

            internal_predictions["V39"],

            internal_predictions["V40_fusion"]

        ),

        "external": compare_predictions(

            external_targets,

            external_predictions["V39"],

            external_predictions["V40_fusion"]

        ),

        "combined": compare_predictions(

            combined_targets,

            combined_predictions["V39"],

            combined_predictions["V40_fusion"]

        )

    }

    report["selected_candidate"] = predictor.selected

    report["fusion_weights"] = predictor.weights.tolist()

    report["additional_training_records"] = 0

    report["v39_reproduction_verified"] = True

    report["selection_reproduction_verified"] = True

    for name in [

        "selection",

        "internal",

        "external",

        "combined"

    ]:

        print_results(name, report[name])

    print("\nPAIRED COMPARISON")

    print(json.dumps(

        report["paired_comparison"],

        indent=4

    ))

    # Save benchmark report
    report_path = (

        RESULTS_DIR

        / "v40_benchmark_results.json"

    )

    with open(

        report_path,

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            report,

            file,

            indent=4

        )

    # Save error reports
    internal_errors = collect_errors(

        internal_prompts,

        internal_targets,

        internal_prohibited,

        internal_predictions

    )

    external_errors = collect_errors(

        external_prompts,

        external_targets,

        external_prohibited,

        external_predictions

    )

    for name, errors in [

        ("internal", internal_errors),

        ("external", external_errors)

    ]:

        with open(

            RESULTS_DIR / f"v40_{name}_errors.json",

            "w",

            encoding="utf-8"

        ) as file:

            json.dump(

                errors,

                file,

                indent=4,

                ensure_ascii=False

            )

    # Preserve continuous probabilities
    np.savez_compressed(

        RESULTS_DIR / "v40_predictions.npz",

        internal_ids=internal_ids,

        internal_targets=internal_targets,

        internal_prohibited=internal_prohibited,

        internal_v39=internal_predictions["V39"],

        internal_specialist=internal_predictions["Three_state"],

        internal_v40=internal_predictions["V40_fusion"],

        internal_state_probabilities=internal_output[
            "state_probabilities"
        ],

        internal_final_probabilities=internal_output[
            "final_probabilities"
        ],

        external_targets=external_targets,

        external_v39=external_predictions["V39"],

        external_specialist=external_predictions["Three_state"],

        external_v40=external_predictions["V40_fusion"],

        external_state_probabilities=external_output[
            "state_probabilities"
        ],

        external_final_probabilities=external_output[
            "final_probabilities"
        ]

    )

    create_graphs(report)

    print("\n" + "=" * 70)

    print("V40 BENCHMARK EVALUATION COMPLETED")

    print("=" * 70)

    print("Selected model:", predictor.selected)

    print("Report:", report_path)

    print("Graphs:", GRAPHS_DIR)

    print("No model weights modified.")

    print("No test-based model selection performed.")


if __name__ == "__main__":

    evaluate()

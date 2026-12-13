import json
import numpy as np
import matplotlib.pyplot as plt

from intelligence_layer.config import (
    LABELS,
    MODEL_DIR,
    RESULTS_DIR,
    GRAPHS_DIR
)

from persistence_layer.dataset_repository import (
    load_dataset,
    load_external_dataset
)

from intelligence_layer.predict_v41 import (
    IntentPredictorV41
)

from benchmarking.evaluate_three_state import (
    load_partitions,
    calculate_metrics,
    compare_predictions,
    print_results
)


MODEL_NAMES = [

    "V39",

    "Three_state",

    "V40",

    "V41"

]


def predict_dataset(predictor, prompts):

    predictions = {

        name: []

        for name in MODEL_NAMES

    }

    state_probabilities = []

    v41_probabilities = []

    batch_size = 4

    for start in range(
        0,
        len(prompts),
        batch_size
    ):

        batch = prompts[
            start:start + batch_size
        ]

        output = predictor.predict_batch(
            batch
        )

        predictions["V39"].append(

            output["v39_predictions"]

        )

        predictions["Three_state"].append(

            output["specialist_predictions"]

        )

        predictions["V40"].append(

            output["v40_predictions"]

        )

        predictions["V41"].append(

            output["v41_predictions"]

        )

        state_probabilities.append(

            output["state_probabilities"]

        )

        v41_probabilities.append(

            output["v41_probabilities"]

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
                values,
                axis=0
            )

            for name, values in predictions.items()

        },

        "state_probabilities": np.concatenate(

            state_probabilities,
            axis=0

        ),

        "v41_probabilities": np.concatenate(

            v41_probabilities,
            axis=0

        )

    }


def evaluate_models(
    targets,
    prohibited,
    predictions
):

    return {

        name: calculate_metrics(

            targets,

            predictions[name],

            prohibited

        )

        for name in MODEL_NAMES

    }


def collect_errors(
    prompts,
    targets,
    prohibited,
    predictions
):

    errors = []

    for index, prompt in enumerate(prompts):

        expected = targets[index]

        if np.any(expected == -1):

            continue

        if np.array_equal(

            expected,

            predictions["V41"][index]

        ):

            continue

        errors.append({

            "prompt": prompt,

            "expected":
                expected.tolist(),

            "prohibited":
                prohibited[index].tolist(),

            "V39":
                predictions["V39"][index].tolist(),

            "Three_state":
                predictions["Three_state"][index].tolist(),

            "V40":
                predictions["V40"][index].tolist(),

            "V41":
                predictions["V41"][index].tolist()

        })

    return errors


def save_json(path, data):

    with open(

        path,

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            data,

            file,

            indent=4,

            ensure_ascii=False

        )


def verify_selection(
    predictor,
    selection_predictions
):

    reference_path = (

        MODEL_DIR

        / "prohibition_aware_fusion"

        / "selection_predictions.npz"

    )

    with np.load(

        reference_path,

        allow_pickle=False

    ) as reference:

        assert np.array_equal(

            selection_predictions["V39"],

            reference["V39"]

        ), "V39 selection mismatch."

        assert np.array_equal(

            selection_predictions["Three_state"],

            reference["Three_state"]

        ), "Specialist selection mismatch."

        assert np.array_equal(

            selection_predictions["V40"],

            reference["V40"]

        ), "V40 selection mismatch."

        assert np.array_equal(

            selection_predictions["V41"],

            reference[predictor.selected]

        ), "V41 selection mismatch."

    print("\nAll selection predictions reproduced.")


def verify_benchmarks(

    internal_ids,

    internal_targets,

    internal_prohibited,

    external_targets,

    internal_predictions,

    external_predictions

):

    reference_path = (

        RESULTS_DIR

        / "v40_predictions.npz"

    )

    with np.load(

        reference_path,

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

        reference_names = {

            "V39": "v39",

            "Three_state": "specialist",

            "V40": "v40"

        }

        for model, key in reference_names.items():

            assert np.array_equal(

                internal_predictions[model],

                reference[f"internal_{key}"]

            ), f"{model} internal mismatch."

            assert np.array_equal(

                external_predictions[model],

                reference[f"external_{key}"]

            ), f"{model} external mismatch."

    print(
        "\nV39, specialist and V40 benchmark reproduction passed."
    )


def create_graphs(report):

    datasets = [

        "selection",

        "internal",

        "external",

        "combined"

    ]

    x = np.arange(len(datasets))

    width = 0.20

    plt.figure(figsize=(12, 6))

    for index, name in enumerate(MODEL_NAMES):

        values = [

            report[dataset][name][
                "exact_match_accuracy"
            ] * 100

            for dataset in datasets

        ]

        bars = plt.bar(

            x + (index - 1.5) * width,

            values,

            width,

            label=name

        )

        plt.bar_label(

            bars,

            fmt="%.1f",

            fontsize=8

        )

    plt.xticks(

        x,

        [name.title() for name in datasets]

    )

    plt.ylabel("Exact Match Accuracy (%)")

    plt.ylim(0, 105)

    plt.title("V39, V40 and V41 Accuracy Comparison")

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        GRAPHS_DIR / "v41_accuracy_comparison.png",

        dpi=150

    )

    plt.close()

    # Prohibition compliance comparison
    datasets = [

        "selection",

        "internal"

    ]

    x = np.arange(len(datasets))

    plt.figure(figsize=(10, 6))

    for index, name in enumerate(MODEL_NAMES):

        values = [

            report[dataset][name][
                "prohibition_compliance"
            ] * 100

            for dataset in datasets

        ]

        bars = plt.bar(

            x + (index - 1.5) * width,

            values,

            width,

            label=name

        )

        plt.bar_label(

            bars,

            fmt="%.1f",

            fontsize=8

        )

    plt.xticks(

        x,

        [name.title() for name in datasets]

    )

    plt.ylabel("Prohibition Compliance (%)")

    plt.ylim(0, 110)

    plt.title("V41 Prohibition Compliance Comparison")

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        GRAPHS_DIR / "v41_prohibition_comparison.png",

        dpi=150

    )

    plt.close()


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

    train_ids = np.asarray(

        partitions["full_train"],

        dtype=int

    )

    calibration_ids = np.asarray(

        partitions["calibration"],

        dtype=int

    )

    selection_ids = np.asarray(

        partitions["selection"],

        dtype=int

    )

    internal_ids = np.asarray(

        partitions["test"],

        dtype=int

    )

    groups = [

        train_ids,

        calibration_ids,

        selection_ids,

        internal_ids

    ]

    for ids in groups:

        assert len(np.unique(ids)) == len(ids)

        assert np.all(ids >= 0)

        assert np.all(ids < len(prompts))

    for i in range(len(groups)):

        for j in range(i + 1, len(groups)):

            assert not np.intersect1d(

                groups[i],

                groups[j]

            ).size

    assert len(train_ids) == 2374

    assert len(calibration_ids) == 290

    assert len(selection_ids) == 296

    assert len(internal_ids) == 639

    assert len(external_prompts) == 200

    print("Partition integrity passed.")

    predictor = IntentPredictorV41()

    assert np.array_equal(

        predictor.fusion["selection_ids"],

        selection_ids

    )

    assert np.array_equal(

        predictor.fusion["calibration_ids"],

        calibration_ids

    )

    report = {}

    # ----------------------------------------
    # Selection reproduction
    # ----------------------------------------

    selection_prompts = [

        prompts[int(index)]

        for index in selection_ids

    ]

    print("\nEvaluating selection partition...")

    selection_output = predict_dataset(

        predictor,

        selection_prompts

    )

    selection_predictions = selection_output[
        "predictions"
    ]

    verify_selection(

        predictor,

        selection_predictions

    )

    report["selection"] = evaluate_models(

        targets[selection_ids],

        prohibited[selection_ids],

        selection_predictions

    )

    # ----------------------------------------
    # Internal benchmark
    # ----------------------------------------

    internal_prompts = [

        prompts[int(index)]

        for index in internal_ids

    ]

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

    report["internal"] = evaluate_models(

        internal_targets,

        internal_prohibited,

        internal_predictions

    )

    # ----------------------------------------
    # External benchmark
    # ----------------------------------------

    print("\nEvaluating external benchmark...")

    external_output = predict_dataset(

        predictor,

        external_prompts

    )

    external_predictions = external_output[
        "predictions"
    ]

    report["external"] = evaluate_models(

        external_targets,

        external_prohibited,

        external_predictions

    )

    # Verify old model predictions
    verify_benchmarks(

        internal_ids,

        internal_targets,

        internal_prohibited,

        external_targets,

        internal_predictions,

        external_predictions

    )

    # ----------------------------------------
    # Combined benchmark
    # ----------------------------------------

    combined_targets = np.concatenate(

        [
            internal_targets,
            external_targets
        ],

        axis=0

    )

    combined_prohibited = np.concatenate(

        [
            internal_prohibited,
            external_prohibited
        ],

        axis=0

    )

    combined_predictions = {

        name: np.concatenate(

            [

                internal_predictions[name],

                external_predictions[name]

            ],

            axis=0

        )

        for name in MODEL_NAMES

    }

    report["combined"] = evaluate_models(

        combined_targets,

        combined_prohibited,

        combined_predictions

    )

    # ----------------------------------------
    # Paired comparison
    # ----------------------------------------

    report["paired_comparison"] = {}

    evaluation_sets = {

        "internal": (

            internal_targets,

            internal_predictions

        ),

        "external": (

            external_targets,

            external_predictions

        ),

        "combined": (

            combined_targets,

            combined_predictions

        )

    }

    for dataset_name, values in (
        evaluation_sets.items()
    ):

        actual, predictions = values

        report["paired_comparison"][
            dataset_name
        ] = {

            "V39_to_V41": compare_predictions(

                actual,

                predictions["V39"],

                predictions["V41"]

            ),

            "V40_to_V41": compare_predictions(

                actual,

                predictions["V40"],

                predictions["V41"]

            )

        }

    report["selected_candidate"] = (
        predictor.selected
    )

    report["fusion_weights"] = (
        predictor.weights.tolist()
    )

    report["additional_training_records"] = 0

    report["selection_reproduction_verified"] = True

    report["baseline_reproduction_verified"] = True

    # Print complete benchmark results
    for name in [

        "selection",

        "internal",

        "external",

        "combined"

    ]:

        print_results(

            name,

            report[name]

        )

    print("\nPAIRED COMPARISON")

    print(

        json.dumps(

            report["paired_comparison"],

            indent=4

        )

    )

    # Save benchmark results
    report_path = (

        RESULTS_DIR

        / "v41_benchmark_results.json"

    )

    save_json(

        report_path,

        report

    )

    # Save error reports
    save_json(

        RESULTS_DIR / "v41_internal_errors.json",

        collect_errors(

            internal_prompts,

            internal_targets,

            internal_prohibited,

            internal_predictions

        )

    )

    save_json(

        RESULTS_DIR / "v41_external_errors.json",

        collect_errors(

            external_prompts,

            external_targets,

            external_prohibited,

            external_predictions

        )

    )

    # Save predictions and continuous evidence
    arrays = {

        "internal_ids": internal_ids,

        "internal_targets": internal_targets,

        "internal_prohibited": internal_prohibited,

        "external_targets": external_targets,

        "external_prohibited": external_prohibited,

        "internal_state_probabilities":
            internal_output["state_probabilities"],

        "external_state_probabilities":
            external_output["state_probabilities"],

        "internal_v41_probabilities":
            internal_output["v41_probabilities"],

        "external_v41_probabilities":
            external_output["v41_probabilities"]

    }

    for name in MODEL_NAMES:

        arrays[f"internal_{name}"] = (
            internal_predictions[name]
        )

        arrays[f"external_{name}"] = (
            external_predictions[name]
        )

    np.savez_compressed(

        RESULTS_DIR / "v41_predictions.npz",

        **arrays

    )

    create_graphs(report)

    print("\n" + "=" * 70)

    print("V41 BENCHMARK EVALUATION COMPLETED")

    print("=" * 70)

    print("Selected model:", predictor.selected)

    print("Report:", report_path)

    print("Graphs:", GRAPHS_DIR)

    print("No training performed.")

    print("No model weights modified.")

    print("No test-based weight optimization performed.")


if __name__ == "__main__":

    evaluate()

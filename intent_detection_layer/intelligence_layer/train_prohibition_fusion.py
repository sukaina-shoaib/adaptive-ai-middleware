import json
import joblib
import numpy as np

from .config import (
    LABELS,
    MODEL_DIR,
    RESULTS_DIR,
    PROCESSED_DATA_DIR
)

from persistence_layer.dataset_repository import load_dataset

from .three_state_fusion import (
    fusion_probabilities
)

from .prohibition_aware_fusion import (
    train_prohibition_fusion,
    predict_probabilities,
    decode_predictions
)

from .train_fusion import (
    calculate_metrics,
    print_result
)

V40_DIR = (

    MODEL_DIR
    / "three_state_fusion"

)

EVIDENCE_PATH = (

    V40_DIR
    / "development_evidence.npz"

)

V40_MODEL_PATH = (

    V40_DIR
    / "model.joblib"

)

OUTPUT_DIR = (

    MODEL_DIR
    / "prohibition_aware_fusion"

)

OUTPUT_PATH = (

    OUTPUT_DIR
    / "model.joblib"

)

# Experimental hyperparameters
PROHIBITION_STRENGTHS = [

    0.25,

    0.5,

    1.0,

    2.0,

    4.0

]

REGULARIZATION_VALUES = [

    0.01,

    0.1,

    1.0

]

from persistence_layer.dataset_repository import load_partitions

def train():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Loading existing dataset...")

    prompts, targets, prohibited = (
        load_dataset()
    )

    targets = np.asarray(targets)

    prohibited = np.asarray(prohibited)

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

    test_ids = np.asarray(

        partitions["test"],

        dtype=int

    )

    # Verify partition sizes
    assert len(train_ids) == 2374

    assert len(calibration_ids) == 290

    assert len(selection_ids) == 296

    assert len(test_ids) == 639

    all_partitions = [

        train_ids,

        calibration_ids,

        selection_ids,

        test_ids

    ]

    for ids in all_partitions:

        assert len(np.unique(ids)) == len(ids)

        assert np.all(ids >= 0)

        assert np.all(ids < len(prompts))

    for i in range(len(all_partitions)):

        for j in range(
            i + 1,
            len(all_partitions)
        ):

            assert not np.intersect1d(

                all_partitions[i],

                all_partitions[j]

            ).size

    print("Partition integrity passed.")

    print("\nLoading saved V40 evidence...")

    with np.load(

        EVIDENCE_PATH,

        allow_pickle=False

    ) as evidence:

        assert np.array_equal(

            evidence["calibration_ids"],

            calibration_ids

        )

        assert np.array_equal(

            evidence["selection_ids"],

            selection_ids

        )

        assert np.array_equal(

            evidence["selection_targets"],

            targets[selection_ids]

        )

        assert np.array_equal(

            evidence["selection_prohibited"],

            prohibited[selection_ids]

        )

        base_calibration = evidence[
            "base_calibration"
        ]

        state_calibration = evidence[
            "state_calibration"
        ]

        base_selection = evidence[
            "base_selection"
        ]

        state_selection = evidence[
            "state_selection"
        ]

    assert base_calibration.shape == (290, 32)

    assert state_calibration.shape == (290, 5, 3)

    assert base_selection.shape == (296, 32)

    assert state_selection.shape == (296, 5, 3)

    for values in [

        base_calibration,

        state_calibration,

        base_selection,

        state_selection

    ]:

        assert np.isfinite(values).all()

        assert np.all(values >= 0)

        assert np.allclose(

            values.sum(axis=-1),

            1.0,

            atol=1e-5

        )

    print("Saved evidence verified.")

    calibration_targets = targets[
        calibration_ids
    ]

    calibration_prohibited = prohibited[
        calibration_ids
    ]

    selection_targets = targets[
        selection_ids
    ]

    selection_prohibited = prohibited[
        selection_ids
    ]

    print(

        "\nCalibration prohibition annotations:",

        int(
            (calibration_prohibited == 1).sum()
        )

    )

    print(

        "Selection prohibition annotations:",

        int(
            (selection_prohibited == 1).sum()
        )

    )

    results = {}

    models = {}

    predictions = {}

    # Baseline 1: Frozen V39
    predictions["V39"] = decode_predictions(
        base_selection
    )

    results["V39"] = calculate_metrics(

        selection_targets,

        predictions["V39"],

        selection_prohibited

    )

    # Baseline 2: Standalone specialist
    predictions["Three_state"] = (

        state_selection.argmax(axis=2) == 1

    ).astype(int)

    results["Three_state"] = calculate_metrics(

        selection_targets,

        predictions["Three_state"],

        selection_prohibited

    )

    # Baseline 3: Existing V40 fusion
    v40_artifact = joblib.load(
        V40_MODEL_PATH
    )

    assert np.array_equal(

        v40_artifact["calibration_ids"],

        calibration_ids

    )

    assert np.array_equal(

        v40_artifact["selection_ids"],

        selection_ids

    )

    assert list(v40_artifact["labels"]) == list(LABELS)

    assert v40_artifact["selected"] == "joint_reg_0.01"

    v40_weights = np.asarray(

        v40_artifact["fusion_model"]["weights"]

    )

    v40_probabilities = fusion_probabilities(

        base_selection,

        state_selection,

        v40_weights

    )

    predictions["V40"] = decode_predictions(
        v40_probabilities
    )

    results["V40"] = calculate_metrics(

        selection_targets,

        predictions["V40"],

        selection_prohibited

    )

    # Verify the original saved predictions
    with np.load(

        V40_DIR / "selection_predictions.npz",

        allow_pickle=False

    ) as reference:

        assert np.array_equal(

            predictions["V39"],

            reference["V39"]

        )

        assert np.array_equal(

            predictions["Three_state"],

            reference["V40"]

        )

        assert np.array_equal(

            predictions["V40"],

            reference[v40_artifact["selected"]]

        )

    print("Baseline reproduction passed.")

    # Train prohibition-aware candidates
    for strength in PROHIBITION_STRENGTHS:

        for regularization in REGULARIZATION_VALUES:

            name = (

                f"V41_p{strength}"

                f"_reg{regularization}"

            )

            print("\nTraining:", name)

            model = train_prohibition_fusion(

                base_calibration,

                state_calibration,

                calibration_targets,

                calibration_prohibited,

                prohibition_strength=strength,

                regularization=regularization

            )

            probabilities = predict_probabilities(

                base_selection,

                state_selection,

                model["weights"]

            )

            prediction = decode_predictions(
                probabilities
            )

            metrics = calculate_metrics(

                selection_targets,

                prediction,

                selection_prohibited

            )

            metrics["weights"] = (
                model["weights"].tolist()
            )

            metrics["prohibition_strength"] = (
                strength
            )

            metrics["regularization"] = (
                regularization
            )

            results[name] = metrics

            predictions[name] = prediction

            models[name] = model

            print(

                "Learned weights:",

                model["weights"]

            )

            print(

                "Accuracy:",

                round(

                    metrics[
                        "exact_match_accuracy"
                    ] * 100,

                    2

                ),

                "%"

            )

            print(

                "Prohibition violations:",

                metrics["violated_prompts"]

            )

    # Display complete comparison
    print("\n" + "=" * 85)

    print("PROHIBITION-AWARE FUSION RESULTS")

    print("=" * 85)

    print(

        f"{'Model':<30}"

        f"{'Accuracy':>11}"

        f"{'Macro F1':>11}"

        f"{'Compliance':>14}"

        f"{'Errors':>10}"

    )

    print("-" * 85)

    for name, metrics in results.items():

        print_result(
            name,
            metrics
        )

    # Acceptance criteria established before
    # evaluating test benchmarks
    baseline_accuracy = results["V40"][
        "exact_match_accuracy"
    ]

    baseline_violations = results["V40"][
        "violated_prompts"
    ]

    baseline_empty = results["V40"][
        "empty_predictions"
    ]

    eligible = []

    for name in models:

        metrics = results[name]

        preserves_accuracy = (

            metrics["exact_match_accuracy"]

            >= baseline_accuracy

        )

        improves_prohibition = (

            metrics["violated_prompts"]

            < baseline_violations

        )

        preserves_empty_rate = (

            metrics["empty_predictions"]

            <= baseline_empty

        )

        if (

            preserves_accuracy

            and improves_prohibition

            and preserves_empty_rate

        ):

            eligible.append(name)

    # Select only using development results
    def selection_key(name):

        metrics = results[name]

        return (

            -metrics["violated_prompts"],

            metrics["exact_match_accuracy"],

            metrics["macro_f1"],

            -np.linalg.norm(
                models[name]["weights"]
            )

        )

    if eligible:

        selected = max(

            eligible,

            key=selection_key

        )

        selected_model = models[selected]

        improved = True

    else:

        selected = "V40"

        selected_model = {

            "weights": v40_weights

        }

        improved = False

    print("\nEligible V41 candidates:", len(eligible))

    print("Selected:", selected)

    if improved:

        print("V41 passed development acceptance.")

    else:

        print(
            "No V41 candidate met all requirements."
        )

        print(
            "Retaining original V40."
        )

    # Save selected candidate
    artifact = {

        "version": "V41_prohibition_aware",

        "labels": LABELS,

        "selected": selected,

        "fusion_model": selected_model,

        "development_improvement": improved,

        "calibration_ids": calibration_ids,

        "selection_ids": selection_ids,

        "selection_results": results

    }

    joblib.dump(

        artifact,

        OUTPUT_PATH,

        compress=3

    )

    np.savez_compressed(

        OUTPUT_DIR / "selection_predictions.npz",

        **predictions

    )

    report = {

        "selected": selected,

        "development_improvement": improved,

        "eligible_candidates": eligible,

        "additional_training_records": 0,

        "calibration_records": len(
            calibration_ids
        ),

        "calibration_prohibition_annotations":

            int(
                (calibration_prohibited == 1).sum()
            ),

        "selection_records": len(
            selection_ids
        ),

        "acceptance_criteria": {

            "preserve_v40_accuracy": True,

            "reduce_v40_prohibition_violations": True,

            "no_increase_in_empty_predictions": True

        },

        "candidate_results": results

    }

    report_path = (

        RESULTS_DIR

        / "v41_fusion_results.json"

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

    print("\n" + "=" * 70)

    print("V41 FUSION EXPERIMENT COMPLETED")

    print("=" * 70)

    print("Selected:", selected)

    print("Model:", OUTPUT_PATH)

    print("Report:", report_path)

    print("V39 unchanged.")

    print("V40 unchanged.")

    print("No encoder retraining.")

    print("No additional training data.")

    print("No test benchmark used for selection.")

if __name__ == "__main__":

    train()

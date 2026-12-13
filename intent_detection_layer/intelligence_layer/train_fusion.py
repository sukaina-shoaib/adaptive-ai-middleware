import json
import joblib
import numpy as np

from sklearn.metrics import f1_score

from .config import (
    LABELS,
    MODEL_DIR,
    PROCESSED_DATA_DIR,
    RESULTS_DIR
)

from persistence_layer.dataset_repository import load_dataset

from .predict import IntentPredictor

from .ensemble import final_prediction_probabilities

from .semantic_encoder import SemanticEncoder

from .three_state import predict_three_state

from .three_state_fusion import (
    train_fusion_weights,
    fusion_probabilities,
    decode_fusion
)

SPECIALIST_PATH = (

    MODEL_DIR

    / "three_state"

    / "model.joblib"

)

SPECIALIST_SCORES = (

    MODEL_DIR

    / "three_state"

    / "development_scores.npz"

)

OUTPUT_DIR = (

    MODEL_DIR

    / "three_state_fusion"

)

OUTPUT_PATH = (

    OUTPUT_DIR

    / "model.joblib"

)

REGULARIZATION_VALUES = [
    0.01,
    0.1,
    1.0
]

FUSION_MODES = [
    "requested",
    "prohibition",
    "joint"
]

# Load original development partitions
from persistence_layer.dataset_repository import load_partitions

# Select records using dataset indices
def select_rows(values, ids):

    return [

        values[int(index)]

        for index in ids

    ]

# Generate original V39 combination probabilities
def get_v39_probabilities(
    predictor,
    prompts
):

    outputs = []

    batch_size = 16

    for start in range(

        0,

        len(prompts),

        batch_size

    ):

        batch = prompts[

            start:start + batch_size

        ]

        representations = (

            predictor.encoder.encode_many(
                batch
            )

        )

        probabilities = (

            final_prediction_probabilities(

                batch,

                representations,

                predictor.bundle

            )

        )

        outputs.append(probabilities)

        print(

            "V39 processed:",

            min(
                start + batch_size,
                len(prompts)
            ),

            "/",

            len(prompts)

        )

    result = np.concatenate(

        outputs,

        axis=0

    )

    assert result.shape == (

        len(prompts),

        32

    )

    assert np.isfinite(result).all()

    assert np.allclose(

        result.sum(axis=1),

        1.0,

        atol=1e-5

    )

    return result

# Generate V40 state probabilities
def get_v40_probabilities(
    encoder,
    specialist,
    prompts
):

    outputs = []

    batch_size = 16

    for start in range(

        0,

        len(prompts),

        batch_size

    ):

        batch = prompts[

            start:start + batch_size

        ]

        representations = encoder.encode(
            batch
        )

        probabilities = predict_three_state(

            batch,

            representations,

            specialist

        )

        outputs.append(probabilities)

        print(

            "V40 processed:",

            min(
                start + batch_size,
                len(prompts)
            ),

            "/",

            len(prompts)

        )

    result = np.concatenate(

        outputs,

        axis=0

    )

    assert result.shape == (

        len(prompts),

        5,

        3

    )

    assert np.isfinite(result).all()

    assert np.allclose(

        result.sum(axis=2),

        1.0,

        atol=1e-5

    )

    return result

# Evaluate intent predictions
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

    matches = np.all(

        actual[fully_known]

        ==

        predicted[fully_known],

        axis=1

    )

    macro_f1 = f1_score(

        actual[fully_known],

        predicted[fully_known],

        average="macro",

        zero_division=0

    )

    negative_prompts = np.any(

        prohibited == 1,

        axis=1

    )

    violations = (

        (prohibited == 1)

        &

        (predicted == 1)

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

    return {

        "records": int(
            fully_known.sum()
        ),

        "correct": int(
            matches.sum()
        ),

        "exact_match_accuracy": float(
            matches.mean()
        ),

        "macro_f1": float(macro_f1),

        "negative_prompts": negative_count,

        "violated_prompts": violation_count,

        "prohibition_compliance": compliance,

        "empty_predictions": int(

            (predicted.sum(axis=1) == 0).sum()

        )

    }

# Print comparison results
def print_result(name, metrics):

    accuracy = (

        metrics["exact_match_accuracy"]

        * 100

    )

    compliance = metrics[
        "prohibition_compliance"
    ]

    compliance_text = (

        f"{compliance * 100:.2f}%"

        if compliance is not None

        else "N/A"

    )

    print(

        f"{name:<30}"

        f"{accuracy:>10.2f}%"

        f"{metrics['macro_f1'] * 100:>10.2f}%"

        f"{compliance_text:>14}"

        f"{metrics['violated_prompts']:>10}"

    )

# Main fusion training process
def train():

    OUTPUT_DIR.mkdir(

        parents=True,

        exist_ok=True

    )

    RESULTS_DIR.mkdir(

        parents=True,

        exist_ok=True

    )

    print("Loading original dataset...")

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

    # Verify partition integrity
    assert len(train_ids) == 2374

    assert len(calibration_ids) == 290

    assert len(selection_ids) == 296

    assert len(test_ids) == 639

    all_groups = [

        train_ids,

        calibration_ids,

        selection_ids,

        test_ids

    ]

    for ids in all_groups:

        assert len(np.unique(ids)) == len(ids)

        assert np.all(ids >= 0)

        assert np.all(ids < len(prompts))

    for i in range(len(all_groups)):

        for j in range(i + 1, len(all_groups)):

            assert not np.intersect1d(

                all_groups[i],

                all_groups[j]

            ).size

    print("\nPartition integrity passed.")

    print("Calibration:", len(calibration_ids))

    print("Selection:", len(selection_ids))

    print("\nLoading frozen V39...")

    predictor = IntentPredictor()

    print("\nLoading V40 specialist...")

    specialist = joblib.load(
        SPECIALIST_PATH
    )

    assert np.array_equal(

        specialist["training_ids"],

        train_ids

    )

    encoder = SemanticEncoder()

    calibration_prompts = select_rows(

        prompts,

        calibration_ids

    )

    selection_prompts = select_rows(

        prompts,

        selection_ids

    )

    # Obtain frozen V39 probabilities
    print("\nV39 calibration inference")

    base_calibration = get_v39_probabilities(

        predictor,

        calibration_prompts

    )

    print("\nV39 selection inference")

    base_selection = get_v39_probabilities(

        predictor,

        selection_prompts

    )

    # Obtain specialist probabilities
    print("\nV40 calibration inference")

    state_calibration = get_v40_probabilities(

        encoder,

        specialist,

        calibration_prompts

    )

    # Reuse and verify saved selection probabilities
    print("\nLoading saved V40 selection scores")

    with np.load(

        SPECIALIST_SCORES,

        allow_pickle=False

    ) as saved:

        assert np.array_equal(

            saved["selection_ids"],

            selection_ids

        )

        assert np.array_equal(

            saved["selection_targets"],

            targets[selection_ids]

        )

        assert np.array_equal(

            saved["selection_prohibited"],

            prohibited[selection_ids]

        )

        state_selection = saved[
            "selection_probabilities"
        ]

    actual_calibration = targets[
        calibration_ids
    ]

    actual_selection = targets[
        selection_ids
    ]

    prohibited_selection = prohibited[
        selection_ids
    ]

    results = {}

    predictions = {}

    models = {}

    # Original V39 baseline
    predictions["V39"] = decode_fusion(

        base_selection

    )

    results["V39"] = calculate_metrics(

        actual_selection,

        predictions["V39"],

        prohibited_selection

    )

    # Standalone V40 baseline
    predictions["V40"] = (

        state_selection.argmax(axis=2) == 1

    ).astype(int)

    results["V40"] = calculate_metrics(

        actual_selection,

        predictions["V40"],

        prohibited_selection

    )

    # Train regularized fusion candidates
    for mode in FUSION_MODES:

        for regularization in (
            REGULARIZATION_VALUES
        ):

            name = (

                f"{mode}_reg_{regularization}"

            )

            print("\nTraining:", name)

            fusion_model = train_fusion_weights(

                base_calibration,

                state_calibration,

                actual_calibration,

                regularization=regularization,

                mode=mode

            )

            probabilities = fusion_probabilities(

                base_selection,

                state_selection,

                fusion_model["weights"]

            )

            predicted = decode_fusion(

                probabilities

            )

            metrics = calculate_metrics(

                actual_selection,

                predicted,

                prohibited_selection

            )

            metrics["weights"] = (

                fusion_model["weights"].tolist()

            )

            metrics["calibration_loss"] = (

                fusion_model["calibration_loss"]

            )

            results[name] = metrics

            predictions[name] = predicted

            models[name] = fusion_model

            print(

                "Learned weights:",

                fusion_model["weights"]

            )

            print(

                "Selection accuracy:",

                round(

                    metrics[
                        "exact_match_accuracy"
                    ] * 100,

                    2

                ),

                "%"

            )

    # Compare all candidates
    print("\n" + "=" * 85)

    print("DEVELOPMENT SELECTION RESULTS")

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

    # Choose using development selection only.
    # Prefer the frozen baseline in an exact tie.
    def selection_key(name):

        metrics = results[name]

        compliance = metrics[
            "prohibition_compliance"
        ]

        return (

            metrics["exact_match_accuracy"],

            compliance
            if compliance is not None else -1,

            metrics["macro_f1"],

            int(name == "V39")

        )

    selected = max(

        results,

        key=selection_key

    )

    print("\nSelected candidate:", selected)

    print(

        "Selected accuracy:",

        round(

            results[selected][
                "exact_match_accuracy"
            ] * 100,

            2

        ),

        "%"

    )

    # Preserve chosen candidate without touching V39
    artifact = {

        "version": "V40_structured_fusion",

        "labels": LABELS,

        "selected": selected,

        "fusion_model": models.get(
            selected
        ),

        "calibration_ids": calibration_ids,

        "selection_ids": selection_ids,

        "selection_results": results

    }

    joblib.dump(

        artifact,

        OUTPUT_PATH,

        compress=3

    )

    # Save continuous development evidence
    np.savez_compressed(

        OUTPUT_DIR / "development_evidence.npz",

        calibration_ids=calibration_ids,

        selection_ids=selection_ids,

        base_calibration=base_calibration,

        state_calibration=state_calibration,

        base_selection=base_selection,

        state_selection=state_selection,

        selection_targets=actual_selection,

        selection_prohibited=prohibited_selection

    )

    # Save predictions for comparison
    np.savez_compressed(

        OUTPUT_DIR / "selection_predictions.npz",

        **predictions

    )

    report = {

        "selected": selected,

        "calibration_records": len(
            calibration_ids
        ),

        "selection_records": len(
            selection_ids
        ),

        "additional_training_records": 0,

        "candidate_results": results

    }

    report_path = (

        RESULTS_DIR

        / "three_state_fusion_results.json"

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

    print("FUSION TRAINING COMPLETED")

    print("=" * 70)

    print("Selected:", selected)

    print("Model:", OUTPUT_PATH)

    print("Report:", report_path)

    print("V39 model unchanged.")

    print("V40 specialist unchanged.")

    print("No test benchmark used for selection.")

if __name__ == "__main__":

    train()

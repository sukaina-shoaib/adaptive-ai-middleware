from persistence_layer.dataset_repository import read_json
import json
import numpy as np
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from intelligence_layer.config import (
    LABELS,
    RESULTS_DIR,
    GRAPHS_DIR,
    PROCESSED_DATA_DIR
)

from persistence_layer.dataset_repository import load_dataset


# Convert NumPy values into JSON-compatible values
def json_converter(value):

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        return float(value)

    if isinstance(value, np.ndarray):
        return value.tolist()

    raise TypeError(
        f"Unsupported type: {type(value)}"
    )


# Load training partitions
from persistence_layer.dataset_repository import load_partitions


# Count positive, negative and unknown annotations
def annotation_distribution(prohibited, ids):

    values = prohibited[ids]

    distribution = {}

    for index, label in enumerate(LABELS):

        positive = int(
            np.sum(values[:, index] == 1)
        )

        negative = int(
            np.sum(values[:, index] == 0)
        )

        unknown = int(
            np.sum(values[:, index] == -1)
        )

        known = positive + negative

        positive_rate = (
            positive / known
            if known > 0 else 0
        )

        imbalance = (
            negative / positive
            if positive > 0 else None
        )

        distribution[label] = {
            "positive": positive,
            "negative": negative,
            "unknown": unknown,
            "positive_rate": positive_rate,
            "imbalance_ratio": imbalance
        }

    return distribution


# Display annotation distribution
def print_distribution(name, distribution):

    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    for label, values in distribution.items():

        print("\nIntent:", label)

        print(
            "Positive:",
            values["positive"]
        )

        print(
            "Negative:",
            values["negative"]
        )

        print(
            "Unknown:",
            values["unknown"]
        )

        print(
            "Positive rate:",
            round(
                values["positive_rate"] * 100,
                2
            ),
            "%"
        )

        ratio = values["imbalance_ratio"]

        if ratio is not None:

            print(
                "Imbalance:",
                round(ratio, 2),
                ": 1"
            )

        else:

            print("Imbalance: No positive examples")


# Check contradictory annotations
def annotation_conflicts(targets, prohibited, ids):

    conflicts = []

    for record_id in ids:

        for index, label in enumerate(LABELS):

            requested = targets[record_id, index]

            forbidden = prohibited[record_id, index]

            if requested == 1 and forbidden == 1:

                conflicts.append({
                    "record_id": int(record_id),
                    "intent": label
                })

    return conflicts


# Identify candidate contrastive training pairs
def find_contrastive_pairs(
    prompts,
    targets,
    prohibited,
    train_ids
):

    training_prompts = [
        prompts[index]
        for index in train_ids
    ]

    # Character features are used for similarity
    # screening only, not intent detection.
    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        min_df=1,
        sublinear_tf=True,
        dtype=np.float32
    )

    features = vectorizer.fit_transform(
        training_prompts
    )

    results = {}

    thresholds = [0.50, 0.70, 0.85]

    for label_index, label in enumerate(LABELS):

        negative_positions = np.where(
            prohibited[train_ids, label_index] == 1
        )[0]

        positive_positions = np.where(
            (targets[train_ids, label_index] == 1)
            &
            (prohibited[train_ids, label_index] == 0)
        )[0]

        pairs = []

        if len(positive_positions) == 0:

            results[label] = {
                "prohibited_examples": len(
                    negative_positions
                ),
                "requested_examples": 0,
                "coverage": {},
                "pairs": []
            }

            continue

        for position in negative_positions:

            similarity = cosine_similarity(
                features[position],
                features[positive_positions]
            )[0]

            best_index = np.argmax(similarity)

            matched_position = (
                positive_positions[best_index]
            )

            negative_id = train_ids[position]

            positive_id = train_ids[
                matched_position
            ]

            pairs.append({
                "prohibited_id": int(negative_id),

                "requested_id": int(positive_id),

                "similarity": float(
                    similarity[best_index]
                ),

                "prohibited_prompt": prompts[
                    negative_id
                ],

                "requested_prompt": prompts[
                    positive_id
                ],

                "prohibited_target": targets[
                    negative_id
                ].tolist(),

                "requested_target": targets[
                    positive_id
                ].tolist()
            })

        pairs.sort(
            key=lambda row: row["similarity"],
            reverse=True
        )

        coverage = {}

        for threshold in thresholds:

            count = sum(
                row["similarity"] >= threshold
                for row in pairs
            )

            coverage[str(threshold)] = int(count)

        results[label] = {
            "prohibited_examples": len(
                negative_positions
            ),

            "requested_examples": len(
                positive_positions
            ),

            "coverage": coverage,

            "pairs": pairs
        }

    return results


# Inspect frozen V39 prediction errors
def audit_v39_violations(prompts):

    path = RESULTS_DIR / "predictions.npz"

    with np.load(
        path,
        allow_pickle=False
    ) as saved:

        ids = saved["internal_ids"]

        actual = saved["internal_targets"]

        predicted = saved[
            "internal_predictions"
        ]

        prohibited = saved[
            "internal_prohibited"
        ]

    violations = []

    per_label = {}

    for index, label in enumerate(LABELS):

        known_prohibition = (
            prohibited[:, index] == 1
        )

        incorrect_prediction = (
            known_prohibition
            &
            (predicted[:, index] == 1)
        )

        total = int(
            known_prohibition.sum()
        )

        errors = int(
            incorrect_prediction.sum()
        )

        per_label[label] = {
            "known_prohibitions": total,

            "violations": errors,

            "compliance_rate": (
                (total - errors) / total
                if total > 0 else None
            )
        }

        for position in np.where(
            incorrect_prediction
        )[0]:

            record_id = ids[position]

            violations.append({
                "record_id": int(record_id),

                "prompt": prompts[record_id],

                "prohibited_intent": label,

                "expected": actual[
                    position
                ].tolist(),

                "predicted": predicted[
                    position
                ].tolist()
            })

    return {
        "per_label": per_label,
        "violations": violations
    }


# Generate graphs
def create_graphs(distributions):

    names = list(distributions.keys())

    x = np.arange(len(LABELS))

    width = 0.8 / len(names)

    plt.figure(figsize=(11, 6))

    for index, name in enumerate(names):

        values = [
            distributions[name][label]["positive"]
            for label in LABELS
        ]

        plt.bar(
            x + index * width,
            values,
            width,
            label=name
        )

    plt.xticks(
        x + width * (len(names) - 1) / 2,
        LABELS
    )

    plt.ylabel("Positive prohibition annotations")

    plt.title("Prohibition Coverage by Partition")

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        GRAPHS_DIR / "prohibition_coverage.png",
        dpi=150
    )

    plt.close()

    training = distributions["Training"]

    rates = [
        training[label]["positive_rate"] * 100
        for label in LABELS
    ]

    plt.figure(figsize=(9, 5))

    plt.bar(LABELS, rates)

    plt.ylabel("Positive annotation rate (%)")

    plt.title("Training Prohibition Imbalance")

    plt.tight_layout()

    plt.savefig(
        GRAPHS_DIR / "prohibition_imbalance.png",
        dpi=150
    )

    plt.close()


# Find a partition inside the saved JSON
def find_partition(data, possible_names):

    if not isinstance(data, dict):
        return None

    for name in possible_names:

        if name in data:

            value = data[name]

            if isinstance(value, list):

                if all(
                    isinstance(item, int)
                    for item in value
                ):

                    return np.array(
                        value,
                        dtype=int
                    )

            elif isinstance(value, dict):

                result = find_partition(
                    value,
                    ["ids", "indices", "train_ids"]
                )

                if result is not None:
                    return result

    for value in data.values():

        if isinstance(value, dict):

            result = find_partition(
                value,
                possible_names
            )

            if result is not None:
                return result

    return None


# Main audit
def run_audit():

    print("Loading validated dataset...")

    prompts, targets, prohibited = load_dataset()

    targets = np.asarray(targets)

    prohibited = np.asarray(prohibited)

    partitions = load_partitions()

    print(
        "Available partition keys:",
        list(partitions.keys())
    )

    train_ids = find_partition(
        partitions,
        [
            "ALL_ELIGIBLE",
            "all_eligible",
            "full_train_ids",
            "full_train",
            "full_ids",
            "full"
        ]
    )

    calibration_ids = find_partition(
        partitions,
        [
            "calibration_ids",
            "calibration",
            "cal_ids"
        ]
    )

    selection_ids = find_partition(
        partitions,
        [
            "selection_ids",
            "selection",
            "sel_ids"
        ]
    )

    if train_ids is None:

        raise ValueError(
            "Full training partition not found."
        )

    if calibration_ids is None:

        raise ValueError(
            "Calibration partition not found."
        )

    if selection_ids is None:

        raise ValueError(
            "Selection partition not found."
        )

    # Ensure that the intended partitions are used
    assert len(train_ids) == 2374

    assert len(calibration_ids) == 290

    assert len(selection_ids) == 296

    partition_groups = [
        train_ids,
        calibration_ids,
        selection_ids
    ]

    for ids in partition_groups:

        assert len(np.unique(ids)) == len(ids)

        assert np.all(ids >= 0)

        assert np.all(ids < len(prompts))

    assert len(
        np.intersect1d(train_ids, calibration_ids)
    ) == 0

    assert len(
        np.intersect1d(train_ids, selection_ids)
    ) == 0

    assert len(
        np.intersect1d(
            calibration_ids,
            selection_ids
        )
    ) == 0

    print("\nPartition sizes verified")

    print("Training:", len(train_ids))

    print("Calibration:", len(calibration_ids))

    print("Selection:", len(selection_ids))

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    GRAPHS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    distributions = {
        "Training": annotation_distribution(
            prohibited,
            train_ids
        ),

        "Calibration": annotation_distribution(
            prohibited,
            calibration_ids
        ),

        "Selection": annotation_distribution(
            prohibited,
            selection_ids
        )
    }

    for name, distribution in (
        distributions.items()
    ):

        print_distribution(
            name,
            distribution
        )

    conflicts = annotation_conflicts(
        targets,
        prohibited,
        train_ids
    )

    print(
        "\nConflicting training annotations:",
        len(conflicts)
    )

    print("\nSearching contrastive candidates...")

    contrastive = find_contrastive_pairs(
        prompts,
        targets,
        prohibited,
        train_ids
    )

    for label, result in contrastive.items():

        print("\nIntent:", label)

        print(
            "Prohibited examples:",
            result["prohibited_examples"]
        )

        print(
            "Requested examples:",
            result["requested_examples"]
        )

        print(
            "Similarity coverage:",
            result["coverage"]
        )

        print("Top candidate pairs:")

        for pair in result["pairs"][:3]:

            print(
                "\nSimilarity:",
                round(pair["similarity"], 4)
            )

            print(
                "Prohibited:",
                pair["prohibited_prompt"]
            )

            print(
                "Requested:",
                pair["requested_prompt"]
            )

    violations = audit_v39_violations(prompts)

    print("\nV39 PROHIBITION VIOLATIONS")

    for row in violations["violations"]:

        print("\nPrompt:", row["prompt"])

        print(
            "Prohibited intent:",
            row["prohibited_intent"]
        )

        print("Expected:", row["expected"])

        print("Predicted:", row["predicted"])

    report = {
        "partition_sizes": {
            "training": len(train_ids),
            "calibration": len(calibration_ids),
            "selection": len(selection_ids)
        },

        "annotation_distribution": distributions,

        "annotation_conflicts": conflicts,

        "contrastive_candidates": contrastive,

        "v39_violations": violations
    }

    output_path = (
        RESULTS_DIR
        / "negation_audit.json"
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
            ensure_ascii=False,
            default=json_converter
        )

    create_graphs(distributions)

    print("\n" + "=" * 65)
    print("NEGATION AUDIT COMPLETED")
    print("=" * 65)

    print("Report:", output_path)

    print("Graphs:", GRAPHS_DIR)

    print("No model weights modified.")


if __name__ == "__main__":

    run_audit()

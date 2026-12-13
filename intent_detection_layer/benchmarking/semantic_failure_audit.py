from persistence_layer.dataset_repository import read_json
import json
import gc
import joblib
import numpy as np
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from intelligence_layer.config import (
    LABELS,
    MODEL_DIR,
    RESULTS_DIR,
    GRAPHS_DIR,
    PROCESSED_DATA_DIR,
    TOKENIZER_PATH
)

from persistence_layer.dataset_repository import load_dataset

from intelligence_layer.semantic_encoder import (
    SemanticEncoder
)

from intelligence_layer.three_state import (
    predict_three_state,
    extract_three_state_features,
    decision_scores
)

from tokenizers import Tokenizer

from tests.test_three_state import TEST_CASES


# Existing diagnostic prompt pairs.
# No additional training examples are created.

PAIR_INDICES = [

    (0, 1, "Code"),

    (5, 6, "Diagram"),

    (7, 8, "Image"),

    (9, 10, "Chart")

]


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


def cosine_similarity(a, b):

    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)

    denominator = (
        np.linalg.norm(a)
        * np.linalg.norm(b)
    )

    if denominator == 0:
        return 0.0

    return float(
        np.dot(a, b) / denominator
    )


def get_names(vector):

    return [

        label

        for label, value in zip(
            LABELS,
            vector
        )

        if value == 1

    ]


# --------------------------------------------
# LEVEL 1: TOKENIZATION AUDIT
# --------------------------------------------

def audit_tokenization(prompts):

    print("\n" + "=" * 70)
    print("LEVEL 1: TOKENIZATION AUDIT")
    print("=" * 70)

    tokenizer = Tokenizer.from_file(
        str(TOKENIZER_PATH)
    )

    tokenizer.no_padding()
    tokenizer.no_truncation()

    results = []

    for index, prompt in enumerate(prompts):

        encoded = tokenizer.encode(
            prompt,
            add_special_tokens=False
        )

        result = {

            "prompt": prompt,

            "token_count": len(encoded.ids),

            "tokens": encoded.tokens,

            "token_ids": encoded.ids,

            "offsets": [
                list(offset)
                for offset in encoded.offsets
            ]

        }

        results.append(result)

        print("\nPrompt:", index + 1)
        print(prompt)
        print("Tokens:", encoded.tokens)
        print("Token count:", len(encoded.ids))

    return results


# --------------------------------------------
# LEVEL 2: SEMANTIC REPRESENTATION AUDIT
# --------------------------------------------

def audit_representations(
    prompts,
    representations,
    state_probabilities
):

    print("\n" + "=" * 70)
    print("LEVEL 2: SEMANTIC REPRESENTATION AUDIT")
    print("=" * 70)

    results = []

    for negative_id, positive_id, label in PAIR_INDICES:

        negative_rep = representations[
            negative_id
        ]

        positive_rep = representations[
            positive_id
        ]

        label_index = LABELS.index(label)

        negative_pool = np.asarray(
            negative_rep["pool"],
            dtype=np.float32
        )

        positive_pool = np.asarray(
            positive_rep["pool"],
            dtype=np.float32
        )

        similarity = cosine_similarity(

            negative_pool,

            positive_pool

        )

        distance = float(

            np.linalg.norm(
                negative_pool - positive_pool
            )

        )

        negative_probabilities = (
            state_probabilities[
                negative_id,
                label_index
            ]
        )

        positive_probabilities = (
            state_probabilities[
                positive_id,
                label_index
            ]
        )

        result = {

            "intent": label,

            "negative_prompt":
                prompts[negative_id],

            "positive_prompt":
                prompts[positive_id],

            "pooled_cosine_similarity":
                similarity,

            "pooled_euclidean_distance":
                distance,

            "negative_requested_probability":
                float(negative_probabilities[1]),

            "negative_prohibited_probability":
                float(negative_probabilities[2]),

            "positive_requested_probability":
                float(positive_probabilities[1]),

            "positive_prohibited_probability":
                float(positive_probabilities[2]),

            "prohibition_probability_change":

                float(

                    negative_probabilities[2]

                    - positive_probabilities[2]

                )

        }

        results.append(result)

        print("\nIntent:", label)

        print(
            "Negative:",
            prompts[negative_id]
        )

        print(
            "Positive:",
            prompts[positive_id]
        )

        print(
            "Semantic cosine:",
            round(similarity, 6)
        )

        print(
            "Semantic distance:",
            round(distance, 6)
        )

        print(

            "Negative prohibition probability:",

            round(

                negative_probabilities[2] * 100,

                2

            ),

            "%"

        )

        print(

            "Positive prohibition probability:",

            round(

                positive_probabilities[2] * 100,

                2

            ),

            "%"

        )

    return results


# --------------------------------------------
# LEVEL 3: RAW CLASSIFIER MARGIN AUDIT
# --------------------------------------------

def audit_classifier(
    prompts,
    representations,
    specialist,
    probabilities
):

    print("\n" + "=" * 70)
    print("LEVEL 3: CLASSIFIER MARGIN AUDIT")
    print("=" * 70)

    features = extract_three_state_features(

        prompts,

        representations,

        specialist["vectorizer"],

        specialist["label_embeddings"]

    )

    raw_scores = decision_scores(

        specialist["classifier"],

        features,

        len(prompts)

    )

    assert raw_scores.shape == (
        len(prompts),
        len(LABELS),
        3
    )

    states = [
        "Neutral",
        "Requested",
        "Prohibited"
    ]

    results = []

    for index, case in enumerate(TEST_CASES):

        prompt_result = {

            "prompt": case["prompt"],

            "expected":
                case["target"],

            "prohibited":
                case["prohibited"],

            "labels": []

        }

        print("\n" + "-" * 70)
        print(case["prompt"])

        for label_index, label in enumerate(LABELS):

            raw = raw_scores[
                index,
                label_index
            ]

            calibrated = probabilities[
                index,
                label_index
            ]

            raw_prediction = int(
                raw.argmax()
            )

            calibrated_prediction = int(
                calibrated.argmax()
            )

            raw_margin = float(
                raw[2] - raw[1]
            )

            label_result = {

                "label": label,

                "raw_neutral":
                    float(raw[0]),

                "raw_requested":
                    float(raw[1]),

                "raw_prohibited":
                    float(raw[2]),

                "raw_prohibition_requested_margin":
                    raw_margin,

                "raw_prediction":
                    states[raw_prediction],

                "calibrated_prediction":
                    states[calibrated_prediction],

                "calibrated_neutral":
                    float(calibrated[0]),

                "calibrated_requested":
                    float(calibrated[1]),

                "calibrated_prohibited":
                    float(calibrated[2]),

                "calibration_changed_state":

                    raw_prediction
                    != calibrated_prediction

            }

            prompt_result["labels"].append(
                label_result
            )

            print(

                f"{label:<10}"

                f" raw={states[raw_prediction]:<12}"

                f" calibrated={states[calibrated_prediction]:<12}"

                f" P-R margin={raw_margin:>8.4f}"

            )

        results.append(prompt_result)

    del features

    gc.collect()

    return results


# --------------------------------------------
# LEVEL 4: FEATURE CONTRIBUTION AUDIT
# --------------------------------------------

def audit_feature_contributions(

    prompts,

    representations,

    specialist

):

    print("\n" + "=" * 70)
    print("LEVEL 4: FEATURE CONTRIBUTION AUDIT")
    print("=" * 70)

    features = extract_three_state_features(

        prompts,

        representations,

        specialist["vectorizer"],

        specialist["label_embeddings"]

    )

    lexical_size = specialist[
        "vectorizer"
    ].transform(
        [prompts[0]]
    ).shape[1]

    total_features = features.shape[1]

    label_count = len(LABELS)

    # Existing three-state feature layout:
    #
    # shared lexical features
    # contextual semantic features
    # label identity
    # label-specific lexical features

    semantic_size = (

        total_features

        - lexical_size

        - label_count

        - label_count * lexical_size

    )

    expected_semantic_size = (
        5 * 384 + 4
    )

    if semantic_size != expected_semantic_size:

        raise ValueError(

            "Unexpected feature layout. "

            "Verify extract_three_state_features."

        )

    boundaries = {

        "shared_lexical": (

            0,

            lexical_size

        ),

        "contextual_semantic": (

            lexical_size,

            lexical_size + semantic_size

        ),

        "label_identity": (

            lexical_size + semantic_size,

            lexical_size
            + semantic_size
            + label_count

        ),

        "label_specific_lexical": (

            lexical_size
            + semantic_size
            + label_count,

            total_features

        )

    }

    classifier = specialist["classifier"]

    classes = classifier.classes_

    requested_index = int(

        np.where(classes == 1)[0][0]

    )

    prohibited_index = int(

        np.where(classes == 2)[0][0]

    )

    coefficients = (

        classifier.coef_[prohibited_index]

        - classifier.coef_[requested_index]

    )

    intercept_difference = float(

        classifier.intercept_[prohibited_index]

        - classifier.intercept_[requested_index]

    )

    print("Feature count:", total_features)

    print("Shared lexical:", lexical_size)

    print("Contextual semantic:", semantic_size)

    print("Label identity:", label_count)

    print(
        "Label-specific lexical:",
        lexical_size * label_count
    )

    results = []

    for prompt_index, case in enumerate(TEST_CASES):

        for label_index, value in enumerate(
            case["prohibited"]
        ):

            if value != 1:

                continue

            # Feature rows are stored in label-major order.
            row_index = (

                label_index * len(prompts)

                + prompt_index

            )

            row = features.getrow(
                row_index
            )

            contributions = {}

            for name, (start, end) in (
                boundaries.items()
            ):

                contribution = (

                    row[:, start:end]

                    @ coefficients[start:end]

                )

                contributions[name] = float(

                    np.asarray(
                        contribution
                    ).ravel()[0]

                )

            total_margin = (

                sum(contributions.values())

                + intercept_difference

            )

            direct_margin = float(

                np.asarray(

                    row @ coefficients

                ).ravel()[0]

                + intercept_difference

            )

            assert np.isclose(

                total_margin,

                direct_margin,

                atol=1e-5

            )

            result = {

                "prompt": case["prompt"],

                "prohibited_intent":
                    LABELS[label_index],

                "contributions":
                    contributions,

                "intercept":
                    intercept_difference,

                "total_prohibition_requested_margin":
                    total_margin

            }

            results.append(result)

            print("\n", case["prompt"])

            print(
                "Prohibited intent:",
                LABELS[label_index]
            )

            for name, value in (
                contributions.items()
            ):

                print(
                    f"{name:<27}: {value:+.6f}"
                )

            print(

                "Intercept:",

                round(
                    intercept_difference,
                    6
                )

            )

            print(

                "Total P-R margin:",

                round(total_margin, 6)

            )

    del features

    gc.collect()

    return results


# --------------------------------------------
# LEVEL 5: TRAINING COVERAGE AUDIT
# --------------------------------------------

def audit_training_coverage(
    prompts
):

    print("\n" + "=" * 70)
    print("LEVEL 5: TRAINING COVERAGE AUDIT")
    print("=" * 70)

    all_prompts, targets, prohibited = (
        load_dataset()
    )

    targets = np.asarray(targets)

    prohibited = np.asarray(prohibited)

    partition_path = (

        PROCESSED_DATA_DIR

        / "training_partitions.json"

    )

    partitions = read_json(partition_path)

    train_ids = np.asarray(

        partitions["full_train"],

        dtype=int

    )

    train_prompts = [

        all_prompts[int(index)]

        for index in train_ids

    ]

    train_targets = targets[train_ids]

    train_prohibited = prohibited[train_ids]

    # Character similarity is used for
    # retrieving existing training examples.
    #
    # It does not modify predictions.

    vectorizer = TfidfVectorizer(

        analyzer="char",

        ngram_range=(3, 5),

        min_df=2,

        sublinear_tf=True,

        dtype=np.float32

    )

    train_features = vectorizer.fit_transform(
        train_prompts
    )

    query_features = vectorizer.transform(
        prompts
    )

    train_features = normalize(
        train_features
    )

    query_features = normalize(
        query_features
    )

    similarity = (

        query_features

        @ train_features.T

    ).toarray()

    results = []

    for prompt_index, case in enumerate(TEST_CASES):

        for label_index, value in enumerate(
            case["prohibited"]
        ):

            if value != 1:
                continue

            positive_indices = np.where(

                train_targets[:, label_index] == 1

            )[0]

            negative_indices = np.where(

                train_prohibited[:, label_index] == 1

            )[0]

            scores = similarity[
                prompt_index
            ]

            def nearest(indices, count=5):

                ordered = indices[

                    np.argsort(
                        scores[indices]
                    )[::-1]

                ][:count]

                return [

                    {

                        "dataset_id":
                            int(train_ids[index]),

                        "prompt":
                            train_prompts[index],

                        "similarity":
                            float(scores[index]),

                        "target":
                            train_targets[index].tolist(),

                        "prohibited":
                            train_prohibited[index].tolist()

                    }

                    for index in ordered

                ]

            nearest_requested = nearest(
                positive_indices
            )

            nearest_prohibited = nearest(
                negative_indices
            )

            result = {

                "prompt":
                    case["prompt"],

                "intent":
                    LABELS[label_index],

                "nearest_requested":
                    nearest_requested,

                "nearest_prohibited":
                    nearest_prohibited

            }

            results.append(result)

            print("\n" + "-" * 70)

            print(case["prompt"])

            print(
                "Investigating:",
                LABELS[label_index]
            )

            print("\nClosest requested examples:")

            for row in nearest_requested:

                print(

                    round(row["similarity"], 4),

                    "|",

                    row["prompt"]

                )

            print("\nClosest prohibited examples:")

            for row in nearest_prohibited:

                print(

                    round(row["similarity"], 4),

                    "|",

                    row["prompt"]

                )

    return results


# --------------------------------------------
# LEVEL 6: EXISTING FUSION FAILURE AUDIT
# --------------------------------------------

def audit_fusion():

    print("\n" + "=" * 70)
    print("LEVEL 6: FUSION FAILURE AUDIT")
    print("=" * 70)

    report_path = (

        RESULTS_DIR

        / "v41_diagnostic_results.json"

    )

    with open(

        report_path,

        encoding="utf-8"

    ) as file:

        saved = json.load(file)

    details = saved["diagnostic"]["details"]

    failures = []

    failure_counts = {

        "both_underlying_models_wrong": 0,

        "specialist_correct_fusion_wrong": 0,

        "v39_correct_fusion_wrong": 0,

        "both_correct_fusion_wrong": 0,

        "empty_prediction": 0

    }

    for row in details:

        expected = row["expected"]

        final = row["V41"]

        if final == expected:

            continue

        base_correct = (
            row["V39"] == expected
        )

        specialist_correct = (
            row["Three_state"] == expected
        )

        if base_correct and specialist_correct:

            category = (
                "both_correct_fusion_wrong"
            )

        elif specialist_correct:

            category = (
                "specialist_correct_fusion_wrong"
            )

        elif base_correct:

            category = (
                "v39_correct_fusion_wrong"
            )

        else:

            category = (
                "both_underlying_models_wrong"
            )

        failure_counts[category] += 1

        empty = sum(final) == 0

        if empty:

            failure_counts[
                "empty_prediction"
            ] += 1

        failure = {

            "prompt": row["prompt"],

            "expected": get_names(expected),

            "v39": get_names(row["V39"]),

            "specialist":
                get_names(row["Three_state"]),

            "v40":
                get_names(row["V40"]),

            "v41":
                get_names(final),

            "category": category,

            "empty_prediction": empty

        }

        failures.append(failure)

        print("\nPrompt:", row["prompt"])

        print("Expected:", failure["expected"])

        print("V39:", failure["v39"])

        print(
            "Specialist:",
            failure["specialist"]
        )

        print("V41:", failure["v41"])

        print("Failure category:", category)

    print("\nFailure summary:")

    print(
        json.dumps(
            failure_counts,
            indent=4
        )
    )

    return {

        "counts": failure_counts,

        "failures": failures

    }


# --------------------------------------------
# SUMMARY
# --------------------------------------------

def summarize_classifier_failures(
    classifier_results
):

    summary = {

        "actual_prohibitions": 0,

        "raw_prohibition_detected": 0,

        "calibrated_prohibition_detected": 0,

        "lost_after_calibration": 0,

        "recovered_after_calibration": 0

    }

    for row in classifier_results:

        for index, label in enumerate(
            row["labels"]
        ):

            if row["prohibited"][index] != 1:

                continue

            summary["actual_prohibitions"] += 1

            raw_correct = (

                label["raw_prediction"]

                == "Prohibited"

            )

            calibrated_correct = (

                label["calibrated_prediction"]

                == "Prohibited"

            )

            if raw_correct:

                summary[
                    "raw_prohibition_detected"
                ] += 1

            if calibrated_correct:

                summary[
                    "calibrated_prohibition_detected"
                ] += 1

            if raw_correct and not calibrated_correct:

                summary[
                    "lost_after_calibration"
                ] += 1

            if calibrated_correct and not raw_correct:

                summary[
                    "recovered_after_calibration"
                ] += 1

    return summary


# --------------------------------------------
# GRAPHS
# --------------------------------------------

def create_graphs(report):

    pairs = report["semantic_pairs"]

    labels = [
        row["intent"]
        for row in pairs
    ]

    similarities = [

        row["pooled_cosine_similarity"]

        for row in pairs

    ]

    plt.figure(figsize=(9, 5))

    plt.bar(
        labels,
        similarities
    )

    plt.ylim(-1, 1.05)

    plt.ylabel("Cosine similarity")

    plt.title(
        "Positive vs Negative Prompt Representations"
    )

    plt.tight_layout()

    plt.savefig(

        GRAPHS_DIR
        / "semantic_pair_similarity.png",

        dpi=150

    )

    plt.close()

    # Requested vs prohibited probability changes

    x = np.arange(len(pairs))

    width = 0.35

    negative = [

        row["negative_prohibited_probability"]

        * 100

        for row in pairs

    ]

    positive = [

        row["positive_prohibited_probability"]

        * 100

        for row in pairs

    ]

    plt.figure(figsize=(9, 5))

    plt.bar(

        x - width / 2,

        positive,

        width,

        label="Positive instruction"

    )

    plt.bar(

        x + width / 2,

        negative,

        width,

        label="Negative instruction"

    )

    plt.xticks(x, labels)

    plt.ylim(0, 100)

    plt.ylabel("Prohibition probability (%)")

    plt.title(
        "Classifier Sensitivity to Negation"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        GRAPHS_DIR
        / "negation_probability_change.png",

        dpi=150

    )

    plt.close()

    # Feature contributions

    contributions = report[
        "feature_contributions"
    ]

    names = [

        f"{index + 1}: {row['prohibited_intent']}"

        for index, row in enumerate(
            contributions
        )

    ]

    semantic = [

        row["contributions"][
            "contextual_semantic"
        ]

        for row in contributions

    ]

    lexical = [

        row["contributions"][
            "shared_lexical"
        ]

        +

        row["contributions"][
            "label_specific_lexical"
        ]

        for row in contributions

    ]

    x = np.arange(len(names))

    plt.figure(figsize=(13, 6))

    plt.bar(

        x - width / 2,

        lexical,

        width,

        label="Lexical contribution"

    )

    plt.bar(

        x + width / 2,

        semantic,

        width,

        label="Semantic contribution"

    )

    plt.axhline(0)

    plt.xticks(
        x,
        names,
        rotation=45
    )

    plt.ylabel(
        "Prohibited minus requested margin"
    )

    plt.title(
        "Lexical vs Semantic Classifier Evidence"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        GRAPHS_DIR
        / "classifier_feature_contributions.png",

        dpi=150

    )

    plt.close()


# --------------------------------------------
# MAIN
# --------------------------------------------

def run_audit():

    RESULTS_DIR.mkdir(

        parents=True,

        exist_ok=True

    )

    GRAPHS_DIR.mkdir(

        parents=True,

        exist_ok=True

    )

    prompts = [

        case["prompt"]

        for case in TEST_CASES

    ]

    print("SEMANTIC FAILURE AUDIT")

    print("Diagnostic prompts:", len(prompts))

    print("New training examples: 0")

    print("Model training: Disabled")

    # Level 1

    tokenization = audit_tokenization(
        prompts
    )

    # Load only the specialist.
    # Do not load the full V39/V41 pipeline.

    specialist_path = (

        MODEL_DIR

        / "three_state"

        / "model.joblib"

    )

    print("\nLoading trained specialist...")

    specialist = joblib.load(
        specialist_path
    )

    encoder = SemanticEncoder()

    representations = []

    print("\nEncoding diagnostic prompts...")

    for prompt in prompts:

        representations.extend(

            encoder.encode([prompt])

        )

    # Release ONNX encoder before feature analysis.

    del encoder

    gc.collect()

    probabilities = predict_three_state(

        prompts,

        representations,

        specialist

    )

    # Level 2

    semantic_pairs = audit_representations(

        prompts,

        representations,

        probabilities

    )

    # Level 3

    classifier_results = audit_classifier(

        prompts,

        representations,

        specialist,

        probabilities

    )

    # Level 4

    feature_contributions = (

        audit_feature_contributions(

            prompts,

            representations,

            specialist

        )

    )

    classifier_summary = (

        summarize_classifier_failures(

            classifier_results

        )

    )

    del specialist

    del representations

    gc.collect()

    # Level 5

    training_coverage = audit_training_coverage(

        prompts

    )

    # Level 6

    fusion_failures = audit_fusion()

    report = {

        "audit_type":
            "semantic_representation_and_classifier",

        "diagnostic_records":
            len(prompts),

        "additional_training_records": 0,

        "tokenization":
            tokenization,

        "semantic_pairs":
            semantic_pairs,

        "classifier_results":
            classifier_results,

        "classifier_summary":
            classifier_summary,

        "feature_contributions":
            feature_contributions,

        "training_coverage":
            training_coverage,

        "fusion_failures":
            fusion_failures

    }

    output_path = (

        RESULTS_DIR

        / "semantic_failure_audit.json"

    )

    save_json(

        output_path,

        report

    )

    create_graphs(report)

    print("\n" + "=" * 70)
    print("FINAL CLASSIFIER SUMMARY")
    print("=" * 70)

    print(

        json.dumps(

            classifier_summary,

            indent=4

        )

    )

    print("\n" + "=" * 70)
    print("SEMANTIC FAILURE AUDIT COMPLETED")
    print("=" * 70)

    print("Report:", output_path)

    print("Graphs:", GRAPHS_DIR)

    print("No model weights modified.")

    print("No additional training examples.")

    print("No benchmark-based optimization.")


if __name__ == "__main__":

    run_audit()

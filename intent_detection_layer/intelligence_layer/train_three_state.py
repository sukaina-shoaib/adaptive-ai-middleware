import json
import time
import joblib
import numpy as np

from scipy.sparse.csgraph import connected_components

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.model_selection import GroupKFold

from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    average_precision_score
)

from .config import (
    LABELS,
    MODEL_DIR,
    PROCESSED_DATA_DIR,
    RESULTS_DIR
)

from persistence_layer.dataset_repository import load_dataset

from .semantic_encoder import SemanticEncoder

from .three_state import (
    STATE_NAMES,
    create_states,
    create_vectorizer,
    create_label_embeddings,
    extract_three_state_features,
    train_classifier,
    decision_scores,
    train_state_calibrator,
    predict_state_probabilities,
    predict_three_state
)

# Separate experimental model location
OUTPUT_DIR = MODEL_DIR / "three_state"

MODEL_PATH = OUTPUT_DIR / "model.joblib"

N_FOLDS = 5

GROUP_SIMILARITY = 0.85

# Load existing dataset partitions
from persistence_layer.dataset_repository import load_partitions

# Group similar training prompts
def create_similarity_groups(prompts):

    vectorizer = TfidfVectorizer(

        analyzer="char",

        ngram_range=(3, 5),

        min_df=1,

        sublinear_tf=True,

        dtype=np.float32

    )

    features = vectorizer.fit_transform(
        prompts
    )

    similarities = (

        features @ features.T

    ).tocsr()

    similarities.data[

        similarities.data < GROUP_SIMILARITY

    ] = 0

    similarities.eliminate_zeros()

    number, groups = connected_components(

        similarities,

        directed=False

    )

    print("Similarity groups:", number)

    print(

        "Largest group:",

        np.bincount(groups).max()

    )

    return groups

# Select a subset from a Python list
def select_rows(values, ids):

    return [

        values[int(index)]

        for index in ids

    ]

# Encode in smaller batches
def encode_prompts(encoder, prompts):

    representations = []

    batch_size = 32

    for start in range(

        0,

        len(prompts),

        batch_size

    ):

        batch = prompts[

            start:start + batch_size

        ]

        representations.extend(

            encoder.encode(batch)

        )

        print(

            "Encoded:",

            len(representations),

            "/",

            len(prompts),

            end="\r",

            flush=True

        )

    print()

    return representations

# Analyze the number of known states
def print_state_distribution(states):

    for index, label in enumerate(LABELS):

        print("\nIntent:", label)

        for state, name in enumerate(
            STATE_NAMES
        ):

            print(

                name,

                ":",

                int(
                    (states[:, index] == state).sum()
                )

            )

        print(

            "Unknown:",

            int(
                (states[:, index] == -1).sum()
            )

        )

# Produce out-of-fold classifier scores
def create_oof_scores(
    prompts,
    representations,
    states,
    label_embeddings,
    groups
):

    splitter = GroupKFold(
        n_splits=N_FOLDS
    )

    scores = np.full(

        (len(prompts), len(LABELS), 3),

        np.nan,

        dtype=np.float64

    )

    for fold, (train, valid) in enumerate(

        splitter.split(

            prompts,

            groups=groups

        ),

        start=1

    ):

        print("\n" + "=" * 55)

        print("FOLD", fold, "/", N_FOLDS)

        print("Training:", len(train))

        print("Validation:", len(valid))

        assert not (

            set(groups[train])

            & set(groups[valid])

        )

        train_prompts = select_rows(
            prompts,
            train
        )

        valid_prompts = select_rows(
            prompts,
            valid
        )

        train_representations = select_rows(
            representations,
            train
        )

        valid_representations = select_rows(
            representations,
            valid
        )

        # Fit lexical features inside the fold
        vectorizer = create_vectorizer()

        vectorizer.fit(train_prompts)

        train_features = (

            extract_three_state_features(

                train_prompts,

                train_representations,

                vectorizer,

                label_embeddings

            )

        )

        valid_features = (

            extract_three_state_features(

                valid_prompts,

                valid_representations,

                vectorizer,

                label_embeddings

            )

        )

        classifier = train_classifier(

            train_features,

            states[train]

        )

        scores[valid] = decision_scores(

            classifier,

            valid_features,

            len(valid)

        )

        print("Fold completed.")

        del train_features

        del valid_features

        del classifier

        del vectorizer

    assert np.isfinite(scores).all()

    return scores

# Evaluate requested and prohibited states
def evaluate_states(
    states,
    targets,
    prohibited,
    probabilities
):

    predicted_states = np.argmax(

        probabilities,

        axis=2

    )

    known = states != -1

    print("\nTHREE-STATE CLASSIFICATION")

    print(

        classification_report(

            states[known],

            predicted_states[known],

            labels=[0, 1, 2],

            target_names=STATE_NAMES,

            zero_division=0,

            digits=4

        )

    )

    results = {}

    for index, label in enumerate(LABELS):

        mask = states[:, index] != -1

        actual = states[mask, index]

        prediction = predicted_states[
            mask, index
        ]

        actual_p = actual == 2

        predicted_p = prediction == 2

        support = int(actual_p.sum())

        ap = None

        if support > 0:

            ap = float(

                average_precision_score(

                    actual_p,

                    probabilities[
                        mask, index, 2
                    ]

                )

            )

        results[label] = {

            "known_states": int(mask.sum()),

            "prohibition_support": support,

            "predicted_prohibitions": int(
                predicted_p.sum()
            ),

            "prohibition_precision": float(

                precision_score(

                    actual_p,

                    predicted_p,

                    zero_division=0

                )

            ),

            "prohibition_recall": (

                float(

                    recall_score(

                        actual_p,

                        predicted_p,

                        zero_division=0

                    )

                )

                if support > 0 else None

            ),

            "prohibition_f1": (

                float(

                    f1_score(

                        actual_p,

                        predicted_p,

                        zero_division=0

                    )

                )

                if support > 0 else None

            ),

            "prohibition_average_precision": ap

        }

    # Convert requested states into intent vectors
    predicted_targets = (

        predicted_states == 1

    ).astype(int)

    fully_known = np.all(

        targets != -1,

        axis=1

    )

    matches = np.all(

        predicted_targets[fully_known]

        == targets[fully_known],

        axis=1

    )

    known_prohibitions = prohibited == 1

    violations = (

        known_prohibitions

        & (predicted_targets == 1)

    )

    prohibition_rows = np.any(

        known_prohibitions,

        axis=1

    )

    violated_rows = np.any(

        violations,

        axis=1

    )

    support = int(prohibition_rows.sum())

    compliance = (

        1 - violated_rows.sum() / support

        if support > 0 else None

    )

    return {

        "evaluated_records": int(
            fully_known.sum()
        ),

        "correct_predictions": int(
            matches.sum()
        ),

        "exact_match_accuracy": float(
            matches.mean()
        ),

        "three_state_macro_f1": float(

            f1_score(

                states[known],

                predicted_states[known],

                labels=[0, 1, 2],

                average="macro",

                zero_division=0

            )

        ),

        "prohibition_prompts": support,

        "prohibition_violations": int(
            violated_rows.sum()
        ),

        "prohibition_compliance": (

            float(compliance)

            if compliance is not None

            else None

        ),

        "per_label": results

    }

# Main training process
def train():

    start_time = time.time()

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

    selection_ids = np.asarray(

        partitions["selection"],

        dtype=int

    )

    test_ids = np.asarray(

        partitions["test"],

        dtype=int

    )

    assert len(train_ids) == 2374

    assert len(selection_ids) == 296

    assert len(test_ids) == 639

    assert len(np.unique(train_ids)) == 2374

    assert not np.intersect1d(

        train_ids,

        selection_ids

    ).size

    assert not np.intersect1d(

        train_ids,

        test_ids

    ).size

    print("Training records:", len(train_ids))

    print("Selection records:", len(selection_ids))

    print("Additional synthetic records: 0")

    train_prompts = select_rows(

        prompts,

        train_ids

    )

    train_states = create_states(

        targets[train_ids],

        prohibited[train_ids]

    )

    print("\nTRAINING STATE DISTRIBUTION")

    print_state_distribution(train_states)

    print("\nCreating similarity groups...")

    groups = create_similarity_groups(

        train_prompts

    )

    print("\nLoading existing MiniLM encoder...")

    encoder = SemanticEncoder()

    label_embeddings = create_label_embeddings(

        encoder

    )

    print("\nEncoding training prompts...")

    train_representations = encode_prompts(

        encoder,

        train_prompts

    )

    print("\nGenerating out-of-fold scores...")

    oof_scores = create_oof_scores(

        train_prompts,

        train_representations,

        train_states,

        label_embeddings,

        groups

    )

    print("\nTraining state calibrator...")

    calibrator = train_state_calibrator(

        oof_scores,

        train_states

    )

    print("\nTraining final specialist...")

    vectorizer = create_vectorizer()

    vectorizer.fit(train_prompts)

    train_features = extract_three_state_features(

        train_prompts,

        train_representations,

        vectorizer,

        label_embeddings

    )

    print(

        "Training feature shape:",

        train_features.shape

    )

    classifier = train_classifier(

        train_features,

        train_states

    )

    model = {

        "version": "V40_three_state",

        "labels": LABELS,

        "state_names": STATE_NAMES,

        "vectorizer": vectorizer,

        "classifier": classifier,

        "calibrator": calibrator,

        "label_embeddings": label_embeddings,

        "training_ids": train_ids,

        "training_groups": groups

    }

    del train_features

    del train_representations

    # Evaluate on development selection data
    print("\nEvaluating selection partition...")

    selection_prompts = select_rows(

        prompts,

        selection_ids

    )

    selection_states = create_states(

        targets[selection_ids],

        prohibited[selection_ids]

    )

    selection_representations = encode_prompts(

        encoder,

        selection_prompts

    )

    probabilities = predict_three_state(

        selection_prompts,

        selection_representations,

        model

    )

    results = evaluate_states(

        selection_states,

        targets[selection_ids],

        prohibited[selection_ids],

        probabilities

    )

    print("\nSELECTION RESULTS")

    print(json.dumps(results, indent=4))

    # Save specialist separately from V39
    joblib.dump(

        model,

        MODEL_PATH,

        compress=3

    )

    # Preserve OOF and validation probabilities
    # for the subsequent fusion experiment
    np.savez_compressed(

        OUTPUT_DIR / "development_scores.npz",

        training_ids=train_ids,

        training_states=train_states,

        oof_scores=oof_scores,

        selection_ids=selection_ids,

        selection_probabilities=probabilities,

        selection_targets=targets[selection_ids],

        selection_prohibited=prohibited[
            selection_ids
        ]

    )

    elapsed = (

        time.time() - start_time

    ) / 60

    report = {

        "model": "V40_three_state",

        "training_records": len(train_ids),

        "additional_records": 0,

        "cross_validation_folds": N_FOLDS,

        "similarity_threshold": GROUP_SIMILARITY,

        "training_groups": int(
            len(np.unique(groups))
        ),

        "selection_results": results,

        "training_minutes": elapsed

    }

    report_path = (

        RESULTS_DIR

        / "three_state_results.json"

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

    print("\n" + "=" * 55)

    print("THREE-STATE TRAINING COMPLETED")

    print("=" * 55)

    print("Model:", MODEL_PATH)

    print("Report:", report_path)

    print(

        "Training minutes:",

        round(elapsed, 2)

    )

    print("Frozen V39 unchanged.")

    print("Internal and external tests not used.")

if __name__ == "__main__":

    train()

import json
import hashlib
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GroupShuffleSplit

from intelligence_layer.config import (
    DATASET_PATH,
    SPLIT_PATH,
    SPLIT_DIR,
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    SIMILARITY_THRESHOLD
)

def read_json(path):
    from pathlib import Path
    from zipfile import ZipFile
    path = Path(path)
    if path.is_file():
        with path.open(encoding="utf-8") as file:
            return json.load(file)
    root = Path(__file__).resolve().parents[1]
    archive = root / "data_layer" / "askly_dataset.zip"
    try:
        member = path.resolve().relative_to(root).as_posix()
    except ValueError:
        member = ""
    with ZipFile(archive) as dataset:
        with dataset.open(member) as file:
            return json.load(file)

def normalize_text(text):
    return " ".join(text.casefold().split())

def load_dataset():

    dataset = read_json(DATASET_PATH)

    prompts = [row["prompt"] for row in dataset]

    targets = np.array([
        row["target_vector"] for row in dataset
    ])

    prohibited = np.array([
        row["prohibited_vector"] for row in dataset
    ])

    return prompts, targets, prohibited
def load_split():

    split = read_json(SPLIT_PATH)

    train = split["partitions"]["train"]
    validation = split["partitions"]["val"]
    test = split["partitions"]["test"]
    reserved = sorted(split["unused_ids"])

    all_ids = train + validation + test + reserved

    assert len(all_ids) == 3747
    assert len(set(all_ids)) == 3747
    assert set(all_ids) == set(range(3747))

    return train, validation, test, reserved

def verify_dataset(prompts):

    split = read_json(SPLIT_PATH)

    for index, prompt in enumerate(prompts):

        prompt_hash = hashlib.sha256(
            prompt.encode("utf-8")
        ).hexdigest()

        assert prompt_hash == split[
            "prompt_sha256"
        ][str(index)]

    print("Dataset integrity verified.")
def load_external_dataset():

    path = RAW_DATA_DIR / "Askly_V7_External_Benchmark.json"

    external = read_json(path)

    prompts = [row["prompt"] for row in external]

    targets = np.array([
        row["target_vector"] for row in external
    ])

    assert len(external) == 200

    return prompts, targets
def build_groups(prompts, historical_groups, ids):

    parent = list(range(len(prompts)))

    def find(index):

        while parent[index] != index:

            parent[index] = parent[parent[index]]
            index = parent[index]

        return index

    seen = {}

    for index in ids:

        keys = [
            ("exact", normalize_text(prompts[index]))
        ]

        if str(index) in historical_groups:

            keys.append((
                "historical",
                historical_groups[str(index)]
            ))

        for key in keys:

            if key in seen:

                parent[find(index)] = find(seen[key])

            else:

                seen[key] = index

    return np.array([
        find(index) for index in range(len(prompts))
    ])
def prepare_coverage():

    prompts, targets, prohibited = load_dataset()

    verify_dataset(prompts)

    train, validation, test, reserved = load_split()

    split = read_json(SPLIT_PATH)

    historical_groups = split["groups"]

    old_split = read_json(
        SPLIT_DIR / "Askly_V7_Locked_Split.json"
    )

    audit = read_json(
        SPLIT_DIR / "Askly_V20_Combined_Audit.json"
    )

    # Verify historical partitions
    old_parts = old_split["partitions"]

    assert set(train) == set(old_parts["train"])

    assert set(validation) == set(old_parts["val"])

    assert set(test) == (
        set(old_parts["test"])
        | set(old_parts["synthetic_test"])
    )

    assert set(reserved) == set(audit["unused_ids"])

    assert not set(reserved).intersection(
        set().union(*map(set, old_parts.values()))
    )

    assert not np.any(
        (targets == 1) & (prohibited == 1)
    )

    # Load external prompts for overlap screening
    external_prompts, external_targets = (
        load_external_dataset()
    )

    # Group related prompts
    groups = build_groups(
        prompts,
        historical_groups,
        range(len(prompts))
    )

    evaluation_ids = validation + test

    blocked_groups = set(groups[evaluation_ids])

    assert not set(groups[train]) & blocked_groups

    evaluation_prompts = [
        prompts[index] for index in evaluation_ids
    ] + external_prompts

    evaluation_text = {
        normalize_text(text)
        for text in evaluation_prompts
    }

    # Character TF-IDF for similarity auditing
    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        sublinear_tf=True,
        dtype=np.float32
    )

    fitting_prompts = [
        prompts[index]
        for index in train + reserved
    ]

    vectorizer.fit(fitting_prompts)

    evaluation_vectors = vectorizer.transform(
        evaluation_prompts
    )

    reserved_vectors = vectorizer.transform([
        prompts[index] for index in reserved
    ])

    # Find maximum similarity to evaluation prompts
    similarities = []

    for start in range(0, len(reserved), 64):

        batch = reserved_vectors[start:start + 64]

        scores = cosine_similarity(
            batch,
            evaluation_vectors
        )

        similarities.extend(scores.max(axis=1))

    # Block groups containing overlapping prompts
    for position, index in enumerate(reserved):

        similar = (
            similarities[position]
            >= SIMILARITY_THRESHOLD
        )

        exact_match = (
            normalize_text(prompts[index])
            in evaluation_text
        )

        if similar or exact_match:
            blocked_groups.add(groups[index])

    eligible = []
    targeted = []

    # Check candidate eligibility
    for index in reserved:

        if str(index) not in historical_groups:
            continue

        if groups[index] in blocked_groups:
            continue

        if -1 in targets[index]:
            continue

        if not np.any(targets[index] == 1):
            continue

        if np.any(
            (targets[index] == 1)
            & (prohibited[index] == 1)
        ):
            continue

        eligible.append(index)

        multiple_intents = (
            np.sum(targets[index] == 1) > 1
        )

        has_prohibition = np.any(
            prohibited[index] == 1
        )

        if multiple_intents or has_prohibition:
            targeted.append(index)

    # Prepare the three training sets
    baseline_train = sorted(train)

    targeted_train = sorted(
        set(train) | set(targeted)
    )

    full_train = sorted(
        set(train) | set(eligible)
    )

    for training_ids in [
        baseline_train,
        targeted_train,
        full_train
    ]:

        assert not set(training_ids) & set(evaluation_ids)

        assert not (
            set(groups[training_ids])
            & set(groups[evaluation_ids])
        )

    return {
        "baseline_train": baseline_train,
        "targeted_train": targeted_train,
        "full_train": full_train,
        "validation": validation,
        "test": test,
        "eligible": eligible,
        "targeted": targeted,
        "remaining_reserved": sorted(
            set(reserved) - set(eligible)
        )
    }
def prepare_validation():

    prompts, targets, prohibited = load_dataset()

    train, validation, test, reserved = load_split()

    split = read_json(SPLIT_PATH)

    groups = build_groups(
        prompts,
        split["groups"],
        train + validation + test
    )

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.5,
        random_state=42
    )

    validation = np.array(validation)

    calibration_index, selection_index = next(
        splitter.split(
            validation,
            groups=groups[validation]
        )
    )

    calibration = validation[calibration_index]

    selection = validation[selection_index]

    assert not set(groups[calibration]) & set(groups[selection])

    return calibration.tolist(), selection.tolist()
def save_partitions():

    partitions = prepare_coverage()

    calibration, selection = prepare_validation()

    partitions["calibration"] = calibration

    partitions["selection"] = selection

    # Verify expected V39 partition sizes
    expected = {
        "baseline_train": 1874,
        "targeted_train": 2074,
        "full_train": 2374,
        "validation": 586,
        "test": 639,
        "eligible": 500,
        "targeted": 200,
        "remaining_reserved": 148,
        "calibration": 290,
        "selection": 296
    }

    for name, count in expected.items():

        actual = len(partitions[name])

        print(name, ":", actual)

        assert actual == count, (
            f"{name}: expected {count}, got {actual}"
        )

    output_path = (
        PROCESSED_DATA_DIR
        / "training_partitions.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(partitions, file, indent=4)

    print("\nTraining partitions saved.")
    print(output_path)

if __name__ == "__main__":

    save_partitions()


def load_partitions():
    return read_json(PROCESSED_DATA_DIR / "training_partitions.json")

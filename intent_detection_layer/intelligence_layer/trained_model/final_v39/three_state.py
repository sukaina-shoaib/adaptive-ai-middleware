
import numpy as np

from scipy.sparse import (
    csr_matrix,
    hstack,
    vstack
)

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression

from .config import LABELS


STATE_NAMES = [
    "Neutral",
    "Requested",
    "Prohibited"
]

N_LABELS = len(LABELS)


# Convert existing annotations into three states
def create_states(targets, prohibited):

    targets = np.asarray(targets)

    prohibited = np.asarray(prohibited)

    states = np.full(
        targets.shape,
        -1,
        dtype=int
    )

    neutral = (
        (targets == 0)
        &
        (prohibited == 0)
    )

    requested = (
        (targets == 1)
        &
        (prohibited != 1)
    )

    forbidden = (
        (prohibited == 1)
        &
        (targets != 1)
    )

    states[neutral] = 0

    states[requested] = 1

    states[forbidden] = 2

    return states


# Create lexical feature extractor
def create_vectorizer():

    return FeatureUnion([

        (
            "word",
            TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                min_df=2,
                max_features=30000,
                sublinear_tf=True,
                dtype=np.float32
            )
        ),

        (
            "character",
            TfidfVectorizer(
                analyzer="char",
                ngram_range=(3, 5),
                min_df=2,
                max_features=40000,
                sublinear_tf=True,
                dtype=np.float32
            )
        )

    ])


# Encode the existing intent labels
def create_label_embeddings(encoder):

    representations = encoder.encode(
        list(LABELS)
    )

    embeddings = np.asarray([

        row["pool"]

        for row in representations

    ], dtype=np.float32)

    return normalize(embeddings)


# Normalize an individual vector
def normalize_vector(vector):

    vector = np.asarray(
        vector,
        dtype=np.float32
    )

    norm = np.linalg.norm(vector)

    return vector / max(norm, 1e-8)


# Extract contextual features relative
# to an individual intent label
def contextual_features(
    representation,
    label_embedding
):

    pooled = normalize_vector(
        representation["pool"]
    )

    states = np.asarray(
        representation["states"],
        dtype=np.float32
    )

    dimension = len(pooled)

    if states.size == 0:

        return np.concatenate([

            pooled,

            np.zeros(
                dimension * 4 + 4,
                dtype=np.float32
            )

        ])

    states = states.reshape(
        -1,
        dimension
    )

    states = normalize(states)

    # Semantic relevance of each token
    relevance = states @ label_embedding

    # Soft attention over contextual tokens
    weights = np.exp(
        5.0 * (
            relevance - relevance.max()
        )
    )

    weights /= weights.sum()

    attended = np.sum(

        states * weights[:, None],

        axis=0
    )

    attended = normalize_vector(attended)

    # Most relevant contextual token
    position = int(
        np.argmax(relevance)
    )

    strongest = states[position]

    # Context surrounding the relevant token
    start = max(0, position - 4)

    end = min(
        len(states),
        position + 5
    )

    local_context = normalize_vector(

        states[start:end].mean(axis=0)

    )

    # Interaction between intent and context
    interaction = (
        attended * label_embedding
    )

    statistics = np.array([

        relevance.max(),

        relevance.min(),

        relevance.mean(),

        relevance.std()

    ], dtype=np.float32)

    return np.concatenate([

        pooled,

        attended,

        strongest,

        local_context,

        interaction,

        statistics

    ]).astype(np.float32)


# Build label-conditioned feature matrix
def extract_three_state_features(
    prompts,
    representations,
    vectorizer,
    label_embeddings
):

    lexical = vectorizer.transform(
        prompts
    ).tocsr()

    feature_blocks = []

    empty = csr_matrix(
        lexical.shape,
        dtype=np.float32
    )

    for label_index in range(N_LABELS):

        semantic = np.asarray([

            contextual_features(
                representation,
                label_embeddings[label_index]
            )

            for representation
            in representations

        ], dtype=np.float32)

        # Intent identity
        label_identity = np.zeros(

            (len(prompts), N_LABELS),

            dtype=np.float32

        )

        label_identity[:, label_index] = 1

        # Shared lexical features plus
        # intent-specific lexical features
        label_lexical = [

            lexical if index == label_index

            else empty

            for index in range(N_LABELS)

        ]

        features = hstack([

            lexical,

            csr_matrix(semantic),

            csr_matrix(label_identity),

            *label_lexical

        ], format="csr")

        feature_blocks.append(features)

    # Label-major ordering:
    # all Text rows, then all Code rows, etc.
    return vstack(

        feature_blocks,

        format="csr"
    )


# Train the shared three-state classifier
def train_classifier(features, states):

    labels = states.T.reshape(-1)

    known = labels != -1

    classifier = LinearSVC(

        C=1.0,

        class_weight="balanced",

        random_state=42,

        max_iter=10000

    )

    classifier.fit(

        features[known],

        labels[known]

    )

    if not np.array_equal(

        classifier.classes_,

        np.array([0, 1, 2])

    ):

        raise ValueError(
            "All three states are required."
        )

    return classifier


# Obtain raw classifier scores
def decision_scores(
    classifier,
    features,
    prompt_count
):

    scores = classifier.decision_function(
        features
    )

    scores = scores.reshape(

        N_LABELS,

        prompt_count,

        3

    )

    return scores.transpose(1, 0, 2)


# Add label identity to calibration scores
def calibration_features(scores):

    prompt_count = scores.shape[0]

    identities = np.tile(

        np.eye(
            N_LABELS,
            dtype=np.float32
        ),

        (prompt_count, 1)

    )

    return np.hstack([

        scores.reshape(-1, 3),

        identities

    ])


# Train probability calibration from
# out-of-fold classifier predictions
def train_state_calibrator(scores, states):

    features = calibration_features(scores)

    labels = states.reshape(-1)

    known = labels != -1

    calibrator = LogisticRegression(

        C=1.0,

        max_iter=2000

    )

    calibrator.fit(

        features[known],

        labels[known]

    )

    return calibrator


# Return three probabilities per intent
def predict_state_probabilities(
    scores,
    calibrator
):

    features = calibration_features(scores)

    probabilities = calibrator.predict_proba(
        features
    )

    return probabilities.reshape(

        scores.shape[0],

        N_LABELS,

        3

    )


# Complete specialist inference
def predict_three_state(
    prompts,
    representations,
    model
):

    features = extract_three_state_features(

        prompts,

        representations,

        model["vectorizer"],

        model["label_embeddings"]

    )

    scores = decision_scores(

        model["classifier"],

        features,

        len(prompts)

    )

    probabilities = predict_state_probabilities(

        scores,

        model["calibrator"]

    )

    return probabilities

import numpy as np
import scipy.sparse as sp

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import normalize

from .semantic_encoder import normalize_vector
from .config import SPAN_SIZES

# 1. Create TF-IDF vectorizers
def create_vectorizer():

    word_vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=45000,
        sublinear_tf=True,
        dtype=np.float32
    )

    char_vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        min_df=2,
        max_features=65000,
        sublinear_tf=True,
        dtype=np.float32
    )

    vectorizer = FeatureUnion([
        ("word", word_vectorizer),
        ("char", char_vectorizer)
    ])

    return vectorizer

# 2. Train the TF-IDF vectorizer
def fit_vectorizer(training_prompts):

    vectorizer = create_vectorizer()

    vectorizer.fit(training_prompts)

    return vectorizer

# 3. Extract global lexical features
def lexical_features(vectorizer, prompts):

    return vectorizer.transform(prompts).tocsr()

# 4. Extract global semantic features
def global_semantic_features(representations):

    whole = np.stack([
        row["pool"]
        for row in representations
    ])

    window_max = np.stack([
        row["windows"].max(axis=0)
        for row in representations
    ])

    window_mean = np.stack([
        row["windows"].mean(axis=0)
        for row in representations
    ])

    combined = np.column_stack([
        normalize(whole),
        normalize(window_max),
        normalize(window_mean)
    ])

    combined = combined / np.sqrt(3)

    return sp.csr_matrix(combined)

# 5. Extract features from local token spans
def span_summary(representation):

    hidden = representation["states"].astype(
        np.float32
    )

    blocks = []

    for width in SPAN_SIZES:

        if len(hidden) == 0:

            vectors = representation["pool"][None, :]

        else:

            step = max(1, width // 2)

            starts = list(range(
                0,
                max(1, len(hidden) - width + 1),
                step
            ))

            starts.append(
                max(0, len(hidden) - width)
            )

            starts = sorted(set(starts))

            vectors = np.stack([
                hidden[start:start + width].mean(axis=0)
                for start in starts
            ])

            vectors = normalize_vector(vectors)

        blocks.append(vectors.max(axis=0))
        blocks.append(vectors.min(axis=0))
        blocks.append(vectors.std(axis=0))

    return np.concatenate(blocks).astype(np.float32)

# 6. Extract local semantic features
def local_semantic_features(representations):

    features = np.stack([
        span_summary(row)
        for row in representations
    ])

    blocks = np.split(features, 9, axis=1)

    normalized = [
        normalize(block) / 3
        for block in blocks
    ]

    return sp.csr_matrix(
        np.hstack(normalized)
    )

# 7. Divide prompts into overlapping word segments
def create_segments(prompt):

    words = prompt.split()

    segments = []

    for start in range(
        0, max(1, len(words)), 6
    ):

        segment = " ".join(
            words[start:start + 12]
        )

        segments.append(segment)

    return segments

# 8. Extract local lexical features
def local_lexical_features(vectorizer, prompts):

    features = []

    for prompt in prompts:

        segments = create_segments(prompt)

        vectors = vectorizer.transform(segments)

        maximum = sp.csr_matrix(
            vectors.max(axis=0)
        )

        features.append(maximum)

    combined = sp.vstack(
        features,
        format="csr"
    )

    return normalize(combined)

# 9. Combine all extracted features
def extract_features(
    vectorizer,
    prompts,
    representations
):

    lexical = lexical_features(
        vectorizer,
        prompts
    )

    global_semantic = global_semantic_features(
        representations
    )

    local_semantic = local_semantic_features(
        representations
    )

    local_lexical = local_lexical_features(
        vectorizer,
        prompts
    )

    combined = sp.hstack([
        lexical,
        global_semantic,
        local_semantic,
        local_lexical
    ], format="csr")

    return combined

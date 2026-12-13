from pathlib import Path

# Project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Data directories
DATA_DIR = PROJECT_DIR / "data_layer"
RAW_DATA_DIR = DATA_DIR / "raw_data"
PROCESSED_DATA_DIR = DATA_DIR / "processed_data"
SPLIT_DIR = DATA_DIR / "splits"

# Dataset files
DATASET_PATH = PROCESSED_DATA_DIR / "validated_dataset.json"
SPLIT_PATH = SPLIT_DIR / "dataset_split.json"

# Intelligence layer
INTELLIGENCE_DIR = PROJECT_DIR / "intelligence_layer"

# Trained model directory
MODEL_DIR = INTELLIGENCE_DIR / "trained_model"

# Encoder directory and files
ENCODER_DIR = INTELLIGENCE_DIR / "encoder"

ONNX_PATH = ENCODER_DIR / "model.onnx"
TOKENIZER_PATH = ENCODER_DIR / "tokenizer.json"

# Benchmarking directories
RESULTS_DIR = PROJECT_DIR / "benchmarking" / "results"
GRAPHS_DIR = PROJECT_DIR / "benchmarking" / "graphs"

# Intent classes
LABELS = ["Text", "Code", "Image", "Diagram", "Chart"]
NUMBER_OF_LABELS = len(LABELS)

# Semantic encoder
ENCODER_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

EMBEDDING_SIZE = 384
MAX_LENGTH = 128
OVERLAP = 32
BATCH_SIZE = 1

# Local semantic features
SPAN_SIZES = [4, 8, 16]

# Training coverage
SIMILARITY_THRESHOLD = 0.85
TARGETED_ADDITIONS = 200
FULL_ADDITIONS = 500

# Final fusion weights
ENSEMBLE_WEIGHT = 0.80
COMPOSITIONAL_WEIGHT = 0.20

# Final verified model package
FINAL_MODEL_DIR = MODEL_DIR / "final_v39"

FINAL_MODEL_PATH = FINAL_MODEL_DIR / "model.joblib"

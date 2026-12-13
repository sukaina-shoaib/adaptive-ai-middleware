import numpy as np
import onnxruntime as ort

from tokenizers import Tokenizer

from .config import (
    ONNX_PATH,
    TOKENIZER_PATH,
    MAX_LENGTH,
    OVERLAP,
    BATCH_SIZE
)

# Normalize numerical vectors
def normalize_vector(vector):
    length = np.linalg.norm(
        vector,
        axis=-1,
        keepdims=True
    )

    return vector / np.maximum(length, 1e-8)

class SemanticEncoder:

    # Load tokenizer and ONNX model
    def __init__(self):

        self.tokenizer = Tokenizer.from_file(
            str(TOKENIZER_PATH)
        )

        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()

        special_tokens = [
            ["[CLS]", "[SEP]", "[PAD]"],
            ["<s>", "</s>", "<pad>"]
        ]

        for tokens in special_tokens:

            ids = [
                self.tokenizer.token_to_id(token)
                for token in tokens
            ]

            if all(value is not None for value in ids):
                self.cls, self.sep, self.pad = ids
                break

        else:
            raise ValueError("Special tokens not found")

        # Configure ONNX Runtime
        options = ort.SessionOptions()

        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1

        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        options.enable_mem_reuse = True

        options.execution_mode = (
            ort.ExecutionMode.ORT_SEQUENTIAL
        )

        options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        )

        self.session = ort.InferenceSession(
            str(ONNX_PATH),
            sess_options=options,
            providers=["CPUExecutionProvider"]
        )

        self.input_names = [
            item.name
            for item in self.session.get_inputs()
        ]

        self.output_name = next(
            item.name
            for item in self.session.get_outputs()
            if len(item.shape) == 3
        )

        print("MiniLM encoder loaded successfully")

    # Divide long prompts into overlapping windows
    def create_windows(self, tokens):

        windows = []

        capacity = MAX_LENGTH - 2
        step = capacity - OVERLAP

        for start in range(
            0, max(len(tokens), 1), step
        ):

            end = min(
                start + capacity,
                len(tokens)
            )

            windows.append(
                (start, end, tokens[start:end])
            )

            if end == len(tokens):
                break

        return windows

    # Convert prompts into semantic representations
    def encode(self, prompts):

        encodings = self.tokenizer.encode_batch(
            prompts,
            add_special_tokens=False
        )

        states = [
            np.zeros((len(item.ids), 384), np.float32)
            for item in encodings
        ]

        counts = [
            np.zeros(len(item.ids), np.float32)
            for item in encodings
        ]

        window_vectors = [
            [] for item in encodings
        ]

        tasks = []

        # Prepare windows for every prompt
        for index, item in enumerate(encodings):

            for start, end, tokens in self.create_windows(item.ids):

                tasks.append(
                    (index, start, end, tokens)
                )

        # Process windows in small batches
        for position in range(0, len(tasks), BATCH_SIZE):

            batch = tasks[position:position + BATCH_SIZE]

            width = max(
                len(item[3]) + 2 for item in batch
            )

            input_ids = np.full(
                (len(batch), width),
                self.pad,
                dtype=np.int64
            )

            attention_mask = np.zeros_like(input_ids)

            for j, (_, start, end, tokens) in enumerate(batch):

                sequence = [self.cls] + tokens + [self.sep]

                input_ids[j, :len(sequence)] = sequence

                attention_mask[j, :len(sequence)] = 1

            inputs = {
                "input_ids": input_ids,
                "attention_mask": attention_mask
            }

            if "token_type_ids" in self.input_names:

                inputs["token_type_ids"] = np.zeros_like(
                    input_ids
                )

            if "position_ids" in self.input_names:

                inputs["position_ids"] = np.tile(
                    np.arange(width, dtype=np.int64),
                    (len(batch), 1)
                )

            # Run the pretrained encoder
            output = self.session.run(
                [self.output_name],
                inputs
            )[0].astype(np.float32)

            for j, (index, start, end, tokens) in enumerate(batch):

                hidden = output[j, 1:1 + len(tokens)]

                if len(hidden):

                    states[index][start:end] += hidden

                    counts[index][start:end] += 1

                    vector = normalize_vector(
                        hidden.mean(axis=0)
                    )

                else:

                    vector = normalize_vector(output[j, 0])

                window_vectors[index].append(vector)

        # Combine overlapping token representations
        results = []

        for index, item in enumerate(encodings):

            hidden = states[index] / np.maximum(
                counts[index][:, None], 1
            )

            windows = np.array(
                window_vectors[index],
                dtype=np.float32
            )

            if len(hidden):

                pooled = normalize_vector(
                    hidden.mean(axis=0)
                )

            else:

                pooled = windows[0]

            results.append({
                "pool": pooled.astype(np.float32),
                "states": hidden.astype(np.float16),
                "windows": windows
            })

        return results

# Test the semantic encoder
if __name__ == "__main__":

    encoder = SemanticEncoder()

    prompts = [
        "Explain binary search",
        "Write Python code and draw a flowchart"
    ]

    results = encoder.encode(prompts)

    for result in results:

        print("Embedding:", result["pool"].shape)

        print("Token states:", result["states"].shape)

        print("Windows:", result["windows"].shape)

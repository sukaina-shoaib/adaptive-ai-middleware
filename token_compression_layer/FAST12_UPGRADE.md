# Askly SDTC Fast12 — Fast11 plus Delta Encoding

Fast12 includes every Fast11 performance change. Replace Fast10 directly; no
separate Fast11 installation is necessary. Do not merge these files manually
with the prompt-engineering module.

## Audio input support

- Standalone integer PCM RIFF WAV (.wav/.wave), 8-, 16-, 24-, 32-bit, mono or
  multichannel, up to 50 MiB. Extensible integer PCM supported.
- Automatically applies first-order Delta Encoding independently along every
  channel: d[n,c] = (x[n,c] - x[n-1,c]) modulo 2^bits. The first previous sample
  is zero. Reconstruction cumulatively adds deltas modulo the same bit width.
- zlib entropy compression of delta-transformed bytes. Evaluates the complete
  delta packet against plain zlib and original WAV; chooses the smallest
  including headers. Delta is attempted for every supported file, but an
  incompressible file can correctly use raw or ordinary zlib fallback.
- Decodes the candidate to verify exact file bytes, including RIFF metadata /
  unrelated chunks, channels, sample rate, and all sample values. Compressed
  packets carry original length and SHA-256; raw fallback is directly playable.
- No audio transcription, new pretrained models or lossy conversion. MP3,
  AAC, OGG, FLAC, float WAV, RF64 and embedded Office/PDF audio are not supported
  by this implementation. Do not mislabel encoded audio bytes as token savings.
- AST/ADT remains the core text/document compression mechanism. MiniLM and
  DeBERTa remain unchanged. There is no need to apply text NLI to PCM samples.

## Run

Existing app startup and dependencies stay unchanged. Upload a PCM WAV in the
web interface (or POST the same form to /v1/compress/fast/file). The result
shows audio bytes before/after, method, and exact reconstruction. Full and
lightweight ZIP both include payload/audio/audio.sdtca or audio.wav; the
manifest records the selected file. Audio packet and playable restored WAV
are also available through dedicated job endpoints.

Offline recovery, from the project root (replace INPUT with packet path):

    python -m askly_layer.audio_delta decode INPUT restored.wav

Standalone encode:

    python -m askly_layer.audio_delta encode source.wav packet.sdtca

The routing service must fetch /v1/jobs/{job_id}/audio, which decodes and
returns WAV, and attach it to an audio-capable model using its native audio
input. Model-ready Markdown includes metadata only; it does not contain the
spoken words or audio waveform. Provider audio token billing is not measured.

## Verification and benchmark

Run the existing unit tests plus tests/test_audio_delta.py. Use the new
KAGGLE_FAST12_RUN.md with the same original documents (and a WAV test file
if audio is being evaluated). Audio byte savings and audio reconstruction are
separate from text metrics. Real neural checkpoints and the original 10-second
benchmark on the user's documents still require a Kaggle run.

Development verification: 171 unit/integration tests passed. Audio tests
cover every supported sample width, one/two/three channels, random PCM
samples, signed extrema/wraparound through modular arithmetic, RIFF metadata
and trailing bytes, raw fallback, checksum/corrupted-packet rejection,
unsupported formats, ZIP export, upload, dispatch and restored-audio endpoints.

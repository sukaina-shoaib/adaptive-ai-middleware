# Askly Context Manager V8 — gateway integration

V8 is an English-only, non-LLM context selector. The three benchmarked modules
are frozen byte for byte; summary.json and failures.csv document the Kaggle run
(413/415 passed, 99.52%; it is not a 100% guarantee).

## Existing architecture

Existing Input Processing, Intent Detection, Prompt Engineering, SDTC and
other microservices are unchanged. The gateway calls V8 **after** output/style
confirmation (including original/corrected prompt choice) and **before**
calling the existing /v1/engineer endpoint. The current request is not rewritten.

- independent: send an empty context dictionary.
- selected: send only selected V8 payloads, keyed by stable source ID.
- clarify: pause before Prompt Engineering and ask the user to specify a source.

Accepted attachments are fetched from the existing protected Input API.
The gateway reads text into a separate SQLite context store. No original binary
is retained by V8. Stable frontend chat IDs and browser owner IDs isolate the
records; reopening a chat restores its V8 sources, not active pipeline state.
Deleting a chat with V8 enabled deletes its context records.

## Enable locally (Windows PowerShell, from the api_gateway directory)

Use the existing gateway virtual environment (Python 3.11/3.12 recommended).
Install dependencies and NLP resources once with internet available, or install
the equivalent wheels/model/corpus from local files:

```powershell
python -m pip install -r requirements.txt
python -m pip install -r context_manager_v8/requirements.txt
python -m spacy download en_core_web_sm
python -m nltk.downloader wordnet
$env:ASKLY_CONTEXT_V8 = "1"
python -m uvicorn main:app --host 127.0.0.1 --port 8090
```

The NLP model is en_core_web_sm 3.8.0 in the Kaggle run. V8 loads it and WordNet
locally at startup; runtime never downloads resources or calls an LLM. Existing
services still require their normal configuration, keys, and environments.
ASKLY_V8_SPACY_MODEL may point to a local English spaCy model directory;
NLTK_DATA can point to an offline corpus directory. ASKLY_CONTEXT_DB overrides
the default gateway context_v8.sqlite3 file.

V8 is opt-in on this branch. Remove ASKLY_CONTEXT_V8 (or set it to 0) to restore
the previous gateway mode; activation does not change the layer APIs or source
files. In normal V8 mode there is no fallback to sending all attachments.

## Test the integration

```powershell
python -m unittest discover -s tests -p test_context_v8_integration.py -v
python -m pytest -q
```

Try a text file named notes.txt, then ask "Give five questions from notes.txt".
Next ask "Give five questions about Python" and confirm that context is empty.
Then ask "Give five questions from notes.txt" again. The confirmation JSON
reports context_status and selected_source_ids. These checks should also be
run with the real services and installed NLP resources before merging.

## Boundaries

- The reader supports native-text PDFs, DOCX, PPTX, XLSX and UTF-8 text/code/CSV.
  Image-only or mixed-visual documents, audio, video, and other unsupported
  formats are not fully handled; V8 requests a readable source if selected.
  Native extraction does not guarantee preservation of every visual/structural
  element. This is not SDTC, OCR, or a replacement for either.
- Per-source extraction limits: 20 MiB input and 500,000 text characters;
  V8 retains its original 2,000 approximate-token context budget (override
  ASKLY_V8_CONTEXT_BUDGET if the existing PE model can accommodate it).
  Oversize whole-source requests may clarify; no silent full-source truncation.
- The current gateway stops at ready_for_compression. The future actual
  final-answer synthesizer should call
  Orchestrator.record_final_response(request_context, actual_answer)
  after successful response generation. Optimized prompts, confirmation cards
  and status messages are never recorded as final answers. The tests simulate
  that future handoff; actual answer-to-answer follow-ups cannot be validated
  end-to-end until dispatch and synthesis are connected.
- POC only: owner identity is a browser cookie, not account authentication.
  Stored text persists locally in plaintext; secure storage, quotas, retention,
  concurrent/distributed coordination, authenticated ownership and cleanup of
  abandoned/session-only data are needed before production. Do not expose
  this branch publicly. Old UI history has no extracted sources to migrate.
- The original V8 benchmark has two known failures (spatial reference and
  mixed CSV/two-PDF selection); frozen V8 preserves them rather than claiming
  a fix. The new tests use mocks for linguistic selection and microservices.
  Real Qwen context compatibility and full browser/model E2E remain pending.

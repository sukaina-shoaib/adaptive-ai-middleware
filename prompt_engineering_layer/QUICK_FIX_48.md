# Final 4.8 quick fix

Based on Final47 Tested. Original adapter, API, database, and SDTC contract retained.

- Remove duplicate predecessor references only when they are not actual supplied sources.
- Merge complete groups within a validated dependency component, retaining their generated instructions. Independent groups still require model-based splitting when necessary.
- Reinforce selected-output coverage during model repair. Strict validation remains enabled.

Run `python -m pytest -q` from this directory. 113 local tests passed, including five new regression tests with simulated model outputs. Actual Qwen GPU inference is not verified. A wrong model-inferred dependency can still cause a semantically wrong grouping; the software does not infer or overwrite dependencies.

Kaggle: extract into a separate directory, stop only the old PE process, start main.py using the existing PE virtual environment and environment variables. Use port 8080 and the existing API key. Test before replacing GitHub files.

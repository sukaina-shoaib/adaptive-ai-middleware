# Neural-guided AST/ADT experimental release

**What changed:** PDF/PPTX model-ready selection now automatically attempts MiniLM semantic candidate retrieval followed by two-direction DeBERTa NLI checks for eligible exact-page prose lines. AST/ADT Tree/Map still performs factoring. All originals, OCR, images, code, numbers, uppercase acronyms and page references are protected by strict exclusions and preservation exports.

**Windows:** run START_WINDOWS.cmd once, stop it, then run INSTALL_NEURAL_WINDOWS.cmd. Restart START_WINDOWS.cmd. Model weights download at first load and are **not bundled**. The installer can be large and needs Internet/storage.

**Important:** This is a conservative experiment. On unavailable models, too many candidates, or rejected groups, use deterministic AST/ADT candidate. The neural path has NOT been performance/quality-verified against the large PDF in an actual model environment. NLI is not a proof of semantic preservation. Report measured results only.

**Note:** The live Model Routing payload uses Job.model_ready(), the same output shown on the UI and in /v1/jobs/{id}/dispatch?mode=safe. Do not count ADT dictionary, gzip, or image bytes as tokens.

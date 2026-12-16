
# Askly Model Routing and Parallel Dispatch

## Purpose

These microservices receive optimized or compressed prompt
groups, select suitable AI models and execute independent
groups concurrently while preserving dependencies.

## Installation

pip install -r requirements_model_layers.txt

## Environment Variables

GROQ_API_KEY
GEMINI_API_KEY
CLOUDFLARE_ACCOUNT_ID
CLOUDFLARE_API_TOKEN

Never store actual credentials in source code.

## Model Selection

- Code: Groq GPT-OSS 120B
- Text: Gemini 3.5 Flash Lite
- Image: Cloudflare FLUX.1 Schnell
- Diagram: Groq GPT-OSS 120B
- Chart: Gemini 3.5 Flash Lite

Compatible atomic groups remain together.

## Start Model Routing

python -m uvicorn model_routing_layer.api:app --port 8003

Endpoint: POST /v1/route

Health: GET /health

## Start Parallel Dispatch

python -m uvicorn parallel_dispatch_layer.api:app --port 8004

Endpoint: POST /v1/dispatch

Health: GET /health

## Input Contract

The routing layer accepts contract version 3.0.

Required packet fields:

- contract_version
- compression_units

Each compression unit contains:

- unit_id
- prompt
- output_types or output_type
- atomic
- dependencies

The routing layer adds a route containing the provider
and model while preserving the remaining packet metadata.

The routed packet is passed to the dispatch endpoint.

## Dispatch Output

- request_id
- results
- seconds

Each result contains:

- unit_id
- route
- status
- output, when successful
- seconds, when available

Possible statuses:

- completed
- failed
- blocked

## Parallel Execution

Independent groups execute concurrently.
Dependent groups wait only for their own dependencies.
The default maximum concurrency is three requests per dispatch.
Unknown and cyclic dependencies are rejected.
Failed groups block their dependents without stopping
unrelated groups.

## SDTC Integration

Prompt Optimization -> SDTC -> Model Routing -> Parallel Dispatch

SDTC endpoint:
POST http://localhost:8002/v1/compress/packet

Pass the compression_input field returned by SDTC
to the Model Routing endpoint.

Pass the routed packet to Parallel Dispatch.

## Benchmark

benchmarks/model_layers_evaluate.py supports comparison of optimized
prompts with and without SDTC compression.

Both branches use the same model routing decisions.

## Testing

python -m pytest test_model_layers.py -v

## Current Limitations

- Diagram output is Mermaid source.
- Chart output is structured text or JSON.
- Visual rendering is handled by the frontend.
- Image-based dependencies require a vision adapter.
- Mixed image and text atomic groups are not supported.
- Cloudflare image generation does not report text token usage.
- Full pipeline integration requires separate verification.

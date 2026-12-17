# Askly Gateway POC
Copy api_gateway and frontend into the repository root. Existing services remain unchanged.

## Run locally
From api_gateway: `python -m pip install -r requirements.txt`, then `python -m pytest -q`.
Start the three real services separately in their own working directories/environments: Input 8000, Intent 8001, PE 8080. PE requires its existing GPU environment and PE_SERVICE_KEY. Set the same PE_SERVICE_KEY in the gateway terminal; ASKLY_SERVICE_KEY must match Input. Optional INPUT_URL, INTENT_URL, PE_URL override loopback URLs. Do not commit secrets.
Run `python -m uvicorn main:app --host 127.0.0.1 --port 8090` from api_gateway. Open http://127.0.0.1:8090. The browser uses same-origin API calls. Gateway health is not model readiness.

## Mock testing
Tests use injected mock services, not trained models. They cover pause/resume, duplicate confirmation, ownership, clarification, validation and preservation of compression handoff. No real inference or browser E2E was performed.

## Design
APIGateway handles HTTP, Orchestrator controls stages, ServiceClient reuses an async HTTP client, SessionManager stores RequestContext. Input receives multipart and service key plus browser owner ID. Intent receives only text. PE receives selected types, styles, attachment metadata and ML suggestions. Actual files remain in Input storage. Full PE response stays in memory for future SDTC integration. Clarification runs Input and Intent again, then asks for selection again. Spelling is always requested for new prompts and clarifications; corrected text is the default on confirmation. Timings measure service round trips, not user wait.

## Limitations
Local single-process POC only. Anonymous cookie ownership is not account authentication; do not expose publicly. Active pipeline sessions expire after one hour and disappear on restart. Chat transcripts persist separately in chat_history.sqlite3 (override ASKLY_CHAT_DB). Reopened chats display saved messages and accept new independent requests; they do not restore pending pipeline state or pass prior turns to Qwen. History is scoped to a browser cookie lasting 30 days, not an account. History saves after successful stages; failed submissions may not be saved. No durable queue, retry guarantees, distributed locking or full load tests. Uploads use spooled files but HTTPX file reads can block the event loop; production needs streaming/backpressure and ingress limits. Clarification uploads that fail later expire in Input storage. Attachment context compatibility with real Qwen must be tested. No SDTC or final answer generation yet. Remote GPU hosting is not configured. Use an authorized GPU environment for integration, and a permitted hosting platform for a public UI.

## Responsive upgrade
Replace only api_gateway and frontend in the existing repository. Stop Gateway first, then run `python -m uvicorn main:app --port 8090` from api_gateway. Existing dependencies are unchanged. History is stored in chat_history.sqlite3 (or ASKLY_CHAT_DB). Browser identity persists for 30 days; this is not account authentication. History is saved after successful frontend responses, with a 100-chat listing and 200-message snapshot limit. Reopening displays individual messages and permits new requests in the same displayed conversation; it does not restore expired pipeline state or pass old messages as AI context. Attachments are still temporary. Automatic spelling is requested for initial and clarification input, with original text choice at confirmation. No real model changes. Mobile sidebar uses a drawer. Browser voice support varies. Retry failed clarification or selection using existing controls while request is active; initial failed requests may require resubmission. No live progress polling or public deployment security included.

Responsive CSS includes desktop and mobile layouts; physical device testing remains pending. History is local to the gateway filesystem, not durable across ephemeral cloud resets.


## Optional Context Manager V8 integration
See [Context Manager V8 setup and limitations](context_manager_v8/README.md).
Enable it in the gateway with ASKLY_CONTEXT_V8=1 after installing its separate
dependencies and local English NLP resources. No existing microservice changes.

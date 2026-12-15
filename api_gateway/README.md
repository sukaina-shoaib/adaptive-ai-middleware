# Askly Gateway POC
Copy api_gateway and frontend into the repository root. Existing services remain unchanged.

## Run locally
From api_gateway: `python -m pip install -r requirements.txt`, then `python -m pytest -q`.
Start the three real services separately in their own working directories/environments: Input 8000, Intent 8001, PE 8080. PE requires its existing GPU environment and PE_SERVICE_KEY. Set the same PE_SERVICE_KEY in the gateway terminal; ASKLY_SERVICE_KEY must match Input. Optional INPUT_URL, INTENT_URL, PE_URL override loopback URLs. Do not commit secrets.
Run `python -m uvicorn main:app --host 127.0.0.1 --port 8090` from api_gateway. Open http://127.0.0.1:8090. The browser uses same-origin API calls. Gateway health is not model readiness.

## Mock testing
Tests use injected mock services, not trained models. They cover pause/resume, duplicate confirmation, ownership, clarification, validation and preservation of compression handoff. No real inference or browser E2E was performed.

## Design
APIGateway handles HTTP, Orchestrator controls stages, ServiceClient reuses an async HTTP client, SessionManager stores RequestContext. Input receives multipart and service key plus browser owner ID. Intent receives only text. PE receives selected types, styles, attachment metadata and ML suggestions. Actual files remain in Input storage. Full PE response stays in memory for future SDTC integration. Clarification runs Input and Intent again, then asks for selection again. Spelling is optional; original text is the default on confirmation. Timings measure service round trips, not user wait.

## Limitations
Local single-process POC only. Anonymous cookie ownership is not account authentication; do not expose publicly. Sessions expire after one hour of inactivity and disappear on restart. No durable queue, retry guarantees, distributed locking or full load tests. Uploads use spooled files but HTTPX file reads can block the event loop; production needs streaming/backpressure and ingress limits. Clarification uploads that fail later expire in Input storage. Attachment context compatibility with real Qwen must be tested. No SDTC or final answer generation yet. Remote GPU hosting is not configured. Use an authorized GPU environment for integration, and a permitted hosting platform for a public UI.

# Askly frontend — beginner's guide

This frontend is written in plain HTML, CSS and JavaScript. No framework is required. The browser communicates with the API Gateway; the existing backend services perform input processing, intent prediction, prompt engineering, SDTC, model routing and parallel dispatch.

## 1. File structure

| File | Responsibility |
|---|---|
| `index.html` | Page structure: sidebar, chat, prompt form, attachments and Send button. |
| `style.css` | Colors, text, spacing, responsive layout and answer cards. |
| `api.js` | HTTP communication with the API Gateway. |
| `app.js` | User interactions, application state and request workflow. |
| `render.js` | Convert returned data into visible answers, code blocks and token/attachment statistics. |
| `README.md` | Documentation; not executed by the browser. |

## 2. How the files work together

1. `index.html` loads CSS and the three JavaScript files. The scripts use `defer` to execute after the document has been parsed, in the listed order.
2. `app.js` creates one `AsklyApp` object. Its constructor creates an `AsklyAPI` object, resets the conversation state, registers event handlers and draws a simple welcome view without preset prompt buttons.
3. The user enters an instruction and optionally attaches files. Clicking Send (or Enter) calls `send()`. The form submission event is intercepted so the page does not reload.
4. `api.js` sends the text and attachment File objects in a multipart `FormData` request to the gateway.
5. The gateway returns predicted output types. `app.js` displays the choices and lets the user confirm the types and response styles.
6. Continue calls `confirmRequest()`, which sends the selected values to the gateway. With the full comparison backend, the gateway runs the remaining services and model generation automatically. There is no separate Generate button.
7. For background jobs, `waitForResult()` requests the status of the same ID every two seconds. These GET requests do not start additional provider jobs.
8. `render.js` displays the actual result returned by the gateway. When the comparison data contains both answers, it shows Original Prompt Answer and Compressed Prompt Answer, not an optimized-prompt answer. It does not generate answers itself.
9. History methods save and reload visible conversation transcripts when the gateway provides the history API. This is not full conversational context/RAG and does not restore earlier attachments to model input.

## 3. Important methods to explain

### api.js — AsklyAPI

- `request()`: prepares JSON or multipart requests, calls fetch(), checks response errors, then returns the parsed JSON.
- `connect()`: supports the private demo link and older local gateways. No provider secret is stored in front-end code.
- `form()` / `start()`: send the prompt and all selected attachments.
- `confirm()`: send selected output types, response styles and prompt choice.
- `clarify()`: continue an existing request with additional information.
- `status()`: retrieve the current stage without resubmitting the prompt.
- `chats()`, `chat()`, `saveChat()`, `deleteChat()`: conversation history.

### app.js — AsklyApp

- `constructor()`, `initialize()`: configure the app and connect it to the gateway.
- `bindEvents()`: connect buttons and keyboard actions to functions.
- `updateControls()`, `setBusy()`: prevent duplicate submissions and show the correct enabled/disabled states.
- `addFiles()`, `renderFiles()`: validate attachments and show removable attachment chips.
- `pastedDocumentType()` / `handlePaste()`: automatically attach valid pasted JSON objects/arrays, long text (1,000+ characters), or multiline text (300+ characters and 6+ nonblank lines). The existing instruction stays in the textbox. These are UI heuristics, not an ML or semantic classifier.
- `addPastedDocument()` / `attachPastedText()`: preserve clipboard text as a real TXT or JSON File object. The Attach text button remains a manual fallback for short documents.
- `restorePastedText()`: use As prompt on a clipboard attachment to move its exact text back into the textbox.
- `send()`, `showSelection()`, `confirmRequest()`: start the request and confirm preferences.
- `waitForResult()`, `handleResponse()`: track backend statuses, handle questions and display completed results.
- `addMessage()`, `addResult()`: append chat messages and delegate result formatting to the renderer.
- History and speech methods: manage saved transcripts and optional browser voice input.

### render.js — presentation helpers

- `element()`: create a DOM element using textContent (rather than executing provider text as HTML).
- `renderMarkdown()`: format supported headings, lists, basic tables, emphasis and fenced code blocks.
- `codeBlock()`: show code with preserved indentation and a copy button.
- `tokenMetrics()`: calculate saved tokens = before − after; show a reduction or increase accurately. A zero result is valid when the compressor retains the text.
- `fileCompressionCard()`: display returned document-level token counts and compression metrics.
- `renderResult()`: assemble prompt, metrics, attachment summaries and the original/compressed response panels.

## 4. What is and is not in the frontend

- Uses two classes for separation of responsibilities: AsklyApp manages the user interface; AsklyAPI handles network communication. The app contains an instance of AsklyAPI (composition).
- SDTC, AST/ADT, MiniLM, DeBERTa, the intent classifier, Qwen, routing and provider calls remain backend responsibilities.
- SDTC metrics sum the reported optimized-to-compressed prompt counts and compatible completed attachment text counts. Prompt and document components remain visible. Failed, missing and non-text measurements are excluded and disclosed. Individual files are available under attachment compression details: extracted/model-ready tokens, saved tokens, percentage, original file bytes, actual compressed lightweight ZIP bytes and AST/ADT token savings. The ZIP size is measured via SDTC’s existing slim-export service; missing sizes are not estimated. The provider-level aggregate is not shown; individual provider usage remains in each answer. Token display is not token compression: the UI reads returned counts and shows measured differences.
- All model outputs and compression results depend on the running backend. A legacy gateway that stops at compression review will need its comparison integration to generate answers automatically.
- Long or structured pasted content attaches automatically; short text stays in the prompt unless the user selects Attach text. As prompt reverses an automatic attachment. The user can still select physical files. Actual file classification, compression and use in model requests must be implemented by the gateway/services.
- For real inference, launch the full integrated Kaggle services and open the gateway's current demo link. Keep API credentials server-side. Do not expose a legacy unauthenticated gateway publicly.

## 5. Verification

The automatic clipboard handling changes only the frontend. Offline tests cover request contracts, access-link handling, status polling, basic safe Markdown rendering, code blocks, attachment metrics, correct increase/zero display and two-answer rendering. Live browser, Kaggle and provider tests are still necessary for end-to-end verification.

---

# Earlier gateway POC documentation

The original notes below describe the earlier gateway POC, not the complete routing/dispatch comparison integration.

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

V4: compact welcome cards, independent scrollable chat row, bounded composer and short-screen layout.


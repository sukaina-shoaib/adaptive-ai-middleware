/*
 * AsklyAPI
 * Responsibility: communicate with the existing API Gateway.
 * No UI rendering, ML logic, compression or provider keys belong here.
 */
// This class has one responsibility: talk to the backend through HTTP.
class AsklyAPI {
  // Shared method for every API call. async/await waits for the server without blocking the browser.
  async request(path, method = 'GET', body) {
    // Send the browser's session cookie to our own gateway; do not cache changing request status.
    const options = { method, credentials: 'same-origin', cache: 'no-store' };
    // Keep status polling responsive if the public tunnel disconnects.
    if (method === 'GET' && typeof AbortSignal.timeout === 'function') options.signal = AbortSignal.timeout(20000);
    // FormData is used for uploaded files. Other request bodies are converted to JSON.
    if (body instanceof FormData) {
      options.body = body; // The browser sets the multipart boundary.
    } else if (body !== undefined) {
      options.headers = { 'Content-Type': 'application/json' };
      options.body = JSON.stringify(body);
    }

    // fetch() sends the actual HTTP request to the gateway, not to an AI provider.
    const response = await fetch(path, options);
    // A tunnel or gateway may return an HTML error page instead of JSON. Handle that clearly.
    if (!response.headers.get('content-type')?.includes('application/json')) {
      const error = new Error('Gateway returned HTTP ' + response.status + '. Check the running API Gateway.');
      error.status = response.status;
      throw error;
    }

    // Convert the response into a JavaScript object so the app can read its fields.
    const data = await response.json();
    // HTTP errors are thrown so app.js can display the error rather than a fake answer.
    if (!response.ok) {
      const error = new Error(typeof data.detail === 'string' ? data.detail : 'Request failed (HTTP ' + response.status + ').');
      error.status = response.status;
      throw error;
    }
    return data;
  }

  // Newer Kaggle demos use a private link. The original gateway has no access endpoint.
  async connect() {
    // Read the private-link token locally. The server will exchange it for a browser cookie.
    const token = new URLSearchParams(location.hash.slice(1)).get('access');
    if (token) {
      // Remove the token from the visible address once it has been read.
      history.replaceState(null, '', location.pathname + location.search);
      await this.request('/api/demo/access', 'POST', { token });
      return;
    }
    // If no token was supplied, check the existing cookie. Older local gateways may lack this route.
    try {
      await this.request('/api/demo/access');
    } catch (error) {
      if (error.status === 404 || error.status === 405) return;
      if (error.status === 401) throw new Error('Open the latest private Askly link from Kaggle.');
      throw error;
    }
  }

  // Create a multipart form containing the instruction and actual uploaded File objects.
  form(prompt, files) {
    const body = new FormData();
    body.append('prompt', prompt);
    files.forEach(file => body.append('files', file));
    return body;
  }

  // Begin input processing and intent detection. The gateway returns the request/session IDs.
  start(prompt, files, sessionId) {
    const body = this.form(prompt, files);
    body.append('spelling_correction', 'true');
    // Keep using the active pipeline session when available. This is not full AI conversation memory.
    if (sessionId) body.append('session_id', sessionId);
    return this.request('/api/requests', 'POST', body);
  }

  // After Continue, send the selected outputs/styles and original-vs-corrected choice.
  confirm(id, types, styles, promptChoice) {
    return this.request('/api/requests/' + encodeURIComponent(id) + '/confirm', 'POST', {
      selected_output_types: types,
      styles,
      prompt_choice: promptChoice
    });
  }

  // Submit extra information if the backend asks a clarification question.
  clarify(id, prompt, files) {
    return this.request('/api/requests/' + encodeURIComponent(id) + '/clarify', 'POST', this.form(prompt, files));
  }

  // Poll an existing request using GET. It does not start another generation job.
  status(id) {
    return this.request('/api/requests/' + encodeURIComponent(id));
  }

  // History endpoints: list, open, save and delete stored conversations.
  chats() { return this.request('/api/chats'); }
  chat(id) { return this.request('/api/chats/' + encodeURIComponent(id)); }
  saveChat(id, title, messages) { return this.request('/api/chats/' + encodeURIComponent(id), 'PUT', { title, messages }); }
  deleteChat(id) { return this.request('/api/chats/' + encodeURIComponent(id), 'DELETE'); }
}

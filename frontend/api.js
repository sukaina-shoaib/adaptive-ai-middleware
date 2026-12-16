/*
 * AsklyAPI
 * Responsibility: communicate with the existing API Gateway.
 * No UI rendering, ML logic, compression or provider keys belong here.
 */
class AsklyAPI {
  async request(path, method = 'GET', body) {
    const options = { method, credentials: 'same-origin', cache: 'no-store' };
    // Keep status polling responsive if the public tunnel disconnects.
    if (method === 'GET' && typeof AbortSignal.timeout === 'function') options.signal = AbortSignal.timeout(20000);
    if (body instanceof FormData) {
      options.body = body; // The browser sets the multipart boundary.
    } else if (body !== undefined) {
      options.headers = { 'Content-Type': 'application/json' };
      options.body = JSON.stringify(body);
    }

    const response = await fetch(path, options);
    if (!response.headers.get('content-type')?.includes('application/json')) {
      const error = new Error('Gateway returned HTTP ' + response.status + '. Check the running API Gateway.');
      error.status = response.status;
      throw error;
    }

    const data = await response.json();
    if (!response.ok) {
      const error = new Error(typeof data.detail === 'string' ? data.detail : 'Request failed (HTTP ' + response.status + ').');
      error.status = response.status;
      throw error;
    }
    return data;
  }

  // Newer Kaggle demos use a private link. The original gateway has no access endpoint.
  async connect() {
    const token = new URLSearchParams(location.hash.slice(1)).get('access');
    if (token) {
      history.replaceState(null, '', location.pathname + location.search);
      await this.request('/api/demo/access', 'POST', { token });
      return;
    }
    try {
      await this.request('/api/demo/access');
    } catch (error) {
      if (error.status === 404 || error.status === 405) return;
      if (error.status === 401) throw new Error('Open the latest private Askly link from Kaggle.');
      throw error;
    }
  }

  form(prompt, files) {
    const body = new FormData();
    body.append('prompt', prompt);
    files.forEach(file => body.append('files', file));
    return body;
  }

  start(prompt, files, sessionId) {
    const body = this.form(prompt, files);
    body.append('spelling_correction', 'true');
    if (sessionId) body.append('session_id', sessionId);
    return this.request('/api/requests', 'POST', body);
  }

  confirm(id, types, styles, promptChoice) {
    return this.request('/api/requests/' + encodeURIComponent(id) + '/confirm', 'POST', {
      selected_output_types: types,
      styles,
      prompt_choice: promptChoice
    });
  }

  clarify(id, prompt, files) {
    return this.request('/api/requests/' + encodeURIComponent(id) + '/clarify', 'POST', this.form(prompt, files));
  }

  status(id) {
    return this.request('/api/requests/' + encodeURIComponent(id));
  }

  chats() { return this.request('/api/chats'); }
  chat(id) { return this.request('/api/chats/' + encodeURIComponent(id)); }
  saveChat(id, title, messages) { return this.request('/api/chats/' + encodeURIComponent(id), 'PUT', { title, messages }); }
  deleteChat(id) { return this.request('/api/chats/' + encodeURIComponent(id), 'DELETE'); }
}

/*
 * AsklyApp
 * Responsibility: handle user actions and connect the view to AsklyAPI.
 * AI inference, compression and routing stay in the backend.
 */
// Short helper: $('prompt') is the same as document.getElementById('prompt').
const $ = id => document.getElementById(id);
// Labels for the five supported output types, matching the gateway contract.
const OUTPUT_TYPES = {
  text: 'Written explanation', code: 'Programming code', diagram: 'Flowcharts and UML',
  image: 'Generated visuals', chart: 'Data visualization'
};
// Response styles accepted by Prompt Engineering.
const STYLES = {
  default: 'Natural response', academic: 'Formal and academic', quick: 'Brief and direct',
  examples: 'Example based', structured: 'Organized sections', beginner: 'Easy to understand',
  detailed: 'In-depth explanation', step_by_step: 'Sequential explanation'
};
// Match the gateway and SDTC limits before starting uploads.
const MAX_FILES = 5;
const MAX_FILE_BYTES = 50 * 1024 ** 2; // SDTC file limit
const MAX_TOTAL_BYTES = 100 * 1024 ** 2; // SDTC batch limit
const MAX_PROMPT_LENGTH = 24000; // Current gateway limit
// UI-only paste detection thresholds. These do not perform semantic compression.
const DOCUMENT_PASTE_LENGTH = 1000;
const DOCUMENT_PASTE_MIN_LINES = 6;
const DOCUMENT_PASTE_MIN_MULTILINE_LENGTH = 300;
const READY_NOTICE = 'Up to 5 attachments · 50 MiB per file · 100 MiB combined';

// Main UI controller: connects user events, API calls and rendering helpers.
class AsklyApp {
  // Called once when the page loads. Create the API object, set initial state and connect controls.
  constructor() {
    // Composition: the app uses an object of AsklyAPI instead of mixing HTTP with UI code.
    this.api = new AsklyAPI();
    // The connection and busy flags decide when controls may be used.
    this.connected = false;
    this.busy = false;
    this.clearConversation();
    this.bindEvents();
    this.showWelcome();
  }

  // 1. Keep the visible conversation state in one place.
  clearConversation() {
    // sessionId groups live requests; requestId identifies one job; chatId identifies stored history.
    this.sessionId = null;
    this.requestId = null;
    this.chatId = null;
    this.title = 'New chat';
    // UI stage tracks idle, awaiting selection or clarification.
    this.stage = 'idle';
    this.messages = [];
    this.files = [];
    // Track generated clipboard attachments so their content can be moved back to the prompt.
    this.pastedFiles = new WeakSet();
    this.pasteNumber = 0;
  }

  // Connect to the gateway and load stored conversations; leave Send disabled on access failure.
  async initialize() {
    try {
      await this.api.connect();
      this.connected = true;
      this.setStatus('Ready');
      this.notice(READY_NOTICE);
      await this.loadHistory();
    } catch (error) {
      this.setStatus('Access unavailable');
      this.notice(error.message, true);
    } finally {
      this.updateControls();
    }
  }

  // Connect each button, form and input in index.html to its JavaScript handler.
  bindEvents() {
    $('composer').onsubmit = event => {
      // Stop normal form submission from reloading the browser; use our asynchronous send method.
      event.preventDefault();
      this.send();
    };
    $('prompt').onkeydown = event => {
      // Enter sends the prompt, Shift+Enter inserts a new line, and IME composition is respected.
      if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        this.send();
      }
    };
    $('prompt').oninput = () => this.updateControls();
    // A document pasted from the clipboard becomes an attachment automatically.
    $('prompt').onpaste = event => this.handlePaste(event);
    // File picker gives a FileList. Convert it to an array and validate it.
    $('upload').onchange = event => {
      this.addFiles([...event.target.files]);
      event.target.value = '';
    };
    $('paste-file').onclick = () => this.attachPastedText();
    $('new').onclick = () => this.newChat();
    $('menu').onclick = () => document.body.classList.toggle('sidebar-open');
    $('overlay').onclick = () => document.body.classList.remove('sidebar-open');
    $('mic').onclick = () => this.speak();
    // Toggle the CSS theme, and remember the choice locally in the browser.
    $('theme').onclick = () => {
      const dark = document.body.classList.toggle('dark');
      localStorage.setItem('askly-theme', dark ? 'dark' : 'light');
    };
    document.body.classList.toggle('dark', localStorage.getItem('askly-theme') === 'dark');
  }

  // Header status and composer notice are separate so errors do not disappear.
  setStatus(text) { $('status').textContent = text; }
  notice(text, isError = false) {
    $('notice').textContent = text;
    $('notice').classList.toggle('error', isError);
  }
  // Block duplicate submissions while processing or while output selection is required.
  updateControls() {
    const disabled = !this.connected || this.busy;
    $('send').disabled = disabled || this.stage === 'selection' || (!$('prompt').value.trim() && !this.files.length);
    $('prompt').disabled = disabled;
    $('new').disabled = disabled;
    $('upload').disabled = disabled;
    $('paste-file').disabled = disabled || !$('prompt').value.trim();
    $('mic').disabled = disabled;
    $('chat').setAttribute('aria-busy', String(this.busy));
  }
  // Whenever a request starts or finishes, update all controls together.
  setBusy(value) {
    this.busy = value;
    this.updateControls();
  }
  scrollToEnd() { $('chat').scrollTop = $('chat').scrollHeight; }

  // 2. Attachments: the existing multipart API receives actual File objects.
  // Validate the file count, individual file sizes, combined size, and unsupported types.
  addFiles(files) {
    if (this.busy) return false;
    const updated = [...this.files, ...files];
    if (updated.length > MAX_FILES || updated.reduce((n, file) => n + file.size, 0) > MAX_TOTAL_BYTES) {
      this.notice('Maximum 5 attachments and 100 MiB combined.', true);
      return false;
    }
    if (files.some(file => !file.size || file.size > MAX_FILE_BYTES || file.type.startsWith('video/') || /\.(exe|zip|rar|mp4|mov|avi|mkv|webm)$/i.test(file.name))) {
      this.notice('Choose supported, non-empty files up to 50 MiB each.', true);
      return false;
    }
    // Only accepted files enter the attachment queue; no upload happens yet.
    this.files = updated;
    this.renderFiles();
    this.notice(READY_NOTICE);
    return true;
  }

  // Classify pasted content for the interface, not for SDTC or the intent model.
  // Valid JSON objects/arrays keep their structure. Long or multiline text becomes TXT.
  pastedDocumentType(text) {
    const trimmed = text.trim();
    if (!trimmed) return null;

    // Only parse text that could be a JSON object or array.
    if (trimmed.startsWith('{') || trimmed.startsWith('[')) {
      try {
        const value = JSON.parse(trimmed);
        if (value !== null && typeof value === 'object') return 'json';
      } catch {
        // Ordinary text with braces is still eligible for the length check.
      }
    }

    const lines = trimmed.split(/\r?\n/).filter(line => line.trim()).length;
    if (trimmed.length >= DOCUMENT_PASTE_LENGTH ||
        (trimmed.length >= DOCUMENT_PASTE_MIN_MULTILINE_LENGTH &&
         lines >= DOCUMENT_PASTE_MIN_LINES)) {
      return 'txt';
    }
    return null;
  }

  // Store the exact clipboard text as a browser File without changing its contents.
  addPastedDocument(text, type = 'txt') {
    if (!text.trim()) return false;
    const number = this.pasteNumber + 1;
    const name = 'pasted-document' + (number > 1 ? '-' + number : '') + '.' + type;
    const file = new File([text], name, {
      type: type === 'json' ? 'application/json' : 'text/plain'
    });
    this.pastedFiles.add(file);
    if (!this.addFiles([file])) {
      this.pastedFiles.delete(file);
      return false;
    }
    this.pasteNumber = number;
    return true;
  }

  // Read only the clipboard paste. Existing instructions in the text box stay untouched.
  handlePaste(event) {
    if (!this.connected || this.busy) return;
    const text = event.clipboardData?.getData('text/plain') || '';
    const type = this.pastedDocumentType(text);
    if (!type) return; // Short ordinary prompts paste normally.
    if (this.addPastedDocument(text, type)) {
      // Stop default insertion only after the attachment is successfully added.
      event.preventDefault();
      this.notice('Document attached automatically. Enter your instruction, or use As prompt to undo.');
    }
  }

  // Manual fallback for short or ambiguous document text.
  attachPastedText() {
    const text = $('prompt').value;
    if (this.addPastedDocument(text, this.pastedDocumentType(text) || 'txt')) {
      $('prompt').value = '';
      this.notice('Text attached as a document. Enter what you want Askly to do with it.');
      this.updateControls();
      $('prompt').focus();
    }
  }

  // Undo automatic attachment without losing the original pasted content or existing draft.
  async restorePastedText(file) {
    if (this.busy || !this.files.includes(file)) return;
    const text = await file.text();
    if (this.busy || !this.files.includes(file)) return;
    const prompt = $('prompt');
    prompt.value += (prompt.value ? '\n\n' : '') + text;
    this.files.splice(this.files.indexOf(file), 1);
    this.renderFiles();
    this.notice('Text moved back to the prompt.');
    prompt.focus();
  }

  // Display selected attachments with individual remove buttons.
  renderFiles() {
    $('files').replaceChildren();
    this.files.forEach((file, index) => {
      const chip = element('span', null, 'chip');
      chip.append(element('span', file.name + ' · ' + (file.size / 1024).toFixed(1) + ' KB'));
      const remove = element('button', '×');
      remove.type = 'button';
      remove.setAttribute('aria-label', 'Remove ' + file.name);
      remove.onclick = () => {
        if (this.busy) return;
        this.files.splice(index, 1);
        this.renderFiles();
      };
      // Clipboard documents can be returned to the prompt if the auto detection was wrong.
      if (this.pastedFiles.has(file)) {
        const restore = element('button', 'As prompt');
        restore.type = 'button';
        restore.setAttribute('aria-label', 'Use ' + file.name + ' as prompt');
        restore.onclick = () => this.restorePastedText(file);
        chip.append(restore);
      }
      chip.append(remove);
      $('files').append(chip);
    });
    this.updateControls();
  }

  // 3. Send prompt, receive predicted output types, then confirm preferences.
  // First pipeline step: collect the instruction and files, then call the appropriate gateway endpoint.
  async send() {
    if (!this.connected || this.busy) return;
    if (this.stage === 'selection') {
      this.notice('Confirm the output types and response styles first.', true);
      return;
    }
    // Read the current input and make a copy of queued files before the asynchronous call.
    const prompt = $('prompt').value.trim();
    const files = [...this.files];
    if (!prompt && !files.length) return;
    if (prompt.length > MAX_PROMPT_LENGTH) {
      this.notice('This text exceeds the prompt limit. Use Attach text, then enter a short instruction.', true);
      return;
    }
    this.setBusy(true);
    this.setStatus('Processing input…');
    this.notice('Processing your request…');
    const progress = this.progress('Processing input…');
    try {
      // Allocate a stable conversation ID before the first request.
      // A separate chat receives a new ID; reopening a chat keeps its original ID.
      if (!this.chatId) this.chatId = crypto.randomUUID();
      // A clarification continues an existing request. Otherwise start a new pipeline request.
      const data = this.stage === 'clarify'
        ? await this.api.clarify(this.requestId, prompt, files)
        : await this.api.start(prompt, files, this.chatId);
      progress.remove();
      this.addMessage(prompt + (files.length ? '\nAttachments: ' + files.map(file => file.name).join(', ') : ''), true);
      // IDs come from the gateway, not from randomly selected models or fake data.
      this.sessionId = data.session_id || this.sessionId;
      this.requestId = data.request_id || this.requestId;
      $('prompt').value = '';
      this.files = [];
      this.renderFiles();
      // Examine the response status to decide whether to show choices, clarify or render results.
      await this.handleResponse(data);
      await this.saveHistory();
    } catch (error) {
      progress.remove();
      this.setStatus('Request failed');
      this.notice(error.message, true);
    } finally {
      this.setBusy(false);
    }
  }

  // Reuse the same checkbox-grid function for output types and response styles.
  renderChoices(panel, title, options, selected) {
    panel.append(element('h3', title));
    const grid = element('div', null, 'choices');
    for (const [key, explanation] of Object.entries(options)) {
      const label = element('label', null, 'choice');
      const input = document.createElement('input');
      input.type = 'checkbox';
      input.value = key;
      input.checked = selected.includes(key);
      const words = key.replaceAll('_', ' ');
      const name = key === 'step_by_step' ? 'Step-by-step' : words[0].toUpperCase() + words.slice(1);
      const text = element('span');
      text.append(element('strong', name), element('small', explanation));
      label.append(input, text);
      grid.append(label);
    }
    panel.append(grid);
    return grid;
  }

  // The intent model's returned suggestions determine which output types are checked.
  showSelection(data) {
    const message = this.messageContainer();
    const panel = element('section', null, 'selection');
    panel.append(element('strong', 'Confirm the suggested output types'));
    // Prefer the corrected text, but let the user choose the original wording.
    let promptChoice = 'corrected';
    if (data.original_text !== data.corrected_text && data.corrected_text) {
      const correction = element('label', null, 'correction');
      const check = document.createElement('input');
      check.type = 'checkbox';
      check.checked = true;
      check.onchange = () => { promptChoice = check.checked ? 'corrected' : 'original'; };
      correction.append(check, document.createTextNode(' Use corrected prompt: ' + data.corrected_text));
      panel.append(correction);
    }
    // Normalize the backend's labels to lowercase to match the UI checkbox values.
    const predicted = (data.predicted_output_types || []).map(value => String(value).toLowerCase());
    const typesGrid = this.renderChoices(panel, 'Output types', OUTPUT_TYPES, predicted);
    const stylesGrid = this.renderChoices(panel, 'Response styles', STYLES, ['default']);
    // Default means no extra preference, so it is exclusive of other styles.
    stylesGrid.addEventListener('change', event => {
      const defaultBox = stylesGrid.querySelector('input[value="default"]');
      if (event.target === defaultBox && defaultBox.checked) {
        stylesGrid.querySelectorAll('input:not([value="default"])').forEach(box => { box.checked = false; });
      } else if (event.target.checked) {
        defaultBox.checked = false;
      }
    });
    const errorText = element('p', '', 'selection-error');
    const button = element('button', 'Continue', 'primary');
    button.type = 'button';
    panel.append(errorText, button);
    message.append(panel);
    button.onclick = async () => {
      if (this.busy) return;
      // Read checked checkbox values before confirming the request.
      const selected = grid => [...grid.querySelectorAll('input:checked')].map(input => input.value);
      const types = selected(typesGrid);
      const styles = selected(stylesGrid);
      if (!types.length || !styles.length) {
        errorText.textContent = 'Choose at least one output type and one response style.';
        return;
      }
      errorText.textContent = '';
      await this.confirmRequest(panel, button, types, styles, promptChoice);
    };
    this.scrollToEnd();
  }

  // Continue triggers PE, SDTC, routing and dispatch through the existing gateway.
  async confirmRequest(panel, button, types, styles, promptChoice) {
    this.setBusy(true);
    button.disabled = true;
    panel.querySelectorAll('input').forEach(input => { input.disabled = true; });
    this.setStatus('Optimizing prompt…');
    this.notice('Generating automatically. No additional button is required.');
    const progress = this.progress('Optimizing prompt…');
    try {
      // The frontend sends the selections only. The backend controls which AI model is called.
      const data = await this.api.confirm(this.requestId, types, styles, promptChoice);
      await this.handleResponse(data, progress);
      await this.saveHistory();
    } catch (error) {
      progress.remove();
      this.setStatus('Request failed');
      this.notice(error.message, true);
      button.disabled = false;
      panel.querySelectorAll('input').forEach(input => { input.disabled = false; });
    } finally {
      progress.remove();
      this.setBusy(false);
    }
  }

  // 4. Track real background stages. Polling never resubmits a provider request.
  // Long-running jobs are followed using GET requests, not by clicking Generate repeatedly.
  async waitForResult(data, progress) {
    const stages = {
      processing: 'Processing input…', optimizing: 'Optimizing prompt…',
      compressing: 'Compressing and validating…', generating: 'Generating model responses…'
    };
    // Stop after a bounded wait or repeated connection failures instead of polling forever.
    let failures = 0;
    const deadline = Date.now() + 30 * 60 * 1000;
    while (stages[data.status] || data.status === 'ready_for_compression') {
      if (Date.now() >= deadline) throw new Error('The request is still running. Check the Kaggle gateway log.');
      const label = stages[data.status] || 'Preparing compression…';
      this.setStatus(label);
      if (progress) progress.querySelector('.progress-text').textContent = label;
      // Wait two seconds between status checks to avoid flooding the gateway.
      await new Promise(resolve => setTimeout(resolve, 2000));
      try {
        // Ask for this same request's latest status. Never send the original prompt again here.
        data = await this.api.status(this.requestId);
        failures = 0;
      } catch (error) {
        if (error.status === 401 || error.status === 404 || ++failures >= 5) throw error;
      }
    }
    return data;
  }

  // Decide what to display from the status returned by the backend.
  async handleResponse(data, progress) {
    // A legacy gateway may finish at ready_for_compression. Only poll if a background job was started.
    if (['processing', 'optimizing', 'compressing', 'generating'].includes(data.status)) {
      data = await this.waitForResult(data, progress);
    }
    if (progress) progress.remove();
    // Case 1: intent prediction is ready; wait for user confirmation.
    if (data.status === 'awaiting_selection') {
      this.stage = 'selection';
      this.setStatus('Choose output types and styles');
      this.notice('Review the suggested output types.');
      this.showSelection(data);
    // Case 2: a follow-up question is required; let the user type the clarification.
    } else if (data.status === 'clarify') {
      this.stage = 'clarify';
      this.setStatus('More information needed');
      this.addMessage(data.question || data.message || 'Please provide more information.');
      this.notice('Enter your clarification.');
    // Case 3: show a completed, partial, file-only or failed result.
    } else {
      this.stage = 'idle';
      const labels = {
        completed: 'Completed', partial: 'Partial result', failed: 'Request failed',
        attachments_compressed: 'File compression completed', ready_for_compression: 'Prompt optimized',
        compression_review_required: 'Review required'
      };
      this.setStatus(labels[data.status] || 'Request finished');
      this.notice(data.status === 'failed' ? 'Check the returned error.' : READY_NOTICE, data.status === 'failed');
      this.addResult(data);
    }
    this.scrollToEnd();
  }

  // 5. Render messages and results using the separate rendering utilities.
  // Copy the welcome HTML template into the chat area.
  showWelcome() {
    $('chat').replaceChildren($('welcome-template').content.cloneNode(true));
  }

  // Create a new conversation bubble; user and Askly bubbles have different styling.
  messageContainer(user = false) {
    $('welcome')?.remove();
    const box = element('div', null, 'message' + (user ? ' user' : ''));
    if (!user) box.append(element('span', 'Askly', 'author'));
    $('chat').append(box);
    return box;
  }
  // Display a plain message and optionally record it in conversation history.
  addMessage(text, user = false, save = true) {
    const box = this.messageContainer(user);
    box.append(element('p', text || '', 'message-text'));
    if (save) {
      this.messages.push({ text, user, kind: 'message' });
      if (user && this.title === 'New chat') this.title = text.slice(0, 100);
    }
    this.scrollToEnd();
  }
  // Delegate formatting and metric cards to renderResult() in render.js.
  addResult(data, save = true) {
    const box = this.messageContainer();
    box.append(renderResult(data));
    if (save) this.messages.push({ kind: 'result', user: false, text: data.message || 'Askly result', data: this.historyResult(data) });
    this.scrollToEnd();
  }
  // Real status text plus a spinner. This is not a fabricated progress percentage.
  progress(label) {
    $('welcome')?.remove();
    const box = element('div', null, 'progress');
    box.setAttribute('role', 'status');
    box.append(element('span', '', 'spinner'), element('span', label, 'progress-text'));
    $('chat').append(box);
    this.scrollToEnd();
    return box;
  }

  // 6. Save display history; attachment retrieval and model context are backend features.
  // Select the data needed to reopen a result later; large image data is omitted.
  historyResult(data) {
    const result = {
      original_text: data.original_text, optimized_prompt: data.optimized_prompt,
      compressed_prompt: data.compressed_prompt, compression_metrics: data.compression_metrics,
      attachment_results: data.attachment_results, comparison: data.comparison,
      context_metrics: data.context_metrics,
      final_response: data.final_response, message: data.message, question: data.question
    };
    // Do not persist large image payloads. History is for readable results and metrics.
    return JSON.parse(JSON.stringify(result, (key, value) => {
      if (key === 'image_base64') return undefined;
      if (key === 'output' && value?.image_base64) return { ...value, image_base64: undefined, image_omitted: true };
      return value;
    }));
  }

  // Persist display history through the gateway, subject to its payload and message limits.
  async saveHistory() {
    if (!this.messages.length) return;
    if (!this.chatId) this.chatId = crypto.randomUUID();
    // The existing gateway limits history to 200 messages and 1 MB.
    const messages = this.messages.slice(-200);
    while (messages.length > 1 && new TextEncoder().encode(JSON.stringify(messages)).length > 800000) messages.shift();
    try {
      await this.api.saveChat(this.chatId, this.title, messages);
      await this.loadHistory();
    } catch (error) {
      this.notice('History not saved: ' + error.message, true);
    }
  }

  // Retrieve saved conversation titles and rebuild the sidebar.
  async loadHistory() {
    try {
      const chats = await this.api.chats();
      $('history').replaceChildren();
      for (const chat of chats) {
        const row = element('div', null, 'history-row' + (chat.id === this.chatId ? ' active' : ''));
        const open = element('button', chat.title, 'chat-open');
        open.type = 'button';
        open.onclick = () => this.openChat(chat.id);
        const rename = element('button', '✎');
        rename.type = 'button';
        rename.setAttribute('aria-label', 'Rename ' + chat.title);
        rename.onclick = () => this.renameChat(chat);
        const remove = element('button', '×');
        remove.type = 'button';
        remove.setAttribute('aria-label', 'Delete ' + chat.title);
        remove.onclick = () => this.deleteChat(chat);
        row.append(open, rename, remove);
        $('history').append(row);
      }
    } catch (error) {
      this.notice('Chat history unavailable: ' + error.message, true);
    }
  }

  // Reset the visible state and start a separate conversation.
  newChat() {
    if (this.busy) return;
    this.clearConversation();
    $('prompt').value = '';
    this.renderFiles();
    this.showWelcome();
    this.setStatus('Ready');
    this.notice(READY_NOTICE);
    document.body.classList.remove('sidebar-open');
    this.loadHistory();
  }
  // Restore display history and the stable chat ID for server-side memory.
  async openChat(id) {
    if (this.busy) return;
    try {
      const chat = await this.api.chat(id);
      this.clearConversation();
      this.chatId = id;
      this.title = chat.title;
      this.messages = chat.messages || [];
      this.renderFiles();
      $('prompt').value = '';
      $('chat').replaceChildren();
      for (const message of this.messages) {
        if (message.kind === 'result' && message.data) this.addResult(message.data, false);
        else this.addMessage(message.text, message.user, false);
      }
      this.updateControls();
      this.setStatus('History opened');
      this.notice('Same conversation context is reused when available.');
      document.body.classList.remove('sidebar-open');
      await this.loadHistory();
    } catch (error) {
      this.notice(error.message, true);
    }
  }
  // Read the saved chat and update only its title.
  async renameChat(chat) {
    if (this.busy) return;
    const title = window.prompt('Conversation name', chat.title)?.trim();
    if (!title) return;
    try {
      const stored = await this.api.chat(chat.id);
      await this.api.saveChat(chat.id, title.slice(0, 120), stored.messages);
      if (this.chatId === chat.id) this.title = title.slice(0, 120);
      await this.loadHistory();
    } catch (error) { this.notice(error.message, true); }
  }
  // Delete a saved conversation after the user's confirmation.
  async deleteChat(chat) {
    if (this.busy || !window.confirm('Delete this conversation?')) return;
    try {
      await this.api.deleteChat(chat.id);
      if (this.chatId === chat.id) this.newChat();
      else await this.loadHistory();
    } catch (error) { this.notice(error.message, true); }
  }

  // Browser speech recognition converts voice to editable text. No additional AI API is called.
  speak() {
    if (this.busy) return;
    const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!Recognition) {
      this.notice('Voice input is not supported by this browser.', true);
      return;
    }
    const recognition = new Recognition();
    recognition.lang = 'en-US';
    recognition.onresult = event => {
      $('prompt').value += ($('prompt').value ? ' ' : '') + event.results[0][0].transcript;
      this.notice('Review your transcript before sending.');
      this.updateControls();
    };
    recognition.onerror = event => this.notice('Microphone: ' + event.error, true);
    recognition.onend = () => this.updateControls();
    try { recognition.start(); $('mic').disabled = true; this.notice('Listening…'); }
    catch (error) { this.notice(error.message, true); }
  }
}

// Entry point: instantiate the controller, then initialize its connection.
const app = new AsklyApp();
app.initialize();


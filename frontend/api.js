// Change demo to false when the gateway implements the documented endpoints.
const config = { demo: false, gateway: '' };
class AsklyAPI {
  async request(path, body) {
    const options = { method: 'POST', body };
    if (!(body instanceof FormData)) { options.headers = {'Content-Type':'application/json'}; options.body = JSON.stringify(body); }
    const response = await fetch(config.gateway + path, options);
    const data = await response.json();
    if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Request failed (' + response.status + ')');
    return data;
  }
  async start(prompt, files, spell, sessionId, chatId) {
    if (config.demo) return { request_id: crypto.randomUUID(), session_id: sessionId || crypto.randomUUID(), predicted_output_types: [], status:'awaiting_selection' };
    const body = new FormData(); body.append('prompt', prompt); body.append('spelling_correction', String(spell));
    if (sessionId) body.append('session_id', sessionId);
    if (chatId) body.append('chat_id', chatId);
    files.forEach(file => body.append('files', file));
    return this.request('/api/requests', body);
  }
  async confirm(id, types, styles, promptChoice) {
    if (config.demo) return {status:'preview', message:'Selections saved in this preview. Connect the gateway to run real Qwen optimization and SDTC.'};
    return this.request('/api/requests/'+encodeURIComponent(id)+'/confirm', {selected_output_types:types, styles, prompt_choice:promptChoice});
  }
  async clarify(id, prompt, files) {
    const body = new FormData(); body.append('prompt',prompt); files.forEach(file=>body.append('files',file));
    return this.request('/api/requests/'+encodeURIComponent(id)+'/clarify',body);
  }
}


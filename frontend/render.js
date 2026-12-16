/*
 * Rendering utilities
 * Responsibility: turn API response data into safe, readable DOM elements.
 * Provider text is never inserted as HTML (prevents script injection).
 */
function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined && text !== null) node.textContent = String(text);
  if (className) node.className = className;
  return node;
}

function appendInline(parent, text) {
  // A small Markdown subset: bold, italic and inline code.
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)/g);
  for (const part of parts) {
    if (part.startsWith('**') && part.endsWith('**')) {
      parent.append(element('strong', part.slice(2, -2)));
    } else if (part.startsWith('`') && part.endsWith('`')) {
      parent.append(element('code', part.slice(1, -1)));
    } else if (part.startsWith('*') && part.endsWith('*')) {
      parent.append(element('em', part.slice(1, -1)));
    } else {
      parent.append(document.createTextNode(part));
    }
  }
}

function codeBlock(language, code, complete) {
  const box = element('div', null, 'code-block');
  const bar = element('div', null, 'code-header');
  bar.append(element('small', language || 'Code'));
  const copy = element('button', 'Copy code');
  copy.type = 'button';
  copy.onclick = async () => {
    try {
      await navigator.clipboard.writeText(code);
      copy.textContent = 'Copied';
      setTimeout(() => { copy.textContent = 'Copy code'; }, 1500);
    } catch {
      copy.textContent = 'Copy unavailable';
    }
  };
  bar.append(copy);
  const pre = element('pre');
  pre.append(element('code', code));
  box.append(bar, pre);
  if (!complete) box.append(element('small', 'The returned code block may be incomplete.', 'note'));
  return box;
}

function markdownTable(rows) {
  const wrapper = element('div', null, 'table-scroll');
  const table = element('table');
  for (let i = 0; i < rows.length; i++) {
    const row = element('tr');
    const cells = rows[i].trim().replace(/^\||\|$/g, '').split('|');
    for (const value of cells) {
      const cell = element(i === 0 ? 'th' : 'td');
      appendInline(cell, value.trim());
      row.append(cell);
    }
    table.append(row);
  }
  wrapper.append(table);
  return wrapper;
}

function renderMarkdown(text) {
  const container = element('div', null, 'markdown');
  const lines = String(text || '').replace(/\r\n/g, '\n').split('\n');
  for (let i = 0; i < lines.length;) {
    const line = lines[i];
    if (!line.trim()) { i++; continue; }

    // Code fences are handled before other Markdown syntax.
    if (/^\s*```/.test(line)) {
      const language = line.trim().slice(3).trim();
      const code = [];
      i++;
      while (i < lines.length && !/^\s*```\s*$/.test(lines[i])) code.push(lines[i++]);
      const complete = i < lines.length;
      if (complete) i++;
      container.append(codeBlock(language, code.join('\n'), complete));
      continue;
    }

    const heading = line.match(/^(#{1,6})\s+(.+)$/);
    if (heading) {
      const node = element('h' + heading[1].length);
      appendInline(node, heading[2]);
      container.append(node);
      i++;
      continue;
    }
    if (/^\s*(---+|\*\*\*+)\s*$/.test(line)) {
      container.append(element('hr')); i++; continue;
    }

    // A Markdown table has a header row followed by a separator row.
    if (line.includes('|') && /^\s*\|?\s*:?-{3,}/.test(lines[i + 1] || '')) {
      const rows = [line];
      i += 2;
      while (i < lines.length && lines[i].trim() && lines[i].includes('|')) rows.push(lines[i++]);
      container.append(markdownTable(rows));
      continue;
    }

    const listMatch = line.match(/^\s*(-|\*|\d+\.)\s+(.+)$/);
    if (listMatch) {
      const ordered = /\d+\./.test(listMatch[1]);
      const list = element(ordered ? 'ol' : 'ul');
      while (i < lines.length) {
        const match = lines[i].match(/^\s*(-|\*|\d+\.)\s+(.+)$/);
        if (!match || /\d+\./.test(match[1]) !== ordered) break;
        const item = element('li');
        appendInline(item, match[2]);
        list.append(item);
        i++;
      }
      container.append(list);
      continue;
    }

    const paragraph = element('p');
    appendInline(paragraph, line);
    container.append(paragraph);
    i++;
  }
  return container;
}

// Compression metrics: use only values received from the API.
function number(value) { return typeof value === 'number' && Number.isFinite(value); }
function formatNumber(value) { return number(value) ? value.toLocaleString() : 'Not reported'; }
function formatSeconds(value) { return number(value) ? value.toFixed(2) + ' s' : 'Not reported'; }
function metric(label, value, tone = '') {
  const card = element('div', null, 'metric' + (tone ? ' ' + tone : ''));
  card.append(element('small', label), element('strong', value));
  return card;
}

function tokenMetrics(before, after, name, provider = false) {
  const panel = element('div', null, 'panel');
  panel.append(element('h3', name));
  const grid = element('div', null, 'metrics');
  grid.append(metric('Before', formatNumber(before)), metric('After', formatNumber(after)));
  if (number(before) && number(after)) {
    const saved = before - after;
    const percent = before > 0 ? Math.abs(saved / before * 100).toFixed(2) + '%' : 'Not reported';
    grid.append(metric(saved < 0 ? 'Tokens added' : 'Tokens saved', formatNumber(Math.abs(saved)), saved < 0 ? 'bad' : saved > 0 ? 'good' : ''));
    grid.append(metric(saved < 0 ? 'Increase' : 'Reduction', percent, saved < 0 ? 'bad' : saved > 0 ? 'good' : ''));
  }
  panel.append(grid);
  if (provider) panel.append(element('p', 'Provider-reported input tokens include prompt engineering, preferences and any context.', 'note'));
  return panel;
}

function promptPreview(data) {
  const panel = element('details', null, 'panel');
  panel.append(element('summary', 'View original, optimized and compressed prompts'));
  for (const [heading, value] of [
    ['Original prompt', data.original_text],
    ['Optimized prompt', data.optimized_prompt],
    ['Compressed prompt', data.compressed_prompt]
  ]) {
    if (typeof value !== 'string' || !value.trim()) continue;
    panel.append(element('h4', heading), element('pre', value, 'prompt-details'));
  }
  // The document may be long; keep the panel collapsed initially.
  return panel;
}

function fileCompressionCard(file) {
  const m = file.metrics || {};
  const panel = element('div', null, 'panel');
  panel.append(element('h3', file.filename || file.file_name || 'Attachment'));
  panel.append(element('p', 'Status: ' + (file.status || 'Not reported'), file.status === 'completed' ? 'note' : 'failed'));
  const before = m.original_converted_markdown_tokens;
  const after = m.model_ready_text_tokens;
  if (number(before) && number(after) && !m.text_tokens_are_audio_metadata_only) {
    const grid = element('div', null, 'metrics');
    const saved = before - after;
    grid.append(metric('Extracted text tokens', formatNumber(before)), metric('Model-ready tokens', formatNumber(after)),
      metric(saved < 0 ? 'Tokens added' : 'Tokens saved', formatNumber(Math.abs(saved))),
      metric(saved < 0 ? 'Increase' : 'Reduction', before ? (Math.abs(saved) / before * 100).toFixed(2) + '%' : 'Not reported', saved < 0 ? 'bad' : saved > 0 ? 'good' : ''));
    panel.append(grid);
  } else {
    panel.append(element('p', 'Comparable text token counts were not returned.', 'note'));
  }
  const details = element('details', null, 'prompt-details');
  details.append(element('summary', 'Compression details'));
  const fields = [
    ['Original file size (bytes)', m.original_file_bytes],
    ['AST / ADT tokens saved', m.model_ready_ast_adt_tokens_saved],
    ['Neural incremental tokens saved', m.model_ready_neural_incremental_tokens_saved],
    ['Neural groups formed', m.neural_groups_formed],
    ['NLI pairs checked', m.neural_nli_pairs_checked],
    ['OCR tasks', m.ocr_tasks],
    ['Audio bytes before', m.audio_bytes_before],
    ['Audio bytes after', m.audio_bytes_after]
  ];
  for (const [label, value] of fields) {
    if (number(value)) details.append(element('p', label + ': ' + formatNumber(value)));
  }
  if (m.neural_run_status) details.append(element('p', 'Neural status: ' + m.neural_run_status));
  if (m.model_ready_phrase_interpretation_verified === false) details.append(element('p', 'Phrase-reference interpretation was not verified.', 'review'));
  panel.append(details);
  return panel;
}

function providerTokens(arm) {
  const rows = arm?.results || [];
  const values = rows.map(row => row.output?.usage?.prompt_tokens ?? row.output?.usage?.promptTokenCount);
  return rows.length && rows.every(row => row.status === 'completed') && values.every(number)
    ? values.reduce((sum, count) => sum + count, 0) : null;
}

function answerCard(title, arm, needsReview) {
  const card = element('article', null, 'answer-card');
  card.append(element('h3', title));
  if (needsReview) card.append(element('p', 'Validation: review required — diagnostic answer', 'review'));
  if (arm.error) card.append(element('p', arm.error, 'failed'));
  for (const row of arm.results || []) {
    const group = element('div', null, 'model-result');
    const meta = element('div', null, 'model-meta');
    meta.append(element('span', (row.route?.provider || 'Provider not reported') + ' / ' + (row.route?.model || 'Model not reported')));
    meta.append(element('span', (row.unit_id || 'Task') + ' · ' + (row.status || 'Unknown')));
    meta.append(element('span', formatSeconds(row.seconds)));
    group.append(meta);
    const output = row.output || {};
    if (row.status !== 'completed') {
      group.append(element('p', row.error || row.status || 'Provider result unavailable', 'failed'));
    } else if (typeof output.text === 'string') {
      group.append(renderMarkdown(output.text));
    } else if (output.image_base64 && ['image/png', 'image/jpeg', 'image/webp'].includes(output.mime_type)) {
      const image = element('img', null, 'result-image');
      image.alt = 'AI-generated image';
      image.src = 'data:' + output.mime_type + ';base64,' + output.image_base64;
      group.append(image);
    } else {
      group.append(element('p', output.image_omitted ? 'Image not stored in conversation history.' : 'Output not available.', 'note'));
    }
    const usage = output.usage || {};
    group.append(element('p', 'Input tokens: ' + formatNumber(usage.prompt_tokens ?? usage.promptTokenCount)
      + '  ·  Output tokens: ' + formatNumber(usage.completion_tokens ?? usage.candidatesTokenCount), 'note'));
    card.append(group);
  }
  return card;
}

function renderResult(data) {
  const result = element('div');
  const m = data.compression_metrics;
  if (number(m?.before) && number(m?.after)) {
    result.append(tokenMetrics(m.before, m.after, 'SDTC prompt compression'));
  }
  if (data.original_text || data.optimized_prompt || data.compressed_prompt) result.append(promptPreview(data));
  for (const attachment of data.attachment_results || []) result.append(fileCompressionCard(attachment));

  const comparison = data.comparison;
  if (comparison) {
    // Only the two requested comparison answers are displayed.
    const original = comparison.arms?.original;
    const compressed = comparison.arms?.compressed;
    const before = providerTokens(original);
    const after = providerTokens(compressed);
    if (number(before) && number(after)) result.append(tokenMetrics(before, after, 'End-to-end input tokens', true));
    if (original) result.append(answerCard('Original Prompt Answer', original, false));
    else result.append(element('p', 'Original answer was not returned by the gateway.', 'note'));
    if (compressed) result.append(answerCard('Compressed Prompt Answer', compressed, comparison.diagnostic_only === true));
    else result.append(element('p', 'Compressed answer was not returned by the gateway.', 'note'));
    if (comparison.note) result.append(element('p', comparison.note, 'note'));
    if (number(comparison.seconds)) result.append(element('p', 'Comparison time: ' + formatSeconds(comparison.seconds), 'note'));
  } else {
    // Older gateways and file-only results may not return any AI answers.
    const response = data.final_response || data.message || data.question;
    if (response) result.append(renderMarkdown(response));
  }
  return result;
}

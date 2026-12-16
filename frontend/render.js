/*
 * Rendering utilities
 * Responsibility: turn API response data into safe, readable DOM elements.
 * Provider text is never inserted as HTML (prevents script injection).
 */
// Reusable helper: create a DOM element and optionally give it safe text and a CSS class.
function element(tag, text, className) {
  const node = document.createElement(tag);
  // textContent treats model output as text, not executable browser HTML.
  if (text !== undefined && text !== null) node.textContent = String(text);
  if (className) node.className = className;
  return node;
}

// Convert basic Markdown formatting into <strong>, <em> and <code> elements.
function appendInline(parent, text) {
  // A small Markdown subset: bold, italic and inline code.
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)/g);
  // Each part is either a recognized formatting fragment or ordinary text.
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

// Build a code box with language label, copy button and preserved indentation.
function codeBlock(language, code, complete) {
  const box = element('div', null, 'code-block');
  const bar = element('div', null, 'code-header');
  bar.append(element('small', language || 'Code'));
  const copy = element('button', 'Copy code');
  copy.type = 'button';
  copy.onclick = async () => {
    try {
      // Copy the exact code text to the user's clipboard.
      await navigator.clipboard.writeText(code);
      copy.textContent = 'Copied';
      setTimeout(() => { copy.textContent = 'Copy code'; }, 1500);
    } catch {
      copy.textContent = 'Copy unavailable';
    }
  };
  bar.append(copy);
  // pre preserves line breaks and indentation; code is never executed here.
  const pre = element('pre');
  pre.append(element('code', code));
  box.append(bar, pre);
  if (!complete) box.append(element('small', 'The returned code block may be incomplete.', 'note'));
  return box;
}

// Create real table rows/cells so the model's Markdown table is readable.
function markdownTable(rows) {
  const wrapper = element('div', null, 'table-scroll');
  const table = element('table');
  for (let i = 0; i < rows.length; i++) {
    const row = element('tr');
    // The vertical bars separate cells; remove the outside separators first.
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

// Read the answer line by line and choose the correct HTML element for each part.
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

    // Markdown hash signs identify headings: ## becomes an h2, etc.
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

    // A dash/star is a bullet point; a number followed by a dot is an ordered list.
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

    // Anything not recognized as a code block, heading, table or list is ordinary text.
    const paragraph = element('p');
    appendInline(paragraph, line);
    container.append(paragraph);
    i++;
  }
  return container;
}

// Compression metrics: use only values received from the API.
// Check that a metric is a real number. Missing information must not be shown as zero.
function number(value) { return typeof value === 'number' && Number.isFinite(value); }
function formatNumber(value) { return number(value) ? value.toLocaleString() : 'Not reported'; }
function formatSeconds(value) { return number(value) ? value.toFixed(2) + ' s' : 'Not reported'; }
// A simple reusable visual card for each numeric metric.
function metric(label, value, tone = '') {
  const card = element('div', null, 'metric' + (tone ? ' ' + tone : ''));
  card.append(element('small', label), element('strong', value));
  return card;
}

// Display before/after token counts. Both SDTC and end-to-end summaries use this function.
function tokenMetrics(before, after, name, provider = false) {
  const panel = element('div', null, 'panel');
  panel.append(element('h3', name));
  const grid = element('div', null, 'metrics');
  // SDTC starts at the optimized prompt; provider comparisons start at the raw baseline.
  grid.append(
    metric(provider ? 'Original input tokens' : 'Optimized prompt tokens', formatNumber(before)),
    metric(provider ? 'Compressed input tokens' : 'Compressed prompt tokens', formatNumber(after))
  );
  if (number(before) && number(after)) {
    // Positive = saved tokens. Negative = added tokens. Display the correct label.
    const saved = before - after;
    // A percentage is only meaningful if the original count is greater than zero.
    const percent = before > 0 ? Math.abs(saved / before * 100).toFixed(2) + '%' : 'Not reported';
    grid.append(metric(saved < 0 ? 'Tokens added' : 'Tokens saved', formatNumber(Math.abs(saved)), saved < 0 ? 'bad' : saved > 0 ? 'good' : ''));
    grid.append(metric(saved < 0 ? 'Increase' : 'Reduction', percent, saved < 0 ? 'bad' : saved > 0 ? 'good' : ''));
  }
  panel.append(grid);
  if (provider) panel.append(element('p', 'Measured provider input includes task scope, preferences and any supplied context.', 'note'));
  else panel.append(element('p', 'SDTC compares optimized task prompts with compressed task prompts using the same tokenizer. Attachments are counted separately.', 'note'));
  return panel;
}

// A collapsed panel keeps lengthy prompts accessible without crowding the model answers.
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

// Convert an attachment's JSON metrics into readable cards and a details panel.
function fileCompressionCard(file) {
  const m = file.metrics || {};
  const panel = element('div', null, 'panel');
  panel.append(element('h3', file.filename || file.file_name || 'Attachment'));
  panel.append(element('p', 'Status: ' + (file.status || 'Not reported'), file.status === 'completed' ? 'note' : 'failed'));
  // Compare extracted text tokens with model-ready text tokens, not raw file bytes.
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
  // Extra diagnostics stay under Compression details, and only known fields are shown.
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

// Compare only the same completed task IDs on the same model when both report input tokens.
function matchedProviderTokens(original, compressed) {
  const left = original?.results || [];
  const right = compressed?.results || [];
  const other = new Map(right.map(row => [row.unit_id, row]));
  let before = 0, after = 0, count = 0;
  for (const a of left) {
    const b = other.get(a.unit_id);
    if (!b || a.status !== 'completed' || b.status !== 'completed') continue;
    if (!a.route || !b.route || a.route.provider !== b.route.provider || a.route.model !== b.route.model) continue;
    const x = a.output?.usage?.prompt_tokens ?? a.output?.usage?.promptTokenCount;
    const y = b.output?.usage?.prompt_tokens ?? b.output?.usage?.promptTokenCount;
    if (!number(x) || !number(y)) continue;
    before += x;
    after += y;
    count++;
  }
  return { before, after, count, total: new Set([...left, ...right].map(row => row.unit_id)).size };
}

// Build one answer card with provider, model, group, status, latency and returned content.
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
    // Each task's actual provider output may be text, an image, or an error.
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

// Main public render function. app.js passes the gateway result here.
function renderResult(data) {
  const result = element('div');
  const m = data.compression_metrics;
  if (number(m?.before) && number(m?.after)) {
    result.append(tokenMetrics(m.before, m.after, 'SDTC prompt compression (optimized → compressed)'));
  }
  if (data.original_text || data.optimized_prompt || data.compressed_prompt) result.append(promptPreview(data));
  for (const attachment of data.attachment_results || []) result.append(fileCompressionCard(attachment));

  // Original and compressed comparison results are optional; the backend may return only file metrics.
  const comparison = data.comparison;
  if (comparison) {
    // Only the two requested comparison answers are displayed.
    const original = comparison.arms?.original;
    const compressed = comparison.arms?.compressed;
    const usage = matchedProviderTokens(original, compressed);
    if (usage.count) {
      const panel = tokenMetrics(usage.before, usage.after,
        usage.count === usage.total ? 'End-to-end input tokens' : 'Comparable task input tokens', true);
      if (usage.count < usage.total) panel.append(element('p',
        usage.count + ' of ' + usage.total + ' task groups have comparable input counts; failed or unreported groups (including images) are excluded.', 'note'));
      result.append(panel);
    } else {
      result.append(element('p', 'Comparable provider input token counts were not reported for matching completed tasks.', 'note'));
    }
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

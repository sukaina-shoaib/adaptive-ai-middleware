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

// Display before/after SDTC token counts for the selected scope.
function tokenMetrics(before, after, name, combined = false, labels = null) {
  const panel = element('div', null, 'panel');
  panel.append(element('h3', name));
  const grid = element('div', null, 'metrics');
  // Only SDTC inputs and outputs are counted; provider instructions are not included.
  grid.append(
    metric(labels?.[0] || (combined ? 'Before SDTC' : 'Optimized prompt tokens'), formatNumber(before)),
    metric(labels?.[1] || (combined ? 'After SDTC' : 'Compressed prompt tokens'), formatNumber(after))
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
  if (!combined) panel.append(element('p', 'Optimized prompt → compressed prompt. Provider formatting and preferences are not counted.', 'note'));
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

// Report actual binary/media-byte measurements separately from SDTC text tokens.
function byteReductionCard(name, before, after, note) {
  if (!Number.isSafeInteger(before) || !Number.isSafeInteger(after) || before <= 0 || after <= 0) return null;
  const panel = element('div', null, 'panel');
  panel.append(element('h3', name));
  const grid = element('div', null, 'metrics');
  const saved = before - after;
  const tone = saved > 0 ? 'good' : saved < 0 ? 'bad' : '';
  grid.append(
    metric('Before (bytes)', formatNumber(before)),
    metric('After (bytes)', formatNumber(after)),
    metric(saved < 0 ? 'Bytes added' : 'Bytes saved', formatNumber(Math.abs(saved)), tone),
    metric(saved < 0 ? 'Increase' : 'Reduction', (Math.abs(saved) / before * 100).toFixed(2) + '%', tone)
  );
  panel.append(grid, element('p', note, 'note'));
  return panel;
}

// The image byte values describe optimized image assets, not OCR text or the ZIP.
// Package bytes are kept separate, since these savings overlap rather than add up.
function mediaCompressionCards(file) {
  if (file.status !== 'completed') return [];
  const m = file.metrics || {};
  const filename = file.filename || file.file_name || 'Attachment';
  const directImage = m.image_ocr_ast_route === true || /\.(png|jpe?g|webp|gif|bmp|tiff?|ico|svg|avif|heic|heif|apng|jfif|pjpeg|pjp)$/i.test(filename);
  const audio = m.text_tokens_are_audio_metadata_only === true || (number(m.audio_bytes_before) && m.audio_bytes_before > 0);
  const cards = [];
  const imageCard = byteReductionCard(
    (directImage ? 'Image data compression — ' : 'Embedded image data compression — ') + filename,
    m.image_bytes_before, m.image_bytes_after,
    'Image asset bytes before and after optimization; unrelated to OCR token counts.');
  if (imageCard) cards.push(imageCard);
  if (audio) {
    const audioCard = byteReductionCard('Audio data compression — ' + filename,
      m.audio_bytes_before, m.audio_bytes_after, 'Original audio versus delta-encoded audio packet.');
    if (audioCard) cards.push(audioCard);
  }
  if (directImage || audio) {
    const packageCard = byteReductionCard('Compressed ZIP package — ' + filename,
      m.original_file_bytes, m.lightweight_zip_bytes,
      'Original file versus SDTC lightweight ZIP package. These savings must not be added to media-byte savings.');
    if (packageCard) cards.push(packageCard);
    if (directImage && !imageCard) {
      cards.push(element('p', 'Actual image asset byte counts were not reported for ' + filename + '.', 'note'));
    }
  }
  return cards;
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
  // Keep only the requested file-size and AST/ADT measurements.
  // Compressed size is the actual SDTC lightweight ZIP, not a reconstructed PDF.
  const details = element('div', null, 'metrics');
  details.append(
    metric('Original file size (bytes)', formatNumber(m.original_file_bytes)),
    metric('Compressed package size (ZIP bytes)', formatNumber(m.lightweight_zip_bytes)),
    metric('AST / ADT tokens saved', formatNumber(m.model_ready_ast_adt_tokens_saved))
  );
  panel.append(details);
  return panel;
}

// Sum prompt UTF-8 bytes + original files versus compressed prompts + measured ZIPs.
// Never count image/audio bytes twice or mix tokens with bytes.
function overallByteCounts(data) {
  const m = data.compression_metrics || {};
  const files = data.attachment_results || [];
  const size = n => Number.isSafeInteger(n) && n > 0;
  const promptCounted = size(m.bytes_before) && size(m.bytes_after);
  let fileBefore = 0, fileAfter = 0, counted = 0, retained = 0;
  for (const file of files) {
    const metrics = file.metrics || {};
    const b = metrics.original_file_bytes;
    if (!size(b)) continue;
    let a;
    if (file.status === 'completed' && size(metrics.lightweight_zip_bytes)) a = metrics.lightweight_zip_bytes;
    else if (file.status === 'fallback_original') { a = b; retained++; }
    else continue;
    fileBefore += b;
    fileAfter += a;
    counted++;
  }
  return {
    before: (promptCounted ? m.bytes_before : 0) + fileBefore,
    after: (promptCounted ? m.bytes_after : 0) + fileAfter,
    promptCounted, fileBefore, fileAfter, counted, retained, total: files.length,
    complete: promptCounted && counted === files.length
  };
}

function overallByteCard(data) {
  const m = data.compression_metrics || {};
  const totals = overallByteCounts(data);
  const panel = byteReductionCard(totals.complete ? 'Overall SDTC byte reduction' : 'Measured SDTC byte reduction (partial)',
    totals.before, totals.after,
    'Optimized prompt UTF-8 bytes + original uploaded files versus compressed prompt bytes + lightweight ZIP packages. Excludes API envelopes and provider context. Image/audio asset bytes are not added a second time.');
  if (!panel) return null;
  panel.append(element('p', totals.promptCounted
    ? 'Prompt: ' + formatNumber(m.bytes_before) + ' → ' + formatNumber(m.bytes_after) + ' bytes'
    : 'Prompt byte counts not available; not included.', 'note'));
  if (totals.total) panel.append(element('p',
    'Files: ' + formatNumber(totals.fileBefore) + ' → ' + formatNumber(totals.fileAfter) + ' bytes (' + totals.counted + ' of ' + totals.total + ' attachments measured)', 'note'));
  if (totals.retained) panel.append(element('p', totals.retained + ' fallback original(s) counted unchanged.', 'note'));
  if (!totals.complete) panel.append(element('p', 'Partial measurement: unavailable components are excluded, not treated as zero.', 'note'));
  return panel;
}

// Apply the same inclusion rule to all text token and attribution counts.
function comparableTextFile(file, tokenizer) {
  const m = file.metrics || {};
  const b = m.original_converted_markdown_tokens, a = m.model_ready_text_tokens;
  const encoding = m.tokenizer || m.adt?.tokenizer;
  return file.status === 'completed' && !m.text_tokens_are_audio_metadata_only &&
    Number.isSafeInteger(b) && b > 0 && Number.isSafeInteger(a) && a > 0 &&
    !(tokenizer && encoding && tokenizer !== encoding);
}

function compressionMethodDetails(data) {
  const m = data.compression_metrics || {};
  const files = (data.attachment_results || []).filter(file => comparableTextFile(file, m.tokenizer));
  const panel = element('details', null, 'panel');
  panel.append(element('summary', 'Compression method details — AST/ADT, neural and code'));
  if (number(m.before) && number(m.after)) {
    panel.append(element('p', 'Prompt tokens saved: ' + formatNumber(m.before - m.after) +
      ' (method-level attribution not reported by the prompt packet API).', 'note'));
  }
  const fields = [
    ['AST / ADT tokens saved (reported)', 'model_ready_ast_adt_tokens_saved'],
    ['Neural incremental tokens saved (reported)', 'model_ready_neural_incremental_tokens_saved'],
    ['Exact phrase tokens saved (reported)', 'model_ready_phrase_tokens_saved'],
    ['Code AST tokens saved (reported)', 'model_ready_code_tokens_saved']
  ];
  const grid = element('div', null, 'metrics');
  for (const [label,key] of fields) {
    const known = files.map(file => file.metrics[key]).filter(number);
    const value = known.length ? formatNumber(known.reduce((sum,n)=>sum+n,0)) +
      (known.length < files.length ? ' (partial)' : '') : 'Not reported';
    grid.append(metric(label,value));
  }
  panel.append(grid, element('p', 'Method counters cover comparable attachment text when reported. They may overlap (AST/ADT may include neural-assisted savings); do not add them or infer an unreported remainder.', 'note'));
  if (files.length > 1) {
    for (const file of files) {
      panel.append(element('h4',file.filename || 'Attachment'));
      for (const [label,key] of fields) panel.append(element('p',label + ': ' + formatNumber(file.metrics[key]),'note'));
    }
  }
  return panel;
}

// Sum the reported SDTC counts, not provider usage or output tokens.
// Only completed attachments with comparable text counts enter this calculation.
function sdtcTotal(data) {
  const m = data.compression_metrics || {};
  const validCount = value => Number.isSafeInteger(value) && value >= 0;
  const promptCounted = validCount(m.before) && validCount(m.after);
  let before = promptCounted ? m.before : 0;
  let after = promptCounted ? m.after : 0;
  let documentBefore = 0, documentAfter = 0, counted = 0;
  const files = data.attachment_results || [];
  for (const file of files) {
    const metrics = file.metrics || {};
    const b = metrics.original_converted_markdown_tokens;
    const a = metrics.model_ready_text_tokens;
    if (!comparableTextFile(file, m.tokenizer)) continue;
    documentBefore += b;
    documentAfter += a;
    counted++;
  }
  before += documentBefore;
  after += documentAfter;
  return { before, after, promptCounted, documentBefore, documentAfter, counted, total: files.length };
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
  const context = data.context_metrics;
  if (context && Number.isInteger(context.before) && Number.isInteger(context.after)) {
    // Context counts are separate: previous content may reuse earlier SDTC savings.
    const panel = tokenMetrics(context.before, context.after, 'Conversation context tokens', true, ['Selected original context','Model-ready context']);
    panel.append(element('p', 'Reused ' + context.selected_turns + ' of ' + context.stored_turns +
      ' prior exchanges and ' + context.selected_documents + ' of ' + context.stored_documents +
      ' stored documents. Budget: ' + formatNumber(context.budget) + ' tokens.', 'note'));
    panel.append(element('p', 'Retrieval: ' + ({minilm:'MiniLM',lexical_fallback:'keyword fallback',not_needed:'recent history'}[context.ranking] || context.ranking) +
      '. Selected excerpts: ' + context.excerpt_count + '. Counts cover selected context JSON, not provider input or new SDTC file compression.', 'note'));
    result.append(panel);
  }
  const totals = sdtcTotal(data);
  // Overall bytes and tokens are independent totals, both displayed first.
  const bytePanel = overallByteCard(data);
  if (bytePanel) result.append(bytePanel);
  const mediaCards = (data.attachment_results || []).flatMap(mediaCompressionCards);
  if (totals.promptCounted || totals.counted) {
    // This is the sum of SDTC component counts, not the full provider request.
    const panel = tokenMetrics(totals.before, totals.after,
      totals.total ? 'Overall SDTC text-token reduction' : 'Overall SDTC prompt-token reduction', !!totals.total);
    if (totals.total) {
      panel.append(element('p', 'Optimized prompt + extracted attachment text, before and after SDTC. Sum of reported component token counts.', 'note'));
      if (totals.promptCounted) panel.append(element('p',
        'Prompt: ' + formatNumber(m.before) + ' → ' + formatNumber(m.after), 'note'));
      else panel.append(element('p', 'Prompt counts unavailable; total covers measured attachment text only.', 'note'));
      panel.append(element('p', 'Attachment text: ' + formatNumber(totals.documentBefore) + ' → ' + formatNumber(totals.documentAfter), 'note'));
      if (totals.counted < totals.total) panel.append(element('p',
        totals.counted + ' of ' + totals.total + ' attachments included. Unavailable, incompatible or non-text measurements are excluded.', 'note'));
    }
    result.append(panel);
  }
  if (totals.promptCounted || totals.counted) result.append(compressionMethodDetails(data));
  for (const card of mediaCards) result.append(card);
  if (data.original_text || data.optimized_prompt || data.compressed_prompt) result.append(promptPreview(data));
  if (totals.total) {
    const details = element('details', null, 'panel');
    details.append(element('summary', 'View individual attachment compression details'));
    for (const file of data.attachment_results) details.append(fileCompressionCard(file));
    result.append(details);
  }

  // Keep validation information separate from the seven attachment metrics.
  const unverified = (data.attachment_results || []).filter(file =>
    file.metrics?.model_ready_phrase_interpretation_verified === false);
  if (unverified.length) {
    const validation = element('details', null, 'panel');
    validation.append(element('summary', 'Validation details'));
    for (const file of unverified) validation.append(element('p',
      (file.filename || 'Attachment') + ': semantic interpretation of compressed references is not established.', 'review'));
    result.append(validation);
  }

  // Original and compressed comparison results are optional; the backend may return only file metrics.
  const comparison = data.comparison;
  if (comparison) {
    // Only the two requested comparison answers are displayed.
    const original = comparison.arms?.original;
    const compressed = comparison.arms?.compressed;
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


const $ = id => document.getElementById(id);
const api = new AsklyAPI();
const outputTypes = {text:'Written explanation',code:'Programming code',diagram:'Flowcharts and UML',image:'Generated visuals',chart:'Data visualization'};
const styles = {
  default:'Natural response',
  academic:'Formal and academic',
  quick:'Brief and direct',
  examples:'Example based',
  structured:'Organized sections',
  beginner:'Easy to understand',
  detailed:'In-depth explanation',
  step_by_step:'Sequential explanation'
};
class ChatApp {
  constructor(){this.files=[];this.session=null;this.request=null;this.stage='idle';this.busy=false;this.chatId=null;this.messages=[];this.title='New chat';this.bind();this.welcome();this.refreshHistory();}
  bind(){ $('composer').onsubmit=e=>{e.preventDefault();this.send();}; $('upload').onchange=e=>{this.addFiles([...e.target.files]);e.target.value='';}; $('new').onclick=()=>this.reset();$('menu').onclick=()=>document.body.classList.toggle('sidebar-open');$('overlay').onclick=()=>document.body.classList.remove('sidebar-open'); $('theme').onclick=()=>{document.body.classList.toggle('dark');localStorage.setItem('askly-theme',document.body.classList.contains('dark')?'dark':'light');};document.body.classList.toggle('dark',localStorage.getItem('askly-theme')==='dark');$('mic').onclick=()=>this.speak();document.querySelectorAll('.suggestions button').forEach(b=>b.onclick=()=>{$('prompt').value=b.textContent;$('prompt').focus();});$('prompt').onkeydown=e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();this.send();}}; }
  notice(text){$('notice').textContent=text;}
  addFiles(files){const next=[...this.files,...files];if(next.length>5||next.reduce((n,f)=>n+f.size,0)>200*1024*1024){this.notice('Maximum 5 files and 200 MiB combined.');return;}if(files.some(f=>f.size===0||f.type.startsWith('video/')||/\.(exe|zip|rar|mp4|mov|avi|mkv|webm)$/i.test(f.name))){this.notice('Empty files, video, executables and archives are not supported.');return;}this.files=next;this.renderFiles();}
  renderFiles(){$('files').replaceChildren();this.files.forEach((f,i)=>{const chip=document.createElement('span');chip.className='chip';chip.textContent=f.name+' · '+(f.size/1024).toFixed(1)+' KB';const b=document.createElement('button');b.type='button';b.textContent='×';b.setAttribute('aria-label','Remove '+f.name);b.onclick=()=>{this.files.splice(i,1);this.renderFiles();};chip.append(b);$('files').append(chip);});}
  message(text,user=false,record=true){if(record)this.messages.push({text,user});$('welcome')?.remove();const div=document.createElement('div');div.className='message'+(user?' user':'');div.textContent=text;$('chat').append(div);$('chat').scrollTop=$('chat').scrollHeight;return div;}
  lock(value){this.busy=value;$('status').textContent=value?'Processing request…':$('status').textContent;$('send').disabled=value;$('new').disabled=value;}
  async send(){if(this.busy)return;if(this.stage==='selection'){this.notice('Confirm the output types and styles first.');return;}const prompt=$('prompt').value; if(!prompt.trim()&&!this.files.length){this.notice('Enter a prompt or attach a file.');return;}this.lock(true);const files=[...this.files];try{const chatId=this.chatId||crypto.randomUUID();const data=this.stage==='clarify'?await api.clarify(this.request,prompt,files):await api.start(prompt,files,true,this.session,chatId);if(!this.chatId){this.chatId=chatId;this.title=(prompt||'New chat').slice(0,100);}this.message(prompt+(files.length?'\nAttachments: '+files.map(f=>f.name).join(', '):''),true);$('prompt').value='';this.files=[];this.renderFiles();this.session=data.session_id||this.session;this.request=data.request_id||this.request;this.handle(data);this.notice('Request received.');await this.save();}catch(e){this.notice(e.message.includes('predict')?'Intent Detection is unavailable. Please retry when it is running.':e.message);}finally{this.lock(false);}}
  handle(data){this.lastData=data;$('status').textContent=({awaiting_selection:'Choose your response',clarify:'More information needed',ready_for_compression:'Prompt optimized',failed:'Request failed'})[data.status]||'Ready';if(data.status==='awaiting_selection'){this.stage='selection';this.select(data.predicted_output_types||[],data);}else if(data.status==='clarify'){this.stage='clarify';this.message(data.question||data.message||'Please provide more information.');}else{this.stage='idle';this.message(data.message||data.final_response||(data.status==='failed'?(data.question||'Optimization failed. Start a new request.'):'Stage completed.'));if(data.optimized_prompt)this.message(data.optimized_prompt);}}
  select(predicted,data){const panel=this.message(config.demo?'Preview: choose output types manually. No intent model is connected.':'Confirm the suggested output types.');const build=(title,items,selected)=>{const h=document.createElement('strong');h.textContent=title;panel.append(h);const grid=document.createElement('div');grid.className='choices';Object.entries(items).forEach(([key,desc])=>{const label=document.createElement('label');label.className='choice';const input=document.createElement('input');input.type='checkbox';input.value=key;input.checked=selected.includes(key);const text=document.createElement('span');text.textContent=({
    beginner:'Beginner',
    step_by_step:'Step-by-step'
})[key]||(key[0].toUpperCase()+key.slice(1));const small=document.createElement('small');small.textContent=desc;text.append(small);label.append(input,text);grid.append(label);});panel.append(grid);return grid;};let promptChoice='corrected';if(data.original_text!==data.corrected_text){const review=document.createElement('label');review.textContent='Automatically corrected: '+data.corrected_text+' (uncheck to use original) ';const check=document.createElement('input');check.type='checkbox';check.checked=true;check.onchange=()=>promptChoice=check.checked?'corrected':'original';review.append(check);panel.append(review);}const outputs=build('Output types',outputTypes,predicted.map(x=>String(x).toLowerCase()));const preferences=build('Response styles',styles,[]);const button=document.createElement('button');button.className='primary';button.textContent='Continue';panel.append(button);button.onclick=async()=>{if(this.busy)return;const values=grid=>[...grid.querySelectorAll('input:checked')].map(x=>x.value);const types=values(outputs),selected=values(preferences);if(!types.length||!selected.length){this.notice('Choose at least one output type and one style.');return;}this.lock(true);button.disabled=true;try{const data=await api.confirm(this.request,types,selected,promptChoice);panel.querySelectorAll('input').forEach(x=>x.disabled=true);this.handle(data);await this.save();}catch(e){button.disabled=false;this.notice(e.message.includes('predict')?'Intent Detection is unavailable. Please retry when it is running.':e.message);}finally{this.lock(false);}};$('chat').scrollTop=$('chat').scrollHeight;}
  speak(){const Speech=window.SpeechRecognition||window.webkitSpeechRecognition;if(!Speech){this.notice('Speech recognition is unavailable in this browser. Try Chrome or Edge.');return;}const recognition=new Speech();recognition.lang='en-US';recognition.onresult=e=>{$('prompt').value+=($('prompt').value?' ':'')+e.results[0][0].transcript;this.notice('Review your transcript before sending.');};recognition.onerror=e=>this.notice('Microphone: '+e.error);recognition.onend=()=>$('mic').disabled=false;try{recognition.start();$('mic').disabled=true;this.notice('Listening...');}catch(e){this.notice(e.message.includes('predict')?'Intent Detection is unavailable. Please retry when it is running.':e.message);}}
  welcome(){ $('chat').innerHTML='<div id="welcome"><div class="welcome-mark">A</div><h2>What can I help you with?</h2><p>Think smarter. Create better with Askly.</p><div class="suggestions"><button>Analyze a document</button><button>Generate Python code</button><button>Create an architecture diagram</button><button>Visualize data</button></div></div>';document.querySelectorAll('.suggestions button').forEach(b=>b.onclick=()=>{$('prompt').value=b.textContent;$('prompt').focus();}); }
  async historyRequest(path,method='GET',body){const r=await fetch('/api/chats'+path,{method,headers:body?{'Content-Type':'application/json'}:{},body:body?JSON.stringify(body):undefined});if(!r.ok)throw Error('Chat history could not be accessed.');return r.json();}
  async refreshHistory(){try{this.history=await this.historyRequest('');this.renderHistory();}catch(e){this.notice(e.message);}}
  renderHistory(){ $('history').replaceChildren();for(const chat of (this.history||[])){const row=document.createElement('div');row.className='history-row'+(chat.id===this.chatId?' active':'');const button=document.createElement('button');button.className='chat-open';button.textContent=chat.title;button.onclick=()=>this.openChat(chat.id);row.append(button);for(const [label,action] of [['Rename',async()=>{const title=window.prompt('Chat name',chat.title);if(!title)return;const data=await this.historyRequest('/'+chat.id);await this.historyRequest('/'+chat.id,'PUT',{title:title.slice(0,120),messages:data.messages});if(this.chatId===chat.id)this.title=title.slice(0,120);await this.refreshHistory();}],['Delete',async()=>{if(!window.confirm('Delete this conversation?'))return;await this.historyRequest('/'+chat.id,'DELETE');if(this.chatId===chat.id)this.reset();await this.refreshHistory();}]]){const b=document.createElement('button');b.className='action';b.textContent=label==='Rename'?'✎':'×';b.title=label;b.setAttribute('aria-label',label+' '+chat.title);b.onclick=async()=>{if(this.busy)return;try{await action();}catch(e){this.notice(e.message);}};row.append(b);}$('history').append(row);}}
  async save(){if(!this.chatId){this.chatId=crypto.randomUUID();this.title=(this.messages.find(m=>m.user)?.text||'New chat').slice(0,100);}try{await this.historyRequest('/'+this.chatId,'PUT',{title:this.title,messages:this.messages});await this.refreshHistory();}catch(e){this.notice('History not saved: '+e.message);}}
  async openChat(id){if(this.busy)return;try{const chat=await this.historyRequest('/'+id);this.reset();this.chatId=id;this.title=chat.title;this.messages=chat.messages;$('chat').replaceChildren();for(const m of this.messages)this.message(m.text,m.user,false);this.renderHistory();this.notice('Saved conversation opened. New prompts start a new pipeline request.');}catch(e){this.notice(e.message);}}
  reset(){if(this.busy)return;this.chatId=null;this.title='New chat';this.messages=[];this.session=null;this.request=null;this.stage='idle';this.files=[];this.renderFiles();this.welcome();$('prompt').value='';$('status').textContent='Ready';this.notice('Up to 5 attachments · 200 MiB combined');document.body.classList.remove('sidebar-open');this.renderHistory();}
}

const oldHandle = ChatApp.prototype.handle;
ChatApp.prototype.handle = function(data) {
  if (data.status !== 'completed' && data.status !== 'partial') {
    oldHandle.call(this,data);
    if (data.context_status==='clarify') this.notice('V8 requires clarification.');
    return;
  }
  this.lastData=data; this.stage='idle';
  $('status').textContent=data.status==='completed'?'Response complete':'Partial response';
  const display = data.askly_pipeline_display || {};
  const stats = data.compression_metrics || [];
  const b = stats.reduce((n,m)=>n+Number(m.before||0),0);
  const a = stats.reduce((n,m)=>n+Number(m.after||0),0);
  function panel(title, units, extra) {
    const box=document.createElement('section');
    box.style.cssText='border:1px solid #94a3b8;border-radius:12px;padding:16px;margin:12px 0;';
    const h=document.createElement('h3'); h.textContent=title; box.append(h);
    if(extra){const p=document.createElement('p');p.textContent=extra;box.append(p);}
    for(const u of units||[]){const pre=document.createElement('pre');pre.style.cssText='white-space:pre-wrap;overflow-wrap:anywhere';pre.textContent=(u.id||'')+'\n'+u.prompt;box.append(pre);}
    $('chat').append(box);
  }
  panel('Prompt Optimization',display.optimized);
  const byteCount = units => (units||[]).reduce((n,u)=>n+new TextEncoder().encode(u.prompt||'').length,0);
  const bb=stats.reduce((n,m)=>n+Number(m.before_bytes||0),0), ab=stats.reduce((n,m)=>n+Number(m.after_bytes||0),0);
  panel('Token Compression (SDTC)',display.compressed,stats.length ? `${b} → ${a} tokens | Prompt: ${stats.reduce((n,m)=>n+Number(m.prompt_before||0),0)} → ${stats.reduce((n,m)=>n+Number(m.prompt_after||0),0)} | Source: ${stats.reduce((n,m)=>n+Number(m.source_before||0),0)} → ${stats.reduce((n,m)=>n+Number(m.source_after||0),0)} | Reduction: ${b?((b-a)*100/b).toFixed(2):'0'}% | Combined prompt and source bytes (UTF-8): ${bb} → ${ab} bytes | Byte reduction: ${bb?((bb-ab)*100/bb).toFixed(2):'0'}%` : 'Metrics unavailable');
  // ASKLY_ANALYTICS_V99: persist actual per-request diagnostics with chat history.
  if (stats.length) {
    const pct=(x,y)=>x>0?((x-y)*100/x).toFixed(2)+'%':'N/A';
    const total=(key)=>stats.reduce((n,m)=>n+Number(m[key]||0),0);
    const lines=[
      'Compression analytics',
      'Combined tokens: '+b+' → '+a+' | Saved: '+(b-a)+' | Reduction: '+pct(b,a),
      'Prompt: '+total('prompt_before')+' → '+total('prompt_after')+' tokens',
      'Document / context: '+total('source_before')+' → '+total('source_after')+' tokens',
      'UTF-8 bytes: '+bb+' → '+ab+' | Reduction: '+pct(bb,ab),
      'AST/ADT savings (standalone text): '+total('ast_adt_tokens_saved')+' tokens',
      'Semantic sentence savings: '+total('semantic_tokens_saved')+' tokens',
      'Reversible ADT reference savings: '+total('adt_reference_tokens_saved')+' tokens',
      'Layout-only savings: '+total('layout_tokens_saved')+' tokens',
      'Content savings (prompt + sources): '+total('content_tokens_saved')+' tokens',
      'Serialization boundary delta: '+total('serialization_boundary_delta')+' tokens',
      'JSON envelope savings: '+total('envelope_tokens_saved')+' tokens (not document compression)',
      'Token counter: '+[...new Set(stats.map(m=>m.tokenizer||'unspecified'))].join(', ')+' (not provider billing)'
    ];
    const auditLine=(label,x)=>{
      if(!x)return;
      lines.push(label+': '+(x.before??'—')+' → '+(x.after??'—')+' tokens | '+(x.method||'original')+' | '+(x.neural_status||'not available'));
      lines.push('AST nodes: '+(x.ast_nodes||0)+' | Candidates: '+(x.candidate_pairs||0)+' | MiniLM embedded: '+(x.embedded_nodes||0)+' | NLI pairs: '+(x.pairs_checked||0)+' | ADT groups: '+(x.adt_groups||0)+' | ADT saved: '+(x.adt_tokens_saved||0));
      if(x.ast_sections!==undefined)lines.push('AST structure: '+x.ast_sections+' sections | '+x.ast_blocks+' blocks | '+x.ast_sentences+' sentences | '+x.ast_words+' word leaves');
      if(x.heading_layout_edits)lines.push('Heading spacing normalized: '+x.heading_layout_edits+' headings (layout only)');
      const rejects=Object.entries(x.rejection_counts||{}).filter(([,v])=>v>0);
      if(rejects.length)lines.push('Rejected: '+rejects.map(([k,v])=>k+': '+v).join(', '));
      if(x.original_sdtc_candidate)lines.push('Original SDTC candidate: '+x.original_sdtc_candidate.method+' | '+x.original_sdtc_candidate.tokens+' tokens | Verified: '+x.original_sdtc_candidate.verified);
      if(x.original_sdtc_error)lines.push('Original SDTC candidate unavailable: '+x.original_sdtc_error);
      if(x.phrase_candidate)lines.push('Exact phrase candidates: '+x.phrase_candidate.status+' | Groups: '+x.phrase_candidate.groups+' | Occurrences: '+x.phrase_candidate.occurrences+' | Roundtrip selected: '+Boolean(x.exact_roundtrip));
      if(x.error_type)lines.push('Fallback reason: '+x.error_type);
      if(x.scoped_candidate_audit)lines.push('Scoped semantic route: '+x.scoped_candidate_audit.neural_status+' (candidate comparison)');
    };
    for(const m of stats){
      auditLine(m.unit_id+' prompt',m.prompt_audit);
      for(const [id,x] of Object.entries(m.source_audit||{}))auditLine('Source '+id.slice(0,8),x);
      if(m.packet_rollback)lines.push('Packet rolled back: candidate increased cost.');
    }
    this.message(lines.join('\n'));
  }

  if (data.final_response) {
    const answer=this.message(data.final_response); answer.replaceChildren();
    const chunks=data.final_response.split(/(```[\s\S]*?```)/g);
    for(const chunk of chunks){
      if(chunk.startsWith('```')){const pre=document.createElement('pre');const code=document.createElement('code');code.textContent=chunk.replace(/^```[^\n]*\n?/,'').replace(/```$/,'');pre.style.whiteSpace='pre-wrap';pre.append(code);answer.append(pre);continue;}
      for(const line of chunk.split('\n')){const match=line.match(/^(#{1,6})\s+(.*)$/);const el=document.createElement(match?'h'+match[1].length:'div');const text=match?match[2]:line;for(const part of text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g)){if(part.startsWith('**')&&part.endsWith('**')){const strong=document.createElement('strong');strong.textContent=part.slice(2,-2);el.append(strong);}else if(part.startsWith('`')&&part.endsWith('`')){const code=document.createElement('code');code.textContent=part.slice(1,-1);el.append(code);}else el.append(document.createTextNode(part));}answer.append(el);}
    }
  }
  for (const item of (data.images||[])) {
    const panel=this.message('Generated image: '+item.unit_id);
    const img=document.createElement('img'); img.src=item.url;
    img.alt='Generated output'; img.style.maxWidth='100%'; panel.append(img);
    const link=document.createElement('a');link.href=item.url;link.download='askly-image';link.textContent='Download image';panel.append(link);
  }
 $('chat').scrollTop=$('chat').scrollHeight;
};

// ASKLY_ATTACHMENT_UI_V2
const originalBind = ChatApp.prototype.bind;
ChatApp.prototype.bind = function(){
  originalBind.call(this);
  const upload=$('upload'), composer=$('composer');
  const label=upload.closest('label');
  if(label){
    label.tabIndex=0; label.setAttribute('role','button');
    label.setAttribute('aria-label','Attach files');
    label.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();upload.click();}};
  }
  upload.onchange=e=>{const files=Array.from(e.target.files||[]);if(files.length)this.addFiles(files);upload.value='';};
  document.addEventListener('dragover',e=>{if(Array.from(e.dataTransfer?.types||[]).includes('Files'))e.preventDefault();});
  document.addEventListener('drop',e=>{const files=Array.from(e.dataTransfer?.files||[]);if(files.length){e.preventDefault();if(!this.busy)this.addFiles(files);}});
  composer.addEventListener('paste',e=>{
    if(this.busy || this.stage==='selection') return;
    const files=Array.from(e.clipboardData?.files||[]);
    if(files.length){e.preventDefault();this.addFiles(files);return;}
    const text=e.clipboardData?.getData('text/plain')||'';
    if(text.length>=2000){
      e.preventDefault();
      this.addFiles([new File([text],'pasted-text-'+Date.now()+'.txt',{type:'text/plain'})]);
    }
  });
};
const originalAddFiles=ChatApp.prototype.addFiles;
ChatApp.prototype.addFiles=function(files){
  if(this.busy||this.stage==='selection'){this.notice('Finish the current request before adding more files.');return;}
  const before=this.files.length;
  originalAddFiles.call(this,files);
  if(this.files.length>before)this.notice(`${this.files.length} file(s) attached. Add a prompt and press Send.`);
};
ChatApp.prototype.renderFiles=function(){
  $('files').replaceChildren();
  this.files.forEach((f,i)=>{
    const chip=document.createElement('span');chip.className='chip';
    const size=f.size>=1048576?` (${(f.size/1048576).toFixed(2)} MB)`:f.size>=1024?` (${(f.size/1024).toFixed(2)} KB)`:'';
    chip.textContent=`${f.name} · ${f.size.toLocaleString()} bytes${size}`;
    const b=document.createElement('button');b.type='button';b.textContent='×';b.setAttribute('aria-label','Remove '+f.name);
    b.onclick=()=>{this.files.splice(i,1);this.renderFiles();};chip.append(b);$('files').append(chip);
  });
};

new ChatApp();



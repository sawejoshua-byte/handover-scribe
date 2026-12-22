// On-device scribe for the player emergency handover form.
// Speech to text: Whisper (transformers.js). Field extraction: Llama 3.2 (WebLLM).
// Everything runs in this browser; audio and transcript never leave the device.
// Models download once (needs internet), then load from the browser's cache offline.

const TF_URL = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/+esm';
const WL_URL = 'https://cdn.jsdelivr.net/npm/@mlc-ai/web-llm@0.2.89/+esm';
const ASR_MODEL = 'onnx-community/whisper-base.en';

const api = window.formApi;
const $ = s => document.querySelector(s);
const pad = n => String(n).padStart(2, '0');
const clock = (d = new Date()) => pad(d.getHours()) + ':' + pad(d.getMinutes());
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

let asr = null, llm = null, llmId = '', gpu = false, f16 = false, loading = false;
let size = localStorage.getItem('scribe-size') || '1B';

/* ---------- status helpers ---------- */
function status(t) { $('#scrStat').textContent = t; }
function bar(p) { const b = $('#scrBar'); b.hidden = p == null; if (p != null) b.firstElementChild.style.width = Math.round(p * 100) + '%'; }
function setBusy() {
  const ready = !!(asr && (llm ? llmId === modelId() : !gpu));
  $('#scrRec').disabled = !asr || loading;
  $('#scrSug').disabled = !llm || loading || suggesting || llmId !== modelId();
  $('#scrLoad').disabled = loading;
  $('#scrLoad').textContent = ready ? 'Models loaded' : loading ? 'Loading…' : 'Download & load models';
  document.querySelectorAll('[data-size]').forEach(b => b.setAttribute('aria-pressed', b.dataset.size === size));
}

async function checkEnv() {
  const lines = [];
  if (!window.isSecureContext) lines.push('This page must be opened over https for the microphone to work.');
  if (navigator.gpu) {
    try {
      const a = await navigator.gpu.requestAdapter();
      gpu = !!a; f16 = !!a?.features?.has('shader-f16');
    } catch (_) { gpu = false; }
  }
  lines.push(gpu ? `WebGPU available${f16 ? ' (fast 16-bit maths)' : ''}.` : 'WebGPU is not available, so the Llama step can\'t run here. On iPad, update to iPadOS 26 and use Safari.');
  try {
    const W = await import(WL_URL);
    const id = modelId();
    if (await W.hasModelInCache(id)) lines.push(`Llama 3.2 ${size} is already saved on this device.`);
  } catch (_) { /* offline before first load, or library not cached yet */ }
  $('#scrEnv').textContent = lines.join(' ');
}
const modelId = () => `Llama-3.2-${size}-Instruct-${f16 ? 'q4f16_1' : 'q4f32_1'}-MLC`;

/* ---------- loading models ---------- */
async function loadModels() {
  if (loading) return;
  loading = true; setBusy();
  try { await navigator.storage?.persist?.(); } catch (_) {}
  try {
    if (!asr) {
      status('Loading speech model (Whisper)…'); bar(0);
      const T = await import(TF_URL);
      T.env.allowLocalModels = false;
      const files = {};
      const progress_callback = p => {
        if (p.status === 'progress' && p.total) {
          files[p.file] = [p.loaded, p.total];
          const v = Object.values(files), got = v.reduce((a, x) => a + x[0], 0), tot = v.reduce((a, x) => a + x[1], 0);
          bar(got / tot); status(`Speech model: ${(got / 1e6).toFixed(0)} of ${(tot / 1e6).toFixed(0)} MB`);
        }
      };
      try {
        asr = await T.pipeline('automatic-speech-recognition', ASR_MODEL, gpu
          ? { device: 'webgpu', dtype: { encoder_model: 'fp32', decoder_model_merged: 'q4' }, progress_callback }
          : { device: 'wasm', dtype: 'q8', progress_callback });
      } catch (e) {
        console.warn('Whisper on WebGPU failed, using CPU', e);
        asr = await T.pipeline('automatic-speech-recognition', ASR_MODEL, { device: 'wasm', dtype: 'q8', progress_callback });
      }
    }
    if (gpu && (!llm || llmId !== modelId())) {
      status(`Loading Llama 3.2 ${size}…`); bar(0);
      const W = await import(WL_URL);
      if (llm) { try { await llm.unload(); } catch (_) {} llm = null; }
      llmId = modelId();
      llm = await W.CreateMLCEngine(llmId, {
        initProgressCallback: r => { bar(r.progress); status(r.text.replace(/\[.*?\]\s*/g, '')); },
      });
    }
    bar(null);
    status(llm ? 'Ready. Models are saved on this device and will load without internet next time.' : 'Speech is ready. The Llama step needs WebGPU, so type or tap the form from the transcript.');
  } catch (e) {
    console.error(e); bar(null);
    status('Couldn\'t load the models: ' + (e.message || e) + '. Check the internet connection for the first download, then try again.');
  }
  loading = false; setBusy(); checkEnv();
}

/* ---------- recording ---------- */
let stream, ctx, src, proc, chunks = [], chunkLen = 0, rate = 48000, chunkStart = null, recStart = 0, tick, queue = [], pumping = false, recording = false;

function resample(x, from, to) {
  if (from === to) return x;
  const n = Math.round(x.length * to / from), out = new Float32Array(n), r = from / to;
  for (let i = 0; i < n; i++) { const p = i * r, j = Math.floor(p), f = p - j; out[i] = (x[j] || 0) * (1 - f) + (x[j + 1] || 0) * f; }
  return out;
}
const rms = a => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * a[i]; return Math.sqrt(s / a.length); };

function cut() {
  if (!chunkLen) return;
  const all = new Float32Array(chunkLen); let o = 0;
  for (const c of chunks) { all.set(c, o); o += c.length; }
  const at = chunkStart; chunks = []; chunkLen = 0; chunkStart = null;
  if (rms(all) < 0.002) return; // silence: skip, Whisper invents words on silence
  queue.push({ audio: resample(all, rate, 16000), at }); pump();
}

async function pump() {
  if (pumping) return; pumping = true;
  while (queue.length) {
    const { audio, at } = queue.shift();
    $('#scrRecState').textContent = recording ? `Listening · transcribing…` : 'Transcribing the last part…';
    try {
      const out = await asr(audio, { chunk_length_s: 30, stride_length_s: 5 });
      const text = String(out.text || '').replace(/\[[^\]]*\]|\([^)]*\)/g, ' ').replace(/\s+/g, ' ').trim();
      if (text && !/^(thank you\.?|thanks for watching\.?|you)$/i.test(text)) {
        api.set(st => { st.f.scribe_t = ((st.f.scribe_t || '').trim() + `\n[${clock(at)}] ${text}`).trim(); });
        const t = $('#scribe_t'); t.scrollTop = t.scrollHeight;
      }
    } catch (e) { console.error(e); status('Transcription error: ' + (e.message || e)); }
  }
  pumping = false;
  $('#scrRecState').textContent = recording ? 'Listening…' : 'Stopped.';
}

async function startRec() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
  } catch (e) { status('Microphone blocked: allow it in Settings › Safari › Microphone (or for the home-screen app), then try again.'); return; }
  ctx = new (window.AudioContext || window.webkitAudioContext)();
  await ctx.resume(); rate = ctx.sampleRate;
  src = ctx.createMediaStreamSource(stream);
  proc = ctx.createScriptProcessor(4096, 1, 1);
  proc.onaudioprocess = e => {
    const d = e.inputBuffer.getChannelData(0);
    if (!chunkStart) chunkStart = new Date();
    chunks.push(new Float32Array(d)); chunkLen += d.length;
    const secs = chunkLen / rate;
    if ((secs > 8 && rms(d) < 0.01) || secs > 25) cut(); // cut at a pause, or every 25 s
  };
  src.connect(proc); proc.connect(ctx.destination);
  recording = true; recStart = Date.now();
  $('#scrRec').textContent = 'Stop listening'; $('#scrRec').classList.add('on');
  tick = setInterval(() => { const s = Math.floor((Date.now() - recStart) / 1000); $('#scrTime').textContent = `${Math.floor(s / 60)}:${pad(s % 60)}`; }, 500);
  $('#scrRecState').textContent = 'Listening…';
  try { await navigator.wakeLock?.request('screen'); } catch (_) {}
}

function stopRec() {
  recording = false; clearInterval(tick);
  try { proc.disconnect(); src.disconnect(); ctx.close(); } catch (_) {}
  stream?.getTracks().forEach(t => t.stop());
  cut();
  $('#scrRec').textContent = 'Start listening'; $('#scrRec').classList.remove('on');
  if (!pumping) $('#scrRecState').textContent = 'Stopped.';
}

/* ---------- extraction ---------- */
const L = api.lists;
const strEnum = list => ({ type: 'string', enum: ['', ...list] });
const arrEnum = list => ({ type: 'array', items: { type: 'string', enum: list } });
const S = { type: 'string' };
const FIELDS = {
  player_name: S, squad_number: S,
  incident_time: S, call_999_time: S, ambulance_arrived_time: S,
  mechanism: arrEnum(L.MECH), mechanism_details: S,
  injuries: arrEnum(L.INJ), injury_details: S,
  symptoms: arrEnum(L.SYM), symptom_details: S,
  allergies: strEnum(['none', 'has allergies']), allergy_details: S,
  medications: arrEnum(L.MEDS), medication_details: S,
  past_history: arrEnum(L.PMH), past_history_details: S,
  last_food_drink_time: S, last_food_drink: S, events_leading_up: S,
  consciousness_acvpu: strEnum(['A', 'C', 'V', 'P', 'U']),
  gcs_eye: strEnum(['1', '2', '3', '4']), gcs_verbal: strEnum(['1', '2', '3', '4', '5']), gcs_motor: strEnum(['1', '2', '3', '4', '5', '6']),
  resp_rate: S, spo2: S, breathing: strEnum(['air', 'oxygen']), pulse: S, bp_systolic: S, bp_diastolic: S, temperature: S,
  pain_score: strEnum(['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '10']), pupils: strEnum(L.PUP),
  treatments: { type: 'array', items: { type: 'object', properties: { time: S, treatment: S, given_by: S }, required: ['time', 'treatment', 'given_by'] } },
  face_findings: arrEnum(L.FACE),
  handed_over_to: S, destination: S,
};
const SCHEMA = { type: 'object', properties: FIELDS, required: Object.keys(FIELDS) };

const SYS = `You fill in a pitchside medical handover form for a football club, using a transcript of what staff and the player said at the scene.
Each transcript line starts with the clock time it was spoken, like [15:04].
Rules:
- Use only facts that are clearly stated in the transcript. Never guess or invent.
- If something is not stated, use "" for text or [] for lists.
- Times are 24-hour HH:MM. If something happened "just now" or "now", use the time of that line.
- Pick list values only when they clearly match what was said. Put anything else in the matching _details field.
- Numbers as digits only, without units (e.g. "96" for 96 percent).
- GCS: only fill eye, verbal and motor if each part was clearly stated or clearly described.
- treatments: each thing done for the player, with the time it was done and who did it if said.`;

let suggesting = false, sugs = [];

const T = v => { const m = String(v || '').trim().match(/^([01]?\d|2[0-3])\s*[:.h]?\s*([0-5]\d)$/); return m ? pad(+m[1]) + ':' + m[2] : ''; };
const N = (v, lo, hi, dec) => { const x = parseFloat(String(v || '').replace(/[^\d.]/g, '')); return isNaN(x) || x < lo || x > hi ? '' : (dec ? String(Math.round(x * 10) / 10) : String(Math.round(x))); };
const txt = v => String(v || '').trim();
const inList = (arr, list) => [...new Set((Array.isArray(arr) ? arr : []).filter(x => list.includes(x)))];

function build(j) {
  const out = [];
  const f = (label, key, val, append) => { if (val) out.push({ label, show: val, apply: st => { st.f[key] = append && st.f[key] && !st.f[key].includes(val) ? st.f[key] + '; ' + val : val; } }); };
  const c1 = (label, key, val, show) => { if (val) out.push({ label, show: show || val, apply: st => { st.c[key] = val; } }); };
  const cm = (label, key, vals) => { if (vals.length) out.push({ label, show: vals.join(', '), apply: st => { const a = [].concat(st.c[key] || []).filter(x => x !== 'None'); st.c[key] = [...new Set(vals.includes('None') && !a.length ? ['None'] : [...a, ...vals.filter(x => x !== 'None')])]; } }); };

  f('Player name', 'name', txt(j.player_name));
  f('Squad no.', 'num', txt(j.squad_number).replace(/[^\d]/g, ''));
  f('Time of incident', 't_inc', T(j.incident_time));
  f('999 called', 't_999', T(j.call_999_time));
  f('Ambulance arrived', 't_amb', T(j.ambulance_arrived_time));
  cm('Mechanism', 'mech', inList(j.mechanism, L.MECH)); f('Mechanism details', 'mech_t', txt(j.mechanism_details), true);
  cm('Injuries', 'inj', inList(j.injuries, L.INJ)); f('Injury details', 'inj_t', txt(j.injury_details), true);
  cm('Signs & symptoms', 's', inList(j.symptoms, L.SYM)); f('Symptom details', 's_t', txt(j.symptom_details), true);
  if (j.allergies === 'none') c1('Allergies', 'a', 'No known allergies');
  if (j.allergies === 'has allergies') c1('Allergies', 'a', 'Has allergies');
  f('Allergy details', 'a_t', txt(j.allergy_details), true);
  cm('Medications', 'm', inList(j.medications, L.MEDS)); f('Medication details', 'm_t', txt(j.medication_details), true);
  cm('Past history', 'p', inList(j.past_history, L.PMH)); f('Past history details', 'p_t', txt(j.past_history_details), true);
  f('Last food / drink time', 'l_time', T(j.last_food_drink_time));
  f('Last food / drink', 'l_t', txt(j.last_food_drink), true);
  f('Events leading up', 'e_t', txt(j.events_leading_up), true);
  const ac = { A: 'Alert', C: 'New confusion', V: 'Voice', P: 'Pain', U: 'Unresponsive' };
  if (ac[j.consciousness_acvpu]) c1('Consciousness (obs)', 'o_avpu', j.consciousness_acvpu, `${j.consciousness_acvpu} (${ac[j.consciousness_acvpu]})`);
  c1('GCS eye (obs)', 'o_e', ['1', '2', '3', '4'].includes(j.gcs_eye) ? j.gcs_eye : '', 'E' + j.gcs_eye);
  c1('GCS verbal (obs)', 'o_v', ['1', '2', '3', '4', '5'].includes(j.gcs_verbal) ? j.gcs_verbal : '', 'V' + j.gcs_verbal);
  c1('GCS motor (obs)', 'o_m', ['1', '2', '3', '4', '5', '6'].includes(j.gcs_motor) ? j.gcs_motor : '', 'M' + j.gcs_motor);
  f('Resp rate (obs)', 'o_rr', N(j.resp_rate, 0, 80));
  f('SpO₂ % (obs)', 'o_spo2', N(j.spo2, 50, 100));
  if (j.breathing === 'air') c1('Breathing (obs)', 'o_o2', 'air', 'Room air');
  if (j.breathing === 'oxygen') c1('Breathing (obs)', 'o_o2', 'o2', 'On oxygen');
  f('Pulse (obs)', 'o_hr', N(j.pulse, 20, 250));
  f('BP systolic (obs)', 'o_sbp', N(j.bp_systolic, 40, 280));
  f('BP diastolic (obs)', 'o_dbp', N(j.bp_diastolic, 20, 180));
  f('Temperature (obs)', 'o_temp', N(j.temperature, 30, 43, true));
  c1('Pain score (obs)', 'o_pain', /^(10|\d)$/.test(j.pain_score || '') ? j.pain_score : '', j.pain_score + '/10');
  c1('Pupils (obs)', 'o_pup', L.PUP.includes(j.pupils) ? j.pupils : '');
  for (const t of Array.isArray(j.treatments) ? j.treatments : []) {
    const w = txt(t?.treatment); if (!w) continue;
    const time = T(t.time), by = txt(t.given_by);
    out.push({ label: 'Treatment', show: `${time || 'time not said'} · ${w}${by ? ' (' + by + ')' : ''}`, apply: st => { st.tx.push({ t: time || clock(), w, by }); } });
  }
  cm('Face findings', 'face', inList(j.face_findings, L.FACE));
  f('Handed over to', 'h_rx', txt(j.handed_over_to));
  f('Destination', 'h_dest', txt(j.destination));
  return out;
}

// Parse model output; if it was cut off, close open strings/brackets and keep what's complete.
function parseLoose(raw) {
  try { return JSON.parse(raw); } catch (_) {}
  let s = raw, stack = [], inStr = false, esc = false;
  for (const ch of s) {
    if (inStr) { if (esc) esc = false; else if (ch === '\\') esc = true; else if (ch === '"') inStr = false; continue; }
    if (ch === '"') inStr = true; else if (ch === '{' || ch === '[') stack.push(ch); else if (ch === '}' || ch === ']') stack.pop();
  }
  if (inStr) s += '"';
  s = s.replace(/,\s*$/, '').replace(/,\s*"[^"]*"\s*:?\s*$/, '');
  while (stack.length) s += stack.pop() === '{' ? '}' : ']';
  try { return JSON.parse(s); } catch (e) { throw new Error('the model\'s answer was incomplete'); }
}

function renderSugs() {
  $('#scrSugs').innerHTML = sugs.length ? sugs.map((s, i) => `<li><span><b>${esc(s.label)}</b><br>${esc(s.show)}</span><button type="button" class="now" data-acc="${i}">Add</button><button type="button" class="x" data-skip="${i}" aria-label="Skip">×</button></li>`).join('') : '';
  $('#scrAll').hidden = sugs.length < 2;
}

async function suggest() {
  const t = (api.st().f.scribe_t || '').trim();
  if (!t) { status('Nothing in the transcript yet.'); return; }
  suggesting = true; setBusy(); sugs = []; renderSugs();
  status(`Llama 3.2 ${size} is reading the transcript…`);
  const started = Date.now();
  try {
    const r = await llm.chat.completions.create({
      messages: [{ role: 'system', content: SYS }, { role: 'user', content: 'Transcript:\n' + t.slice(-9000) }],
      temperature: 0, max_tokens: 2500, frequency_penalty: 0.3,
      response_format: { type: 'json_object', schema: JSON.stringify(SCHEMA) },
    });
    const raw = r.choices[0].message.content;
    window.__scribeLast = { raw, usage: r.usage, finish: r.choices[0].finish_reason };
    const j = parseLoose(raw);
    sugs = build(j); renderSugs();
    status(sugs.length ? `${sugs.length} suggestions in ${Math.round((Date.now() - started) / 1000)} s. Check each one before you add it. Observations go into the entry boxes; tap "Save this set" to record them.` : 'No form details found in the transcript.');
  } catch (e) { console.error(e); status('Couldn\'t read the transcript: ' + (e.message || e)); }
  suggesting = false; setBusy();
}

function accept(i) { const s = sugs[i]; if (!s) return; api.set(s.apply); sugs.splice(i, 1); renderSugs(); }

/* ---------- wiring ---------- */
$('#scrLoad').onclick = loadModels;
$('#scrRec').onclick = () => recording ? stopRec() : startRec();
$('#scrSug').onclick = suggest;
$('#scrAll').onclick = () => { api.set(st => sugs.forEach(s => s.apply(st))); sugs = []; renderSugs(); status('All suggestions added. Check the form.'); };
$('#scrClr').onclick = () => { api.set(st => { st.f.scribe_t = ''; }); sugs = []; renderSugs(); };
$('#scrSugs').addEventListener('click', e => {
  const a = e.target.closest('[data-acc]'), s = e.target.closest('[data-skip]');
  if (a) accept(+a.dataset.acc);
  if (s) { sugs.splice(+s.dataset.skip, 1); renderSugs(); }
});
document.querySelectorAll('[data-size]').forEach(b => b.onclick = () => {
  size = b.dataset.size; localStorage.setItem('scribe-size', size); setBusy(); checkEnv();
  if (llm && llmId !== modelId()) status(`Tap "Download & load models" to switch to Llama 3.2 ${size}.`);
});
setBusy(); checkEnv();

"use strict";

/* Pure JavaScript software checks. No browser, camera, network, SDK or audio
 * device is started. The actual app.js is evaluated against a small DOM/fetch
 * double; these checks do not replace browser rendering/accessibility QA.
 * Run with node, or Code.exe using child-only ELECTRON_RUN_AS_NODE=1.
 */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const web = path.resolve(__dirname, "../web");
const source = fs.readFileSync(path.join(web, "app.js"), "utf8");
const html = fs.readFileSync(path.join(web, "index.html"), "utf8");
const script = new vm.Script(source, {filename: "actual-web-app.js"});
const clone = (value) => JSON.parse(JSON.stringify(value));
const deferred = () => { let resolve, reject; const promise = new Promise((ok, fail) => {resolve = ok; reject = fail;}); return {promise, resolve, reject}; };
const flush = () => new Promise((resolve) => setImmediate(resolve));

class Element {
  constructor(tag = "DIV", attrs = "") {
    this.tagName = tag.toUpperCase(); this.children = []; this.listeners = {};
    this.textContent = ""; this.className = ""; this.style = {}; this.dataset = {};
    this.attributes = {}; this.disabled = /\bdisabled\b/.test(attrs);
    this.hidden = /\bhidden\b/.test(attrs); this.checked = /\bchecked\b/.test(attrs);
    this.value = ""; this.src = "";
    this.canvasCalls = [];
    this.classList = {toggle: (name, enabled) => {
      const values = new Set(this.className.split(/\s+/).filter(Boolean));
      if (enabled) values.add(name); else values.delete(name);
      this.className = [...values].join(" ");
    }};
  }
  get firstElementChild() { return this.children[0]; }
  addEventListener(name, callback) { (this.listeners[name] ||= []).push(callback); }
  trigger(name, event = {}) { return Promise.all((this.listeners[name] || []).map((callback) => callback(event))); }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  setAttribute(name, value) { this.attributes[name] = value; }
  removeAttribute(name) { delete this.attributes[name]; if (name === "src") this.src = ""; }
  cloneNode() { const e = new Element(this.tagName); e.className = this.className; e.children = this.children.map(c => c.cloneNode ? c.cloneNode(true) : {...c}); return e; }
  getContext() {
    if (this.tagName !== "CANVAS") return null;
    if (!this.canvasContext) {
      const ctx = {}; this.canvasContext = ctx;
      for (const op of ["clearRect","fillRect","beginPath","moveTo","lineTo","stroke","fillText","arc","fill"]) ctx[op] = (...args) => this.canvasCalls.push({op,args,fillStyle:ctx.fillStyle});
    }
    return this.canvasContext;
  }
}

function state(now = 1, extra = {}) {
  const value = {
    now, session_id: "session-one", phase: "idle", proposal_id: null, proposal: null,
    can_confirm: false, stopped: false, restart_required: false,
    requires_operator_check: false, observation: {label: "UNKNOWN", confidence: 0},
    gate: {pending: null, candidate: null, confirmation_deadline: null},
    backend: {ready: true, source: "mock_sdk", mode: "mock"}, last_events: [],
    desk: {mode: "mock", input_source: "idle", input_label: "UNKNOWN", camera: {running: false},
      audio_cue: null, audio_epoch: 0, log_file: "memory-only.jsonl", last_error: null},
    ...extra,
  };
  return value;
}
function proposal(now = 2, extra = {}) {
  return state(now, {
    phase: "awaiting_confirmation", proposal_id: "proposal-one", can_confirm: true,
    proposal: {signal: "CALL", deadline: now + 6, human_confirmed: false},
    gate: {pending: "CALL", candidate: null, confirmation_deadline: now + 6},
    observation: {label: "CALL", confidence: .9}, ...extra,
  });
}
function response(data, status = 200) {
  return {ok: status >= 200 && status < 300, status,
    json: async () => clone(data), arrayBuffer: async () => new ArrayBuffer(16),
    blob: async () => ({type: "image/jpeg", test_only: true})};
}

async function harness(initial = state()) {
  const elements = new Map();
  for (const match of html.matchAll(/<([a-z][a-z0-9]*)\b([^>]*\bid="([^"]+)"[^>]*)>/gi)) {
    assert(!elements.has(match[3]), `duplicate HTML id: ${match[3]}`);
    elements.set(match[3], new Element(match[1], match[2]));
  }
  const element = (id) => { assert(elements.has(id), `unknown DOM id: ${id}`); return elements.get(id); };
  element("preview-symbol").append(new Element("SVG"));
  element("camera-index").value = "0"; element("camera-model").value = "lite";
  element("camera-scheme").value = "crane";
  element("sensor-mode").value = "mock";
  element("task-persona").value = "standard";
  const signals = ["CALL", "HOLD", "DONE"].map((signal) => {const e = new Element("BUTTON", "disabled"); e.dataset.signal = signal; e.append(new Element("SVG")); return e;});
  const steps = [0,1,2,3,4].map(i => {const e = new Element("LI");e.dataset.step = String(i);return e;});
  const documentListeners = {};
  const document = {
    hidden: false, activeElement: new Element("BODY"),
    getElementById: element,
    querySelector(selector) {
      if (selector === 'meta[name="desk-token"]') return {content: "test-csrf-token"};
      const match = selector.match(/^\[data-signal="(CALL|HOLD|DONE)"\] svg$/);
      assert(match, `unexpected selector: ${selector}`);
      return signals.find(e => e.dataset.signal === match[1]).firstElementChild;
    },
    querySelectorAll(selector) { assert(["[data-signal]","[data-step]"].includes(selector)); return selector === "[data-signal]" ? signals : steps; },
    createElement: tag => new Element(tag),
    createTextNode: text => ({textContent: text}),
    addEventListener: (name, callback) => {(documentListeners[name] ||= []).push(callback);},
  };
  const calls = [], sounds = [], clipboardWrites = [], timers = new Map(), microphoneCalls = [], microphoneProcessors = [], audioContexts = [], windowListeners = {}; let timerId = 0;
  let fetchHandler = async (url) => {if (url === "/api/state") return response(initial); if (url.startsWith("/audio/")) return response({}); throw new Error(`unconfigured mocked URL: ${url}`);};
  let decodeHandler = async () => ({duration: 3});
  class FakeAudioContext {
    constructor() {this.state = "suspended"; this.destination = {}; this.sampleRate = 48000; audioContexts.push(this);}
    async resume() {this.state = "running";}
    async close() {this.state = "closed";}
    createMediaStreamSource() {this.microphone=true; return {connect(){},disconnect(){}};}
    createScriptProcessor() {const node = {connect(){},disconnect(){},onaudioprocess:null}; microphoneProcessors.push(node); return node;}
    createGain() {return {gain:{value:1},connect(){},disconnect(){}};}
    decodeAudioData(bytes) {return decodeHandler(bytes);}
    createBufferSource() {
      const sound = {started:false,stopped:false,connect(){},start(){this.started=true;},stop(){this.stopped=true;}};
      sounds.push(sound); return sound;
    }
  }
  const context = vm.createContext({
    console, document, AbortController, crypto:require("node:crypto").webcrypto,
    btoa:value => Buffer.from(value,"binary").toString("base64"),
    window: {AudioContext:FakeAudioContext,addEventListener(name,callback){(windowListeners[name] ||= []).push(callback);}},
    navigator: {clipboard:{writeText:async text => {clipboardWrites.push(text);}}},
    URL: {createObjectURL: () => "blob:test-frame",revokeObjectURL(){}},
    setTimeout: (fn, ms) => {const id = ++timerId; timers.set(id,{fn,ms}); return id;},
    clearTimeout: id => timers.delete(id),
    fetch: async (url, options) => {calls.push({url, options}); return fetchHandler(url, options);},
  });
  script.runInContext(context);
  await flush();
  return {context, element, signals, sounds, calls, clipboardWrites, document, documentListeners, windowListeners, microphoneCalls, audioContexts, timers,
    setFetch: fn => {fetchHandler = fn;}, setDecode: fn => {decodeHandler = fn;},
    update: value => context.applySnapshot(clone(value)),
    enableMicrophone(handler) {context.navigator.mediaDevices = {getUserMedia:async options => {microphoneCalls.push(options); return handler();}}; context.renderControls();},
    feedMicrophone(samples) {microphoneProcessors.at(-1)?.onaudioprocess?.({inputBuffer:{getChannelData:() => samples}});},
    async enableAudio() {element("local-audio").checked = true; await element("local-audio").trigger("change"); await flush();},
  };
}

const tests = [];
function test(name, callback) { tests.push({name, callback}); }

test("initial state disables confirmation and leaves local audio off", async () => {
  const h = await harness();
  assert.equal(h.element("confirm").disabled, true);
  assert.equal(h.element("reject").disabled, true);
  assert.equal(h.element("local-audio").checked, false);
  assert.equal(h.element("camera-start").disabled, false);
  assert.equal(h.calls.filter(c => c.options?.method === "POST").length, 0);
});
test("confirmation sends current correlation IDs and token exactly once while pending", async () => {
  const h = await harness(); h.update(proposal());
  assert.equal(h.element("confirm").disabled, false);
  const pending = deferred(); h.setFetch(async () => pending.promise);
  const first = h.context.perform("confirm");
  const second = h.context.perform("confirm");
  const posts = h.calls.filter(c => c.options?.method === "POST");
  assert.equal(posts.length, 1);
  assert.deepEqual(JSON.parse(posts[0].options.body), {action:"confirm",session_id:"session-one",proposal_id:"proposal-one"});
  assert.equal(posts[0].options.headers["X-Desk-Token"], "test-csrf-token");
  assert.equal(h.element("confirm").disabled, true);
  pending.resolve(response(proposal(3,{phase:"reply_pending",can_confirm:false})));
  await Promise.all([first, second]);
  assert.equal(h.element("confirm").disabled, true);
});
test("pre-echo and stale state cannot enable confirmation", async () => {
  const h = await harness(); h.update(proposal(10,{phase:"echo_settling",can_confirm:false}));
  await h.context.perform("confirm");
  assert.equal(h.calls.filter(c => c.options?.method === "POST").length, 0);
  h.update(proposal(11)); assert.equal(h.element("confirm").disabled, false);
  h.update(state(9)); assert.equal(h.element("confirm").disabled, false);
  h.update(state(12,{session_id:"session-two"}));
  h.update(proposal(11)); assert.equal(h.element("confirm").disabled, true);
});
test("state fetch failure disables confirmation and input immediately", async () => {
  const h = await harness(); h.update(proposal());
  h.setFetch(async () => {throw new Error("simulated disconnected response");});
  await h.context.pollState();
  assert.equal(h.element("connection-error").hidden, false);
  assert.equal(h.element("confirm").disabled, true);
  assert.equal(h.element("camera-start").disabled, true);
  assert(h.signals.every(e => e.disabled));
  assert.equal(h.element("stop").disabled, false, "stop remains available for a known session");
});
test("HTTP action errors are visible and do not claim confirmation", async () => {
  const h = await harness(); h.update(proposal());
  h.setFetch(async () => response({error:"古い提案です"},409));
  await h.context.perform("confirm");
  assert.equal(h.element("action-error").hidden, false);
  assert.equal(h.element("action-error").textContent,"古い提案です");
  assert.equal(h.element("phase-badge").textContent,"確認待ち");
});
test("live mode hides demo and disables local audio", async () => {
  const s = state(); s.desk.mode = "live"; s.backend.mode = "live"; s.backend.source = "live_sdk";
  const h = await harness(s);
  assert.equal(h.element("demo-section").hidden,true);
  assert(h.signals.every(e => e.disabled));
  assert.equal(h.element("local-audio").disabled,true);
  assert.equal(h.element("mode-badge").textContent,"実機接続モード");
});

test("cancellation messages use current proposal reasons and explain recovery", async () => {
  const h = await harness(); let now = 2;
  for (const [reason,words] of [["tracking_lost",/肩・肘・手首.*カメラ/],["observation_gap",/更新が途切れ/],["signal_changed",/別の姿勢/],["neutral",/腕を下げた姿勢/],["confirmation_deadline",/受付期限/],["timeout",/受付期限/]]) {
    const s = proposal(now++,{phase:"cancelled",can_confirm:false});
    s.last_events = [{kind:"workflow_cancelled",session_id:s.session_id,proposal_id:s.proposal_id,reason,at:s.now}];
    h.update(s);
    assert.match(h.element("workflow-message").textContent,words);
    assert.equal(h.element("confirm").disabled,true);
    assert.match(h.element("confirmation-help").textContent,/取り消されました/);
  }
  assert.equal(h.calls.filter(c => c.options?.method === "POST").length,0);
});

test("foreign cancellation reasons cannot replace the current message or operator check", async () => {
  const s = proposal(2,{phase:"cancelled",can_confirm:false});
  s.last_events = [
    {kind:"workflow_cancelled",session_id:"old-session",proposal_id:s.proposal_id,reason:"tracking_lost"},
    {kind:"workflow_cancelled",session_id:s.session_id,proposal_id:"old-proposal",reason:"observation_gap"},
  ];
  const h = await harness(s);
  assert.equal(h.element("workflow-message").textContent,"取り消しました。いったん両腕を下げて、合図をやり直してください。");
  s.now = 3; s.desk.mode = "live"; s.requires_operator_check = true;
  s.last_events.push({kind:"workflow_cancelled",session_id:s.session_id,proposal_id:s.proposal_id,reason:"tracking_lost"});
  h.update(s);
  assert.match(h.element("workflow-message").textContent,/機体の状態を現地で確認/);
  assert.doesNotMatch(h.element("workflow-message").textContent,/やり直して/);
});

test("manual keyboard help explains focus and halfwidth Y without changing the gate", async () => {
  const h = await harness();
  h.element("camera-scheme").value = "demo"; h.update(state(1.5));
  assert.match(h.element("confirmation-help").textContent,/入力欄や選択欄.*余白.*半角Y/);
  h.update(proposal());
  assert.match(h.element("confirmation-help").textContent,/余白を一度クリック.*半角Yを1回/);
  assert.equal(h.element("decision-buttons").hidden,false);
  assert.equal(h.element("handsign-instructions").hidden,true);
  assert.equal(h.calls.filter(c => c.options?.method === "POST").length,0);
});

test("handsign mode hides and blocks manual confirmation and result review actions", async () => {
  const s = proposal(2,{confirmation_mode:"handsign"}); // Even an inconsistent can_confirm cannot expose a manual path.
  s.desk.mode = "live";
  s.desk.result_review = {status:"pending",proposal_id:s.proposal_id};
  const h = await harness(s);
  assert.equal(h.element("decision-buttons").hidden,true);
  assert.equal(h.element("confirm").disabled,true);
  assert.equal(h.element("reject").disabled,true);
  assert.equal(h.element("result-review").hidden,true);
  assert.equal(h.element("review-accept").disabled,true);
  assert.equal(h.element("review-reject").disabled,true);
  assert.equal(h.element("deadline").hidden,true);
  assert.equal(h.element("handsign-instructions").hidden,true);
  assert.match(h.element("camera-scheme-help").textContent,/繰り返し動かす必要はありません.*ポーズ/);
  assert.match(h.element("mode-badge").textContent,/合図で開始/);
  assert.match(h.element("confirmation-help").textContent,/確認ボタンやYキーは使いません/);
  for (const action of ["confirm","reject","result_review"]) await h.context.perform(action,{accepted:true});
  for (const key of ["Y","N"]) h.documentListeners.keydown[0]({key,repeat:false,preventDefault(){throw new Error("no manual keyboard action");}});
  assert.equal(h.calls.filter(c => c.options?.method === "POST").length,0);
});

test("handsign phases keep echo and neutral prompts without claiming observed completion", async () => {
  const s = proposal(2,{confirmation_mode:"handsign",phase:"echo_settling",can_confirm:false});
  s.desk.mode = "live";
  const h = await harness(s);
  assert.match(h.element("workflow-message").textContent,/復唱.*同じ姿勢/);
  assert.match(h.element("intro-flow").textContent,/合図を復唱.*両腕を下げて/);
  assert.equal(h.element("confirmation-step-label").textContent,"開始案内");
  assert.equal(h.element("result-step-label").textContent,"次の合図");
  assert.equal(h.element("cancel").disabled,false);
  s.now = 3; s.phase = "reply_pending"; h.update(s);
  assert.match(h.element("workflow-message").textContent,/復唱後も同じ合図/);
  assert.doesNotMatch(h.element("workflow-message").textContent,/確認を受け付け/);
  s.now = 4; s.phase = "completed"; s.needs_neutral_after_review = true; s.gate.pending = null;
  s.desk.result_review = {status:"unverified",human_reported_motion_completed:false};
  h.update(s);
  assert.equal(h.element("result-review").hidden,true);
  assert.equal(h.element("phase-badge").textContent,"両腕を下げて次へ");
  assert.match(h.element("workflow-message").textContent,/APIが応答.*実際の動作完了は未検証.*両腕を下げて/);
  assert.match(h.element("scope-label").textContent,/実動作は未検証/);
  assert.match(h.element("result-detail").textContent,/実動作は未検証/);
  assert.equal(h.element("cancel").disabled,true);
  assert.equal(h.element("quick-stop").disabled,false);
  assert.equal(h.element("restart").disabled,false,"unverified API results do not require a result-review click");
  assert.equal(h.element("result-detail-label").textContent,"動作の検証");
  assert.equal(h.calls.filter(c => c.options?.method === "POST").length,0,"state changes never send confirmation actions");
});

test("handsign startup waits for neutral without starting the camera or any action", async () => {
  const s = state(1,{confirmation_mode:"handsign",needs_neutral_after_review:true});
  s.desk.mode = "live";
  const h = await harness(s);
  assert.equal(h.element("handsign-instructions").hidden,true);
  assert.match(h.element("camera-scheme-help").textContent,/繰り返し動かす必要はありません.*ポーズ/);
  h.element("camera-scheme").value = "demo"; s.now = 1.5; h.update(s);
  assert.equal(h.element("handsign-instructions").hidden,false);
  assert.match(h.element("workflow-message").textContent,/まず両腕を下げて.*中立/);
  assert.equal(h.element("camera-start").disabled,false);
  assert.equal(h.element("source-badge").textContent,"入力待ち");
  assert.equal(h.element("decision-buttons").hidden,true);
  assert.doesNotMatch(h.element("persona-status").textContent,/確認手順/);
  s.now = 2; s.needs_neutral_after_review = false; h.update(s);
  assert.match(h.element("workflow-message").textContent,/合図を.*保持すると、復唱/);
  assert.equal(h.calls.filter(c => c.options?.method === "POST").length,0);
});

test("first direct live snapshot defaults to Full without starting or overwriting later choices", async () => {
  const s = state(1,{confirmation_mode:"handsign"}); s.desk.mode = "live";
  const h = await harness(s);
  assert.equal(h.element("camera-model").value,"full");
  assert.equal(h.calls.filter(c => c.options?.method === "POST").length,0);
  h.setFetch(async () => response({...s,now:2}));
  await h.element("camera-start").trigger("click");
  assert.equal(JSON.parse(h.calls.find(c => c.options?.method === "POST").options.body).variant,"full");
  h.element("camera-model").value = "lite";
  h.update({...s,now:3}); h.update({...s,now:4,session_id:"session-two"});
  assert.equal(h.element("camera-model").value,"lite","polls and new sessions preserve the user's selection");
  assert.equal(h.calls.filter(c => c.options?.method === "POST").length,1);
  const manual = await harness();
  manual.update({...s,now:2});
  assert.equal(manual.element("camera-model").value,"lite","only the first valid snapshot selects the default");
});

test("handsign tracking grace reports waiting without enabling or sending any action", async () => {
  const s = proposal(2,{confirmation_mode:"handsign",phase:"reply_settling",can_confirm:false,tracking_grace_active:true});
  s.desk.mode = "live";
  const h = await harness(s);
  assert.match(h.element("workflow-message").textContent,/読み取りが一時的に途切れ.*次の要求は送りません/);
  assert.equal(h.element("confirm").disabled,true);
  assert.equal(h.element("cancel").disabled,false);
  assert.equal(h.element("quick-stop").disabled,false);
  s.now = 3; s.requires_operator_check = true; h.update(s);
  assert.match(h.element("workflow-message").textContent,/機体の状態を現地で確認/);
  s.now = 4; s.requires_operator_check = false; s.tracking_grace_active = false; h.update(s);
  assert.match(h.element("workflow-message").textContent,/作業開始を案内/);
  assert.equal(h.calls.filter(c => c.options?.method === "POST").length,0);
});

test("handsign mode keeps cancellation and the camera-adjacent stop as explicit actions", async () => {
  const s = proposal(2,{confirmation_mode:"handsign",phase:"echo_settling",can_confirm:false});
  const h = await harness(s);
  h.setFetch(async (_url,options) => {
    const action = JSON.parse(options.body).action;
    return response({...s,now:action === "cancel" ? 3 : 4,phase:action === "cancel" ? "cancelled" : "stopped",stopped:action === "stop"});
  });
  await h.element("cancel").trigger("click");
  await h.element("quick-stop").trigger("click");
  assert.deepEqual(h.calls.filter(c => c.options?.method === "POST").map(c => JSON.parse(c.options.body)),[
    {action:"cancel",session_id:s.session_id},{action:"stop",session_id:s.session_id},
  ]);
  assert.equal(h.element("quick-stop").disabled,true);
  assert.equal(h.element("stop").disabled,true);
});
test("current local audio cue plays once and epoch cancellation stops it", async () => {
  const h = await harness(); await h.enableAudio();
  const s = proposal(2,{phase:"echo_settling",can_confirm:false});
  s.desk.audio_cue = {request_id:"speech-1",clip:"call_echo",session_id:s.session_id,proposal_id:s.proposal_id,sequence:1};
  h.update(s); await flush();
  assert.equal(h.sounds.length,1); assert.equal(h.sounds[0].started,true);
  s.now = 3; h.update(s); await flush(); assert.equal(h.sounds.length,1);
  s.now = 4; s.phase = "cancelled"; s.desk.audio_epoch = 1; s.desk.audio_cue = null;
  h.update(s); await flush(); assert.equal(h.sounds[0].stopped,true);
});
test("delayed audio decode cannot play into a newer session", async () => {
  const h = await harness(); await h.enableAudio();
  const decoding = deferred(); h.setDecode(() => decoding.promise);
  const s = proposal(2,{phase:"echo_settling",can_confirm:false});
  s.desk.audio_cue = {request_id:"speech-old",clip:"call_echo",session_id:s.session_id,proposal_id:s.proposal_id,sequence:1};
  h.update(s); await flush();
  h.update(state(3,{session_id:"session-two"}));
  decoding.resolve({duration:3}); await flush();
  assert.equal(h.sounds.length,0);
});
test("delayed echo decode cannot start after its workflow phase ends", async () => {
  for (const nextPhase of ["awaiting_confirmation","reply_pending","reply_settling"]) {
    const h = await harness(); await h.enableAudio();
    const decoding = deferred(); h.setDecode(() => decoding.promise);
    const s = proposal(2,{phase:"echo_settling",can_confirm:false});
    s.desk.audio_cue = {request_id:"speech-delayed",clip:"call_echo",session_id:s.session_id,proposal_id:s.proposal_id,sequence:1};
    h.update(s); await flush();
    s.now = 3; s.phase = nextPhase; h.update(s);
    decoding.resolve({duration:3}); await flush();
    assert.equal(h.sounds.length,0,`old echo must not start in ${nextPhase}`);
  }
});
test("retained echo and reply cues require their own matching phase", async () => {
  for (const [clip, phase] of [["call_echo","reply_settling"],["call_confirmed","echo_settling"]]) {
    const h = await harness(); await h.enableAudio();
    const s = proposal(2,{phase,can_confirm:false});
    s.desk.audio_cue = {request_id:"wrong-phase",clip,session_id:s.session_id,proposal_id:s.proposal_id,sequence:1};
    h.update(s); await flush(); assert.equal(h.sounds.length,0);
  }
});
test("foreign proposal and retained past audio cues never start playback", async () => {
  const h = await harness(); await h.enableAudio();
  const s = proposal(2,{phase:"echo_settling",can_confirm:false});
  s.desk.audio_cue = {request_id:"foreign",clip:"call_echo",session_id:s.session_id,proposal_id:"wrong-proposal",sequence:1};
  h.update(s); await flush(); assert.equal(h.sounds.length,0);
  s.now = 3; s.phase = "awaiting_confirmation"; s.desk.audio_cue.proposal_id = s.proposal_id;
  h.update(s); await flush(); assert.equal(h.sounds.length,0);
});
test("enabling local audio does not replay an existing cue", async () => {
  const h = await harness();
  const s = proposal(2,{phase:"echo_settling",can_confirm:false});
  s.desk.audio_cue = {request_id:"already-present",clip:"call_echo",session_id:s.session_id,proposal_id:s.proposal_id,sequence:1};
  h.update(s); await h.enableAudio(); s.now = 3; h.update(s); await flush();
  assert.equal(h.sounds.length,0);
});
test("old camera response is discarded after source changes", async () => {
  const h = await harness();
  const s = state(2); s.desk.input_source = "camera"; s.desk.camera = {running:true,state:"running"};
  h.update(s);
  const pending = deferred(); h.setFetch(async () => pending.promise);
  const fetchFrame = h.context.pollFrame();
  h.update(state(3)); pending.resolve(response({})); await fetchFrame;
  assert.equal(h.element("camera-frame").hidden,true);
  assert.equal(h.element("camera-frame").src,"");
});
test("keyboard repeat and input focus do not trigger confirmation", async () => {
  const h = await harness(); h.update(proposal());
  const handler = h.documentListeners.keydown[0];
  let prevented = false;
  handler({key:"y",repeat:true,preventDefault(){prevented=true;}});
  h.document.activeElement = new Element("SELECT");
  handler({key:"y",repeat:false,preventDefault(){prevented=true;}});
  assert.equal(prevented,false);
  assert.equal(h.calls.filter(c => c.options?.method === "POST").length,0);
});
test("live holding or in-flight motion disables restart but mock permits restart", async () => {
  const h = await harness();
  let now = 2;
  for (const extra of [
    {phase:"holding"},
    {phase:"gesture_pending",inflight:{request:{operation:"gesture"}}},
    {phase:"release_pending",inflight:{request:{operation:"release"}}},
    {phase:"failed",requires_operator_check:true},
  ]) {
    const s = state(now++,extra);
    s.desk.mode = "live";
    h.update(s); assert.equal(h.element("restart").disabled,true);
    s.now = now++; s.desk.mode = "mock"; h.update(s); assert.equal(h.element("restart").disabled,false);
  }
});
test("Y confirmation works after a demo button receives focus", async () => {
  const h = await harness(); h.update(proposal());
  h.setFetch(async () => response(proposal(3,{phase:"reply_pending",can_confirm:false})));
  h.document.activeElement = h.signals[0];
  let prevented = false;
  h.documentListeners.keydown[0]({key:"Y",repeat:false,preventDefault(){prevented=true;}});
  await flush();
  const posts = h.calls.filter(c => c.options?.method === "POST");
  assert.equal(prevented,true); assert.equal(posts.length,1);
  assert.equal(JSON.parse(posts[0].options.body).action,"confirm");
});
test("editable content keeps Y as typing instead of confirming", async () => {
  const h = await harness(); h.update(proposal());
  h.document.activeElement = new Element("DIV"); h.document.activeElement.isContentEditable = true;
  h.documentListeners.keydown[0]({key:"Y",repeat:false,preventDefault(){throw new Error("typing must be preserved");}});
  assert.equal(h.calls.filter(c => c.options?.method === "POST").length,0);
});

test("result review gates new motion and sends only the correlated human decision", async () => {
  const s = proposal(2,{phase:"completed",can_confirm:false,requires_result_review:true});
  s.gate.pending = null;
  s.desk.result_review = {status:"pending",proposal_id:s.proposal_id,session_id:s.session_id,simulated:true};
  const h = await harness(s);
  assert.equal(h.element("result-review").hidden,false);
  assert.equal(h.element("review-accept").disabled,false);
  assert.equal(h.element("restart").disabled,true);
  assert.equal(h.element("camera-start").disabled,true);
  assert(h.signals.every(e => e.disabled));
  assert.equal(h.element("demo-neutral").disabled,false);
  assert.equal(h.element("review-accept").textContent,"模擬結果を確認");
  const pending = deferred(); h.setFetch(async () => pending.promise);
  const one = h.element("review-accept").trigger("click");
  const two = h.element("review-accept").trigger("click");
  const posts = h.calls.filter(c => c.options?.method === "POST");
  assert.equal(posts.length,1);
  assert.deepEqual(JSON.parse(posts[0].options.body),{action:"result_review",session_id:s.session_id,proposal_id:s.proposal_id,accepted:true});
  s.now = 3; s.requires_result_review = false; s.desk.result_review.status = "accepted";
  pending.resolve(response(s)); await Promise.all([one,two]);
  assert.equal(h.element("review-accept").disabled,true);
  assert.equal(h.element("restart").disabled,false);
  assert.equal(h.element("result-detail").textContent,"模擬結果のみ確認済み");
  await h.context.perform("result_review",{accepted:true});
  assert.equal(h.calls.filter(c => c.options?.method === "POST").length,1);
});
test("live result wording requires visible same-side posture and arm return", async () => {
  const s = proposal(2,{phase:"completed",can_confirm:false});
  s.desk.mode = "live"; s.desk.result_review = {status:"pending",simulated:false};
  const h = await harness(s);
  assert.equal(h.element("review-accept").textContent,"同じ姿勢・腕の復帰を確認");
  assert.match(h.element("result-review-description").textContent,/同じ側の腕/);
  assert.equal(h.element("input-pose-symbol").children.length,1);
  assert.equal(h.element("output-pose-symbol").children.length,1);
  s.now = 3; s.desk.result_review = {status:"accepted",simulated:false,human_reported_motion_completed:true};
  h.update(s);
  assert.equal(h.element("result-detail").textContent,"人が目視確認済み");
  assert.match(h.element("result-review-status").textContent,/自動検証ではありません/);
});
test("persona selection remains a draft until restarting the session", async () => {
  const s = state(1,{persona:"standard"});
  const h = await harness(s);
  h.element("persona").value = "kansai"; await h.element("persona").trigger("change");
  assert.equal(h.calls.filter(c => c.options?.method === "POST").length,0);
  s.now = 2; h.update(s);
  assert.equal(h.element("persona").value,"kansai");
  assert.match(h.element("persona-status").textContent,/新しいセッション/);
  h.setFetch(async () => response(state(3,{persona:"kansai",session_id:"session-two"})));
  await h.element("restart").trigger("click");
  const body = JSON.parse(h.calls.find(c => c.options?.method === "POST").options.body);
  assert.deepEqual(body,{action:"restart",session_id:"session-one",persona:"kansai",voice:"metan",speech_rate:"normal"});
  assert.match(h.element("persona-status").textContent,/現在：関西弁/);
});
test("persona audio clips play once and reject non-catalog names", async () => {
  const h = await harness(); await h.enableAudio();
  const s = proposal(2,{phase:"reply_settling",can_confirm:false,persona:"kansai"});
  s.desk.audio_cue = {request_id:"persona-speech",clip:"pose_kansai_call_confirmed",session_id:s.session_id,proposal_id:s.proposal_id};
  h.update(s); await flush(); assert.equal(h.sounds.length,1);
  assert(h.calls.some(c => c.url === "/audio/pose_kansai_call_confirmed.wav"));
  s.now = 3; s.desk.audio_cue.request_id = "invalid-speech"; s.desk.audio_cue.clip = "pose_unknown_call_confirmed";
  h.update(s); await flush(); assert.equal(h.sounds.length,1);
});
test("horizontal pose is shown as observation only with no misleading motion proposal", async () => {
  const s = state(2,{observation:{label:"HOLD",confidence:.99}});
  const h = await harness(s);
  assert.match(h.element("recognized-signal").textContent,/認識のみ/);
  assert.match(h.element("workflow-message").textContent,/送信しません/);
  assert.equal(h.element("pose-match").hidden,true);
  assert.equal(h.element("confirm").disabled,true);
});

function taskPlan(now = 2, extra = {}) {
  return state(now,{can_propose_port_task:false,can_decide_port_task:true,
    task_plan:{plan_id:"plan-one",session_id:"session-one",task:"handsign_support",source:"agent",
      status:"pending",created_at:1,expires_at:120,persona:"kansai",signals:["CALL","DONE"],
      instruction:"関西弁で港湾の合図支援を始めて。",steps:["人が作業内容を確認","カメラで合図を待つ","人が結果を確認"]},...extra});
}

test("instruction copy remains local and never sends an instruction or confirmation", async () => {
  const h = await harness();
  assert.equal(h.element("task-copy").disabled,true);
  h.element("task-instruction").value = "関西弁で港湾の合図支援を始めて。";
  await h.element("task-instruction").trigger("input");
  assert.equal(h.element("task-copy").disabled,false);
  await h.element("task-copy").trigger("click");
  assert.deepEqual(h.clipboardWrites,["関西弁で港湾の合図支援を始めて。"]);
  assert.match(h.element("task-copy-status").textContent,/送信していません/);
  assert.equal(h.calls.filter(c => c.options?.method === "POST").length,0);
});

test("clipboard failure keeps instruction readable and requests manual copy", async () => {
  const h = await harness();
  h.context.navigator.clipboard = null;
  h.element("task-instruction").value = "右腕だけで合図支援を準備して";
  await h.element("task-copy").trigger("click");
  assert.match(h.element("task-copy-status").textContent,/コピーできません/);
  assert.equal(h.element("task-instruction").value,"右腕だけで合図支援を準備して");
  assert.equal(h.calls.filter(c => c.options?.method === "POST").length,0);
});

test("manual task preview sends selected settings and never acts as AI understanding", async () => {
  const h = await harness(state(1,{can_propose_port_task:true,can_decide_port_task:false}));
  h.element("task-persona").value = "gentle";
  h.element("task-done").checked = false;
  h.element("task-instruction").value = "クレーンを動かして";
  const proposed = taskPlan(); proposed.task_plan.source = "manual";
  h.setFetch(async () => response(proposed));
  await h.element("task-propose-manual").trigger("click");
  const body = JSON.parse(h.calls.find(c => c.options?.method === "POST").options.body);
  assert.deepEqual(body,{action:"task_propose_manual",session_id:"session-one",persona:"gentle",signals:["CALL"],voice:"metan",speech_rate:"normal"});
  assert.equal(h.element("task-plan-source").textContent,"手動設定からの提案");
  assert.equal(h.element("task-accept").disabled,false);
  assert.equal(h.element("confirm").disabled,true);
});

test("manual preview requires at least one pose and backend eligibility", async () => {
  const h = await harness(state(1,{can_propose_port_task:true}));
  h.element("task-call").checked = false; h.element("task-done").checked = false;
  await h.element("task-call").trigger("change");
  assert.equal(h.element("task-propose-manual").disabled,true);
  await h.context.perform("task_propose_manual");
  h.element("task-call").checked = true;
  h.update(state(2,{can_propose_port_task:false}));
  await h.context.perform("task_propose_manual");
  assert.equal(h.calls.filter(c => c.options?.method === "POST").length,0);
});

test("human plan acceptance is correlated and cannot be duplicated while pending", async () => {
  const s = taskPlan(); const h = await harness(s);
  const scrolls = []; h.element("input-title").scrollIntoView = options => scrolls.push(clone(options));
  assert.equal(h.element("task-plan-persona").textContent,"関西弁");
  assert.match(h.element("task-plan-signals").textContent,/右腕/);
  assert.equal(h.element("task-plan-steps").children.length,3);
  const pending = deferred(); h.setFetch(async () => pending.promise);
  const one = h.element("task-accept").trigger("click");
  const two = h.element("task-accept").trigger("click");
  const posts = h.calls.filter(c => c.options?.method === "POST");
  assert.equal(posts.length,1);
  assert.deepEqual(JSON.parse(posts[0].options.body),{action:"task_accept",session_id:"session-one",plan_id:"plan-one"});
  assert.equal(scrolls.length,0,"wait for the successful acceptance response before navigating");
  const applied = state(3,{session_id:"session-two",persona:"kansai",can_decide_port_task:false,
    task_plan:{...s.task_plan,status:"accepted",applied_session_id:"session-two"}});
  pending.resolve(response(applied)); await Promise.all([one,two]);
  assert.equal(h.element("task-accept").disabled,true);
  assert.match(h.element("task-plan-next").textContent,/カメラを開始/);
  assert.equal(h.element("persona").value,"kansai");
  assert.deepEqual(scrolls,[{behavior:"smooth",block:"start"}]);
  assert.equal(h.element("camera-start").disabled,false,"camera start stays a separate manual step");
  assert.equal(h.element("source-badge").textContent,"入力待ち");
  await h.context.perform("task_accept");
  assert.equal(h.calls.filter(c => c.options?.method === "POST").length,1);
  assert.equal(scrolls.length,1);
});

test("failed acceptance, rejection and polled accepted plans do not navigate", async () => {
  const s = taskPlan(); const h = await harness(s);
  const scrolls = []; h.element("input-title").scrollIntoView = () => scrolls.push(true);
  h.setFetch(async () => response({error:"計画の期限が切れました"},409));
  await h.element("task-accept").trigger("click");
  assert.equal(scrolls.length,0);
  assert.match(h.element("action-error").textContent,/期限/);
  h.setFetch(async () => response({...s,now:3,can_decide_port_task:false,task_plan:{...s.task_plan,status:"rejected"}}));
  await h.element("task-reject").trigger("click");
  assert.equal(scrolls.length,0);
  h.update(state(4,{session_id:"session-two",task_plan:{...s.task_plan,status:"accepted",applied_session_id:"session-two"}}));
  assert.equal(scrolls.length,0,"polling must not pull the user away from their current position");
  assert.equal(h.calls.filter(c => c.options?.method === "POST").length,2);
});

test("acceptance still succeeds when scrolling is unavailable or throws", async () => {
  for (const scroll of [undefined,() => {throw new Error("unsupported scrolling");}]) {
    const s = taskPlan(); const h = await harness(s);
    h.element("input-title").scrollIntoView = scroll;
    h.setFetch(async () => response(state(3,{session_id:"session-two",task_plan:{...s.task_plan,status:"accepted",applied_session_id:"session-two"}})));
    await h.element("task-accept").trigger("click");
    assert.equal(h.element("action-error").hidden,true);
    assert.equal(h.element("camera-start").disabled,false);
    assert.equal(h.calls.filter(c => c.options?.method === "POST").length,1);
  }
});

test("expired foreign or ineligible plans cannot be accepted or rejected", async () => {
  for (const change of [s => {s.task_plan.expires_at=1;},s => {s.task_plan.session_id="old";},s => {s.can_decide_port_task=false;}]) {
    const s = taskPlan(); change(s); const h = await harness(s);
    assert.equal(h.element("task-accept").disabled,true);
    assert.equal(h.element("task-reject").disabled,true);
    await h.context.perform("task_accept"); await h.context.perform("task_reject");
    assert.equal(h.calls.filter(c => c.options?.method === "POST").length,0);
  }
});

test("plan text is rendered as text and rejection carries only current identity", async () => {
  const s = taskPlan(); s.task_plan.instruction = '<img src=x onerror="confirm()">';
  s.task_plan.steps = ["<script>move()</script>"]; const h = await harness(s);
  assert.equal(h.element("task-plan-instruction").textContent,s.task_plan.instruction);
  assert.equal(h.element("task-plan-steps").children[0].tagName,"LI");
  assert.equal(h.element("task-plan-steps").children[0].textContent,s.task_plan.steps[0]);
  h.setFetch(async () => response({...s,now:3,can_decide_port_task:false,task_plan:{...s.task_plan,status:"rejected"}}));
  await h.element("task-reject").trigger("click");
  assert.deepEqual(JSON.parse(h.calls.find(c => c.options?.method === "POST").options.body),{action:"task_reject",session_id:"session-one",plan_id:"plan-one"});
});

test("pending task gates input and accepted task limits the selected pose buttons", async () => {
  const s = taskPlan(); const h = await harness(s);
  assert.equal(h.element("camera-start").disabled,true);
  assert.equal(h.element("restart").disabled,true);
  assert.equal(h.element("demo-neutral").disabled,true);
  assert(h.signals.every(button => button.disabled));
  h.update(state(3,{task_settings:{signals:["CALL"],persona:"standard",task:"handsign_support"}}));
  assert.equal(h.signals.find(button => button.dataset.signal === "CALL").disabled,false);
  assert.equal(h.signals.find(button => button.dataset.signal === "DONE").disabled,true);
  assert.equal(h.signals.find(button => button.dataset.signal === "HOLD").disabled,false);
});

test("handsign task setup describes preparation and direct flow instead of per-pose approvals", async () => {
  const s = taskPlan(2,{confirmation_mode:"handsign"});
  s.task_plan.steps = ["人が内容を確認", "人が結果を確認"];
  const h = await harness(s);
  assert.equal(h.element("task-accept").textContent,"この設定で準備する");
  assert.equal(h.element("task-plan-status").textContent,"準備内容を表示");
  assert.match(h.element("task-plan-next").textContent,/確認ボタン操作はありません/);
  const steps = h.element("task-plan-steps").children.map(item => item.textContent).join(" / ");
  assert.match(steps,/両腕を下げて.*復唱.*未検証/);
  assert.doesNotMatch(steps,/人が.*確認/);
  s.now = 3; s.can_decide_port_task = false; s.task_plan.status = "accepted";
  h.update(s);
  assert.equal(h.element("task-plan-status").textContent,"準備済み");
  assert.match(h.element("task-plan-next").textContent,/カメラを開始.*復唱後も同じ合図/);
  assert.equal(h.calls.filter(c => c.options?.method === "POST").length,0);
});

function voiceState(now = 1, extra = {}) {
  return state(now,{persona:"kansai",voice:"haruka",speech_rate:"normal",
    voice_options:[{id:"haruka",name_ja:"Haruka",available:true,credit:"Microsoft Haruka Desktop"},
      {id:"metan",name_ja:"四国めたん",available:true,credit:"VOICEVOX:四国めたん"},
      {id:"zundamon",name_ja:"ずんだもん",available:false,credit:"VOICEVOX:ずんだもん"}],
    speech_rates:[{id:"normal",name_ja:"ふつう",scale:1},{id:"slow",name_ja:"ゆっくり",scale:.8},{id:"fast",name_ja:"はやめ",scale:1.2}],...extra});
}

test("voice and speed are separate from personality and unavailable voices cannot restart", async () => {
  const h = await harness(voiceState());
  assert.equal(h.element("persona").value,"kansai");
  assert.equal(h.element("voice").children.find(option => option.value === "zundamon").disabled,true);
  h.element("voice").value = "zundamon"; await h.element("voice").trigger("change");
  assert.equal(h.element("restart").disabled,true);
  await h.context.perform("restart");
  assert.equal(h.calls.filter(c => c.options?.method === "POST").length,0);
  h.element("voice").value = "metan"; h.element("speech-rate").value = "slow";
  await h.element("voice").trigger("change");
  assert.equal(h.element("voice-credit").textContent,"VOICEVOX:四国めたん");
  h.update(voiceState(2));
  assert.equal(h.element("voice").value,"metan","polling must preserve the unsaved voice choice");
  h.setFetch(async () => response(voiceState(3,{session_id:"session-two",voice:"metan",speech_rate:"slow"})));
  await h.element("restart").trigger("click");
  assert.deepEqual(JSON.parse(h.calls.find(c => c.options?.method === "POST").options.body),{action:"restart",session_id:"session-one",persona:"kansai",voice:"metan",speech_rate:"slow"});
});

test("voice selections travel in a manual plan and render in an agent plan", async () => {
  const s = voiceState(1,{can_propose_port_task:true}); const h = await harness(s);
  h.element("task-voice").value = "metan"; h.element("task-speech-rate").value = "fast";
  h.element("task-persona").value = "gentle";
  const proposed = taskPlan(2); proposed.task_plan.voice = "metan"; proposed.task_plan.speech_rate = "fast";
  Object.assign(proposed,{voice_options:s.voice_options,speech_rates:s.speech_rates});
  h.setFetch(async () => response(proposed));
  await h.element("task-propose-manual").trigger("click");
  const sent = JSON.parse(h.calls.find(c => c.options?.method === "POST").options.body);
  assert.equal(sent.voice,"metan"); assert.equal(sent.speech_rate,"fast"); assert.equal(sent.persona,"gentle");
  assert.equal(h.element("task-plan-voice").textContent,"四国めたん・はやめ");
});

test("voice clip suffix preserves echo pacing and rejects arbitrary filenames", async () => {
  const h = await harness(); await h.enableAudio();
  const s = proposal(2,{phase:"echo_settling",can_confirm:false});
  s.desk.audio_cue = {request_id:"voice-echo",clip:"pose_kansai_call_echo_metan_slow",session_id:s.session_id,proposal_id:s.proposal_id};
  h.update(s); await flush();
  assert.equal(h.sounds.length,1);
  assert(h.calls.some(c => c.url === "/audio/pose_kansai_call_echo_metan_slow.wav"));
  s.now = 3; s.desk.audio_cue = {...s.desk.audio_cue,request_id:"voice-invalid",clip:"pose_kansai_call_echo_metan_arbitrary"};
  h.update(s); await flush(); assert.equal(h.sounds.length,1);
});

function commandState(now = 1) {
  const s = state(now); s.desk.voice_input = {available:true,engine:"faster_whisper_small",language:"ja-JP",max_seconds:10}; return s;
}
function fakeMicrophoneStream() {
  const track = {stopped:false,listeners:{},stop(){this.stopped=true;},addEventListener(name,callback){this.listeners[name]=callback;}};
  return {track,getTracks(){return [track];}};
}
async function recordedCommandHarness() {
  const h = await harness(commandState()), stream = fakeMicrophoneStream();
  h.enableMicrophone(async () => stream);
  await h.element("voice-toggle").trigger("click");
  h.feedMicrophone(new Float32Array(12000).fill(.25));
  return {h,stream};
}

test("text commands send one correlated request and render unavailable motion without HTML", async () => {
  const h = await harness(commandState()); h.element("command-text").value = "巻き上げ";
  await h.element("command-text").trigger("input");
  const pending = deferred(); h.setFetch(async () => pending.promise);
  const one = h.element("command-send").trigger("click"), two = h.element("command-send").trigger("click");
  const posts = h.calls.filter(c => c.options?.method === "POST"); assert.equal(posts.length,1);
  const payload = JSON.parse(posts[0].options.body);
  assert.equal(payload.action,"command_submit"); assert.equal(payload.source,"text"); assert.equal(payload.text,"巻き上げ"); assert.equal(payload.session_id,"session-one");
  assert.match(payload.utterance_id,/^[0-9a-f]{8}-[0-9a-f-]{27}$/);
  assert.equal(posts[0].options.headers["X-Desk-Token"],"test-csrf-token");
  const next = commandState(2); next.desk.command = {...payload,intent:"HOIST_UP",state:"blocked_motion_unavailable",echo_text:"<script>move()</script>",motion_dispatched:false};
  pending.resolve(response(next)); await Promise.all([one,two]);
  assert.equal(h.element("command-intent").textContent,"巻き上げ");
  assert.equal(h.element("command-echo").textContent,"<script>move()</script>");
  assert.equal(h.element("command-result-status").textContent,"実機動作の登録待ち");
  assert.match(h.element("command-warning").textContent,/動かしていません/);
});

test("voice input shows the seven recommended full phrases while allowing short text commands", async () => {
  const section = html.match(/<ul id="voice-phrase-examples"[^>]*>([\s\S]*?)<\/ul>/)[1];
  const examples = [...section.matchAll(/<li>([^<]+)<\/li>/g)].map(match => match[1]);
  assert.deepEqual(examples,["左へ移動してください","右へ移動してください","巻き上げてください","巻き下げてください","停止してください","緊急停止してください","作業完了です"]);
  assert.match(html,/文字入力では「巻き上げ」などの短い語も使えます/);
});

test("empty and overlong commands are not submitted and stop wording never claims hardware E-stop", async () => {
  const h = await harness(commandState());
  for (const value of ["  ","巻".repeat(501)]) {h.element("command-text").value = value; await h.context.sendTextCommand();}
  assert.equal(h.calls.filter(c => c.options?.method === "POST").length,0);
  const s = commandState(2); s.desk.command = {intent:"EMERGENCY_STOP",state:"app_stop_requested",motion_dispatched:false,robot_emergency_stop_executed:false}; h.update(s);
  assert.match(h.element("command-warning").textContent,/アプリの再生中断.*非常停止.*停止完了を示す表示ではありません/);
});

test("microphone capture requires an explicit click and available local recognition", async () => {
  const s = commandState(); s.desk.voice_input.available = false; s.desk.voice_input.reason = "PC音声認識は準備中";
  const h = await harness(s), stream = fakeMicrophoneStream(); h.enableMicrophone(async () => stream);
  assert.equal(h.element("voice-toggle").disabled,true); await h.context.startVoiceCapture();
  assert.equal(h.microphoneCalls.length,0);
  s.now = 2; s.desk.voice_input.available = true; h.update(s);
  assert.equal(h.element("voice-toggle").disabled,false); assert.equal(h.microphoneCalls.length,0);
  await h.element("voice-toggle").trigger("click");
  assert.equal(h.microphoneCalls.length,1); assert.equal(h.microphoneCalls[0].video,false);
  h.context.discardVoiceCapture(); assert.equal(stream.track.stopped,true);
});

test("recorded speech uploads bounded mono PCM and submits only the matching local transcript", async () => {
  const {h,stream} = await recordedCommandHarness(); let asrPayload;
  h.setFetch(async (url,options) => {
    const payload = JSON.parse(options.body);
    if (url === "/api/transcribe") {asrPayload = payload; return response({session_id:payload.session_id,utterance_id:payload.utterance_id,text:"右へ移動",confidence:.8});}
    const s = commandState(2); s.desk.command = {...payload,intent:"MOVE_RIGHT",state:"blocked_motion_unavailable",motion_dispatched:false}; return response(s);
  });
  await h.element("voice-toggle").trigger("click");
  assert.equal(asrPayload.sample_rate,16000);
  const pcm = Buffer.from(asrPayload.pcm_base64,"base64"); assert.equal(pcm.length,8000); assert.equal(pcm.readInt16LE(0),8192);
  const posts = h.calls.filter(c => c.options?.method === "POST"); assert.equal(posts.length,2);
  assert.deepEqual(JSON.parse(posts[1].options.body),{action:"command_submit",session_id:asrPayload.session_id,text:"右へ移動",source:"voice",utterance_id:asrPayload.utterance_id});
  assert.equal(h.element("voice-transcript").textContent,"右へ移動"); assert.equal(stream.track.stopped,true);
  assert(h.audioContexts.filter(context => context.microphone).every(context => context.state === "closed"));
});

test("late microphone permission and source changes cannot leave capture running or submit", async () => {
  const h = await harness(commandState()), permission = deferred(), stream = fakeMicrophoneStream();
  h.enableMicrophone(async () => permission.promise);
  const starting = h.element("voice-toggle").trigger("click"); await flush();
  const next = commandState(2); next.session_id = "session-two"; h.update(next);
  permission.resolve(stream); await starting;
  assert.equal(stream.track.stopped,true); assert.equal(h.calls.filter(c => c.options?.method === "POST").length,0);
  const active = await recordedCommandHarness();
  const camera = commandState(2); camera.desk.input_source = "camera"; camera.desk.camera = {running:true,recognition_scheme:"crane"}; active.h.update(camera);
  assert.equal(active.stream.track.stopped,true);
  assert.equal(active.h.calls.filter(c => c.options?.method === "POST").length,0);
});

test("stale ASR response after session change cannot submit a command", async () => {
  const {h} = await recordedCommandHarness(), pending = deferred(); let payload;
  h.setFetch(async (_url,options) => {payload = JSON.parse(options.body); return pending.promise;});
  const finishing = h.element("voice-toggle").trigger("click"); await flush();
  const next = commandState(2); next.session_id = "session-two"; h.update(next);
  pending.resolve(response({session_id:payload.session_id,utterance_id:payload.utterance_id,text:"巻き上げ"})); await finishing;
  assert.equal(h.calls.filter(c => c.url === "/api/action").length,0);
  assert.equal(h.element("voice-transcript-box").hidden,true);
});

test("mismatched empty and rejected transcripts never become commands", async () => {
  for (const kind of ["mismatch","empty","rejected"]) {
    const {h} = await recordedCommandHarness();
    h.setFetch(async (_url,options) => {const p = JSON.parse(options.body); return response({session_id:p.session_id,utterance_id:kind === "mismatch" ? "other" : p.utterance_id,text:kind === "empty" ? "" : "巻き上げ",error:"音声の信頼度が低いため送信しません"},kind === "rejected" ? 409 : 200);});
    await h.element("voice-toggle").trigger("click");
    assert.equal(h.calls.filter(c => c.url === "/api/action").length,0);
    assert.match(h.element("voice-input-status").textContent,/破棄|聞き取れません|信頼度/);
  }
});

test("recording has a ten-second PCM bound and page exit discards recording", async () => {
  const h = await harness(commandState()), stream = fakeMicrophoneStream(); h.enableMicrophone(async () => stream);
  h.setFetch(async (_url,options) => {const p = JSON.parse(options.body); return response({session_id:p.session_id,utterance_id:p.utterance_id,text:""});});
  await h.element("voice-toggle").trigger("click");
  assert([...h.timers.values()].some(timer => timer.ms === 10000));
  h.feedMicrophone(new Float32Array(500000).fill(.1)); await flush();
  const post = h.calls.find(c => c.url === "/api/transcribe"); assert(post);
  assert.equal(Buffer.from(JSON.parse(post.options.body).pcm_base64,"base64").length,320000);
  assert.equal(stream.track.stopped,true);
  const active = await recordedCommandHarness(); active.h.windowListeners.pagehide[0]();
  assert.equal(active.stream.track.stopped,true); assert.equal(active.h.calls.filter(c => c.options?.method === "POST").length,0);
});

test("microphone permission revocation discards partial speech rather than submitting it", async () => {
  const {h,stream} = await recordedCommandHarness(); stream.track.listeners.ended();
  assert.equal(stream.track.stopped,true); assert.match(h.element("voice-input-status").textContent,/録音を破棄/);
  assert.equal(h.calls.filter(c => c.options?.method === "POST").length,0);
});

test("crane camera selection is explicit and candidate display never labels it as the old arm demo", async () => {
  const h = await harness(); assert.equal(h.element("camera-scheme").value,"crane");
  assert.match(h.element("intro-flow").textContent,/新しいG1モーション.*未接続/);
  assert.match(h.element("confirmation-help").textContent,/候補の表示と復唱のみ/);
  assert.equal(h.audioContexts.length,0,"loading the UI must not unlock or play audio");
  const s = state(2); s.desk.input_source = "camera";
  s.desk.camera = {running:true,recognition_scheme:"crane",crane_result:{intent:"HOIST_UP",confidence:.81,status:"candidate_unverified",execution_allowed:false}};
  h.setFetch(async () => response(s)); await h.element("camera-start").trigger("click");
  assert.equal(JSON.parse(h.calls.find(c => c.options?.method === "POST").options.body).recognition_scheme,"crane");
  assert.equal(h.element("recognized-signal").textContent,"巻き上げ（候補）");
  assert.match(h.element("workflow-message").textContent,/未検証|検証/);
  assert.match(h.element("camera-scheme-help").textContent,/収録モーション.*候補/);
  assert.equal(h.element("pose-match").hidden,true);
  assert.equal(h.audioContexts.length,1,"explicit crane camera start unlocks local candidate readback");
  assert.equal(h.audioContexts[0].state,"running");
  assert.equal(h.sounds.length,0,"unlocking alone does not play an announcement");
  s.now = 3; s.desk.camera.recognition_scheme = "demo"; h.update(s);
  assert.equal(h.element("camera-scheme").value,"demo");
  assert.match(h.element("camera-scheme-help").textContent,/従来の腕上げデモ/);
  assert.match(h.element("intro-flow").textContent,/G1の姿勢/);
});

function announcement(command_id = "command-one", source = "pc", clip = "crane_standard_hoist_up_haruka_normal") {
  return {command_id,intent:"HOIST_UP",state:"blocked_motion_unavailable",motion_dispatched:false,audio:{source,available:true,clip,url:"https://untrusted.example/ignored.wav"}};
}
function sensorState(now = 2,mode = "mock") {
  const s = state(now); s.desk.sensors = {running:true,mode,source:mode,sequence:now,
    camera:{state:"ready",captured_at:now-.1,age_seconds:.1,stale:false,width:640,height:360,people_count:1},
    lidar:{state:"ready",received_at:now-.1,age_seconds:.1,stale:false,points:[[1,0,0],[2,.5,1],[9,0,0]],closest_distance_m:1},
    warning:{level:"warning",message:"カメラで人を検出しました。周囲を確認してください。"}};
  return s;
}

test("PC command announcements play once from fixed local URLs including stop after app stop", async () => {
  const h = await harness(commandState()); let next = commandState(2); next.desk.command = announcement();
  h.element("command-text").value = "巻き上げ";
  h.setFetch(async url => url === "/api/action" ? response(next) : response({}));
  await h.element("command-send").trigger("click"); await flush();
  assert.equal(h.sounds.length,1); assert.equal(h.sounds[0].started,true);
  assert(h.calls.some(c => c.url === "/command-audio/crane_standard_hoist_up_haruka_normal.wav"));
  assert(!h.calls.some(c => c.url.startsWith("https:")));
  next.now = 3; h.update(next); await flush(); assert.equal(h.sounds.length,1); assert.equal(h.sounds[0].stopped,false);
  next = commandState(4); next.stopped = true; next.phase = "stopped";
  next.desk.command = {...announcement("command-stop","pc","crane_standard_stop_haruka_normal"),intent:"STOP",state:"app_stop_requested"};
  h.element("command-text").value = "停止"; await h.element("command-send").trigger("click"); await flush();
  assert.equal(h.sounds.length,2); assert.equal(h.sounds[1].started,true); assert.equal(h.sounds[0].stopped,true);
  assert.match(h.element("command-audio-status").textContent,/PCで案内.*G1.*送信していません/);
});

test("initial historical G1 and invalid audio records never play in the browser", async () => {
  const s = commandState(); s.desk.command = announcement("old");
  const h = await harness(s); h.context.prepareCommandAudio(); s.now = 2; h.update(s); await flush();
  assert.equal(h.sounds.length,0);
  for (const command of [announcement("g1","g1"),announcement("bad","pc","../secret"),announcement("bad-voice","pc","crane_standard_stop_unknown_normal")]) {
    s.now++; s.desk.command = command; h.update(s); await flush();
  }
  assert.equal(h.calls.filter(c => c.url.startsWith("/command-audio/")).length,0);
  assert.equal(h.sounds.length,0);
  s.now++; s.desk.command = announcement("g1-new","g1");h.update(s);
  assert.match(h.element("command-audio-status").textContent,/案内先はG1.*表示だけでは確認できません/);
});

test("late command audio decoding cannot play into a new session", async () => {
  const h = await harness(commandState()); h.context.prepareCommandAudio();
  const decoding = deferred(); h.setDecode(async () => decoding.promise); h.setFetch(async () => response({}));
  const s = commandState(2); s.desk.command = announcement(); h.update(s); await flush();
  const next = commandState(3); next.session_id = "new-session"; h.update(next);
  decoding.resolve({duration:2}); await flush();
  assert.equal(h.sounds.length,0);
});

test("sensor controls default to mock and never start or select live implicitly", async () => {
  const h = await harness(); assert.equal(h.element("sensor-mode").value,"mock");
  assert.equal(h.element("sensor-live-option").disabled,true);
  assert.equal(h.calls.filter(c => c.options?.method === "POST").length,0);
  h.element("sensor-mode").value = "live"; await h.element("sensor-mode").trigger("change");
  assert.equal(h.element("sensor-start").disabled,true); await h.context.perform("sensor_start",{mode:"live"});
  assert.equal(h.calls.filter(c => c.options?.method === "POST").length,0);
  h.element("sensor-mode").value = "mock"; h.setFetch(async () => response(sensorState()));
  await h.element("sensor-start").trigger("click");
  assert.deepEqual(JSON.parse(h.calls.find(c => c.options?.method === "POST").options.body),{action:"sensor_start",session_id:"session-one",mode:"mock"});
  assert.equal(h.element("sensor-badge").textContent,"模擬データ");
  assert.match(h.element("sensor-warning").textContent,/^模擬入力：/);
  assert.match(h.element("sensor-people").textContent,/1人.*対応付けなし/);
  assert.match(h.element("sensor-distance").textContent,/人までの距離とは限りません/);
});

test("fresh sensor frames use a separate route and stale sensor metadata clears video and points", async () => {
  const h = await harness(sensorState()); h.setFetch(async () => response({}));
  await h.context.pollSensorFrame();
  assert(h.calls.some(c => c.url === "/api/sensors/frame.jpg"));
  assert(!h.calls.some(c => c.url === "/api/frame.jpg"));
  assert.equal(h.element("sensor-frame").hidden,false);
  const canvas = h.element("sensor-cloud");
  assert(canvas.canvasCalls.some(c => c.op === "fillRect" && c.fillStyle === "#71d3bf"));
  const stale = sensorState(3); stale.desk.sensors.camera.stale = true; stale.desk.sensors.camera.age_seconds = 8; stale.desk.sensors.lidar.stale = true; stale.desk.sensors.lidar.age_seconds = 8;
  h.update(stale);
  assert.equal(h.element("sensor-frame").hidden,true);
  assert.match(h.element("sensor-camera-status").textContent,/古い/); assert.match(h.element("sensor-lidar-status").textContent,/古い/);
  const lastClear = canvas.canvasCalls.map(c => c.op).lastIndexOf("clearRect");
  assert(!canvas.canvasCalls.slice(lastClear).some(c => c.op === "fillRect" && c.fillStyle === "#71d3bf"));
  const before = h.calls.length; await h.context.pollSensorFrame(); assert.equal(h.calls.length,before);
});

test("delayed sensor frame is discarded after stop and disconnection clears the point cloud", async () => {
  const h = await harness(sensorState()), pending = deferred(); h.setFetch(async () => pending.promise);
  const reading = h.context.pollSensorFrame();
  const stopped = sensorState(3); stopped.desk.sensors.running = false; h.update(stopped);
  pending.resolve(response({})); await reading;
  assert.equal(h.element("sensor-frame").hidden,true);
  h.update(sensorState(4)); h.context.markDisconnected("test only");
  assert.equal(h.element("sensor-badge").textContent,"アプリ未接続");
  assert.match(h.element("sensor-lidar-status").textContent,/接続が切れ/);
  const canvas = h.element("sensor-cloud"), lastClear = canvas.canvasCalls.map(c => c.op).lastIndexOf("clearRect");
  assert(!canvas.canvasCalls.slice(lastClear).some(c => c.op === "fillRect" && c.fillStyle === "#71d3bf"));
});

test("sensor warnings and camera notices play once locally but never while recording", async () => {
  const h = await harness(); h.context.prepareCommandAudio(); h.setFetch(async () => response({}));
  const s = sensorState(); s.desk.sensors.warning = {level:"warning",event_id:"warning-one",message:"人を検出",audio:{source:"pc",available:true,clip:"crane_standard_notice_person_haruka_normal"}};
  h.update(s); await flush(); assert.equal(h.sounds.length,1);
  s.now++; h.update(s); await flush(); assert.equal(h.sounds.length,1);
  s.now++; s.desk.input_source = "camera"; s.desk.camera = {running:true,recognition_scheme:"crane"}; s.desk.camera_notice = {...announcement("camera-one"),echo_text:"巻き上げの合図候補です"};
  h.update(s); await flush(); assert.equal(h.sounds.length,2); assert.match(h.element("camera-notice").textContent,/巻き上げ.*未検証/);
  const active = await recordedCommandHarness();
  const warning = commandState(2); warning.desk.sensors = sensorState().desk.sensors; warning.desk.sensors.warning = {...s.desk.sensors.warning,event_id:"recording-warning"};
  active.h.update(warning); await flush();
  assert.equal(active.h.sounds.length,0); assert.match(active.h.element("sensor-warning-audio").textContent,/音声入力中/);
  active.h.context.discardVoiceCapture(); warning.now++; active.h.update(warning); await flush(); assert.equal(active.h.sounds.length,0,"muted old warnings do not replay later");
});

(async () => {
  const checks = [];
  for (const item of tests) {
    try {await item.callback(); checks.push({name:item.name,passed:true});}
    catch (error) {checks.push({name:item.name,passed:false,error:error.stack});}
  }
  const report = {scope:"Actual app.js evaluated using Node vm with fake DOM, fetch and audio; no browser rendering or real browser APIs",node_version:process.version,
    syntax_passed:true,checks_passed:checks.filter(c=>c.passed).length,checks_total:checks.length,
    passed:checks.every(c=>c.passed),browser_started:false,network_used:false,camera_used:false,audio_played:false,checks};
  console.log(JSON.stringify(report,null,2));
  if (!report.passed) process.exitCode = 1;
})();

"use strict";

const $ = (id) => document.getElementById(id);
const token = document.querySelector('meta[name="desk-token"]').content;
const signalNames = {CALL:"右腕を上げる",HOLD:"両腕を水平に（認識のみ）",DONE:"両腕を上げる",UNKNOWN:"中立・未判定"};
const personaNames = {standard:"標準",gentle:"やわらか",kansai:"関西弁"};
const phaseNames = {idle:"待機中",echo_pending:"復唱を準備",echo_settling:"復唱中",awaiting_confirmation:"確認待ち",reply_pending:"開始案内を準備",reply_settling:"作業開始を案内中",gesture_pending:"同じ姿勢を要求中",holding:"姿勢を保持中",release_pending:"腕の解除中",completed:"結果を確認",cancelled:"取消済み",failed:"処理を停止",stopped:"送信停止中"};
const errorPhases = new Set(["failed","stopped","cancelled"]);
let current = null, lastNow = -Infinity, connected = false, actionPending = false;
let frameURL = null, frameEpoch = 0, previousSource = null, lastEventsKey = "";
let audioContext = null, audioNode = null, audioGeneration = 0, audioEpoch = null;
const audioSeen = new Set(), decodedAudio = new Map();
const cameraSymbol = $("preview-symbol").firstElementChild.cloneNode(true);
let signalShown = null;
let personaSelectedSession = null;
let cameraDefaultsApplied = false;
let voiceSelectedSession = null, voiceInventoryKey = null;
const voiceIds = new Set(["haruka","metan","zundamon"]), rateIds = new Set(["normal","slow","fast"]);
const commandNames = {MOVE_LEFT:"左への水平移動",MOVE_RIGHT:"右への水平移動",HOIST_UP:"巻き上げ",HOIST_DOWN:"巻き下げ",STOP:"停止",EMERGENCY_STOP:"非常停止",WORK_COMPLETE:"作業完了"};
const referenceNames={"2611280003_1":"提供1","2611280004_2":"提供2","2611280005_3":"提供3","2611280006_4":"提供4","2611280008_6":"提供6","2611280009_7":"提供7","derived_stop_from_2611280005_3_f486":"提供3から作った静止合図"};
const referenceDescriptions={"2611280003_1":"片腕を内側の範囲で左右に往復","2611280004_2":"片腕を外側の範囲で左右に往復","2611280005_3":"上げた片腕を上下に反復","2611280006_4":"低い位置で片腕を上下に反復","derived_stop_from_2611280005_3_f486":"片腕を上げて静止","2611280008_6":"両腕を上げ下げして反復","2611280009_7":"上げた両手を寄せて保持"};
function referenceName(value){return referenceNames[value]||value;}
const staticPoseGuide = {
  MOVE_LEFT:"右手を腰に添え、左腕を左へ向ける",
  MOVE_RIGHT:"左手を腰に添え、右腕を右へ向ける",
  HOIST_UP:"左手を腰に添え、右腕を上へ向ける",
  HOIST_DOWN:"両腕を斜め下へ開き、ハの字にする",
  EMERGENCY_STOP:"両腕を上げ、両手は離す",
  WORK_COMPLETE:"両腕で頭上に丸を作る"
};
function staticPoseName(intent){return intent === "EMERGENCY_STOP" ? "停止" : commandNames[intent];}
let voiceCapture = null, voiceGeneration = 0, voiceMessage = "";
let commandAudioContext = null, commandAudioNode = null, commandAudioGeneration = 0, commandAudioSession = null;
let commandAudioReady = Promise.resolve(false);
let commandAudioLoading = false;
const commandAudioSeen = new Set();
let cameraGuideEnabled = false, cameraGuideGeneration = 0, cameraGuideNode = null;
let cameraGuideKey = null, cameraGuideSince = 0, cameraGuidePlayed = false;
let cameraGuideCycle = null, cameraGuideReadyAnnounced = false;
const cameraGuideBuffers = new Map();
let sensorFrameURL = null, sensorFrameEpoch = 0, sensorSourceKey = null;
let sensorLiveDefaultApplied = false, sensorModeUserSelected = false, sensorDiagnosticsKey = null;
let motionCatalog = [], motionClip = null, motionFrame = 0, motionEpoch = 0, motionTimer = null;
let motionLoading = false, motionPlaying = false, motionPlayStart = 0, motionPlayFrame = 0;
let motionKinematics = null, motionFKController = null;
let trainingStatus = null, trainingLoading = false, trainingEpoch = 0, trainingController = null, trainingPollTimer = null;

async function request(path, options = {}, timeout = 4000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeout);
  try { return await fetch(path, {...options,signal:controller.signal,cache:"no-store"}); }
  finally { clearTimeout(timer); }
}
function showError(message) {
  $("action-error").textContent = message;
  $("action-error").hidden = !message;
}
function stopAudio(includeCommand = true) {
  if (includeCommand) { stopCommandAudio(); stopCameraGuidance(); }
  audioGeneration++;
  if (audioNode) { try { audioNode.stop(); } catch (_) {} audioNode = null; }
}
function clearFrame() {
  frameEpoch++;
  $("camera-frame").hidden = true;
  $("camera-frame").removeAttribute("src");
  $("preview-placeholder").hidden = false;
  if (frameURL) { URL.revokeObjectURL(frameURL); frameURL = null; }
}
function markDisconnected(message) {
  connected = false;
  renderCustomMotion(null);
  renderLocomotion(null);
  invalidateMotionPreview("接続が切れたため、収録モーションの読み込み・再生を止めました。");
  invalidateTrainingStatus("接続が切れたため、学習状況の取得を止めました。学習プロセスへの停止指示は送っていません。");
  discardVoiceCapture("アプリとの接続が切れたため、音声入力を破棄しました。");
  stopAudio();
  clearFrame();
  clearSensorFrame();
  drawSensorCloud([],false);
  safeText("sensor-badge","アプリ未接続");
  safeText("sensor-camera-status","接続が切れたため、現在の映像は分かりません。");
  safeText("sensor-lidar-status","接続が切れたため、現在の点群は分かりません。");
  safeText("sensor-transport-status","アプリ未接続のため、受信経路は分かりません。");
  safeText("sensor-warning","アプリ未接続のため、センサーの現在の状態は分かりません。");
  renderSensorDiagnostics(null);
  safeText("perimeter-summary-status","アプリ未接続のため、現在の周囲の観測は分かりません。");
  $("perimeter-summary").className="perimeter-summary";
  $("connection-error").hidden = false;
  $("connection-error").textContent = "アプリとの接続が切れました。確認操作を停止しています。" + (message ? " 接続を再確認しています。" : "");
  $("connection-badge").className = "connection offline";
  $("connection-badge").replaceChildren(document.createElement("i"),document.createTextNode("アプリ未接続"));
  renderControls();
}
function safeText(id, value) { $(id).textContent = value; }
function handsignMode(s) { return s?.confirmation_mode === "handsign"; }
function craneCamera(s) { return s?.desk?.input_source === "camera" && s.desk.camera?.recognition_scheme === "crane"; }
function craneGuidance(s) { return craneCamera(s) || (s?.phase === "idle" && s.desk?.input_source !== "demo" && !s.desk?.camera?.running && $("camera-scheme").value === "crane"); }
function builtinMode(s){return s?.desk?.motion_backend==="builtin";}
function matchingCustomWorkflow(s,record=null){const flow=s?.desk?.custom_motion?.workflow;const format=builtinMode(s)?flow?.format==="builtin_crane_workflow/v1"&&flow.builtin_substitution===true&&Object.hasOwn(builtinPhaseNames,flow.phase):flow?.format==="custom_motion_workflow/v1"&&Object.hasOwn(customPhaseNames,flow.phase)&&flow.builtin_fallback_used===false;return format&&flow.physical_motion_completed===false&&flow.robot_emergency_stop_executed===false&&flow.raw_capture_executed===false&&flow.command_queue_length===0&&(!flow.context||flow.context.session_id===s.session_id)&&(!record||flow.context?.request_id===record.command_id)?flow:null;}
function commandHasAudio(record){return record?.audio?.available===true&&["pc","g1"].includes(record.audio.source);}
// Local browser cues only: these clips never enter the command/robot audio path.
function cameraGuideState(s) {
  const camera = s?.desk?.camera, result = camera?.crane_result || {};
  if (!connected || !camera?.running || !craneCamera(s)) return "off";
  const custom = s.desk.custom_motion, flow = custom?.workflow;
  if (s.stopped || s.restart_required || s.requires_operator_check || camera.error ||
      flow?.stop_requested || flow?.requires_operator_check || ["failed","stopped_unverified"].includes(flow?.phase)) return "blocked";
  if (s.inflight || !["idle","completed","cancelled"].includes(s.phase) ||
      custom?.deferred_application_stop || s.desk.announcements?.busy || validLocomotion(s)?.busy || flow?.owns_bridge || flow?.speaker_busy ||
      (flow && !["idle","finished_unverified","unavailable"].includes(flow.phase))) return "busy";
  const fresh = Number.isFinite(camera.at) && Number.isFinite(s.now) && s.now-camera.at >= 0 && s.now-camera.at <= .5;
  if (!fresh || (Number.isFinite(camera.people) && camera.people !== 1)) return Number.isFinite(camera.at) ? "lost" : "wait";
  if(camera.recognition_profile==="camera_static_poses_v1"){
    if(result.dropped===true||result.status==="dropped")return "lost";
    if(["neutral","collecting","ambiguous","candidate_unverified"].includes(result.status)){
      if(result.needs_neutral===false)return "ready";
      if(result.needs_neutral===true)return "next";
    }
  }
  if (result.armed === true) return "ready";
  if (result.arming_reason === "neutral_required_after_tracking_loss") return "lost";
  if (result.arming_reason === "neutral_required_after_event") return "next";
  return "wait";
}
function stopCameraGuidance(reset = true) {
  cameraGuideGeneration++;
  const node = cameraGuideNode; cameraGuideNode = null;
  if (node) { node.onended = null; try { node.stop(); } catch (_) {} }
  if (reset) { cameraGuideKey = null; cameraGuidePlayed = false; }
}
function enableCameraGuidance() {
  prepareCommandAudio(); cameraGuideEnabled = true; cameraGuideReadyAnnounced = false; stopCameraGuidance();
  if (current) syncCameraGuidance(current);
}
function syncCameraGuidance(s) {
  const mode = cameraGuideState(s);
  const key = `${s.session_id}:${s.desk?.camera?.crane_result?.recognizer_run_id || "camera"}:${mode}`;
  const cycle = `${s.session_id}:${s.desk?.camera?.crane_result?.recognizer_run_id || "camera"}:${s.desk?.camera?.crane_result?.event_sequence || 0}`;
  if (cycle !== cameraGuideCycle) { cameraGuideCycle = cycle; cameraGuideReadyAnnounced = false; }
  if (!$("camera-guidance-enabled").checked || document.hidden || !cameraGuideEnabled || mode === "off") {
    stopCameraGuidance();
    if (mode === "off") { cameraGuideCycle = null; cameraGuideReadyAnnounced = false; }
    safeText("camera-guidance-status",!$("camera-guidance-enabled").checked ? "PCの準備案内はOFFです。" : mode === "off" ? "カメラを開始すると、準備のタイミングをPCから案内します。" : "「今の準備状況を聞く」でPCの案内を有効にできます。");
    return;
  }
  if (key !== cameraGuideKey) {
    stopCameraGuidance(false); cameraGuideKey = key; cameraGuideSince = s.now; cameraGuidePlayed = false;
    if (mode === "busy") cameraGuideReadyAnnounced = false;
  }
  if (mode === "busy" || mode === "blocked" || voiceCapture || commandAudioNode || commandAudioLoading) {
    stopCameraGuidance(false);
    safeText("camera-guidance-status",mode === "blocked" ? "受付は停止中です。画面の停止理由を確認して、新しいセッションを準備してください。" : "復唱・再生・音声入力が終わるまで、次の合図の案内を待ちます。");
    return;
  }
  if(s.desk?.camera?.recognition_profile==="camera_static_poses_v1"&&["wait","next","lost"].includes(mode)){
    safeText("camera-guidance-status",mode==="next"?"違うポーズはそのまま出せます。同じ合図を繰り返すときだけ一度腕を下げてください。":mode==="lost"?"腕と腰がカメラに映る位置にしてください。映りが戻れば合図を出せます。":"カメラの映像を確認中です。映像が出たら合図のポーズをどうぞ。");
    return;
  }
  if (cameraGuidePlayed || s.now-cameraGuideSince < (mode === "lost" ? 1.2 : mode === "next" ? .8 : 0)) return;
  if (mode === "ready" && cameraGuideReadyAnnounced) return;
  const clips = {wait:"camera_wait_neutral",ready:"camera_ready",next:"camera_next_neutral",lost:"camera_tracking_lost"};
  const clip = clips[mode];
  if (!clip) return;
  cameraGuidePlayed = true;
  void playCameraGuidance(clip,key);
}
async function playCameraGuidance(clip,key) {
  const generation = cameraGuideGeneration, session = current?.session_id;
  const valid = () => connected && !document.hidden && !voiceCapture && !commandAudioNode && !commandAudioLoading &&
    $("camera-guidance-enabled").checked && generation === cameraGuideGeneration && key === cameraGuideKey &&
    current?.session_id === session && key.endsWith(`:${cameraGuideState(current)}`);
  try {
    if (!(await commandAudioReady) || !commandAudioContext || commandAudioContext.state !== "running") throw new Error("「今の準備状況を聞く」を押してPC音声を有効にしてください。");
    if (!valid()) return;
    if (!cameraGuideBuffers.has(clip)) {
      const response = await request(`/camera-guidance/${clip}.wav`,{},8000);
      if (!response.ok) throw new Error("準備案内を読み込めませんでした。「今の準備状況を聞く」で再試行してください。");
      cameraGuideBuffers.set(clip,await commandAudioContext.decodeAudioData(await response.arrayBuffer()));
    }
    if (!valid()) return;
    const node = commandAudioContext.createBufferSource();
    node.buffer = cameraGuideBuffers.get(clip); node.connect(commandAudioContext.destination);
    cameraGuideNode = node;
    node.onended = () => { if (cameraGuideNode === node) { cameraGuideNode = null; safeText("camera-guidance-status","準備の音声案内：ON · PCだけから案内します。"); } };
    node.start();
    if (clip === "camera_ready") cameraGuideReadyAnnounced = true;
    if (clip === "camera_tracking_lost") cameraGuideReadyAnnounced = false;
    safeText("camera-guidance-status","準備の音声案内：PCで再生中（G1には送信しません）。");
  } catch (error) { if (generation === cameraGuideGeneration) safeText("camera-guidance-status",error.message); }
}
function renderControls() {
  const s = current;
  const handsign = handsignMode(s);
  const usable = connected && !actionPending && !!s && !s.restart_required;
  const mock = s?.desk?.mode === "mock";
  const learned=s?.desk?.motion_backend==="learned_arm"||builtinMode(s);
  $("camera-legacy-option").disabled=learned;
  if(learned&&!s?.desk?.camera?.running)$("camera-scheme").value="crane";
  const reviewPending = s?.desk?.result_review?.status === "pending";
  const taskPending = currentTaskIsPending(s);
  const hasPending = !!s?.gate?.pending;
  $("confirm").disabled = handsign || !(usable && s.can_confirm);
  $("reject").disabled = handsign || !(usable && hasPending);
  $("decision-buttons").hidden = handsign;
  $("cancel").disabled = !(usable && s.proposal_id && !["idle","completed","cancelled"].includes(s.phase));
  if (handsign && !["echo_pending","echo_settling","awaiting_confirmation","reply_pending","reply_settling"].includes(s?.phase)) $("cancel").disabled = true;
  for (const button of document.querySelectorAll("[data-signal]")) button.disabled = !usable || !mock || learned || reviewPending || taskPending || (Array.isArray(s?.task_settings?.signals) && ["CALL","DONE"].includes(button.dataset.signal) && !s.task_settings.signals.includes(button.dataset.signal));
  $("demo-neutral").disabled = !usable || !mock || learned || taskPending;
  $("camera-start").disabled = !usable || reviewPending || taskPending || s?.desk?.camera?.running === true;
  $("camera-stop").disabled = !connected || actionPending || s?.desk?.input_source !== "camera";
  $("camera-stop").hidden = s?.desk?.input_source !== "camera";
  for (const id of ["camera-index","camera-model","camera-scheme","mirror"]) $(id).disabled = !usable || s?.desk?.camera?.running === true;
  for (const id of ["stop","quick-stop"]) $(id).disabled = !s || actionPending || s.stopped;
  const liveMotionNeedsCheck = !mock && (s?.requires_operator_check || s?.phase === "holding" || ["gesture","release"].includes(s?.inflight?.request?.operation));
  $("restart").disabled = !connected || actionPending || !s || liveMotionNeedsCheck || reviewPending || taskPending || !voiceSelectionAvailable("voice","speech-rate");
  $("persona").disabled = !connected || actionPending;
  for (const id of ["voice","speech-rate"]) $(id).disabled = !connected || actionPending;
  for (const id of ["review-accept","review-reject"]) $(id).disabled = handsign || !connected || actionPending || !reviewPending;
  $("local-audio").disabled = !connected || !mock;
  const canProposeTask = connected && !actionPending && s?.can_propose_port_task === true;
  for (const id of ["task-persona","task-call","task-done","task-voice","task-speech-rate"]) $(id).disabled = !canProposeTask;
  $("task-propose-manual").disabled = !canProposeTask || !selectedTaskSignals().length || !voiceSelectionAvailable("task-voice","task-speech-rate");
  const canDecideTask = connected && !actionPending && s?.can_decide_port_task === true && currentTaskIsPending(s);
  $("task-accept").disabled = $("task-reject").disabled = !canDecideTask;
  $("task-copy").disabled = !$("task-instruction").value.trim();
  const canCommand = commandInputReady();
  $("command-text").disabled = !canCommand || !!voiceCapture;
  $("command-send").disabled = !canCommand || !!voiceCapture || !$("command-text").value.trim();
  $("voice-toggle").disabled = !voiceCapture && (!canCommand || s?.desk?.voice_input?.available !== true || !microphoneSupported());
  $("voice-toggle").textContent = voiceCapture?.stage === "recording" ? "録音を終えて送る" : voiceCapture ? "音声入力を取り消す" : "音声で入力";
  $("voice-toggle").classList.toggle("recording",voiceCapture?.stage === "recording");
  safeText("voice-input-status",voiceMessage || (s?.desk?.voice_input?.available === true ? microphoneSupported() ? "PC内の音声認識を利用できます。録音はボタンを押したときだけ始まります。" : "このブラウザーは録音に対応していません。文字入力をご利用ください。" : s?.desk?.voice_input?.reason || "PC内の音声認識は未準備です。文字入力をご利用ください。"));
  const scheme = s?.desk?.camera?.running ? s.desk.camera.recognition_scheme || "demo" : $("camera-scheme").value;
  $("crane-reference-help").hidden=scheme!=="crane";
  $("demo-section").hidden=!mock||scheme==="crane";
  $("legacy-response-details").open=scheme!=="crane";
  $("legacy-response-details").hidden=learned;
  if(scheme==="crane"){
    safeText("response-kicker",builtinMode(s)?"VOICE & BUILT-IN MOTION":"VOICE & LEARNED MOTION");
    safeText("response-title","周囲に伝える声・再生状況");
    const flow=matchingCustomWorkflow(s);
    if(flow){safeText("phase-badge",customPhaseLabel(flow,s));$("phase-badge").className="badge "+(["failed","unavailable"].includes(flow.phase)?"badge-warning":["idle","stopped_unverified","finished_unverified"].includes(flow.phase)?"badge-neutral":"badge-teal");}
  }else safeText("response-title","声と姿勢で返す");
  safeText("camera-scheme-help",scheme === "crane" ? (!s?.desk?.camera?.running || s.desk.camera.recognition_profile === "camera_static_poses_v1") ? "繰り返し動かす必要はありません。方向を示すポーズ・両腕上げ・頭上の丸を読み取ります。" : matchingCustomWorkflow(s)?"クレーン合図の認識候補を受け付けます。対応と再生状態は「独自モーションの実機準備」で確認できます。":"収録モーションに対応する合図の候補を読み取ります。" : "従来の腕上げデモです。カメラの右腕・両腕の合図に、登録済みのG1動作で応答します。");
  $("handsign-instructions").hidden = !handsign || scheme === "crane";
  safeText("intro-flow",craneGuidance(s) ? matchingCustomWorkflow(s)?"カメラ・文字・音声 → 対応する学習成果と再生条件を確認 → クレーンの動きを声で通知 → 学習済みの腕動作で伝えます。":"文字・音声、またはカメラの候補 → 合図を復唱・周囲へ注意を案内。新しいG1モーションとクレーン制御は未接続です。" : handsign ? "カメラ → 合図を復唱 → 作業開始の声 → G1の姿勢・復帰 → 両腕を下げて次の合図。" : "カメラ → 人が内容を確認 → 作業開始の声 → G1の姿勢 → 人が結果を確認。");
  if (craneGuidance(s)) safeText("confirmation-help",matchingCustomWorkflow(s)?"入力ごとの確認ボタンはありません。対応・登録・再生の状態は「独自モーションの実機準備」に表示します。アプリの停止要求は機体の非常停止ではありません。":"クレーン合図は候補の表示と復唱のみです。確認ボタンによる動作実行はありません。送信停止は機体の非常停止ではありません。");
  if(builtinMode(s)){
    safeText("intro-flow","カメラ・文字・音声 → クレーンの動きを復唱 → G1の既存モーションで受付を伝える → 腕を戻します。");
    safeText("confirmation-help","確認ボタンは不要です。7指示をそれぞれ異なる既存モーションで受け付け、意味を復唱します。停止合図は機体の非常停止操作とは別です。");
  }
  const sensors = s?.desk?.sensors, sensorLiveAllowed = s?.desk?.mode === "live";
  $("sensor-live-option").disabled = !sensorLiveAllowed;
  $("sensor-mode").disabled = !connected || actionPending || sensors?.running === true;
  $("sensor-start").disabled = !connected || actionPending || !s || sensors?.running === true || ($("sensor-mode").value === "live" && !sensorLiveAllowed);
  $("sensor-stop").disabled = !connected || actionPending || sensors?.running !== true;
}
function phaseMessage(s) {
  const name = signalNames[s.proposal?.signal] || "合図";
  const handsign = handsignMode(s);
  const review = s.desk?.result_review;
  if (s.requires_operator_check && s.desk?.mode === "live") return "機体の状態を現地で確認してください。確認後、起動したターミナルで Ctrl+C を押して終了し、アプリを起動し直してください。";
  if (review?.status === "rejected") return "結果が一致しなかったため、次の動作を止めています。機体・映像・記録を確認してください。";
  if (review?.status === "pending") return s.desk?.mode === "mock" ? "模擬APIの動作・解除の応答がそろいました。下のボタンで模擬結果を確認してください。" : "動作と解除のAPIが応答しました。G1が同じ姿勢を返し、腕を戻したことを人が目視で確かめてください。";
  if (craneGuidance(s)&&matchingCustomWorkflow(s)) return `${builtinMode(s)?"既存モーション代用":"独自モーション"}：${customPhaseLabel(matchingCustomWorkflow(s),s)}。対応・案内・再生状態は上の準備パネルに表示します。`;
  if (craneCamera(s)) return "クレーン合図の候補を読み取っています。正式な合図としての検証と対応モーションの登録が必要です。この認識からG1やクレーンは動かしません。";
  if (craneGuidance(s)) return "文字・音声で指示するか、カメラを開始してクレーン合図の候補を表示できます。新しい合図から腕動作は送信しません。";
  if (handsign && s.tracking_grace_active === true) return "姿勢の読み取りが一時的に途切れています。肩・肘・手首をカメラ内に保ってください。読み取りが戻るまで次の要求は送りません。";
  if (handsign && s.phase === "idle" && s.needs_neutral_after_review) return "まず両腕を下げて、肩・肘・手首と身体をカメラに映してください。中立の姿勢を読み取ってから、合図を受け付けます。";
  if (s.phase === "idle" && s.observation?.label === "HOLD") return "水平の姿勢を認識しました。この姿勢に対応するG1動作は未設定のため、送信しません。";
  if (s.phase === "cancelled") {
    const event = (Array.isArray(s.last_events) ? [...s.last_events].reverse() : []).find(e => e.kind === "workflow_cancelled" && e.session_id === s.session_id && e.proposal_id === s.proposal_id);
    const reasons = {
      tracking_lost:"腕や身体の位置を安定して読み取れなくなったため、取り消しました。肩・肘・手首がカメラの枠内に入る位置で、いったん両腕を下げてから合図をやり直してください。",
      observation_gap:"姿勢データの更新が途切れたため、取り消しました。カメラ映像が更新されていることを確かめ、いったん両腕を下げてから合図をやり直してください。",
      signal_changed:"途中で別の姿勢を読み取ったため、取り消しました。いったん両腕を下げ、同じ合図を保ってやり直してください。",
      neutral:"途中で腕を下げた姿勢を読み取ったため、取り消しました。準備ができたら、もう一度合図を出して保持してください。",
      confirmation_deadline:"合図の受付期限が切れたため、取り消しました。いったん両腕を下げてから合図をやり直してください。",
      timeout:"合図の受付期限が切れたため、取り消しました。いったん両腕を下げてから合図をやり直してください。",
    };
    if (Object.hasOwn(reasons,event?.reason)) return reasons[event.reason];
  }
  return {
    idle:"同じ合図を少しの間保持すると、復唱を始めます。",
    echo_pending:"合図を受け取りました。復唱の応答を待っています。",
    echo_settling:handsign ? "合図を復唱しています。ボタン操作は不要です。同じ姿勢を保つと、開始案内に続いてG1へ姿勢を要求します。" : "復唱中です。内容を確かめ、確認ボタンが有効になるまでお待ちください。",
    awaiting_confirmation:`「${name}」で合っていますか？ 合図の姿勢を保持して選んでください。`,
    reply_pending:handsign ? "復唱後も同じ合図を読み取っています。作業開始の音声案内を準備しています。" : "確認を受け付けました。作業開始の音声案内を準備しています。",
    reply_settling:"作業開始を案内しています。G1への姿勢要求まで、合図を保持してください。",
    gesture_pending:"人の合図に対応する姿勢をG1へ要求しています。",
    holding:"姿勢の要求が受け付けられました。設定時間後に腕を戻す要求を送ります。",
    release_pending:"腕の解除を要求しています。受付結果を待っています。",
    completed:handsign ? "姿勢と腕の復帰のAPIが応答しました。実際の動作完了は未検証です。次の合図の前に、いったん両腕を下げてください。" : "結果確認を記録しました。次の合図の前に、いったん両腕を下げてください。",
    cancelled:"取り消しました。いったん両腕を下げて、合図をやり直してください。",
    failed:"エラーのため後続の送信を止めました。接続・ログの状態を確認してください。",
    stopped:"アプリからの送信を停止しました。新しいセッションで再開できます。"
  }[s.phase] || s.message || "状態を確認しています。";
}
function renderPreview(s) {
  const desk = s.desk || {}, camera = desk.camera || {};
  if (camera.running && ["demo","crane"].includes(camera.recognition_scheme)) $("camera-scheme").value = camera.recognition_scheme;
  const source = desk.input_source || "idle";
  if (source !== previousSource) { if (previousSource !== null) { discardVoiceCapture("入力元が切り替わったため、音声入力を破棄しました。"); stopCommandAudio(); } previousSource = source; clearFrame(); }
  $("preview-placeholder").hidden = source === "camera" && !!frameURL;
  $("source-badge").textContent = source === "camera" ? "カメラ入力" : source === "demo" ? "デモ入力" : "入力待ち";
  $("source-badge").className = "badge " + (source === "idle" ? "badge-neutral" : "badge-teal");
  safeText("preview-tag",source === "camera" ? "CAMERA · LOCAL" : source === "demo" ? "DEMO · LOCAL" : "LOCAL PREVIEW");
  safeText("camera-performance",source === "camera" && Number.isFinite(camera.inference_ms) ? `${camera.inference_ms.toFixed(1)} ms / 推論` : "");
  safeText("people-count",source === "camera" && Number.isFinite(camera.people) ? `検出 ${camera.people}人` : "");
  const craneSelected=camera.running?camera.recognition_scheme==="crane":$("camera-scheme").value==="crane";
  const staticSelected=craneSelected&&(!camera.running||camera.recognition_profile==="camera_static_poses_v1");
  if (craneCamera(s)) {
    const result = camera.crane_result || {};
    const poseStale=Number.isFinite(camera.at)&&Number.isFinite(s.now)&&(s.now-camera.at<0||s.now-camera.at>.5);
    const intent = poseStale?null:Object.hasOwn(commandNames,result.candidate) ? result.candidate : Object.hasOwn(commandNames,result.intent) ? result.intent : null;
    safeText("recognized-signal",poseStale?"最新の骨格を待っています":commandNames[intent] ? Object.hasOwn(referenceNames,result.reference_id)?`${referenceName(result.reference_id)}に近い合図（${commandNames[intent]}：${result.label_assignment_confirmed===true?"候補":"仮対応"}）`:`${commandNames[intent]}（候補）` : "クレーン合図・判定待ち");
    if (staticSelected && !poseStale) safeText("recognized-signal",staticPoseName(intent)?`${staticPoseName(intent)}のポーズ（候補）`:"ポーズを待っています");
    safeText("confidence-text",!poseStale&&Number.isFinite(result.confidence) ? `骨格の見えやすさ ${Math.round(Math.max(0,Math.min(1,result.confidence))*100)}% · 合図の正解率ではありません` : "最新の骨格の見えやすさは未取得です");
    const confidence = !poseStale&&Number.isFinite(result.confidence) ? Math.max(0,Math.min(1,result.confidence)) : 0;
    $("confidence-bar").style.width = `${confidence*100}%`; $("confidence-meter").setAttribute("aria-valuenow",String(Math.round(confidence*100)));$("confidence-meter").setAttribute("aria-label","骨格の見えやすさ。合図の認識正解率ではありません。");
    safeText("preview-tag",matchingCustomWorkflow(s)?"CRANE CANDIDATE · CUSTOM WORKFLOW":"CRANE CANDIDATE · NO MOTION");
    $("pose-match").hidden = true;
  }
  $("camera-arming-status").hidden=!craneSelected;
  const craneResult=camera.crane_result||{},freshPose=Number.isFinite(camera.at)&&Number.isFinite(s.now)&&s.now-camera.at>=0&&s.now-camera.at<=.5;
  const labels=camera.reference_labels;
  const labelsValid=labels&&typeof labels==="object"&&Object.keys(labels).length===7&&Object.keys(referenceNames).every(key=>Object.hasOwn(labels,key)&&Object.hasOwn(commandNames,labels[key]))&&new Set(Object.values(labels)).size===7;
  const referenceList=$("crane-reference-list");referenceList.replaceChildren();
  const referenceBindings=s.desk?.custom_motion?.registry?.bindings;
  if (staticSelected) {
    for (const [intent,description] of Object.entries(staticPoseGuide)) { const row=document.createElement("li");row.textContent=`${staticPoseName(intent)}：${description}`;referenceList.append(row); }
  } else {
    for(const ref of Object.keys(referenceDescriptions)){const row=document.createElement("li");const binding=Array.isArray(referenceBindings)?referenceBindings.find(item=>item?.reference_id===ref&&Object.hasOwn(commandNames,item.intent)):null;const label=labelsValid?labels[ref]:binding?.intent;const confirmed=labelsValid?camera.reference_labels_confirmed===true:binding?.label_assignment_confirmed===true;row.textContent=`${referenceName(ref)} → ${label?commandNames[label]+(confirmed?"（設定を照合済み）":"（仮対応）"):"合図との対応を未取得"}：${referenceDescriptions[ref]}`;referenceList.append(row);}
  }
  safeText("crane-reference-summary",staticSelected?"ポーズの出し方":"収録モーションの読み取り方");
  safeText("crane-reference-note",staticSelected?"カメラに向かって合図のポーズをどうぞ。両腕上げは「停止」と復唱して急停止用モーションへ進みます。同じ合図を繰り返すときは一度腕を下げてください。違うポーズはそのまま出せます。":"収録データとの対応は仮です。両腕を下ろしてから動きを一つ出し、次の合図の前に両腕を下ろしてください。");
  safeText("camera-scheme-help",staticSelected?"繰り返し動かす必要はありません。方向を示すポーズ・両腕上げ・頭上の丸を読み取ります。":"提供モーションを基準に7合図の候補を読み取ります。");
  safeText("camera-arming-status",!camera.running?"最初に両腕を下げて、肩・肘・手首と腰が映る位置で待ってください。":!freshPose?"最新の骨格を待っています。1人だけ映り、肩・肘・手首と腰が見える位置に立ってください。":craneResult.armed===true?"読み取り準備ができました。合図を1つ出してください。":craneResult.arming_reason==="neutral_required_after_event"?"合図候補を記録しました。次の合図の前に、両腕を下げて少し待ってください。":craneResult.arming_reason==="neutral_required_after_tracking_loss"?"姿勢を見失いました。もう一度、両腕を下げて少し待ってください。":"両腕を下げて0.5秒以上待つと、合図の読み取りを準備します。");
  const guideState = cameraGuideState(s);
  if (guideState === "busy") safeText("camera-arming-status",validLocomotion(s)?.busy?"G1本体の移動・停止を処理中です。次の合図は処理が終わってから出してください。":"復唱・再生を処理中です。次の合図は準備完了の音声案内を待ってください。");
  if (guideState === "blocked") safeText("camera-arming-status","合図の受付は停止中です。画面の案内を確認してください。");
  if (guideState === "lost") safeText("camera-arming-status",freshPose && craneResult.arming_reason === "neutral_required_after_tracking_loss" ? "姿勢を見失いました。もう一度、両腕を下げて少し待ってください。" : "最新の骨格を待っています。1人だけ映り、肩・肘・手首と腰が見える位置に立ってください。");
  if (guideState === "wait") safeText("camera-arming-status",camera.state === "starting" ? "カメラを起動中です。映像が出たら両手を楽に下ろしてください。" : "両腕を楽に下ろしてください。短く確認して『合図をどうぞ』と案内します。");
  if (guideState === "lost" && freshPose) {
    const missingPose = craneResult.reasons?.includes("invalid_or_occluded_pose");
    safeText("camera-arming-status",camera.people > 1 ? "複数の人が映っています。操作者1人だけが映る位置にしてください。" : camera.people === 0 ? "人を見つけられていません。腕と腰が映る位置に入ってください。" : missingPose ? "姿勢を見失いました。両腕を下げ、腕と腰が映るよう少し位置を調整してください。長く静止する必要はありません。" : "姿勢を見失いました。両腕を下げてください。姿勢が見えれば短く確認して再開します。");
  }
  if(staticSelected&&!["busy","blocked"].includes(guideState)){
    safeText("camera-arming-status",guideState==="lost"?camera.people>1?"操作者1人だけが映る位置にしてください。":"腕と腰がカメラに映る位置にしてください。映りが戻ればそのまま合図を出せます。":guideState==="next"?"合図を受け付けました。違うポーズはそのまま、同じ合図は一度腕を下げてから出してください。":camera.running&&camera.state==="starting"?"カメラを起動中です。映像が出たら合図のポーズをどうぞ。":"カメラに向かって合図のポーズをどうぞ。同じ合図を繰り返すときは一度腕を下げてください。");
  }
  syncCameraGuidance(s);
  const notice = craneCamera(s) ? desk.camera_notice : null;
  $("camera-notice").hidden = !notice;
  const noticeFlow=notice?matchingCustomWorkflow(s,notice):null;
  safeText("camera-notice",notice ? `カメラからの案内：${typeof notice.echo_text === "string" ? notice.echo_text : commandNames[notice.intent] || "合図の候補"}（認識候補は未検証・${noticeFlow?customPhaseLabel(noticeFlow,s):"独自モーションの送信状態は未取得"}）` : "");
  if(notice?.custom_workflow_started&&!commandHasAudio(notice))safeText("camera-notice-audio","音声案内の準備・応答状況は、独自モーションの実機準備パネルに表示します。");
  if(noticeFlow&&s.desk?.mode==="live"&&["play_audio_pending","echo_settling","custom_execute_pending","motion_wait","finished_unverified"].includes(noticeFlow.phase))safeText("camera-notice-audio","音声の案内先はG1です。実際に聞こえたことは、この表示だけでは確認できません。");
  if (typeof notice?.command_id === "string" && commandHasAudio(notice) && !commandAudioSeen.has(`camera:${notice.command_id}`)) {
    commandAudioSeen.add(`camera:${notice.command_id}`); void playCommandAudio(notice,s.session_id,"camera");
  }
  const selected = source === "demo" ? desk.input_label : null;
  if (selected !== signalShown) {
    signalShown = selected;
    const icon = selected && selected !== "UNKNOWN" ? document.querySelector(`[data-signal="${["CALL","HOLD","DONE"].includes(selected) ? selected : "CALL"}"] svg`) : cameraSymbol;
    $("preview-symbol").replaceChildren(icon.cloneNode(true));
  }
  if (source === "demo") {
    safeText("preview-title",selected === "UNKNOWN" ? "中立の姿勢を入力中" : `${signalNames[selected] || "合図"}のデモを入力中`);
    safeText("preview-description","カメラ認識ではなく、選んだ合図を模擬入力しています。");
  } else if (source === "camera") {
    safeText("preview-title",camera.state === "starting" ? "カメラを準備しています…" : "映像を待っています…");
    safeText("preview-description","腕と腰が映る位置で、両腕を楽に下ろしてください。");
  } else {
    safeText("preview-title",craneSelected?"カメラを開始してポーズを読み取る":"カメラを開始、または従来デモ合図を選択");
    safeText("preview-description",craneSelected?"文字・音声でも同じ合図を入力できます。再生条件とモードは準備状況に表示します。":"従来の腕上げデモを選択しています。");
  }
  $("camera-error").hidden = !camera.error;
  safeText("camera-error",camera.error || "");
  for (const button of document.querySelectorAll("[data-signal]")) {
    const isSelected = selected === button.dataset.signal;
    button.classList.toggle("selected",isSelected);
    button.setAttribute("aria-pressed",String(isSelected));
  }
}
function eventDescription(e) {
  if (e.kind === "direct_handsign_ready") return "復唱後の合図保持を確認・開始案内へ";
  if (e.kind === "gate_event") {
    const g = e.gate_event || {}, name = signalNames[g.signal] || "合図";
    const words = {proposal:`${name}の候補を検出`,rejected:"人が内容を訂正",cancelled:"確認待ちを取消",timeout:"確認の期限切れ"};
    return words[g.kind] || null;
  }
  if (e.kind === "human_confirmation") return "人が内容を確認";
  if (e.kind === "human_result_review") return e.accepted ? (e.simulated ? "人が模擬結果を確認" : "人が姿勢と腕の復帰を目視確認") : "結果の不一致を記録・次動作を停止";
  if (e.kind === "request_sent") {
    const r = e.request || {};
    if (r.operation === "play_audio" || r.operation === "speak") return e.workflow_phase === "echo_pending" ? "候補の復唱を要求" : "作業開始の音声を要求";
    if (r.operation === "gesture") return "同じ姿勢の応答を要求";
    if (r.operation === "release") return "腕の解除を要求";
  }
  if (e.kind === "response_received") return e.abandoned ? "古い応答を破棄" : e.response?.status === "ok" ? "応答要求を受付" : "応答要求でエラー";
  return {workflow_completed:"応答処理の記録を保存",workflow_cancelled:"未送信の処理を取消",workflow_failed:"エラーで処理を停止",session_stopped:"アプリの送信を停止",confirmation_ignored:"古い・無効な確認操作を破棄",bridge_error:"接続エラー",rpc_response_ignored:"照合できない応答を破棄"}[e.kind] || null;
}
function renderEvents(s) {
  const events = Array.isArray(s.last_events) ? s.last_events : [];
  const key = `${s.session_id}:${events.at(-1)?.event_id || "none"}:${Math.floor(s.now)}`;
  if (key === lastEventsKey) return;
  lastEventsKey = key;
  const shown = events.map(e => ({e,text:eventDescription(e)})).filter(item => item.text).slice(-8).reverse();
  $("event-list").replaceChildren();
  if (!shown.length) {
    const empty = document.createElement("li"); empty.className = "empty-event"; empty.textContent = "まだ記録はありません。"; $("event-list").append(empty);
  }
  for (const {e,text} of shown) {
    const li = document.createElement("li"), dot = document.createElement("span"), label = document.createElement("span"), at = document.createElement("span");
    const bad = e.kind.includes("failed") || e.kind.includes("error") || e.response?.status === "error";
    dot.className = "event-dot " + (bad ? "bad" : ["human_confirmation","workflow_completed","response_received"].includes(e.kind) ? "good" : "");
    label.textContent = text; at.className = "event-time";
    at.textContent = Number.isFinite(e.at) ? `${Math.max(0,s.now - e.at).toFixed(0)}秒前` : "";
    li.append(dot,label,at); $("event-list").append(li);
  }
  safeText("event-count",`${events.length}件`);
  safeText("event-detail",JSON.stringify({session_id:s.session_id,phase:s.phase,message:s.message,backend:s.backend,last_events:events.slice(-5)},null,2));
}
function render(s) {
  if (commandAudioSession !== s.session_id) {
    stopCommandAudio(); commandAudioSession = s.session_id; commandAudioSeen.clear();
    if (typeof s.desk?.command?.command_id === "string") commandAudioSeen.add(`command:${s.desk.command.command_id}`);
    if (typeof s.desk?.camera_notice?.command_id === "string") commandAudioSeen.add(`camera:${s.desk.camera_notice.command_id}`);
    const warningId = s.desk?.sensors?.warning?.event_id || s.desk?.sensors?.warning?.audio?.event_id;
    if (typeof warningId === "string") commandAudioSeen.add(`warning:${warningId}`);
  }
  const mock = s.desk?.mode === "mock";
  const armReadOnly=s.desk?.mode==="live"&&s.desk?.motion_backend==="learned_arm"&&s.desk?.arm_output_enabled===false;
  const armTrial=s.desk?.mode==="live"&&s.desk?.motion_backend==="learned_arm"&&s.desk?.arm_output_enabled===true;
  const handsign = handsignMode(s);
  const review = s.desk?.result_review;
  const reviewPending = review?.status === "pending";
  $("mode-badge").textContent = builtinMode(s)?`${mock?"PC内模擬テスト":"実機接続モード"} · 既存モーション代用`:armReadOnly?"実機読取モード・腕の再生はOFF":armTrial?"実機試験モード・腕の再生はON":(mock ? "PC内テスト" : "実機接続モード") + (handsign ? " · 合図で開始" : "");
  $("mode-badge").className = "badge " + (mock ? "badge-teal" : "badge-warning");
  safeText("intro-flow",handsign ? "カメラ → 合図を復唱 → 作業開始の声 → G1の姿勢・復帰 → 両腕を下げて次の合図。" : "カメラ → 人が内容を確認 → 作業開始の声 → G1の姿勢 → 人が結果を確認。");
  safeText("scope-label",armReadOnly?"実機の読み取り・音声確認／腕の再生OFF":mock ? "実機への送信なし" : handsign ? "API応答を表示・実動作は未検証" : review?.human_reported_motion_completed ? "この応答は人が目視確認済み" : "動作の結果は人が確認");
  safeText("response-kicker",handsign ? "02 · ECHO & MATCH" : "02 · CONFIRM & MATCH");
  $("handsign-instructions").hidden = !handsign;
  safeText("confirmation-step-label",handsign ? "開始案内" : "内容確認");
  safeText("result-step-label",handsign ? "次の合図" : "結果確認");
  safeText("result-detail-label",handsign ? "動作の検証" : "人の結果確認");
  safeText("cancel",handsign ? "今回の合図を取り消す" : "今回の確認を取り消す");
  $("connection-badge").className = "connection online";
  $("connection-badge").replaceChildren(document.createElement("i"),document.createTextNode(mock ? "実機未接続" : "実機サービス未検証"));
  $("demo-section").hidden = !mock;
  $("operator-warning").hidden = !s.requires_operator_check;
  safeText("operator-warning",mock ? "結果の不一致または応答不明を記録しました。内容を確認し、新しいセッションからやり直してください。" : "機体の状態が未確認のため、画面からの再開を止めています。現地確認後、起動ターミナルの Ctrl+C でアプリを終了し、起動し直してください。");
  $("runtime-error").hidden = !s.desk?.last_error;
  safeText("runtime-error",s.desk?.last_error || "");
  const phase = s.phase || "idle";
  const phaseLabel = handsign && phase === "completed" ? "両腕を下げて次へ" : phaseNames[phase] || phase;
  safeText("phase-badge",!handsign && reviewPending ? "結果確認待ち" : !handsign && phase === "completed" && review?.status === "accepted" ? "人が結果を確認済み" : phaseLabel);
  $("phase-badge").className = "badge " + (phase === "failed" ? "badge-danger" : errorPhases.has(phase) ? "badge-neutral" : phase === "idle" ? "badge-neutral" : "badge-teal");
  const stage = reviewPending || phase === "completed" ? 4 : phase === "idle" ? 0 : phase.startsWith("echo") ? 1 : phase === "awaiting_confirmation" || (handsign && ["reply_pending","reply_settling"].includes(phase)) ? 2 : ["reply_pending","reply_settling","gesture_pending","holding","release_pending"].includes(phase) ? 3 : -1;
  for (const step of document.querySelectorAll("[data-step]")) { const i = Number(step.dataset.step); step.classList.toggle("active",i === stage && review?.status !== "accepted"); step.classList.toggle("done",i < stage || (phase === "completed" && review?.status === "accepted")); }
  const proposalName = s.proposal && !["idle","stopped"].includes(phase) ? signalNames[s.proposal.signal] : null;
  $("proposal-card").className = "proposal-card" + (s.can_confirm ? " ready" : phase === "failed" ? " failed" : "");
  safeText("proposal-eyebrow",s.can_confirm ? "受け取った合図" : phaseLabel || "状態");
  safeText("proposal-name",proposalName || (phase === "stopped" ? "送信を停止しました" : phase === "failed" ? "確認が必要です" : "合図をどうぞ"));
  safeText("workflow-message",phaseMessage(s));
  const pose = s.proposal?.signal;
  const showPose = ["CALL","DONE"].includes(pose) && !["idle","stopped"].includes(phase);
  $("pose-match").hidden = !showPose;
  if (showPose) {
    const icon = document.querySelector(`[data-signal="${pose}"] svg`);
    $("input-pose-symbol").replaceChildren(icon.cloneNode(true));
    $("output-pose-symbol").replaceChildren(icon.cloneNode(true));
    safeText("pose-match-caption","同じ側の腕・同じ姿勢を、登録済みの動作で返します。細かな軌道・指の形は再現しません。");
  }
  if (personaSelectedSession !== s.session_id) { personaSelectedSession = s.session_id; $("persona").value = s.persona || s.desk?.persona || "standard"; }
  renderVoiceOptions(s);
  renderPersonaStatus();
  $("result-review").hidden = handsign || !review;
  $("result-review").className = "result-review" + (review?.status === "rejected" ? " rejected" : review?.status === "accepted" ? " accepted" : "");
  safeText("result-review-title",mock ? "模擬結果を確認" : "G1の動作を目視で確認");
  safeText("result-review-description",mock ? "PC内の模擬APIが動作と腕の解除を受け付けた記録です。実機の動作確認にはなりません。" : "同じ側の腕で姿勢を返し、その後に腕が戻ったことを確認してください。APIの応答だけでは完了は分かりません。");
  safeText("review-accept",mock ? "模擬結果を確認" : "同じ姿勢・腕の復帰を確認");
  safeText("review-reject",mock ? "不一致として記録" : "違う動き・戻っていない");
  safeText("result-review-status",reviewPending ? "結果を確認するまで、次の動作は受け付けません。" : review?.status === "accepted" ? (mock ? "模擬結果の確認を保存しました。" : "人による目視確認を保存しました。自動検証ではありません。") : review?.status === "rejected" ? (mock ? "不一致を保存しました。内容を確認し、新しいセッションからやり直してください。" : "不一致を保存しました。現地確認後、ターミナルの Ctrl+C で終了し、アプリを起動し直してください。") : "");
  safeText("result-detail",handsign ? "実動作は未検証（結果確認の操作なし）" : review?.status === "accepted" ? (mock ? "模擬結果のみ確認済み" : "人が目視確認済み") : review?.status === "rejected" ? "不一致を報告" : "未確認");
  const remaining = s.gate?.pending && Number.isFinite(s.gate.confirmation_deadline) ? Math.max(0,s.gate.confirmation_deadline - s.now) : null;
  $("deadline").hidden = handsign || remaining === null;
  safeText("deadline-seconds",remaining === null ? "—" : `${remaining.toFixed(1)} 秒`);
  safeText("confirmation-help",handsign ? "確認ボタンやYキーは使いません。復唱から開始案内まで同じ合図を保持してください。動作要求前は今回の合図を取り消せます。送信停止は機体の非常停止ではありません。" : s.can_confirm ? "画面の余白を一度クリックし、合図を保ったまま半角Yを1回押すと確認します。半角Nで訂正できます。" : s.phase === "cancelled" ? "この合図は取り消されました。上の理由を確認し、両腕を下げてからやり直してください。" : "復唱後に確認できます。入力欄や選択欄の外側の余白をクリックし、確認待ちになったら合図を保ったまま半角Yを1回押してください。");
  const confidence = Number.isFinite(s.observation?.confidence) ? Math.min(1,Math.max(0,s.observation.confidence)) : 0;
  safeText("recognized-signal",signalNames[s.observation?.label] || "—");
  safeText("confidence-text",s.desk?.input_source === "demo" ? "模擬入力の信頼度" : `骨格の信頼度 ${Math.round(confidence * 100)}%`);
  $("confidence-bar").style.width = `${confidence * 100}%`;
  $("confidence-meter").setAttribute("aria-valuenow",String(Math.round(confidence * 100)));
  safeText("backend-detail",mock ? (s.backend?.ready ? "PC内の模擬応答 · 準備済み" : "PC内の模擬応答 · 停止中") : "実機用通信 · サービス可用性は未確認");
  safeText("log-path",s.desk?.log_file || "—");
  renderPreview(s); renderTask(s); renderCommand(s); renderCustomMotion(s); renderSensors(s); renderEvents(s); renderControls(); syncAudio(s);
}
function freshSensor(data,timestamp) {
  return data?.stale === false && data[timestamp] != null && Number.isFinite(data.age_seconds) && data.age_seconds >= 0 && !data.error && !["error","stopped","unavailable","waiting","not_received"].includes(data.state);
}
function freshSensorFrame(data) {
  if (data&&Object.hasOwn(data,"frame_stale")) {
    return freshSensor({...data,stale:data.frame_stale,age_seconds:data.frame_age_seconds},"captured_at");
  }
  return freshSensor(data,"captured_at");
}
function clearSensorFrame() {
  sensorFrameEpoch++;
  $("sensor-frame").hidden = true; $("sensor-frame").removeAttribute("src");
  $("sensor-camera-placeholder").hidden = false;
  if (sensorFrameURL) { URL.revokeObjectURL(sensorFrameURL); sensorFrameURL = null; }
}
function drawSensorCloud(points,fresh) {
  const canvas = $("sensor-cloud");
  let ctx; try { ctx = canvas.getContext?.("2d"); } catch (_) { return; }
  if (!ctx) return;
  const width = canvas.width || 640, height = canvas.height || 360, cx = width/2, cy = height/2, scale = (Math.min(width,height)/2-24)/5;
  ctx.clearRect(0,0,width,height); ctx.fillStyle = "#142b3a"; ctx.fillRect(0,0,width,height);
  ctx.strokeStyle = "#294555"; ctx.lineWidth = 1;
  for (let n=-5;n<=5;n++) {ctx.beginPath(); ctx.moveTo(cx-5*scale,cy+n*scale);ctx.lineTo(cx+5*scale,cy+n*scale);ctx.moveTo(cx+n*scale,cy-5*scale);ctx.lineTo(cx+n*scale,cy+5*scale);ctx.stroke();}
  ctx.fillStyle = "#b7cbd5"; ctx.font = "12px sans-serif"; ctx.fillText("+X",cx+5,cy-5*scale+12); ctx.fillText("+Y",cx-5*scale+5,cy-5);
  if (!fresh) {ctx.fillText("点群は未受信、または古いデータです",18,height-15);return;}
  ctx.fillStyle = "#71d3bf";
  for (const point of (Array.isArray(points) ? points.slice(0,512) : [])) {
    if (!Array.isArray(point) || point.length < 3 || !point.slice(0,3).every(Number.isFinite) || Math.abs(point[0]) > 5 || Math.abs(point[1]) > 5) continue;
    ctx.fillRect(cx-point[1]*scale-1.5,cy-point[0]*scale-1.5,3,3);
  }
  ctx.fillStyle = "#fff"; ctx.beginPath();ctx.arc(cx,cy,4,0,Math.PI*2);ctx.fill();
}
function diagnosticValues(value, topic=false) {
  return Array.isArray(value)?[...new Set(value.filter(item=>typeof item==="string"&&item.length>0&&item.length<=512&&item.startsWith("/")&&!/[\x00-\x1f\x7f]/.test(item)&&(!topic||/^\/[A-Za-z0-9_/]+$/.test(item))))].slice(0,20):[];
}
function lidarErrorText(error) {
  return ({
    ambiguous_or_missing_lidar_topic: "LiDARの配信先を特定できていません。点群は未受信です。",
    pointcloud_publishers_missing: "点群の配信元が見つかりません。機体側の配信開始を待っています。",
    no_pointcloud_publishers: "点群の配信元が見つかりません。機体側の配信開始を待っています。",
    no_pointcloud_publisher_discovered: "点群の配信元が見つかりません。機体側の配信開始を待っています。",
    requested_pointcloud2_not_discovered: "指定した点群の配信先が見つかりません。点群は未受信です。",
    point_cloud_sample_is_stale: "点群の更新が止まっています。新しいデータを待っています。"
  })[error] || error;
}
function renderSensorDiagnostics(sensors) {
  const mode=sensors?.mode, diag=sensors?.source_diagnostics||{}, lidar=sensors?.lidar||{};
  const live=connected&&mode==="live", running=sensors?.running===true;
  const setups=live?diagnosticValues(diag.available_ros_setups):[], topics=live?diagnosticValues(lidar.discovered_pointcloud2_topics,true):[];
  const errors=live?[diag.error,lidar.error].filter(value=>typeof value==="string"&&value.length>0).map(value=>value.replace(/[\x00-\x1f\x7f]/g," ").slice(0,200)):[];
  const key=JSON.stringify([connected,mode,running,setups,topics,errors]);
  if (key===sensorDiagnosticsKey) return;
  sensorDiagnosticsKey=key;
  safeText("sensor-diagnostics-status",!connected?"アプリ未接続です。現在の診断候補は分かりません。":mode==="mock"?"模擬データの表示です。実機のROS環境・点群候補は取得していません。":!live?"実機の診断候補は未取得です。G1読み取りを選び、センサー表示を開始して取得元を確認してください。":!running?"表示停止中です。以下は最後に得た診断候補で、現在の受信は未確認です。":setups.length||topics.length?"G1読み取りの診断候補です。候補の発見だけでは映像・点群の受信やLiDAR機種を確認できません。":"G1読み取りを開始していますが、ROS環境・点群候補はまだ得られていません。");
  safeText("sensor-diagnostics-error",errors.length?`診断：${[...new Set(errors)].join(" / ")}`:"");
  safeText("sensor-diagnostic-copy-status","");
  for (const [id,values,field] of [["sensor-ros-setups",setups,"ros_setup"],["sensor-pointcloud-topics",topics,"lidar_topic"]]) {
    const list=$(id);list.replaceChildren();
    if (!values.length) {const row=document.createElement("li");row.textContent="候補は未取得です。対象の環境・起動済みトピックを確認してください。";list.append(row);continue;}
    for (const value of values) {
      const row=document.createElement("li"),code=document.createElement("code"),button=document.createElement("button");
      code.textContent=value;button.type="button";button.className="button button-subtle";button.textContent="設定値をコピー";
      button.addEventListener("click",async()=>{
        if (!connected||sensorDiagnosticsKey!==key) return;
        try {if (!navigator.clipboard?.writeText) throw new Error("clipboard unavailable");await navigator.clipboard.writeText(JSON.stringify(value));if(connected&&sensorDiagnosticsKey===key)safeText("sensor-diagnostic-copy-status",`${field} の値をコピーしました。設定ファイルは変更していません。`);}
        catch (_) {if(connected&&sensorDiagnosticsKey===key)safeText("sensor-diagnostic-copy-status",`コピーできませんでした。候補の文字列を選択し、設定の ${field} へ引用符付きで貼り付けてください。`);}
      });
      row.append(code,button);list.append(row);
    }
  }
}
function renderSensors(s) {
  const sensors = s.desk?.sensors || {}, camera = sensors.camera || {}, lidar = sensors.lidar || {};
  const mode = ["live","mock"].includes(sensors.mode) ? sensors.mode : "unknown", running = sensors.running === true;
  const key = `${s.session_id}:${running}:${mode}:${sensors.source || "none"}`;
  if (key !== sensorSourceKey) {sensorSourceKey = key; clearSensorFrame();}
  if (!sensorLiveDefaultApplied&&s.desk?.mode==="live") {
    if (!sensorModeUserSelected) $("sensor-mode").value=running&&["mock","live"].includes(mode)?mode:"live";
    sensorLiveDefaultApplied=true;
  }
  const sourceKnown=["live","mock"].includes(mode);
  const cameraFresh = sourceKnown && running && freshSensorFrame(camera), lidarFresh = sourceKnown && running && freshSensor(lidar,"received_at");
  if (!cameraFresh && (sensorFrameURL || !$("sensor-frame").hidden)) clearSensorFrame();
  safeText("sensor-badge",running ? mode === "live" ? "G1実機 · 読み取り" : mode === "mock" ? "模擬データ" : "入力元は未確認" : "センサー表示停止中");
  $("sensor-badge").className = "badge " + (running ? mode === "live" ? "badge-warning" : "badge-teal" : "badge-neutral");
  const transport=sensors.transport==="ssh"||sensors.source==="live_ssh"?"SSH：機内カメラ・既存ROS2点群の読み取り":sensors.transport==="sdk"||sensors.source==="live_sdk"?"SDK：画像取得API・点群の読み取り":"実機の受信経路は未取得";
  const device=typeof camera.device==="string"&&camera.device.length<=128?` · カメラ ${camera.device}`:"";
  const topic=typeof lidar.topic==="string"&&lidar.topic.length<=128?` · 点群 ${lidar.topic}${lidar.sensor_kind_verified===true?"":"（LiDAR機種は未照合）"}`:"";
  safeText("sensor-transport-status",mode==="mock"?"模擬データです。G1センサーの受信ではありません。":mode==="live"?transport+device+topic:"受信元は未取得です。入力の選択だけではG1受信は始まりません。");
  renderSensorDiagnostics(sensors);
  const frameAge=Object.hasOwn(camera,"frame_stale")?camera.frame_age_seconds:camera.age_seconds;
  const cameraAge = Number.isFinite(frameAge) ? ` · ${frameAge.toFixed(1)}秒前` : "";
  const lidarAge = Number.isFinite(lidar.age_seconds) ? ` · ${lidar.age_seconds.toFixed(1)}秒前` : "";
  safeText("sensor-camera-status",cameraFresh ? `${mode === "mock" ? "模擬映像" : "映像を受信"}${cameraAge}` : camera.error || (camera.captured_at != null ? `映像が古いため表示を止めています${cameraAge}` : "映像は未受信です。"));
  safeText("sensor-camera-placeholder",cameraFresh ? "映像を取得しています…" : camera.captured_at != null ? "古い映像は表示していません。" : "映像は未受信です。");
  const inferenceFresh=cameraFresh&&freshSensor(camera,"captured_at")&&camera.inference_stale!==true&&(camera.detector_state==null||camera.detector_state==="ready");
  const inferenceUnknown=cameraFresh?(camera.detector_state==="error"?"人物解析はエラーです":"人物解析は未取得、または古い観測です")+(mode==="mock"?"（模擬映像は表示中）。":"（映像は受信中）。"):"人数は未取得、または古い観測です。";
  safeText("sensor-people",inferenceFresh && Number.isFinite(camera.people_count) ? `${mode === "mock" ? "模擬入力の" : "カメラの"}人数推定：${camera.people_count}人（LiDAR距離との対応付けなし）` : inferenceUnknown);
  safeText("sensor-lidar-status",lidarFresh ? `${mode === "mock" ? "模擬点群" : "点群を受信"} · ${Array.isArray(lidar.points) ? Math.min(512,lidar.points.length) : 0}点${lidarAge}` : lidarErrorText(lidar.error) || (lidar.received_at != null ? `点群が古いため表示を止めています${lidarAge}` : "点群は未受信です。"));
  safeText("sensor-distance",lidarFresh && Number.isFinite(lidar.closest_distance_m) ? `最近点：${lidar.closest_distance_m.toFixed(2)}m（人までの距離とは限りません）` : "最近点の距離は未取得です。");
  const warning = sensors.warning || {};
  safeText("perimeter-summary-status",running?`${mode==="mock"?"模擬入力：":""}${warning.message||"センサーの受信を待っています。"}`:"センサー表示は停止中です。下のセンサー欄から開始できます。");
  $("perimeter-summary").className="perimeter-summary"+(running&&warning.level==="danger"?" danger":running&&warning.level&&!["normal","clear","none","info"].includes(warning.level)?" warning":"");
  safeText("sensor-warning",running ? `${mode === "mock" ? "模擬入力：" : ""}${warning.message || "センサーの受信状態を表示しています。"}` : sensors.error || "センサー表示は手動で開始します。");
  $("sensor-warning").className = "sensor-warning" + (running && warning.level === "danger" ? " danger" : running && warning.level && !["normal","clear","none","info"].includes(warning.level) ? " warning" : "");
  const warningId = warning.event_id || warning.audio?.event_id;
  if (s.desk?.surroundings_audio_enabled === false) safeText("sensor-warning-audio","周囲の音声注意はOFFです。センサー映像・点群を表示しています。");
  if (running && s.desk?.surroundings_audio_enabled !== false && warning.audio?.available === true && typeof warningId === "string" && !commandAudioSeen.has(`warning:${warningId}`)) {
    commandAudioSeen.add(`warning:${warningId}`); void playCommandAudio(warning,s.session_id,"warning");
  }
  drawSensorCloud(lidar.points,lidarFresh);
}
async function pollSensorFrame() {
  try {
    const sensors = current?.desk?.sensors;
    if (connected && sensors?.running && ["mock","live"].includes(sensors.mode) && freshSensorFrame(sensors.camera) && !document.hidden) {
      const epoch = sensorFrameEpoch;
      const response = await request("/api/sensors/frame.jpg",{},2500);
      if (epoch !== sensorFrameEpoch || !connected || !current?.desk?.sensors?.running || !freshSensorFrame(current.desk.sensors.camera)) return;
      if (response.status !== 200) {clearSensorFrame();safeText("sensor-camera-placeholder","映像を取得できませんでした。");return;}
      const blob = await response.blob();
      if (epoch !== sensorFrameEpoch || !connected || !freshSensorFrame(current?.desk?.sensors?.camera)) return;
      const previous = sensorFrameURL; sensorFrameURL = URL.createObjectURL(blob); $("sensor-frame").src = sensorFrameURL; $("sensor-frame").hidden = false; $("sensor-camera-placeholder").hidden = true;
      if (previous) URL.revokeObjectURL(previous);
    }
  } catch (_) {clearSensorFrame();safeText("sensor-camera-placeholder","映像を取得できませんでした。");}
  finally {setTimeout(pollSensorFrame,500);}
}
function commandInputReady() {
  return connected && !actionPending && !!current && !current.restart_required && !current.stopped && current.desk?.command_input?.available !== false;
}
function microphoneSupported() {
  return typeof navigator !== "undefined" && typeof navigator.mediaDevices?.getUserMedia === "function" && !!(window.AudioContext || window.webkitAudioContext);
}
function newUtteranceId() {
  if (typeof crypto === "undefined" || typeof crypto.randomUUID !== "function") throw new Error("このブラウザーでは指示の識別子を作れません。");
  return crypto.randomUUID();
}
const locomotionPhaseNames={disabled:"機体移動はOFFです。移動を有効にして起動したアプリだけで使えます。",idle:"機体移動はONです。文字・音声の指示を待っています。",starting:"機体の移動要求を送信中です。",moving:"指定時間の移動・旋回を処理中です。",stopping:"機体への停止要求を処理中です。",finished_unverified:"移動要求と停止要求の処理が終了しました。実際の移動量は未確認です。",stopped_unverified:"停止要求を処理しました。機体の停止完了は未確認です。",failed:"機体移動の処理でエラーが発生しました。"};
function validLocomotion(s){const value=s?.desk?.locomotion;return value?.format==="g1_locomotion_status/v1"&&typeof value.enabled==="boolean"&&typeof value.busy==="boolean"&&Object.hasOwn(locomotionPhaseNames,value.phase)&&value.nominal_only===true&&value.camera_control_enabled===false?value:null;}
function locomotionText(value){return typeof value==="string"&&value.length<=1000?value:"";}
function renderLocomotion(s){
  const status=validLocomotion(s),enabled=status?.enabled===true;
  safeText("locomotion-status",status?locomotionPhaseNames[enabled?status.phase:"disabled"]:s?"機体移動の設定は未取得です。移動可能とは判断していません。":"アプリ未接続のため、機体移動の状態は分かりません。");
  $("locomotion-examples").setAttribute("aria-disabled",String(!enabled));
  $("locomotion-examples").style.opacity=enabled?"1":"0.5";
  const command=status?.command;
  safeText("locomotion-detail",command?.domain==="locomotion"?locomotionText(command.echo_text):"");
  safeText("locomotion-reason",status?[locomotionText(status.reason),locomotionText(status.error)].filter(Boolean).join(" · "):"");
  const limits=status?.limits;
  const validLimits=Number.isFinite(limits?.translation_m)&&limits.translation_m>0&&limits.translation_m<=.3&&Number.isFinite(limits?.rotation_deg)&&limits.rotation_deg>0&&limits.rotation_deg<=30;
  safeText("locomotion-limits",validLimits?`1回の指示：移動は最大${Math.round(limits.translation_m*100)}cm、旋回は最大${limits.rotation_deg}度（目安）。同時に複数の動作は受け付けません。`:"");
}
function renderLocomotionCommand(s,command){
  const phases={locomotion_started:"G1の移動指示を受付",locomotion_stopping:"G1の停止要求を受付",locomotion_disabled:"G1の移動はOFF",locomotion_blocked:"G1の移動指示は未受付",locomotion_failed:"G1の移動処理でエラー・機体の状態を確認",rejected:"G1の移動指示を受け付けられません"};
  const status=validLocomotion(s),matching=status?.command?.command_id===command.command_id;
  safeText("command-badge",phases[command.state]||"G1の移動指示を確認");
  safeText("command-intent",{LOCOMOTION_MOVE:"G1本体の移動",LOCOMOTION_TURN:"G1本体の旋回",LOCOMOTION_STOP:"G1本体の停止要求"}[command.intent]||"G1本体への指示");
  safeText("command-result-status",matching&&["locomotion_started","locomotion_stopping"].includes(command.state)?locomotionPhaseNames[status.phase]:phases[command.state]||"状態を確認してください");
  safeText("command-echo",locomotionText(command.echo_text));
  safeText("command-warning",command.state==="locomotion_failed"?"移動処理でエラーが発生しました。実際に動いたか・停止したかは未確認です。機体の状態を確認してください。同じ入力を自動で再実行しません。":["locomotion_disabled","locomotion_blocked","rejected"].includes(command.state)?"この入力から移動を開始していません。クレーンの腕の合図にも置き換えません。":"文字・音声によるG1本体への指示です。距離・角度は速度×時間の目安で、実際の到達・停止の確認ではありません。");
  safeText("command-reason",locomotionText(command.reason));
  safeText("command-audio-status","この機体移動指示の内容は画面に表示します。クレーン合図の復唱設定はそのまま使えます。");
}
function renderCommand(s) {
  renderLocomotion(s);
  const command = s.desk?.command;
  if(command?.domain==="locomotion"){renderLocomotionCommand(s,command);return;}
  const flow=command?matchingCustomWorkflow(s,command):null;
  const statuses = {recognized:"指示を認識",custom_motion_preparing:flow?customPhaseLabel(flow,s):"独自モーションの準備状態を確認",blocked_motion_unavailable:"実機動作の登録待ち",rejected:"指示を受け付けられません",app_stop_requested:"アプリの送信停止を要求",app_stop_failed:"アプリの停止要求でエラー"};
  const busyCommand=command&&["other_workflow_active","workflow_busy_or_stopped","custom_motion_busy","learned_motion_busy"].includes(command.reason);
  if(busyCommand)statuses.blocked_motion_unavailable="前の処理が進行中・次の指示は未受付";
  safeText("command-badge",command ? statuses[command.state] || "指示の状態を確認" : "指示待ち");
  safeText("command-intent",command ? command.intent==="APP_STOP"?"アプリの再生を中断":commandNames[command.intent] || "指示を判定できませんでした" : "まだ指示はありません");
  safeText("command-result-status",command ? statuses[command.state] || "状態を確認してください" : "");
  safeText("command-echo",typeof command?.echo_text === "string" ? command.echo_text : "");
  const interruption=command&&(command.intent==="APP_STOP"||["app_stop_requested","app_stop_failed"].includes(command.state));
  safeText("command-warning",command ? interruption?"アプリの再生中断を要求しました。機体の非常停止・実際の停止完了を示す表示ではありません。":busyCommand?"この指示は予約されていません。前の処理が終わってから、もう一度入力してください。":command.state === "rejected" ? "この指示から動作は要求していません。1つの定型指示を入力してください。" : flow?["STOP","EMERGENCY_STOP"].includes(command.intent)?"クレーンの停止合図を周囲に伝え、対応する腕の合図を再現する要求です。機体の非常停止操作とは別です。":"独自モーションの受付・要求・応答を表示しています。実際の機体動作の完了は未確認です。":command.motion_dispatched === false ? "対応モーションは未登録・照合待ちです。この指示からG1やクレーンを動かしていません。" : "実際の機体動作が完了したことを示す表示ではありません。" : "");
  safeText("command-reason",typeof command?.reason === "string" ? command.reason : "");
  if(builtinMode(s)&&flow&&!interruption&&!busyCommand&&command?.state!=="rejected")safeText("command-warning","7指示を異なる既存モーションで受け付ける代用です。方向と意味は音声で通知し、標準クレーン合図を再現する動作ではありません。実際の機体動作の完了は未確認です。");
  if(command?.custom_workflow_started&&!commandHasAudio(command))safeText("command-audio-status","音声案内の準備・応答状況は、独自モーションの実機準備パネルに表示します。");
  if(flow&&s.desk?.mode==="live"&&["play_audio_pending","echo_settling","custom_execute_pending","motion_wait","finished_unverified"].includes(flow.phase))safeText("command-audio-status","音声の案内先はG1です。実際に聞こえたことは、この表示だけでは確認できません。");
  if (typeof command?.command_id === "string" && commandHasAudio(command) && !commandAudioSeen.has(`command:${command.command_id}`)) {
    commandAudioSeen.add(`command:${command.command_id}`);
    if (commandAudioSeen.size > 100) commandAudioSeen.delete(commandAudioSeen.values().next().value);
    void playCommandAudio(command,s.session_id);
  }
}
function stopCommandAudio() {
  commandAudioLoading = false;
  commandAudioGeneration++;
  try { commandAudioNode?.stop(); } catch (_) {}
  commandAudioNode = null;
}
function prepareCommandAudio() {
  const Context = window.AudioContext || window.webkitAudioContext;
  if (!Context) return;
  try {
    if (!commandAudioContext || commandAudioContext.state === "closed") commandAudioContext = new Context();
    commandAudioReady = commandAudioContext.resume().then(() => true,() => false);
  } catch (_) { commandAudioReady = Promise.resolve(false); }
}
async function playCommandAudio(command,sessionId,kind = "command") {
  stopCameraGuidance();
  stopCommandAudio(); const generation = commandAudioGeneration;
  const statusId = kind === "camera" ? "camera-notice-audio" : kind === "warning" ? "sensor-warning-audio" : "command-audio-status";
  if (command.audio?.source === "g1") {
    safeText(statusId,command.audio.available === true ? "音声の案内先はG1です。実際に聞こえたことは、この表示だけでは確認できません。" : "G1への音声案内は準備待ちです。"); return;
  }
  const clip = command.audio?.clip;
  const valid = command.audio?.source === "pc" && command.audio?.available === true && typeof clip === "string" && /^crane_(standard|gentle|kansai)_(move_left|move_right|hoist_up|hoist_down|stop|emergency_stop|work_complete|notice_person|notice_obstacle)_(haruka|metan|zundamon)_(normal|slow|fast)$/.test(clip);
  if (!valid) { safeText(statusId,"この案内のPC音声は準備されていません。"); return; }
  if (voiceCapture) {safeText(statusId,"音声入力中のため、PCでの案内再生を控えています。");return;}
  commandAudioLoading = true;
  const stillCurrent = () => {
    if (!connected || generation !== commandAudioGeneration || current?.session_id !== sessionId || voiceCapture) return false;
    if (kind === "camera") return craneCamera(current) && current.desk.camera_notice?.command_id === command.command_id;
    if (kind === "warning") return current.desk?.sensors?.running && (current.desk.sensors.warning?.event_id || current.desk.sensors.warning?.audio?.event_id) === (command.event_id || command.audio?.event_id);
    return current.desk?.command?.command_id === command.command_id;
  };
  try {
    if (!(await commandAudioReady) || !commandAudioContext) { if (stillCurrent()) safeText(statusId,"PC音声を再生するには、画面の入力・開始ボタンを操作してください。"); return; }
    if (!stillCurrent()) return;
    const response = await request(`/command-audio/${clip}.wav`,{},8000);
    if (!response.ok) throw new Error("PC音声を読み込めませんでした。");
    const buffer = await commandAudioContext.decodeAudioData(await response.arrayBuffer());
    if (!stillCurrent()) return;
    const node = commandAudioContext.createBufferSource(); node.buffer = buffer; node.connect(commandAudioContext.destination);
    commandAudioNode = node; node.start();
    node.onended = () => { if (commandAudioNode === node) commandAudioNode = null; };
    safeText(statusId,"PCで案内を再生しています。G1のスピーカーには送信していません。");
  } catch (error) { if (stillCurrent()) safeText(statusId,error.message); }
  finally { if (generation === commandAudioGeneration) commandAudioLoading = false; }
}
async function sendTextCommand() {
  if (!commandInputReady() || voiceCapture) return;
  const text = $("command-text").value.trim();
  if (!text || text.length > 500) { showError("指示は1〜500文字で入力してください。"); return; }
  try { stopAudio(); prepareCommandAudio(); await perform("command_submit",{text,source:"text",utterance_id:newUtteranceId()}); }
  catch (error) { showError(error.message); }
}
function cleanupVoiceCapture(capture) {
  if (!capture) return;
  if (capture.timer) clearTimeout(capture.timer);
  if (capture.timeout) clearTimeout(capture.timeout);
  if (capture.processor) capture.processor.onaudioprocess = null;
  for (const node of [capture.source,capture.processor,capture.mute]) { try { node?.disconnect(); } catch (_) {} }
  for (const track of capture.stream?.getTracks() || []) { try { track.stop(); } catch (_) {} }
  try { const closing = capture.context?.close(); if (closing?.catch) closing.catch(() => {}); } catch (_) {}
}
function discardVoiceCapture(message = "音声入力を取り消しました。") {
  const capture = voiceCapture;
  if (!capture) return;
  voiceGeneration++; voiceCapture = null;
  capture.controller?.abort(); cleanupVoiceCapture(capture);
  voiceMessage = message; renderControls();
}
function currentCapture(capture) {
  return voiceCapture === capture && capture.generation === voiceGeneration && connected && current?.session_id === capture.sessionId && (current.desk?.input_source || "idle") === capture.inputSource && (current.desk?.camera?.recognition_scheme || null) === capture.cameraScheme;
}
function encodeVoicePCM(capture) {
  const samples = new Float32Array(capture.sampleCount); let offset = 0;
  for (const chunk of capture.chunks) { samples.set(chunk,offset); offset += chunk.length; }
  const count = Math.min(160000,Math.floor(samples.length*16000/capture.context.sampleRate));
  if (count < 1600) throw new Error("録音が短すぎます。もう一度、指示を話してください。");
  const bytes = new Uint8Array(count*2), view = new DataView(bytes.buffer), ratio = capture.context.sampleRate/16000;
  for (let i=0;i<count;i++) {
    const start = Math.floor(i*ratio), end = Math.min(samples.length,Math.max(start+1,Math.floor((i+1)*ratio)));
    let value = 0; for (let j=start;j<end;j++) value += Number.isFinite(samples[j]) ? samples[j] : 0;
    value = Math.max(-1,Math.min(1,value/(end-start)));
    view.setInt16(i*2,Math.round(value*(value < 0 ? 32768 : 32767)),true);
  }
  let binary = "";
  for (let i=0;i<bytes.length;i+=8192) binary += String.fromCharCode(...bytes.subarray(i,i+8192));
  return btoa(binary);
}
async function startVoiceCapture() {
  if (voiceCapture || !commandInputReady() || current.desk?.voice_input?.available !== true || !microphoneSupported()) return;
  let capture;
  try {
    stopAudio(); prepareCommandAudio();
    capture = {generation:++voiceGeneration,sessionId:current.session_id,inputSource:current.desk?.input_source || "idle",cameraScheme:current.desk?.camera?.recognition_scheme || null,utteranceId:newUtteranceId(),stage:"permission",chunks:[],sampleCount:0};
    voiceCapture = capture; voiceMessage = "マイクの利用許可を待っています。取り消す場合はもう一度ボタンを押してください。"; renderControls();
    const Context = window.AudioContext || window.webkitAudioContext;
    capture.context = new Context();
    await capture.context.resume();
    if (!currentCapture(capture)) { cleanupVoiceCapture(capture); return; }
    capture.stream = await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,echoCancellation:true,noiseSuppression:true},video:false});
    if (!currentCapture(capture)) { cleanupVoiceCapture(capture); return; }
    for (const track of capture.stream.getTracks()) track.addEventListener?.("ended",() => {
      if (currentCapture(capture) && capture.stage === "recording") discardVoiceCapture("マイク入力が終了したため、録音を破棄しました。");
    });
    const rate = capture.context.sampleRate;
    if (!Number.isFinite(rate) || rate < 8000 || rate > 192000) throw new Error("マイクの録音形式に対応していません。");
    capture.source = capture.context.createMediaStreamSource(capture.stream);
    capture.processor = capture.context.createScriptProcessor(4096,1,1);
    capture.mute = capture.context.createGain(); capture.mute.gain.value = 0;
    capture.processor.onaudioprocess = event => {
      if (!currentCapture(capture) || capture.stage !== "recording") return;
      const input = event.inputBuffer.getChannelData(0), remaining = Math.max(0,Math.floor(rate*10)-capture.sampleCount);
      const chunk = new Float32Array(input.subarray(0,remaining));
      if (chunk.length) { capture.chunks.push(chunk); capture.sampleCount += chunk.length; }
      if (capture.sampleCount >= Math.floor(rate*10)) void finishVoiceCapture();
    };
    capture.source.connect(capture.processor); capture.processor.connect(capture.mute); capture.mute.connect(capture.context.destination);
    capture.stage = "recording"; capture.timer = setTimeout(() => finishVoiceCapture(),10000);
    voiceMessage = "録音中です。指示を1つ話し、終わったらボタンを押してください。最大10秒で文字起こしへ進みます。"; renderControls();
  } catch (error) {
    cleanupVoiceCapture(capture);
    if (capture && voiceCapture === capture) { voiceCapture = null; voiceMessage = error.name === "NotAllowedError" ? "マイクが許可されませんでした。文字入力を使うか、ブラウザーのマイク許可を確認してください。" : error.message; renderControls(); }
  }
}
async function finishVoiceCapture() {
  const capture = voiceCapture;
  if (!capture || capture.stage !== "recording" || !currentCapture(capture)) return;
  capture.stage = "transcribing"; cleanupVoiceCapture(capture);
  voiceMessage = "録音を終了しました。このPCで文字起こししています。"; renderControls();
  try {
    const pcm_base64 = encodeVoicePCM(capture); capture.chunks = [];
    capture.controller = new AbortController(); capture.timeout = setTimeout(() => capture.controller.abort(),30000);
    const response = await fetch("/api/transcribe",{method:"POST",headers:{"Content-Type":"application/json","X-Desk-Token":token},body:JSON.stringify({session_id:capture.sessionId,utterance_id:capture.utteranceId,sample_rate:16000,pcm_base64}),signal:capture.controller.signal,cache:"no-store"});
    const data = await response.json();
    if (!currentCapture(capture)) return;
    if (!response.ok) throw new Error(data.error || "文字起こしを受け付けられませんでした。");
    if (data.session_id !== capture.sessionId || data.utterance_id !== capture.utteranceId) throw new Error("古い文字起こし結果を破棄しました。もう一度入力してください。");
    if (typeof data.text !== "string" || !data.text.trim() || data.text.trim().length > 500) throw new Error("指示を聞き取れませんでした。文字入力で確認するか、もう一度話してください。");
    const text = data.text.trim(); safeText("voice-transcript",text); $("voice-transcript-box").hidden = false;
    voiceCapture = null;
    if (!commandInputReady()) { voiceMessage = "文字起こしは完了しましたが、現在は指示を送れません。文字入力から送り直してください。"; return; }
    const result = await perform("command_submit",{text,source:"voice",utterance_id:capture.utteranceId});
    voiceMessage = result ? "聞き取った指示を送信しました。右側の受付内容を確認してください。" : "指示の送信結果を確認してください。同じ指示を自動では送り直しません。";
  } catch (error) {
    if (voiceCapture === capture) { voiceCapture = null; voiceMessage = error.name === "AbortError" ? "文字起こしが時間内に終わりませんでした。音声からの指示は送信していません。" : error.message; }
  } finally {
    cleanupVoiceCapture(capture);
    if (voiceCapture === capture) voiceCapture = null;
    renderControls();
  }
}
async function toggleVoiceCapture() {
  if (voiceCapture?.stage === "recording") await finishVoiceCapture();
  else if (voiceCapture) discardVoiceCapture();
  else await startVoiceCapture();
}
function selectedTaskSignals() {
  return [$("task-call").checked ? "CALL" : null,$("task-done").checked ? "DONE" : null].filter(Boolean);
}
function currentTaskIsPending(s) {
  const plan = s?.task_plan;
  return !!plan && plan.status === "pending" && plan.session_id === s.session_id && typeof plan.plan_id === "string" && Number.isFinite(plan.expires_at) && plan.expires_at > s.now;
}
function renderTask(s) {
  const plan = s.task_plan;
  const handsign = handsignMode(s);
  const pending = currentTaskIsPending(s);
  const statuses = {pending:handsign ? "準備内容を表示" : "内容の確認待ち",accepted:handsign ? "準備済み" : "人が承認済み",rejected:"見送り済み",expired:"確認期限が切れました"};
  safeText("task-empty-help",handsign ? "話し方と、従来の腕上げデモで使う姿勢を選んで準備します。腕上げを返すには、カメラの種類を従来のデモへ切り替えます。" : "話し方と、従来の腕上げデモで使う姿勢を見て、人が準備を承認します。承認だけではカメラやG1は動きません。");
  safeText("task-accept",handsign ? "この設定で準備する" : "この内容で準備する");
  const effectiveStatus = plan?.status === "pending" && !pending ? "expired" : plan?.status;
  safeText("task-badge",plan ? statuses[effectiveStatus] || "作業状態を確認中" : "作業提案を待っています");
  $("task-badge").className = "badge " + (effectiveStatus === "pending" || effectiveStatus === "accepted" ? "badge-teal" : "badge-neutral");
  $("task-plan-empty").hidden = !!plan;
  $("task-plan-content").hidden = !plan;
  $("task-proposal").className = "task-proposal" + (["accepted","rejected","expired"].includes(effectiveStatus) ? " " + effectiveStatus : "");
  const canPropose = s.can_propose_port_task === true;
  safeText("task-manual-status",!selectedTaskSignals().length ? "受け付ける姿勢を1つ以上選んでください。" : canPropose ? "選んだ話し方・姿勢を、人が承認する前に確認できます。" : pending ? "現在の提案を承認または見送ってから、新しく設定できます。" : "カメラやデモ入力を止め、進行中の合図・結果確認を終えてから設定してください。");
  if (handsign) safeText("task-manual-status",!selectedTaskSignals().length ? "受け付ける姿勢を1つ以上選んでください。" : canPropose ? "選んだ話し方・姿勢をプレビューしてから準備できます。" : pending ? "この設定で準備するか、見送ってから新しく設定できます。" : "カメラやデモ入力を止め、進行中の応答を終えてから設定してください。");
  if (!plan) return;
  safeText("task-plan-source",plan.source === "manual" ? "手動設定からの提案" : "エージェントからの提案");
  safeText("task-plan-instruction",typeof plan.instruction === "string" ? plan.instruction : "港湾の合図支援を準備します。");
  safeText("task-plan-signals",Array.isArray(plan.signals) ? plan.signals.map(signal => signalNames[signal] || "未対応の姿勢").join("・") : "—");
  safeText("task-plan-persona",personaNames[plan.persona] || "未対応の話し方");
  const selectedVoice = availableVoiceOptions(s).find(option => option.id === (plan.voice || "metan"));
  const selectedRate = availableSpeechRates(s).find(option => option.id === (plan.speech_rate || "normal"));
  safeText("task-plan-voice",`${selectedVoice?.name_ja || "未対応の声"}・${selectedRate?.name_ja || "未対応の速さ"}${selectedVoice?.available === false ? "（準備中）" : ""}`);
  safeText("task-plan-status",statuses[effectiveStatus] || "未確認");
  $("task-plan-steps").replaceChildren();
  const steps = handsign ? ["従来の腕上げデモを選んでカメラを開始し、両腕を下げて全身を映す", "対象の合図を保ち、復唱と作業開始の音声案内を聞く", "同じ姿勢と腕の復帰を要求する（実動作の完了は未検証）", "両腕を下げてから次の合図へ進む"] : Array.isArray(plan.steps) ? plan.steps : [];
  for (const text of steps) {
    const item = document.createElement("li"); item.textContent = String(text); $("task-plan-steps").append(item);
  }
  safeText("task-plan-deadline",pending ? `確認まであと ${Math.max(0,plan.expires_at - s.now).toFixed(0)} 秒` : "");
  safeText("task-plan-next",effectiveStatus === "accepted" ? "作業設定を反映しました。カメラを開始して合図を出してください。姿勢ごとの内容確認・結果確認は引き続き必要です。" : effectiveStatus === "expired" ? "期限が切れた提案は開始できません。必要なら新しい提案を作ってください。" : effectiveStatus === "rejected" ? "この内容では開始しません。指示や手動設定を見直せます。" : "承認すると話し方と対象姿勢を設定します。カメラの開始とG1の動作確認は、下の画面で行います。");
  if (handsign) {
    safeText("task-plan-deadline",pending ? `準備できる期限まであと ${Math.max(0,plan.expires_at - s.now).toFixed(0)} 秒` : "");
    if (effectiveStatus === "accepted" || pending) safeText("task-plan-next",effectiveStatus === "accepted" ? "準備ができました。腕上げを返す場合は従来の腕上げデモを選んでカメラを開始してください。復唱後も同じ合図を保つと、開始案内に続いて姿勢と復帰を要求します。" : "この設定で準備したら、下の画面でカメラの種類を選び、開始してください。従来の腕上げデモでも姿勢ごとの確認ボタン操作はありません。");
  }
}
async function copyTaskInstruction() {
  const text = $("task-instruction").value.trim();
  if (!text) return;
  try {
    if (typeof navigator === "undefined" || !navigator.clipboard?.writeText) throw new Error("clipboard unavailable");
    await navigator.clipboard.writeText(text);
    safeText("task-copy-status","コピーしました。この会話へ貼って送ってください。アプリからは送信していません。");
  } catch (_) {
    safeText("task-copy-status","コピーできませんでした。指示文を選択して、この会話へ貼ってください。");
  }
}
function renderPersonaStatus() {
  const active = current?.persona || current?.desk?.persona || "standard";
  const changed = $("persona").value !== active || $("voice").value !== (current?.voice || "metan") || $("speech-rate").value !== (current?.speech_rate || "normal");
  safeText("persona-status",`現在：${personaNames[active] || active}。${changed ? "選んだ話し方・声・速さは「新しいセッション」で反映します。" : handsignMode(current) ? "話し方や声が変わっても、合図から応答までの手順は同じです。" : "話し方や声が変わっても、動作と確認手順は同じです。"}`);
}
function availableVoiceOptions(s) {
  return Array.isArray(s?.voice_options) ? s.voice_options.filter(option => voiceIds.has(option.id) && typeof option.available === "boolean") : [{id:"metan",name_ja:"四国めたん",available:true,credit:"VOICEVOX:四国めたん"}];
}
function availableSpeechRates(s) {
  return Array.isArray(s?.speech_rates) ? s.speech_rates.filter(option => rateIds.has(option.id)) : [{id:"normal",name_ja:"ふつう"}];
}
function voiceSelectionAvailable(voiceId, rateId) {
  return availableVoiceOptions(current).some(option => option.id === $(voiceId).value && option.available) && availableSpeechRates(current).some(option => option.id === $(rateId).value);
}
function renderVoiceOptions(s) {
  const voices = availableVoiceOptions(s), rates = availableSpeechRates(s);
  const key = JSON.stringify([voices,rates]);
  const newSession = voiceSelectedSession !== s.session_id;
  if (voiceInventoryKey !== key || newSession) {
    for (const [id,options,active] of [["voice",voices,s.voice || "metan"],["task-voice",voices,s.voice || "metan"],["speech-rate",rates,s.speech_rate || "normal"],["task-speech-rate",rates,s.speech_rate || "normal"]]) {
      const value = newSession ? active : $(id).value;
      $(id).replaceChildren();
      for (const option of options) { const item = document.createElement("option"); item.value = option.id; item.textContent = option.name_ja + (option.available === false ? " · 準備中" : ""); item.disabled = option.available === false; $(id).append(item); }
      $(id).value = options.some(option => option.id === value) ? value : active;
    }
    voiceInventoryKey = key; voiceSelectedSession = s.session_id;
  }
  for (const [selectId,creditId] of [["voice","voice-credit"],["task-voice","task-voice-credit"]]) {
    const choice = voices.find(option => option.id === $(selectId).value);
    safeText(creditId,choice?.credit || "");
  }
}
function applySnapshot(s) {
  if (!s || typeof s.session_id !== "string" || !Number.isFinite(s.now) || typeof s.can_confirm !== "boolean") throw new Error("状態データを読み取れません");
  if (s.now < lastNow) return;
  if (current && (current.session_id !== s.session_id || (current.desk?.input_source || "idle") !== (s.desk?.input_source || "idle") || (current.desk?.camera?.recognition_scheme || null) !== (s.desk?.camera?.recognition_scheme || null))) invalidateMotionPreview("入力元やセッションが変わったため、収録モーションの再生を止めました。");
  if (voiceCapture && (s.session_id !== voiceCapture.sessionId || (s.desk?.input_source || "idle") !== voiceCapture.inputSource || (s.desk?.camera?.recognition_scheme || null) !== voiceCapture.cameraScheme)) discardVoiceCapture("入力元やセッションが変わったため、音声入力を破棄しました。");
  if (!cameraDefaultsApplied) {
    cameraDefaultsApplied = true;
    if (s.desk?.camera?.running && ["lite","full"].includes(s.desk.camera.variant)) $("camera-model").value = s.desk.camera.variant;
    else if (handsignMode(s) && (s.desk?.mode === "live" || s.desk?.motion_backend === "learned_arm" || builtinMode(s))) $("camera-model").value = "full";
  }
  if (current && current.session_id !== s.session_id) { discardVoiceCapture("セッションが変わったため、音声入力を破棄しました。"); stopAudio(); clearFrame(); audioSeen.clear(); audioEpoch = null; }
  if (current && current.session_id !== s.session_id) invalidateTrainingStatus("セッションが変わりました。学習状況を更新して確認してください。");
  lastNow = s.now; current = s; connected = true;
  $("connection-error").hidden = true;
  render(s);
  renderMotionControls();
  renderTrainingControls();
}
async function perform(action, extras = {}) {
  if (actionPending || !current || (!connected && action !== "stop")) return;
  if (action === "command_submit" && !commandInputReady()) return;
  if (action === "sensor_start" && (current.desk?.sensors?.running || !["mock","live"].includes(extras.mode) || (extras.mode === "live" && current.desk?.mode !== "live"))) return;
  if (handsignMode(current) && ["confirm","reject","result_review"].includes(action)) return;
  if (action === "confirm" && !current.can_confirm) return;
  if (action === "result_review" && current.desk?.result_review?.status !== "pending") return;
  if (["task_accept","task_reject"].includes(action) && (current.can_decide_port_task !== true || !currentTaskIsPending(current))) return;
  if (action === "task_propose_manual" && (current.can_propose_port_task !== true || !selectedTaskSignals().length)) return;
  if (action === "task_propose_manual" && !voiceSelectionAvailable("task-voice","task-speech-rate")) return;
  if (action === "restart" && !voiceSelectionAvailable("voice","speech-rate")) return;
  if (["stop","restart","demo","camera_start","camera_stop","task_accept"].includes(action)) discardVoiceCapture("入力設定が変わったため、音声入力を破棄しました。");
  const payload = {action,session_id:current.session_id,...extras};
  if (action === "confirm" || action === "reject" || action === "result_review") payload.proposal_id = current.proposal_id;
  if (action === "restart") { payload.persona = $("persona").value; payload.voice = $("voice").value; payload.speech_rate = $("speech-rate").value; }
  if (["task_accept","task_reject"].includes(action)) payload.plan_id = current.task_plan.plan_id;
  if (action === "task_propose_manual") { payload.persona = $("task-persona").value; payload.signals = selectedTaskSignals(); payload.voice = $("task-voice").value; payload.speech_rate = $("task-speech-rate").value; }
  actionPending = true; showError(""); renderControls();
  if (["cancel","stop","restart","demo","camera_start","camera_stop","task_accept"].includes(action)) stopAudio();
  try {
    const response = await request("/api/action",{method:"POST",headers:{"Content-Type":"application/json","X-Desk-Token":token},body:JSON.stringify(payload)},["restart","task_accept"].includes(action) ? 22000 : 8000);
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || `操作を受け付けられませんでした (${response.status})`);
    applySnapshot(data);
    if (action === "task_accept" && current === data && data.task_plan?.status === "accepted" && data.task_plan.plan_id === payload.plan_id && data.task_plan.applied_session_id === data.session_id) {
      try { $("input-title")?.scrollIntoView?.({behavior:"smooth",block:"start"}); }
      catch (_) { /* Navigation is optional; preparation has already succeeded. */ }
    }
    return data;
  } catch (error) {
    if (error.name === "AbortError" || error instanceof TypeError) markDisconnected(error.message);
    showError(error.name === "AbortError" ? "応答がありません。結果を確認してから操作してください。" : error.message);
  } finally { actionPending = false; renderControls(); }
}
async function pollState() {
  try { const response = await request("/api/state"); if (!response.ok) throw new Error("state unavailable"); applySnapshot(await response.json()); }
  catch (error) { markDisconnected(error.message); }
  finally { setTimeout(pollState,connected ? 200 : 1000); }
}
async function pollFrame() {
  try {
    if (connected && current?.desk?.input_source === "camera" && current.desk.camera?.running && !document.hidden) {
      const epoch = frameEpoch;
      const response = await request("/api/frame.jpg",{},2500);
      if (response.status === 200) {
        const blob = await response.blob();
        if (epoch === frameEpoch && connected && current?.desk?.input_source === "camera") {
          const old = frameURL; frameURL = URL.createObjectURL(blob); $("camera-frame").src = frameURL; $("camera-frame").hidden = false; $("preview-placeholder").hidden = true;
          if (old) URL.revokeObjectURL(old);
        }
      }
    }
  } catch (_) { /* State polling controls availability; a missing frame cannot confirm. */ }
  finally { setTimeout(pollFrame,150); }
}
async function decodedClip(clip) {
  if (!decodedAudio.has(clip)) {
    const response = await request(`/audio/${clip}.wav`);
    if (!response.ok) throw new Error("音声ファイルを読み込めません");
    const decoded = await audioContext.decodeAudioData(await response.arrayBuffer());
    decodedAudio.set(clip,decoded);
  }
  return decodedAudio.get(clip);
}
function cueIsCurrent(s, cue) {
  return !!cue && cue.session_id === s.session_id && cue.proposal_id === s.proposal_id && typeof cue.request_id === "string" && /^(?:(call|hold|done)_(echo|confirmed)|pose_(standard|gentle|kansai)_(call|done)_(echo|confirmed)(?:_(haruka|metan|zundamon)_(normal|slow|fast))?)$/.test(cue.clip);
}
function cueMatchesPhase(s, cue) {
  return !!cue && s.phase === (/_echo(?:_(haruka|metan|zundamon)_(normal|slow|fast))?$/.test(cue.clip) ? "echo_settling" : "reply_settling");
}
async function syncAudio(s) {
  if (audioEpoch !== s.desk?.audio_epoch) { audioEpoch = s.desk?.audio_epoch; stopAudio(false); }
  const cue = s.desk?.audio_cue;
  if (!connected || !$("local-audio").checked || s.desk?.mode !== "mock" || errorPhases.has(s.phase) || !cueIsCurrent(s,cue)) { stopAudio(false); return; }
  // A retained cue is a record, not a request to replay an old utterance.
  if (!cueMatchesPhase(s,cue)) {
    audioSeen.add(cue.request_id);
    if (!audioNode) stopAudio(false); // Invalidate a pending decode; let started speech finish.
    return;
  }
  if (audioSeen.has(cue.request_id)) return;
  audioSeen.add(cue.request_id);
  if (audioSeen.size > 100) audioSeen.delete(audioSeen.values().next().value);
  stopAudio(false); const generation = audioGeneration;
  try {
    const buffer = await decodedClip(cue.clip);
    if (generation !== audioGeneration || !connected || !$("local-audio").checked || current?.desk?.audio_cue?.request_id !== cue.request_id || !cueIsCurrent(current,cue) || !cueMatchesPhase(current,cue)) return;
    if (audioContext.state !== "running") throw new Error("PC音声を一度OFFにして、もう一度ONにしてください");
    const node = audioContext.createBufferSource(); node.buffer = buffer; node.connect(audioContext.destination); audioNode = node; node.start();
    safeText("audio-status","PCで復唱を再生中 · G1からの発話ではありません");
    node.onended = () => { if (audioNode === node) { audioNode = null; safeText("audio-status","ON · PCで再生します。G1からの発話ではありません"); } };
  } catch (error) { if (generation === audioGeneration) safeText("audio-status",error.message); }
}
// Recorded data review is deliberately independent from perform() and the robot workflow.
const motionStates = {ready_raw:"受信済み・形式確認中",empty:"0バイト・取り込み待ち",invalid:"読み込みできません"};
function motionId(value) { return typeof value === "string" && /^[A-Za-z0-9_-]{1,80}$/.test(value); }
function motionMappingText(value) { return Object.hasOwn(commandNames,value?.mapping?.intent || "") ? `設定された合図：${commandNames[value.mapping.intent]}（実機未接続）` : "合図との対応は未設定"; }
function motionNow() { return Date.now()/1000; }
function pauseMotionPreview() {
  motionPlaying = false;
  if (motionTimer !== null) clearTimeout(motionTimer);
  motionTimer = null;
  renderMotionControls();
}
function invalidateMotionPreview(message = "") {
  motionEpoch++;
  if (motionFKController) motionFKController.abort();
  motionFKController = null; motionKinematics = null;
  $("motion-fk-views").hidden = true;
  pauseMotionPreview();
  motionLoading = false; motionClip = null; motionFrame = 0;
  $("motion-preview").hidden = true;
  $("motion-values").textContent = "";
  if (message) safeText("motion-status",message);
  renderMotionControls();
}
function renderMotionControls() {
  const selected = motionCatalog.find(item => item.id === $("motion-select").value);
  $("motion-refresh").disabled = !connected || motionLoading || document.hidden;
  $("motion-select").disabled = !connected || motionLoading || !motionCatalog.length;
  $("motion-load").disabled = !connected || motionLoading || document.hidden || selected?.state !== "ready_raw";
  $("motion-play").disabled = !connected || motionLoading || document.hidden || !motionClip;
  $("motion-seek").disabled = !connected || motionLoading || !motionClip;
  safeText("motion-play",motionPlaying ? "再生を止める" : "PC内で再生");
}
function validMotionCatalog(value) {
  if (!value || value.format !== "motion_library/v1" || value.robot_execution_allowed !== false || !Array.isArray(value.clips) || value.clips.length > 200) throw new Error("モーション一覧の形式が正しくありません。");
  const ids = new Set();
  for (const clip of value.clips) {
    if (!clip || !motionId(clip.id) || ids.has(clip.id) || !Object.hasOwn(motionStates,clip.state) || clip.robot_execution_allowed !== false) throw new Error("モーション一覧の識別情報が正しくありません。");
    ids.add(clip.id);
  }
  return value.clips;
}
async function refreshMotionCatalog() {
  if (!connected || document.hidden || motionLoading) return;
  const selected = $("motion-select").value;
  invalidateMotionPreview(); motionLoading = true; renderMotionControls();
  const epoch = motionEpoch;
  safeText("motion-status","収録ファイルを確認しています…");
  try {
    const response = await request("/api/motions",{},12000);
    if (!response.ok) throw new Error("収録ファイルの一覧を読み込めませんでした。");
    const catalog = validMotionCatalog(await response.json());
    if (epoch !== motionEpoch || !connected || document.hidden) return;
    motionCatalog = catalog;
    $("motion-select").replaceChildren(); $("motion-list").replaceChildren();
    for (const clip of catalog) {
      const title = typeof clip.title === "string" ? clip.title.slice(0,100) : clip.id;
      const option = document.createElement("option"); option.value = clip.id; option.textContent = `${title} · ${motionStates[clip.state]}`; $("motion-select").append(option);
      const item = document.createElement("li"); item.className = clip.state === "ready_raw" ? "motion-file-ready" : "motion-file-pending";
      item.textContent = `${typeof clip.source_file === "string" ? clip.source_file.slice(0,180) : clip.id} — ${motionStates[clip.state]} · ${motionMappingText(clip)}`;
      $("motion-list").append(item);
    }
    $("motion-select").value = catalog.some(clip => clip.id === selected && clip.state === "ready_raw") ? selected : catalog.find(clip => clip.state === "ready_raw")?.id || catalog[0]?.id || "";
    const ready = catalog.filter(clip => clip.state === "ready_raw").length;
    const mapped=catalog.filter(clip=>Object.hasOwn(commandNames,clip.mapping?.intent || "")).length;
    safeText("motion-status",`${catalog.length}件中${ready}件を読み込めます。${mapped ? `${mapped}件に合図の対応設定があります。実機実行は未接続です。` : "番号と合図の対応は未設定です。"}`);
  } catch (error) {
    if (epoch === motionEpoch) { motionCatalog = []; $("motion-select").replaceChildren(); $("motion-list").replaceChildren(); safeText("motion-status",error.message); }
  } finally { if (epoch === motionEpoch) { motionLoading = false; renderMotionControls(); } }
}
function validateMotionPreview(value, id) {
  if (!value || value.format !== "g1_raw_capsule/v1" || value.id !== id || typeof value.capsule_id !== "string" || !value.capsule_id.trim() || value.robot_execution_allowed !== false || !Number.isInteger(value.frame_count) || value.frame_count < 3 || value.frame_count > 72000 || !Number.isFinite(value.fps) || value.fps < 1 || value.fps > 240) throw new Error("収録モーションの形式・フレーム数が正しくありません。");
  const duration = (value.frame_count-1)/value.fps;
  if (!Number.isFinite(value.duration_seconds) || Math.abs(value.duration_seconds-duration) > .001 || duration > 300) throw new Error("モーションの時間情報が一致しません。");
  for (const [name,width] of [["root_pos",3],["root_rot",4],["dof_pos",29]]) {
    const frames = value.arrays?.[name];
    if (!Array.isArray(frames) || frames.length !== value.frame_count || frames.some(frame => !Array.isArray(frame) || frame.length !== width || frame.some(number => typeof number !== "number" || !Number.isFinite(number) || Math.abs(number)>1e8))) throw new Error("モーションの数値・配列の大きさが正しくありません。");
  }
  let maxJoint = .001, minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const frame of value.arrays.dof_pos) for (const number of frame) maxJoint = Math.max(maxJoint,Math.abs(number));
  for (const point of value.arrays.root_pos) {minX=Math.min(minX,point[0]);maxX=Math.max(maxX,point[0]);minY=Math.min(minY,point[1]);maxY=Math.max(maxY,point[1]);}
  return {...value,previewBounds:{maxJoint,minX,maxX,minY,maxY}};
}
async function loadMotionPreview() {
  if (!connected || document.hidden || motionLoading) return;
  const id = $("motion-select").value, entry = motionCatalog.find(clip => clip.id === id);
  if (!motionId(id) || entry?.state !== "ready_raw") return;
  invalidateMotionPreview(); motionLoading = true; renderMotionControls();
  const epoch = motionEpoch;
  safeText("motion-status","記録値を読み込んでいます…");
  try {
    const response = await request(`/api/motions/${encodeURIComponent(id)}`,{},12000);
    if (!response.ok) throw new Error("収録モーションを読み込めませんでした。一覧を更新してください。");
    const clip = validateMotionPreview(await response.json(),id);
    if (epoch !== motionEpoch || !connected || document.hidden || $("motion-select").value !== id) return;
    motionClip = clip; motionFrame = 0;
    $("motion-preview").hidden = false;
    $("motion-seek").max = String(clip.frame_count-1); $("motion-seek").value = "0";
    safeText("motion-summary",`記録 ${typeof clip.title === "string" ? clip.title.slice(0,100) : id} · ${clip.fps} Hz · ${clip.frame_count}フレーム · ${clip.duration_seconds.toFixed(2)}秒 · ${motionMappingText(clip)}`);
    safeText("motion-status","受信済み・形式確認中。PC内の記録値表示だけを再生できます。");
    drawMotionFrame();
    void loadMotionKinematics(clip,epoch);
  } catch (error) { if (epoch === motionEpoch) safeText("motion-status",error.message); }
  finally { if (epoch === motionEpoch) {motionLoading = false; renderMotionControls();} }
}
function drawMotionFrame() {
  if (!motionClip) return;
  const clip=motionClip, values=clip.arrays.dof_pos[motionFrame], root=clip.arrays.root_pos[motionFrame], bounds=clip.previewBounds;
  $("motion-seek").value=String(motionFrame);
  safeText("motion-time",`${(motionFrame/clip.fps).toFixed(2)} / ${clip.duration_seconds.toFixed(2)}秒 · ${motionFrame+1}/${clip.frame_count}`);
  safeText("motion-values",`root XYZ: ${root.map(number=>number.toFixed(5)).join(", ")}\nroot rotation（成分順未確認）: ${clip.arrays.root_rot[motionFrame].map(number=>number.toFixed(5)).join(", ")}\n`+values.map((number,index)=>`${String(index).padStart(2,"0")}: ${number.toFixed(5)}`).join("  "));
  const bars=$("motion-joints").getContext?.("2d"), trail=$("motion-root").getContext?.("2d");
  if (bars) {
    bars.clearRect(0,0,760,320);bars.fillStyle="#f1f6f8";bars.fillRect(0,0,760,320);
    bars.strokeStyle="#b8ccd4";bars.beginPath();bars.moveTo(25,160);bars.lineTo(745,160);bars.stroke();
    for (let index=0;index<29;index++) {const height=values[index]/bounds.maxJoint*118,x=28+index*24.5;bars.fillStyle=height>=0?"#087f7a":"#3b73a2";bars.fillRect(x,Math.min(160,160-height),15,Math.max(.8,Math.abs(height)));bars.fillStyle="#536d7d";bars.font="12px sans-serif";bars.fillText(String(index),x,300);}
    bars.fillStyle="#536d7d";bars.fillText(`記録値 ±${bounds.maxJoint.toFixed(3)}（単位・関節順未確認）`,25,22);
  }
  if (trail) {
    trail.clearRect(0,0,760,320);trail.fillStyle="#f1f6f8";trail.fillRect(0,0,760,320);
    const span=Math.max(bounds.maxX-bounds.minX,bounds.maxY-bounds.minY,.001), scale=250/span;
    const xy=point=>[380+(point[0]-(bounds.minX+bounds.maxX)/2)*scale,160-(point[1]-(bounds.minY+bounds.maxY)/2)*scale];
    const stride=Math.max(1,Math.ceil(clip.frame_count/2000));trail.strokeStyle="#9ebbc4";trail.beginPath();
    for(let frame=0;frame<clip.frame_count;frame+=stride){const point=xy(clip.arrays.root_pos[frame]);if(frame===0)trail.moveTo(...point);else trail.lineTo(...point);}trail.stroke();
    const point=xy(root);trail.fillStyle="#087f7a";trail.beginPath();trail.arc(...point,6,0,Math.PI*2);trail.fill();trail.fillStyle="#536d7d";trail.font="12px sans-serif";trail.fillText("横 X / 縦 Y · 座標方向・距離単位は未確認",25,22);
  }
  drawMotionKinematics();
}
function validateMotionKinematics(value,clip) {
  const digest=clip.provenance?.archive_sha256;
  if (!value || value.format!=="g1_conditional_fk_preview/v1" || value.robot_execution_allowed!==false || value.assumed_profile!=="gmr_g1_29dof_xyzw" || value.profile_applies_to_recording!=="unconfirmed" || value.units_assumed!=="m" || value.coordinates_assumed!=="right_handed_z_up_x_forward" || typeof digest!=="string" || !/^[a-f0-9]{64}$/.test(digest) || value.archive_sha256!==digest || value.fps!==clip.fps || value.frame_count!==clip.frame_count) throw new Error("骨格図と元の収録データ・仮定条件が一致しません。");
  const names=value.body_names,edges=value.edges;
  if (!Array.isArray(names)||names.length<2||names.length>128||new Set(names).size!==names.length||names.some(name=>typeof name!=="string"||!/^[A-Za-z0-9_-]{1,100}$/.test(name)||["__proto__","constructor","prototype"].includes(name))) throw new Error("骨格図の部位名が正しくありません。");
  if (!Array.isArray(edges)||edges.length<1||edges.length>256||edges.some(edge=>!Array.isArray(edge)||edge.length!==2||edge[0]===edge[1]||!names.includes(edge[0])||!names.includes(edge[1]))) throw new Error("骨格図の接続情報が正しくありません。");
  if (!Array.isArray(value.frames)||value.frames.length!==clip.frame_count||value.frames.length*names.length>1000000) throw new Error("骨格図のフレーム数が一致しないか、表示上限を超えています。");
  const minimum=[Infinity,Infinity,Infinity],maximum=[-Infinity,-Infinity,-Infinity];
  for (const frame of value.frames) {
    if (!frame||typeof frame!=="object"||Array.isArray(frame)||Object.keys(frame).length!==names.length) throw new Error("骨格図のフレーム形式が正しくありません。");
    for (const name of names) {
      const point=Object.hasOwn(frame,name)?frame[name]:null;
      if (!Array.isArray(point)||point.length!==3||point.some(number=>typeof number!=="number"||!Number.isFinite(number)||Math.abs(number)>10000)) throw new Error("骨格図の座標に不正な値があります。");
      for(let axis=0;axis<3;axis++){minimum[axis]=Math.min(minimum[axis],point[axis]);maximum[axis]=Math.max(maximum[axis],point[axis]);}
    }
  }
  return {...value,previewBounds:{minimum,maximum}};
}
async function loadMotionKinematics(clip,epoch) {
  motionKinematics=null;$("motion-fk-views").hidden=true;
  safeText("motion-fk-status","この記録の骨格図は用意されていません。数値の確認は続けられます。");
  if (clip.kinematic_preview_url===undefined || clip.kinematic_preview_url===null) return;
  const expected=`/api/motions/${encodeURIComponent(clip.id)}/kinematics`;
  if (!motionId(clip.id)||clip.kinematic_preview_url!==expected) {safeText("motion-fk-status","骨格図の取得先が一致しないため、取得しません。数値の確認は続けられます。");return;}
  if (motionFKController)motionFKController.abort();
  const controller=new AbortController();motionFKController=controller;
  const timer=setTimeout(()=>controller.abort(),12000);
  safeText("motion-fk-status","仮定モデルの骨格図を読み込んでいます…");
  try {
    const response=await fetch(expected,{signal:controller.signal,cache:"no-store"});
    if(!response.ok)throw new Error("骨格図を取得できませんでした。");
    const size=response.headers?.get("Content-Length");
    if(size!==undefined&&size!==null&&(!/^\d+$/.test(size)||Number(size)>32*1024*1024))throw new Error("骨格図のデータが表示上限を超えています。");
    const value=await response.json();
    if(epoch!==motionEpoch||motionClip!==clip||!connected||document.hidden||controller.signal.aborted)return;
    const result=validateMotionKinematics(value,clip);
    motionKinematics=result;$("motion-fk-views").hidden=false;
    safeText("motion-fk-status",`${result.body_names.length}部位・${result.edges.length}接続を、原本と同じフレームで表示します。仮定の一致は未確認です。`);
    drawMotionKinematics();
  } catch(error) {
    if(epoch===motionEpoch&&motionClip===clip&&!controller.signal.aborted)safeText("motion-fk-status",`${error.message} 数値の確認は続けられます。`);
    else if(epoch===motionEpoch&&motionClip===clip)safeText("motion-fk-status","骨格図の読み込みがタイムアウトしました。数値の確認は続けられます。");
  } finally {clearTimeout(timer);if(motionFKController===controller)motionFKController=null;}
}
function drawMotionKinematics() {
  if(!motionClip||!motionKinematics)return;
  const data=motionKinematics,frame=data.frames[motionFrame],{minimum,maximum}=data.previewBounds;
  const horizontal=Math.max(maximum[0]-minimum[0],maximum[1]-minimum[1],.1),vertical=Math.max(maximum[2]-minimum[2],.1);
  const scale=Math.min(650/horizontal,365/vertical);
  for(const [id,axis,label] of [["motion-fk-front",1,"横 +Y / 縦 +Z"],["motion-fk-side",0,"横 +X / 縦 +Z"]]){
    const canvas=$(id),context=canvas.getContext?.("2d");if(!context)continue;
    context.clearRect(0,0,760,480);context.fillStyle="#f1f6f8";context.fillRect(0,0,760,480);
    const xy=point=>[380+(point[axis]-(minimum[axis]+maximum[axis])/2)*scale,250-(point[2]-(minimum[2]+maximum[2])/2)*scale];
    context.strokeStyle="#d9e5e9";context.lineWidth=1;
    for(let line=60;line<=440;line+=40){context.beginPath();context.moveTo(30,line);context.lineTo(730,line);context.stroke();}
    for(const [parent,child] of data.edges){context.strokeStyle=child.startsWith("left_")?"#087f7a":child.startsWith("right_")?"#b66b19":"#486c80";context.lineWidth=3;context.beginPath();context.moveTo(...xy(frame[parent]));context.lineTo(...xy(frame[child]));context.stroke();}
    for(const name of data.body_names){const point=xy(frame[name]);context.fillStyle=name.startsWith("left_")?"#087f7a":name.startsWith("right_")?"#b66b19":"#486c80";context.beginPath();context.arc(...point,/wrist|elbow|shoulder/.test(name)?4.2:3,0,Math.PI*2);context.fill();}
    context.font="13px sans-serif";context.fillStyle="#536d7d";context.fillText(label+" · 仮定した m 座標",25,23);context.fillText(`No Physics · ${(motionFrame/motionClip.fps).toFixed(2)}秒`,25,462);
  }
}
function tickMotionPreview() {
  if (!motionPlaying || !motionClip || !connected || document.hidden) {pauseMotionPreview();return;}
  const elapsed=Math.max(0,motionNow()-motionPlayStart);
  motionFrame=Math.min(motionClip.frame_count-1,motionPlayFrame+Math.floor(elapsed*motionClip.fps+1e-7));
  drawMotionFrame();
  if(motionFrame===motionClip.frame_count-1){pauseMotionPreview();safeText("motion-status","PC内の再生が終わりました。実機への送信はありません。");return;}
  motionTimer=setTimeout(tickMotionPreview,33);
}
function toggleMotionPreview() {
  if(motionPlaying){pauseMotionPreview();return;}
  if(!motionClip || !connected || document.hidden || motionLoading)return;
  if(motionFrame>=motionClip.frame_count-1)motionFrame=0;
  motionPlaying=true;motionPlayFrame=motionFrame;motionPlayStart=motionNow();renderMotionControls();tickMotionPreview();
}
const trainingStateNames={not_started:"未開始",preparing:"準備中",running:"学習処理中",completed:"学習処理終了",failed:"処理エラー"};
const trainingEvaluationNames={not_run:"評価は未実施",running:"評価中",passed:"設定した評価基準を達成",failed:"設定した評価基準は未達"};
const customPhaseNames={idle:"受付待ち",unavailable:"学習成果・実機条件の確認待ち",prepare_pending:"受付済み・学習成果と再生条件を確認中",custom_list_pending:"受付済み・機体の登録内容を確認中",play_audio_pending:"周囲への音声案内を要求中",echo_settling:"周囲へ案内中",start_pending:"学習済みモーションの開始を要求中",custom_execute_pending:"独自モーションの実行を要求中",motion_wait:"再生の待機時間中・実動作は未確認",finished_unverified:"再生処理終了・実動作の完了は未確認",stop_waiting_for_inflight:"停止要求済み・処理中の応答待ち",custom_stop_pending:"独自モーションの停止を要求中",releasing:"中断要求済み・腕の制御権を解除中",stopped_unverified:"停止処理済み・実機の停止は未確認",failed:"処理エラー・後続の送信を停止"};
const builtinPhaseNames={idle:"受付待ち",unavailable:"既存モーションの利用条件を確認",play_audio_pending:"クレーンの動きを復唱中",echo_settling:"周囲へ案内中",gesture_pending:"動作の応答を待っています",motion_wait:"動作の応答後、約2秒保持しています",release_pending:"腕を戻しています（応答待ち）",finished_unverified:"既存モーションと復帰のAPI応答済み・実動作は未確認",stop_waiting_for_inflight:"処理中の応答を待って中断",custom_stop_pending:"既存動作の中断を要求中",stopped_unverified:"中断処理済み・実機の停止は未確認",failed:"処理エラー・後続の送信を停止"};
const builtinActions={MOVE_LEFT:[24,"ウルトラマンポーズ"],MOVE_RIGHT:[23,"右腕上げ"],HOIST_UP:[26,"頭上で手振り"],HOIST_DOWN:[17,"両手を合わせる"],STOP:[15,"両腕上げ"],EMERGENCY_STOP:[22,"拒否の合図"],WORK_COMPLETE:[18,"ハイタッチの姿勢"]};
const customReasonNames={motion_unbound:"合図に対応する独自モーションが未割当です。",trained_motion_not_verified:"合図・学習成果・機体登録内容の照合が未完了です。",registry_missing:"対応表がまだありません。",registry_invalid:"対応表の形式を確認できません。",robot_motion_not_registered:"指定した独自モーションを機体の登録一覧で確認できません。",registered_duration_mismatch:"機体の登録時間と確認済みの時間が一致しません。",artifact_missing:"確認対象の学習成果ファイルがありません。",artifact_hash_mismatch:"確認済みの成果とファイル内容が一致しません。",artifact_changed:"検査中に成果ファイルが変わりました。",bridge_unavailable:"実行経路が利用できません。",bridge_submit_failed:"実行要求を受け付けられませんでした。",rpc_timeout:"応答が時間内に届きませんでした。",rpc_failed_or_malformed:"APIの応答を確認できません。",application_stop_api_acknowledged:"停止APIが応答しました。実機の停止完了を示すものではありません。",operator_stop:"操作者が停止を要求しました。",stop:"停止の指示を受け付けました。",emergency_stop:"急停止の指示を受け付けました。機体の非常停止操作とは別です。"};
function customReason(value){return typeof value==="string"&&value.length<=200?(customReasonNames[value]||`確認事項：${value}`):"";}
function customPhaseLabel(flow,s){if(builtinMode(s)&&flow.format==="builtin_crane_workflow/v1")return flow.phase==="finished_unverified"&&s.desk.mode==="mock"?"既存モーションの模擬テスト終了・実動作は未確認":builtinPhaseNames[flow.phase];if(flow.backend==="learned_arm"&&flow.phase==="motion_wait")return "学習済み軌跡を処理中・実動作は未確認";if(flow.phase==="finished_unverified")return s?.desk?.mode==="mock"?"PC内再生テスト終了・実動作の完了は未確認":"再生指令を終了・実機確認前";return customPhaseNames[flow.phase];}
Object.assign(customReasonNames,{reference_labels_need_onsite_review:"合図と左右の基準は、現地で一度照合する必要があります。",reference_unassigned:"収録と合図の対応が未割当です。",trained_motion_not_available:"この機体構成に対応する学習成果がまだありません。",physics_replay_not_passed:"出力した軌跡の物理再生検証が未完了です。",physics_report_not_passed:"物理再生検証の合格結果がありません。",profile_mismatch:"機体の腕構成と学習成果の構成が一致しません。",custom_motion_busy:"前の案内・再生・中断処理が進行中です。次の合図は予約されません。",learned_motion_busy:"前の案内・再生・中断処理が進行中です。次の合図は予約されません。"});
function validLearnedBinding(item){return item.backend==="learned_arm"&&typeof item.reference_id==="string"&&Object.hasOwn(referenceNames,item.reference_id)&&typeof item.training_run_id==="string"&&item.training_run_id.length>0&&item.training_run_id.length<=160&&["g1_29_arms14","g1_23_arms10"].includes(item.profile)&&typeof item.label_assignment_confirmed==="boolean"&&item.simulation_validated===true&&item.hardware_verified===false&&item.physical_motion_completed===false;}
function renderCustomMotion(s){
  const custom=s?.desk?.custom_motion,registry=custom?.registry,workflow=custom?.workflow;
  safeText("custom-motion-title",builtinMode(s)?"既存モーションの代用対応":"独自モーションの実機準備");
  safeText("custom-motion-kicker",builtinMode(s)?"BUILT-IN MOTION · SUBSTITUTE":"CUSTOM MOTION · READ ONLY");
  safeText("custom-motion-source-heading",builtinMode(s)?"受付動作の割り当て":"対応する記録・学習成果");
  safeText("custom-motion-note",builtinMode(s)?"今回は7指示をそれぞれ異なる機体の既存モーションで受け付けます。方向と意味は復唱で伝え、動作の応答を待ってから約2秒保持し、腕を戻します。全体の所要時間は動作により異なります。標準クレーン合図の再現ではありません。学習結果の詳細は下の欄で確認できます。":"収録内容・学習結果の詳細は下の欄で確認できます。元の収録値を直接再生したり、既存の腕上げ動作に置き換えたりはしません。学習・物理再生検証と実機での動作確認は別の段階です。");
  safeText("footer-summary",builtinMode(s)?"港湾の合図 · 声で方向を伝え、既存モーションで応答する。":"港湾の7合図 · 声で通知し、学習済みの腕動作で伝える。");
  if(builtinMode(s)){renderBuiltinMotion(s);return;}
  const intents=Object.keys(commandNames),rows=$("custom-motion-rows");rows.replaceChildren();
  const bindings=registry?.bindings;
  const learned=registry?.backend==="learned_arm";
  const valid=registry?.format==="custom_motion_registry/v1"&&registry.raw_capture_execution_allowed===false&&(learned?registry.builtin_fallback_used===false:registry.builtin_fallback_available===false)&&Array.isArray(bindings)&&bindings.length===intents.length&&new Set(bindings.map(item=>item?.intent)).size===intents.length&&bindings.every(item=>item&&intents.includes(item.intent)&&typeof item.available==="boolean"&&(item.reason===null||(typeof item.reason==="string"&&item.reason.length<=200))&&(!item.available||(learned?validLearnedBinding(item):(item.binding&&["capsule_id","training_run_id","robot_action_name"].every(key=>typeof item.binding[key]==="string"&&item.binding[key].length>0&&item.binding[key].length<=160)&&["registered","content_verified","label_confirmed","verified","simulation_validated","robot_registration_matches_trained_motion"].every(key=>item.binding[key]===true)))));
  let ready=0;
  for(const intent of intents){
    const item=valid?bindings.find(row=>row.intent===intent):null,binding=item?.available?(learned?item:item.binding):null;
    const row=document.createElement("tr"),label=document.createElement("th"),source=document.createElement("td"),robot=document.createElement("td"),status=document.createElement("td");
    label.setAttribute("scope","row");label.textContent=commandNames[intent]+(learned&&binding?.label_assignment_confirmed!==true?"（仮対応）":"");
    source.textContent=binding?`記録：${learned?referenceName(binding.reference_id):binding.capsule_id}`:item?.reason==="motion_unbound"?"未割当":"照合済みの対応情報なし";
    if(binding){const training=document.createElement("span");training.textContent=`学習：${binding.training_run_id}`;source.append(training);ready++;}
    robot.textContent=binding?learned?`${binding.profile==="g1_29_arms14"?"29DoF機・腕14関節":"23DoF機・腕10関節"} · 学習済み軌跡`:binding.robot_action_name:"実行条件は未確認";
    status.textContent=binding?learned?"物理再生検証済み・実機未確認":"登録内容を照合済み":item?.reason==="motion_unbound"?"実機動作の登録待ち":"確認待ち";
    if(item?.reason){const reason=document.createElement("span");reason.textContent=customReason(item.reason);status.append(reason);}
    row.append(label,source,robot,status);rows.append(row);
  }
  safeText("custom-motion-badge",valid?`${ready} / ${intents.length} ${learned?"学習成果を照合済み":"合図を照合済み"}`:s?"状態未取得":"アプリ未接続");
  safeText("custom-motion-message",valid?learned?`学習済み軌跡の物理再生検証を通った対応は${ready}件です。実機での再生結果は未確認です。左右の意味と提供データの対応、機体の腕構成、実行条件を現地で照合します。`:ready?"対応表の登録内容を表示しています。機体側の最新登録は実行時に確認します。学習やAPI応答だけでは実動作の完了は確認できません。":"実行可能な割当はまだありません。収録データの受領・学習の実施と、合図・学習成果・機体登録内容の照合は別の状態です。":s?"独自モーションの準備状況をまだ取得できません。登録済み・実行可能とは判断していません。":"アプリ未接続のため、現在の登録・再生状態は分かりません。");
  const context=workflow?.context;
  const flowValid=workflow?.format==="custom_motion_workflow/v1"&&Object.hasOwn(customPhaseNames,workflow.phase)&&workflow.physical_motion_completed===false&&workflow.robot_emergency_stop_executed===false&&workflow.raw_capture_executed===false&&workflow.builtin_fallback_used===false&&workflow.command_queue_length===0&&(context===null||(context&&intents.includes(context.intent)&&["camera","text","voice"].includes(context.source)&&context.session_id===s?.session_id));
  safeText("custom-motion-flow-status",flowValid?customPhaseLabel(workflow,s):"現在の受付・再生状態は未取得です。");
  let detail=flowValid&&context?`${{camera:"カメラ",text:"文字",voice:"音声"}[context.source]} → ${commandNames[context.intent]}`:"";
  if(flowValid&&context&&typeof context.echo_text==="string"&&context.echo_text.length<=1000)detail+=` · 案内：${context.echo_text}`;
  if(flowValid&&workflow.motion_dispatched===true)detail+=" · 独自モーション要求を送信済み（実動作の完了は未確認）";
  safeText("custom-motion-flow-detail",detail);
  safeText("custom-motion-flow-reason",flowValid?[customReason(workflow.reason),workflow.requires_operator_check===true?"実機の状態を現地で確認する必要があります。":""].filter(Boolean).join(" "):"");
  const control=flowValid&&workflow.backend==="learned_arm"?workflow.arm?.controller:null;
  const progressValid=control?.format==="learned_arm_controller/v1"&&Number.isInteger(control.frame)&&Number.isInteger(control.frame_count)&&control.frame_count>1&&control.frame>=0&&control.frame<control.frame_count&&Number.isFinite(control.progress)&&control.progress>=0&&control.progress<=1&&Math.abs(control.progress-control.frame/(control.frame_count-1))<.002;
  $("custom-motion-progress").hidden=!progressValid;
  if(progressValid){$("custom-motion-progress-bar").value=control.progress;safeText("custom-motion-progress-text",`${Math.round(control.progress*100)}% · 軌跡 ${control.frame+1} / ${control.frame_count} フレーム（処理位置。実機の到達率ではありません）`);}
  else safeText("custom-motion-progress-text","");
}
function renderBuiltinMotion(s){
  const registry=s.desk.custom_motion?.registry,flow=matchingCustomWorkflow(s),intents=Object.keys(builtinActions),bindings=registry?.bindings;
  const valid=registry?.format==="builtin_crane_registry/v1"&&registry.builtin_substitution===true&&registry.raw_capture_execution_allowed===false&&Array.isArray(bindings)&&bindings.length===7&&new Set(bindings.map(x=>x?.intent)).size===7&&bindings.every(x=>Object.hasOwn(builtinActions,x?.intent)&&typeof x.available==="boolean"&&(!x.available||(x.binding?.builtin_substitution===true&&x.binding.robot_action_id===builtinActions[x.intent][0]&&typeof x.binding.robot_action_name==="string"&&x.binding.robot_action_name.length<=160)));
  const rows=$("custom-motion-rows");rows.replaceChildren();let ready=0;
  for(const intent of intents){const item=valid?bindings.find(x=>x.intent===intent):null;const row=document.createElement("tr"),label=document.createElement("th"),source=document.createElement("td"),robot=document.createElement("td"),status=document.createElement("td");label.setAttribute("scope","row");label.textContent=commandNames[intent];source.textContent=builtinActions[intent][1];robot.textContent=item?.available?`既存API ${builtinActions[intent][0]} → 腕を戻す 99`:"実行条件は未取得";status.textContent=item?.available?"代用モーション・実機の動作は未確認":"確認待ち";if(item?.available)ready++;row.append(label,source,robot,status);rows.append(row);}
  safeText("custom-motion-badge",valid?`${ready} / 7 既存モーション代用`:"代用対応を取得中");
  safeText("custom-motion-message","7指示をそれぞれ異なる既存モーションで代用します。対応は下の表で確認できます。動作の応答後に約2秒保持し、99で腕を戻します。全体の所要時間は動作により異なります。標準クレーン合図の再現ではありません。独自の学習済み軌跡は、このモードでは再生しません。");
  safeText("custom-motion-flow-status",flow?customPhaseLabel(flow,s):"既存モーションの受付状態は未取得です。");
  const context=flow?.context;let detail=context?`${{camera:"カメラ",text:"文字",voice:"音声"}[context.source]||"入力"} → ${context.source==="camera"?staticPoseName(context.intent):commandNames[context.intent]||"指示"}`:"";
  if(context&&typeof context.echo_text==="string")detail+=` · 案内：${context.echo_text}`;
  if(flow?.motion_dispatched)detail+=" · 既存API要求済み（実動作は未確認）";
  safeText("custom-motion-flow-detail",detail);safeText("custom-motion-flow-reason",flow?[customReason(flow.reason),flow.requires_operator_check?"実機の状態を現地で確認してください。":""].filter(Boolean).join(" "):"");
  $("custom-motion-progress").hidden=true;safeText("custom-motion-progress-text","");
}
function renderTrainingControls(){ $("training-refresh").disabled=!connected||trainingLoading||document.hidden; }
function invalidateTrainingStatus(message=""){
  trainingEpoch++;
  if(trainingController)trainingController.abort();trainingController=null;
  if(trainingPollTimer!==null)clearTimeout(trainingPollTimer);trainingPollTimer=null;
  trainingLoading=false;trainingStatus=null;
  $("training-content").hidden=true;safeText("training-badge","未取得");$("training-badge").className="badge badge-neutral";
  safeText("training-updated","状況の再取得が必要です。");
  if(message)safeText("training-message",message);
  renderTrainingControls();
}
function validateTrainingStatus(value){
  const text=(x,max=2000)=>typeof x==="string"&&x.length<=max;
  const count=x=>x===null||(Number.isSafeInteger(x)&&x>=0);
  const duration=x=>x===null||(typeof x==="number"&&Number.isFinite(x)&&x>=0);
  if(!value||value.format!=="motion_training_status/v1"||!Object.hasOwn(trainingStateNames,value.status)||typeof value.training_performed!=="boolean"||value.robot_execution_allowed!==false||!text(value.objective)||!(value.algorithm===null||text(value.algorithm,200))||!(value.run_id===null||text(value.run_id,300)))throw new Error("学習状況の形式・識別情報が正しくありません。");
  if(!(value.updated_at_utc===null||(text(value.updated_at_utc,80)&&/Z$|[+-]\d\d:\d\d$/.test(value.updated_at_utc)&&Number.isFinite(Date.parse(value.updated_at_utc)))))throw new Error("学習状況の更新日時が正しくありません。");
  const sim=value.simulation,progress=value.progress,evaluation=value.evaluation;
  if(!sim||!(sim.engine===null||text(sim.engine,200))||!["fixed","floating","unknown"].includes(sim.base_mode)||!(sim.gravity_enabled===null||typeof sim.gravity_enabled==="boolean"))throw new Error("学習シミュレーションの条件が正しくありません。");
  if(!progress||!count(progress.completed_updates)||!count(progress.planned_updates)||!count(progress.environment_steps)||!duration(progress.elapsed_seconds))throw new Error("学習の実績・予定の数値が正しくありません。");
  if(!evaluation||!Object.hasOwn(trainingEvaluationNames,evaluation.status)||!text(evaluation.summary)||!Array.isArray(evaluation.metrics)||evaluation.metrics.length>50||evaluation.metrics.some(metric=>!metric||!text(metric.name,160)||!text(metric.unit,80)||!(metric.value===null||(typeof metric.value==="number"&&Number.isFinite(metric.value)))))throw new Error("学習評価の形式が正しくありません。");
  if(!Array.isArray(value.artifacts)||value.artifacts.length>100||value.artifacts.some(artifact=>!artifact||!text(artifact.name,300)||!text(artifact.kind,100)||!(artifact.path===undefined||artifact.path===null||text(artifact.path,1500)))||!Array.isArray(value.limitations)||value.limitations.length>30||value.limitations.some(item=>!text(item,2000)))throw new Error("学習の成果物・制約の情報が正しくありません。");
  return value;
}
function renderTrainingStatus(value){
  $("training-content").hidden=false;
  safeText("training-badge",value.status==="completed"&&!value.training_performed?"処理終了・学習更新なし":trainingStateNames[value.status]);
  $("training-badge").className="badge "+(value.status==="failed"?"badge-warning":"badge-neutral");
  const updated=value.updated_at_utc?new Date(value.updated_at_utc).toLocaleString("ja-JP",{timeZone:"Asia/Tokyo"})+" JST":"更新日時は未取得";
  safeText("training-updated",updated+(value.run_id?` · ${value.run_id}`:""));
  safeText("training-message",value.status==="running"?"実際の学習ログを3秒ごとに確認します。更新回数と評価結果を別々に表示しています。":value.status==="not_started"?"学習更新はまだ始まっていません。収録モーションの読み込みは、学習の実施とは別です。":"記録された学習処理と評価の状況です。この画面から学習や実機へ指示は送りません。");
  safeText("training-objective",value.objective||"学習目的は未設定です。");
  const base={fixed:"ベース固定",floating:"ベース固定なし（浮遊ベース）",unknown:"ベース条件は未確認"}[value.simulation.base_mode];
  const gravity=value.simulation.gravity_enabled===true?"重力あり":value.simulation.gravity_enabled===false?"重力なし":"重力条件は未確認";
  safeText("training-scope",[value.simulation.engine||"シミュレーター未設定",base,gravity,value.algorithm||"学習方法は未設定"].join(" · "));
  safeText("training-performed",value.training_performed?"学習更新を実施した記録があります。評価の達成状況は下の結果をご確認ください。":"学習更新はまだ未実施です。");
  const number=(x,empty="未取得")=>x===null?empty:x.toLocaleString("ja-JP",{maximumFractionDigits:3});
  safeText("training-updates-done",number(value.progress.completed_updates));safeText("training-updates-planned",number(value.progress.planned_updates,"未設定"));
  safeText("training-env-steps",number(value.progress.environment_steps));safeText("training-elapsed",value.progress.elapsed_seconds===null?"未取得":number(value.progress.elapsed_seconds)+" 秒");
  safeText("training-evaluation-title",trainingEvaluationNames[value.evaluation.status]);safeText("training-evaluation-summary",value.evaluation.summary||"評価の記録はまだありません。");
  $("training-metrics").replaceChildren();
  for(const metric of value.evaluation.metrics){const label=document.createElement("dt"),result=document.createElement("dd");label.textContent=metric.name;result.textContent=metric.value===null?"未取得":metric.value.toLocaleString("ja-JP",{maximumFractionDigits:6})+(metric.unit?" "+metric.unit:"");$("training-metrics").append(label,result);}
  $("training-artifacts").replaceChildren();
  for(const artifact of value.artifacts){const item=document.createElement("li"),name=document.createElement("strong");name.textContent=artifact.name+" · "+artifact.kind;item.append(name);if(artifact.path){const detail=document.createElement("span");detail.textContent=artifact.path;item.append(detail);}$("training-artifacts").append(item);}
  if(!value.artifacts.length){const item=document.createElement("li");item.textContent="成果物の記録はまだありません。";$("training-artifacts").append(item);}
  $("training-limitations").replaceChildren();
  for(const limitation of value.limitations){const item=document.createElement("li");item.textContent=limitation;$("training-limitations").append(item);}
  if(!value.limitations.length){const item=document.createElement("li");item.textContent="追加条件の記録はまだありません。";$("training-limitations").append(item);}
}
async function refreshTrainingStatus(){
  if(!connected||document.hidden||trainingLoading)return;
  if(trainingPollTimer!==null)clearTimeout(trainingPollTimer);trainingPollTimer=null;
  trainingLoading=true;renderTrainingControls();
  const epoch=trainingEpoch,controller=new AbortController();trainingController=controller;
  const timer=setTimeout(()=>controller.abort(),8000);
  try{
    const response=await fetch("/api/motion-training",{signal:controller.signal,cache:"no-store"});
    if(!response.ok)throw new Error("学習状況を取得できませんでした。");
    const value=await response.json();
    if(epoch!==trainingEpoch||!connected||document.hidden||controller.signal.aborted)return;
    trainingStatus=validateTrainingStatus(value);renderTrainingStatus(trainingStatus);
  }catch(error){
    if(epoch===trainingEpoch){trainingStatus=null;$("training-content").hidden=true;safeText("training-badge","未取得");safeText("training-message",`${controller.signal.aborted?"学習状況の取得がタイムアウトしました。":error.message} 「学習状況を更新」から再取得できます。`);}
  }finally{
    clearTimeout(timer);if(trainingController===controller)trainingController=null;
    if(epoch===trainingEpoch){trainingLoading=false;renderTrainingControls();if(trainingStatus?.status==="running"&&connected&&!document.hidden)trainingPollTimer=setTimeout(refreshTrainingStatus,3000);}
  }
}
$("training-refresh").addEventListener("click",refreshTrainingStatus);
$("motion-refresh").addEventListener("click",refreshMotionCatalog);
$("motion-select").addEventListener("change",()=>{invalidateMotionPreview("表示する記録を変更しました。「記録を読み込む」を押してください。");});
$("motion-load").addEventListener("click",loadMotionPreview);
$("motion-play").addEventListener("click",toggleMotionPreview);
$("motion-seek").addEventListener("input",()=>{pauseMotionPreview();const frame=Number($("motion-seek").value);if(motionClip&&Number.isInteger(frame)&&frame>=0&&frame<motionClip.frame_count){motionFrame=frame;drawMotionFrame();}});
document.addEventListener("visibilitychange",()=>{if(document.hidden){invalidateMotionPreview("画面が非表示になったため、収録モーションの読み込み・再生を止めました。");invalidateTrainingStatus("画面が非表示になったため、学習状況の取得を止めました。学習プロセスは操作していません。");}else{renderMotionControls();renderTrainingControls();}});

$("local-audio").addEventListener("change",async () => {
  stopAudio(false);
  if (!$("local-audio").checked) { safeText("audio-status","OFF · G1からの発話ではありません"); return; }
  try {
    const Context = window.AudioContext || window.webkitAudioContext;
    if (!Context) throw new Error("このブラウザーではPC音声を利用できません");
    audioContext ||= new Context(); await audioContext.resume();
    // Do not start a past cue merely because local playback was enabled.
    if (current?.desk?.audio_cue?.request_id) audioSeen.add(current.desk.audio_cue.request_id);
    safeText("audio-status","ON · 次の復唱からPCで再生します");
  } catch (error) { $("local-audio").checked = false; safeText("audio-status",error.message); }
});
for (const button of document.querySelectorAll("[data-signal]")) button.addEventListener("click",() => perform("demo",{label:button.dataset.signal}));
$("demo-neutral").addEventListener("click",() => perform("demo",{label:"UNKNOWN"}));
$("camera-start").addEventListener("click",() => { if ($("camera-scheme").value === "crane") enableCameraGuidance(); return perform("camera_start",{index:Number($("camera-index").value),variant:$("camera-model").value,mirror:$("mirror").checked,recognition_scheme:$("camera-scheme").value}); });
$("camera-guidance-repeat").addEventListener("click",() => { $("camera-guidance-enabled").checked = true; enableCameraGuidance(); });
$("camera-guidance-enabled").addEventListener("change",() => { if ($("camera-guidance-enabled").checked) enableCameraGuidance(); else { stopCameraGuidance(); if (current) syncCameraGuidance(current); } });
$("camera-stop").addEventListener("click",() => perform("camera_stop"));
$("camera-scheme").addEventListener("change",() => { discardVoiceCapture("合図の種類が変わったため、音声入力を破棄しました。"); renderControls(); });
$("command-text").addEventListener("input",renderControls);
$("command-send").addEventListener("click",sendTextCommand);
$("voice-toggle").addEventListener("click",toggleVoiceCapture);
$("sensor-mode").addEventListener("change",()=>{sensorModeUserSelected=true;renderControls();});
$("sensor-start").addEventListener("click",() => { prepareCommandAudio(); return perform("sensor_start",{mode:$("sensor-mode").value}); });
$("sensor-stop").addEventListener("click",() => perform("sensor_stop"));
for (const action of ["confirm","reject","cancel","stop","restart"]) $(action).addEventListener("click",() => perform(action));
$("quick-stop").addEventListener("click",() => perform("stop"));
$("persona").addEventListener("change",renderPersonaStatus);
for (const id of ["voice","speech-rate","task-voice","task-speech-rate"]) $(id).addEventListener("change",() => { if (current) renderVoiceOptions(current); renderPersonaStatus(); renderControls(); });
$("review-accept").addEventListener("click",() => perform("result_review",{accepted:true}));
$("review-reject").addEventListener("click",() => perform("result_review",{accepted:false}));
$("task-copy").addEventListener("click",copyTaskInstruction);
$("task-instruction").addEventListener("input",renderControls);
for (const id of ["task-call","task-done"]) $(id).addEventListener("change",() => { if (current) renderTask(current); renderControls(); });
$("task-propose-manual").addEventListener("click",() => perform("task_propose_manual"));
$("task-accept").addEventListener("click",() => perform("task_accept"));
$("task-reject").addEventListener("click",() => perform("task_reject"));
document.addEventListener("keydown",(event) => {
  if (event.repeat || event.ctrlKey || event.altKey || event.metaKey || document.activeElement?.isContentEditable || /^(INPUT|SELECT|TEXTAREA)$/.test(document.activeElement?.tagName || "")) return;
  if ((event.key === "y" || event.key === "Y") && !$("confirm").disabled) { event.preventDefault(); perform("confirm"); }
  else if ((event.key === "n" || event.key === "N") && !$("reject").disabled) { event.preventDefault(); perform("reject"); }
  else if (event.key === "Escape" && !$("cancel").disabled) { event.preventDefault(); perform("cancel"); }
});
window.addEventListener("pagehide",() => { invalidateMotionPreview("画面を閉じたため、収録モーションの再生を止めました。"); invalidateTrainingStatus("画面を閉じたため、学習状況の取得を止めました。"); discardVoiceCapture("画面を閉じたため、音声入力を破棄しました。"); stopAudio(); clearFrame(); clearSensorFrame(); try { commandAudioContext?.close()?.catch(() => {}); } catch (_) {} });
pollState(); pollFrame(); pollSensorFrame();

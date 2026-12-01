"use strict";
/* Actual UI code; fake DOM only. No browser, hardware or microphone is opened. */
const fs=require("node:fs"),path=require("node:path"),assert=require("node:assert/strict");
const shared=fs.readFileSync(path.join(__dirname,"test_frontend.cjs"),"utf8").split("const tests = [];")[0];
const {harness,state,flush}=new Function("require","__dirname",shared+"\nreturn {harness,state,flush};")(require,__dirname);
const tests=[],test=(name,run)=>tests.push({name,run});
const labels={"2611280003_1":"MOVE_LEFT","2611280004_2":"MOVE_RIGHT","2611280005_3":"HOIST_UP","2611280006_4":"HOIST_DOWN","derived_stop_from_2611280005_3_f486":"STOP","2611280008_6":"EMERGENCY_STOP","2611280009_7":"WORK_COMPLETE"};
function camera(intent="UNKNOWN",profile="camera_static_poses_v1"){
  const s=state(10);s.confirmation_mode="handsign";s.desk.motion_backend="learned_arm";s.desk.input_source="camera";
  s.desk.camera={running:true,variant:"full",recognition_scheme:"crane",recognition_profile:profile,at:9.95,people:1,reference_labels:{...labels},reference_labels_confirmed:false,
    crane_result:{intent:"UNKNOWN",candidate:intent,reference_id:Object.keys(labels).find(k=>labels[k]===intent),confidence:.98,armed:false,arming_reason:"neutral_required_after_event"}};
  return s;
}
function rows(h){return h.element("crane-reference-list").children.map(c=>c.textContent);}
test("static pose profile shows six exact directional and finishing instructions",async()=>{
  const h=await harness(camera());assert.deepEqual(rows(h),[
    "左への水平移動：右手を腰に添え、左腕を左へ向ける",
    "右への水平移動：左手を腰に添え、右腕を右へ向ける",
    "巻き上げ：左手を腰に添え、右腕を上へ向ける",
    "巻き下げ：両腕を斜め下へ開き、ハの字にする",
    "停止：両腕を上げ、両手は離す",
    "作業完了：両腕で頭上に丸を作る"]);
  assert.equal(h.element("crane-reference-summary").textContent,"ポーズの出し方");
  assert.match(h.element("camera-scheme-help").textContent,/繰り返し動かす必要はありません/);
  assert.match(h.element("crane-reference-note").textContent,/「停止」と復唱.*急停止用モーション/);
  assert(!h.calls.some(c=>c.options?.method==="POST"));
});
test("static emergency intent displays ordinary stop and complete explains overhead circle",async()=>{
  const s=camera("EMERGENCY_STOP"),h=await harness(s);assert.equal(h.element("recognized-signal").textContent,"停止のポーズ（候補）");
  assert(!h.element("recognized-signal").textContent.includes("非常"));assert.match(rows(h).at(-1),/頭上に丸/);
  s.desk.camera.crane_result.candidate="WORK_COMPLETE";h.update(s);assert.equal(h.element("recognized-signal").textContent,"作業完了のポーズ（候補）");
});
test("stale static observation does not display a current pose",async()=>{
  const s=camera("EMERGENCY_STOP"),h=await harness(s);s.now=11;h.update(s);
  assert.equal(h.element("recognized-signal").textContent,"最新の骨格を待っています");
  assert.equal(h.element("confidence-bar").style.width,"0%");
});
test("archived provided profile retains its seven movement guides and provisional labels",async()=>{
  const s=camera("HOIST_UP","provided_recordings_v1"),h=await harness(s);const guide=rows(h);
  assert.equal(guide.length,7);assert.match(guide[0],/提供1.*左への水平移動.*仮対応.*片腕を内側の範囲で左右に往復/);
  assert.match(guide[1],/提供2.*右への水平移動.*仮対応.*片腕を外側の範囲で左右に往復/);
  assert.match(guide[2],/提供3.*上げた片腕を上下に反復/);assert.match(guide[5],/提供6.*両腕を上げ下げして反復/);
  assert.match(h.element("recognized-signal").textContent,/提供3.*巻き上げ.*仮対応/);
  assert.equal(h.element("crane-reference-summary").textContent,"収録モーションの読み取り方");
  s.desk.camera.reference_labels["2611280003_1"]="MOVE_RIGHT";s.desk.camera.reference_labels["2611280004_2"]="MOVE_LEFT";h.update(s);
  assert.match(rows(h)[0],/提供1.*右への水平移動/);
});
test("G1 sensor and perimeter panels remain available during render warning and disconnect",async()=>{
  const s=camera(),h=await harness(s);
  const visible=()=>{assert.equal(h.element("sensor-panel").hidden,false);assert.equal(h.element("perimeter-summary").hidden,false);};visible();
  s.desk.sensors={running:true,mode:"mock",camera:{},lidar:{},warning:{level:"danger",message:"fixture"}};h.update(s);visible();
  s.desk.mode="live";s.desk.sensors.mode="live";h.update(s);visible();h.context.markDisconnected("fixture");visible();
  assert(!h.calls.some(c=>c.options?.method==="POST"));
});
test("learned mock handsign defaults to Full before the camera is started",async()=>{
  const s=camera();s.desk.camera.running=false;s.desk.input_source="idle";const h=await harness(s);
  assert.equal(h.element("camera-model").value,"full");assert.match(h.element("preview-title").textContent,/ポーズ/);assert.equal(rows(h).length,6);
});
test("initial running camera model and later user selection are preserved",async()=>{
  for(const variant of ["lite","full"]){const s=camera();s.desk.camera.variant=variant;const h=await harness(s);assert.equal(h.element("camera-model").value,variant);}
  const s=camera();s.desk.camera.running=false;s.desk.input_source="idle";const h=await harness(s);
  h.element("camera-model").value="lite";s.now++;h.update(s);assert.equal(h.element("camera-model").value,"lite");
});
(async()=>{const checks=[];for(const t of tests){try{await t.run();await flush();checks.push({name:t.name,passed:true});}catch(error){checks.push({name:t.name,passed:false,error:error.stack});}}
  const result={scope:"Actual static-pose UI in fake DOM; no device/browser/robot use",passed:checks.every(c=>c.passed),checks_passed:checks.filter(c=>c.passed).length,checks_total:checks.length,checks};
  const folder=path.resolve(__dirname,"../runs/static_pose_validation");fs.mkdirSync(folder,{recursive:true});fs.writeFileSync(path.join(folder,"frontend_static.json"),JSON.stringify(result,null,2)+"\n");console.log(JSON.stringify(result,null,2));if(!result.passed)process.exitCode=1;
})();

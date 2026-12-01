"use strict";
const fs=require("node:fs"),path=require("node:path"),assert=require("node:assert/strict");
const shared=fs.readFileSync(path.join(__dirname,"test_frontend.cjs"),"utf8").split("const tests = [];")[0];
const {harness,state,flush}=new Function("require","__dirname",shared+"\nreturn {harness,state,flush};")(require,__dirname);
const tests=[],test=(name,run)=>tests.push({name,run});
const actions={MOVE_LEFT:24,MOVE_RIGHT:23,HOIST_UP:26,HOIST_DOWN:17,STOP:15,EMERGENCY_STOP:22,WORK_COMPLETE:18};
function fixture(){const s=state(10);s.confirmation_mode="handsign";s.desk.motion_backend="builtin";s.desk.custom_motion={registry:{format:"builtin_crane_registry/v1",builtin_substitution:true,raw_capture_execution_allowed:false,builtin_fallback_available:true,bindings:Object.entries(actions).map(([intent,id])=>({intent,available:true,reason:null,binding:{intent,robot_action_id:id,robot_action_name:"fixture",builtin_substitution:true}}))},workflow:{format:"builtin_crane_workflow/v1",builtin_substitution:true,phase:"idle",context:null,physical_motion_completed:false,robot_emergency_stop_executed:false,raw_capture_executed:false,command_queue_length:0}};return s;}
test("builtin mode maps all seven instructions distinctly and preserves Full crane input",async()=>{const h=await harness(fixture());assert.match(h.element("mode-badge").textContent,/PC内模擬.*既存モーション代用/);assert.equal(h.element("camera-model").value,"full");assert.equal(h.element("camera-legacy-option").disabled,true);assert.equal(h.element("decision-buttons").hidden,true);assert.equal(h.element("custom-motion-badge").textContent,"7 / 7 既存モーション代用");const rows=h.element("custom-motion-rows").children;assert.equal(rows.length,7);assert.equal(new Set(Object.values(actions)).size,7);Object.values(actions).forEach((id,i)=>assert.equal(rows[i].children[2].textContent,`既存API ${id} → 腕を戻す 99`));assert.deepEqual(rows.map(r=>r.children[1].textContent),["ウルトラマンポーズ","右腕上げ","頭上で手振り","両手を合わせる","両腕上げ","拒否の合図","ハイタッチの姿勢"]);assert.match(h.element("custom-motion-note").textContent,/応答を待ってから約2秒保持.*所要時間.*標準クレーン合図の再現ではありません/);assert.match(h.element("custom-motion-message").textContent,/このモードでは再生しません/);assert(!h.element("intro-flow").textContent.includes("学習済み"));assert.equal(h.element("sensor-panel").hidden,false);assert(!h.calls.some(c=>c.options?.method==="POST"));});
test("builtin phases follow audio action and return without learned progress claims",async()=>{
  const s=fixture(),h=await harness(s);
  s.desk.custom_motion.workflow.context={intent:"HOIST_UP",source:"text",request_id:"x",session_id:s.session_id,echo_text:"巻き上げの合図"};
  s.desk.command={command_id:"x",intent:"HOIST_UP",state:"custom_motion_preparing"};
  const timing={gesture_pending:"動作の応答を待っています",motion_wait:"動作の応答後、約2秒保持しています",release_pending:"腕を戻しています（応答待ち）"};
  for(const phase of ["play_audio_pending","echo_settling","gesture_pending","motion_wait","release_pending","finished_unverified"]){
    s.desk.custom_motion.workflow.phase=phase;h.update(s);
    const text=h.element("custom-motion-flow-status").textContent;
    assert(!text.includes("未取得"),phase);assert(!text.includes("学習"),phase);
    if(timing[phase])assert.equal(text,timing[phase]);
    assert.equal(h.element("custom-motion-progress").hidden,true);
  }
  assert.match(h.element("custom-motion-flow-status").textContent,/模擬テスト終了.*実動作は未確認/);
  assert.match(h.element("command-warning").textContent,/代用.*方向と意味は音声/);
});
test("builtin workflow requires explicit mode and retains fail-closed evidence flags",async()=>{for(const key of ["physical_motion_completed","robot_emergency_stop_executed","raw_capture_executed"]){const s=fixture(),h=await harness(s);s.desk.custom_motion.workflow[key]=true;h.update(s);assert.match(h.element("custom-motion-flow-status").textContent,/未取得/);}const s=fixture(),h=await harness(s);s.desk.motion_backend="learned_arm";h.update(s);assert.match(h.element("custom-motion-flow-status").textContent,/未取得/);assert.equal(h.element("custom-motion-badge").textContent,"状態未取得");});
test("incorrect built-in action mapping is never presented as ready",async()=>{const s=fixture(),h=await harness(s);s.desk.custom_motion.registry.bindings[0].binding.robot_action_id=26;h.update(s);assert.equal(h.element("custom-motion-badge").textContent,"代用対応を取得中");});
(async()=>{const checks=[];for(const t of tests){try{await t.run();await flush();checks.push({name:t.name,passed:true});}catch(error){checks.push({name:t.name,passed:false,error:error.stack});}}const result={scope:"Actual builtin substitution frontend in fake DOM; no hardware",passed:checks.every(c=>c.passed),checks_passed:checks.filter(c=>c.passed).length,checks_total:checks.length,checks};console.log(JSON.stringify(result,null,2));if(!result.passed)process.exitCode=1;})();

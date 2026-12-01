"use strict";
/* Actual app.js, fake DOM/Web Audio/fetch. No camera, microphone, browser,
 * network, speaker or robot is opened by these checks. */
const fs=require("node:fs"),path=require("node:path"),assert=require("node:assert/strict");
const shared=fs.readFileSync(path.join(__dirname,"test_frontend.cjs"),"utf8").split("const tests = [];")[0];
const {harness,state,flush,response,deferred}=new Function("require","__dirname",shared+"\nreturn {harness,state,flush,response,deferred};")(require,__dirname);
const tests=[],test=(name,run)=>tests.push({name,run});
const copy=value=>JSON.parse(JSON.stringify(value));
function camera(now=10,mode="wait"){
  const s=state(now);s.desk.input_source="camera";s.desk.motion_backend="learned_arm";
  s.desk.camera={running:true,state:"running",recognition_scheme:"crane",people:1,at:now-.01,crane_result:{recognizer_run_id:"camera-one",event_sequence:0,armed:mode==="ready",arming_reason:mode==="ready"?"ready":mode==="next"?"neutral_required_after_event":mode==="lost"?"neutral_required_after_tracking_loss":"initial_neutral_required"}};
  s.desk.custom_motion={deferred_application_stop:false,workflow:{format:"custom_motion_workflow/v1",backend:"learned_arm",phase:"idle",owns_bridge:false,speaker_busy:false,stop_requested:false,requires_operator_check:false,physical_motion_completed:false,robot_emergency_stop_executed:false,raw_capture_executed:false,builtin_fallback_used:false,command_queue_length:0}};
  return s;
}
function at(s,time){const v=copy(s);v.now=time;v.desk.camera.at=time-.01;return v;}
function guideSounds(h){return h.sounds.filter(x=>x.started&&x.buffer?.clip?.startsWith("/camera-guidance/"));}
function clipCount(h,name){return guideSounds(h).filter(x=>x.buffer.clip===`/camera-guidance/${name}.wav`).length;}
function setupFetch(h,fallback){
  h.setDecode(async bytes=>({duration:.2,clip:bytes.clip}));
  h.setFetch(async(url,options)=>{
    if(fallback){const r=await fallback(url,options);if(r!==undefined)return r;}
    if(url.startsWith("/camera-guidance/")||url.startsWith("/command-audio/"))return {...response({}),arrayBuffer:async()=>({clip:url})};
    throw new Error(`Unexpected offline URL: ${url}`);
  });
}
async function enabled(s){const h=await harness(s);setupFetch(h);await h.element("camera-guidance-repeat").trigger("click");await flush();return h;}
function endSounds(h){for(const sound of h.sounds)if(sound.started&&!sound.stopped)sound.onended?.();}

test("camera start automatically unlocks PC wait guidance without a second button",async()=>{
  const idle=state(9),h=await harness(idle),s=camera();s.desk.camera.state="starting";s.desk.camera.at=null;
  setupFetch(h,(url,options)=>url==="/api/action"?response(s):undefined);
  await h.element("camera-start").trigger("click");await flush();
  assert.equal(clipCount(h,"camera_wait_neutral"),1);
  const posts=h.calls.filter(c=>c.options?.method==="POST");assert.equal(posts.length,1);assert.equal(JSON.parse(posts[0].options.body).action,"camera_start");
});
test("wait and ready are each spoken once despite repeated polling",async()=>{
  const s=camera(),h=await enabled(s);assert.equal(clipCount(h,"camera_wait_neutral"),1);
  for(const n of [10.2,10.4,10.6])h.update(at(s,n));await flush();assert.equal(clipCount(h,"camera_wait_neutral"),1);
  const ready=camera(11,"ready");h.update(ready);await flush();h.update(at(ready,12));await flush();
  assert.equal(clipCount(h,"camera_ready"),1);assert.equal(guideSounds(h)[0].stopped,true);
  assert.match(h.element("camera-arming-status").textContent,/準備ができました/);
});
test("next-sign neutral prompt waits briefly, then readiness follows the new neutral",async()=>{
  const h=await enabled(camera(10,"ready"));endSounds(h);const next=camera(11,"next");next.desk.camera.crane_result.event_sequence=1;
  h.update(next);await flush();assert.equal(clipCount(h,"camera_next_neutral"),0);
  h.update(at(next,12));await flush();assert.equal(clipCount(h,"camera_next_neutral"),1);
  h.update(at(next,13));await flush();assert.equal(clipCount(h,"camera_next_neutral"),1);
  const ready=at(next,14);ready.desk.camera.crane_result.armed=true;h.update(ready);await flush();h.update(at(ready,15));await flush();
  assert.equal(clipCount(h,"camera_ready"),2);
});
test("armed recognition cannot announce ready during any active workflow or announcement",async()=>{
  for(const phase of ["prepare_pending","play_audio_pending","echo_settling","start_pending","motion_wait","releasing","custom_stop_pending","unknown"]){
    const s=camera(10,"ready");s.desk.custom_motion.workflow.phase=phase;const h=await enabled(s);h.update(at(s,12));await flush();
    assert.equal(clipCount(h,"camera_ready"),0,phase);assert(!h.element("camera-arming-status").textContent.includes("準備ができました"),phase);
  }
  for(const kind of ["owns_bridge","speaker_busy","announcement","deferred","legacy"]){
    const s=camera(10,"ready");if(kind==="announcement")s.desk.announcements={busy:true};else if(kind==="deferred")s.desk.custom_motion.deferred_application_stop=true;else if(kind==="legacy")s.phase="echo_settling";else s.desk.custom_motion.workflow[kind]=true;
    const h=await enabled(s);h.update(at(s,12));await flush();assert.equal(clipCount(h,"camera_ready"),0,kind);
  }
});
test("already rearmed camera announces readiness after workflow completion",async()=>{
  const s=camera(10,"ready");s.desk.custom_motion.workflow.phase="motion_wait";s.desk.custom_motion.workflow.owns_bridge=true;
  const h=await enabled(s);assert.equal(guideSounds(h).length,0);
  const done=at(s,11);done.desk.custom_motion.workflow.phase="finished_unverified";done.desk.custom_motion.workflow.owns_bridge=false;
  h.update(done);await flush();h.update(at(done,12));await flush();assert.equal(clipCount(h,"camera_ready"),1);
});
test("brief tracking gaps do not repeat the ready announcement",async()=>{
  const h=await enabled(camera(10,"ready"));endSounds(h);
  for(const t of [10.2,10.6,11.0]){const lost=camera(t,"lost");h.update(lost);await flush();h.update(camera(t+.1,"ready"));await flush();}
  assert.equal(clipCount(h,"camera_tracking_lost"),0);assert.equal(clipCount(h,"camera_ready"),1);
});
test("persistent lost tracking speaks once and recovered neutral can announce ready",async()=>{
  const lost=camera(10,"lost"),h=await enabled(lost);assert.equal(clipCount(h,"camera_tracking_lost"),0);
  h.update(at(lost,11.3));await flush();assert.equal(clipCount(h,"camera_tracking_lost"),1);
  h.update(at(lost,12.3));await flush();assert.equal(clipCount(h,"camera_tracking_lost"),1);
  h.update(camera(13,"ready"));await flush();h.update(camera(14,"ready"));await flush();assert.equal(clipCount(h,"camera_ready"),1);
});
test("camera stop or disconnect while WAV is fetching cannot play a stale ready cue",async()=>{
  for(const action of ["stop","disconnect"]){const h=await harness(camera(10,"ready")),wait=deferred();
    setupFetch(h,url=>url.startsWith("/camera-guidance/")?wait.promise:undefined);
    await h.element("camera-guidance-repeat").trigger("click");await flush();
    if(action==="stop"){const s=camera(11);s.desk.camera.running=false;s.desk.input_source="idle";h.update(s);}else h.context.markDisconnected("offline test");
    wait.resolve({...response({}),arrayBuffer:async()=>({clip:"/camera-guidance/camera_ready.wav"})});await flush();assert.equal(guideSounds(h).length,0,action);
  }
});
test("session replacement cancels old deferred cue even with the same ready state",async()=>{
  const h=await harness(camera(10,"ready")),wait=deferred();let requests=0;
  setupFetch(h,url=>url.startsWith("/camera-guidance/")&&++requests===1?wait.promise:undefined);
  await h.element("camera-guidance-repeat").trigger("click");await flush();
  const s=camera(11,"ready");s.session_id="session-two";s.desk.camera.running=false;s.desk.input_source="idle";h.update(s);
  wait.resolve({...response({}),arrayBuffer:async()=>({clip:"/camera-guidance/camera_ready.wav"})});await flush();assert.equal(guideSounds(h).length,0);
});
test("live camera readiness only fetches PC WAV and never emits a command POST",async()=>{
  const s=camera(10,"ready");s.desk.mode="live";const h=await enabled(s);h.update(at(s,11));await flush();
  assert.equal(clipCount(h,"camera_ready"),1);assert.equal(h.calls.filter(c=>c.options?.method==="POST").length,0);
  assert(!h.calls.some(c=>c.url.startsWith("/command-audio/")));assert.match(h.element("camera-guidance-status").textContent,/PC.*G1には送信しません/);
});
test("stopped, failed, future/stale frames and multiple people never announce ready",async()=>{
  for(const variant of ["stopped","restart","operator","failed","stopped_unverified","stop_requested","flow_operator","future","stale","multiple","zero"]){
    const s=camera(10,"ready");if(variant==="stopped")s.stopped=true;else if(variant==="restart")s.restart_required=true;else if(variant==="operator")s.requires_operator_check=true;else if(["failed","stopped_unverified"].includes(variant))s.desk.custom_motion.workflow.phase=variant;else if(variant==="stop_requested")s.desk.custom_motion.workflow.stop_requested=true;else if(variant==="flow_operator")s.desk.custom_motion.workflow.requires_operator_check=true;else if(variant==="future")s.desk.camera.at=10.1;else if(variant==="stale")s.desk.camera.at=9;else s.desk.camera.people=variant==="multiple"?2:0;
    const h=await enabled(s);await flush();assert.equal(clipCount(h,"camera_ready"),0,variant);assert(!h.element("camera-arming-status").textContent.includes("準備ができました"),variant);
  }
});
test("turning guidance off cancels current audio and suppresses later readiness",async()=>{
  const h=await enabled(camera());h.element("camera-guidance-enabled").checked=false;await h.element("camera-guidance-enabled").trigger("change");
  assert.equal(guideSounds(h)[0].stopped,true);h.update(camera(11,"ready"));await flush();assert.equal(clipCount(h,"camera_ready"),0);
});
test("microphone capture takes priority and guidance resumes only after recording ends",async()=>{
  const s=camera(10,"wait");s.desk.voice_input={available:true};const h=await enabled(s);endSounds(h);
  h.enableMicrophone(async()=>({getTracks:()=>[{stop(){},addEventListener(){}}]}));await h.context.startVoiceCapture();await flush();
  s.desk.camera.crane_result.armed=true;h.update(at(s,11));await flush();assert.equal(clipCount(h,"camera_ready"),0);assert.equal(h.microphoneCalls.length,1);
  h.context.discardVoiceCapture("offline end");h.update(at(s,12));await flush();assert.equal(clipCount(h,"camera_ready"),1);
});
test("command audio has priority while fetching, playing, and until its end",async()=>{
  const h=await enabled(camera(10,"wait"));endSounds(h);const commandWait=deferred();
  setupFetch(h,url=>url.startsWith("/command-audio/")?commandWait.promise:undefined);
  const s=camera(11,"ready");s.desk.command={command_id:"command-priority",intent:"HOIST_UP",state:"accepted",audio:{source:"pc",available:true,clip:"crane_standard_hoist_up_haruka_normal"}};
  h.update(s);await flush();h.update(at(s,12));await flush();assert.equal(clipCount(h,"camera_ready"),0,"ready should not overlap pending command WAV");
  commandWait.resolve({...response({}),arrayBuffer:async()=>({clip:"/command-audio/crane_standard_hoist_up_haruka_normal.wav"})});await flush();
  h.update(at(s,13));await flush();assert.equal(clipCount(h,"camera_ready"),0,"ready should not overlap command playback");
  h.sounds.filter(x=>x.buffer?.clip?.startsWith("/command-audio/")).forEach(x=>x.onended?.());h.update(at(s,14));await flush();
  assert.equal(clipCount(h,"camera_ready"),1);
});
test("camera restart receives a fresh initial wait even in the same session",async()=>{
  const s=camera(),h=await enabled(s);const off=at(s,11);off.desk.camera.running=false;off.desk.input_source="idle";h.update(off);await flush();
  const next=camera(12);next.desk.camera.crane_result.recognizer_run_id="camera-two";h.update(next);await flush();assert.equal(clipCount(h,"camera_wait_neutral"),2);
});
test("static first and distinct poses do not require neutral guidance",async()=>{
  const s=camera(10);s.desk.camera.recognition_profile="camera_static_poses_v1";
  Object.assign(s.desk.camera.crane_result,{status:"collecting",needs_neutral:false,armed:false});
  const h=await enabled(s);assert.equal(clipCount(h,"camera_ready"),1);assert.equal(clipCount(h,"camera_wait_neutral"),0);
  assert.match(h.element("camera-arming-status").textContent,/合図のポーズをどうぞ.*同じ合図/);
  const same=at(s,11);Object.assign(same.desk.camera.crane_result,{status:"candidate_unverified",needs_neutral:true,event_sequence:1});
  h.update(same);h.update(at(same,12));await flush();assert.equal(clipCount(h,"camera_next_neutral"),0);
  assert.match(h.element("camera-arming-status").textContent,/違うポーズはそのまま/);
  const changed=at(same,13);changed.desk.camera.crane_result.needs_neutral=false;h.update(changed);await flush();
  assert.equal(clipCount(h,"camera_ready"),2);
});
test("static invalid observation never announces readiness or obsolete arms-down guidance",async()=>{
  const s=camera(10);s.desk.camera.recognition_profile="camera_static_poses_v1";
  Object.assign(s.desk.camera.crane_result,{status:"dropped",dropped:true,needs_neutral:false,armed:false});
  const h=await enabled(s);h.update(at(s,12));await flush();assert.equal(guideSounds(h).length,0);
  assert.match(h.element("camera-arming-status").textContent,/腕と腰がカメラに映る/);
  assert(!h.element("camera-arming-status").textContent.includes("両腕を下げ"));
});
(async()=>{const checks=[];for(const t of tests){try{await t.run();await flush();checks.push({name:t.name,passed:true});}catch(error){checks.push({name:t.name,passed:false,error:error.stack});}}
  const result={scope:"Offline actual app frontend with fake DOM/audio; no devices, network or robot",passed:checks.every(x=>x.passed),checks_passed:checks.filter(x=>x.passed).length,checks_total:checks.length,checks};
  const folder=path.resolve(__dirname,"../runs/camera_guidance_validation");fs.mkdirSync(folder,{recursive:true});fs.writeFileSync(path.join(folder,"frontend.json"),JSON.stringify(result,null,2)+"\n");console.log(JSON.stringify(result,null,2));if(!result.passed)process.exitCode=1;
})();

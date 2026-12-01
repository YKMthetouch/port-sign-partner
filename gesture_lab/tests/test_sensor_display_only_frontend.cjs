"use strict";
/* Actual frontend, fake DOM only; no camera, microphone, speaker or network. */
const fs=require("node:fs"),path=require("node:path"),assert=require("node:assert/strict");
const shared=fs.readFileSync(path.join(__dirname,"test_frontend.cjs"),"utf8").split("const tests = [];")[0];
const {harness,state}=new Function("require","__dirname",shared+"\nreturn {harness,state};")(require,__dirname);
function fixture(enabled,audio=null){
  const s=state(10);s.desk.surroundings_audio_enabled=enabled;
  s.desk.sensors={mode:"live",source:"live_ssh",running:true,
    camera:{state:"live",stale:false,captured_at:9.9,age_seconds:.1,people_count:2},
    lidar:{state:"live",stale:false,received_at:9.9,age_seconds:.1,points:[[1,2,.3]]},
    warning:{event_id:"warning-one",level:"notice",message:"人物候補。距離は未確認です。",audio}};
  return s;
}
(async()=>{
  const results=[];
  for(const [name,enabled,audio,expected] of [
    ["display only does not call audio helper or interrupt current cue",false,null,0],
    ["display-only flag rejects stale playable metadata",false,{source:"pc",available:true,clip:"crane_standard_notice_person_haruka_normal"},0],
    ["missing audio never interrupts current cue",true,null,0],
    ["explicit enabled audio still plays once",true,{source:"pc",available:true,clip:"crane_standard_notice_person_haruka_normal"},1]
  ]){
    const h=await harness(state(10)),s=fixture(enabled,audio);let calls=0;
    h.context.playCommandAudio=async()=>{calls++;};
    h.context.renderSensors(s);h.context.renderSensors(s);
    assert.equal(calls,expected,name);
    assert.match(h.element("sensor-warning").textContent,/人物候補/);
    if(!enabled)assert.match(h.element("sensor-warning-audio").textContent,/音声注意はOFF/);
    results.push({name,passed:true});
  }
  console.log(JSON.stringify({passed:true,checks:results},null,2));
})().catch(error=>{console.error(error);process.exitCode=1;});

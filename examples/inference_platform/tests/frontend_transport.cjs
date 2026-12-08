"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const {createCameraPoller, cameraPreviewState, retainPreviewFailure} = require("../inference_platform/static/devices.js");
const {createHeartbeatLoop, stopForBackground, parkingArmRoles, actionChunkMatches,
  loadedConfigurationMismatch, executionBlockReason} = require("../inference_platform/static/inference.js");
const {loadedSettingsPatch} = require("../inference_platform/static/platform.js");

const loadedFixture = () => ({version:1, model_state:"ready", model:"xiaomi", checkpoint:"/model",
  config:{robot:"nero",arms:"single",space:"joint"}, async:{enabled:false},
  action_chunk:{trained_prediction_steps:30,trained_execution_steps:5,prediction_steps:30,execution_steps:5}});
const loadedConfig = () => ({model:"xiaomi",path:"/model",robot:"nero",arms:"single",space:"joint",
  asyncEnabled:false,rtcEnabled:false,predictionSteps:0,executionSteps:5,task:"pick"});

test("disabled execution explains a synchronous/async mismatch precisely", () => {
  const state = loadedFixture(), config = {...loadedConfig(),asyncEnabled:true};
  assert.match(loadedConfigurationMismatch(state,config), /已加载同步模式.*页面选择异步预取/);
  assert.match(executionBlockReason(state,config), /使用已加载配置/);
  assert.equal(executionBlockReason(state,loadedConfig()), "");
});

test("disabled execution distinguishes changed horizons and an empty task", () => {
  const state = loadedFixture();
  assert.match(executionBlockReason(state,{...loadedConfig(),executionSteps:10}), /预测 30 步、执行 5 步/);
  assert.match(executionBlockReason(state,{...loadedConfig(),task:"  "}), /填写任务指令/);
  assert.match(loadedConfigurationMismatch(state,{...loadedConfig(),path:"/other"}), /checkpoint/);
  assert.match(loadedConfigurationMismatch(state,{...loadedConfig(),space:"eef"}), /动作空间/);
});

test("readiness explanations retain hardware and active-job gates", () => {
  const state=loadedFixture(), config=loadedConfig();
  assert.match(executionBlockReason(state,config,{confirmed:false}), /确认本次设备用途/);
  assert.match(executionBlockReason({...state,job:{active:true}},config), /任务正在运行/);
  assert.match(executionBlockReason(state,config,{devicesOnline:false}), /设备状态连接中断/);
});

test("loaded setting alignment resolves async mismatch without changing the task", () => {
  const state=loadedFixture(), config={...loadedConfig(),asyncEnabled:true,task:"keep my task"};
  const before=JSON.stringify(config);
  const patch=loadedSettingsPatch(config,state);
  assert.equal(patch.asyncEnabled,false);
  assert.equal(patch.task,undefined);
  assert.equal(JSON.stringify(config),before);
  assert.equal(actionChunkMatches(state,{...config,...patch}),true);
});

test("loaded setting alignment preserves default-zero values that already match", () => {
  const config={...loadedConfig(),executionSteps:0};
  const patch=loadedSettingsPatch(config,loadedFixture()) || {};
  assert.equal(patch.predictionSteps,undefined);
  assert.equal(patch.executionSteps,undefined);
  assert.equal(patch.task,undefined);
});

test("G0.5 loaded async settings can be adopted without crossing checkpoints or models", () => {
  const state={...loadedFixture(),model:"g05",async:{enabled:true,mode:"replan"},
    action_chunk:{trained_prediction_steps:32,trained_execution_steps:5,prediction_steps:32,execution_steps:5}};
  const config={...loadedConfig(),model:"g05",record:true};
  const patch=loadedSettingsPatch(config,state);
  assert.equal(patch.asyncEnabled,true);
  assert.equal(patch.record,false);
  assert.equal(patch.predictionSteps,undefined);
  assert.equal(executionBlockReason(state,{...config,...patch}), "");
  assert.equal(loadedSettingsPatch({...config,model:"xiaomi"},state),null);
  assert.equal(loadedSettingsPatch({...config,path:"/another/g05"},state),null);
});

test("loaded settings never adopt another checkpoint or hardware configuration", () => {
  assert.equal(loadedSettingsPatch({...loadedConfig(),path:"/other"},loadedFixture()),null);
  assert.equal(loadedSettingsPatch({...loadedConfig(),robot:"piper"},loadedFixture()),null);
  assert.equal(loadedSettingsPatch({...loadedConfig(),model:"pi05"},loadedFixture()),null);
  assert.equal(loadedSettingsPatch(loadedConfig(),{...loadedFixture(),model_state:"loading"}),null);
});

test("changed horizons cannot execute until loaded; RTC uses the original contract", () => {
  const state = {action_chunk:{trained_prediction_steps:50, trained_execution_steps:50, prediction_steps:32, execution_steps:16}};
  assert.equal(actionChunkMatches(state, {model:"pi05", predictionSteps:32, executionSteps:16}), true);
  assert.equal(actionChunkMatches(state, {model:"pi05", predictionSteps:50, executionSteps:16}), false);
  assert.equal(actionChunkMatches(state, {model:"pi05", predictionSteps:32, executionSteps:16, rtcEnabled:true}), false);
  const original = {action_chunk:{...state.action_chunk, prediction_steps:50, execution_steps:50}};
  assert.equal(actionChunkMatches(original, {model:"pi05", predictionSteps:0, executionSteps:0}), true);
  assert.equal(actionChunkMatches(original, {model:"pi05", predictionSteps:32, executionSteps:16, rtcEnabled:true}), true);
});

test("parking includes assigned leaders and followers but not cameras or unassigned arms", () => {
  assert.deepEqual(parkingArmRoles({devices:[
    {id:"can1", kind:"arm", role:"right_follower"},
    {id:"can3", kind:"arm", role:"right_leader"},
    {id:"can0", kind:"arm", role:""},
    {id:"head", kind:"camera", role:"head"},
  ]}), {can1:"right_follower", can3:"right_leader"});
  assert.deepEqual(parkingArmRoles({}), {});
});

class Clock {
  time = 0;
  serial = 0;
  timers = new Map();
  now = () => this.time;
  schedule = (callback, delay) => {
    const id = ++this.serial;
    this.timers.set(id, {at: this.time + delay, callback});
    return id;
  };
  cancel = id => this.timers.delete(id);
  async advance(duration) {
    const target = this.time + duration;
    for (;;) {
      const next = [...this.timers].filter(([, item]) => item.at <= target)
        .sort((a, b) => a[1].at - b[1].at || a[0] - b[0])[0];
      if (!next) break;
      this.time = next[1].at;
      this.timers.delete(next[0]);
      next[1].callback();
      await new Promise(resolve => setImmediate(resolve));
    }
    this.time = target;
    await new Promise(resolve => setImmediate(resolve));
  }
}

function delayed(clock, delay, signal, value) {
  return new Promise((resolve, reject) => {
    const timer = clock.schedule(() => { signal.removeEventListener("abort", abort); resolve(value); }, delay);
    function abort() { clock.cancel(timer); reject(new Error("aborted")); }
    signal.addEventListener("abort", abort, {once: true});
  });
}

const cameras = [{id:"head"}, {id:"left"}, {id:"right"}];

test("a 900ms camera cannot stall other cameras; cadence is bounded and requests do not overlap", async () => {
  const clock = new Clock(), received = [], starts = [], inflight = {}, peak = {};
  const poller = createCameraPoller({
    ...clock,
    now: clock.now, schedule: clock.schedule, cancel: clock.cancel,
    async load(item, revision, signal) {
      starts.push({id:item.id, at:clock.time});
      inflight[item.id] = (inflight[item.id] || 0) + 1;
      peak[item.id] = Math.max(peak[item.id] || 0, inflight[item.id]);
      try { return await delayed(clock, item.id === "head" ? 900 : 10, signal, item.id); }
      finally { inflight[item.id] -= 1; }
    },
    onFrame(item, revision, result) { received.push({id:item.id, at:clock.time, result}); },
    onFailure() {},
  });
  poller.update(cameras, "revision");
  await clock.advance(950);
  for (const id of ["left", "right"]) {
    const frames = received.filter(item => item.id === id);
    assert.equal(frames.length, 4);
    const calls = starts.filter(item => item.id === id);
    for (let i=1; i<calls.length; i++) assert.ok(calls[i].at - calls[i-1].at >= 250);
    const latest = frames.at(-1);
    assert.equal(cameraPreviewState({online:true, phase:"ready", attachment:"usb", entry:{attachment:"usb", time:latest.at}, now:950}).fresh, true);
  }
  assert.equal(received.filter(item => item.id === "head").length, 1);
  assert.deepEqual(peak, {head:1,left:1,right:1});
  poller.close();
  await clock.advance(0);
});

test("one preview failure retains the last image but visibly marks delay and expiry", () => {
  const image = {url:"blob:existing", time:100, attachment:"same-usb"};
  const frames = new Map([["head", image]]), failures = new Set();
  assert.equal(retainPreviewFailure(frames, failures, "head"), image);
  assert.equal(frames.get("head"), image);
  const delayedView = cameraPreviewState({online:true, phase:"ready", attachment:"same-usb", entry:frames.get("head"), failed:failures.has("head"), now:300});
  assert.equal(delayedView.show, true);
  assert.equal(delayedView.fresh, false);
  assert.match(delayedView.label, /预览延迟/);
  assert.doesNotMatch(delayedView.label, /未连接|断开/);
  const expired = cameraPreviewState({online:true, phase:"ready", attachment:"same-usb", entry:image, now:5200});
  assert.equal(expired.show, false);
  assert.equal(expired.fresh, false);
  assert.match(expired.label, /预览已过期/);
});

test("status request failure preserves a dimmed frame; real attachment changes never show old images", () => {
  const entry = {url:"blob:old", time:100, attachment:"original-usb", revision:"previous-device-list"};
  // Confirming roles changes the list revision, not the camera's USB identity.
  const newRevision = cameraPreviewState({online:true, phase:"ready", attachment:"original-usb", revision:"new-device-list", entry, now:200});
  assert.equal(newRevision.show, true);
  assert.equal(newRevision.fresh, true);
  const transportFailure = cameraPreviewState({online:false, phase:"ready", attachment:"original-usb", entry, now:200});
  assert.equal(transportFailure.show, true);
  assert.equal(transportFailure.fresh, false);
  assert.match(transportFailure.label, /状态请求异常/);
  assert.equal(cameraPreviewState({online:true, phase:"ready", attachment:"new-usb", entry, now:200}).show, false);
  assert.equal(cameraPreviewState({online:true, phase:"closed", attachment:"original-usb", entry, now:200}).show, false);
});

test("late frames from a previous device revision are discarded without overlapping a camera", async () => {
  const clock = new Clock(), results = [], starts = [];
  let inflight = 0, peak = 0;
  const poller = createCameraPoller({
    now:clock.now, schedule:clock.schedule, cancel:clock.cancel,
    load(item, revision) {
      starts.push(revision); inflight += 1; peak = Math.max(peak, inflight);
      // Deliberately ignore abort, simulating a transport response arriving late.
      return new Promise(resolve => clock.schedule(() => { inflight -= 1; resolve(revision); }, 500));
    },
    onFrame(item, revision) { results.push(revision); }, onFailure() {},
  });
  poller.update([{id:"head"}], "old");
  await clock.advance(100);
  poller.update([{id:"head"}], "new");
  await clock.advance(400);
  assert.deepEqual(results, []);
  assert.deepEqual(starts, ["old", "new"]);
  assert.equal(peak, 1);
  await clock.advance(500);
  assert.deepEqual(results, ["new"]);
  poller.close();
});

test("a stalled heartbeat aborts at 800ms and retries without waiting for a 10s timeout", async () => {
  const clock = new Clock(), starts = [];
  let enabled = true, inflight = 0, peak = 0;
  const heartbeat = createHeartbeatLoop({
    now:clock.now, schedule:clock.schedule, cancel:clock.cancel,
    active:() => enabled,
    async send(signal) {
      starts.push(clock.time); inflight += 1; peak = Math.max(peak, inflight);
      try { await delayed(clock, 10000, signal, null); }
      finally { inflight -= 1; }
    },
  });
  heartbeat.start();
  await clock.advance(799);
  assert.deepEqual(starts, [0]);
  await clock.advance(1);
  assert.deepEqual(starts, [0, 800]);
  assert.equal(peak, 1);
  enabled = false;
  await clock.advance(1600);
  assert.deepEqual(starts, [0, 800]);
  heartbeat.stop();
});

test("quick heartbeat maintains 300ms cadence and does not send while inactive", async () => {
  const clock = new Clock(), starts = [];
  let visible = true;
  const heartbeat = createHeartbeatLoop({
    now:clock.now, schedule:clock.schedule, cancel:clock.cancel,
    active:() => visible,
    send:signal => { starts.push(clock.time); return delayed(clock, 5, signal, null); },
  });
  heartbeat.start();
  await clock.advance(650);
  assert.deepEqual(starts, [0, 300, 600]);
  visible = false;
  await clock.advance(900);
  assert.deepEqual(starts, [0, 300, 600]);
  heartbeat.stop();
  assert.throws(() => createHeartbeatLoop({send() {}, active:() => true, timeout:1500}), /800/);
});

test("bounded single runs survive backgrounding before and after the response", () => {
  assert.equal(stopForBackground({hidden:true, owned:false, kind:null, pendingAction:"single"}), false);
  assert.equal(stopForBackground({hidden:true, owned:true, kind:"single", pendingAction:null}), false);
  assert.equal(stopForBackground({hidden:false, owned:true, kind:"continuous"}), false);
});

test("continuous, home and park operations retain foreground supervision", () => {
  for (const kind of ["continuous", "home", "park"]) {
    assert.equal(stopForBackground({hidden:true, owned:true, kind}), true);
    assert.equal(stopForBackground({hidden:true, owned:false, pendingAction:kind}), true);
  }
  assert.equal(stopForBackground({hidden:true, owned:false, kind:"continuous"}), false);
  assert.equal(stopForBackground({hidden:true, owned:true, kind:undefined}), true);
});

test("human takeover keeps foreground supervision even during a server-owned single trial", () => {
  for (const interventionPhase of ["synchronizing", "pausing", "human", "resuming"]) {
    assert.equal(stopForBackground({hidden:true, owned:true, kind:"single", interventionPhase}), true);
  }
  assert.equal(stopForBackground({hidden:true, owned:true, kind:"single", interventionPhase:"policy"}), false);
});

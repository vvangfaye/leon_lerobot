"use strict";

function createHeartbeatLoop({send, active, interval = 300, timeout = 800,
  now = Date.now, schedule = setTimeout, cancel = clearTimeout}) {
  if (timeout <= 0 || timeout > 800) throw new Error("Heartbeat request timeout must be at most 800 ms");
  let stopped = true, running = false, timer = null, controller = null;
  async function tick() {
    if (stopped || running) return;
    timer = null;
    const started = now();
    if (active()) {
      running = true;
      controller = new AbortController();
      const deadline = schedule(() => controller.abort(), timeout);
      try { await send(controller.signal); } catch (_) { /* Server lease still stops on missing renewals. */ }
      finally { cancel(deadline); running = false; controller = null; }
    }
    if (!stopped) timer = schedule(tick, Math.max(0, interval - (now() - started)));
  }
  return {
    start() { if (stopped) { stopped = false; tick(); } },
    stop() { stopped = true; if (timer != null) cancel(timer); controller?.abort(); },
  };
}

function stopForBackground({hidden, owned, kind, pendingAction, interventionPhase}) {
  if (!hidden) return false;
  if (["synchronizing", "pausing", "human", "resuming"].includes(interventionPhase)) return true;
  // A bounded single run belongs to the Linux server after submission.
  if (pendingAction === "single") return false;
  if (["continuous", "home", "park"].includes(pendingAction)) return true;
  return Boolean(owned && kind !== "single");
}

function parkingArmRoles(devices) {
  return Object.fromEntries((devices.devices || [])
    .filter(item => item.kind === "arm" && /_(leader|follower)$/.test(item.role || ""))
    .map(item => [item.id, item.role]));
}

function actionChunkMatches(state, config) {
  if (Boolean(state.async?.enabled) !== Boolean(config.asyncEnabled)) return false;
  const chunk = state.action_chunk;
  if (!chunk || !["pi05", "xiaomi", "g05", "cosmos"].includes(config.model)) return true;
  const custom = !config.rtcEnabled;
  const prediction = custom && config.predictionSteps || chunk.trained_prediction_steps;
  const execution = custom && config.executionSteps || Math.min(chunk.trained_execution_steps, prediction);
  return chunk.prediction_steps === prediction && chunk.execution_steps === execution;
}

if (typeof module === "object" && module.exports) {
  module.exports = {createHeartbeatLoop, stopForBackground, parkingArmRoles, actionChunkMatches};
} else

(() => {
  const $ = id => document.getElementById(id);
  let state = {model_state: "empty", revision: "", job: null};
  let devices = {confirmed: false, online: false};
  let online = false, pending = false, pendingAction = null, localJob = null, serial = 0, notice = "", lastBusy = null;
  const settings = () => window.platformSettings();
  const labels = {empty: "未加载", loading: "加载中", ready: "已加载", error: "加载异常"};
  function render() {
    const running = Boolean(state.job?.active);
    const busy = pending || running || state.model_state === "loading";
    const config = settings();
    const match = state.checkpoint === config.path && ["robot", "arms", "space"].every(key => state.config?.[key] === config[key]) && actionChunkMatches(state, config);
    $("model-tag").textContent = labels[state.model_state] || "状态未知";
    $("runtime-model").textContent = online ? `${labels[state.model_state]}${state.device ? ` · ${state.device.toUpperCase()}` : ""}${state.action_chunk ? ` · 预测 ${state.action_chunk.prediction_steps} / ${state.async?.enabled ? "刷新间隔" : "执行"} ${state.action_chunk.execution_steps}` : ""}${state.rtc?.enabled ? " · RTC" : ""}${state.async?.enabled ? " · 异步预取" : ""}` : "服务离线";
    const asyncState = state.async;
    const asyncStatus = $("async-status");
    if (asyncStatus) {
      asyncStatus.hidden = !asyncState?.enabled;
      const details = ["异步预取"];
      if (Number.isFinite(asyncState?.updates)) details.push(`已更新 ${asyncState.updates} 段`);
      if (Number.isFinite(asyncState?.discarded)) details.push(`丢弃过期结果 ${asyncState.discarded} 段`);
      if (Number.isFinite(asyncState?.starvations)) details.push(`缓冲等待 ${asyncState.starvations} 次`);
      if (Number.isFinite(asyncState?.inference_overlap_ms)) details.push(`预测与执行重叠 ${Math.round(asyncState.inference_overlap_ms)} ms`);
      asyncStatus.textContent = details.join(" · ");
    }
    $("runtime-latency").textContent = state.inference_ms == null ? "— ms" : `${state.inference_ms} ms`;
    const fallbackMessage = $("camera-fallback-message");
    if (fallbackMessage) {
      const fallbacks = Object.values(state.camera_fallbacks || {});
      fallbackMessage.hidden = !fallbacks.length;
      fallbackMessage.textContent = fallbacks.map(item =>
        `${item.role} 未分配相机时：使用训练集固定图像（第 ${item.source.episode} 集，第 ${item.source.frame} 帧）`
      ).join("；");
    }
    $("runtime-chunks").textContent = state.chunks || 0;
    const seconds = Math.floor(state.elapsed || 0);
    $("runtime-elapsed").textContent = `${Math.floor(seconds/60).toString().padStart(2,"0")}:${(seconds%60).toString().padStart(2,"0")}`;
    $("record-description").textContent = running && state.record_path ? `正在保存 · ${state.record_frames || 0} 帧` : config.asyncEnabled ? "异步模式暂不保存运行数据。需要保存时请关闭异步并重新加载模型。" : config.rlEnabled ? "RL 经验采集会保存本集；停止后单独标记成功或失败。" : config.record ? "执行时保存视频、观测与动作；停止后自动完成保存。" : "关闭时不保存视频、观测和动作数据。";
    const executionHint = state.model_state === "ready" && !devices.confirmed && !running
      ? "模型已加载；执行前在设备连接区确认本次用途。闲置机械臂不用分配。" : "";
    $("model-message").textContent = state.model_state === "ready" && !match ? "设备配置、checkpoint 或动作步数已改变，请重新加载。" : executionHint || state.message || "等待加载";
    const message = notice || (running ? state.job.message : executionHint || state.message) || "等待模型加载";
    $("inference-message").textContent = message;
    $("inference-message").title = message;
    const modelLabel = {pi05: "π0.5", fastwam: "FastWAM", xiaomi: "Xiaomi-Robotics-1", g05: "G0.5", cosmos: "Cosmos Policy"}[config.model] || config.model;
    const badge = document.querySelector(".stage-badge");
    if (badge) badge.textContent = `${modelLabel} · 推理与保存`;
    $("load-model").disabled = !online || busy || devices.jog?.active || devices.motion_active || !config.path || !["pi05", "fastwam", "xiaomi", "g05", "cosmos"].includes(config.model);
    $("load-model").textContent = state.model_state === "loading" ? `正在加载 ${modelLabel}…` : state.model_state === "ready" ? `重新加载 ${modelLabel}` : `加载 ${modelLabel}`;
    $("unload-model").disabled = !online || busy || state.model_state === "empty";
    const enabled = online && devices.online && devices.confirmed && !devices.jog?.active && !busy && !state.job?.recovery;
    $("home-motion").disabled = !enabled;
    $("park-motion").disabled = !enabled;
    const parkRoles = Object.values(parkingArmRoles(devices));
    $("park-motion-label").textContent = parkRoles.some(role => role.endsWith("_leader"))
      ? "主从臂收起并失能" : "从臂收起并失能";
    $("single-motion").disabled = $("continuous-motion").disabled = !enabled || state.model_state !== "ready" || !match || !config.task.trim();
    $("stop-motion").disabled = !(pending || running || state.model_state === "loading" || devices.jog?.active);
    for (const id of ["model", "checkpoint-source", "checkpoint", "choose-checkpoint", "refresh-checkpoints", "task", "duration", "prediction-steps", "execution-steps", "record", "rtc-enabled", "async-enabled", "rl-enabled", "intervention-enabled", "master-sync-enabled", "dataset-name", "output-dir"]) {
      // Preserve catalog's disabled state when idle; only remove our own lock.
      const node = $(id);
      if (busy && !node.dataset.executionLock) {
        node.dataset.executionLock = node.disabled ? "disabled" : "enabled";
        node.disabled = true;
      } else if (!busy && node.dataset.executionLock) {
        node.disabled = node.dataset.executionLock === "disabled";
        delete node.dataset.executionLock;
      } else if (busy) node.disabled = true;
    }
    if (config.model !== "pi05" || config.rlEnabled) $("rtc-enabled").disabled = true;
    if (config.model !== "xiaomi" || config.rtcEnabled || config.record || config.rlEnabled || config.interventionEnabled || config.masterSyncEnabled) $("async-enabled").disabled = true;
    if (config.model === "fastwam" || config.rtcEnabled) $("prediction-steps").disabled = $("execution-steps").disabled = true;
    if (config.model !== "pi05") $("rl-enabled").disabled = true;
    if (config.rlEnabled || config.asyncEnabled) $("record").disabled = true;
    const intervention = state.intervention;
    const phases = {starting:"正在准备机械臂", synchronizing:"从臂保持，主臂正在对齐，请勿扶住主臂", policy:"策略执行，可请求接管", pausing:"正在保持从臂并准备主臂，请勿拖动", human:"人工接管就绪：请拖动右主臂", resuming:"正在恢复策略，请松开主臂", stopped:"本集已结束"};
    const sync = intervention?.master_sync;
    const syncText = sync?.enabled ? ` · 主臂${sync.phase === "tracking" ? "同步中" : sync.phase === "human" ? "人工控制" : "同步待命"}${sync.gap_deg == null ? "" : `，相差 ${sync.gap_deg.toFixed(1)}°`}` : "";
    const paceText = running && intervention?.phase === "policy" && sync?.policy_speed_scale < 1
      ? (sync.policy_speed_scale === 0 ? " · 等待主臂追齐" : ` · 为等待主臂，策略速度 ${Math.round(sync.policy_speed_scale * 100)}%`) : "";
    $("intervention-status").textContent = intervention ? `${phases[intervention.phase] || intervention.phase} · 已接管 ${intervention.interventions} 次${syncText}${paceText}` : "人工干预未开启";
    $("takeover-human").disabled = !online || pending || !running || intervention?.phase !== "policy";
    $("resume-policy").disabled = !online || pending || !running || intervention?.phase !== "human";
    const experience = state.experience;
    $("rl-result").hidden = !experience;
    if (experience) {
      const outcome = {unlabeled:"未标注", success:"成功", failure:"失败"}[experience.outcome] || "未知";
      $("rl-status").textContent = `本集 ${experience.episode_id.slice(0,8)} · ${experience.frames} 帧 · ${outcome}。` + (experience.status === "recording" ? "正在采集或保存。" : !experience.quality.valid ? `数据不可训练：${experience.quality.error}` : experience.outcome === "unlabeled" ? "请确认实际任务结果；未标注不会用于训练。" : "结果已保存。标注不会移动机械臂。");
    }
    const canLabel = online && !busy && experience?.status === "saved" && experience.quality.valid && experience.outcome === "unlabeled";
    $("rl-success").disabled = $("rl-failure").disabled = !canLabel;
    $("record-result").hidden = !state.record_path;
    $("record-result").textContent = state.record_path ? `${running ? "本次保存目录" : "本次数据"}：${state.record_path}（${state.record_frames || 0} 帧）` : "";
    if (lastBusy !== busy) {
      lastBusy = busy;
      window.dispatchEvent(new CustomEvent("inference-busy", {detail: busy}));
    }
  }
  function accept(value) {
    state = value;
    online = value.version === 1;
    if (localJob && (!state.job?.active || state.job.id !== localJob)) localJob = null;
    render();
  }
  async function request(action, data = {}, keepalive = false) {
    const response = await fetch(`/api/inference/${action}`, {
      method: "POST", headers: {"Content-Type":"application/json", "X-Platform-Request":"1"},
      body: JSON.stringify(data), keepalive, signal: AbortSignal.timeout(10000),
    });
    if (response.status === 404) throw new Error("推理服务已更新，请重启平台后刷新页面。");
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "操作失败");
    return result;
  }
  async function operation(action) {
    if (pending) return;
    const parkArms = parkingArmRoles(devices);
    if (action === "park") {
      const names = {left_leader:"左主臂", right_leader:"右主臂", left_follower:"左从臂", right_follower:"右从臂"};
      const scope = Object.entries(parkArms).map(([id, role]) => `${names[role]}（${id}）`).join("、");
      if (!window.confirm(`本次收起：${scope}。\n将依次低速返回收起姿态，全部停稳后失能关节和夹爪。请确认运动路径畅通、收起后有可靠支撑。继续吗？`)) return;
    }
    pending = true;
    pendingAction = action;
    notice = "";
    const version = ++serial;
    render();
    try {
      const result = await request(action, {revision: state.revision, settings: settings(),
        return_ui_version: action === "park" ? 3 : 2, ...(action === "park" ? {park_arms: parkArms} : {})});
      if (version === serial) {
        if (["single", "continuous", "home", "park"].includes(action)) localJob = result.job?.id || null;
        accept(result);
      }
    } catch (error) { if (version === serial) notice = error.message; }
    finally { pending = false; pendingAction = null; render(); }
  }
  async function stop() {
    localJob = null;
    const version = ++serial;
    window.dispatchEvent(new CustomEvent("stop-all-motion"));
    try {
      const result = await request("stop", {}, true);
      if (version === serial) accept(result);
    } catch (_) {
      notice = state.job?.device === "single"
        ? "停止请求未送达；单集仍可能运行至设定时限，请检查实物，必要时使用实体急停。"
        : "停止请求未送达，已停止心跳；请检查实物，必要时使用实体急停。";
    }
    render();
  }
  async function labelExperience(outcome) {
    if (pending || !state.experience) return;
    pending = true;
    notice = "";
    const version = ++serial;
    render();
    try {
      const result = await request("label", {revision: state.revision, episode_id: state.experience.episode_id, outcome});
      if (version === serial) accept(result);
    } catch (error) { if (version === serial) notice = error.message; }
    finally { pending = false; render(); }
  }
  async function intervention(target) {
    if (pending || !state.job?.active || !state.intervention) return;
    pending = true; notice = ""; localJob = state.job.id;
    const version = ++serial;
    render();
    try {
      const result = await request("intervention", {target, job: localJob, revision: state.revision});
      if (version === serial) accept(result);
    } catch (error) { if (version === serial) notice = error.message; }
    finally { pending = false; render(); }
  }
  async function poll() {
    const version = serial;
    try {
      const response = await fetch("/api/inference", {signal: AbortSignal.timeout(2000)});
      if (!response.ok) throw new Error("服务不可用");
      const value = await response.json();
      if (version === serial && !pending) accept(value);
    } catch (_) { online = false; render(); }
    setTimeout(poll, 350);
  }
  const heartbeat = createHeartbeatLoop({
    active: () => Boolean(localJob && !document.hidden),
    async send(signal) {
      const response = await fetch("/api/inference/heartbeat", {
        method: "POST", headers: {"Content-Type":"application/json", "X-Platform-Request":"1"},
        body: JSON.stringify({job: localJob}), signal,
      });
      if (!response.ok) throw new Error("心跳请求失败");
      await response.json();
    },
  });
  for (const [id, action] of Object.entries({"load-model":"load", "unload-model":"unload", "single-motion":"single", "continuous-motion":"continuous", "home-motion":"home", "park-motion":"park"})) {
    $(id).addEventListener("click", () => operation(action));
  }
  $("stop-motion").addEventListener("click", stop);
  $("rl-success").addEventListener("click", () => labelExperience("success"));
  $("rl-failure").addEventListener("click", () => labelExperience("failure"));
  $("takeover-human").addEventListener("click", () => intervention("human"));
  $("resume-policy").addEventListener("click", () => intervention("policy"));
  window.addEventListener("inference-config-change", render);
  window.addEventListener("inference-devices", event => {devices = event.detail; render();});
  document.addEventListener("keydown", event => {
    if (event.key === "Escape") stop();
    if (event.repeat || event.ctrlKey || event.metaKey || /^(INPUT|TEXTAREA|SELECT)$/.test(event.target?.tagName || "")) return;
    if (event.key.toLowerCase() === "h" && !$("takeover-human").disabled) intervention("human");
    if (event.key.toLowerCase() === "p" && !$("resume-policy").disabled) intervention("policy");
  });
  window.addEventListener("pagehide", () => {if (localJob || pending) stop();});
  document.addEventListener("visibilitychange", () => {
    if (stopForBackground({hidden: document.hidden, owned: Boolean(localJob),
      kind: state.job?.device, pendingAction, interventionPhase: state.intervention?.phase})) stop();
  });
  poll(); heartbeat.start();
})();

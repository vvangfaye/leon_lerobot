'use strict';
let latest = null;
let displayed = '';
const element = id => document.getElementById(id);
async function request(path, data) {
  const response = await fetch(path, data === undefined ? {} : {
    method: 'POST', headers: {'Content-Type': 'application/json', 'X-Platform-Request': '1'},
    body: JSON.stringify(data)
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || response.statusText);
  return result;
}
async function refresh() {
  try {
    latest = await request('/api/harness');
    const {inference, harness, catalog} = latest;
    const code = element('executor').value === 'code';
    const program = catalog.code_program;
    element('model').textContent = code
      ? (program ? `已编译的主体轨迹 · Episode ${program.source.episode}` : '尚未编译主体轨迹')
      : `模型：${inference.model || '未加载'} · ${inference.model_state}`;
    element('setup').textContent = code
      ? '请先确认设备用途，对照 Episode 81 的布局和起点。Code Policy 使用阶段日志。'
      : '请加载模型并确认设备用途。';
    if (!element('task').options.length) {
      for (const [key] of Object.entries(catalog.tasks)) {
        const option = document.createElement('option');
        option.value = key;
        option.textContent = ({body:'主机',ball:'球头',flat:'扁平头',fork:'U 叉头',bullet:'子弹头'})[key] || key;
        element('task').append(option);
      }
    }
    for (const option of element('task').options) option.disabled = code && option.value !== 'body';
    if (code) element('task').value = 'body';
    element('mode').disabled = code;
    element('record').disabled = code;
    const active = Boolean(inference.job && inference.job.active);
    element('start').disabled = active || (code ? !program : inference.model_state !== 'ready');
    element('stop').disabled = !active || !harness || harness.closed;
    element('state').textContent = harness ? `${harness.phase} · 任务结果：${harness.task_outcome}` : '尚未运行';
    element('reason').textContent = harness ? harness.reason : '';
    element('budget').textContent = harness ? `已执行 ${harness.policy_chunks} 段 · ${harness.next_stage ? `下一段 ${harness.next_stage.phase} · ` : ''}决策 ${harness.steps} 次 · 完成确认 ${harness.success_confirmations}/${harness.options.success_confirmations}` : '';
    const pending = harness && harness.pending;
    if (!pending && displayed) {
      displayed = '';
      element('frames').replaceChildren();
    }
    if (pending && displayed !== pending.observation_id) {
      displayed = pending.observation_id;
      element('frames').replaceChildren();
      for (const [camera, path] of Object.entries(pending.frames)) {
        const figure = document.createElement('figure');
        const caption = document.createElement('figcaption');
        caption.textContent = `${camera} · 观测 ${pending.observation_id.slice(0,8)}`;
        const image = document.createElement('img');
        image.alt = camera;
        image.src = path;
        figure.append(caption, image);
        element('frames').append(figure);
      }
    }
  } catch (error) { element('error').textContent = error.message; }
}
async function action(operation) {
  element('error').textContent = '';
  try { await operation(); await refresh(); }
  catch (error) { element('error').textContent = error.message; }
}
element('executor').onchange = refresh;
element('start').onclick = () => action(() => {
  const executor = element('executor').value;
  const code = executor === 'code';
  return request('/api/harness/start', {
    revision:latest.inference.revision, task_id:element('task').value, executor,
    program_sha256:code ? latest.catalog.code_program.sha256 : undefined,
    options:{mode:code ? 'agent' : element('mode').value}, duration:Number(element('duration').value),
    record:!code && element('record').checked
  });
});
element('stop').onclick = () => action(() => request('/api/harness/stop', {run_id:latest.harness.run_id}));
element('template').onclick = () => {
  const pending = latest && latest.harness && latest.harness.pending;
  if (!pending) { element('error').textContent = '当前没有等待决策的观测'; return; }
  element('decision').value = JSON.stringify({
    run_id:pending.run_id, observation_id:pending.observation_id, action:'observe', chunks:1,
    evaluation:{stage:'unknown',failure:'unknown',confidence:0,object_held:false,object_supported:false,
      in_target:false,pose_acceptable:false,gripper_released:false,gripper_clear:false,reason:'请根据当前图像填写观察依据'}
  }, null, 2);
};
element('submit').onclick = () => action(async () => {
  const result = await request('/api/harness/decision', JSON.parse(element('decision').value));
  element('result').textContent = JSON.stringify(result,null,2);
});
document.addEventListener('keydown', event => { if(event.key === 'Escape') element('stop').click(); });
refresh();
setInterval(refresh, 750);

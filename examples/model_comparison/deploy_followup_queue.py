"""Deploy the bounded follow-up controller to the existing slai-jiang2 host."""

from __future__ import annotations

import json
import shlex
import subprocess
from pathlib import Path

REMOTE = r"""
import fcntl,json,os,signal,subprocess,sys,time
from pathlib import Path

root=Path('/mnt/data1/faye/code/leon_lerobot_followup_800k_20261111')
payload=json.load(sys.stdin)
root.mkdir(parents=True,exist_ok=True)
if (root/'cancelled.json').exists():
    raise RuntimeError('The user cancelled this follow-up queue; do not restart it automatically')
status=root/'status.json'
old=json.loads(status.read_text()) if status.exists() else {}
if old.get('jobs'):
    raise RuntimeError('An existing queue has model jobs; reconcile before changing its plan')
pid=old.get('pid')
if pid and Path(f'/proc/{pid}/cmdline').exists():
    command=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
    if str(root/'followup_queue.py').encode() not in command:
        raise RuntimeError('Saved PID does not belong to this queue')
    os.kill(pid,signal.SIGTERM)
    deadline=time.monotonic()+10
    while Path(f'/proc/{pid}/cmdline').exists() and time.monotonic()<deadline:
        time.sleep(0.2)
with (root/'.controller.lock').open('w') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    stamp=str(time.time_ns())
    for name in ['status.json','plan.json','launch.json']:
        path=root/name
        if path.exists():
            path.replace(root/(name+'.previous.'+stamp))
    for name,value in payload['files'].items():
        path=root/name
        path.parent.mkdir(parents=True,exist_ok=True)
        temporary=path.with_suffix(path.suffix+'.tmp')
        temporary.write_text(value)
        temporary.replace(path)
    status.write_text(json.dumps({'jobs':{},'state':'deploying'})+'\n')
    argv=['/home/faye/.local/bin/uv','run','--no-project','--python','/usr/bin/python3',
          '--with','websocket-client','python','-u',str(root/'followup_queue.py'),
          '--plan',str(root/'plan.json')]
    with (root/'controller.log').open('ab',buffering=0) as log:
        process=subprocess.Popen(argv,cwd=root,stdin=subprocess.DEVNULL,stdout=log,
                                 stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
    receipt={'pid':process.pid,'root':str(root),'host':os.uname().nodename,
             'user':os.environ.get('USER'),'started_at':time.time(),'argv':argv,
             'staging':json.loads(payload['files']['plan.json'])['staging']}
    (root/'launch.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
"""


def main() -> None:
    source = Path(__file__).resolve().parent
    directory = source.parents[1] / "outputs/model_comparison/followup_800k_20261111"
    if (directory / "cancelled.json").exists():
        raise RuntimeError("The user cancelled this follow-up queue; do not redeploy it automatically")
    plan = json.loads((directory / "queue_plan.json").read_text())
    stage = json.loads((directory / "cpu_stage_job.json").read_text())
    if plan["staging"] != {key: stage[key] for key in ("name", "uid")}:
        raise ValueError("Regenerate the plan for the current staging job before deployment")
    payload = {
        "files": {
            "followup_queue.py": (source / "followup_queue.py").read_text(),
            "comparison/__init__.py": "",
            "comparison/sco_control.py": (source / "comparison/sco_control.py").read_text(),
            "plan.json": json.dumps(plan, indent=2) + "\n",
        }
    }
    result = subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            "slai-jiang2-local",
            "python3 -c " + shlex.quote(REMOTE),
        ],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        timeout=45,
        check=True,
    )
    receipt = json.loads(result.stdout)
    (directory / "controller_launch.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()

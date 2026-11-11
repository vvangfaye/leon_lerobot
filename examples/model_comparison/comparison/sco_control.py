"""Use the official SCO terminal endpoint without forwarding private URLs to argv."""

from __future__ import annotations

import json
import shlex
import subprocess
from typing import Any

REMOTE = r"""
import base64, email.utils, hashlib, hmac, json, re, subprocess, sys, time, uuid
import websocket
request = json.load(sys.stdin)
host = 'aec2.cn-sh-01.sensecoreapi.cn'
path = '/compute/workspace/data/ws/v1/subscriptions/0197ee17-b6eb-7846-b2b4-a77c5f509b92/resourceGroups/default/zones/cn-sh-01z/workspaces/share-space/trainingJobs/' + request['job'] + '/pod/' + request['worker'] + '/exec'
def config(key):
    return subprocess.check_output(['/home/faye/.local/bin/sco','config','get',key],text=True).strip()
access, secret = config('core.access_key_id'), config('core.access_key_secret')
date = email.utils.formatdate(usegmt=True)
to_sign = 'date: '+date+'\nhost: '+host+'\n@request-target: get '+path
signature = base64.b64encode(hmac.new(secret.encode(),to_sign.encode(),hashlib.sha256).digest()).decode()
auth = 'hmac accesskey="'+access+'", algorithm="hmac-sha256", headers="date host @request-target", signature="'+signature+'"'
ws = websocket.create_connection('wss://'+host+path,header=['Date: '+date,'X-Date: '+date,'Authorization: '+auth],timeout=3)
def receive_until(token, seconds):
    deadline = time.monotonic()+seconds
    result = b''
    while time.monotonic()<deadline:
        try:
            data = ws.recv()
        except websocket.WebSocketTimeoutException:
            continue
        if not data:
            raise RuntimeError('Terminal disconnected')
        if isinstance(data,str): data=data.encode()
        if data[:1] in (b'\x01',b'\x02'): data=data[1:]
        result += data
        if token in result: return result
        if len(result)>500000: raise RuntimeError('Terminal output exceeded its bound')
    raise RuntimeError('Terminal command timed out')
try:
    # The existing shell profile can wait during initialization. Interrupt that
    # fresh terminal only; this does not signal the independent job entrypoint.
    ws.send_binary(b'\x00\x03')
    ready = '__NERO_READY_'+uuid.uuid4().hex+'__'
    ws.send_binary(('\x00stty -echo; unset HISTFILE; set +o history; printf "\\n'+ready+'\\n"\r').encode())
    receive_until(('\r\n'+ready+'\r\n').encode(),20)
    marker = '__NERO_END_'+uuid.uuid4().hex+'__'
    delimiter = '__NERO_SCRIPT_'+uuid.uuid4().hex+'__'
    command = "python3 - <<'"+delimiter+"'\n"+request['script']+'\n'+delimiter+'\nprintf "\\n'+marker+'%s\\n" "$?"\n'
    ws.send_binary(b'\x00'+command.replace('\n','\r').encode())
    output = receive_until(marker.encode(),request.get('timeout',40)).decode(errors='replace')
    match = re.search(re.escape(marker)+r'(\d+)',output)
    while match is None:
        output += receive_until(b'\n',5).decode(errors='replace')
        match = re.search(re.escape(marker)+r'(\d+)',output)
    output = output[:match.start()]
    output = re.sub(r'https?://[^\s\"\x1b]+','[private URL omitted]',output)
    print(json.dumps({'exit_code':int(match.group(1)),'output':output[-20000:]}))
except Exception as error:
    print(json.dumps({'exit_code':None,'error_type':type(error).__name__}))
finally:
    ws.close()
"""


def execute(job: str, worker: str, script: str, timeout: int = 40) -> dict[str, Any]:
    remote = (
        "/home/faye/.local/bin/uv run --no-project --python /usr/bin/python3 "
        "--with websocket-client python -c " + shlex.quote(REMOTE)
    )
    process = subprocess.run(
        [
            "ssh",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "ConnectTimeout=8",
            "slai-jiang2-local",
            remote,
        ],
        input=json.dumps({"job": job, "worker": worker, "script": script, "timeout": timeout}),
        text=True,
        capture_output=True,
        timeout=timeout + 40,
    )
    if process.returncode:
        raise RuntimeError("SCO terminal transport failed; private output suppressed")
    try:
        result = json.loads(process.stdout)
    except json.JSONDecodeError:
        raise RuntimeError("SCO terminal returned an invalid response; private output suppressed") from None
    return result

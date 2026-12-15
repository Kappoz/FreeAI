"""Installable Asteria command: start/stop the local engine and open chat."""
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
STATE=DATA/'asteria-service.json'
LOG=DATA/'asteria-service.log'
BASE='http://127.0.0.1:8000'

def request(path,token=None,timeout=2):
    headers={'X-Asteria-Token':token} if token else {}
    req=urllib.request.Request(BASE+path,headers=headers)
    with urllib.request.urlopen(req,timeout=timeout) as res: return json.loads(res.read().decode())

def start():
    DATA.mkdir(exist_ok=True)
    try:
        status=request('/api/status')
        print(f"Asteria is already running at {BASE} · {status.get('model','model')} · GPU/CPU selected automatically.")
        return 0
    except Exception: pass
    token=secrets.token_urlsafe(32)
    env=os.environ.copy(); env.update({'HOST':'127.0.0.1','PORT':'8000','ASTERIA_CONTROL_TOKEN':token})
    flags=0
    startupinfo=None
    if os.name=='nt':
        flags=subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
        startupinfo=subprocess.STARTUPINFO(); startupinfo.dwFlags|=subprocess.STARTF_USESHOWWINDOW
    with LOG.open('ab') as log:
        process=subprocess.Popen([sys.executable,str(ROOT/'app.py'),'web'],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,creationflags=flags,startupinfo=startupinfo)
    STATE.write_text(json.dumps({'pid':process.pid,'token':token}),encoding='utf8')
    for _ in range(30):
        try:
            status=request('/api/status')
            print(f"Asteria started at {BASE} · {status.get('model','model')} · local engine is ready.")
            print('Run `asteria chat` to talk here, or open the local website in your browser.')
            return 0
        except Exception:
            if process.poll() is not None: break
            time.sleep(0.5)
    STATE.unlink(missing_ok=True)
    print(f'Asteria did not start. Check the startup log: {LOG}')
    return 1

def stop():
    try: state=json.loads(STATE.read_text(encoding='utf8'))
    except (OSError,ValueError):
        print('Asteria is not running (no local service record found).'); return 0
    try:
        req=urllib.request.Request(BASE+'/api/shutdown',data=b'{}',headers={'X-Asteria-Token':state['token'],'Content-Type':'application/json'},method='POST')
        with urllib.request.urlopen(req,timeout=3): pass
    except Exception:
        print('Could not contact the recorded Asteria service. It may already be stopped.')
    for _ in range(20):
        try: request('/api/status')
        except Exception:
            STATE.unlink(missing_ok=True); print('Asteria stopped.'); return 0
        time.sleep(0.25)
    print('Asteria received the stop request but is still shutting down.'); return 1

def plugins():
    from asteria_plugins import installed_plugins
    found=installed_plugins()
    if not found:
        print('No Asteria plugins installed yet. Python packages can add commands through the asteria.plugins entry-point group.')
    else:
        print('Installed Asteria plugins:')
        for plugin in found: print(f'  {plugin.name} · {plugin.dist.name if plugin.dist else "unknown package"}')
    return 0

def main():
    args=sys.argv[1:]
    command=args[0] if args else 'help'
    if command=='start': return start()
    if command=='stop': return stop()
    if command=='chat':
        from app import cli
        cli(); return 0
    if command=='plugins': return plugins()
    if command in ('help','--help','-h'):
        print('Asteria command line\n\n  asteria start       Start the local model service in the background\n  asteria chat        Open an interactive terminal chat\n  asteria stop        Stop the local model service\n  asteria plugins     List installed Python extensions\n  asteria help        Show this help')
        return 0
    try:
        from asteria_plugins import run_plugin
        result=run_plugin(command,args[1:])
        if result is not False: return int(result or 0)
    except Exception as error:
        print(f'Plugin command failed: {error}'); return 1
    print(f'Unknown command: {command}. Run `asteria help`.'); return 2

if __name__=='__main__': raise SystemExit(main())

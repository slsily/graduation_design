"""One-shot bounded S4 checks. Fresh owned CARLA per run; no experiment matrix."""
from pathlib import Path
import subprocess,sys,os,time,json
import socket
r=Path(__file__).resolve().parents[2]
exe=r'D:\work\cug\paper\Carla\CARLA_0.9.13\WindowsNoEditor\CarlaUE4.exe'
python=sys.executable
results=[]
work=[(p,m,[]) for p in ['fppo_adv','fppo_adv_band_legacy','fppo_adv_pcpo_legacy','fppo_adv_band_paper_core'] for m in ['train','eval']]
work += [('fppo_adv_pcpo_band_legacy',m,['--town','Town05','--agent','plant']) for m in ['train','eval']]
if '--retry-baseline' in sys.argv:
    work=[('fppo_adv','eval',[])]
for policy,mode,extra in work:
    server=None; entry={'policy':policy,'mode':mode,'extra':extra}
    print('S4_START',entry,flush=True)
    try:
        server=subprocess.Popen([exe,'-RenderOffScreen','-nosound','-carla-rpc-port=2010','-quality-level=Low','-unattended',
            '-UserDir='+str(r/'log/s4_smoke/carla-user')],cwd=str(r),stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)
        entry['server_pid']=server.pid
        print('S4_SERVER_CREATED',server.pid,flush=True)
        for attempt in range(60):
            try:
                with socket.create_connection(('127.0.0.1',2010),timeout=.5): pass
                time.sleep(2)
                print('S4_TCP_READY',flush=True)
                break
            except OSError:
                if server.poll() is not None: raise RuntimeError('CARLA launcher exited')
                time.sleep(.5)
        else: raise RuntimeError('CARLA readiness timeout')
        tag='' if not extra else '_Town05_plant'
        log=r/('log/s4_smoke/'+policy+tag+'_'+mode+'.txt')
        env=dict(os.environ,NUMBA_CACHE_DIR=str(r/'.cache/numba'),PYTHONUNBUFFERED='1')
        with log.open('w',encoding='utf-8') as out:
            proc=subprocess.run([python,'-B','-u',str(r/'tools/run_s4_smoke.py'),policy,mode]+extra,cwd=str(r),env=env,stdout=out,stderr=subprocess.STDOUT,timeout=210,creationflags=subprocess.CREATE_NO_WINDOW)
        entry['returncode']=proc.returncode
        artifact=r/('plan/s4/'+policy+tag+'_'+mode+'.json')
        entry['artifact']=str(artifact); entry['ok']=proc.returncode==0 and artifact.exists() and json.loads(artifact.read_text()).get('ok',False)
    except Exception as error:
        entry['ok']=False; entry['error']=repr(error)
    finally:
        if server is not None:
            subprocess.run(['taskkill','/PID',str(server.pid),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            try: server.wait(timeout=10)
            except subprocess.TimeoutExpired: server.kill()
        results.append(entry)
        (r/('plan/s4/retry_results.json' if '--retry-baseline' in sys.argv else 'plan/s4/suite_results.json')).write_text(json.dumps(results,indent=2),encoding='utf-8')
        print('S4_DONE',entry,flush=True)

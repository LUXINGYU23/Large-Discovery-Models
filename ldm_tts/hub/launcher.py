"""Launch only the installed minibinder presets; external sessions remain unmanaged."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from experiment_service.service import ID_PATTERN, Problem, canonical
from ldm_tts.engine.run_store import atomic_json_write

PRESETS = {"mock-ldm": "Scripted LDM + GP, Hub-routed evaluations",
           "mock-pure": "Scripted direct selection, Hub-routed evaluations",
           'llm-ldm':'真实研究 Agent + GP 选择',
           'llm-pure':'真实研究 Agent 直接选择',
           "candidate-panel": "Externally supplied candidates and schedule"}


def create(hub, body, url, token):
    sid, preset = body.get("id"), body.get("preset")
    if not isinstance(sid, str) or not ID_PATTERN.fullmatch(sid) or sid.endswith(".compute"):
        raise ValueError("invalid session ID")
    if preset not in PRESETS:
        raise ValueError("choose an installed session preset")
    if hub.store.row("SELECT id FROM hub_sessions WHERE id=?", (sid,)):
        raise Problem(409, "Session already exists; creation does not restart it")
    root = hub.data_dir / "sessions" / sid
    if root.exists():
        raise Problem(409, "Session directory already exists; choose a new ID")
    if preset in {'llm-ldm','llm-pure'}:
        return create_real(hub,body,url,token,root)
    rounds, quota, size = body.get("rounds", 2), body.get("quota", 4), body.get("pool_size", 12)
    if any(type(x) is not int or x < 1 for x in (rounds, quota, size)) or (preset != "candidate-panel" and size < quota):
        raise ValueError("rounds/quota/pool_size must be positive; pool_size >= quota")
    repo = Path(__file__).resolve().parents[2]
    target = body.get("target", "hub-demo-target")
    seed = body.get("seed", 42)
    if not isinstance(target, str) or not target.strip() or type(seed) is not int:
        raise ValueError("target must be nonempty and seed must be an integer")
    from tasks.minibinder.core.schedule import Schedule
    from tasks.minibinder.hub_adapter import requirements
    if preset == "candidate-panel":
        candidates = Path(body["candidates"]).resolve()
        schedule_path = Path(body["schedule"]).resolve()
        rows = json.loads(candidates.read_text(encoding="utf-8"))
        schedule = Schedule.load(schedule_path, quota)
        if not isinstance(rows, list) or not rows:
            raise ValueError("candidate-panel needs a nonempty candidate array")
    else:
        from tasks.minibinder.repro.synthetic_mf.world import random_families
        rows = [r.panel_row() for r in random_families(seed, size, rounds=rounds)]
        schedule = Schedule(tuple(("supernatant_binding" if i == 0 else "purified_affinity", quota)
                                  for i in range(rounds)))
    required = requirements(target, schedule, compute=preset != "candidate-panel")
    report = hub.check_capabilities(required)
    if not report["ready"]:
        raise Problem(422, "Required evaluations unavailable", details=report)
    root.mkdir(parents=True)
    atomic_json_write(root/"candidates.json", rows)
    atomic_json_write(root/"schedule.json", schedule.to_json())
    args = [sys.executable, "-m", "tasks.minibinder.ldm_task.procedure", "--hub-url", url,
            "--campaign-id", sid, "--out-dir", str(root), "--target-construct", target,
            "--per-round", str(quota), "--seed", str(seed), "--method", preset]
    if preset == "candidate-panel":
        args += ["--backend", "wet"]
    else:
        args += ["--backend", "mock", "--mock-agent", "ldm" if preset == "mock-ldm" else "pure"]
        if preset == "mock-ldm":
            model_config = repo/"config/minibinder/model_shared.json"
            if not model_config.is_file():
                model_config = Path(__file__).with_name("presets")/"model_shared.json"
            args += ["--model-config", str(model_config)]
            if rounds == 1:
                args += ["--fast-acquisition", "positivity"]
    args += ["--candidates", str(root/"candidates.json"), "--schedule", str(root/"schedule.json")]
    hub.register_session({"id": sid, "method": preset, "run_dir": str(root),
                          "requirements": required,
                          "config": {"managed": True, "preset": preset, "launch_state": "prepared"}})
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"}
    if token:
        env.pop("LDM_HUB_TOKEN_FILE", None)
        env["LDM_HUB_TOKEN"] = token
    kwargs = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}
    try:
        with (root/"runner.log").open("ab") as log:
            process = subprocess.Popen(args, cwd=repo, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log, **kwargs)
    except OSError as exc:
        atomic_json_write(root/"hub-status.json", {"state": "failed", "error": str(exc), "updated_at": time.time()})
        raise
    config = {"managed": True, "preset": preset, "pid": process.pid, "started_at": time.time(),
              "launch_state": "started", "requirements": required}
    with hub.store.tx() as db:
        db.execute("UPDATE hub_sessions SET config=? WHERE id=?", (canonical(config), sid))
        hub.audit("session_created", {"id": sid, "preset": preset, "pid": process.pid}, db)
    hub.children[sid] = process
    return hub.session(sid)


def stop(hub, sid):
    session = hub.session(sid)
    if not session["config"].get("managed"):
        raise Problem(409, "Hub does not own this external process")
    # Durable cooperative stop avoids killing an unrelated reused PID after a Hub restart.
    atomic_json_write(Path(session["run_dir"])/"hub-stop.json", {"requested_at": time.time()})
    hub.audit("session_stop_requested", {"id": sid})
    return {"id": sid, "status": "stop_requested", "experiments_preserved": True}


def create_real(hub,body,url,token,root):
    from .profiles import read_profile
    from tasks.minibinder.core.schedule import Schedule
    from tasks.minibinder.hub_adapter import requirements
    profile=read_profile(hub.data_dir,body.get('profile'),preflight=True)
    rounds,quota=body.get('rounds',2),body.get('quota',4)
    if any(type(n) is not int or n<1 for n in (rounds,quota)):
        raise ValueError('rounds and quota must be positive integers')
    if profile.get('schedule'):
        schedule=Schedule(tuple((r['assay'],r['quota']) for r in profile['schedule']))
    else:
        schedule=Schedule(tuple(('supernatant_binding' if i==0 else 'purified_affinity',quota) for i in range(rounds)))
    required=requirements(profile['target'],schedule,compute=True)
    report=hub.check_capabilities(required)
    if not report['ready']:
        raise Problem(422,'Required evaluations unavailable',details=report)
    seed=body.get('seed',42)
    if type(seed) is not int or seed<0:
        raise ValueError('seed must be a nonnegative integer')
    root.mkdir(parents=True)
    atomic_json_write(root/'agent-profile.json',profile)
    atomic_json_write(root/'schedule.json',schedule.to_json())
    sid,preset=body['id'],body['preset']
    args=[sys.executable,'-m','tasks.minibinder.ldm_task.procedure','--backend','wet',
          '--hub-url',url,'--campaign-id',sid,'--out-dir',str(root),'--target-construct',profile['target'],
          '--method',preset,'--llm-agent',preset.removeprefix('llm-'),'--agent-profile',str(root/'agent-profile.json'),
          '--schedule',str(root/'schedule.json'),'--seed',str(seed)]
    if preset=='llm-ldm':
        model=profile.get('model_settings',{'model':'shared','kernel':'kmer'})
        if model.get('kernel','kmer').startswith('embedding'):
            raise ValueError('new sequence proposals currently require a sequence kernel')
        atomic_json_write(root/'model.json',model)
        args+=['--model-config',str(root/'model.json')]
    config={'managed':True,'preset':preset,'profile':body['profile'],'command':args,
            'launch_state':'prepared','requirements':required}
    if (budget := profile.get("compute_screen_budget")) is not None:
        args += ["--compute-screen-budget", str(budget)]
        config["compute_screen_budget"] = budget
    if handoff := profile.get("screened_handoff"):
        if preset not in handoff["methods"] or budget < max(q for _, q in schedule.rounds):
            raise ValueError("screened handoff must include this method and cover each assay quota")
        args += ["--handoff-dir", handoff["directory"], "--handoff-methods", *handoff["methods"]]
    hub.register_session({'id':sid,'method':preset,'run_dir':str(root),'requirements':required,'config':config})
    return spawn_real(hub,sid,root,config,token)


def spawn_real(hub,sid,root,config,token):
    env={**os.environ,'PYTHONUNBUFFERED':'1','PYTHONUTF8':'1','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
    if token:
        env.pop('LDM_HUB_TOKEN_FILE',None)
        env['LDM_HUB_TOKEN']=token
    kwargs={'creationflags':subprocess.CREATE_NO_WINDOW} if os.name=='nt' else {'start_new_session':True}
    with (root/'runner.log').open('ab') as log:
        process=subprocess.Popen(config['command'],cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,**kwargs)
    config={**config,'pid':process.pid,'started_at':time.time(),'launch_state':'started'}
    with hub.store.tx() as db:
        db.execute('UPDATE hub_sessions SET config=? WHERE id=?',(canonical(config),sid))
        hub.audit('session_started',{'id':sid,'pid':process.pid,'preset':config['preset']},db)
    hub.children[sid]=process
    return hub.session(sid)


def resume(hub,sid,token):
    session=hub.session(sid)
    config=session['config']
    if not config.get('managed') or config.get('preset') not in {'llm-ldm','llm-pure'}:
        raise ValueError('resume is available for Hub-managed real Agent sessions')
    child=hub.children.get(sid)
    if child and child.poll() is None:
        raise Problem(409,'Session is still running')
    # The runner owns the authoritative process identity; Hub may have restarted.
    root=Path(session['run_dir'])
    heart=json.loads((root/'hub-status.json').read_text()) if (root/'hub-status.json').exists() else {}
    if heart.get('state')=='completed':
        return session
    pid=heart.get('pid',config.get('pid'))
    if pid:
        try:
            os.kill(pid,0)
        except ProcessLookupError:
            pass
        else:
            raise Problem(409,'Previous process still exists; wait for it to exit')
    (root/'hub-stop.json').unlink(missing_ok=True)
    config['command'][0]=sys.executable
    return spawn_real(hub,sid,root,config,token)

"""Act as a Hub administrator through CLI subprocesses; keep a complete transcript.

Only session-side request submission uses HTTP directly. Return files are synthetic
fixtures; all operator actions, including imports, go through the normal CLI.
"""
import argparse
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ldm_tts.hub.client import HubClient
from ldm_tts.hub.server import running


def run(root, cli_executable=None):
    root = root.resolve()
    repo = Path(__file__).resolve().parents[1]
    if root.is_relative_to(repo) or root.exists():
        raise ValueError("use a new directory outside the repository")
    root.mkdir(parents=True)
    transcript = root/"cli-transcript.jsonl"
    def save(name, value):
        path = root/name
        path.write_text(json.dumps(value, indent=2), encoding="utf-8")
        return path
    with running(root/"platform", compute_workers=1) as (_, server):
        client = HubClient(server.url)
        def cli(*args, expected=0):
            prefix = [cli_executable] if cli_executable else [sys.executable, "-m", "ldm_tts.hub"]
            command = [*prefix, "--url", server.url, *map(str,args)]
            result = subprocess.run(command, cwd=repo, capture_output=True, text=True, encoding="utf-8",
                                    env={**os.environ, "PYTHONUTF8":"1"}, timeout=45)
            with transcript.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"command": command, "exit_code": result.returncode,
                    "stdout": result.stdout, "stderr": result.stderr}, ensure_ascii=False)+"\n")
            assert result.returncode == expected, result.stderr or result.stdout
            return json.loads(result.stdout)
        config = {"mock_enabled": True, "routes": [
            {"evaluation":"compute.score", "provider":"manual.external", "destination":"Compute workstation", "feedback_source":"simulated"},
            *[{"evaluation":e,"provider":"manual.external","destination":"CRO partner","feedback_source":"simulated"}
              for e in ("supernatant_binding","purified_affinity")],
            {"evaluation":"compute.score","target":"automatic-target","provider":"mock.compute","destination":"Scoring service","config":{"delay_min_s":2,"delay_max_s":2}},
            {"evaluation":"supernatant_binding","target":"automatic-target","provider":"mock.lab","destination":"Lab API","config":{"delay_min_s":2,"delay_max_s":2}}
        ]}
        config_path = save("routes.json", config)
        cli("routes","validate",config_path)
        cli("routes","apply",config_path)
        panel = save("panel.json", [{"candidate_id":f"r{r}-{i}","round":r,"sequence":aa*40,
                  "conditions":{"construct":"v1","protocol":"protocol-v1"}}
                  for r, pairs in ((1,[(1,"A"),(2,"C")]),(2,[(1,"D"),(2,"E")])) for i,aa in pairs])
        schedule=save("schedule.json",[{"assay":"supernatant_binding","quota":2},{"assay":"purified_affinity","quota":2}])
        for sid in ("team-a","team-b","team-c"):
            cli("sessions","create",sid,"--preset","candidate-panel","--candidates",panel,"--schedule",schedule,
                "--quota",2,"--target","manual-target")
        probe=root/"probe";probe.mkdir()
        cli("sessions","register","probe","--run-dir",probe)
        # This is the session side, not an administrator bypass.
        for eid,compute,target in (("manual-compute",True,"manual-target"),("auto-compute",True,"automatic-target"),("auto-assay",False,"automatic-target")):
            spec={"candidate_id":eid,"sequence":"G"*40,"round":1,"target_construct_id":target,"conditions":{"protocol":"v1"}}
            if not compute: spec["assay"]="supernatant_binding"
            client.request("PUT",f"/v1/experiments/{eid}",{"campaign_id":"probe.compute" if compute else "probe",
                           "kind":"minibinder.compute" if compute else "minibinder.assay","kind_version":"1","spec":spec})
        def wait_requests(number):
            deadline=time.monotonic()+35
            while time.monotonic()<deadline:
                data=cli("todos")
                rows=[r for g in data["groups"] for r in g["items"] if r["session_id"].startswith("team-") and r["spec"]["round"]==number]
                if len(rows)==6:return data,rows
                time.sleep(.25)
            raise AssertionError("sessions did not produce the next six requests")
        counts=[]
        for number in (1,2):
            data,rows=wait_requests(number)
            assert not any(r["experiment_id"].startswith("auto-") for g in data["groups"] for r in g["items"])
            ids=[r["experiment_id"] for r in rows]+(["manual-compute"] if number==1 else [])
            args=["export","--batch-id",f"round-{number}","--group-by-destination"]
            for eid in ids:args += ["--experiment-id",eid]
            preview=cli(*args,"--preview")
            assert sum(x["sample_count"] for x in preview["items"])==(3 if number==1 else 2)
            exported=cli(*args,"--out-dir",root/f"export-{number}")
            assert all(cli("requests","show",eid)["workflow"]["waiting_for"]=="administrator_send" for eid in ids)
            for item in exported["items"]:
                bid=item["id"]
                cli("batches","download",bid,"--out-dir",root/"downloads"/bid)
                cli("batches","mark-sent",bid)
                requests=[v["experiment_id"] for x in item["manifest"]["samples"] for v in x["sources"]]
                assert all(cli("requests","show",eid)["workflow"]["state"]=="awaiting_feedback" for eid in requests)
                fixtures=[]
                for sample in item["manifest"]["samples"]:
                    row={"cro_sample_id":sample["cro_sample_id"],"outcome":"valid","is_mock":"true"}
                    if sample["evaluation"]=="compute.score":row.update(outcome="completed",compute_score="0.75",unit="score",direction="maximize")
                    elif sample["evaluation"]=="supernatant_binding":row["binding_detected"]="false"
                    else:row.update(kd_value="10",kd_unit="nM",kd_relation="eq")
                    fixtures.append(row)
                def write_csv(name, values):
                    file=root/name
                    with file.open("w",newline="",encoding="utf-8") as f:
                        writer=csv.DictWriter(f, sorted(set().union(*(v.keys() for v in values))))
                        writer.writeheader();writer.writerows(values)
                    return file
                partial=write_csv(bid+"-partial.csv",fixtures[:1])
                cli("import",partial,"--batch-id",bid,"--check-only")
                cli("import",partial,"--batch-id",bid,"--commit")
                assert cli("batches","show",bid)["received"]==1
                duplicate=cli("import",partial,"--batch-id",bid,"--commit")
                assert all(r["status"]=="duplicate" for r in duplicate["rows"])
                invalid=write_csv(bid+"-conflict.csv",[{**fixtures[0],"outcome":"qc_failed","reason":"conflicting observation"}])
                cli("import",invalid,"--batch-id",bid,"--commit",expected=1)
                complete=write_csv(bid+"-complete.csv",fixtures)
                cli("import",complete,"--batch-id",bid,"--check-only")
                cli("import",complete,"--batch-id",bid,"--commit")
            counts.append({"round":number,"session_requests":6,"shared_assay_samples":2})
        deadline=time.monotonic()+35
        while time.monotonic()<deadline:
            sessions=cli("sessions","list")["items"]
            if all(len(s["summary"].get("ingested_ids",[]))==4 for s in sessions if s["id"].startswith("team-")):break
            time.sleep(.5)
        else:raise AssertionError("controllers did not consume four observations each")
        all_requests=cli("requests","list")["items"]
        assert all(r["workflow"]["state"]=="feedback_received" for r in all_requests)
        assert {r["workflow"]["delivery"] for r in all_requests}=={"manual","automatic"}
        assert cli("todos")["request_count"]==0
        result={"passed":True,"rounds":counts,"requests":len(all_requests),"sessions_consumed":3,
                "checks":["four delivery/evaluation combinations","cross-session selection","destination split","partial return","duplicate replay","conflict rejection","controller consumption"],"is_mock_validation":True}
        save("acceptance.json",result)
        print(json.dumps(result))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,required=True)
    parser.add_argument("--cli", help="installed ldm-hub executable in the device virtual environment")
    args = parser.parse_args()
    run(args.data_dir, args.cli)

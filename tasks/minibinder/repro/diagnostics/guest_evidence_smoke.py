"""Real KVM guest read-only evidence acceptance; no provider or evaluation calls.

Run on a Linux host with the installed sidecar image and guest cache:
python -m tasks.minibinder.repro.diagnostics.guest_evidence_smoke \
    --profile /path/to/profile.json --out /path/to/new/acceptance-directory
Only image/cache/guest-runtime fields are used from the profile; no credentials
or experimental data are mounted. The fixture contains 512 numeric records.
"""
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

from ldm_tts.engine.run_store import atomic_json_write
from ldm_tts.harness import canonical_sha256
from ldm_tts.harness.container import pi_sidecar_command
from tasks.minibinder.research.attachments import publish_candidate_table


SCRIPT = r"""
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { GondolinController } from '/app/dist/gondolin.js';
import { resolveGuestRuntime } from '/app/dist/guest-image.js';
const cfg = JSON.parse(await readFile('/artifacts/smoke-config.json', 'utf8'));
const workspace = '/artifacts/harness/sessions/main_research/workspace';
const resourceRoot = workspace + '/.ldm-resources';
const guest = await resolveGuestRuntime('minibinder', cfg.guestRuntime);
const proof = [];
for (let cycle = 0; cycle < 2; cycle++) {
  const controller = new GondolinController(workspace, resourceRoot,
    {allowedHosts: [], deniedHosts: ['*'], forbiddenQueryPatterns: []}, guest, {}, 30);
  try {
    const tools = new Map();
    controller.createExtension()({on() {}, registerTool(t) {tools.set(t.name, t);}});
    const call = (name, params) => tools.get(name).execute(`fixture-${cycle}-${name}`, params,
      new AbortController().signal, () => {});
    const result = await call('read', {path: cfg.path, offset: cfg.lastRecordLine, limit: 5});
    assert(!result.isError, JSON.stringify(result));
    assert.match(JSON.stringify(result.content), /fixture-511/);
    const operations = await controller.toolOptions();
    const bytes = await operations.read.operations.readFile(cfg.path);
    assert.equal(createHash('sha256').update(bytes).digest('hex'), cfg.fileSha256);
    assert.equal(JSON.parse(bytes.toString()).candidates.length, 512);
    let denied = false;
    try {const w = await call('write', {path: cfg.path, content: '{}'}); denied = Boolean(w.isError);}
    catch {denied = true;}
    assert(denied, 'registered write must reject mutation of public evidence');
    const shell = await call('bash', {command: `cat '${cfg.path}' >/dev/null && ` +
      `if printf tamper >> '${cfg.path}' 2>/dev/null; then exit 9; else printf readonly-ok; fi`, timeout: 30});
    assert(!shell.isError, JSON.stringify(shell));
    assert.match(JSON.stringify(shell.content), /readonly-ok/);
    await assert.rejects(() => operations.read.operations.readFile('/task_gp_evidence/legacy.json'));
    const after = await operations.read.operations.readFile(cfg.path);
    assert.equal(createHash('sha256').update(after).digest('hex'), cfg.fileSha256);
    proof.push({cycle, records: 512, read: true, bash: true, writeDenied: true, hashMatched: true});
  } finally {await controller.close();}
}
console.log(JSON.stringify({status: 'passed', guest: guest.imageRef, proof, providerCalls: 0, evaluationRequests: 0}));
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    profile = json.loads(args.profile.read_text())
    evidence = dict(candidates=[dict(candidate_id=f'fixture-{i}', mean=i/512, variance=1.) for i in range(512)])
    atomic_json_write(root/'research-decisions/fixture.json', evidence)
    table = publish_candidate_table(root, root/'harness', ['main_research'],
        dict(relative_path='research-decisions/fixture.json', sha256=canonical_sha256(evidence)))
    source = root/'harness/sessions/main_research/workspace'/table['path'].removeprefix('/workspace/')
    body = source.read_bytes()
    g = profile['guest_runtime']
    atomic_json_write(root/'smoke-config.json', dict(path=table['path'],
        fileSha256=hashlib.sha256(body).hexdigest(),
        lastRecordLine=next(i+1 for i, line in enumerate(body.decode().splitlines()) if 'fixture-511' in line),
        guestRuntime=dict(imageRef=g['image_ref'], recipeSha256=g['recipe_sha256'],
                          rootfsSize=g['rootfs_size'], installPolicy=g['install_policy'])))
    (root/'guest-smoke.mjs').write_text(SCRIPT)
    command = pi_sidecar_command(root, profile['sidecar_image'], cache_root=Path(profile['cache_root']))
    command[-1:] = ['--entrypoint', 'node', profile['sidecar_image'], '/artifacts/guest-smoke.mjs']
    started = time.monotonic()
    result = subprocess.run(command, capture_output=True, text=True, timeout=180)
    (root/'guest.log').write_text(result.stdout+result.stderr)
    summary = dict(exit_code=result.returncode, elapsed_seconds=time.monotonic()-started,
                   sidecar_image=profile['sidecar_image'], file_sha256=hashlib.sha256(body).hexdigest())
    if result.returncode == 0:
        summary['proof'] = json.loads(result.stdout.splitlines()[-1])
    atomic_json_write(root/'result.json', summary)
    print(json.dumps(summary))
    if result.returncode:
        raise RuntimeError(f'Guest acceptance failed; inspect {root}/guest.log')


if __name__ == '__main__':
    main()

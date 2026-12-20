import {request} from 'node:http';
import {readFileSync} from 'node:fs';
import {setTimeout as delay} from 'node:timers/promises';

// The Hub may queue work, but a design tool invocation is synchronous from the
// Agent's perspective. Polling is transport work, not another model tool call.
export async function waitForDesign(name, arguments_, invoke, {signal, sleep=delay, pollMs=2000}={}) {
  signal?.throwIfAborted();
  let result = await invoke(name, arguments_, signal);
  if (!['design_binder', 'design_sequence', 'tool_status'].includes(name)) return result;
  while (!result.isError) {
    const value = result.details;
    if (!value?.id || !Array.isArray(value.jobs) || value.jobs.length === 0)
      throw new Error('Invalid design response: missing request ID or job results. Do not submit candidates.');
    if (value.jobs.every(job => ['completed','failed','cancelled','canceled'].includes(job.status))) return result;
    if (value.jobs.some(job => !['pending','completed','failed','cancelled','canceled'].includes(job.status)))
      throw new Error('Unknown design job status. Do not treat it as a completed result.');
    await sleep(pollMs, undefined, {signal});
    signal?.throwIfAborted();
    result = await invoke('tool_status', {request_id:value.id}, signal);
  }
  return result;
}

export function dispatchDesign(mode, name, args, invoke, options={}) {
  if (mode === 'sync') return waitForDesign(name, args, invoke, options);
  if (mode === 'async') {
    options.signal?.throwIfAborted();
    return invoke(name, args, options.signal);
  }
  throw new Error('Invalid configured protein design mode; expected sync or async.');
}

export default function register(pi) {
  const definitions = JSON.parse(readFileSync('/task_design_tools/schemas.json', 'utf8'));
  const {mode} = JSON.parse(readFileSync('/task_design_tools/interface.json', 'utf8'));
  if (!['sync','async'].includes(mode)) throw new Error('Invalid configured protein design mode.');
  const descriptions = {
    list_design_tools: 'List installed protein design backends, capabilities and the allocated output-attempt budget.',
    design_binder: 'Generate a target-conditioned minibinder backbone or joint sequence/structure. Waits for the whole batch to finish and returns individual successes and failures. A backbone without a sequence still requires design_sequence.',
    design_sequence: 'Design sequences on a registered backbone. Waits for the whole batch to finish. Fixed positions refer to one-based binder positions.',
    tool_status: 'Recover a design request using the returned id (design-...), not your request_id label or job_id. Waits until the batch settles. Retry interrupted submissions with the same request_id; do not submit candidates while design work is pending.',
    get_artifact: 'Read a session-owned design artifact, sequence, residue mapping and model provenance. A backbone alone needs sequence design.',
  };
  if (mode === 'async') Object.assign(descriptions, {
    design_binder: 'Generate a target-conditioned minibinder backbone or joint sequence/structure. Returns an asynchronous request ID; query tool_status.',
    design_sequence: 'Design a sequence on a registered backbone. Fixed positions refer to one-based binder positions. Returns an asynchronous request ID.',
    tool_status: 'Read current design request status using the returned id (design-...), not your request_id label or job_id. May return pending; inspect completed artifacts with get_artifact.',
  });
  for (const [name, parameters] of Object.entries(definitions)) {
    pi.registerTool({name, label:name, description:descriptions[name], parameters,
      execute: async (_id, arguments_, signal) => dispatchDesign(mode, name, arguments_, (operation, args, abortSignal) => new Promise((resolve, reject) => {
        const body = JSON.stringify({name:operation, arguments:args});
        const req = request({socketPath:'/design_worker/simulation.sock', method:'POST', path:'/',
          signal:abortSignal,
          headers:{'Content-Type':'application/json', 'Content-Length':Buffer.byteLength(body)}}, res => {
          let text=''; res.setEncoding('utf8'); res.on('data', x => text+=x);
          res.on('end', () => {
            try { resolve({isError:res.statusCode!==200, content:[{type:'text',text}], details:JSON.parse(text)}); }
            catch (error) { reject(error); }
          });
        });
        req.setTimeout(35000, () => req.destroy(new Error('Tool transport timed out; retry the same request_id.')));
        req.on('error', reject); req.end(body);
      }), {signal})});
  }
}

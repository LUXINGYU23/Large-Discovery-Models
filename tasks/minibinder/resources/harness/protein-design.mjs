import {request} from 'node:http';
import {readFileSync} from 'node:fs';

export default function register(pi) {
  const definitions = JSON.parse(readFileSync('/task_design_tools/schemas.json', 'utf8'));
  const descriptions = {
    list_design_tools: 'List installed protein design backends, capabilities and the allocated output-attempt budget.',
    design_binder: 'Generate a target-conditioned minibinder backbone or joint sequence/structure. Returns an asynchronous request; query tool_status.',
    design_sequence: 'Design a sequence on a registered backbone. Fixed positions refer to one-based binder positions. Returns an asynchronous request.',
    tool_status: 'Read a protein design request using the returned id (design-...), not your request_id label or the job_id. Returned artifact IDs can be inspected with get_artifact.',
    get_artifact: 'Read a session-owned design artifact, sequence, residue mapping and model provenance. A backbone alone needs sequence design.',
  };
  for (const [name, parameters] of Object.entries(definitions)) {
    pi.registerTool({name, label:name, description:descriptions[name], parameters,
      execute: async (_id, arguments_) => new Promise((resolve, reject) => {
        const body = JSON.stringify({name, arguments:arguments_});
        const req = request({socketPath:'/design_worker/simulation.sock', method:'POST', path:'/',
          headers:{'Content-Type':'application/json', 'Content-Length':Buffer.byteLength(body)}}, res => {
          let text=''; res.setEncoding('utf8'); res.on('data', x => text+=x);
          res.on('end', () => {
            try { resolve({isError:res.statusCode!==200, content:[{type:'text',text}], details:JSON.parse(text)}); }
            catch (error) { reject(error); }
          });
        });
        req.setTimeout(35000, () => req.destroy(new Error('Tool transport timed out; retry the same request_id.')));
        req.on('error', reject); req.end(body);
      })});
  }
}

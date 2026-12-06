// Run the same registered Pi tools without a model server during the mock acceptance run.
import { createInterface } from "node:readline";
import register from "../../resources/harness/simulation.mjs";

const tools = new Map();
register({registerTool: tool => tools.set(tool.name, tool)});
for await (const line of createInterface({input: process.stdin, crlfDelay: Infinity})) {
  try {
    const {name, args} = JSON.parse(line);
    const result = await tools.get(name).execute("scripted", args);
    process.stdout.write(JSON.stringify({result: result.details}) + "\n");
  } catch (error) {
    process.stdout.write(JSON.stringify({error: error.message}) + "\n");
  }
}

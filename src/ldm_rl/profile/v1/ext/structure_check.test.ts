import assert from "node:assert/strict";
import { mkdtemp, mkdir, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import test from "node:test";
import { checkCandidates, type Contract } from "./structure_check.ts";

type Fixture = {
  name: string;
  layout: { path: string; content?: string; directory?: boolean; symlink?: string }[];
  candidates: string[];
  contract: Contract;
  expected: { error?: string; files?: string[] };
};
const fixtures = JSON.parse(await readFile(resolve("tests/fixtures/structure_check_cases.json"), "utf8")) as Fixture[];

for (const fixture of fixtures) {
  test(fixture.name, async () => {
    const root = await mkdtemp(join(tmpdir(), "ldm-structure-"));
    const workspace = join(root, "workspace");
    try {
      await mkdir(workspace);
      await writeFile(join(root, "outside.json"), "{}");
      for (const item of fixture.layout) {
        const path = join(workspace, item.path);
        await mkdir(dirname(path), { recursive: true });
        if (item.directory) await mkdir(path);
        else if (item.symlink) await symlink(join(root, "outside.json"), path);
        else await writeFile(path, item.content ?? "");
      }
      const result = await checkCandidates(workspace, fixture.candidates, fixture.contract);
      if (fixture.expected.error) {
        assert.equal(result.errors[0]?.code, fixture.expected.error);
        assert.deepEqual(result.files, []);
      } else {
        assert.deepEqual(result.errors, []);
        assert.deepEqual(result.files.map((file) => file.relative_path), fixture.expected.files);
        for (const file of result.files) {
          assert.deepEqual(file.body, await readFile(join(workspace, file.relative_path)));
        }
      }
    } finally {
      await rm(root, { recursive: true, force: true });
    }
  });
}

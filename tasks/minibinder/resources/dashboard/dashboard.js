"use strict";

const $ = (id) => document.getElementById(id);
const states = {"awaiting receipt": "待回执", "receipt saved": "回执已保存", ingested: "LDM 已入库"};
const assays = {supernatant_binding: "上清检测", purified_affinity: "定量亲和力"};
const outcomes = {valid: "有效测量", expression_failed: "表达失败", qc_failed: "质控失败", not_quantifiable: "无法定量"};
const sources = {mock: "模拟回填", dry: "干实验 oracle", wet: "湿实验"};
const resultStates = {validated: "可提交", accepted: "已保存", duplicate: "重复", rejected: "拒绝"};
let snapshot;
let selected;
let previewed;
let importing = false;
let refreshing = false;

function element(tag, content) {
  const node = document.createElement(tag);
  node.textContent = content ?? "";
  return node;
}

function row(values) {
  const tr = element("tr");
  for (const value of values) tr.append(value instanceof HTMLElement ? value : element("td", value));
  return tr;
}

async function request(url, body) {
  const options = body === undefined ? {} : {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body),
  };
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error ?? response.statusText);
  return data;
}

function measure(receipt) {
  if (!receipt) return "";
  if (receipt.outcome !== "valid") return outcomes[receipt.outcome] + " · " + receipt.reason;
  if ("binding_detected" in receipt.measurement) return receipt.measurement.binding_detected ? "阳性" : "阴性";
  const kd = receipt.measurement.kd;
  const symbols = {eq: "=", lt: "<", le: "≤", gt: ">", ge: "≥"};
  if (kd.relation === "interval") return "K_D " + kd.lower + "–" + kd.upper + " " + kd.unit;
  return "K_D " + symbols[kd.relation] + " " + kd.value + " " + kd.unit;
}

function tableView() {
  if (!snapshot) return;
  const roundNumber = $("round").value;
  const assay = $("assay").value;
  const state = $("state").value;
  const rows = snapshot.items.filter(item =>
    (!roundNumber || Number(roundNumber) === item.round) &&
    (!assay || assay === item.assay) &&
    (!state || state === item.state || (state === "invalid" && item.receipt && item.receipt.outcome !== "valid"))
  );
  $("items").replaceChildren(...rows.map(item => {
    const action = element("td");
    const button = element("button", item.state === "awaiting receipt" && snapshot.mode !== "dry" ? "查看／回填" : "查看");
    button.className = "secondary";
    button.addEventListener("click", () => openDetail(item));
    action.append(button);
    return row([item.round, item.sample_id, assays[item.assay], sources[item.source],
                states[item.state], measure(item.receipt), action]);
  }));
  $("empty").hidden = rows.length !== 0;
  for (const format of ["csv", "json"]) {
    $("template-" + format).href = "/api/template?round=" + (roundNumber || snapshot.current_round) + "&format=" + format;
  }
}

async function refresh() {
  if (refreshing) return;
  refreshing = true;
  try {
    snapshot = await request("/api/snapshot");
    const roundFilter = $("round");
    const knownRounds = new Set(Array.from(roundFilter.options, option => option.value));
    for (const {round} of snapshot.rounds) {
      if (!knownRounds.has(String(round))) roundFilter.add(new Option("第 " + round + " 轮", String(round)));
    }
    $("session").textContent = snapshot.campaign_id + " · " + sources[snapshot.mode];
    $("progress").textContent = (snapshot.completed ? "Campaign 已完成" : "当前第 " + snapshot.current_round + " 轮") +
      " · 更新于 " + new Date(snapshot.updated_at).toLocaleTimeString();
    $("bulk").hidden = snapshot.mode === "dry";
    $("rounds").replaceChildren(...snapshot.rounds.map(r =>
      row([r.round, r.issued, r.pending, r.saved, r.ingested, r.valid, r.failed])));
    tableView();
  } catch (error) {
    $("progress").textContent = "读取失败 · " + error.message;
  } finally {
    refreshing = false;
  }
}

function openDetail(item) {
  selected = item;
  $("fields").replaceChildren(...Object.entries({
    "样品 ID": item.sample_id, "实验 ID": item.experiment_id, "轮次": item.round,
    "序列": item.sequence, "构建体": item.target_construct_id, "检测": assays[item.assay],
    "来源": sources[item.source], "状态": states[item.state],
    "结果": measure(item.receipt), "报告引用": item.receipt?.report_ref,
  }).flatMap(([name, value]) => [element("dt", name), element("dd", value)]));
  $("receipt").reset();
  $("receipt").hidden = snapshot.mode === "dry" || !!item.receipt;
  $("receipt-status").textContent = "";
  changeFields();
  $("detail").showModal();
}

function changeFields() {
  const valid = $("outcome").value === "valid";
  const affinity = valid && selected?.assay === "purified_affinity";
  const interval = $("relation").value === "interval";
  $("reason-field").hidden = valid;
  $("binding-field").hidden = !valid || affinity;
  $("affinity-fields").hidden = !affinity;
  $("value-field").hidden = interval;
  $("interval-fields").hidden = !interval;
  for (const [id, active] of Object.entries({reason: !valid, binding: valid && !affinity,
    value: affinity && !interval, lower: affinity && interval, upper: affinity && interval})) {
    $(id).required = active;
    $(id).disabled = !active;
  }
}

$("receipt").addEventListener("submit", async (event) => {
  event.preventDefault();
  const body = {sample_id: selected.sample_id, experiment_id: selected.experiment_id,
    assay: selected.assay, outcome: $("outcome").value};
  const report = $("report").value.trim();
  if (report) body.report_ref = report;
  if (body.outcome !== "valid") body.reason = $("reason").value.trim();
  else if (body.assay === "supernatant_binding") body.measurement = {binding_detected: $("binding").value === "true"};
  else {
    const kd = {unit: $("unit").value, relation: $("relation").value};
    if (kd.relation === "interval") {
      kd.lower = Number($("lower").value);
      kd.upper = Number($("upper").value);
    } else kd.value = Number($("value").value);
    body.measurement = {kd};
  }
  $("save").disabled = true;
  try {
    const result = await request("/api/receipt", body);
    $("receipt-status").textContent = resultStates[result.status];
    $("receipt").hidden = true;
    await refresh();
  } catch (error) {
    $("receipt-status").textContent = error.message;
  } finally {
    $("save").disabled = false;
  }
});

function invalidatePreview() {
  previewed = null;
  $("commit").disabled = true;
  $("import-results").hidden = true;
  $("import-status").textContent = "";
}

async function runImport(commit) {
  if (importing || (commit && !previewed)) return;
  const body = commit ? previewed : {format: $("format").value, text: $("batch").value};
  importing = true;
  $("commit").disabled = $("preview").disabled = true;
  try {
    const result = await request("/api/import/" + (commit ? "commit" : "preview"), body);
    $("import-rows").replaceChildren(...result.rows.map(r =>
      row([r.line, r.sample_id ?? r.experiment_id, measure(r.receipt), r.error ?? resultStates[r.status]])));
    $("import-results").hidden = false;
    const counts = new Map();
    for (const entry of result.rows) counts.set(entry.status, (counts.get(entry.status) ?? 0) + 1);
    $("import-status").textContent = [...counts].map(([key, value]) => resultStates[key] + " " + value + " 条").join(" · ");
    previewed = !commit && counts.has("validated") && $("batch").value === body.text &&
      $("format").value === body.format ? body : null;
    if (commit) await refresh();
  } catch (error) {
    previewed = null;
    $("import-results").hidden = true;
    $("import-status").textContent = error.message;
  } finally {
    importing = false;
    $("preview").disabled = false;
    $("commit").disabled = !previewed;
  }
}

for (const id of ["round", "assay", "state"]) $(id).addEventListener("change", tableView);
for (const id of ["outcome", "relation"]) $(id).addEventListener("change", changeFields);
$("close").addEventListener("click", () => $("detail").close());
$("batch").addEventListener("input", invalidatePreview);
$("format").addEventListener("change", invalidatePreview);
$("file").addEventListener("change", async () => {
  invalidatePreview();
  const file = $("file").files[0];
  if (!file) return;
  const extension = file.name.split(".").pop().toLowerCase();
  if (!["csv", "json"].includes(extension) || file.size > 1000000) {
    $("import-status").textContent = "请选择 1 MB 以内的 CSV 或 JSON 文件。";
    return;
  }
  try {
    $("batch").value = await file.text();
    $("format").value = extension;
    invalidatePreview();
  } catch {
    $("import-status").textContent = "读取文件失败。";
  }
});
$("preview").addEventListener("click", () => runImport(false));
$("commit").addEventListener("click", () => runImport(true));
refresh();
setInterval(refresh, 5000);

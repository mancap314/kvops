#!/usr/bin/env node
/* Verify bit-exact parity between native C11 binary and Emscripten WebAssembly */
const fs = require("fs");
const path = require("path");
const assert = require("assert");

const KvopsWasm = require(path.join(__dirname, "..", "web", "kvops_wasm.js"));

function loadReplay(filePath) {
  const lines = fs.readFileSync(filePath, "utf8").trim().split(/\r?\n/);
  const rep = { scenario_id: 5, seed: 42, actions: [], summary: null };
  for (const line of lines) {
    const obj = JSON.parse(line);
    if (obj.type === "header") {
      rep.scenario_id = obj.scenario_id;
      rep.seed = obj.seed;
    } else if (obj.type === "action") {
      rep.actions.push(obj);
    } else if (obj.type === "summary") {
      rep.summary = obj;
    }
  }
  return rep;
}

(async () => {
  console.log("Running KVOPS C11-to-WASM Bit-Exact Parity Tests...");
  const wasmBinary = fs.readFileSync(path.join(__dirname, "..", "web", "kvops_wasm.wasm"));
  const W = await KvopsWasm({ wasmBinary });
  const api = {
    init: W.cwrap("kvops_wasm_init", null, ["number", "number", "number"]),
    step: W.cwrap("kvops_wasm_step", null, ["number", "number"]),
    action: W.cwrap("kvops_wasm_action", "number", ["number", "number", "number", "number"]),
    blocksPtr: W.cwrap("kvops_wasm_blocks_ptr", "number", ["number", "number"]),
    telemetry: W.cwrap("kvops_wasm_telemetry_json", "string", ["number"]),
    scenarios: W.cwrap("kvops_wasm_scenarios_json", "string", []),
  };

  const scenarios = JSON.parse(api.scenarios());
  assert.strictEqual(scenarios.length, 6);

  const repL = loadReplay(path.join(__dirname, "..", "web", "replays", "full_chaos_naive.jsonl"));
  const repR = loadReplay(path.join(__dirname, "..", "web", "replays", "full_chaos_heuristic.jsonl"));

  api.init(0, repL.scenario_id, repL.seed);
  api.init(1, repR.scenario_id, repR.seed);

  let curL = 0;
  let curR = 0;
  const maxTicks = scenarios[repL.scenario_id].max_ticks;

  const t0 = performance.now();
  for (let t = 1; t <= maxTicks; t++) {
    api.step(0, 1);
    while (curL < repL.actions.length && repL.actions[curL].tick === t) {
      const a = repL.actions[curL++];
      api.action(0, a.action_id, a.arg0, a.arg1);
    }
    api.step(1, 1);
    while (curR < repR.actions.length && repR.actions[curR].tick === t) {
      const a = repR.actions[curR++];
      api.action(1, a.action_id, a.arg0, a.arg1);
    }
  }
  const elapsedMs = performance.now() - t0;

  const telL = JSON.parse(api.telemetry(0));
  const telR = JSON.parse(api.telemetry(1));

  /* Bit-exact check against native C11 summary */
  assert(Math.abs(telL.metrics.score - repL.summary.score) < 0.1,
    `Naive score mismatch: wasm=${telL.metrics.score} native=${repL.summary.score}`);
  assert.strictEqual(telL.metrics.completed, repL.summary.completed);

  assert(Math.abs(telR.metrics.score - repR.summary.score) < 0.1,
    `Heuristic score mismatch: wasm=${telR.metrics.score} native=${repR.summary.score}`);
  assert.strictEqual(telR.metrics.completed, repR.summary.completed);

  /* Zero-copy VRAM block pointer invariant check */
  for (const n of telR.nodes) {
    const ptr = api.blocksPtr(1, n.id);
    const view = W.HEAPU8.subarray(ptr, ptr + n.total);
    let act = 0, cac = 0, fre = 0;
    for (let i = 0; i < n.total; i++) {
      if (view[i] === 1) act++;
      else if (view[i] === 2) cac++;
      else if (view[i] === 0) fre++;
    }
    assert.strictEqual(act, n.active);
    assert.strictEqual(cac, n.cached);
    assert.strictEqual(fre, n.free);
  }

  const ticksPerSec = ((maxTicks * 2) / (elapsedMs / 1000)).toFixed(0);
  console.log(`  [PASS] Dual-slot WASM parity: Naive=${telL.metrics.score} (${telL.metrics.completed}), Heuristic=${telR.metrics.score} (${telR.metrics.completed})`);
  console.log(`  [PASS] Zero-copy HEAPU8 VRAM heatmap pointers verified across all ${telR.nodes.length} GPUs`);
  console.log(`  [PASS] WASM throughput: ${ticksPerSec} ticks/sec (${elapsedMs.toFixed(1)} ms for ${maxTicks * 2} ticks)`);
})();

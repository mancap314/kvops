/* kvops — C11 WebAssembly Frontend (Play Mode + Side-by-Side Replay Arena) */
(function () {
  "use strict";

  const ACT = {
    NOOP: 0,
    SET_ROUTER: 1,
    SET_NODE_ROLE: 2,
    SET_BATCH_CAP: 3,
    SET_LOAD_SHED: 4,
    EVICT_PREFIX: 5,
    MIGRATE_HEAVIEST: 6,
    REBOOT_NODE: 7,
  };

  const ACT_NAMES = [
    "NOOP", "SET_ROUTER", "SET_NODE_ROLE", "SET_BATCH_CAP",
    "SET_LOAD_SHED", "EVICT_PREFIX", "MIGRATE_HEAVIEST", "REBOOT_NODE"
  ];

  const COLORS = {
    active: "#2dd4bf",
    cached: "#f59e0b",
    free: "#1d2532",
    unused: "#0d1117",
    crashed: "#3b1318",
  };

  let W = null;
  let api = null;
  let scenarios = [];

  /* Play Mode State */
  const play = {
    running: false,
    speed: 1,
    scenarioId: 5, /* default to full_chaos or user choice */
    seed: 42,
    history: [], /* { slo, tps, tpot } */
    recordedActions: [],
    rafId: null,
    lastFrameMs: 0,
    tickAccum: 0,
    gpuCanvases: [],
    renderedNodes: -1,
  };

  /* Replay Arena State */
  const arena = {
    running: false,
    speed: 2,
    tick: 0,
    maxTicks: 1600,
    left: null,  /* parsed replay { header, actions[], cursor } */
    right: null,
    rafId: null,
    lastFrameMs: 0,
    tickAccum: 0,
    leftCanvases: [],
    rightCanvases: [],
    renderedLeftNodes: -1,
    renderedRightNodes: -1,
  };

  const $ = (id) => document.getElementById(id);

  function fmtTime(ticks) {
    return ((ticks * 50) / 1000).toFixed(1) + "s";
  }

  function parseJsonlReplay(text) {
    const lines = text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
    const out = {
      scenario: "full_chaos",
      scenario_id: 5,
      seed: 42,
      agent: "unknown",
      actions: [],
      cursor: 0,
    };
    for (const line of lines) {
      try {
        const obj = JSON.parse(line);
        if (obj.type === "header") {
          out.scenario = obj.scenario || out.scenario;
          if (typeof obj.scenario_id === "number") out.scenario_id = obj.scenario_id;
          if (typeof obj.seed === "number") out.seed = obj.seed;
          if (obj.agent) out.agent = obj.agent;
        } else if (obj.type === "action") {
          out.actions.push({
            tick: obj.tick | 0,
            type: obj.action_id | 0,
            name: obj.action || ACT_NAMES[obj.action_id | 0] || "ACTION",
            arg0: obj.arg0 | 0,
            arg1: obj.arg1 | 0,
            reason: obj.reason || "",
          });
        }
      } catch (_) {
        /* ignore malformed line */
      }
    }
    return out;
  }

  function drawVramHeatmap(canvas, slot, nodeId, isCrashed) {
    if (!canvas || !W || !api) return;
    const ctx = canvas.getContext("2d");
    const ptr = api.blocksPtr(slot, nodeId);
    const blocks = W.HEAPU8.subarray(ptr, ptr + 256);
    const size = canvas.width;
    const cell = size / 16;

    ctx.fillStyle = isCrashed ? COLORS.crashed : COLORS.unused;
    ctx.fillRect(0, 0, size, size);

    for (let i = 0; i < 256; i++) {
      const st = blocks[i];
      if (st === 255) continue;
      if (isCrashed) {
        ctx.fillStyle = (i % 2 === 0) ? "#45141a" : "#2a0d11";
      } else if (st === 1) {
        ctx.fillStyle = COLORS.active;
      } else if (st === 2) {
        ctx.fillStyle = COLORS.cached;
      } else {
        ctx.fillStyle = COLORS.free;
      }
      const x = (i % 16) * cell;
      const y = Math.floor(i / 16) * cell;
      ctx.fillRect(x + 0.75, y + 0.75, cell - 1.5, cell - 1.5);
    }
  }

  /* ----------------------------------------------------------------------
   * Play Mode UI
   * ---------------------------------------------------------------------- */

  function initPlayEpisode() {
    play.running = false;
    $("btn-play-pause").textContent = "Play";
    play.scenarioId = parseInt($("play-scenario").value, 10) || 0;
    play.seed = parseInt($("play-seed").value, 10) || 42;
    play.history = [];
    play.recordedActions = [];
    play.tickAccum = 0;

    api.init(0, play.scenarioId, play.seed);
    const sc = scenarios[play.scenarioId];
    if (sc) $("play-scenario-desc").textContent = sc.description;

    const tel = JSON.parse(api.telemetry(0));
    rebuildPlayGpuCards(tel.nodes);
    renderPlay(tel);
  }

  function dispatchPlayAction(type, arg0, arg1, reason) {
    const telBefore = JSON.parse(api.telemetry(0));
    const ok = api.action(0, type, arg0, arg1) === 1;
    play.recordedActions.push({
      tick: telBefore.tick,
      action: ACT_NAMES[type] || "ACTION",
      action_id: type,
      arg0,
      arg1,
      ok,
      reason: reason || "human operator",
    });
    const tel = JSON.parse(api.telemetry(0));
    renderPlay(tel);
  }

  function rebuildPlayGpuCards(nodes) {
    const grid = $("play-gpu-grid");
    grid.innerHTML = "";
    play.gpuCanvases = [];
    play.renderedNodes = nodes.length;

    for (const n of nodes) {
      const card = document.createElement("div");
      card.className = "gpu-card";
      card.id = `gpu-card-${n.id}`;
      card.innerHTML = `
        <div class="gpu-header">
          <span class="gpu-title">GPU ${n.id}</span>
          <div class="badges">
            <span id="gpu-role-${n.id}" class="badge badge-role">${n.role_str}</span>
            <span id="gpu-state-${n.id}" class="badge badge-ok">${n.state_str}</span>
          </div>
        </div>
        <div class="gpu-body">
          <canvas id="gpu-vram-${n.id}" class="vram-canvas" width="128" height="128"></canvas>
          <div class="gpu-stats">
            <div class="stat-item"><span class="stat-k">Active / Cache</span><span id="gpu-kv-${n.id}" class="stat-v">0 / 0</span></div>
            <div class="stat-item"><span class="stat-k">Free Blocks</span><span id="gpu-free-${n.id}" class="stat-v">${n.total}</span></div>
            <div class="stat-item"><span class="stat-k">Prefill / Decode</span><span id="gpu-q-${n.id}" class="stat-v">0 / 0</span></div>
            <div class="stat-item"><span class="stat-k">TPOT / Util</span><span id="gpu-tpot-${n.id}" class="stat-v">0ms · 0%</span></div>
            <div class="stat-item"><span class="stat-k">Chunk Cap</span><span id="gpu-cap-${n.id}" class="stat-v">${n.chunk_cap}</span></div>
            <div class="stat-item"><span class="stat-k">OOM Preempts</span><span id="gpu-oom-${n.id}" class="stat-v">0</span></div>
          </div>
        </div>
        <div class="gpu-actions">
          <button class="btn btn-sm" data-act="role" data-node="${n.id}" data-val="0">HYB</button>
          <button class="btn btn-sm" data-act="role" data-node="${n.id}" data-val="1">PRE</button>
          <button class="btn btn-sm" data-act="role" data-node="${n.id}" data-val="2">DEC</button>
          <button class="btn btn-sm" data-act="cap" data-node="${n.id}">Cap 768</button>
          <button class="btn btn-sm" data-act="evict" data-node="${n.id}">Flush KV</button>
          <button class="btn btn-sm" data-act="migrate" data-node="${n.id}">Migrate</button>
          <button id="gpu-reboot-${n.id}" class="btn btn-sm btn-danger hidden" data-act="reboot" data-node="${n.id}">REBOOT</button>
        </div>
      `;
      grid.appendChild(card);
      play.gpuCanvases.push($(`gpu-vram-${n.id}`));
    }

    grid.onclick = (e) => {
      const btn = e.target.closest("button[data-act]");
      if (!btn) return;
      const act = btn.dataset.act;
      const nodeId = parseInt(btn.dataset.node, 10);
      if (act === "role") {
        const val = parseInt(btn.dataset.val, 10);
        dispatchPlayAction(ACT.SET_NODE_ROLE, nodeId, val, `Set GPU ${nodeId} role`);
      } else if (act === "cap") {
        const tel = JSON.parse(api.telemetry(0));
        const cur = tel.nodes[nodeId].chunk_cap;
        const next = cur <= 768 ? 1600 : 768;
        btn.textContent = next === 768 ? "Cap 1600" : "Cap 768";
        dispatchPlayAction(ACT.SET_BATCH_CAP, nodeId, next, `Set GPU ${nodeId} prefill chunk cap to ${next}`);
      } else if (act === "evict") {
        dispatchPlayAction(ACT.EVICT_PREFIX, nodeId, 0, `Flush cached prefixes on GPU ${nodeId}`);
      } else if (act === "migrate") {
        const tel = JSON.parse(api.telemetry(0));
        let bestDst = -1;
        let maxFree = -1;
        for (const n of tel.nodes) {
          if (n.id !== nodeId && n.state === 0 && n.role !== 1 && n.role !== 3) {
            const avail = n.free + n.cached;
            if (avail > maxFree) {
              maxFree = avail;
              bestDst = n.id;
            }
          }
        }
        if (bestDst >= 0) {
          dispatchPlayAction(ACT.MIGRATE_HEAVIEST, nodeId, bestDst, `Migrate heaviest KV GPU ${nodeId} -> GPU ${bestDst}`);
        }
      } else if (act === "reboot") {
        dispatchPlayAction(ACT.REBOOT_NODE, nodeId, 0, `Reboot crashed GPU ${nodeId}`);
      }
    };
  }

  function renderPlayChart() {
    const canvas = $("play-chart");
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.fillStyle = "#0a0d12";
    ctx.fillRect(0, 0, w, h);

    /* Horizontal reference lines */
    ctx.strokeStyle = "#1b2230";
    ctx.lineWidth = 1;
    for (let i = 1; i <= 3; i++) {
      const y = (h * i) / 4;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }

    const hist = play.history;
    if (hist.length < 2) return;

    const plotSeries = (getter, maxVal, color) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      for (let i = 0; i < hist.length; i++) {
        const x = (i / Math.max(1, hist.length - 1)) * (w - 8) + 4;
        const v = Math.min(maxVal, Math.max(0, getter(hist[i])));
        const y = h - 8 - (v / maxVal) * (h - 16);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    };

    plotSeries((p) => p.slo, 100, "#22c55e");
    plotSeries((p) => p.tps, 900, "#38bdf8");
    plotSeries((p) => p.tpot, 250, "#f59e0b");
  }

  function renderPlay(tel) {
    const m = tel.metrics;
    $("play-clock").textContent = `t = ${fmtTime(tel.tick)} / ${fmtTime(tel.max_ticks)}${tel.done ? " (COMPLETE)" : ""}`;
    $("play-progress").style.width = `${Math.min(100, (tel.tick / Math.max(1, tel.max_ticks)) * 100)}%`;

    const scoreEl = $("kpi-score");
    scoreEl.textContent = m.score.toFixed(1);
    scoreEl.className = "kpi-value " + (m.score >= 750 ? "val-ok" : m.score >= 450 ? "val-warn" : "val-crit");
    $("kpi-actions").textContent = `${m.actions_taken} actions`;

    const sloEl = $("kpi-slo");
    sloEl.textContent = `${m.slo_pct.toFixed(1)}%`;
    sloEl.className = "kpi-value " + (m.slo_pct >= 90 ? "val-ok" : m.slo_pct >= 65 ? "val-warn" : "val-crit");
    $("kpi-comp").textContent = `${m.completed} done / ${m.dropped} drop`;

    $("kpi-ttft").textContent = `${Math.round(m.p95_ttft_ms)}ms`;
    $("kpi-ttft-avg").textContent = `avg ${Math.round(m.avg_ttft_ms)}ms`;

    const tpotEl = $("kpi-tpot");
    tpotEl.textContent = `${Math.round(m.p95_tpot_ms)}ms`;
    tpotEl.className = "kpi-value " + (m.p95_tpot_ms <= 55 ? "val-ok" : m.p95_tpot_ms <= 120 ? "val-warn" : "val-crit");
    $("kpi-tpot-avg").textContent = `avg ${Math.round(m.avg_tpot_ms)}ms`;

    $("kpi-prefix").textContent = `${m.prefix_hit_pct.toFixed(1)}%`;
    $("kpi-queue").textContent = `${m.queued} queued`;

    $("kpi-tps").textContent = `${Math.round(m.throughput_tok_s)} tok/s`;
    $("kpi-cost").textContent = `$${m.cost_per_1m_out_usd.toFixed(2)} / 1M out`;

    const preEl = $("kpi-preempt");
    preEl.textContent = String(m.preemptions);
    preEl.className = "kpi-value " + (m.preemptions === 0 ? "val-ok" : m.preemptions < 25 ? "val-warn" : "val-crit");
    $("kpi-nvlink").textContent = tel.nvlink_congested ? "NVLink: CONGESTED" : "NVLink: OK";
    $("kpi-nvlink").style.color = tel.nvlink_congested ? "#f59e0b" : "";

    /* Sync router & load shed button highlights */
    document.querySelectorAll("#router-group .seg-btn").forEach((b) => {
      b.classList.toggle("active", parseInt(b.dataset.router, 10) === tel.router);
    });
    document.querySelectorAll("#shed-group .seg-btn").forEach((b) => {
      const s = parseInt(b.dataset.shed, 10);
      b.classList.toggle("active", s === tel.shed && s === 0);
      b.classList.toggle("warn-active", s === tel.shed && s > 0);
    });

    /* Update GPU cards + zero-copy VRAM heatmaps */
    for (const n of tel.nodes) {
      const card = $(`gpu-card-${n.id}`);
      if (!card) continue;
      card.classList.toggle("state-crashed", n.state === 2);
      card.classList.toggle("state-throttled", n.state === 1);

      $(`gpu-role-${n.id}`).textContent = n.role_str;
      const stEl = $(`gpu-state-${n.id}`);
      stEl.textContent = n.state === 3 ? `REBOOT ${(n.reboot_left * 0.05).toFixed(1)}s` : n.state_str;
      stEl.className = "badge " + (n.state === 0 ? "badge-ok" : n.state === 2 ? "badge-crit" : "badge-warn");

      $(`gpu-kv-${n.id}`).textContent = `${n.active} / ${n.cached}`;
      $(`gpu-free-${n.id}`).textContent = `${n.free} / ${n.total}`;
      $(`gpu-q-${n.id}`).textContent = `${n.prefill_reqs} / ${n.decode_reqs}`;
      $(`gpu-tpot-${n.id}`).textContent = `${n.tpot_ms.toFixed(0)}ms · ${n.util_pct.toFixed(0)}%`;
      $(`gpu-cap-${n.id}`).textContent = `${n.chunk_cap}`;
      $(`gpu-oom-${n.id}`).textContent = `${n.ooms}`;

      const rb = $(`gpu-reboot-${n.id}`);
      rb.classList.toggle("hidden", n.state !== 2);

      drawVramHeatmap(play.gpuCanvases[n.id], 0, n.id, n.state === 2);
    }

    /* Events feed */
    const feed = $("play-events");
    feed.innerHTML = "";
    for (let i = tel.events.length - 1; i >= 0; i--) {
      const ev = tel.events[i];
      const row = document.createElement("div");
      row.className = `ev-row ev-sev-${ev.severity}`;
      row.innerHTML = `<span class="ev-tick">[${fmtTime(ev.tick)}]</span><span>${escapeHtml(ev.msg)}</span>`;
      feed.appendChild(row);
    }

    renderPlayChart();
  }

  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  function exportPlayReplay() {
    const tel = JSON.parse(api.telemetry(0));
    const lines = [];
    lines.push(JSON.stringify({
      type: "header",
      version: 1,
      scenario: tel.scenario,
      scenario_id: tel.scenario_id,
      seed: tel.seed,
      agent: "human-web-operator",
    }));
    for (const a of play.recordedActions) {
      lines.push(JSON.stringify({ type: "action", ...a }));
    }
    const m = tel.metrics;
    lines.push(JSON.stringify({
      type: "summary",
      ticks: tel.tick,
      score: Number(m.score.toFixed(2)),
      slo_pct: Number(m.slo_pct.toFixed(2)),
      completed: m.completed,
      dropped: m.dropped,
      timed_out: m.timed_out,
      preemptions: m.preemptions,
      p95_ttft_ms: Number(m.p95_ttft_ms.toFixed(1)),
      p95_tpot_ms: Number(m.p95_tpot_ms.toFixed(1)),
      prefix_hit_pct: Number(m.prefix_hit_pct.toFixed(2)),
      throughput_tok_s: Number(m.throughput_tok_s.toFixed(2)),
      cost_per_1m_out_usd: Number(m.cost_per_1m_out_usd.toFixed(2)),
    }));
    const blob = new Blob([lines.join("\n") + "\n"], { type: "application/x-ndjson" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `kvops_${tel.scenario}_seed${tel.seed}_human.jsonl`;
    a.click();
    URL.revokeObjectURL(url);
  }

  /* ----------------------------------------------------------------------
   * Replay Arena (Side-by-Side Slot 0 vs Slot 1)
   * ---------------------------------------------------------------------- */

  async function loadBuiltinMatchup(spec) {
    arena.running = false;
    $("btn-arena-play").textContent = "Play";
    const parts = spec.split(":");
    const slug = parts[0];
    const leftKey = parts[1] || "naive";
    const rightKey = parts[2] || "heuristic";
    try {
      const [rL, rR] = await Promise.all([
        fetch(`replays/${slug}_${leftKey}.jsonl`).then((r) => r.text()),
        fetch(`replays/${slug}_${rightKey}.jsonl`).then((r) => r.text()),
      ]);
      arena.left = parseJsonlReplay(rL);
      arena.right = parseJsonlReplay(rR);
      resetArenaToTick(0);
    } catch (err) {
      console.error("Failed loading bundled replays:", err);
    }
  }

  function applyActionsUpTo(slot, rep, targetTick) {
    while (rep.cursor < rep.actions.length && rep.actions[rep.cursor].tick <= targetTick) {
      const a = rep.actions[rep.cursor];
      api.action(slot, a.type, a.arg0, a.arg1);
      rep.cursor++;
    }
  }

  function resetArenaToTick(targetTick) {
    if (!arena.left || !arena.right) return;
    api.init(0, arena.left.scenario_id, arena.left.seed);
    api.init(1, arena.right.scenario_id, arena.right.seed);
    arena.left.cursor = 0;
    arena.right.cursor = 0;
    applyActionsUpTo(0, arena.left, 0);
    applyActionsUpTo(1, arena.right, 0);

    const t0 = JSON.parse(api.telemetry(0));
    arena.maxTicks = t0.max_ticks;
    $("arena-scrubber").max = String(arena.maxTicks);
    $("arena-max-clock").textContent = fmtTime(arena.maxTicks);

    const clamped = Math.max(0, Math.min(arena.maxTicks, targetTick));
    for (let t = 1; t <= clamped; t++) {
      api.step(0, 1);
      applyActionsUpTo(0, arena.left, t);
      api.step(1, 1);
      applyActionsUpTo(1, arena.right, t);
    }
    arena.tick = clamped;
    renderArena();
  }

  function stepArenaTicks(n) {
    if (!arena.left || !arena.right) return;
    for (let i = 0; i < n && arena.tick < arena.maxTicks; i++) {
      arena.tick++;
      api.step(0, 1);
      applyActionsUpTo(0, arena.left, arena.tick);
      api.step(1, 1);
      applyActionsUpTo(1, arena.right, arena.tick);
    }
    if (arena.tick >= arena.maxTicks) {
      arena.running = false;
      $("btn-arena-play").textContent = "Play";
    }
    renderArena();
  }

  function renderArenaSide(prefix, slot, rep, tel, canvasesRef) {
    const m = tel.metrics;
    $(`${prefix}-name`).textContent = rep.agent;
    $(`${prefix}-policy`).textContent = `${tel.router_str} · ${tel.shed_str} · ${m.actions_taken} actions`;
    const scEl = $(`${prefix}-score`);
    scEl.textContent = m.score.toFixed(1);
    scEl.className = "arena-score " + (m.score >= 700 ? "val-ok" : m.score >= 400 ? "val-warn" : "val-crit");

    $(`${prefix}-kpis`).innerHTML = `
      <div class="kpi-card"><div class="kpi-title">SLO</div><div class="kpi-value ${m.slo_pct >= 85 ? "val-ok" : "val-crit"}" style="font-size:16px">${m.slo_pct.toFixed(1)}%</div></div>
      <div class="kpi-card"><div class="kpi-title">P95 TPOT</div><div class="kpi-value" style="font-size:16px">${Math.round(m.p95_tpot_ms)}ms</div></div>
      <div class="kpi-card"><div class="kpi-title">Prefix Hit</div><div class="kpi-value" style="font-size:16px">${m.prefix_hit_pct.toFixed(1)}%</div></div>
      <div class="kpi-card"><div class="kpi-title">Preempts</div><div class="kpi-value ${m.preemptions === 0 ? "val-ok" : "val-crit"}" style="font-size:16px">${m.preemptions}</div></div>
    `;

    const grid = $(`${prefix}-gpus`);
    if (canvasesRef.length !== tel.nodes.length) {
      grid.innerHTML = "";
      canvasesRef.length = 0;
      for (const n of tel.nodes) {
        const div = document.createElement("div");
        div.className = "mini-gpu";
        div.innerHTML = `
          <div>GPU ${n.id} <span id="${prefix}-r-${n.id}" style="color:var(--accent-info)">${n.role_str.slice(0, 3)}</span></div>
          <canvas id="${prefix}-c-${n.id}" class="mini-vram" width="80" height="80"></canvas>
          <div id="${prefix}-s-${n.id}" style="color:var(--text-secondary)">${n.state_str}</div>
        `;
        grid.appendChild(div);
        canvasesRef.push($(`${prefix}-c-${n.id}`));
      }
    }

    for (const n of tel.nodes) {
      $(`${prefix}-r-${n.id}`).textContent = n.role_str.slice(0, 3);
      const st = $(`${prefix}-s-${n.id}`);
      st.textContent = n.state === 2 ? "CRASHED" : `${n.active}/${n.total} KV`;
      st.style.color = n.state === 2 ? "#ef4444" : "#95a2b8";
      drawVramHeatmap(canvasesRef[n.id], slot, n.id, n.state === 2);
    }

    /* Show operator rationale log up to current tick */
    const log = $(`${prefix}-log`);
    log.innerHTML = "";
    const recentActions = rep.actions.filter((a) => a.tick <= tel.tick).slice(-8).reverse();
    if (recentActions.length === 0) {
      const row = document.createElement("div");
      row.className = "ev-row ev-sev-0";
      row.textContent = "(No operator actions taken — running on default config)";
      log.appendChild(row);
    } else {
      for (const a of recentActions) {
        const row = document.createElement("div");
        row.className = "ev-row ev-sev-0";
        row.innerHTML = `<span class="ev-tick">[${fmtTime(a.tick)}]</span><span style="color:var(--kv-active)">${escapeHtml(a.name)}</span><span>${escapeHtml(a.reason)}</span>`;
        log.appendChild(row);
      }
    }
  }

  function renderArena() {
    if (!arena.left || !arena.right) return;
    const telL = JSON.parse(api.telemetry(0));
    const telR = JSON.parse(api.telemetry(1));

    $("arena-clock").textContent = `t = ${fmtTime(arena.tick)}`;
    $("arena-scrubber").value = String(arena.tick);

    const delta = telR.metrics.score - telL.metrics.score;
    const dEl = $("arena-delta");
    dEl.textContent = `Right vs Left: ${delta >= 0 ? "+" : ""}${delta.toFixed(1)} pts`;
    dEl.style.color = delta >= 0 ? "#22c55e" : "#ef4444";

    renderArenaSide("left", 0, arena.left, telL, arena.leftCanvases);
    renderArenaSide("right", 1, arena.right, telR, arena.rightCanvases);
  }

  /* ----------------------------------------------------------------------
   * Animation Loop (20 Hz sim ticks at 1x speed)
   * ---------------------------------------------------------------------- */

  function frameLoop(nowMs) {
    if (play.running) {
      const dt = Math.min(0.1, (nowMs - play.lastFrameMs) / 1000);
      play.lastFrameMs = nowMs;
      play.tickAccum += dt * 20 * play.speed;
      const steps = Math.floor(play.tickAccum);
      if (steps > 0) {
        play.tickAccum -= steps;
        api.step(0, steps);
        const tel = JSON.parse(api.telemetry(0));
        play.history.push({
          slo: tel.metrics.slo_pct,
          tps: tel.metrics.throughput_tok_s,
          tpot: tel.metrics.p95_tpot_ms,
        });
        if (play.history.length > 180) play.history.shift();
        if (tel.done) {
          play.running = false;
          $("btn-play-pause").textContent = "Play";
        }
        renderPlay(tel);
      }
    }

    if (arena.running) {
      const dt = Math.min(0.1, (nowMs - arena.lastFrameMs) / 1000);
      arena.lastFrameMs = nowMs;
      arena.tickAccum += dt * 20 * arena.speed;
      const steps = Math.floor(arena.tickAccum);
      if (steps > 0) {
        arena.tickAccum -= steps;
        stepArenaTicks(steps);
      }
    }

    requestAnimationFrame(frameLoop);
  }

  /* ----------------------------------------------------------------------
   * Wiring & Boot
   * ---------------------------------------------------------------------- */

  function wireControls() {
    $("tab-play").onclick = () => {
      arena.running = false;
      $("btn-arena-play").textContent = "Play";
      $("tab-play").classList.add("active");
      $("tab-play").setAttribute("aria-selected", "true");
      $("tab-arena").classList.remove("active");
      $("tab-arena").setAttribute("aria-selected", "false");
      $("view-play").classList.remove("hidden");
      $("view-arena").classList.add("hidden");
      initPlayEpisode();
    };

    $("tab-arena").onclick = () => {
      play.running = false;
      $("btn-play-pause").textContent = "Play";
      $("tab-arena").classList.add("active");
      $("tab-arena").setAttribute("aria-selected", "true");
      $("tab-play").classList.remove("active");
      $("tab-play").setAttribute("aria-selected", "false");
      $("view-arena").classList.remove("hidden");
      $("view-play").classList.add("hidden");
      if (!arena.left) {
        loadBuiltinMatchup($("arena-matchup").value);
      } else {
        resetArenaToTick(arena.tick);
      }
    };

    $("play-scenario").onchange = initPlayEpisode;
    $("btn-reset").onclick = initPlayEpisode;

    $("btn-play-pause").onclick = () => {
      const tel = JSON.parse(api.telemetry(0));
      if (tel.done) initPlayEpisode();
      play.running = !play.running;
      play.lastFrameMs = performance.now();
      $("btn-play-pause").textContent = play.running ? "Pause" : "Play";
    };

    $("btn-step").onclick = () => {
      api.step(0, 20);
      const tel = JSON.parse(api.telemetry(0));
      play.history.push({
        slo: tel.metrics.slo_pct,
        tps: tel.metrics.throughput_tok_s,
        tpot: tel.metrics.p95_tpot_ms,
      });
      renderPlay(tel);
    };

    $("btn-export-replay").onclick = exportPlayReplay;

    document.querySelectorAll("#speed-group .seg-btn").forEach((b) => {
      b.onclick = () => {
        play.speed = parseInt(b.dataset.speed, 10);
        document.querySelectorAll("#speed-group .seg-btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
      };
    });

    document.querySelectorAll("#router-group .seg-btn").forEach((b) => {
      b.onclick = () => {
        const r = parseInt(b.dataset.router, 10);
        dispatchPlayAction(ACT.SET_ROUTER, r, 0, `Switch router policy to ${b.textContent}`);
      };
    });

    document.querySelectorAll("#shed-group .seg-btn").forEach((b) => {
      b.onclick = () => {
        const s = parseInt(b.dataset.shed, 10);
        dispatchPlayAction(ACT.SET_LOAD_SHED, s, 0, `Set load shedding to ${b.textContent}`);
      };
    });

    /* Arena controls */
    $("arena-matchup").onchange = (e) => loadBuiltinMatchup(e.target.value);

    $("btn-arena-play").onclick = () => {
      if (arena.tick >= arena.maxTicks) resetArenaToTick(0);
      arena.running = !arena.running;
      arena.lastFrameMs = performance.now();
      $("btn-arena-play").textContent = arena.running ? "Pause" : "Play";
    };

    $("btn-arena-reset").onclick = () => {
      arena.running = false;
      $("btn-arena-play").textContent = "Play";
      resetArenaToTick(0);
    };

    document.querySelectorAll("#arena-speed-group .seg-btn").forEach((b) => {
      b.onclick = () => {
        arena.speed = parseInt(b.dataset.speed, 10);
        document.querySelectorAll("#arena-speed-group .seg-btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
      };
    });

    $("arena-scrubber").oninput = (e) => {
      arena.running = false;
      $("btn-arena-play").textContent = "Play";
      resetArenaToTick(parseInt(e.target.value, 10));
    };

    $("file-left").onchange = async (e) => {
      const f = e.target.files[0];
      if (!f) return;
      arena.left = parseJsonlReplay(await f.text());
      resetArenaToTick(0);
    };

    $("file-right").onchange = async (e) => {
      const f = e.target.files[0];
      if (!f) return;
      arena.right = parseJsonlReplay(await f.text());
      resetArenaToTick(0);
    };
  }

  async function boot() {
    W = await KvopsWasm();
    api = {
      init: W.cwrap("kvops_wasm_init", null, ["number", "number", "number"]),
      step: W.cwrap("kvops_wasm_step", null, ["number", "number"]),
      action: W.cwrap("kvops_wasm_action", "number", ["number", "number", "number", "number"]),
      blocksPtr: W.cwrap("kvops_wasm_blocks_ptr", "number", ["number", "number"]),
      telemetry: W.cwrap("kvops_wasm_telemetry_json", "string", ["number"]),
      scenarios: W.cwrap("kvops_wasm_scenarios_json", "string", []),
    };

    scenarios = JSON.parse(api.scenarios());
    const sel = $("play-scenario");
    for (const sc of scenarios) {
      const opt = document.createElement("option");
      opt.value = String(sc.id);
      opt.textContent = `[${sc.id}] ${sc.slug} — ${sc.title} (${sc.gpus} GPUs)`;
      if (sc.slug === "pd_interference") opt.selected = true;
      sel.appendChild(opt);
    }

    $("wasm-status").textContent = "C11 WASM Ready · 0-Copy VRAM";
    wireControls();
    initPlayEpisode();
    requestAnimationFrame(frameLoop);
  }

  boot().catch((err) => {
    $("wasm-status").textContent = "WASM Load Error";
    $("wasm-status").style.color = "#ef4444";
    console.error(err);
  });
})();

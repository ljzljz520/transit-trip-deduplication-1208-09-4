/* 路网训练台前端控制台（原生 JS，无构建依赖）。 */
(function () {
  "use strict";

  const $ = (sel, root) => (root || document).querySelector(sel);
  const $$ = (sel, root) => Array.from((root || document).querySelectorAll(sel));

  function esc(v) {
    if (v === null || v === undefined) return "";
    return String(v)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }
  function fmt(n, digits) {
    if (n === null || n === undefined || Number.isNaN(Number(n))) return "–";
    return Number(n).toFixed(digits === undefined ? 6 : digits);
  }
  function fmtInt(n) {
    if (n === null || n === undefined) return "–";
    return Number(n).toLocaleString("zh-CN");
  }
  function pct(n) { return (Number(n) * 100).toFixed(1) + "%"; }

  let toastTimer = null;
  function toast(msg, isErr) {
    let el = $(".toast");
    if (!el) { el = document.createElement("div"); el.className = "toast"; document.body.appendChild(el); }
    el.textContent = msg;
    el.classList.toggle("err", !!isErr);
    el.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove("show"), 3200);
  }

  async function api(path, options) {
    const resp = await fetch(path, options || {});
    let payload = null;
    try { payload = await resp.json(); } catch (e) { /* 非 JSON */ }
    if (!resp.ok || (payload && payload.error)) {
      throw new Error((payload && payload.error) || ("HTTP " + resp.status));
    }
    return payload;
  }

  function setBadge(el, state, text) {
    el.className = "badge " + state;
    el.textContent = text;
  }

  /* ---------------- Tabs ---------------- */
  $$(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      $$(".tab").forEach((b) => b.classList.remove("active"));
      $$(".panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $("#tab-" + btn.dataset.tab).classList.add("active");
    });
  });

  /* ---------------- 车次总览 ---------------- */
  function statusTag(status) {
    const s = (status || "").toLowerCase();
    if (s === "extra") return '<span class="tag extra">加班车</span>';
    if (s === "discovered") return '<span class="tag discovered">事件发现</span>';
    return '<span class="tag real">计划真车</span>';
  }

  async function loadOverview() {
    try {
      const data = await api("/api/overview");
      $("#stat-raw").textContent = fmtInt(data.raw_count);
      $("#stat-unique").textContent = fmtInt(data.unique_count);
      $("#stat-dup").textContent = fmtInt(data.duplicate_count);
      $("#stat-cap").textContent = fmtInt(data.capacity_total);
      const tbody = $("#trip-tbody");
      if (!data.trips.length) {
        tbody.innerHTML = '<tr><td colspan="10" class="muted">暂无车次</td></tr>';
        return;
      }
      tbody.innerHTML = data.trips.map((t) => `
        <tr class="trip-row" data-train="${esc(t.train_no)}" data-time="${esc(t.depart_time)}">
          <td><b>${esc(t.train_no)}</b></td>
          <td class="mono">${esc(t.depart_time)}</td>
          <td class="mono">${esc(t.line_id)}</td>
          <td>${statusTag(t.status)}</td>
          <td class="num">${fmtInt(t.capacity)}</td>
          <td class="mono">${esc(t.stops.join(" → "))}</td>
          <td class="num">${t.edge_count}</td>
          <td class="num">${t.sample_count}</td>
          <td class="num">${t.push_copy_count}</td>
          <td><button class="btn" style="padding:5px 10px;font-size:12px">点开详情</button></td>
        </tr>`).join("");
    } catch (e) {
      $("#trip-tbody").innerHTML =
        `<tr><td colspan="10" class="muted">总览加载失败：${esc(e.message)}</td></tr>`;
    }
  }

  $("#trip-table").addEventListener("click", (ev) => {
    const row = ev.target.closest(".trip-row");
    if (row) openTrip(row.dataset.train, row.dataset.time);
  });

  $("#btn-query").addEventListener("click", () => {
    const train = $("#q-train").value.trim();
    const time = $("#q-time").value.trim();
    if (!train) { toast("请输入车次号", true); return; }
    openTrip(train, time || null);
  });
  $("#btn-reset-query").addEventListener("click", () => {
    $("#q-train").value = "";
    $("#q-time").value = "";
    $("#trip-detail").innerHTML = "";
    $$(".trip-row").forEach((r) => r.classList.remove("selected"));
    loadOverview();
    window.scrollTo({ top: 0, behavior: "smooth" });
  });

  function copyChips(copies) {
    if (!copies || !copies.length) return '<span class="muted">无副本（唯一推送）</span>';
    return '<div class="copy-list">' + copies.map((c) => `
      <span class="copy-chip region-${esc(c.region)}" title="raw_id=${esc(c.raw_id)}｜push_seq=${esc(c.push_seq)}｜${esc(c.received_at || "")}">
        ${esc(c.raw_id)}@${esc(c.region)}#${esc(c.push_seq)}
      </span>`).join("") + "</div>";
  }

  function renderTripDetail(data) {
    const host = $("#trip-detail");
    if (!data.match_count) {
      host.innerHTML = `<div class="detail-card"><h3>未找到匹配车次</h3>
        <p class="hint">查询：${esc(data.query.train_no)} ${esc(data.query.depart_time || "（任意时刻）")}。
        提示：同车次号不同时刻是不同 Trip，需带时刻精确反查。</p></div>`;
      return;
    }
    host.innerHTML = data.trips.map((t, ti) => {
      const chain = t.stops.map((s, i) =>
        (i ? '<span class="stop-arrow">→</span>' : "") + `<span class="stop-chip">${esc(s)}</span>`
      ).join("");
      const edges = t.edges.map((e, ei) => {
        const contributors = e.contributors.map((c) => `
          <tr>
            <td class="mono">${esc(c.sample_id)}</td>
            <td class="mono">${esc(c.event_uid)}</td>
            <td>${esc(c.station_id)}<span class="muted"> / k${c.stop_index} / ${esc(c.kind)}</span></td>
            <td class="num">${c.passengers}</td>
            <td><span class="ver-chip ${c.attribution_version > 1 ? "v2" : ""}">v${c.attribution_version}${c.correction_id ? " · " + esc(c.correction_id) : ""}</span></td>
            <td>${copyChips(c.copies)}</td>
          </tr>`).join("");
        return `
        <div class="edge-block ${ti === 0 && ei === 0 ? "open" : ""}">
          <div class="edge-head" data-edge-toggle>
            <span class="edge-caret">▶</span>
            <span class="edge-id">${esc(e.edge_id)}</span>
            <span class="edge-meta">${esc(e.from_station)} → ${esc(e.to_station)} ｜
              贡献样本 <b>${e.contributor_count}</b> ｜ 客流合计 <b>${e.passenger_sum}</b></span>
          </div>
          <div class="edge-body">
            <div class="table-wrap">
              <table class="data-table contrib-table">
                <thead><tr><th>规范样本</th><th>事件 UID</th><th>站位/类型</th><th>人数</th><th>归属版本</th><th>推送副本追溯</th></tr></thead>
                <tbody>${contributors || '<tr><td colspan="6" class="muted">该边暂无训练样本</td></tr>'}</tbody>
              </table>
            </div>
          </div>
        </div>`;
      }).join("");
      return `
      <div class="detail-card">
        <div class="detail-head">
          <h3>${esc(t.train_no)} <span class="mono">${esc(t.depart_time)}</span></h3>
          ${statusTag(t.status)}
          <span class="badge info">${esc(t.line_id)} · ${esc(t.service_day)}</span>
          <span class="badge pass">${t.edges.length} 条边全部进训练</span>
        </div>
        <div class="kv-grid">
          <div class="kv"><b>行程 ID</b><span class="mono">${esc(t.trip_id)}</span></div>
          <div class="kv"><b>班次名称</b>${esc(t.name || "–")}</div>
          <div class="kv"><b>核定运力</b>${fmtInt(t.capacity)} 人</div>
          <div class="kv"><b>规范样本数</b>${t.canonical_sample_count}</div>
          <div class="kv"><b>推送副本总数</b>${t.push_copy_count}</div>
          <div class="kv"><b>客流合计</b>${t.passenger_sum}</div>
          <div class="kv"><b>副本覆盖分区</b>${(t.regions || []).map(esc).join(" / ") || "–"}</div>
        </div>
        <div class="stop-chain">${chain}</div>
        ${edges}
      </div>`;
    }).join("");
    $$(".edge-head", host).forEach((head) => {
      head.addEventListener("click", () => head.parentElement.classList.toggle("open"));
    });
    $$(".trip-row").forEach((r) => r.classList.remove("selected"));
    const sel = $(`.trip-row[data-train="${CSS.escape(data.query.train_no)}"][data-time="${CSS.escape(data.query.depart_time || "")}"]`);
    if (sel) sel.classList.add("selected");
    host.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  async function openTrip(train, time) {
    $("#trip-detail").innerHTML =
      '<div class="detail-card"><p class="muted"><span class="spinner"></span>正在反查 ' +
      esc(train) + " " + esc(time || "") + " 的入训边…</p></div>";
    try {
      const q = new URLSearchParams({ train });
      if (time) q.set("time", time);
      renderTripDetail(await api("/api/trip?" + q.toString()));
    } catch (e) {
      $("#trip-detail").innerHTML =
        `<div class="detail-card"><p class="fail-banner">详情加载失败：${esc(e.message)}</p></div>`;
      toast(e.message, true);
    }
  }

  /* ---------------- 判准 A 等价 ---------------- */
  $("#btn-equiv").addEventListener("click", async (ev) => {
    const btn = ev.currentTarget;
    btn.disabled = true;
    setBadge($("#equiv-badge"), "idle", "运行中…");
    $("#equiv-result").innerHTML = '<p class="muted"><span class="spinner"></span>正在运行单进程基准与双分区分区训练…</p>';
    try {
      const d = await api("/api/equivalence");
      setBadge($("#equiv-badge"), d.passed ? "pass" : "fail", d.passed ? "通过 ✅" : "未通过 ❌");
      $("#equiv-meta").textContent = `容差 ${d.tolerance}｜最大逐站偏差 ${fmt(d.metrics.max_abs_diff, 10)}`;
      const rows = Object.keys(d.station_diffs).sort().map((s) => {
        const diff = d.station_diffs[s];
        const ratio = Math.min(1, diff / d.tolerance);
        return `<tr>
          <td><b>${esc(s)}</b></td>
          <td class="num mono">${fmt(d.preds_base[s], 8)}</td>
          <td class="num mono">${fmt(d.preds_part[s], 8)}</td>
          <td class="num mono">${fmt(diff, 10)}</td>
          <td><div class="diff-bar"><i class="${diff > d.tolerance / 2 ? "near" : ""}" style="width:${(ratio * 100).toFixed(1)}%"></i></div></td>
          <td>${diff <= d.tolerance ? '<span class="tag real">达标</span>' : '<span class="tag extra">超标</span>'}</td>
        </tr>`;
      }).join("");
      const ps = d.partition_stats || {};
      $("#equiv-result").innerHTML = `
        <div class="${d.passed ? "pass-banner" : "fail-banner"}">
          ${d.passed ? "✅ 判准 A 通过：双分区 + 跨区重送与单进程集中 3 步逐站预测完全一致（实测最大偏差 " + fmt(d.metrics.max_abs_diff, 3) + "）"
                    : "❌ 判准 A 未通过，见下表偏差"}
        </div>
        <div class="metric-grid">
          <div class="metric"><div class="m-label">最大逐站偏差</div><div class="m-value ${d.metrics.max_abs_diff <= d.tolerance ? "good" : "bad"}">${fmt(d.metrics.max_abs_diff, 6)}</div></div>
          <div class="metric"><div class="m-label">封顶容差</div><div class="m-value">${d.tolerance}</div></div>
          <div class="metric"><div class="m-label">规范样本总数</div><div class="m-value">${fmtInt(d.metrics.canonical_total ?? ps.canonical_total)}</div></div>
          <div class="metric"><div class="m-label">跨区重复键</div><div class="m-value">${fmtInt(ps.cross_partition_duplicate_keys ?? "–")}</div></div>
        </div>
        <div class="table-wrap">
          <table class="data-table">
            <thead><tr><th>实体站</th><th>单进程基准预测</th><th>双分区预测</th><th>绝对偏差</th><th>相对容差</th><th>判定</th></tr></thead>
            <tbody>${rows}</tbody>
          </table>
        </div>
        <p class="hint" style="margin-top:10px">${esc(d.detail || "")}</p>`;
    } catch (e) {
      setBadge($("#equiv-badge"), "fail", "运行失败");
      $("#equiv-result").innerHTML = `<p class="fail-banner">${esc(e.message)}</p>`;
    } finally {
      btn.disabled = false;
    }
  });

  /* ---------------- 顺序试训 ---------------- */
  $("#btn-order-overview").addEventListener("click", async (ev) => {
    const btn = ev.currentTarget;
    btn.disabled = true;
    $("#order-overview").innerHTML = '<p class="muted"><span class="spinner"></span>四种顺序试训中…</p>';
    try {
      const d = await api("/api/order");
      const rows = Object.entries(d.per_order_max_diff).map(([name, v]) => `
        <tr><td><b>${esc(name)}</b></td><td class="num mono">${fmt(v, 12)}</td>
        <td>${v <= 1e-12 ? '<span class="tag real">与基准一致</span>' : '<span class="tag extra">有偏差</span>'}</td></tr>`).join("");
      $("#order-overview").innerHTML = `
        <div class="${d.passed ? "pass-banner" : "fail-banner"}">${d.passed ? "✅ 四种回传顺序结果逐站一致" : "❌ 顺序敏感性异常"}</div>
        <div class="table-wrap"><table class="data-table">
          <thead><tr><th>回传顺序</th><th>相对原始基准最大逐站偏差</th><th>结论</th></tr></thead>
          <tbody>${rows}</tbody></table></div>
        <p class="hint" style="margin-top:8px">${esc(d.detail || "")}</p>`;
      $("#order-buttons").style.display = "flex";
    } catch (e) {
      $("#order-overview").innerHTML = `<p class="fail-banner">${esc(e.message)}</p>`;
    } finally {
      btn.disabled = false;
    }
  });

  $$("#order-buttons .btn").forEach((b) => {
    b.addEventListener("click", async () => {
      $$("#order-buttons .btn").forEach((x) => x.disabled = true);
      $("#order-result").innerHTML = '<p class="muted"><span class="spinner"></span>按该顺序重新导入并训练…</p>';
      try {
        const d = await api("/api/order?mode=" + encodeURIComponent(b.dataset.order));
        const rows = Object.keys(d.predictions).sort().map((s) => `
          <tr><td><b>${esc(s)}</b></td><td class="num mono">${fmt(d.predictions[s], 8)}</td>
          <td class="num mono">${fmt(d.station_diffs[s], 10)}</td></tr>`).join("");
        $("#order-result").innerHTML = `
          <div class="pass-banner">「${esc(d.label)}」重训完成，相对原始基准最大偏差 <b>${fmt(d.max_diff_vs_reference, 12)}</b></div>
          <div class="table-wrap"><table class="data-table">
            <thead><tr><th>实体站</th><th>该顺序下预测</th><th>对原始顺序偏差</th></tr></thead>
            <tbody>${rows}</tbody></table></div>`;
      } catch (e) {
        $("#order-result").innerHTML = `<p class="fail-banner">${esc(e.message)}</p>`;
        toast(e.message, true);
      } finally {
        $$("#order-buttons .btn").forEach((x) => x.disabled = false);
      }
    });
  });

  /* ---------------- 检查点 ---------------- */
  function renderCheckpoint(d) {
    const v = d.ck_verify || {};
    const stepRows = (v.step_weight_max_diffs || []).map((diff, i) => `
      <tr><td>第 ${i + 1} 步后权重</td><td class="num mono">${fmt(diff, 12)}</td>
      <td>${diff <= 1e-9 ? '<span class="tag real">重放一致</span>' : '<span class="tag extra">不一致</span>'}</td></tr>`).join("");

    const evalRows = Object.entries(d.eval_ids || {}).map(([sid, eid]) => `
      <tr><td><b>${esc(sid)}</b></td><td class="mono">${esc(eid)}</td></tr>`).join("");

    const verRows = (d.version_table || []).map((r) => {
      const retained = d.applied && ["R1", "R2"].includes(r.station_id) && r.version === 1;
      const newVer = d.applied && ["Q1", "Q2", "Q3"].includes(r.station_id) && r.version === 2;
      return `<tr>
        <td><b>${esc(r.station_id)}</b></td>
        <td>v${r.version} ${retained ? '<span class="tag real">沿用原发布</span>' : ""}${newVer ? '<span class="tag extra">取到新版本</span>' : ""}</td>
        <td class="mono">${esc(r.eval_id)}</td>
        <td class="num mono">${fmt(r.prediction, 8)}</td>
        <td class="mono">${esc(r.revision)}</td>
      </tr>`;
    }).join("");

    let appliedHtml = "";
    if (d.applied) {
      const c = d.correction || {};
      const items = (c.items || []).map((it) => `
        <div class="corr-item">
          <div><b>样本 ${esc(it.sample_id)}</b>（指纹 ${esc(it.fp || "")}，站 ${esc(it.station_id)}，${it.passengers} 人）
            → 更正单 ${esc(c.correction_id)}，版本 v${esc(it.old_version)} → v${esc(it.new_version)}</div>
          <div class="arrow-flow" style="margin-top:4px">
            <span class="old">${esc((it.old_trip_key || []).join(" / "))} · ${esc(it.old_edge_id)}</span>
            → <span class="new">${esc((it.new_trip_key || []).join(" / "))} · ${esc(it.new_edge_id)}</span>
          </div>
        </div>`).join("");

      const histRows = Object.entries(d.hist_vs_current_diffs || {}).sort().map(([s, diff]) => `
        <tr><td><b>${esc(s)}</b></td><td class="num mono">${fmt(d.initial_predictions[s], 8)}</td>
        <td class="num mono">${fmt(diff, 6)}</td>
        <td>${diff > 1e-9 ? '<span class="tag extra">历史≠当前</span>' : '<span class="tag real">无变化</span>'}</td></tr>`).join("");

      const wd = Object.entries(d.weight_delta || {})
        .filter(([, x]) => Math.abs(x) > 1e-12)
        .map(([e, x]) => `<tr><td class="mono">${esc(e)}</td><td class="num mono" style="color:${x > 0 ? "var(--ok)" : "var(--bad)"}">${x > 0 ? "+" : ""}${fmt(x, 6)}</td></tr>`)
        .join("");

      const ing = d.ingest_stats || {};
      appliedHtml = `
        <div class="${d.evaluation_passed ? "pass-banner" : "fail-banner"}">
          ${d.evaluation_passed ? "✅ 判准 B 通过：旧样本影响可追溯撤销，受影响站发布 v2，无影响站沿用 v1，检查点逐步重放一致" : "❌ 判准 B 核对未全部通过"}
        </div>
        <div class="metric-grid">
          <div class="metric"><div class="m-label">更正单</div><div class="m-value" style="font-size:15px">${esc(c.correction_id || "–")}</div></div>
          <div class="metric"><div class="m-label">受影响站点</div><div class="m-value" style="font-size:16px">${(d.affected || []).map(esc).join("、")}</div></div>
          <div class="metric"><div class="m-label">历史预测 vs 当前全量 最大差</div><div class="m-value bad">${fmt(Math.max(...Object.values(d.hist_vs_current_diffs || {})), 4)}</div></div>
          <div class="metric"><div class="m-label">混合批次导入</div><div class="m-value" style="font-size:15px">原始 ${fmtInt(ing.raw_count)}｜新增 ${fmtInt(ing.new_samples)}｜重送命中 ${fmtInt(ing.duplicate_count)}</div></div>
        </div>
        <h3 style="font-size:15px;margin:16px 0 6px">更正明细（旧归属留痕，可追溯到重送副本）</h3>
        ${items}
        <h3 style="font-size:15px;margin:16px 0 6px">站点评估版本表</h3>
        <div class="table-wrap"><table class="data-table">
          <thead><tr><th>站点</th><th>版本</th><th>eval_id</th><th>当前发布预测</th><th>修订号</th></tr></thead>
          <tbody>${verRows}</tbody></table></div>
        <div class="two-col" style="margin-top:14px">
          <div>
            <h3 style="font-size:15px;margin:0 0 6px">检查点历史预测 vs 当前重训</h3>
            <div class="table-wrap"><table class="data-table">
              <thead><tr><th>站</th><th>检查点快照预测</th><th>历史-当前偏差</th><th>性质</th></tr></thead>
              <tbody>${histRows}</tbody></table></div>
          </div>
          <div>
            <h3 style="font-size:15px;margin:0 0 6px">权重坐标变化（仅更正触碰的边）</h3>
            <div class="table-wrap"><table class="data-table">
              <thead><tr><th>边</th><th>Δw（检查点终态 → 更正后）</th></tr></thead>
              <tbody>${wd || '<tr><td colspan="2" class="muted">无变化</td></tr>'}</tbody></table></div>
          </div>
        </div>
        <p class="hint" style="margin-top:10px">${esc(d.evaluation_detail || "")}</p>`;
    } else {
      appliedHtml = `
        <div class="pass-banner">检查点 ${esc(d.checkpoint_id)} 已建立并通过磁盘重载逐步核对；点击上方按钮导入「跨区重送 + 真实归属更正」混合批次。</div>
        <div class="two-col">
          <div>
            <h3 style="font-size:15px;margin:0 0 6px">检查点逐步重放（w0 → w${d.steps}）</h3>
            <div class="table-wrap"><table class="data-table">
              <thead><tr><th>核对项</th><th>最大权重差</th><th>结论</th></tr></thead>
              <tbody>${stepRows}
              <tr><td>留出集预测重放</td><td class="num mono">${fmt(v.prediction_max_diff, 12)}</td>
              <td>${v.prediction_ok ? '<span class="tag real">一致</span>' : '<span class="tag extra">不一致</span>'}</td></tr>
              </tbody></table></div>
          </div>
          <div>
            <h3 style="font-size:15px;margin:0 0 6px">检查点携带的站点发布 ID（v1）</h3>
            <div class="table-wrap"><table class="data-table">
              <thead><tr><th>实体站</th><th>eval_id</th></tr></thead>
              <tbody>${evalRows}</tbody></table></div>
          </div>
        </div>
        <h3 style="font-size:15px;margin:16px 0 6px">当前站点评估注册表</h3>
        <div class="table-wrap"><table class="data-table">
          <thead><tr><th>站点</th><th>版本</th><th>eval_id</th><th>预测</th><th>修订号</th></tr></thead>
          <tbody>${verRows}</tbody></table></div>`;
    }

    $("#ck-state").innerHTML = `
      <div class="metric-grid">
        <div class="metric"><div class="m-label">检查点</div><div class="m-value" style="font-size:15px">${esc(d.checkpoint_id)}</div></div>
        <div class="metric"><div class="m-label">快照修订号 / 步数</div><div class="m-value">r${d.revision} · ${d.steps} 步</div></div>
        <div class="metric"><div class="m-label">磁盘还原逐步核对</div>
          <div class="m-value ${v.ok ? "good" : "bad"}" style="font-size:16px">${v.ok ? "重放一致 ✅" : "不一致 ❌"}</div></div>
        <div class="metric"><div class="m-label">当前状态</div>
          <div class="m-value" style="font-size:16px">${d.applied ? "已应用更正" : "待应用混合批次"}</div></div>
      </div>
      ${appliedHtml}`;
    setBadge($("#ck-badge"), d.applied ? (d.evaluation_passed ? "pass" : "fail") : "info",
      d.applied ? (d.evaluation_passed ? "更正核对通过 ✅" : "核对失败") : "检查点已建立");
  }

  async function loadCheckpoint() {
    try { renderCheckpoint(await api("/api/checkpoint/state")); }
    catch (e) { $("#ck-state").innerHTML = `<p class="fail-banner">检查点状态加载失败：${esc(e.message)}</p>`; }
  }

  $("#btn-ck-apply").addEventListener("click", async (ev) => {
    const btn = ev.currentTarget;
    btn.disabled = true;
    setBadge($("#ck-badge"), "warn", "正在导入并更正…");
    $("#ck-state").innerHTML = '<p class="muted"><span class="spinner"></span>导入混合批次、执行归属更正、重训、发布受影响站并还原检查点逐步核对（约数秒）…</p>';
    try {
      renderCheckpoint(await api("/api/checkpoint/apply", { method: "POST" }));
      toast("混合批次已导入，归属更正与版本发布完成");
    } catch (e) {
      setBadge($("#ck-badge"), "fail", "应用失败");
      $("#ck-state").innerHTML = `<p class="fail-banner">${esc(e.message)}</p>`;
      toast(e.message, true);
    } finally {
      btn.disabled = false;
    }
  });

  $("#btn-ck-reset").addEventListener("click", async (ev) => {
    const btn = ev.currentTarget;
    btn.disabled = true;
    try {
      renderCheckpoint(await api("/api/checkpoint/reset", { method: "POST" }));
      toast("检查点试带已重置");
    } catch (e) { toast(e.message, true); }
    finally { btn.disabled = false; }
  });

  /* ---------------- 性能 ---------------- */
  $("#btn-bench").addEventListener("click", async (ev) => {
    const btn = ev.currentTarget;
    btn.disabled = true;
    setBadge($("#bench-badge"), "idle", "运行中…");
    $("#bench-result").innerHTML = '<p class="muted"><span class="spinner"></span>生成 500,000 条事件并测量导入去重管线…</p>';
    try {
      const d = await api("/api/bench");
      setBadge($("#bench-badge"), d.passed ? "pass" : "fail",
        d.passed ? `达标 ${fmtInt(d.throughput_tps)} events/s` : "未达标");
      $("#bench-result").innerHTML = `
        <div class="${d.passed ? "pass-banner" : "fail-banner"}">
          ${d.passed ? `✅ 吞吐 ${fmtInt(d.throughput_tps)} 事件/秒，高于双核底线 ${fmtInt(d.threshold_tps)} 事件/秒（${fmt(d.elapsed_sec, 2)}s 处理 ${fmtInt(d.n_events)} 条，重送占比 ${pct(d.resend_ratio)}）`
                    : `❌ 吞吐 ${fmtInt(d.throughput_tps)} 低于底线`}
        </div>
        <div class="metric-grid">
          <div class="metric"><div class="m-label">原始事件</div><div class="m-value">${fmtInt(d.raw_count)}</div></div>
          <div class="metric"><div class="m-label">规范样本</div><div class="m-value good">${fmtInt(d.unique_count)}</div></div>
          <div class="metric"><div class="m-label">重送事件（精确折叠）</div><div class="m-value">${fmtInt(d.duplicate_count)}</div></div>
          <div class="metric"><div class="m-label">耗时</div><div class="m-value">${fmt(d.elapsed_sec, 3)}s</div></div>
          <div class="metric"><div class="m-label">稳定吞吐</div><div class="m-value ${d.passed ? "good" : "bad"}">${fmtInt(d.throughput_tps)}<span style="font-size:12px"> /s</span></div></div>
          <div class="metric"><div class="m-label">底线</div><div class="m-value">${fmtInt(d.threshold_tps)}<span style="font-size:12px"> /s</span></div></div>
        </div>`;
    } catch (e) {
      setBadge($("#bench-badge"), "fail", "运行失败");
      $("#bench-result").innerHTML = `<p class="fail-banner">${esc(e.message)}</p>`;
    } finally {
      btn.disabled = false;
    }
  });

  /* ---------------- 车载广告实播结算 ---------------- */
  const AD_CHECK_META = {
    equiv: { url: "/api/ad/equiv", label: "识别等价（跨进程 + 倒序回传）" },
    blind: { url: "/api/ad/blind", label: "40 份车载时钟录影盲测" },
    idempotent: { url: "/api/ad/idempotent", label: "重复凭据 / 已结算行程幂等" },
    perf: { url: () => "/api/ad/perf?vouchers=" + encodeURIComponent($("#ad-perf-n").value || "50000"),
            label: "吞吐 / 幂等基准" },
  };

  async function adPost(path, body) {
    return api(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {}),
    });
  }

  function adStatusTag(item) {
    if (item.reviewed && item.meets_contract) return '<span class="tag real">达标·已核对</span>';
    if (item.meets_contract) return '<span class="tag discovered">达标·待核对</span>';
    return '<span class="tag extra">欠播</span>';
  }

  async function loadAdOverview() {
    try {
      const d = await api("/api/ad/overview");
      $("#ad-overview-meta").textContent =
        `录影 ${d.suite_size} 份 · 已结算 ${d.settled_trip_count} 车次 · 欠播 ${d.underplayed_pending_count} 车次`;
      $("#ad-summary").innerHTML = `
        <div class="metric"><div class="m-label">录影总数</div><div class="m-value">${fmtInt(d.suite_size)}</div></div>
        <div class="metric"><div class="m-label">已签凭证</div><div class="m-value good">${fmtInt(d.voucher_count)}</div></div>
        <div class="metric"><div class="m-label">已结算车次</div><div class="m-value">${fmtInt(d.settled_trip_count)}</div></div>
        <div class="metric"><div class="m-label">欠播车次</div><div class="m-value ${d.underplayed_pending_count ? "bad" : "good"}">${fmtInt(d.underplayed_pending_count)}</div></div>`;
      const tbody = $("#ad-review-tbody");
      if (!d.review_items.length) {
        tbody.innerHTML = '<tr><td colspan="10" class="muted">暂无录影</td></tr>';
        return;
      }
      tbody.innerHTML = d.review_items.map((it) => {
        return `
        <tr class="ad-row" data-tripkey='${esc(JSON.stringify(it.trip_key))}' data-creative="${esc(it.creative_id)}">
          <td><b>${esc(it.vehicle_id)}</b></td>
          <td class="mono">${esc(it.trip_key[2])}</td>
          <td class="mono">${esc(it.creative_id)}</td>
          <td class="num">${it.contracted_seconds}</td>
          <td class="num">${it.valid_window_count}/${it.window_count}</td>
          <td class="num">${fmtInt(it.valid_frames)}</td>
          <td class="num">${fmt(it.valid_seconds, 2)}</td>
          <td class="num">${it.receipt_count}/${it.duplicate_receipt_count}</td>
          <td>${adStatusTag(it)}</td>
          <td>
            <button class="btn ad-detail-btn" style="padding:4px 9px;font-size:12px">逐窗</button>
            <button class="btn primary ad-issue-btn" style="padding:4px 9px;font-size:12px"
              ${!it.meets_contract ? "disabled" : ""}>签发</button>
          </td>
        </tr>`;
      }).join("");
    } catch (e) {
      $("#ad-review-tbody").innerHTML =
        `<tr><td colspan="10" class="muted">广告总览加载失败：${esc(e.message)}</td></tr>`;
    }
  }

  async function loadAdVouchersAndUnder() {
    try {
      const [v, u] = await Promise.all([api("/api/ad/vouchers"), api("/api/ad/underplayed")]);
      $("#ad-voucher-tbody").innerHTML = v.vouchers.length
        ? v.vouchers.map((x) => `
          <tr><td class="mono" title="${esc(x.voucher_id)}">${esc(x.voucher_id.slice(0, 22))}…</td>
            <td>${esc(x.vehicle_id)}</td><td class="mono">${esc(x.creative_id)}</td>
            <td class="num">${fmtInt(x.valid_frames)}</td>
            <td class="num">${fmt(x.amount, 2)}</td></tr>`).join("")
        : '<tr><td colspan="5" class="muted">暂无</td></tr>';
      $("#ad-under-tbody").innerHTML = u.underplayed.length
        ? u.underplayed.map((x) => `
          <tr><td>${esc(x.vehicle_id)}</td><td class="mono">${esc(x.creative_id)}</td>
            <td class="num">${x.contracted_seconds}</td>
            <td class="num">${fmt(x.valid_seconds, 2)}</td>
            <td class="num bad">${fmtInt(x.shortfall_frames)}</td></tr>`).join("")
        : '<tr><td colspan="5" class="muted">暂无</td></tr>';
    } catch (e) {
      toast(e.message, true);
    }
  }

  async function refreshAdAll() {
    await loadAdOverview();
    await loadAdVouchersAndUnder();
  }

  async function openAdDetail(tripKey, creative) {
    const host = $("#ad-review-detail");
    host.innerHTML = '<div class="detail-card"><p class="muted"><span class="spinner"></span>正在对齐播放回执与车载录像…</p></div>';
    try {
      const q = new URLSearchParams({
        day: tripKey[0], vehicle: tripKey[1], trip: tripKey[2], creative,
      });
      const d = await api("/api/ad/review?" + q.toString());
      const winRows = d.windows.map((w) => `
        <tr>
          <td class="mono">W${String(w.window_index).padStart(6, "0")}</td>
          <td class="num mono">${w.start_frame}–${w.end_frame}</td>
          <td class="num mono">${fmt(w.prob, 4)}</td>
          <td>${w.valid ? '<span class="tag real">过线</span>' : '<span class="tag extra">未过线</span>'}</td>
          <td class="num">${w.frame_count}</td>
          <td class="mono">${(w.source_segment_ids || []).map(esc).join(", ") || "–"}</td>
        </tr>`).join("");
      const voucherHtml = d.voucher
        ? `<div class="pass-banner">已签发凭证 <code>${esc(d.voucher.voucher_id)}</code>｜有效 ${fmtInt(d.voucher.valid_frames)} 帧｜金额 ${fmt(d.voucher.amount, 2)}</div>`
        : (d.meets_contract
            ? '<div class="pass-banner">有效时长达标，可签发结算凭证。</div>'
            : '<div class="fail-banner">有效时长未达约定，应进欠播清单。</div>');
      host.innerHTML = `
        <div class="detail-card">
          <div class="detail-head">
            <h3>${esc(d.vehicle_id)} <span class="mono">${esc(d.trip_key[2])}</span></h3>
            ${adStatusTag(d)}
            <span class="badge info">${esc(d.creative_id)}</span>
            <span class="badge ${d.settled ? "pass" : "idle"}">${d.settled ? "已结算（幂等锁定）" : "未结算"}</span>
          </div>
          <div class="kv-grid">
            <div class="kv"><b>约定时长</b>${d.contracted_seconds} s</div>
            <div class="kv"><b>有效时长</b>${fmt(d.valid_seconds, 2)} s（${fmtInt(d.valid_frames)} 帧）</div>
            <div class="kv"><b>有效窗 / 总窗</b>${d.valid_window_count} / ${d.window_count}</div>
            <div class="kv"><b>回执 / 重复折叠</b>${d.receipt_count} / ${d.duplicate_receipt_count}</div>
            <div class="kv"><b>片段</b>${d.segment_ids.map(esc).join(", ") || "–"}</div>
          </div>
          ${voucherHtml}
          <div class="table-wrap" style="margin-top:10px">
            <table class="data-table">
              <thead><tr><th>播放窗</th><th>车载时钟帧</th><th>有效概率</th><th>判定</th><th>帧数</th><th>来源片段</th></tr></thead>
              <tbody>${winRows}</tbody>
            </table>
          </div>
        </div>`;
      host.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (e) {
      host.innerHTML = `<div class="detail-card"><p class="fail-banner">逐窗明细加载失败：${esc(e.message)}</p></div>`;
    }
  }

  $("#ad-review-table").addEventListener("click", async (ev) => {
    const row = ev.target.closest(".ad-row");
    if (!row) return;
    let tripKey;
    try { tripKey = JSON.parse(row.dataset.tripkey); } catch (e) { return; }
    const creative = row.dataset.creative;
    if (ev.target.closest(".ad-detail-btn")) {
      openAdDetail(tripKey, creative);
    } else if (ev.target.closest(".ad-issue-btn")) {
      try {
        const v = await adPost("/api/ad/issue", { trip_key: tripKey, creative_id: creative, issuer: "web-auditor" });
        toast("已签发凭证 " + v.voucher_id);
        await refreshAdAll();
        openAdDetail(tripKey, creative);
      } catch (e) { toast(e.message, true); }
    }
  });

  $("#btn-ad-settle").addEventListener("click", async (ev) => {
    ev.currentTarget.disabled = true;
    try {
      const r = await adPost("/api/ad/settle", { issuer: "web-auditor" });
      toast(`批量结算：新签 ${r.issued.length} 张，欠播 ${r.underplayed.length} 车次`);
      await refreshAdAll();
    } catch (e) { toast(e.message, true); }
    finally { ev.currentTarget.disabled = false; }
  });

  $("#btn-ad-reset").addEventListener("click", async (ev) => {
    ev.currentTarget.disabled = true;
    try {
      await adPost("/api/ad/reset", {});
      $("#ad-review-detail").innerHTML = "";
      $("#ad-check-result").innerHTML = '<p class="muted">点击任一判准按钮查看结果。</p>';
      toast("盲测账本已重置");
      await refreshAdAll();
    } catch (e) { toast(e.message, true); }
    finally { ev.currentTarget.disabled = false; }
  });

  $$("[data-ad-check]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const kind = btn.dataset.adCheck;
      const meta = AD_CHECK_META[kind];
      const url = typeof meta.url === "function" ? meta.url() : meta.url;
      btn.disabled = true;
      $("#ad-check-result").innerHTML =
        `<p class="muted"><span class="spinner"></span>正在运行：${esc(meta.label)}…</p>`;
      try {
        const d = await api(url);
        const passed = d.passed === true;
        let body = "";
        if (kind === "perf") {
          body = `
            <div class="metric-grid">
              <div class="metric"><div class="m-label">凭证规模</div><div class="m-value">${fmtInt(d.n_vouchers)}</div></div>
              <div class="metric"><div class="m-label">核对耗时</div><div class="m-value ${passed ? "good" : "bad"}">${fmt(d.elapsed_sec, 3)}s</div></div>
              <div class="metric"><div class="m-label">时限</div><div class="m-value">${fmt(d.deadline_sec, 1)}s</div></div>
              <div class="metric"><div class="m-label">吞吐</div><div class="m-value">${fmtInt(d.throughput_vps)}/s</div></div>
              <div class="metric"><div class="m-label">凭证 / 欠播</div><div class="m-value">${fmtInt(d.voucher_count)} / ${fmtInt(d.underplayed_count)}</div></div>
              <div class="metric"><div class="m-label">二次结算新增</div><div class="m-value good">${fmtInt(d.second_run_new_vouchers)}</div></div>
            </div>
            <p class="hint" style="margin-top:8px">${(d.notes || []).map(esc).join("<br>")}</p>`;
        } else {
          const metrics = Object.entries(d.metrics || {}).map(([k, val]) =>
            `<tr><td>${esc(k)}</td><td class="num mono">${esc(String(val))}</td></tr>`).join("");
          body = `
            <div class="table-wrap"><table class="data-table">
              <thead><tr><th>指标</th><th>值</th></tr></thead>
              <tbody>${metrics}</tbody></table></div>
            <p class="hint" style="margin-top:8px">${esc(d.detail || "")}</p>`;
        }
        $("#ad-check-result").innerHTML =
          `<div class="${passed ? "pass-banner" : "fail-banner"}">${passed ? "✅ " : "❌ "}${esc(meta.label)}：${passed ? "通过" : "未通过"}</div>${body}`;
      } catch (e) {
        $("#ad-check-result").innerHTML = `<p class="fail-banner">${esc(e.message)}</p>`;
      } finally {
        btn.disabled = false;
      }
    });
  });

  /* ---------------- 启动 ---------------- */
  loadOverview();
  loadCheckpoint();
  refreshAdAll();
})();

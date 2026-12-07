// Frontend logic for 紫金矿业（601899.SH）本地 AI 做T监控与量化研究平台
document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".tab-pane").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    const tabId = "tab-" + btn.getAttribute("data-tab");
    const pane = document.getElementById(tabId);
    if (pane) pane.classList.add("active");
  });
});

async function fetchJson(url, opts = {}) {
  const res = await fetch(url, opts);
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || JSON.stringify(data));
  return data;
}

async function refreshAll() {
  try {
    const [health, snap, dataSt, feeComp] = await Promise.all([
      fetchJson("/api/health"),
      fetchJson("/api/account/snapshot"),
      fetchJson("/api/data/status"),
      fetchJson("/api/fees/compare?side=SELL&price=24.0&shares=4000")
    ]);

    const sa = snap.strategy_account;
    const inv = snap.inventory;
    const dd = snap.risk_and_drawdown;

    document.getElementById("dashNetEquity").textContent = `¥${sa.net_equity_cny.toLocaleString()}`;
    document.getElementById("dashNetPnl").textContent =
      `扣除全部成本净利润: ¥${sa.net_pnl_cny.toLocaleString()} (${(sa.net_return_pct * 100).toFixed(2)}%)｜已实现: ¥${sa.realized_pnl_cny}`;
    document.getElementById("dashCash").textContent = `¥${sa.cash_cny.toLocaleString()}`;
    document.getElementById("dashShares").textContent =
      `${inv.total_shares.toLocaleString()} 股（今日T+1可卖 ${inv.sellable_shares.toLocaleString()} 股）`;
    document.getElementById("dashFrozen").textContent =
      `当日买入T+1冻结: ${inv.frozen_t1_shares.toLocaleString()} 股｜持仓市值: ¥${sa.stock_market_value_cny.toLocaleString()}`;
    document.getElementById("dashDrawdown").textContent = `${(dd.drawdown_pct * 100).toFixed(2)}%`;
    document.getElementById("dashHwm").textContent =
      `历史净值高水位: ¥${dd.high_water_mark_cny.toLocaleString()}｜状态: ${dd.operating_mode}`;

    const riskBadge = document.getElementById("topRiskBadge");
    riskBadge.textContent = `运行模式：${dd.operating_mode} (回撤 ${(dd.drawdown_pct * 100).toFixed(1)}%)`;
    riskBadge.className = "status-pill " + (dd.operating_mode === "NORMAL" ? "status-ok" : "status-err");

    const liveHealth = dataSt.live_provider_health;
    const dataBadge = document.getElementById("topDataBadge");
    dataBadge.textContent = liveHealth.status_badge;
    dataBadge.className = "status-pill " + (liveHealth.allow_trading ? "status-ok" : "status-warn");

    document.getElementById("dashDataHealthBox").textContent = JSON.stringify(liveHealth, null, 2);
    document.getElementById("dashEnvBox").textContent = JSON.stringify(health.environment, null, 2);
    document.getElementById("dataCoverageBox").textContent = JSON.stringify(dataSt, null, 2);
    document.getElementById("riskDetailBox").textContent = JSON.stringify(dd, null, 2);
    document.getElementById("feeCompareBox").textContent = JSON.stringify(feeComp, null, 2);

    renderLotsTable(inv.lots);
  } catch (e) {
    console.error(e);
  }
}

function renderLotsTable(lots) {
  const tbody = document.querySelector("#lotsTable tbody");
  tbody.innerHTML = "";
  if (!lots || lots.length === 0) {
    tbody.innerHTML = `<tr><td colspan="10">当前无持仓批次（请在“10. 首次向导与系统设置”录入初始库存）</td></tr>`;
    return;
  }
  lots.forEach(l => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${l.lot_id}</td>
      <td>${l.source_type}</td>
      <td>${l.acquire_date}</td>
      <td>${l.unlock_date}</td>
      <td>${l.initial_shares}</td>
      <td>${l.sold_shares}</td>
      <td><strong>${l.remaining_shares}</strong></td>
      <td>${l.is_sellable_today ? '<span class="status-pill status-ok">可卖 (已解锁)</span>' : '<span class="status-pill status-warn">T+1 冻结</span>'}</td>
      <td>¥${l.unit_cost_cny.toFixed(4)}</td>
      <td>¥${l.entry_fees_cny.toFixed(2)}</td>
    `;
    tbody.appendChild(tr);
  });
}

async function evaluateSignalNow() {
  try {
    const card = await fetchJson("/api/signals/evaluate_now", { method: "POST" });
    document.getElementById("latestSignalCard").textContent = JSON.stringify(card, null, 2);
    if (card.signal_id) {
      document.getElementById("fillSignalId").value = card.signal_id;
    }
  } catch (e) {
    document.getElementById("latestSignalCard").textContent = "评估错误: " + e.message;
  }
}

async function submitManualFill(ev) {
  ev.preventDefault();
  const payload = {
    signal_id: document.getElementById("fillSignalId").value || null,
    side: document.getElementById("fillSide").value,
    fill_price: parseFloat(document.getElementById("fillPrice").value),
    fill_shares: parseInt(document.getElementById("fillShares").value, 10),
    is_partial: document.getElementById("fillPartial").value === "true",
    note: document.getElementById("fillNote").value
  };
  try {
    const res = await fetchJson("/api/account/manual_fill", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    document.getElementById("fillResultMsg").textContent =
      `成交回填成功！最新现金 ¥${res.strategy_account.cash_cny.toLocaleString()}，总股数 ${res.inventory.total_shares} 股（可卖 ${res.inventory.sellable_shares} 股）。`;
    refreshAll();
  } catch (e) {
    document.getElementById("fillResultMsg").textContent = "回填被规则拦截: " + e.message;
  }
}

async function submitWizard(ev) {
  ev.preventDefault();
  const payload = {
    initial_cash_cny: parseFloat(document.getElementById("wizCash").value),
    actual_shares: parseInt(document.getElementById("wizShares").value, 10),
    unit_cost_cny: parseFloat(document.getElementById("wizCost").value),
    sellable_shares_today: parseInt(document.getElementById("wizSellable").value, 10),
    stated_stock_market_value_cny: parseFloat(document.getElementById("wizStatedVal").value),
    confirm_discrepancy: document.getElementById("wizConfirmDiff").checked
  };
  try {
    const res = await fetchJson("/api/account/wizard", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    if (res.requires_confirmation) {
      document.getElementById("wizResultMsg").textContent = res.message;
    } else {
      document.getElementById("wizResultMsg").textContent = "首次库存向导保存成功！已建立 T+1 批次账本。";
      refreshAll();
    }
  } catch (e) {
    document.getElementById("wizResultMsg").textContent = "向导校验未通过: " + e.message;
  }
}

async function submitFeeSettings(ev) {
  ev.preventDefault();
  const payload = {
    commission_mode: document.getElementById("setCommMode").value,
    min_fee_granularity: document.getElementById("setFeeGranularity").value
  };
  await fetchJson("/api/settings/fees", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  });
  refreshAll();
}

async function loadMultiTimeframeBars() {
  const res = await fetchJson("/api/bars/multi_timeframe?limit=60");
  const notice = document.getElementById("chartEmptyNotice");
  const canvas = document.getElementById("klineCanvas");
  const tbody = document.querySelector("#barsTable tbody");
  tbody.innerHTML = "";
  if (!res.has_data) {
    notice.textContent = res.empty_state_message;
    canvas.style.display = "none";
    return;
  }
  notice.textContent = res.is_synthetic_fixture
    ? "当前展示：合成测试 Fixture 1分钟数据（含严格无未来函数的 5/15/30/60m 已收盘对齐特征）"
    : "当前展示：本地已导入真实 1分钟数据";
  canvas.style.display = "block";
  drawCandles(canvas, res.bars);

  res.bars.slice(-30).reverse().forEach(b => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${b.timestamp}</td>
      <td>${b.open.toFixed(2)} / ${b.high.toFixed(2)} / ${b.low.toFixed(2)} / <strong>${b.close.toFixed(2)}</strong></td>
      <td>${b.volume.toLocaleString()}</td>
      <td>${(b.vwap_dev_1m * 100).toFixed(3)}%</td>
      <td>${b.rsi_1m.toFixed(1)}</td>
      <td>${b.completed_bar_time_5m || "-"} (${((b.ret_5m || 0) * 100).toFixed(2)}%)</td>
      <td>${b.completed_bar_time_15m || "-"} (${((b.ret_15m || 0) * 100).toFixed(2)}%)</td>
      <td>${b.completed_bar_time_60m || "-"} (${((b.ret_60m || 0) * 100).toFixed(2)}%)</td>
      <td>${b.quality_label}</td>
    `;
    tbody.appendChild(tr);
  });
}

function drawCandles(canvas, bars) {
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!bars || bars.length === 0) return;
  const highs = bars.map(b => b.high);
  const lows = bars.map(b => b.low);
  const maxP = Math.max(...highs);
  const minP = Math.min(...lows);
  const pad = 24;
  const w = canvas.width - pad * 2;
  const h = canvas.height - pad * 2;
  const step = w / bars.length;

  bars.forEach((b, i) => {
    const x = pad + i * step + step * 0.5;
    const yHigh = pad + (1 - (b.high - minP) / Math.max(0.01, maxP - minP)) * h;
    const yLow = pad + (1 - (b.low - minP) / Math.max(0.01, maxP - minP)) * h;
    const yOpen = pad + (1 - (b.open - minP) / Math.max(0.01, maxP - minP)) * h;
    const yClose = pad + (1 - (b.close - minP) / Math.max(0.01, maxP - minP)) * h;
    const isUp = b.close >= b.open;
    ctx.strokeStyle = isUp ? "#ef4444" : "#10b981";
    ctx.fillStyle = isUp ? "#ef4444" : "#10b981";
    ctx.beginPath();
    ctx.moveTo(x, yHigh);
    ctx.lineTo(x, yLow);
    ctx.stroke();
    const top = Math.min(yOpen, yClose);
    const boxH = Math.max(2, Math.abs(yClose - yOpen));
    ctx.fillRect(x - Math.max(2, step * 0.3), top, Math.max(4, step * 0.6), boxH);
  });
}

async function runBacktest() {
  const box = document.getElementById("backtestReportBox");
  box.textContent = "正在运行事件驱动T+1分钟回测与双佣金×三档滑点矩阵...";
  try {
    const res = await fetchJson("/api/backtest/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        commission_mode: document.getElementById("btCommMode").value,
        slippage_scenario: document.getElementById("btSlipMode").value,
        use_synthetic_fixture_if_empty: true
      })
    });
    box.textContent = JSON.stringify(res, null, 2);
  } catch (e) {
    box.textContent = "回测失败: " + e.message;
  }
}

async function run100kLab(maxChunks) {
  const box = document.getElementById("labProgressBox");
  box.textContent = "正在运行 100,000 组参数搜索与蒙特卡洛压力测试...";
  try {
    const res = await fetchJson("/api/experiments/run_100k", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        batch_id: "LOCAL_MC_100K_V1",
        total_target_candidates: 100000,
        chunk_size: 25000,
        max_chunks_this_call: maxChunks,
        seed: 202606
      })
    });
    box.textContent = JSON.stringify(res, null, 2);
  } catch (e) {
    box.textContent = "实验运行错误: " + e.message;
  }
}

async function setOperatingMode(mode) {
  await fetchJson("/api/risk/mode", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ mode, note: "用户通过风险中心手动切换" })
  });
  refreshAll();
}

async function loadAuditLogs() {
  const res = await fetchJson("/api/audit_logs");
  document.getElementById("auditLogsBox").textContent = JSON.stringify(res.audit_logs, null, 2);
}

async function triggerLocalBackup() {
  const res = await fetchJson("/api/backup/create", { method: "POST" });
  alert("本地备份已保存至: " + res.backup_dir);
}

function requestBrowserNotifPermission() {
  if (!("Notification" in window)) {
    alert("当前浏览器不支持 Notification API");
    return;
  }
  Notification.requestPermission().then(perm => {
    alert("浏览器通知授权状态: " + perm + "（注意：Mac睡眠或关机时无法推送通知）");
  });
}

window.addEventListener("DOMContentLoaded", () => {
  refreshAll();
  loadMultiTimeframeBars();
  loadAuditLogs();
});

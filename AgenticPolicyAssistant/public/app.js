(() => {
  const budgetSlider = document.getElementById("budget-slider");
  const budgetVal = document.getElementById("budget-val");
  budgetSlider.addEventListener("input", () => {
    budgetVal.textContent = budgetSlider.value;
  });
  const getBudget = () => Number.parseInt(budgetSlider.value, 10) || 10;

  async function apiFetch(path, options = {}) {
    const res = await fetch(path, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
    if (!res.ok) {
      const txt = await res.text();
      throw new Error(`HTTP ${res.status}: ${txt}`);
    }
    return res.json();
  }

  // ===================================================================
  // Top-Level View Navigation
  // ===================================================================
  const navButtons = Array.from(document.querySelectorAll(".nav-btn"));
  const views = Array.from(document.querySelectorAll(".view-section"));

  navButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const targetId = btn.dataset.view;
      navButtons.forEach((b) => {
        if (b === btn) {
          b.setAttribute("aria-current", "page");
        } else {
          b.removeAttribute("aria-current");
        }
      });
      views.forEach((v) => {
        v.hidden = v.id !== targetId;
      });
      if (targetId === "view-corpus") loadCorpusAndMemory();
      if (targetId === "view-benchmarks") loadInitialBenchmarks();
    });
  });

  // ===================================================================
  // Accessible Tablist for Live Demos (with hidden="until-found" sync)
  // ===================================================================
  const tablist = document.querySelector(".tablist");
  const tabs = Array.from(tablist.querySelectorAll('[role="tab"]'));
  const panels = tabs.map((tab) => document.querySelector(`[aria-labelledby="${tab.id}"]`));

  function selectTab(selectedTab, moveFocus = false) {
    tabs.forEach((tab, idx) => {
      const isSelected = tab === selectedTab;
      tab.setAttribute("aria-selected", String(isSelected));
      tab.toggleAttribute("focusgroupstart", isSelected);
      if (!Object.hasOwn(HTMLElement.prototype, "focusGroup")) {
        tab.tabIndex = isSelected ? 0 : -1;
      }
      const panel = panels[idx];
      if (isSelected) {
        panel.removeAttribute("hidden");
      } else {
        panel.setAttribute("hidden", "until-found");
      }
    });
    selectedTab.scrollIntoView({ block: "nearest", inline: "nearest" });
    if (moveFocus) selectedTab.focus();
  }

  tabs.forEach((tab, idx) => {
    if (!Object.hasOwn(HTMLElement.prototype, "focusGroup")) {
      tab.tabIndex = idx === 0 ? 0 : -1;
    }
    tab.addEventListener("click", () => selectTab(tab, false));
    panels[idx].addEventListener("beforematch", () => selectTab(tab, false));
  });

  if (!Object.hasOwn(HTMLElement.prototype, "focusGroup")) {
    tablist.addEventListener("keydown", (e) => {
      const currentIdx = tabs.indexOf(document.activeElement);
      if (currentIdx === -1) return;
      let nextIdx = currentIdx;
      if (e.key === "ArrowRight") nextIdx = (currentIdx + 1) % tabs.length;
      else if (e.key === "ArrowLeft") nextIdx = (currentIdx - 1 + tabs.length) % tabs.length;
      else if (e.key === "Home") nextIdx = 0;
      else if (e.key === "End") nextIdx = tabs.length - 1;
      else return;
      e.preventDefault();
      selectTab(tabs[nextIdx], true);
    });
  }

  // ===================================================================
  // Helper: Build Accessible Trajectory Table
  // ===================================================================
  let tableCounter = 0;
  function buildTrajectoryTable(trajectory) {
    tableCounter += 1;
    const captionId = `trace-cap-${tableCounter}`;
    const wrapper = document.createElement("div");
    wrapper.className = "table-wrapper";
    wrapper.tabIndex = 0;
    wrapper.setAttribute("role", "region");
    wrapper.setAttribute("aria-labelledby", captionId);

    const table = document.createElement("table");
    table.className = "data-table trace-table";

    const cap = document.createElement("caption");
    cap.id = captionId;
    cap.className = "visually-hidden";
    cap.textContent = "LangGraph node and tool execution trace";
    table.appendChild(cap);

    const thead = document.createElement("thead");
    const hr = document.createElement("tr");
    ["Step / Node", "Action", "Observation / Detail"].forEach((label) => {
      const th = document.createElement("th");
      th.scope = "col";
      th.textContent = label;
      hr.appendChild(th);
    });
    thead.appendChild(hr);
    table.appendChild(thead);

    const tbody = document.createElement("tbody");
    (trajectory || []).forEach((step) => {
      const tr = document.createElement("tr");
      const th = document.createElement("th");
      th.scope = "row";
      th.textContent = `${step.index}. ${step.node}`;
      const tdAct = document.createElement("td");
      tdAct.textContent = step.action || "-";
      const tdDet = document.createElement("td");
      tdDet.textContent = step.detail || "-";
      tr.append(th, tdAct, tdDet);
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);
    wrapper.appendChild(table);
    return wrapper;
  }

  // ===================================================================
  // View 1: Chat
  // ===================================================================
  const chatFeed = document.getElementById("chat-feed");
  const chatForm = document.getElementById("chat-form");
  const chatInput = document.getElementById("chat-input");
  const chatSubmit = document.getElementById("chat-submit");

  function appendMessage(role, text, meta = null) {
    const article = document.createElement("article");
    article.className = `chat-msg ${role}`;

    const hdr = document.createElement("div");
    hdr.className = "msg-header";
    hdr.textContent = role === "user" ? "You" : "Policy Assistant";

    const body = document.createElement("p");
    body.className = "msg-body";
    body.textContent = text;

    article.append(hdr, body);

    if (meta) {
      const pills = document.createElement("div");
      pills.className = "meta-pills";

      const pCritic = document.createElement("span");
      pCritic.className = `pill ${meta.critic_valid ? "ok" : "err"}`;
      pCritic.textContent = `Critic: ${meta.critic_valid ? "VALID" : "FAILED"}`;

      const pMem = document.createElement("span");
      pMem.className = `pill ${meta.memory_status === "CACHE HIT" ? "ok" : ""}`;
      pMem.textContent = `Memory: ${meta.memory_status}`;

      const pSteps = document.createElement("span");
      pSteps.className = "pill";
      pSteps.textContent = `Steps: ${meta.steps} / ${meta.budget_limit}`;

      const pLat = document.createElement("span");
      pLat.className = "pill";
      pLat.textContent = `Latency: ${meta.latency_ms} ms`;

      pills.append(pCritic, pMem, pSteps, pLat);
      article.appendChild(pills);

      if (meta.trajectory && meta.trajectory.length) {
        const details = document.createElement("details");
        details.className = "trace-details";
        const summary = document.createElement("summary");
        summary.textContent = "Inspect LangGraph Node & Tool Trajectory";
        details.appendChild(summary);
        details.appendChild(buildTrajectoryTable(meta.trajectory));
        article.appendChild(details);
      }
    }

    chatFeed.appendChild(article);
    article.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  async function submitChatQuery(query) {
    const clean = query.trim();
    if (!clean) return;
    appendMessage("user", clean);
    chatInput.value = "";
    chatSubmit.disabled = true;
    chatSubmit.textContent = "Running...";
    try {
      const data = await apiFetch("/api/chat", {
        method: "POST",
        body: JSON.stringify({ query: clean, budget_limit: getBudget() }),
      });
      appendMessage("assistant", data.final_answer, data);
    } catch (err) {
      appendMessage("assistant", `Error running query: ${err.message}`);
    } finally {
      chatSubmit.disabled = false;
      chatSubmit.textContent = "Send";
    }
  }

  chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    submitChatQuery(chatInput.value);
  });

  document.querySelectorAll("[data-prompt]").forEach((btn) => {
    btn.addEventListener("click", () => submitChatQuery(btn.dataset.prompt));
  });

  // ===================================================================
  // View 2: Live Demos
  // ===================================================================
  const runWarmBtn = document.getElementById("run-warm-btn");
  const warmOutput = document.getElementById("warm-demo-output");
  runWarmBtn.addEventListener("click", async () => {
    runWarmBtn.disabled = true;
    warmOutput.textContent = "Running Cold vs. Warm comparison...";
    try {
      const q = document.getElementById("warm-query-input").value;
      const data = await apiFetch("/api/demos/cold-warm", {
        method: "POST",
        body: JSON.stringify({ query: q, budget_limit: getBudget() }),
      });
      warmOutput.replaceChildren();
      [
        { title: "Pass 1: Cold Run (Uncached)", run: data.cold },
        { title: "Pass 2: Warm Run (Cached Fact)", run: data.warm },
      ].forEach(({ title, run }) => {
        const card = document.createElement("div");
        card.className = `alert-box ${run.memory_status === "CACHE HIT" ? "ok" : ""}`;
        const h4 = document.createElement("h4");
        h4.style.margin = "0 0 0.35rem";
        h4.textContent = `${title} — ${run.memory_status}`;
        const metaP = document.createElement("p");
        metaP.className = "muted";
        metaP.textContent = `Latency: ${run.latency_ms} ms · Steps: ${run.steps} · Critic: ${run.critic_valid ? "VALID" : "FAIL"}`;
        const ansP = document.createElement("p");
        ansP.style.margin = "0";
        ansP.textContent = run.final_answer;
        card.append(h4, metaP, ansP);
        warmOutput.appendChild(card);
      });
    } catch (err) {
      warmOutput.textContent = `Error: ${err.message}`;
    } finally {
      runWarmBtn.disabled = false;
    }
  });

  const runRecBtn = document.getElementById("run-rec-btn");
  const recOutput = document.getElementById("rec-demo-output");
  runRecBtn.addEventListener("click", async () => {
    runRecBtn.disabled = true;
    recOutput.textContent = "Running Bad doc_id recovery...";
    try {
      const q = document.getElementById("rec-query-input").value;
      const data = await apiFetch("/api/demos/recovery", {
        method: "POST",
        body: JSON.stringify({ query: q, budget_limit: getBudget() }),
      });
      recOutput.replaceChildren();
      const box = document.createElement("div");
      box.className = "alert-box ok";
      box.style.marginBlockEnd = "0.85rem";
      box.textContent = data.final_answer;
      recOutput.appendChild(box);
      recOutput.appendChild(buildTrajectoryTable(data.trajectory));
    } catch (err) {
      recOutput.textContent = `Error: ${err.message}`;
    } finally {
      runRecBtn.disabled = false;
    }
  });

  const calcInput = document.getElementById("calc-input");
  const runCalcBtn = document.getElementById("run-calc-btn");
  const calcOutput = document.getElementById("calc-demo-output");
  document.querySelectorAll(".calc-preset").forEach((btn) => {
    btn.addEventListener("click", () => {
      calcInput.value = btn.dataset.expr;
      runCalcBtn.click();
    });
  });
  runCalcBtn.addEventListener("click", async () => {
    runCalcBtn.disabled = true;
    try {
      const data = await apiFetch("/api/demos/calculator", {
        method: "POST",
        body: JSON.stringify({ expression: calcInput.value }),
      });
      calcOutput.replaceChildren();
      const box = document.createElement("div");
      box.className = `alert-box ${data.ok ? "ok" : "err"}`;
      box.textContent = data.ok
        ? `Result: ${data.expression} = ${data.result}`
        : `Blocked by Typed CalculationError: ${data.error}`;
      calcOutput.appendChild(box);
    } catch (err) {
      calcOutput.textContent = `Error: ${err.message}`;
    } finally {
      runCalcBtn.disabled = false;
    }
  });

  // ===================================================================
  // View 3: Corpus & Verified Memory
  // ===================================================================
  async function loadCorpusAndMemory() {
    try {
      const data = await apiFetch("/api/policies");
      document.getElementById("kpi-policies").textContent = String(data.policies.length);
      document.getElementById("kpi-memory").textContent = String(data.memory_count);

      const acc = document.getElementById("policies-accordion");
      acc.replaceChildren();
      data.policies.forEach((doc) => {
        const det = document.createElement("details");
        det.className = "policy-item";
        const sum = document.createElement("summary");
        sum.textContent = `${doc.doc_id}  ·  Effective: ${doc.date}`;
        const p = document.createElement("p");
        p.textContent = doc.text;
        det.append(sum, p);
        acc.appendChild(det);
      });

      const memContainer = document.getElementById("memory-table-container");
      memContainer.replaceChildren();
      if (!data.memory_facts.length) {
        const emptyP = document.createElement("p");
        emptyP.className = "muted";
        emptyP.textContent = "Semantic memory is currently empty. Ask a question in the Chat view to populate Critic-verified facts.";
        memContainer.appendChild(emptyP);
      } else {
        const rows = data.memory_facts.map((f, idx) => ({
          index: idx + 1,
          node: f.doc_id,
          action: f.query,
          detail: f.quote || f.fact,
        }));
        memContainer.appendChild(buildTrajectoryTable(rows));
      }
    } catch (err) {
      console.error(err);
    }
  }

  document.getElementById("corpus-search-btn").addEventListener("click", async () => {
    const q = document.getElementById("corpus-search-input").value.trim();
    const outPre = document.getElementById("corpus-search-output");
    if (!q) return;
    outPre.hidden = false;
    outPre.textContent = "Searching FAISS index...";
    try {
      const data = await apiFetch("/api/policies/search", {
        method: "POST",
        body: JSON.stringify({ query: q, k: 2 }),
      });
      outPre.textContent = data.result_text;
    } catch (err) {
      outPre.textContent = `Error: ${err.message}`;
    }
  });

  document.getElementById("clear-memory-btn").addEventListener("click", async () => {
    await apiFetch("/api/memory/clear", { method: "POST" });
    loadCorpusAndMemory();
  });

  // ===================================================================
  // View 4: Benchmarks
  // ===================================================================
  let benchLoaded = false;
  function renderBenchmarkRows(data) {
    const tbody = document.getElementById("benchmark-tbody");
    tbody.replaceChildren();
    if (data.summary && data.summary.total) {
      document.getElementById("bench-pass-rate").textContent = `${data.summary.pass_rate}%`;
      document.getElementById("bench-passed-count").textContent = `${data.summary.passed} / ${data.summary.total}`;
    }
    (data.results || []).forEach((row, idx) => {
      const tr = document.createElement("tr");
      const th = document.createElement("th");
      th.scope = "row";
      th.textContent = `${idx + 1}. ${row.query}`;

      const tdLat = document.createElement("td");
      tdLat.textContent = `${row.latency_ms} ms`;
      const tdSteps = document.createElement("td");
      tdSteps.textContent = String(row.steps);
      const tdDoc = document.createElement("td");
      tdDoc.textContent = row.has_docid ? "YES" : "NO";
      const tdQuo = document.createElement("td");
      tdQuo.textContent = row.has_quote ? "YES" : "NO";
      const tdCri = document.createElement("td");
      tdCri.textContent = row.critic_valid ? "VALID" : "FAIL";
      const tdStat = document.createElement("td");
      tdStat.textContent = row.passed ? "PASS" : "FAIL";
      tdStat.style.fontWeight = "700";

      tr.append(th, tdLat, tdSteps, tdDoc, tdQuo, tdCri, tdStat);
      tbody.appendChild(tr);
    });
  }

  async function loadInitialBenchmarks() {
    if (benchLoaded) return;
    try {
      const data = await apiFetch("/api/benchmark/latest");
      renderBenchmarkRows(data);
      benchLoaded = true;
    } catch (err) {
      console.error(err);
    }
  }

  const runBenchBtn = document.getElementById("run-bench-btn");
  runBenchBtn.addEventListener("click", async () => {
    runBenchBtn.disabled = true;
    runBenchBtn.textContent = "Running 8 Queries...";
    try {
      const data = await apiFetch("/api/benchmark/run", {
        method: "POST",
        body: JSON.stringify({ budget_limit: getBudget() }),
      });
      renderBenchmarkRows(data);
      benchLoaded = true;
    } catch (err) {
      console.error(err);
    } finally {
      runBenchBtn.disabled = false;
      runBenchBtn.textContent = "Run Live 8-Query Benchmark";
    }
  });
})();

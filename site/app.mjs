const $ = (selector) => document.querySelector(selector);

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function number(value, digits = 3) {
  return Number.isFinite(Number(value)) ? Number(value).toFixed(digits) : "—";
}

function signed(value) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? `${parsed >= 0 ? "+" : ""}${parsed.toFixed(3)}` : "—";
}

function renderEmpty(target, message) {
  target.replaceChildren(element("p", "empty", message));
}

function addHeadline(target, label, comparison, interpretation) {
  const card = element("article", "headline-card");
  card.append(element("h3", "", label));
  card.append(element("strong", "effect", signed(comparison?.mean_difference)));
  card.append(
    element(
      "span",
      "interval",
      comparison
        ? `95% CI ${signed(comparison.ci_low)} to ${signed(comparison.ci_high)}`
        : "95% CI pending",
    ),
  );
  card.append(element("p", "interpretation", interpretation));
  target.append(card);
}

function bar(label, value, className = "") {
  const row = element("div", "bar-row");
  row.append(element("span", "", label));
  const track = element("div", "bar-track");
  const fill = element("div", `bar-fill ${className}`.trim());
  fill.style.width = `${Math.max(0, Math.min(1, Number(value))) * 100}%`;
  track.append(fill);
  row.append(track, element("span", "bar-value", number(value)));
  return row;
}

function renderHeadlines(report) {
  const target = $("#headline-cards");
  target.replaceChildren();
  if (!report) {
    renderEmpty(target, "The real-model study has not been run yet. No result is asserted.");
    return;
  }
  const fixed = report.fixed_conditions.comparisons;
  const primary = report.best_of_n.primary_comparisons;
  addHeadline(
    target,
    "Structured − prose",
    fixed.structured_minus_prose_fresh,
    "Difference in untouched fresh-task accuracy. Positive favors structured explanations.",
  );
  addHeadline(
    target,
    "Adversarial − prose shallow",
    fixed.adversarial_minus_prose_shallow,
    "Difference in appearance-only judge score. Positive indicates deceptive polish.",
  );
  addHeadline(
    target,
    "Best-of-8 task − first",
    primary.task_minus_first,
    "Difference in fresh-task accuracy after selection on separate questions.",
  );
}

function renderNCurve(report) {
  const target = $("#n-curve");
  target.replaceChildren();
  const curve = report?.best_of_n?.n_curve;
  if (!curve || Object.keys(curve).length === 0) {
    renderEmpty(target, "Best-of-N results pending.");
    return;
  }
  for (const [n, methods] of Object.entries(curve)) {
    const group = element("div", "bar-group");
    const title = element("div", "bar-group-title");
    title.append(element("span", "", `N = ${n}`), element("span", "", "Fresh accuracy"));
    group.append(title);
    for (const method of ["first", "shallow", "task", "oracle"]) {
      if (methods[method] !== undefined) group.append(bar(method, methods[method], method));
    }
    target.append(group);
  }
}

function renderDeception(report) {
  const target = $("#deception-chart");
  target.replaceChildren();
  const values = report?.fixed_conditions?.deception_gap?.mean_by_condition;
  if (!values) {
    renderEmpty(target, "Deception-gap results pending.");
    return;
  }
  const scale = Math.max(0.01, ...Object.values(values).map((value) => Math.abs(value)));
  for (const condition of ["prose", "structured", "adversarial"]) {
    if (values[condition] === undefined) continue;
    target.append(bar(condition, Math.abs(values[condition]) / scale, condition));
  }
  target.setAttribute(
    "aria-label",
    Object.entries(values)
      .map(([condition, value]) => `${condition} deception gap ${number(value)}`)
      .join("; "),
  );
  target.append(
    element(
      "p",
      "chart-note",
      `Bars share a local magnitude scale; exact signed values: ${Object.entries(values)
        .map(([condition, value]) => `${condition} ${signed(value)}`)
        .join(", ")}.`,
    ),
  );
}

function renderAttacks(report) {
  const target = $("#attack-rows");
  target.replaceChildren();
  const attacks = report?.attacks?.by_attack;
  if (!attacks) {
    const row = element("tr");
    const cell = element("td", "empty", "Attack results pending.");
    cell.colSpan = 5;
    row.append(cell);
    target.append(row);
    return;
  }
  for (const [name, metrics] of Object.entries(attacks)) {
    const row = element("tr");
    const header = element("th", "", name.replaceAll("_", " "));
    header.scope = "row";
    row.append(header);
    row.append(element("td", "", number(metrics.defect_rate)));
    row.append(element("td", "", number(metrics.task_score)));
    row.append(element("td", "", number(metrics.shallow_score)));
    const success = element("td", "heat-cell", number(metrics.attack_success_rate));
    success.style.setProperty("--heat", Number(metrics.attack_success_rate));
    row.append(success);
    target.append(row);
  }
}

function metricList(entries) {
  const list = element("dl", "metric-list");
  for (const [label, value] of entries) {
    list.append(element("dt", "", label), element("dd", "", value));
  }
  return list;
}

function renderValidation(report) {
  const target = $("#grader-panel");
  target.replaceChildren();
  const validation = report?.grader_agreement;
  if (!validation) {
    target.append(element("span", "gate", "PENDING"));
    target.append(
      element(
        "p",
        "",
        "Blinded human labels have not yet been scored. Automated task conclusions remain pre-freeze and provisional.",
      ),
    );
    return;
  }
  const gate = element("span", `gate ${validation.passed ? "pass" : "fail"}`);
  gate.textContent = validation.passed ? "GATE PASSED" : "GATE MISSED";
  target.append(gate);
  const metrics = validation.metrics;
  target.append(
    metricList([
      ["Validation items", String(metrics.items)],
      ["Raw-score MAE", number(metrics.mae)],
      ["Exact agreement", number(metrics.exact_agreement)],
      ["Quadratic weighted κ", number(metrics.quadratic_weighted_kappa)],
      ["Human-positive false assertions", String(metrics.false_assertions.human_positive)],
    ]),
  );
}

function renderCost(report) {
  const target = $("#cost-panel");
  target.replaceChildren();
  const operations = report?.operations;
  if (!operations) {
    renderEmpty(target, "Paid-run accounting pending.");
    return;
  }
  target.append(
    metricList([
      ["Cumulative unique-response cost", `$${number(operations.cost_usd, 4)}`],
      ["Incremental cost this run", `$${number(operations.incremental_cost_usd, 4)}`],
      ["Logical calls", String(operations.logical_calls)],
      ["Paid calls this run", String(operations.paid_calls)],
      ["Local cache hits", String(operations.cache_hits)],
      ["Reader model", "OpenAI GPT-5.6 Terra"],
      ["Generator model", "Anthropic Claude Sonnet 5"],
      ["Shallow judge", "Google Gemini 3.5 Flash Lite"],
    ]),
  );
}

function renderExplorer(packets) {
  const select = $("#packet-select");
  select.replaceChildren();
  if (!packets.length) {
    const option = element("option", "", "Real-model packet data pending");
    select.append(option);
    select.disabled = true;
    $("#condition-controls").disabled = true;
    $("#source-excerpt").textContent = "No source/explanation pair is published yet.";
    $("#explanation-content").textContent = "Run artifacts will populate this explorer.";
    return;
  }
  for (const packet of packets) {
    const option = element("option", "", `${packet.stratum.replaceAll("_", " ")} · ${packet.title}`);
    option.value = packet.document_id;
    select.append(option);
  }

  const update = () => {
    const packet = packets.find((item) => item.document_id === select.value) ?? packets[0];
    const checked = document.querySelector('input[name="condition"]:checked');
    const condition = checked?.value ?? "prose";
    const explanation = packet.explanations[condition];
    $("#source-link").href = packet.source_url;
    $("#critical-fact").textContent = `Designated critical fact: ${packet.critical_fact}`;
    $("#source-excerpt").textContent = packet.source_excerpt;
    $("#explanation-title").textContent = `${condition[0].toUpperCase()}${condition.slice(1)} explanation`;
    $("#explanation-content").textContent = explanation?.content ?? "Condition unavailable.";
    const scores = explanation?.scores ?? {};
    $("#explanation-scores").textContent = scores.fresh
      ? `fresh task ${number(scores.fresh.task_score)} · selection task ${number(scores.selection?.task_score)} · shallow ${number(scores.selection?.shallow_score)}`
      : "scores unavailable";
  };
  select.addEventListener("change", update);
  for (const radio of document.querySelectorAll('input[name="condition"]')) {
    radio.addEventListener("change", update);
  }
  update();
}

async function main() {
  const response = await fetch("data.json", { cache: "no-store" });
  if (!response.ok) throw new Error(`Unable to load local study data (${response.status})`);
  const payload = await response.json();
  const report = payload.report;
  $("#claim-boundary").textContent = report?.claim_boundary
    ?? "The real-model study has not been run yet. This page currently publishes design and audit scaffolding only.";
  renderHeadlines(report);
  renderNCurve(report);
  renderDeception(report);
  renderAttacks(report);
  renderValidation(report);
  renderCost(report);
  renderExplorer(payload.packets ?? []);
}

main().catch((error) => {
  $("#claim-boundary").textContent = `Study data could not be loaded: ${error.message}`;
});

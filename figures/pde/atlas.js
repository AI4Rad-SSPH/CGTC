"use strict";
const $ = (name) => document.getElementById(name);
const tasks = {
  advection: "Advection",
  reaction_diffusion: "Reaction–diffusion",
  burgers: "Burgers",
  allen_cahn: "Allen–Cahn",
};
const blocks = {
  A1: "16 main methods",
  F1: "Cold starts",
  B1: "Component ablations",
  V1: "Feedback access",
  H1: "Parameter sensitivity",
  H2: "Budget × target",
  P1: "Strength sweep",
  L1: "Long horizon",
  X1: "Fourth-order residual",
};
const modes = {
  common_budget: "Matched budget",
  best: "Validation best",
  last: "Last epoch",
  cold_stage2_equal100: "Cold epoch 100",
  stress_epoch250: "Epoch 250",
  stress_epoch500: "Epoch 500",
};
const params = {
  EMA_alpha: "EMA α",
  PID_gain_group_multiplier: "PID gain multiplier",
  event_freeze_epochs: "Freeze epochs",
  event_lambda_backoff: "Backoff",
  guard_delta: "Budget δ",
  guard_rho_max: "Norm cap",
  max_delta_log_lambda: "Max log step",
  physical_target_multiplier: "Target multiplier",
  fixed_lambda: "λ",
  initial_physics_precision_multiplier: "Initial precision multiplier",
  initial_physics_to_supervision_logit_ratio: "Initial physics ratio",
  initial_physics_to_supervision_weight_ratio_sum2: "Initial weight ratio",
  auxiliary_loss_scale: "Auxiliary scale",
  cagrad_alpha: "α",
  scalarization_lambda: "λ",
  relative_training_primary_constraint_relaxation: "Constraint relaxation",
  physics_bound_multiplier: "Bound multiplier",
};
const notes = {
  A1: "Each method starts from the same anchor for this equation and seed.",
  F1: "The matched checkpoint counts the actual supervised anchor duration plus 100 epochs. Cold starts use their own initial weights.",
  B1: "Each variant changes one or more controller components. Compare against the full CGTC run in the profile selector.",
  V1: "The three variants change which cases supply residual feedback.",
  H1: "Each setting changes one hyperparameter. The profile selector includes the nominal CGTC run.",
  H2: "Four settings vary the gradient budget and the residual target together.",
  P1: "Four additional settings per method. Each method uses its own parameter scale. The nominal setting is in the main methods tab.",
  L1: "These six methods continue the matched runs to 250 and 500 epochs.",
  X1: "This separate protocol uses fourth-order time differences. Its residual scale can differ from the main comparison.",
};
const colors = [
  ["12335F", "287DB6", "88CDDA", "F7F6EC", "F9C476", "DF6943", "852841"],
  ["101F38", "36467C", "834787", "DB5E71", "FCAD63", "FFF7BE"],
];
const lut = colors.map((stops) => {
  const rgb = stops.map((hex) => hex.match(/../g).map((v) => parseInt(v, 16)));
  return Array.from({ length: 1024 }, (_, k) => {
    const x = ((rgb.length - 1) * k) / 1023,
      i = Math.min(rgb.length - 2, Math.floor(x));
    return [...rgb[i].map((v, j) => Math.round(v + (rgb[i + 1][j] - v) * (x - i))), 255];
  });
});
const cache = new Map(),
  pending = new Map();
let task = "burgers",
  token = 0,
  series = [],
  timer = 0;
function deliver(key, data) {
  cache.set(key, data);
}
function deliverGroup(batch) {
  for (const [k, v] of Object.entries(batch)) deliver(k, v);
}
async function source(code) {
  if (cache.has(code)) return cache.get(code);
  const id = ATLAS.groups[code] || code;
  if (!/^[a-z_0-9]+$/.test(id)) throw Error("Unknown field");
  if (!pending.has(id)) {
    const action = new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = "./data/" + id + ".js";
      script.onload = () => {
        script.remove();
        resolve();
      };
      script.onerror = () => {
        script.remove();
        reject(Error("Missing atlas file " + id));
      };
      document.head.append(script);
    }).finally(() => pending.delete(id));
    pending.set(id, action);
  }
  await pending.get(id);
  if (!cache.has(code)) throw Error("No field in " + id);
  return cache.get(code);
}
async function decode(f, position) {
  if (typeof DecompressionStream === "undefined")
    throw Error("Open this file in a current version of Chrome, Edge, Firefox or Safari.");
  const binary = atob(await source(f.file));
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < bytes.length; i++) bytes[i] = binary.charCodeAt(i);
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate"));
  const arr = new DataView(await new Response(stream).arrayBuffer());
  if (arr.byteLength !== ATLAS.positions.length * 8192) throw Error("Field size mismatch");
  const u = new Float32Array(4096);
  for (let x = 0; x < 64; x++) {
    let running = 0;
    for (let j = 0; j < 64; j++) {
      const p = x * 64 + j;
      running = (running + arr.getUint16(8192 * position + 2 * p, true)) & 65535;
      u[j * 64 + x] = f.lo + (f.hi - f.lo) * (running / 65535);
    }
  }
  return u;
}
function map(canvas, u, err = false) {
  const ctx = canvas.getContext("2d"),
    pixels = ctx.createImageData(64, 64);
  for (let i = 0; i < u.length; i++) {
    let f = err ? u[i] / 0.85 : (u[i] + 0.1) / 1.2;
    pixels.data.set(
      lut[Number(err)][Math.max(0, Math.min(1023, Math.round(f * 1023)))],
      4 * (i ^ 4032),
    );
  }
  ctx.putImageData(pixels, 0, 0);
}
const ink = "#182339",
  line = "#D6D9DA",
  teal = "#006960",
  rust = "#A34A12";
let choices = [],
  activePair = [];
function drawTrace(c, values, j, xx, yy, pen, width, dash, base = null, tint = null) {
  c.save();
  c.beginPath();
  for (let x = 0; x < 64; x++) c.lineTo(xx(x), yy(values[64 * j + x]));
  if (base) {
    for (let x = 63; x >= 0; x--) c.lineTo(xx(x), yy(base[64 * j + x]));
    c.closePath();
    c.fillStyle = tint;
    c.fill("evenodd");
  } else {
    c.strokeStyle = pen;
    c.lineWidth = width;
    c.lineJoin = "round";
    c.lineCap = "round";
    c.setLineDash(dash);
    c.stroke();
  }
  c.restore();
}
function plotOverlay(j) {
  const sheet = $("overlay"),
    w = sheet.clientWidth,
    h = sheet.clientHeight;
  if (!w || !h) return;
  const scale = Math.min(3, window.devicePixelRatio || 1);
  if (sheet.width !== Math.round(w * scale) || sheet.height !== Math.round(h * scale)) {
    sheet.width = Math.round(w * scale);
    sheet.height = Math.round(h * scale);
  }
  const c = sheet.getContext("2d");
  c.setTransform(scale, 0, 0, scale, 0, 0);
  c.clearRect(0, 0, w, h);
  if (!activePair.length) return;
  const [{ ref, pred: a }, { pred: b }] = activePair;
  const xx = (i) => 36 + ((w - 72) * i) / 64,
    yy = (v) => 14 + ((h - 53) * (1.1 - v)) / 1.2;
  c.font = "12px monospace";
  c.textBaseline = "middle";
  c.fillStyle = "#48586d";
  c.strokeStyle = line;
  c.lineWidth = 1;
  for (const v of [0, 0.25, 0.5, 0.75, 1]) {
    c.beginPath();
    c.moveTo(xx(0), yy(v));
    c.lineTo(xx(64), yy(v));
    c.stroke();
    c.textAlign = "right";
    c.fillText(String(v), xx(0) - 6, yy(v));
  }
  c.textAlign = "center";
  for (const i of [0, 16, 32, 48, 64]) {
    c.fillText(String(i / 32 - 1).replace("-", "−"), xx(i), h - 22);
  }
  c.font = "italic 15px Georgia";
  c.fillText("x", xx(64) + 20, h - 22);
  drawTrace(c, a, j, xx, yy, null, 0, [], ref, "#ffb46f73");
  drawTrace(c, b, j, xx, yy, null, 0, [], ref, "#68d7d062");
  drawTrace(c, ref, j, xx, yy, ink, 2.6, []);
  drawTrace(c, a, j, xx, yy, rust, 2.35, [7, 5]);
  drawTrace(c, b, j, xx, yy, teal, 2.8, [1, 5]);
}
new ResizeObserver(() => plotOverlay(Number($("clock").value))).observe($("overlay"));

function profile() {
  const j = Number($("clock").value);
  $("miniClock").value = String(j);
  $("time").value = $("miniTime").value = "t = " + (j / 63).toFixed(3);
  plotOverlay(j);
  for (const { plot, ref, pred } of series) {
    const c = plot.getContext("2d"),
      w = plot.width,
      h = plot.height;
    c.clearRect(0, 0, w, h);
    const xx = (x) => 5 + (x * (w - 10)) / 64,
      yy = (y) => h - 5 - ((y + 0.1) / 1.2) * (h - 10);
    c.strokeStyle = line;
    c.lineWidth = 1.4;
    c.beginPath();
    for (const y of [0, 0.5, 1]) {
      c.moveTo(0, yy(y));
      c.lineTo(w, yy(y));
    }
    c.stroke();
    drawTrace(c, pred, j, xx, yy, null, 0, [], ref, "#68d7d082");
    drawTrace(c, ref, j, xx, yy, ink, 4.3, []);
    drawTrace(c, pred, j, xx, yy, teal, 4.6, [2, 9]);
  }
}
function stop() {
  clearInterval(timer);
  timer = 0;
  $("play").textContent = $("miniPlay").textContent = "Play";
}
for (const id of ["play", "miniPlay"])
  $(id).onclick = () => {
    if (timer) {
      stop();
      return;
    }
    timer = setInterval(() => {
      $("clock").value = (Number($("clock").value) + 1) % 64;
      profile();
    }, 155);
    $("play").textContent = $("miniPlay").textContent = "Pause";
  };
for (const id of ["clock", "miniClock"])
  $(id).oninput = () => {
    stop();
    $("clock").value = $(id).value;
    profile();
  };
document.addEventListener("visibilitychange", () => {
  if (document.hidden) stop();
});

function fillPair() {
  if (!choices.length) return;
  let a = +$("first").value,
    b = +$("second").value;
  if (a === b) {
    if (this === $("first"))
      b = activePair.length ? choices.indexOf(activePair[0]) : (a + 1) % choices.length;
    else a = activePair.length ? choices.indexOf(activePair[1]) : (b + 1) % choices.length;
  }
  $("first").value = String(a);
  $("second").value = String(b);
  activePair = [choices[a], choices[b]];
  for (const p of $("presets").children)
    p.setAttribute("aria-pressed", String(p.dataset.first == a && p.dataset.second == b));
  for (const [j, item] of activePair.entries()) {
    const { f, mae } = item;
    [mae, f.mae, f.lp95].forEach((number, i) => {
      $("pairScores").tBodies[0].rows[i].cells[j + 1].textContent = metric(number);
    });
    $(j ? "second" : "first").title = item.name;
  }
  const epochs = activePair.map((v) => v.f.epoch);
  $("pairNote").textContent =
    epochs[0] === epochs[1]
      ? "Epoch " + epochs[0] + " · Case " + $("sample").value
      : "Epochs A " + epochs[0] + " / B " + epochs[1] + " · Unequal durations";
  plotOverlay(Number($("clock").value));
}
$("first").onchange = $("second").onchange = fillPair;
function setComparison(items, block, previous) {
  choices = items;
  const lookup = Object.fromEntries(items.map((v, i) => [i, v.name]));
  const find = (method, group, variant) =>
    items.findIndex(
      ({ r }) => r.method === method && r.block === group && (!variant || r.variant === variant),
    );
  const base = find("sup", block),
    ours = find("cgtc", block);
  let left = base === -1 ? 0 : base,
    right = ours > 0 ? ours : items.length - 1;
  const presets = $("presets");
  presets.replaceChildren();
  function add(name, i, k) {
    if (i === -1 || k === -1 || i === k) return;
    const button = document.createElement("button");
    button.textContent = name;
    button.dataset.first = i;
    button.dataset.second = k;
    button.onclick = () => {
      $("first").value = i;
      $("second").value = k;
      fillPair();
    };
    presets.append(button);
  }
  if (block === "A1") {
    add("Supervision", base, ours);
    add("PCGrad", find("pcgrad", block), ours);
    add("Physics scale", find("pcgrad", block), find("pcgrad", "P1"));
    add("Conflict events", find("cgtc", "B1", "no_events"), ours);
  } else if (["H1", "H2", "P1", "B1", "V1"].includes(block)) {
    right = find("cgtc", "A1");
    if (block === "B1") left = find("cgtc", "B1", "no_events");
    add("Against full CGTC", left, right);
  }
  const oldIds = previous.map((name) => items.findIndex((r) => r.name === name));
  if (oldIds.length === 2 && oldIds.every((i) => i >= 0)) [left, right] = oldIds;
  options($("first"), lookup, left);
  options($("second"), lookup, right);
  fillPair();
}
function rowName(r, extra) {
  if (r.block === "A1" && r.task === "burgers" && r.method === "pcgrad") return "PCGrad ×1";
  if (r.block === "A1" && extra) return "CGTC · main setting";
  if (r.block === "B1" && r.variant === "no_events") return "CGTC · no conflict events";
  if (r.method === "pcgrad" && r.params.auxiliary_loss_scale === 0.001) return "PCGrad ×0.001";
  return [ATLAS.names[r.method], describe(r)].filter(Boolean).join(" · ");
}
function extraRows(seed, block, mode) {
  if (task !== "burgers") return [];
  const runs = ATLAS.runs.filter((r) => r.task === task && r.seed === seed);
  let rows = [];
  if (block === "A1") {
    rows = runs.filter(
      (r) =>
        (r.block === "P1" && r.method === "pcgrad" && r.params.auxiliary_loss_scale === 0.001) ||
        (r.block === "B1" && r.variant === "no_events"),
    );
  } else if (["H1", "H2", "P1", "B1", "V1"].includes(block)) {
    rows = runs.filter((r) => r.block === "A1" && r.method === "cgtc");
  }
  return rows.map((r) => ({ r, f: r.fields.find((f) => f.modes.includes(mode)) })).filter((v) => v.f);
}

function options(box, values, preferred) {
  box.replaceChildren(...Object.entries(values).map(([key, value]) => new Option(value, key)));
  if (Object.hasOwn(values, preferred)) box.value = preferred;
}
function describe(r) {
  if (["B1", "V1"].includes(r.block)) return r.variant.replaceAll("_", " ");
  return Object.entries(r.params)
    .map(([key, v]) => (params[key] || key) + " " + Number(v.toPrecision(5)))
    .join(" · ");
}
function showZoom(title, ref, pred, err, label) {
  stop();
  $("zoomTitle").textContent = title;
  $("zoomNote").textContent = label;
  $("zoomGrid").replaceChildren();
  for (const [name, arr] of [
    ["Reference", ref],
    ["Prediction", pred],
    ["Absolute error", err],
  ]) {
    const pane = document.createElement("div");
    pane.textContent = name;
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 64;
    pane.append(canvas);
    map(canvas, arr, arr === err);
    $("zoomGrid").append(pane);
  }
  $("zoom").showModal();
}
const metric = (n) => (n < 0.0001 ? n.toExponential(2) : n.toFixed(4));
function table(rows) {
  const maxM = Math.max(Number.EPSILON, ...rows.map((x) => x.f.mae)),
    maxP = Math.max(Number.EPSILON, ...rows.map((x) => x.f.lp95));
  $("scores").replaceChildren();
  for (const { r, f } of rows) {
    const tr = $("scores").insertRow();
    tr.insertCell().textContent = [ATLAS.names[r.method], describe(r)].filter(Boolean).join(" · ");
    tr.insertCell().textContent = f.epoch;
    for (const [value, high] of [
      [f.mae, maxM],
      [f.lp95, maxP],
    ]) {
      const cell = tr.insertCell(),
        bar = document.createElement("i"),
        label = document.createElement("span");
      bar.style.width = (value / high) * 100 + "%";
      label.textContent = metric(value);
      cell.append(bar, label);
    }
  }
}
async function display() {
  const now = ++token;
  const previous = activePair.map((v) => v.name);
  activePair = [];
  choices = [];
  $("compare").setAttribute("aria-busy", "true");
  $("compare").inert = true;
  $("scores").replaceChildren();
  $("pairNote").textContent = "Loading…";
  for (const cell of $("pairScores").querySelectorAll("td")) cell.textContent = "—";
  $("first").replaceChildren();
  $("second").replaceChildren();
  $("presets").replaceChildren();
  profile();
  const items = [];
  stop();
  series = [];
  $("cards").replaceChildren();
  const seed = Number($("seed").value),
    sample = Number($("sample").value),
    pos = ATLAS.positions.indexOf(sample);
  const block = $("block").value,
    mode = $("mode").value;
  const rows = ATLAS.runs
    .filter((r) => r.task === task && r.seed === seed && r.block === block)
    .map((r) => ({ r, f: r.fields.find((f) => f.modes.includes(mode)) }));
  $("profileTitle").textContent = tasks[task] + " profiles";
  $("title").textContent = tasks[task] + "  /  " + blocks[block];
  $("note").textContent = notes[block] + " Select a pair to inspect it next to the reference.";
  $("status").textContent = "Loading " + rows.length + " predictions…";
  $("ref").getContext("2d").clearRect(0, 0, 64, 64);
  try {
    const ref = await decode(ATLAS.references[task + seed], pos);
    if (now !== token) return;
    map($("ref"), ref);
    table(rows);
    for (let start = 0; start < rows.length; start += 6) {
      const slice = rows.slice(start, start + 6),
        preds = await Promise.all(slice.map(({ f }) => decode(f, pos)));
      if (now !== token) return;
      slice.forEach(({ r, f }, i) => {
        const pred = preds[i],
          err = pred.map((v, p) => Math.abs(v - ref[p])),
          mae = f.cases[sample - 400];
        if (Math.abs(err.reduce((a, b) => a + b, 0) / 4096 - mae) > 0.000021)
          throw Error("MAE mismatch");
        items.push({ r, f, mae, ref, pred, name: rowName(r, false) });
        const name = ATLAS.names[r.method];
        const card = document.createElement("article");
        card.tabIndex = 0;
        card.setAttribute("role", "button");
        card.setAttribute("aria-label", "Inspect " + name + " " + describe(r));
        if (r.method === "cgtc") card.className = "ours";
        card.innerHTML =
          '<div class="head"><b></b><span></span></div><div class="params"></div><div class="pair"><div>Prediction<canvas width="64" height="64"></canvas></div><div>Absolute error<canvas width="64" height="64"></canvas></div></div><canvas class="plot" width="560" height="140"></canvas>';
        card.querySelector("b").textContent = name;
        card.querySelector("span").textContent = "MAE " + metric(mae);
        card.querySelector(".params").textContent = [describe(r), "Epoch " + f.epoch]
          .filter(Boolean)
          .join(" · ");
        const [a, b, plot] = card.querySelectorAll("canvas");
        map(a, pred);
        map(b, err, true);
        series.push({ plot, ref, pred });
        card.onclick = () =>
          showZoom(
            [name, describe(r)].filter(Boolean).join("  /  "),
            ref,
            pred,
            err,
            [
              tasks[task],
              "Seed " + seed,
              "Case " + sample,
              "Epoch " + f.epoch,
              "Case MAE " + metric(mae),
            ].join("   ·   "),
          );
        card.onkeydown = (e) => {
          if (["Enter", " "].includes(e.key)) {
            e.preventDefault();
            card.click();
          }
        };
        $("cards").append(card);
      });
    }
    const more = extraRows(seed, block, mode);
    for (const { r, f } of more) {
      const pred = await decode(f, pos);
      if (now !== token) return;
      const mae = f.cases[sample - 400];
      if (Math.abs(pred.reduce((v, u, j) => v + Math.abs(u - ref[j]), 0) / 4096 - mae) > 0.000021)
        throw Error("MAE mismatch");
      items.push({ r, f, mae, ref, pred, name: rowName(r, true) });
    }
    setComparison(items, block, previous);
    $("compare").inert = false;
    $("compare").setAttribute("aria-busy", "false");
    profile();
    $("status").textContent =
      modes[mode] +
      "  ·  Seed " +
      seed +
      "  ·  Case " +
      sample +
      "  ·  " +
      rows.length +
      " field maps" +
      (more.length
        ? "  ·  " +
          more.length +
          " additional " +
          (more.length === 1 ? "reference" : "comparisons") +
          " in the profile selector"
        : "");
    if (cache.size > 90) cache.clear();
  } catch (e) {
    if (now === token) {
      series = [];
      activePair = [];
      choices = [];
      $("cards").replaceChildren();
      $("scores").replaceChildren();
      $("ref").getContext("2d").clearRect(0, 0, 64, 64);
      $("pairNote").textContent = "No data";
      $("compare").setAttribute("aria-busy", "false");
      $("status").textContent = "Could not load this selection. " + e.message;
    }
  }
}
function updateMode() {
  activePair = [];
  const sample = ATLAS.runs.find((r) => r.task === task && r.block === $("block").value);
  const keys = new Set(sample.fields.flatMap((f) => f.modes));
  const eligible = Object.fromEntries(Object.entries(modes).filter(([k]) => keys.has(k)));
  options($("mode"), eligible, keys.has("common_budget") ? "common_budget" : "stress_epoch250");
  display();
}
function updateTask(key) {
  task = key;
  for (const b of $("tabs").children) b.setAttribute("aria-pressed", String(b.dataset.task === key));
  options($("block"), task === "burgers" ? blocks : { A1: blocks.A1 }, "A1");
  updateMode();
}
for (const [key, label] of Object.entries(tasks)) {
  const b = document.createElement("button");
  b.textContent = label;
  b.dataset.task = key;
  b.onclick = () => updateTask(key);
  $("tabs").append(b);
}
$("cover").textContent =
  "16 methods across four equations. Three seeds and 100 test cases per equation.";
options($("sample"), Object.fromEntries(ATLAS.positions.map((i) => [i, i])), "400");
for (const [id, d] of [
  ["prev", -1],
  ["next", 1],
])
  $(id).onclick = () => {
    const s = $("sample");
    s.selectedIndex = (s.selectedIndex + d + s.length) % s.length;
    display();
  };
$("block").onchange = updateMode;
for (const id of ["mode", "sample", "seed"]) $(id).onchange = display;
for (const a of ATLAS.anchors) {
  const tr = $("anchors").insertRow();
  for (const n of [
    tasks[a.task],
    a.seed,
    a.actual_epochs,
    a.selected_epoch,
    Number(a.best_validation_MAE).toFixed(5),
  ])
    tr.insertCell().textContent = n;
}
updateTask(task);

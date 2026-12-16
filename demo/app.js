"use strict";

const $ = selector => document.querySelector(selector);
const all = selector => [...document.querySelectorAll(selector)];

const glyphs = {
  cost: '<path d="M12 3v18M3 6h18M7 21h10M5 6l-4 9a5 5 0 0 0 8 0L5 6Zm14 0-4 9a5 5 0 0 0 8 0l-4-9ZM1 15h8m6 0h8"/>',
  grid: '<rect x="3" y="3" width="18" height="18" rx="2"/><path d="M9 3v18m6-18v18M3 9h18M3 15h18"/>',
  pictures: '<rect x="3" y="3" width="18" height="18" rx="3"/><path d="m3 16 5-5 5 5 3-3 5 5"/><circle cx="15.5" cy="8.5" r="1.5"/>',
  sliders: '<path d="M3 7h4m5 0h9M3 17h9m5 0h4"/><circle cx="9.5" cy="7" r="2.5"/><circle cx="14.5" cy="17" r="2.5"/>',
  bars: '<path d="M4 20V9m8 11V4m8 16v-7" stroke-width="2.8"/>',
  book: '<path d="M12 6C9 4 6 4 2 5v14c4-1 7-1 10 1 3-2 6-2 10-1V5c-4-1-7-1-10 1v14"/>',
  expand: '<path d="M9 4H4v5m11-5h5v5M4 15v5h5m6 0h5v-5"/>',
  shrink: '<path d="M4 9h5V4m11 5h-5V4M9 20v-5H4m11 5v-5h5"/>',
  side: '<rect x="2" y="5" width="8" height="14" rx="1.5"/><rect x="14" y="5" width="8" height="14" rx="1.5"/>',
  split: '<path d="M8 5H4a2 2 0 0 0-2 2v10a2 2 0 0 0 2 2h4m8-14h4a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2h-4M12 2v20"/>',
  drag: '<path d="m8 7-5 5 5 5m8-10 5 5-5 5"/>',
  zoom: '<circle cx="10" cy="10" r="7"/><path d="m15 15 6 6M7 10h6m-3-3v6"/>',
  question: '<circle cx="12" cy="12" r="9"/><path d="M9.4 9a2.7 2.7 0 1 1 4.2 2.5c-1.2.7-1.6 1-1.6 2M12 17h.01"/>',
  eye: '<path d="M2 12c5-9 15-9 20 0-5 9-15 9-20 0Z"/><circle cx="12" cy="12" r="3"/>',
  reset: '<path d="M4 4v6h6M4 10a8.5 8.5 0 1 1 1 7"/>',
  focus: '<path d="M3 8V5a2 2 0 0 1 2-2h3m8 0h3a2 2 0 0 1 2 2v3M3 16v3a2 2 0 0 0 2 2h3m8 0h3a2 2 0 0 0 2-2v-3"/><circle cx="12" cy="12" r="4"/>',
  arrow: '<path d="M4 12h16m-6-6 6 6-6 6"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v5m0-9h.01"/>',
  close: '<path d="m6 6 12 12M6 18 18 6"/>',
  database: '<ellipse cx="12" cy="6" rx="8" ry="3"/><path d="M4 6v12a8 3 0 0 0 16 0V6m-16 6a8 3 0 0 0 16 0"/>'
};
const icon = name => '<svg viewBox="0 0 24 24" aria-hidden="true">' + glyphs[name] + '</svg>';
all('[data-icon]').forEach(el => el.insertAdjacentHTML("afterbegin", icon(el.dataset.icon)));
const pressed = (el, state) => el.setAttribute("aria-pressed", String(state));
const pct = value => (100 * value).toFixed(1) + "%";
const primary = study.points.find(point => point.budget === 20);

function route() {
  const page = ["#policy", "#pairs", "#cost", "#benchmark"].includes(location.hash) ? location.hash : "#challenge";
  all("main section").forEach(section => section.hidden = "#" + section.id !== page);
  all("nav a").forEach(link => {
    if (link.hash === page) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
  window.scrollTo(0, 0);
}
window.addEventListener("hashchange", route);
route();

const files = ["assets/moraine.jpg", "assets/moraine-edit.png"];
const cards = all(".photo");
const letters = ["A", "B"];
let edited = 1;
let guess = null;
let revealed = false;

function setImages() {
  cards.forEach((card, i) => {
    const src = files[Number(i === edited)];
    card.querySelector("img").src = src;
    all(".wipe img")[i].src = src;
  });
}
setImages();

function choose(index) {
  if (revealed) return;
  guess = index;
  cards.forEach((card, i) => {
    card.classList.toggle("chosen", i === guess);
    pressed(card.querySelector(".pick"), i === guess);
  });
  pressed($("#unsure"), guess === -1);
}

function comparison(sliding) {
  $("#challenge").classList.toggle("sliding", sliding);
  $(".wipe").hidden = !sliding;
  pressed($("#side"), !sliding);
  pressed($("#slider"), sliding);
  if (sliding) {
    $("#wipe").value = 50;
    $(".wipe").style.setProperty("--split", "50%");
  }
  markEdit(false);
}
$("#slider").onclick = () => comparison(true);
$("#side").onclick = () => comparison(false);
$("#wipe").oninput = event => {
  $(".wipe").style.setProperty("--split", event.target.value + "%");
  if ($(".mark")) markEdit(false);
};

function markEdit(show) {
  $(".mark")?.remove();
  pressed($("#highlight"), show);
  $("#highlight").innerHTML = icon("focus") + (show ? "Hide marker" : "Show known edit");
  if (!show) return;
  if (!$(".wipe").hidden) {
    $("#wipe").value = edited === 1 ? 25 : 85;
    $("#wipe").dispatchEvent(new Event("input"));
  }
  const frame = $(".wipe").hidden ? cards[edited].querySelector(".frame") : $(".wipe");
  frame.insertAdjacentHTML("beforeend", '<span class="mark" aria-label="Added canoe"></span>');
  frame.scrollIntoView({block:"nearest"});
}
$("#highlight").onclick = () => markEdit(!$(".mark"));

function reveal() {
  if (revealed) return;
  revealed = true;
  const answer = letters[edited];
  $("#challenge").classList.add("revealed");
  $("#guess").hidden = true;
  $("#outcome").hidden = false;
  const feedback = guess === null ? "" : guess === -1 ? "You deferred. " :
    guess === edited ? "Correct! " : "You chose " + letters[guess] + ". ";
  $("#task").innerHTML = feedback + "Image <em>" + answer + "</em> was edited.";
  $("#prompt").textContent = "AI added a red canoe. The model gave the original a higher score.";
  cards.forEach((card, index) => {
    const changed = index === edited;
    const data = primary.demo[Number(changed)];
    card.classList.remove("chosen");
    card.querySelector(".pick").hidden = true;
    card.querySelector("img").alt = changed ? "AI edit with a red canoe on the lake" : "Original view of Moraine Lake";
    const details = card.querySelector(".verdict");
    details.hidden = false;
    const reason = {
      above_t_flag: "At or above the " + primary.flag.toFixed(4) + " flag threshold.",
      in_review_band: "Between " + primary.pass.toFixed(4) + " and " + primary.flag.toFixed(4) + ".",
      below_t_pass: "At or below the " + primary.pass.toFixed(4) + " pass threshold."
    }[data.reason];
    details.innerHTML = `<div class="truth">${letters[index]} · ${changed ? "AI-edited" : "Original photo"}
      <small>${index === guess ? "Your pick" : ""}</small></div>
      <div class="scores"><div>Model score<b>${data.score.toFixed(4)}</b></div>
        <div>Forced choice<b class="${data.forced}">${data.forced}</b></div>
        <div>20% policy<b class="${data.decision}">${data.decision}</b></div></div>
      <p>${reason}</p>`;
  });
  $("#caseNote").textContent = "M3 patches · Recorded demo scores. The circle marks the known canoe edit by hand. Validation uses 116 separate images.";
  selectMethod("patches", 20);
  $("#highlight").focus({preventScroll:true});
  window.scrollTo(0, 0);
}
$("#reveal").onclick = reveal;
$("#unsure").onclick = () => choose(-1);
$("#reset").onclick = () => {
  edited = 1 - edited;
  revealed = false;
  selectMethod("patches", 20);
  $("#challenge").classList.remove("revealed");
  $("#task").innerHTML = "Which image was <em>AI-edited?</em>";
  $("#prompt").textContent = "Pick the edited photo, then compare your answer with the model’s.";
  $("#outcome").hidden = true;
  $("#guess").hidden = false;
  cards.forEach((card, i) => {
    card.querySelector(".pick").hidden = false;
    card.querySelector(".verdict").hidden = true;
    card.querySelector("img").alt = "Image " + letters[i] + ", an alpine lake below snow-covered mountains";
  });
  setImages();
  comparison(false);
  choose(null);
  $(".pick").focus({preventScroll:true});
  window.scrollTo(0, 0);
};

const lightbox = $("#lightbox");
function enlarge(i) {
  const img = cards[i].querySelector("img");
  $("#lightbox img").src = img.src;
  $("#lightbox img").alt = img.alt;
  all("#lightbox .switch button").forEach((button, index) => pressed(button, i === index));
  if (!lightbox.open) lightbox.showModal();
}
cards.forEach((card, i) => {
  card.querySelector(".pick").onclick = () => choose(i);
  card.querySelector(".zoom").onclick = () => enlarge(i);
  all("#lightbox .switch button")[i].onclick = () => enlarge(i);
});
$("#method").onclick = () => $("#about").showModal();
all("dialog").forEach(dialog => {
  dialog.querySelector(".close").onclick = () => dialog.close();
  dialog.onclick = event => {
    const box = dialog.getBoundingClientRect();
    if (event.target === dialog && (event.clientX < box.left || event.clientX > box.right ||
        event.clientY < box.top || event.clientY > box.bottom)) dialog.close();
  };
});
document.addEventListener("keydown", event => {
  if (event.ctrlKey || event.altKey || event.metaKey || event.repeat || $("#challenge").hidden ||
      $("#about").open || $("#patches").open || event.target.matches("input")) return;
  const i = letters.indexOf(event.key.toUpperCase());
  if (i >= 0) lightbox.open ? enlarge(i) : choose(i);
});
const fullscreen = $("#fullscreen");
fullscreen.hidden = !document.fullscreenEnabled;
fullscreen.onclick = async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await document.documentElement.requestFullscreen();
  } catch {
    fullscreen.hidden = true;
  }
};
document.onfullscreenchange = () => {
  fullscreen.innerHTML = icon(document.fullscreenElement ? "shrink" : "expand");
  fullscreen.title = document.fullscreenElement ? "Exit fullscreen" : "Enter fullscreen";
  fullscreen.setAttribute("aria-label", fullscreen.title);
};

const names = {whole:"M3 whole", patches:"M3 patches", grid:"M4 grid", mixture:"M4 grid + native"};
const datasets = {patches: study, ...study.variants};
let method = "patches", target = 20, filter = "all", policy = "confidence";

function selectMethod(name, value) {
  method = name;
  target = value;
  all(".methods button").forEach(b => pressed(b, b.value === name));
  all("#budgets button, #targets button").forEach(b => pressed(b, Number(b.value) === value));
  budget(datasets[name].points.find(p => p.budget === value));
  analyze(filter);
  costs();
}

function budget(point) {
  const n = study.total;
  const c = point.confidence;
  const flags = c.ai_flagged + c.false_ai_accusations;
  const categories = [
    ["Pass", n - flags - point.reviews, "#13967d"],
    ["Review", point.reviews, "#e6a039"],
    ["Flag", flags, "#395beb"]
  ];
  const cuts = point.budget === 0 ? "At zero review, all scores of 0.50 or above are flagged." :
    `Pass ≤ ${point.pass.toFixed(4)} · Flag ≥ ${point.flag.toFixed(4)} · Review scores in between.`;
  $("#breakdown").innerHTML = `
    <div class="track" aria-hidden="true">${categories.filter(([,num]) => num).map(([,num,color]) =>
      `<div style="width:${100*num/n}%;background:${color}"></div>`).join("")}</div>
    <div class="legend">${categories.map(([name,num,color]) =>
      `<span><i class="dot" style="--c:${color}"></i>${name} <b>${num}</b></span>`).join("")}</div>
    <p><strong>${point.reviews} of ${n}</strong> sent to review (${pct(point.reviews/n)}). ${cuts}</p>`;
  if (revealed && point.demo) {
    $("#breakdown").insertAdjacentHTML("beforeend", `<div class="replay">
      <strong>Separate demo pair</strong>${point.demo.map((d,i) =>
        `<span>${i === 0 ? "Original" : "AI edit"} (${d.score.toFixed(4)}) → <b class="${d.decision}">${d.decision}</b></span>`
      ).join("")}</div>`);
  }
  const labels = ["Policy", "Genuine flagged", "AI flagged", "AI passed", "Reviews", "Error among answers"];
  const methods = [
    ["Forced choice", datasets[method].baseline, 0],
    ["Random mean", point.random, point.reviews],
    ["Confidence", c, point.reviews]
  ];
  $("#table").innerHTML = `<table><thead><tr>${labels.map(label => "<th scope='col'>" + label + "</th>").join("")}</tr></thead>
    <tbody>${methods.map(([name, data, count]) => {
      const fmt = number => data === point.random ? number.toFixed(3) : number;
      const values = [fmt(data.false_ai_accusations) + " / " + study.genuine,
        fmt(data.ai_flagged) + " / " + study.edited, fmt(data.ai_passed) + " / " + study.edited,
        count + " / " + n, pct(data.selective_error) + " (" + fmt(data.errors) + " / " + (n-count) + ")"];
      return `<tr class="${data === c ? "active" : ""}"><th scope="row">${name}</th>${values.map((v,i) =>
        `<td data-label="${labels[i+1]}">${v}</td>`).join("")}</tr>`;
    }).join("")}</tbody></table>`;
  const [lo,hi] = point.range;
  const location = c.selective_error < lo ? "below" : c.selective_error > hi ? "above" : "within";
  $("#finding").innerHTML = icon("info") + (point.reviews ?
    `Confidence review made errors on ${pct(c.selective_error)} of automatic answers, ${location} the ${pct(lo)}–${pct(hi)} range from 1,000 random draws. Reviewed edits count as undetected.` :
    "With no reviews, all three policies make the same 116 decisions.");
}
function analyze(kind) {
  filter = kind;
  all("#filters button").forEach(b => pressed(b, b.dataset.kind === kind));
  const pairs = datasets[method].pairs;
  const groups = kind === "all" ? Object.values(pairs) : [pairs[kind]];
  const sum = key => groups.reduce((total, group) => total + (group[key] || 0), 0);
  const categories = [
    ["tie", "Identical scores", "#4161e8"],
    ["edited", "Edit scored higher", "#0f957f"],
    ["original", "Original scored higher", "#c98627"]
  ];
  const n = sum("tie") + sum("edited") + sum("original");
  $("#pairStats").innerHTML = `<div class="pairBody">
    <div><div class="matrix" aria-hidden="true">${categories.map(([key,,color]) =>
      `<i class="tile ${key}" style="--c:${color}"></i>`.repeat(sum(key))).join("")}</div>
      <p class="tiny">Each tile represents one original–edit pair. Bar heights show order only.</p>
    </div><div><h3>${sum("tie")} of ${n} pairs tied</h3>
      ${categories.map(([key,label,color]) =>
        `<div class="score-row"><i class="dot" style="--c:${color}"></i><span>${label}</span><b>${sum(key)}</b><small>${pct(sum(key)/n)}</small></div>`).join("")}
    </div></div>`;
  $("#tieReason").textContent = method === "whole"
    ? "The whole-image model can give two different scores on the same side of 0.50. Distinct scores alone do not guarantee correct decisions."
    : "The highest score across all views wins. An unchanged crop can win for both images. A threshold cannot separate identical scores.";
  $("#verdictCount").textContent = `At the 0.50 cutoff, both images received the same verdict in ${sum("same")} of ${n} pairs.`;
}
all("#filters button").forEach(button => button.onclick = () => analyze(button.dataset.kind));

function inspectPhoto(index) {
  const {global, patches} = study.evidence[index];
  const highest = Math.max(...patches.map(p => p.score));
  const best = patches.findIndex(p => p.score === highest);
  const winner = global >= highest ? "Full image" : "Crop " + (best + 1);
  all("#sources button").forEach((b, i) => pressed(b, i === index));
  $("#scene img").src = files[index];
  $("#scene img").alt = index ? "AI edit with added canoe" : "Original lake photo";
  $("#manual").hidden = $("#canoe").hidden = !index;
  $("#viewScores").innerHTML = `<div>Full image<b>${global.toFixed(4)}</b></div>
    <div>Top crop · #${best+1}<b>${highest.toFixed(4)}</b></div><div>Winning view<b>${winner}</b></div>`;
  $("#cropNote").innerHTML = icon("info") + "These nine overlapping crops were scored separately. The highest score determines the verdict. A high crop score cannot locate an edit.";
  function select(index) {
    all("#crops button").forEach((b, i) => pressed(b, i === index));
    const [x,y,r,b] = patches[index].box;
    Object.assign($("#cropBox").style, {
      left: x*100+"%", top: y*100+"%", width: (r-x)*100+"%", height: (b-y)*100+"%"
    });
    $("#cropBox b").textContent = "Crop " + (index+1) + " · " + patches[index].score.toFixed(4);
  }
  // Project each recorded source box into its own square preview.
  $("#crops").replaceChildren(...patches.map(({score,box}, i) => {
    const [x,y,r,b] = box;
    const button = document.createElement("button");
    button.setAttribute("aria-label", "Crop " + (i+1) + ", score " + score.toFixed(4));
    button.innerHTML = `<img alt="" src="${files[index]}" style="width:${100/(r-x)}%;height:${100/(b-y)}%;
      left:${-100*x/(r-x)}%;top:${-100*y/(b-y)}%"><span>${i+1}</span><b>${score.toFixed(4)}</b>`;
    button.onclick = () => select(i);
    return button;
  }));
  select(best);
}
all("#sources button").forEach((b,i) => b.onclick = () => inspectPhoto(i));
$("#inspect").onclick = () => {
  inspectPhoto(1);
  $("#patches").showModal();
  $("#patches").scrollTop = 0;
};

const sliders = all(".weights input");
const components = ["fp", "fn", "review"];
const number = n => String(Number(n.toFixed(6)));

function costs() {
  const weights = sliders.map(el => el.valueAsNumber);
  sliders.forEach(el => {
    $("output[for=" + el.id + "]").value = el.value;
    el.disabled = policy === "forced" && el.id === "review";
  });
  all("#presets button").forEach(b => pressed(b, b.value === weights.join(",")));
  all("#policies button").forEach(b => pressed(b, b.value === policy));
  $(".target").hidden = policy === "forced";
  const rows = Object.entries(names).map(([key, label]) => {
    const data = datasets[key];
    const point = data.points.find(p => p.budget === target);
    const metric = policy === "forced" ? data.baseline : point[policy];
    const counts = [metric.false_ai_accusations, metric.ai_passed, policy === "forced" ? 0 : point.reviews];
    const parts = counts.map((n,i) => n * weights[i]);
    return {label, counts, parts, total: +number(parts.reduce((a,b) => a+b, 0))};
  });
  const totals = rows.map(row => row.total);
  const min = Math.min(...totals), max = Math.max(...totals);
  $("#ranking").innerHTML = rows.map(({label, counts, parts, total}) => {
    const lowest = total === min;
    const badge = lowest ? '<small>' + (totals.filter(v => v === min).length > 1 ? "Tied lowest" : "Lowest") + '</small>' : "";
    return `<div class="result"><div class="row-head">${label}${badge}<b>${total}</b></div>
      <div class="bar" aria-hidden="true">${parts.map((v,i) =>
        `<i class="${components[i]}" style="width:${max ? 100*v/max : 0}%"></i>`).join("")}</div>
      <p>${number(counts[0])} false flags · ${number(counts[1])} passed edits · ${counts[2]} reviews</p></div>`;
  }).join("");
  const mode = {
    confidence: target === 20 ? "All four methods defer 23 images, so review cost cannot change their order." :
      "Actual review counts can differ at the same target.",
    random: "Random counts are means from 1,000 matched draws.",
    forced: "Forced choice sends no cases to review."
  };
  $("#assumptions").innerHTML = icon("info") + "Total cost sums the three counts multiplied by their weights. " +
    mode[policy] + " Human verdicts are unknown.";
}
all("#policies button").forEach(b => b.onclick = () => {
  policy = b.value;
  costs();
});
sliders.forEach(input => input.oninput = costs);
all("#presets button").forEach(b => b.onclick = () => {
  const preset = b.value.split(",");
  sliders.forEach((el,i) => el.value = preset[i]);
  costs();
});
function option(group, value, title, action) {
  const button = document.createElement("button");
  button.value = value;
  button.textContent = title;
  button.onclick = action;
  group.append(button);
}
for (const group of all(".methods")) {
  for (const [key, label] of Object.entries(names)) {
    option(group, key, label, () => selectMethod(key, target));
  }
}
for (const group of all("#budgets, #targets")) {
  for (const point of study.points) {
    option(group, point.budget, point.budget + "%", () => selectMethod(method, point.budget));
  }
}
selectMethod("patches", 20);

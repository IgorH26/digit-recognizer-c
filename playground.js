"use strict";

const $ = id => document.getElementById(id);
const pad = $("pad");
const ink = pad.getContext("2d", {willReadFrequently: true});
const size = pad.width;
const strokes = [];
let pointer = null, isSample = false, frame = 0;
let model, prediction, pixels;
const hiddenStages = [];
const small = document.createElement("canvas");
small.width = small.height = 112;
const scaled = small.getContext("2d", {willReadFrequently: true});

// The examples are editable strokes, fed through exactly the same pipeline as a drawing.
const samples = {
  2: "M119 153 C137 44 346 57 294 175 C263 249 122 329 112 361 Q201 340 333 350",
  3: "M124 114 C234 12 414 105 205 219 C394 192 306 436 102 333",
  5: "M326 86 L164 94 L136 220 C283 126 391 311 212 365 Q133 387 101 329",
  7: "M104 108 Q218 85 343 88 Q232 207 173 364",
  8: "M217 207 C47 118 278 15 313 108 C350 196 89 237 127 326 C166 417 402 333 217 207"
};
for (const [digit, path] of Object.entries(samples)) {
  const button = document.createElement("button");
  button.setAttribute("aria-label", "Try digit " + digit);
  button.innerHTML = '<svg viewBox="0 0 448 448" aria-hidden="true"><path d="' + path + '"/></svg>';
  button.onclick = () => {
    strokes.splice(0, strokes.length, new Path2D(path));
    isSample = true;
    redraw();
  };
  $("samples").append(button);
}

function redraw() {
  ink.clearRect(0, 0, size, size);
  ink.strokeStyle = "#fff";
  ink.lineWidth = 37;
  ink.lineCap = ink.lineJoin = "round";
  for (const stroke of strokes) ink.stroke(stroke);
  $("hint").hidden = !!strokes.length;
  $("undo").disabled = $("clear").disabled = !strokes.length;
  refresh();
}

pad.onpointerdown = event => {
  if (pointer !== null || event.button !== 0) return;
  if (isSample) strokes.length = 0;
  isSample = false;
  pointer = event.pointerId;
  pad.setPointerCapture(pointer);
  strokes.push(new Path2D());
  trace(event, true);
};
function trace(event, first = false) {
  if (event.pointerId !== pointer) return;
  const r = pad.getBoundingClientRect();
  const stroke = strokes[strokes.length - 1];
  const x = (event.clientX - r.left) * size / r.width;
  const y = (event.clientY - r.top) * size / r.height;
  if (first) stroke.moveTo(x, y);
  stroke.lineTo(x, y);
  if (!frame) frame = requestAnimationFrame(() => { frame = 0; redraw(); });
}
pad.onpointermove = event => trace(event);
pad.onpointerup = event => trace(event);
pad.onlostpointercapture = event => {
  if (pointer === event.pointerId) pointer = null;
};
function removeStroke(all) {
  pointer = null;
  isSample = false;
  if (all) strokes.length = 0;
  else strokes.pop();
  redraw();
}
$("undo").onclick = () => removeStroke(false);
$("clear").onclick = () => removeStroke(true);
document.addEventListener("keydown", event => {
  if (event.target.matches("input,select")) return;
  if (event.key === "Escape") removeStroke(true);
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z") {
    event.preventDefault();
    removeStroke(false);
  }
});

// Match MNIST's scale and centering. Only ink is stored on the canvas, so the
// dotted background never enters the classifier. Preserve the aspect ratio.
function normalize() {
  const data = ink.getImageData(0, 0, size, size).data;
  let left = size, top = size, right = -1, bottom = -1;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      if (!data[4 * (y * size + x) + 3]) continue;
      left = Math.min(left,x);
      right = Math.max(right,x);
      top = Math.min(top,y);
      bottom = y;
    }
  }
  if (right < 0) return null;
  const w = right - left + 1, h = bottom - top + 1;
  // Resize to fit 20 pixels, at four times resolution for smoother edges.
  const scale = 80 / Math.max(w,h);
  scaled.clearRect(0, 0, 112, 112);
  scaled.imageSmoothingQuality = "high";
  scaled.drawImage(pad, left, top, w, h, 56-w*scale/2, 56-h*scale/2, w*scale, h*scale);
  const alpha = scaled.getImageData(0,0,112,112).data;
  const grid = new Float32Array(784);
  let mx = 0, my = 0, mass = 0;
  for (let i = 0; i < 112 * 112; i++) {
    const value = alpha[4*i+3] / (255*16);
    const x = Math.floor(i%112/4), y = Math.floor(i/448);
    grid[28*y+x] += value;
    mx += x * value;
    my += y * value;
    mass += value;
  }
  if (!mass) return null;
  // Move the center of mass to the middle without cropping any ink.
  const shift = m => Math.max(-4, Math.min(4, Math.round(13.5 - m/mass)));
  const offset = shift(mx) + 28 * shift(my);
  const centered = new Float32Array(784);
  for (let i = 0; i < grid.length; i++) {
    if (grid[i]) centered[i+offset] = Math.round(grid[i]*255)/255;
  }
  return centered;
}

function refresh() {
  pixels = strokes.length ? normalize() : null;
  prediction = null;
  $("error").hidden = true;
  const start = performance.now();
  if (pixels) {
    try {
      prediction = DigitNetwork.predict(model, pixels);
    } catch (error) { showError(error); }
  }
  const elapsed = performance.now() - start;
  $("speed").textContent = prediction ? (elapsed < 0.1 ? "<0.1" : elapsed.toFixed(1)) + " ms" : "–";
  const digit = prediction?.digit;
  const confidence = prediction ? percent(prediction.probabilities[digit]) : "";
  $("digit").textContent = digit ?? "–";
  $("confidence").textContent = prediction ? confidence + " probability" : "Draw to begin";
  $("mobile-answer").textContent = prediction ? "Prediction  " + digit + "   ·   " + confidence : "Draw a digit to start";
  for (const [i,row] of Array.from($("bars").children).entries()) {
    const p = prediction?.probabilities[i] || 0;
    row.classList.toggle("winner", digit === i);
    row.querySelector("u").style.width = (100*p) + "%";
    row.lastElementChild.textContent = prediction ? percent(p) : "–";
  }
  const tile = $("pixels").getContext("2d");
  const rgba = tile.createImageData(28,28);
  pixels?.forEach((value,i) => rgba.data.set([255,255,255,Math.round(255*value)], i*4));
  tile.putImageData(rgba,0,0);
  renderNetwork();
}
function percent(p) {
  if (p > 0 && p < 0.00005) return "<0.01%";
  if (p >= 0.99995 && p < 1) return ">99.99%";
  return (p*100).toFixed(p === 1 ? 0 : 2) + "%";
}

// Build one stage per hidden layer. The same renderer handles a linear model
// (no hidden stages) and multi-layer models loaded from the C trainer.
for (let d = 0; d < 10; d++) {
  const row = document.createElement("div");
  row.className = "row";
  row.innerHTML = "<b>" + d + "</b><i><u></u></i><span></span>";
  $("bars").append(row);
}
const help = "Hover or tap a neuron to inspect it";
function layout() {
  const compact = window.matchMedia("(max-width:580px)").matches;
  for (const stage of hiddenStages) stage.remove();
  hiddenStages.length = 0;
  let minWidth = compact ? 170 : 350;
  model.widths.forEach((width,k) => {
    const stage = document.createElement("div");
    stage.className = "stage hidden";
    stage.innerHTML = "<h3>Hidden " + (k+1) + "</h3><div class='field'><canvas class='neurons'></canvas></div><small>" + width + " units</small>";
    const cols = Math.max(1, Math.ceil(width/16));
    const stageWidth = Math.max(compact ? 53 : 82, Math.min(cols*(compact ? 12 : 20), compact ? 120 : 180));
    stage.style.width = stageWidth + "px";
    stage.querySelector(".field").style.width = "100%";
    minWidth += stageWidth + (compact ? 7 : 44);
    const canvas = stage.querySelector("canvas");
    canvas.onpointermove = canvas.onpointerdown = event => {
      if (!prediction) return;
      const r = canvas.getBoundingClientRect();
      let closest = -1, distance = 15;
      canvas.positions.forEach(({x,y},i) => {
        const d = Math.hypot(event.clientX-r.left-x,event.clientY-r.top-y);
        if (d < distance) { closest = i; distance = d; }
      });
      $("inspect").textContent = closest < 0 ? help :
        "Layer " + (k+1) + " · Unit " + (closest+1) + " · ReLU " + prediction.hidden[k][closest].toFixed(3);
    };
    canvas.onpointerleave = e => { if (e.pointerType === "mouse") $("inspect").textContent = help; };
    hiddenStages.push(stage);
    $("flow").insertBefore(stage, $("outputs"));
  });
  $("diagram").style.minWidth = minWidth + "px";
  $("inspect").textContent = model.widths.length ? help : "Linear model · no hidden layers";
  $("params").textContent = model.layers.reduce((n,l) => n+l.weights.length+l.bias.length,0).toLocaleString("en-US");
  refresh();
}

function context(canvas) {
  const ratio = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  canvas.width = Math.round(w * ratio);
  canvas.height = Math.round(h * ratio);
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio,ratio);
  return ctx;
}
function renderNetwork() {
  if (!model) return;
  const ctx = context($("connections"));
  const origin = $("diagram").getBoundingClientRect();
  const tile = $("pixels").getBoundingClientRect();
  // Coordinates use the actual displayed boxes, including on narrow screens.
  const points = [Array.from({length:784}, (_,i) => ({
    x:tile.left-origin.left + (i%28+0.5)*tile.width/28,
    y:tile.top-origin.top + (Math.floor(i/28)+0.5)*tile.height/28
  }))];
  hiddenStages.forEach((stage,k) => {
    const canvas = stage.querySelector("canvas");
    const c = context(canvas);
    const r = canvas.getBoundingClientRect();
    const count = model.widths[k];
    const cols = Math.max(1,Math.ceil(Math.sqrt(count*r.width/r.height)));
    const rows = Math.ceil(count/cols);
    const step = Math.min(r.width/cols,r.height/rows,20);
    const radius = step * 0.38;
    const values = prediction?.hidden[k] || new Float32Array(count);
    const peak = Math.max(1e-10,...values);
    canvas.positions = Array.from(values,(value,i) => {
      const x = r.width/2 + ((i%cols)-(cols-1)/2)*step;
      const y = r.height/2 + (Math.floor(i/cols)-(rows-1)/2)*step;
      const t = Math.sqrt(value/peak);
      c.fillStyle = value === 0 ? "#e1e3df" : "rgb(255,"+(199-119*t)+","+(157-142*t)+")";
      c.beginPath();
      c.arc(x,y,radius,0,Math.PI*2);
      c.fill();
      c.strokeStyle = "#fff";
      c.lineWidth = Math.min(1.5,radius/3);
      c.stroke();
      return {x,y};
    });
    points.push(canvas.positions.map(p => ({x:r.left-origin.left+p.x,y:r.top-origin.top+p.y})));
  });
  points.push(Array.from($("bars").children, row => {
    const r = row.getBoundingClientRect();
    return {x:r.left-origin.left-3,y:r.top-origin.top+r.height/2};
  }));
  if (!prediction) return;

  // A full mesh would obscure the neurons. For each visible destination, find
  // its strongest incoming term x[i] * w[i,j]. Show only a subset for wide layers.
  const values = [pixels,...prediction.hidden, prediction.probabilities];
  model.layers.forEach((layer,k) => {
    const links = [];
    let max = 0;
    const stride = Math.max(1,Math.ceil(layer.out/96));
    for (let j = 0; j < layer.out; j+=stride) {
      let best = 0, index = 0;
      for (let i = 0; i < layer.in; i++) {
        const term = values[k][i]*layer.weights[i*layer.out+j];
        if (Math.abs(term) > Math.abs(best)) { best = term; index = i; }
      }
      if (!best) continue;
      max = Math.max(max,Math.abs(best));
      links.push({from:points[k][index],to:points[k+1][j],term:best,active:values[k+1][j] > 0.001});
    }
    for (const {from:a,to:b,term,active} of links) {
      const mid = (a.x+b.x)/2;
      ctx.strokeStyle = term > 0 ? "#f4622b" : "#477abc";
      ctx.globalAlpha = active ? 0.17+0.52*Math.abs(term)/max : 0.12;
      ctx.lineWidth = active ? 1.25 : 0.8;
      ctx.beginPath();
      ctx.moveTo(a.x,a.y);
      ctx.bezierCurveTo(mid,a.y,mid,b.y,b.x,b.y);
      ctx.stroke();
    }
  });
}

function showError(error) {
  $("error").hidden = false;
  $("error").textContent = error.message;
}
function chooseModel() {
  const entry = bundledModels[$("model").selectedIndex];
  try {
    model = entry.network || DigitNetwork.load(Uint8Array.from(atob(entry.data), c => c.charCodeAt(0)));
    $("accuracy").textContent = entry.test == null ? "Unknown" : entry.test.toFixed(2) + "%";
    layout();
  } catch (error) { showError(error); }
}
const shapeText = name => name === "none" ? "Linear" : name.replaceAll("x"," × ");
for (const entry of bundledModels) $("model").add(new Option(shapeText(entry.shape),entry.shape));
$("model").onchange = chooseModel;
$("load").onclick = () => $("file").click();
$("file").onchange = async () => {
  const file = $("file").files[0];
  if (!file) return;
  try {
    if (file.size > 64000170) throw new Error("Please choose a smaller model (up to 16 million parameters).");
    const network = DigitNetwork.load(new Uint8Array(await file.arrayBuffer()));
    bundledModels.push({network});
    $("model").add(new Option(file.name + " · " + shapeText(network.shape),"file-"+bundledModels.length));
    $("model").selectedIndex = bundledModels.length-1;
    chooseModel();
  } catch (error) { showError(error); }
  $("file").value = "";
};
chooseModel();
$("samples").querySelector('[aria-label="Try digit 7"]').click();
new ResizeObserver(renderNetwork).observe($("diagram"));
window.matchMedia("(max-width:580px)").addEventListener("change",layout);

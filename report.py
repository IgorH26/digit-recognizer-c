"""Turn the three CSV files from ./learn compare into an offline report."""

import argparse
import csv
import json
import re
from pathlib import Path


def rows(path):
    with path.open(newline="", encoding="utf-8") as source:
        yield from csv.DictReader(source)


def read_models(directory):
    # Join by architecture so sorting the comparison never mixes up the curves.
    models = {}
    for row in rows(directory / "summary.csv"):
        key = row["layers"]
        if not re.fullmatch(r"none|[1-9][0-9]*(?:x[1-9][0-9]*)*", key):
            raise ValueError(f"Invalid architecture {key}")
        if key in models:
            raise ValueError(f"Duplicate architecture {key}")
        matrices = {"comparison": [[0] * 10 for _ in range(10)]}
        if row.get("test_count"):
            matrices["test"] = [[0] * 10 for _ in range(10)]
        models[key] = dict(row, comparison=[], full=[], matrices=matrices)
    if not models:
        raise ValueError("No models in summary.csv")

    for row in rows(directory / "epochs.csv"):
        phase = row["phase"]
        prefix = "validation" if phase == "comparison" else "online"
        curve = models[row["layers"]][phase]
        if int(row["epoch"]) != len(curve) + 1:
            raise ValueError(f"Unexpected epoch order for {row['layers']} in {phase}")
        curve.append([float(row[f"{prefix}_accuracy"]), float(row[f"{prefix}_loss"])])

    for row in rows(directory / "confusion.csv"):
        matrix = models[row["layers"]]["matrices"][row.get("phase", "comparison")]
        matrix[int(row["actual"])][int(row["predicted"])] = int(row["count"])

    for model in models.values():
        for phase in ("comparison", "full"):
            if len(model[phase]) != int(model["epochs"]):
                raise ValueError(f"Incomplete {phase} history for {model['layers']}")
        for phase, matrix in model["matrices"].items():
            group = "validation" if phase == "comparison" else "test"
            correct = sum(row[d] for d, row in enumerate(matrix))
            if sum(map(sum, matrix)) != int(model[f"{group}_count"]) or correct != int(
                model[f"{group}_correct"]
            ):
                raise ValueError(
                    f"Confusion counts disagree for {model['layers']} in {group}"
                )
    return list(models.values())


PAGE = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Digit recognizer | Architecture comparison</title>
<style>
* { box-sizing:border-box }
body { margin:auto; max-width:1100px; padding:4vw 3vw; background:#f3f6fa; color:#152641;
       font:15px/1.5 system-ui,sans-serif; font-variant-numeric:tabular-nums }
header { padding:0 6px }
h1,h2,p,#legend { margin:0; overflow-wrap:anywhere }
h1 { font-size:clamp(28px,4vw,44px); letter-spacing:-.04em }
h2 { font-size:20px; letter-spacing:-.025em }
p { color:#435571; margin-top:8px; max-width:90ch }
small { color:#00665d; font-weight:750; letter-spacing:.14em }
section { margin:20px 0; padding:clamp(12px,2.4vw,28px); border:1px solid #dfe5ee;
          background:white; border-radius:16px; box-shadow:0 4px 10px #173a5805 }
.flex, #legend { display:flex; flex-wrap:wrap; align-items:center; gap:8px 18px }
.flex { justify-content:space-between }
select,button { color:inherit; font:inherit; cursor:pointer }
select { background:white; border:1px solid #b6c4d5; border-radius:7px; padding:6px; max-width:100% }
button { border:0; background:none; padding:8px 0 }
button:hover { color:#00665d }
.scroll { overflow:auto; margin:14px 0 }
table { width:100%; white-space:nowrap; border-collapse:collapse; text-align:right; font-size:14px }
td,th { padding:10px; border-bottom:1px solid #e8edf4 }
th { color:#435571; font-size:13px }
th:first-child,td:first-child { text-align:left }
[aria-sort=ascending] button:after { content:" ↑" }
[aria-sort=descending] button:after { content:" ↓" }
.best { background:#ebf9f5; color:#065953 }
#legend { margin-top:12px; font-size:14px }
#legend button { overflow-wrap:anywhere }
#legend [aria-pressed=false] { text-decoration:line-through; color:#65758a }
i { display:inline-block; width:10px; height:10px; margin-right:6px; border-radius:50% }
svg { display:block; width:100%; height:260px; margin-top:10px; font:12px system-ui; fill:#526682 }
#matrix { border-spacing:2px; border-collapse:separate; text-align:center; table-layout:fixed;
          font-size:clamp(10px,1.3vw,14px) }
#matrix th,#matrix td { padding:6px 0; border:0; text-align:center; border-radius:4px; font-size:inherit }
#matrix td:last-child,#matrix th:last-child { width:13%; font-weight:bold }
#matrix th:first-child { width:6% }
#matrix td:hover { outline:2px solid #152641 }
@media (max-width:560px) {
  #scores :is(th,td):first-child { position:sticky; left:0; background:white;
                                  box-shadow:1px 0 #e8edf4; white-space:normal; overflow-wrap:anywhere; min-width:74px }
  #matrix { border-spacing:1px }
}
</style>
<header>
  <small>DIGIT RECOGNIZER &nbsp; / &nbsp; 0–9</small>
  <h1>Architecture comparison</h1>
  <p id="method"></p>
</header>
<section>
  <h2>Accuracy and speed</h2>
  <p id="takeaway"></p>
  <div class="scroll"><table id="scores">
    <thead><tr></tr></thead><tbody></tbody>
  </table></div>
  <p>Click a heading to sort. Each number in a layout gives the width of one hidden layer.
     Speed and time cover training on the full dataset, excluding loading and validation.</p>
</section>
<section>
  <div class="flex">
    <h2>Learning curves</h2>
    <select id="metric" aria-label="Learning curve metric">
      <option>Validation accuracy</option><option>Validation loss</option>
      <option>Full training accuracy</option><option>Full training loss</option>
    </select>
  </div>
  <p>Click a layout to hide or show its curve. Hover over a marker to see its score.</p>
  <div id="legend"></div>
  <svg id="chart" role="img" aria-label="Metric by epoch for each architecture"></svg>
  <p id="explain"></p>
</section>
<section>
  <div class="flex">
    <h2>Which digits get confused?</h2>
    <div class="flex">
      <select id="phase" aria-label="Dataset for confusion matrix"><option value="comparison">Validation</option></select>
      <select id="layout" aria-label="Hidden layers for confusion matrix"></select>
    </div>
  </div>
  <p id="mistakes"></p>
  <div class="scroll"><table id="matrix" aria-label="Digit confusion matrix"></table></div>
  <p>Rows show the true digit. Columns 0–9 show the predicted digit.
     Green counts correct answers and orange counts mistakes. The last column shows the percentage correct for each true digit.</p>
</section>
<script>
const models = __MODELS__;
const $ = id => document.getElementById(id);
const fmt = (n, digits=0) => Number(n).toLocaleString('en-US', {
  minimumFractionDigits:digits, maximumFractionDigits:digits
});
const pct = n => fmt(n, 2) + '%';
const colors = ['#00796c','#3954d1','#cd501b','#923bb0','#9c7300','#b31f5d'];
models.forEach((m,i) => m.color = colors[i] || `hsl(${i * 137 % 360} 70% 36%)`);
const best = models.reduce((a,b) => +a.validation_correct >= +b.validation_correct ? a : b);
const fastest = models.reduce((a,b) => +a.full_images_per_second >= +b.full_images_per_second ? a : b);
const tested = Boolean(best.test_count);
$('method').textContent = `Each layout trained for ${best.epochs} epochs on the same ${fmt(best.train_count)} images. Validation scores use ${fmt(best.validation_count)} held-out images at the final epoch. The saved models trained again from scratch on all ${fmt(best.full_count)} images. ` +
  (tested ? `Test scores measure the saved models on ${fmt(best.test_count)} separate images. Use validation scores to choose a layout.` :
            'Their accuracy on new data remains unknown.');
const describe = m => m.layers === 'none' ? 'The model without hidden layers' : `The ${m.layers} model`;
$('takeaway').textContent = `${describe(best)} scored ${pct(best.validation_accuracy)} on validation with ${fmt(best.validation_correct)} correct predictions.`;
if (models.length > 1) {
  const gap = best.validation_correct - fastest.validation_correct;
  $('takeaway').textContent += fastest === best ? ' It also trained fastest.' :
    ` ${describe(fastest)} trained fastest, processing ${fmt(fastest.full_images_per_second / best.full_images_per_second,2)}× as many images per second ` +
    (gap ? `with ${fmt(gap)} fewer correct predictions.` : 'with the same number of correct predictions.');
}

const columns = [
  ['Hidden layers','layers',String], ['Validation','validation_accuracy',pct],
  ['Val. loss','validation_loss',n=>fmt(n,4)],
  ['Parameters','parameters',fmt], ['Images/s','full_images_per_second',fmt],
  ['Seconds','full_training_seconds',n=>fmt(n,3)], ['Saved model','model',String]
];
if (tested) {
  columns.splice(2,0,['Test','test_accuracy',pct]);
  $('phase').add(new Option('Test','test',true,true));
}
const heading = $('scores').tHead.rows[0];
let sortKey, direction;
function rank(key) {
  direction = key === sortKey ? -direction : (['validation_accuracy','test_accuracy','full_images_per_second'].includes(key) ? -1 : 1);
  sortKey = key;
  columns.forEach(([,k],i) => heading.cells[i].setAttribute('aria-sort',
    k !== key ? 'none' : direction > 0 ? 'ascending' : 'descending'));
  const body = $('scores').tBodies[0];
  body.replaceChildren();
  const compare = (a,b) => ['layers','model'].includes(key)
    ? a[key].localeCompare(b[key], 'en', {numeric:true}) : a[key] - b[key];
  for (const m of models.slice().sort((a,b) => direction * compare(a,b))) {
    const row = body.insertRow();
    if (m.validation_correct === best.validation_correct) row.className = 'best';
    for (const [,k,format] of columns) row.insertCell().textContent = format(m[k]);
  }
}
for (const [label,key] of columns) {
  const button = document.createElement('button');
  button.textContent = label;
  button.onclick = () => rank(key);
  heading.appendChild(document.createElement('th')).append(button);
}
rank('validation_accuracy');

for (const [i,m] of models.entries()) {
  const label = document.createElement('button');
  label.setAttribute('aria-pressed','true');
  label.onclick = () => {
    if (!m.hidden && models.filter(item => !item.hidden).length === 1) return;
    m.hidden = !m.hidden;
    label.setAttribute('aria-pressed',String(!m.hidden));
    plot();
  };
  const dot = document.createElement('i');
  dot.style.backgroundColor = m.color;
  label.append(dot,m.layers);
  $('legend').append(label);
  $('layout').add(new Option(m.layers,i,false,m === best));
}

function plot() {
  const choice = $('metric').selectedIndex, loss = choice % 2, full = choice >= 2;
  const visible = models.filter(m => !m.hidden);
  const curves = visible.map(m => (full ? m.full : m.comparison).map(epoch => epoch[loss]));
  const width = $('chart').clientWidth, count = curves[0].length;
  let low = Infinity, high = -Infinity;
  for (const curve of curves) for (const v of curve) {
    low = Math.min(low,v); high = Math.max(high,v);
  }
  const pad = Math.max((high-low)*.08, loss ? .001 : .1);
  low = Math.max(0,low-pad); high = Math.min(loss ? Infinity : 100,high+pad);
  const x = i => 65 + (width-80) * (count === 1 ? .5 : i/(count-1));
  const y = v => 210 - 195 * (v-low)/(high-low);
  let svg = '';
  for (let i=0; i<=4; i++) {
    const t = low + i*(high-low)/4;
    svg += `<path d="M65 ${y(t)}H${width-15}" stroke="#e1e7ef"/>
      <text x="58" y="${y(t)+4}" text-anchor="end">${loss ? fmt(t,4) : pct(t)}</text>`;
  }
  const ticks = Math.min(count-1, Math.max(1,Math.floor((width-80)/54)));
  for (let j=0; j<=ticks; j++) {
    const i = Math.round(j*(count-1)/(ticks || 1));
    svg += `<text x="${x(i)}" y="232" text-anchor="middle">${i+1}</text>`;
  }
  svg += `<text x="${width/2}" y="256" text-anchor="middle">Epoch</text>`;
  curves.forEach((curve,k) => {
    const points = curve.map((v,i)=>x(i)+','+y(v)).join(' ');
    svg += `<polyline fill="none" stroke="${visible[k].color}" stroke-width="2.5" points="${points}"/>`;
    if (count < 80) curve.forEach((v,i) => {
      svg += `<circle cx="${x(i)}" cy="${y(v)}" r="3" fill="${visible[k].color}"><title>${visible[k].layers} · Epoch ${i+1} · ${loss ? fmt(v,4) : pct(v)}</title></circle>`;
    });
  });
  $('chart').innerHTML = svg;
  $('explain').textContent = (loss ? 'Lower cross-entropy loss is better.' : 'Higher accuracy is better.') +
    (full ? ' Training metrics use predictions made before each image updates the weights.' :
            ' Validation metrics use fixed weights after each epoch.');
}
$('metric').onchange = plot;
new ResizeObserver(plot).observe($('chart'));

function digits() {
  const matrix = models[$('layout').value].matrices[$('phase').value];
  const table = $('matrix');
  table.replaceChildren();
  const heading = table.insertRow();
  for (const label of ['',0,1,2,3,4,5,6,7,8,9,'%']) {
    heading.appendChild(document.createElement('th')).textContent = label;
  }
  let worst = 0, pair;
  matrix.forEach((counts,i) => counts.forEach((n,j) => {
    if (i !== j && n > worst) { worst = n; pair = [i,j]; }
  }));
  matrix.forEach((counts,i) => {
    const row = table.insertRow(), total = counts.reduce((a,b) => a+b,0);
    row.appendChild(document.createElement('th')).textContent = i;
    counts.forEach((n,j) => {
      const cell = row.insertCell();
      cell.textContent = n;
      cell.title = `Actual ${i}, predicted ${j} · ${n} of ${total}`;
      cell.style.background = i === j ? `rgba(20,178,142,${.38*n/(total||1)})`
                                      : `rgba(249,125,55,${.6*n/(worst||1)})`;
    });
    row.insertCell().textContent = total ? fmt(counts[i]/total*100,1) : '—';
  });
  $('mistakes').textContent = worst ? `The most frequent error was reading ${pair[0]} as ${pair[1]} (${fmt(worst)} ${worst===1 ? 'image' : 'images'}).` :
    'Every digit was recognized correctly.';
}
$('layout').onchange = digits;
$('phase').onchange = digits;
digits();
</script>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=Path("results"))
    directory = parser.parse_args().directory
    try:
        # Keep file paths and labels inside the JSON even if they contain </script>.
        data = json.dumps(
            read_models(directory), separators=(",", ":"), allow_nan=False
        )
        page = PAGE.replace("__MODELS__", data.replace("<", r"\u003c"))
        output = directory / "index.html"
        output.write_text(page, encoding="utf-8")
    except (OSError, KeyError, ValueError, IndexError, TypeError) as error:
        parser.error(str(error))
    print(f"Open {output.resolve().as_uri()}")


if __name__ == "__main__":
    main()

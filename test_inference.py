"""Run python3 test_inference.py with a C compiler and Node.js installed."""

import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Reuse the trainer's actual decoder and predictor. Each line contains a digit,
# its normalized inputs and the values of every neuron ordered by layer.
REFERENCE = r"""
#define main trainer_main
#include "learn.c"
#undef main

int main(int argc, char **argv) {
  Network net = load_model(argv[1]);
  for (int i = 2; i < argc; i++) {
    Image img;
    load(argv[i], &img);
    printf("%d", predict(&net, &img, NULL));
    for (int j = 0; j < INPUT; j++) printf(" %.9g", img.x[j]);
    for (int k = 0; k <= net.shape.depth; k++)
      for (int j = 0; j < net.layers[k].out; j++)
        printf(" %.9g", net.layers[k].values[j]);
    putchar('\n');
  }
  free_network(&net);
}
"""

CHECK = r"""
const assert = require("node:assert/strict");
const fs = require("node:fs");
require("./inference.js");
const {load, predict} = DigitNetwork;
const bytes = fs.readFileSync(process.argv[1]);
const model = load(bytes);
assert.throws(() => load(bytes.subarray(1)));
assert.throws(() => load(bytes.subarray(0, -1)));
bytes.fill(255, bytes.length - 4); // NaN in the final bias
assert.throws(() => load(bytes));
assert.throws(() => predict(model, new Float32Array(784).fill(NaN)));

for (const line of fs.readFileSync(0, "utf8").trim().split("\n")) {
  const numbers = line.split(" ").map(Number);
  const result = predict(model, Float32Array.from(numbers.slice(1, 785)));
  assert.equal(result.digit, numbers[0]);
  assert.deepEqual(result.hidden.map(a => a.length), model.widths);
  assert.equal(result.probabilities.length, 10);
  let i = 785;
  for (const layer of [...result.hidden, result.probabilities]) {
    for (const value of layer) {
      const expected = numbers[i++];
      assert.ok(Math.abs(value - expected) <= 1e-6 * Math.max(1, Math.abs(expected)),
                `${model.shape} neuron ${i - 785}: got ${value}, expected ${expected}`);
    }
  }
  assert.equal(i, numbers.length);
}
"""


def main():
    images = [min((ROOT / "answer_img_small" / str(d)).glob("*.png")) for d in range(10)]
    models = [ROOT / "digits.bin", ROOT / "digits-legacy.bin",
              *sorted((ROOT / "results").glob("*.bin"))]
    with tempfile.TemporaryDirectory() as work:
        executable = Path(work) / "reference"
        subprocess.run(["cc", "-std=c11", "-x", "c", "-", "-o", executable, "-lm"],
                       input=REFERENCE.encode(), cwd=ROOT, check=True)
        for model in models:
            data = subprocess.check_output([executable, model, *images], cwd=ROOT)
            subprocess.run(["node", "-e", CHECK, model], input=data, cwd=ROOT, check=True)
    print(f"C and JavaScript agree on all activations for {len(models)} models × {len(images)} digits.")


if __name__ == "__main__":
    main()

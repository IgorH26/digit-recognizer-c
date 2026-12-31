// Browser counterpart of load_model() and predict() in network.h.
// Plain scripts work when index.html is opened directly from disk.
globalThis.DigitNetwork = (() => {
  "use strict";

  function load(bytes) {
    if (!(bytes instanceof Uint8Array)) throw new TypeError("Expected model bytes.");

    // At most 32 four-digit widths, separated by x, plus the header and LF.
    const header = String.fromCharCode(...bytes.subarray(0, 170));
    const match = /^digits-v1 (none|[1-9]\d{0,3}(?:x[1-9]\d{0,3}){0,31})\n/.exec(header);
    // The original fixed 16x16 model used no header at all.
    if (!match && (header.startsWith("digits-") || bytes.length !== 52008)) {
      throw new Error("Unrecognized model. Choose a .bin file saved by learn.");
    }
    const shape = match ? match[1] : "16x16";
    const offset = match ? match[0].length : 0;
    const widths = shape === "none" ? [] : shape.split("x").map(Number);
    const sizes = [784, ...widths, 10];
    let count = 0;
    for (let k = 1; k < sizes.length; k++) {
      count += (sizes[k - 1] + 1) * sizes[k]; // Weights plus one bias per output.
    }
    if (widths.some(n => n > 4096) || count > 16000000 || bytes.length !== offset + count * 4) {
      throw new Error("Model size does not match a supported architecture.");
    }

    // Copy to a four-byte aligned buffer before reading the native C floats.
    const values = new Float32Array(new Uint8Array(bytes.subarray(offset)).buffer);
    if (!values.every(Number.isFinite)) throw new Error("Invalid model weights.");
    let pos = 0;
    function take(n) {
      const part = values.subarray(pos, pos + n);
      pos += n;
      return part;
    }
    const layers = sizes.slice(1).map((out, k) => ({
      in: sizes[k], out, weights: take(sizes[k] * out), bias: take(out)
    }));
    return {shape, widths, layers};
  }

  function predict(model, pixels) {
    if (!(pixels instanceof Float32Array) || pixels.length !== 784 ||
        !pixels.every(x => x >= 0 && x <= 1)) {
      throw new Error("Expected 784 grayscale pixels in [0, 1].");
    }
    const hidden = [];
    let x = pixels;
    for (const layer of model.layers) {
      const y = layer.bias.slice();
      for (let i = 0; i < layer.in; i++) {
        if (x[i] === 0) continue;
        const row = i * layer.out;
        for (let j = 0; j < layer.out; j++) {
          // C rounds the product to float, then rounds the sum when stored.
          y[j] += Math.fround(x[i] * layer.weights[row + j]);
        }
      }
      if (!y.every(Number.isFinite)) throw new Error("Model activation overflow.");
      if (hidden.length < model.widths.length) {
        for (let j = 0; j < y.length; j++) y[j] = Math.max(0, y[j]);
        hidden.push(y); // Post-ReLU values, exactly what the next layer sees.
      }
      x = y;
    }

    // Subtract the largest output score to avoid overflow in softmax.
    const peak = Math.max(...x);
    const digit = x.indexOf(peak);
    let sum = 0;
    for (let i = 0; i < x.length; i++) {
      x[i] = Math.exp(Math.fround(x[i] - peak));
      sum = Math.fround(sum + x[i]);
    }
    for (let i = 0; i < x.length; i++) x[i] /= sum;
    return {digit, probabilities: x, hidden};
  }

  return {load, predict};
})();

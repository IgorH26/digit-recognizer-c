# Digit Lab v1.0 · Digit recognizer in C

**[Download the offline demo for v1.0](https://github.com/IgorH26/digit-recognizer-c/raw/refs/tags/v1.0/dist/digit-lab-v1.0.zip)**

Extract the ZIP and open `index.html` in your browser. If you already have the repository, open [index.html](index.html) locally. All six trained networks run offline without a server or installation.

The 64 × 32 network recognized **9,733 of 10,000 test images**. Switch networks while drawing to see how the smaller models respond.

## Try the network

1. Draw one digit with your mouse, pen or finger. The first stroke replaces the example. Use **Undo** (Ctrl+Z or Cmd+Z) to remove a stroke and **Clear** (Escape) to start over.
2. Watch the 28 × 28 input, hidden units and ten output probabilities change as you draw. Hover or tap a neuron to inspect its ReLU value. Colors are scaled independently for each layer. The lines show selected strong contributions to each unit, with orange for positive and blue for negative.
3. Switch **Model** to compare the same drawing across architectures. **Load model** reads a local `.bin` from the C trainer. Imported files have no test score attached. Reload the page to discard them.
4. Use **Model comparison** for the validation curves, timing and confusion matrices.

The displayed probability describes the current drawing. The 97.33% test accuracy for the 64 × 32 model was measured on 10,000 dataset images. Your own handwriting may give different results. Inference time covers the browser's forward pass, excluding canvas processing and rendering.

[playground.js](playground.js) fits the ink inside a 20 × 20 region, centers it by pixel mass and converts it to 784 normalized grayscale inputs. [inference.js](inference.js) uses the C model's stored weights, biases and layer sizes for local prediction. Run `python3 test_inference.py` with Node.js and a C compiler to compare the browser and C activations on real digit images.

## Model experiments

Choose how many hidden layers to use and how wide each one should be. Train from scratch, compare performance, and inspect mistakes on handwritten digits.

**[Open the interactive report](results/index.html)** in a browser to explore the six trained models. It works offline. Click column headings to sort, toggle the learning curves, or choose a model and dataset to see its mistakes.

## Build and compare

From the project directory on Linux, run these commands to build the C program and repeat the default experiment. The optional report uses Python 3 and its standard library.

```sh
cc -std=c11 -O3 -Wall -Wextra learn.c -o learn -lm
./learn compare
python3 report.py
python3 export_models.py
```

Open `results/index.html` in a browser. The last command refreshes the playground's offline weights in `models.js`. Reload the playground after exporting. For a different experiment directory, use `python3 export_models.py depth` or load a single file through the playground. The trainer prints scores and speed even without Python. Run `./learn --help` for the available commands.

### Choose the hidden layers

Each number is the neuron count in one hidden layer. Separate layers with `x` and separate models with spaces. The program supplies the 784 inputs and 10 outputs.

| Argument | Hidden layers | Network |
|---|---:|---|
| `none` | 0 | 784 → 10 |
| `32` | 1 | 784 → 32 → 10 |
| `64x32` | 2 | 784 → 64 → 32 → 10 |
| `64x32x16` | 3 | 784 → 64 → 32 → 16 → 10 |

To study depth, keep the first layer fixed and add one layer at a time. For a width experiment, try `16 32 64 128` instead. Use a new output directory to keep the previous experiment.

```sh
./learn compare 32 32x16 32x16x16 --epochs 15 --out depth
python3 report.py depth
```

Training accepts up to 32 hidden layers, 4,096 neurons per layer and 16 million parameters. Deep networks can be harder to train. If loss explodes, try a lower initial learning rate such as `--rate 0.005`. Keep the rate and epoch count fixed when comparing architectures.

## Recorded experiment

All six models ran for 15 epochs in each phase with an initial learning rate of 0.02. Training times below cover only the full fit, excluding loading, validation and testing.

| Layers | Parameters | Validation | Test | Training time | Images/s |
|---|---:|---:|---:|---:|---:|
| 64x32 | 52,650 | 97.10% | 97.33% | 9.49 s | 94,817 |
| 32 | 25,450 | 96.43% | 96.97% | 6.46 s | 139,229 |
| 32x16 | 25,818 | 96.13% | 96.70% | 8.45 s | 106,545 |
| 32x16x16 | 26,090 | 96.07% | 96.55% | 7.20 s | 124,920 |
| 16x16 | 13,002 | 94.95% | 94.80% | 6.83 s | 131,789 |
| 16 | 12,730 | 94.87% | 95.78% | 5.81 s | 154,848 |

**64x32** led on validation and recognized 9,733 of 10,000 test images. Its most frequent error was reading a 4 as a 9, which happened 16 times. **32** used about half as many parameters and trained about 47% more images per second, with 36 fewer correct test predictions. Adding one or two 16-neuron layers after 32 reduced validation accuracy in this run. These are single runs with fixed seeds. Small score differences can change with initialization and timings vary with system load.

## What the scores mean

1. **Comparison** uses a shared 54,000-image training subset. After each epoch the program freezes the weights and measures accuracy and cross-entropy loss on the same 6,000 held-out images. It ranks models by final validation accuracy, favoring fewer parameters on ties.
2. **Full training** starts each architecture again from scratch and fits all 60,000 training images, including the 6,000 used for validation. Each model gets its own file, such as `results/64x32.bin`.
3. **Testing** reloads each saved file and scores it on 10,000 separate images. Use validation to choose the architecture and reserve test scores for checking final performance. Repeatedly tuning against test scores can make them overly optimistic.

The loader sorts filenames before shuffling. Seeds 42, 43 and 44 control the split, initial weights and epoch shuffles separately. The order of models on the command line has no effect on their scores. Different C libraries can produce different random sequences.

Online training accuracy counts predictions immediately before each image updates the network. The speed tracker measures the training loop including shuffling. Elapsed time also includes validation within that phase. Larger models can cost more time and memory even when their accuracy is similar.

### Files to analyze

- [summary.csv](results/summary.csv) lists final scores, parameter counts, times, throughput and saved model filenames.
- [epochs.csv](results/epochs.csv) records both phases. If training loss keeps falling while validation loss rises in the comparison phase, the model may be overfitting.
- [confusion.csv](results/confusion.csv) counts each true digit and predicted digit pair. Diagonal entries are correct predictions.
- [index.html](results/index.html) embeds the data. Regenerate it with `python3 report.py DIRECTORY` after each comparison. Reusing an output directory replaces its CSV files and any matching model files.

## Train or use one model

```sh
./learn train --layers 64x32 --epochs 15 --out my-model.bin
./learn predict my-model.bin answer_img_small/7/101.png
./learn evaluate 'answer_img_large/.xdp-Unconfirmed 105937/testing' results/32.bin results/64x32.bin
```

`train` skips the comparison phase and trains on the entire training folder. It prints per-digit accuracy when test data is available. The positional form `./learn train answer_img_large 15 64x32` also works. Without arguments, `./learn train` uses `16x16` and replaces `digits.bin`. The current `digits.bin` is a copy of the winning 64x32 model. The earlier 54,000-image model is preserved in `digits-legacy.bin` with its [original log](training.log).

`./learn answer_img_small/7 101.png` still loads `digits.bin`. Use a 28 × 28 image with light strokes on a black background. The percentages describe the model's softmax probabilities for that image. Model files store native floats, so use a compatible machine to reload them.

## Use another dataset

`--data DIR` and `--test DIR` each expect ten folders named 0 through 9 containing lowercase `.png` files. The folder supplies the label. Use disjoint images for training and testing. With the default `answer_img_large`, the program automatically uses the included `answer_img_large/.xdp-Unconfirmed 105937/testing` folder if present. For other datasets, supply `--test` explicitly to obtain test scores. Otherwise, comparison still reports validation scores and saves full models.

The 120 images in `answer_img_small` also appear in the training set. They are useful for quick code checks. For example, run `python3 tests.py` after compiling to check layer shapes, model reloads, comparison order, CSV output and invalid inputs using temporary files.

## How learning works

[learn.c](learn.c) loads data, schedules experiments and reports results. [network.h](network.h) implements the model.

1. Divide each grayscale pixel by 255 to scale the 784 inputs to the range 0–1.
2. Each neuron adds its bias to a weighted sum of its inputs. Hidden layers use ReLU to set negative values to zero. A layer with 32 inputs and 16 outputs has 32 × 16 weights and 16 biases.
3. Softmax turns the ten output scores into probabilities. Cross-entropy is the negative logarithm of the probability assigned to the correct digit. A confident mistake produces a large loss.
4. Backpropagation walks through the layers in reverse. Stochastic gradient descent adjusts the weights and biases after each image. The learning rate decreases each epoch according to `initial_rate / (1 + 0.25 × (epoch - 1))`.

## Learning resources

I’m using these resources while building the project:

- [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/) by Michael Nielsen — a guide to the ideas and math behind neural networks.
- [3Blue1Brown’s neural networks series](https://www.youtube.com/watch?v=IHZwWFHWa-w&list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi&index=3) — visual explanations of how neural networks work and learn.

## Dataset and attribution

The handwritten digit data is based on the [MNIST database](https://keras.io/api/datasets/mnist/), created by Yann LeCun and Corinna Cortes. Keras lists MNIST under the **Creative Commons Attribution-ShareAlike 3.0** license.

The PNG-converted copy used during development came from [Morais Lyra Junior’s Zenodo record](https://doi.org/10.5281/zenodo.13292895). That record does not currently display a license for the converted archive. Check the source’s terms before redistributing those files.

## Acknowledgements

- Yann LeCun and Corinna Cortes for the MNIST handwritten digit database.
- Sean Barrett and the contributors to [`stb_image`](https://github.com/nothings/stb) for the image-loading header.

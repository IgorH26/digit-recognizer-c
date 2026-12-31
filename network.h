#ifndef NETWORK_H
#define NETWORK_H

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// The input and output are fixed by the dataset. Only the hidden layers vary.
// Limit allocations even when reading an invalid model or a mistyped shape.
enum {
  INPUT = 784,
  DIGITS = 10,
  MAX_HIDDEN = 32,
  MAX_WIDTH = 4096,
  MAX_PARAMETERS = 16000000,
  SHAPE_SIZE = MAX_HIDDEN * 5 + 1
};

typedef struct {
  float x[INPUT];
  int label;
} Image;

typedef struct {
  char name[SHAPE_SIZE];
  int depth,
      width[MAX_HIDDEN + 2]; // Includes 784 at the start and 10 at the end.
  size_t parameters;
} Shape;

static void fail(const char *message) {
  fprintf(stderr, "%s\n", message);
  exit(EXIT_FAILURE);
}

static void *allocate(size_t count, size_t size) {
  void *p = calloc(count, size);
  if (!p)
    fail("Out of memory");
  return p;
}

// Example: 32x16 means 784 -> 32 -> 16 -> 10. 'none' is a linear baseline.
static Shape parse_shape(const char *name) {
  Shape s = {.width = {INPUT}};
  const char *p = name;
  if (strcmp(name, "none") != 0) {
    for (;;) {
      if (*p < '1' || *p > '9' || s.depth == MAX_HIDDEN)
        goto invalid;
      char *end;
      long width = strtol(p, &end, 10);
      if (width > MAX_WIDTH)
        goto invalid;
      s.width[++s.depth] = (int)width;
      if (!*end)
        break;
      if (*end != 'x')
        goto invalid;
      p = end + 1;
    }
  }
  s.width[s.depth + 1] = DIGITS;
  for (int i = 0; i <= s.depth; i++)
    s.parameters += (size_t)(s.width[i] + 1) *
                    s.width[i + 1]; // weights plus one bias per output
  if (s.parameters > MAX_PARAMETERS)
    fail("Model exceeds 16 million parameters");
  strcpy(s.name,
         name); // At most MAX_HIDDEN four-digit widths and their separators.
  return s;

invalid:
  fprintf(stderr,
          "Invalid hidden layers '%s'. Use e.g. 32x16 or none (up to %d layers "
          "of 1..%d neurons).\n",
          name, MAX_HIDDEN, MAX_WIDTH);
  exit(EXIT_FAILURE);
}

typedef struct {
  int in, out;
  float *weights, *bias;
  float *values, *gradient; // Reused for each image, never saved to disk.
} Layer;

typedef struct {
  Shape shape;
  Layer layers[MAX_HIDDEN + 1]; // The last layer always has ten outputs.
} Network;

static Network make_network(Shape shape, int randomize) {
  Network net = {.shape = shape};
  for (int k = 0; k <= shape.depth; k++) {
    Layer *l = &net.layers[k];
    l->in = shape.width[k];
    l->out = shape.width[k + 1];
    l->weights = allocate(l->in * l->out, sizeof(float));
    l->bias = allocate(l->out, sizeof(float));
    l->values = allocate(l->out, sizeof(float));
    l->gradient = allocate(l->out, sizeof(float));
    // He uniform initialization keeps typical ReLU signals from fading with
    // depth.
    if (randomize) {
      float scale = sqrtf(6.0f / l->in);
      for (int i = 0; i < l->in * l->out; i++)
        l->weights[i] = (2.0f * rand() / (float)RAND_MAX - 1) * scale;
    }
  }
  return net;
}

static void free_network(Network *net) {
  for (int k = 0; k <= net->shape.depth; k++) {
    Layer *l = &net->layers[k];
    free(l->weights);
    free(l->bias);
    free(l->values);
    free(l->gradient);
  }
}

// Each row holds all outgoing weights from one neuron.
static void dense(const Layer *l, const float *x, int relu) {
  float *y = l->values;
  memcpy(y, l->bias, l->out * sizeof(float));
  for (int i = 0; i < l->in; i++) {
    if (x[i] == 0)
      continue; // Black pixels contribute nothing.
    const float *row = l->weights + i * l->out;
    for (int j = 0; j < l->out; j++)
      y[j] += x[i] * row[j];
  }
  if (relu)
    for (int j = 0; j < l->out; j++)
      if (y[j] < 0)
        y[j] = 0;
}

static float *probabilities(Network *net) {
  return net->layers[net->shape.depth].values;
}

// Forward pass. When the label is known, accumulate cross-entropy loss.
// Subtract the largest score before exponentiating to keep softmax stable.
static int predict(Network *net, const Image *img, double *loss) {
  const float *x = img->x;
  for (int k = 0; k <= net->shape.depth; k++) {
    dense(&net->layers[k], x, k < net->shape.depth);
    x = net->layers[k].values;
  }
  float *p = probabilities(net);
  int best = 0;
  for (int i = 1; i < DIGITS; i++)
    if (p[i] > p[best])
      best = i;
  float peak = p[best], sum = 0;
  // Save the score difference before overwriting the scores with probabilities.
  double gap = loss ? (double)peak - p[img->label] : 0;
  for (int i = 0; i < DIGITS; i++) {
    p[i] = expf(p[i] - peak);
    sum += p[i];
  }
  if (!isfinite(sum) || !isfinite(gap))
    fail("Non-finite network output. Check the model or use a lower learning "
         "rate.");
  if (loss)
    *loss += gap + log(sum);
  for (int i = 0; i < DIGITS; i++)
    p[i] /= sum;
  return best;
}

// Stochastic gradient descent, walking backwards through as many layers as
// the user chose. The gradient tells us how the loss changes with each score.
static void update(Network *net, const Image *img, float rate) {
  int last = net->shape.depth;
  Layer *output = &net->layers[last];
  // For softmax + cross-entropy, the output gradient is p - one_hot(label).
  memcpy(output->gradient, output->values, DIGITS * sizeof(float));
  output->gradient[img->label] -= 1;
  for (int k = last; k >= 0; k--) {
    Layer *l = &net->layers[k];
    const float *x = k ? net->layers[k - 1].values : img->x;
    float *dx =
        k ? net->layers[k - 1].gradient : NULL; // No need for pixel gradients.
    for (int i = 0; i < l->in; i++) {
      float sum = 0;
      // A zero ReLU output blocks the gradient. Zero inputs need no weight
      // update.
      if (x[i] != 0) {
        float *row = l->weights + i * l->out;
        for (int j = 0; j < l->out; j++) {
          if (dx)
            sum +=
                row[j] * l->gradient[j]; // Use each weight before changing it.
          row[j] -= rate * x[i] * l->gradient[j];
        }
      }
      if (dx)
        dx[i] = sum;
    }
    for (int j = 0; j < l->out; j++)
      l->bias[j] -= rate * l->gradient[j];
  }
}

// A text header records the shape. Native floats follow, layer by layer.
static void save_model(const Network *net, const char *path) {
  FILE *fp = fopen(path, "wb");
  if (!fp) {
    perror(path);
    exit(1);
  }
  fprintf(fp, "digits-v1 %s\n", net->shape.name);
  for (int k = 0; k <= net->shape.depth; k++) {
    const Layer *l = &net->layers[k];
    size_t n = l->in * l->out;
    if (fwrite(l->weights, sizeof(float), n, fp) != n ||
        fwrite(l->bias, sizeof(float), l->out, fp) != (size_t)l->out)
      fail("Could not write model");
  }
  if (ferror(fp) || fclose(fp)) {
    perror(path);
    exit(1);
  }
}

static Network load_model(const char *path) {
  FILE *fp = fopen(path, "rb");
  if (!fp) {
    perror(path);
    exit(1);
  }
  char header[SHAPE_SIZE + 16];
  Shape shape;
  if (fgets(header, sizeof header, fp) && !strncmp(header, "digits-v1 ", 10)) {
    char *end = strchr(header, '\n');
    if (!end)
      fail("Invalid model header");
    *end = 0;
    shape = parse_shape(header + 10);
  } else {
    // Older digits.bin files contained just the raw 16x16 weights and biases.
    shape = parse_shape("16x16");
    rewind(fp);
  }
  Network net = make_network(shape, 0);
  for (int k = 0; k <= shape.depth; k++) {
    Layer *l = &net.layers[k];
    size_t n = l->in * l->out;
    if (fread(l->weights, sizeof(float), n, fp) != n ||
        fread(l->bias, sizeof(float), l->out, fp) != (size_t)l->out)
      fail("Invalid or truncated model");
  }
  if (fgetc(fp) != EOF || ferror(fp))
    fail("Unexpected model data");
  fclose(fp);
  return net;
}
#endif

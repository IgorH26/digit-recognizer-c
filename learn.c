#define _POSIX_C_SOURCE 200809L
#include <dirent.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include "network.h"

#define DEFAULT_DATA "answer_img_large"
#define DEFAULT_TEST DEFAULT_DATA "/.xdp-Unconfirmed 105937/testing"

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}

static void join_path(char path[4096], const char *dir, const char *name) {
  if (snprintf(path, 4096, "%s/%s", dir, name) >= 4096)
    fail("Path too long");
}

static void load(const char *path, Image *img) {
  int w, h;
  unsigned char *pixels = stbi_load(path, &w, &h, NULL, 1);
  if (!pixels || w != 28 || h != 28) {
    fprintf(stderr, "Expected a readable 28 x 28 image at %s\n", path);
    exit(1);
  }
  for (int i = 0; i < INPUT; i++)
    img->x[i] = pixels[i] / 255.0f;
  stbi_image_free(pixels);
}

static int png(const struct dirent *entry) {
  const char *ext = strrchr(entry->d_name, '.');
  return ext && !strcmp(ext, ".png");
}

typedef struct {
  Image *storage;
  Image **order;
  int count;
} Dataset;

// Sort before shuffling so filesystem directory order cannot change the split.
static Dataset dataset(const char *root) {
  Image *data = NULL;
  int n = 0;
  for (int digit = 0; digit < DIGITS; digit++) {
    char dir[4096];
    if (snprintf(dir, sizeof dir, "%s/%d", root, digit) >= (int)sizeof dir) {
      fprintf(stderr, "Dataset path too long\n");
      exit(1);
    }
    struct dirent **files;
    int size = scandir(dir, &files, png, alphasort);
    if (size <= 0) {
      fprintf(stderr, "Cannot find PNGs in %s\n", dir);
      exit(1);
    }
    data = realloc(data, (n + size) * sizeof *data);
    if (!data) {
      perror("realloc");
      exit(1);
    }
    for (int i = 0; i < size; i++) {
      char path[4096];
      join_path(path, dir, files[i]->d_name);
      load(path, &data[n]);
      data[n++].label = digit;
      free(files[i]);
    }
    free(files);
  }
  // Shuffle pointers so each swap moves only two addresses.
  Image **order = allocate(n, sizeof *order);
  for (int i = 0; i < n; i++)
    order[i] = data + i;
  return (Dataset){data, order, n};
}

static void shuffle(Image **images, int n) {
  for (int i = n - 1; i > 0; i--) {
    int j = rand() % (i + 1);
    Image *tmp = images[i];
    images[i] = images[j];
    images[j] = tmp;
  }
}

static void release(Dataset data) {
  free(data.order);
  free(data.storage);
}

typedef struct {
  int count, correct;
  int matrix[DIGITS][DIGITS]; // Rows are true digits, columns are predictions.
  double loss;
} Score;

static double accuracy(const Score *s) { return 100.0 * s->correct / s->count; }

static Score evaluate(Network *net, Image **images, int count) {
  Score s = {.count = count};
  for (int i = 0; i < count; i++) {
    int label = images[i]->label;
    int prediction = predict(net, images[i], &s.loss);
    s.correct += label == prediction;
    s.matrix[label][prediction]++;
  }
  s.loss /= count;
  return s;
}

// Reload the saved weights so the score describes the file used for prediction.
static Score score_file(const char *model, Dataset test, int show_digits) {
  Network net = load_model(model);
  Score s = evaluate(&net, test.order, test.count);
  printf("%s (%s) | accuracy %.2f%% (%d/%d) | loss %.4f\n", model,
         net.shape.name, accuracy(&s), s.correct, s.count, s.loss);
  if (show_digits) {
    for (int digit = 0; digit < DIGITS; digit++) {
      int total = 0;
      for (int j = 0; j < DIGITS; j++)
        total += s.matrix[digit][j];
      if (total)
        printf("  Digit %d: %.2f%% (%d/%d)\n", digit,
               100.0 * s.matrix[digit][digit] / total, s.matrix[digit][digit],
               total);
    }
  }
  free_network(&net);
  return s;
}

typedef struct {
  Score validation;
  double seconds, speed;
} Run;

// Always initialize from scratch. Copy the pointer list so training one shape
// cannot change the image order for the next one. Use separate random seeds
// for weights and shuffling: wider layers consume more random numbers.
static Run fit(Shape shape, Dataset data, int held_out, int epochs, float rate,
               const char *model, FILE *history) {
  int n = data.count - held_out;
  const char *phase = held_out ? "comparison" : "full";
  printf("\n%s | %s | %zu parameters | %d training | %d validation\n",
         shape.name, phase, shape.parameters, n, held_out);
  Image **order = allocate(n, sizeof *order);
  memcpy(order, data.order, n * sizeof *order);
  srand(43);
  Network net = make_network(shape, 1);
  srand(44);
  Run run = {0};
  double start = now();
  for (int epoch = 1; epoch <= epochs; epoch++) {
    double tick = now(), loss = 0;
    int correct = 0;
    float step = rate / (1 + 0.25f * (epoch - 1));
    shuffle(order, n);
    for (int i = 0; i < n; i++) {
      correct += predict(&net, order[i], &loss) == order[i]->label;
      update(&net, order[i], step);
    }
    double elapsed = now() - tick;
    run.seconds += elapsed;
    double online = 100.0 * correct / n;
    printf("Epoch %d/%d | loss %.4f | online train %.2f%%", epoch, epochs,
           loss / n, online);
    if (history)
      fprintf(history, "%s,%s,%d,%.6f,%.8f,", shape.name, phase, epoch, online,
              loss / n);
    if (held_out) {
      run.validation = evaluate(&net, data.order + n, held_out);
      printf(" | validation %.2f%%", accuracy(&run.validation));
      if (history)
        fprintf(history, "%.6f,%.8f", accuracy(&run.validation),
                run.validation.loss);
    } else if (history)
      fputc(',', history);
    printf(" | %.3fs training | %.0f images/s | %.2fs elapsed\n", elapsed,
           n / elapsed, now() - start);
    if (history)
      fprintf(history, ",%.8f,%.2f\n", elapsed, n / elapsed);
    fflush(stdout);
  }
  run.speed = (double)n * epochs / run.seconds;
  if (model) {
    save_model(&net, model);
    printf("Saved %s\n", model);
  }
  free_network(&net);
  free(order);
  return run;
}

typedef struct {
  Shape shape;
  Run comparison, full;
  Score test;
} Result;

static FILE *open_csv(const char *dir, const char *name, const char *header) {
  char path[4096];
  join_path(path, dir, name);
  FILE *fp = fopen(path, "w");
  if (!fp) {
    perror(path);
    exit(1);
  }
  fprintf(fp, "%s\n", header);
  return fp;
}

static void close_csv(FILE *fp) {
  if (ferror(fp) || fclose(fp))
    fail("Could not write comparison data");
}

static void write_matrix(FILE *fp, const char *name, const char *phase,
                         const Score *score) {
  for (int i = 0; i < DIGITS; i++)
    for (int j = 0; j < DIGITS; j++)
      fprintf(fp, "%s,%d,%d,%d,%s\n", name, i, j, score->matrix[i][j], phase);
}

// Rank by validation accuracy, breaking ties in favor of fewer parameters.
// Test scores are reported separately and never used to pick the winner.
static int rank_results(const void *left, const void *right) {
  const Result *a = left, *b = right;
  int diff =
      b->comparison.validation.correct - a->comparison.validation.correct;
  if (diff)
    return diff;
  return (int)a->shape.parameters - (int)b->shape.parameters;
}

static void summarize(Result *results, int count, const char *dir, int n,
                      int epochs) {
  FILE *summary = open_csv(
      dir, "summary.csv",
      "layers,parameters,epochs,train_count,validation_count,"
      "validation_correct,"
      "validation_accuracy,validation_loss,training_seconds,images_per_second,"
      "full_count,full_training_seconds,full_images_per_second,model,"
      "test_count,test_correct,test_accuracy,test_loss");
  qsort(results, count, sizeof *results, rank_results);
  puts("\nRanked by final validation accuracy. Speed and time cover full "
       "training only.");
  printf("%-18s %11s %11s %10s %10s %12s\n", "Hidden", "Parameters",
         "Validation", "Test", "Seconds", "Images/s");
  for (int i = 0; i < count; i++) {
    const Result *r = results + i;
    const Score *v = &r->comparison.validation, *t = &r->test;
    fprintf(
        summary, "%s,%zu,%d,%d,%d,%d,%.6f,%.8f,%.6f,%.2f,%d,%.6f,%.2f,%s.bin,",
        r->shape.name, r->shape.parameters, epochs, n - v->count, v->count,
        v->correct, accuracy(v), v->loss, r->comparison.seconds,
        r->comparison.speed, n, r->full.seconds, r->full.speed, r->shape.name);
    printf("%-18s %11zu %10.2f%%", r->shape.name, r->shape.parameters,
           accuracy(v));
    if (t->count) {
      fprintf(summary, "%d,%d,%.6f,%.8f\n", t->count, t->correct, accuracy(t),
              t->loss);
      printf(" %9.2f%%", accuracy(t));
    } else {
      fputs(",,,\n", summary);
      printf(" %10s", "-");
    }
    printf(" %10.3f %12.0f\n", r->full.seconds, r->full.speed);
  }
  close_csv(summary);
  printf("Top validation model after full training: %s/%s.bin\n", dir,
         results[0].shape.name);
  printf("CSV files in %s. Build the interactive report with python3 report.py "
         "\"%s\"\n",
         dir, dir);
}

typedef struct {
  const char *data, *test, *out;
  int epochs;
  float rate;
} Options;

static void compare(Options opt, Result *results, int count, Dataset data,
                    Dataset test) {
  int held_out = data.count / 10;
  FILE *history = open_csv(
      opt.out, "epochs.csv",
      "layers,phase,epoch,online_accuracy,online_loss,"
      "validation_accuracy,validation_loss,training_seconds,images_per_second");
  FILE *matrices =
      open_csv(opt.out, "confusion.csv", "layers,actual,predicted,count,phase");

  for (int i = 0; i < count; i++) {
    Result *r = results + i;
    r->comparison =
        fit(r->shape, data, held_out, opt.epochs, opt.rate, NULL, history);
    write_matrix(matrices, r->shape.name, "comparison",
                 &r->comparison.validation);
    // Start fresh and include the validation images in the final training run.
    char model[4096];
    join_path(model, opt.out, r->shape.name);
    if (strlen(model) + 4 >= sizeof model)
      fail("Model path too long");
    strcat(model, ".bin");
    r->full = fit(r->shape, data, 0, opt.epochs, opt.rate, model, history);
    if (test.count) {
      r->test = score_file(model, test, 0);
      write_matrix(matrices, r->shape.name, "test", &r->test);
    }
  }
  close_csv(history);
  close_csv(matrices);
  summarize(results, count, opt.out, data.count, opt.epochs);
}

static int parse_epochs(const char *s) {
  char *end;
  long n = strtol(s, &end, 10);
  if (*end || n < 1 || n > 10000)
    fail("Expected 1 to 10000 epochs");
  return (int)n;
}

static int same_dir(const char *left, const char *right) {
  struct stat a, b;
  return !stat(left, &a) && !stat(right, &b) && a.st_dev == b.st_dev &&
         a.st_ino == b.st_ino;
}

static void run_training(int argc, char **argv, int comparing) {
  Options opt = {.data = DEFAULT_DATA,
                 .out = comparing ? "results" : "digits.bin",
                 .epochs = 15,
                 .rate = 0.02f};
  const char *defaults[] = {"16", "16x16", "32", "32x16", "32x16x16", "64x32"};
  int default_count = sizeof defaults / sizeof defaults[0];
  const char **names = allocate(argc + default_count, sizeof *names);
  int count = 0, pos = 0;
  for (int i = 2; i < argc; i++) {
    const char *arg = argv[i];
    if (arg[0] == '-') {
      if (++i == argc)
        fail("Missing option value. Try ./learn --help");
      const char *value = argv[i];
      if (!strcmp(arg, "--data"))
        opt.data = value;
      else if (!strcmp(arg, "--out"))
        opt.out = value;
      else if (!strcmp(arg, "--epochs"))
        opt.epochs = parse_epochs(value);
      else if (!strcmp(arg, "--test"))
        opt.test = value;
      else if (!comparing && !strcmp(arg, "--layers"))
        names[count++] = value;
      else if (!strcmp(arg, "--rate")) {
        char *end;
        opt.rate = strtof(value, &end);
        if (*end || !isfinite(opt.rate) || opt.rate <= 0)
          fail("Expected a positive learning rate");
      } else
        fail("Unknown option. Try ./learn --help");
    } else if (comparing)
      names[count++] = arg;
    else {
      // Keep the original positional training arguments working.
      if (pos == 0)
        opt.data = arg;
      else if (pos == 1)
        opt.epochs = parse_epochs(arg);
      else
        names[count++] = arg;
      pos++;
    }
  }
  if (!opt.test && same_dir(opt.data, DEFAULT_DATA) &&
      !access(DEFAULT_TEST, F_OK))
    opt.test = DEFAULT_TEST;
  if (opt.test && same_dir(opt.data, opt.test))
    fail("The test folder must be separate from the training folder");
  if (!count) {
    if (comparing) {
      count = default_count;
      memcpy(names, defaults, sizeof defaults);
    } else
      names[count++] = "16x16";
  }
  if (!comparing && count > 1)
    fail("Use compare to train multiple architectures");
  Result *results = allocate(count, sizeof *results);
  for (int i = 0; i < count; i++) {
    results[i].shape = parse_shape(names[i]);
    for (int j = 0; j < i; j++)
      if (!strcmp(names[i], names[j]))
        fail("Specify each architecture only once");
  }

  if (comparing && mkdir(opt.out, 0755) && errno != EEXIST) {
    perror(opt.out);
    exit(1);
  }
  double start = now();
  Dataset data = dataset(opt.data), test = {0};
  if (opt.test)
    test = dataset(opt.test);
  printf("Loaded %d training and %d test images in %.2fs\n", data.count,
         test.count, now() - start);
  srand(42);
  shuffle(data.order, data.count);
  if (comparing)
    compare(opt, results, count, data, test);
  else {
    fit(results[0].shape, data, 0, opt.epochs, opt.rate, opt.out, NULL);
    if (test.count)
      score_file(opt.out, test, 1);
  }
  release(data);
  release(test);
  free(results);
  free(names);
}

static void recognize(const char *model, const char *path) {
  Network net = load_model(model);
  Image img;
  load(path, &img);
  int best = predict(&net, &img, NULL);
  float *p = probabilities(&net);
  printf("Prediction: %d (%.2f%%)\n", best, 100.0 * p[best]);
  for (int d = 0; d < DIGITS; d++)
    printf("%d: %.3f%%\n", d, 100.0 * p[d]);
  free_network(&net);
}

int main(int argc, char **argv) {
  if (argc >= 2 && (!strcmp(argv[1], "train") || !strcmp(argv[1], "compare")))
    run_training(argc, argv, !strcmp(argv[1], "compare"));
  else if (argc == 4 && !strcmp(argv[1], "predict"))
    recognize(argv[2], argv[3]);
  else if (argc >= 4 && !strcmp(argv[1], "evaluate")) {
    Dataset test = dataset(argv[2]);
    for (int i = 3; i < argc; i++)
      score_file(argv[i], test, 1);
    release(test);
  } else if (argc == 3 && strcmp(argv[1], "predict") &&
             strcmp(argv[1], "evaluate")) {
    char path[4096];
    join_path(path, argv[1], argv[2]);
    recognize("digits.bin", path);
  } else {
    puts("Usage:\n"
         "  ./learn compare [SHAPE ...] [--data DIR] [--test DIR] [--out DIR]\n"
         "  ./learn train [--layers SHAPE] [--data DIR] [--test DIR] [--out "
         "MODEL]\n"
         "  ./learn train [DIR [EPOCHS [SHAPE]]]\n"
         "  ./learn evaluate DIR MODEL [MODEL ...]\n"
         "  ./learn predict MODEL IMAGE\n"
         "  ./learn DIR FILE             (uses digits.bin)\n"
         "Training options: --epochs 15 --rate 0.02\n"
         "Hidden shapes: none, 16, 32x16, 64x32x16, etc.\n"
         "Example: ./learn compare 16 16x16 32x16 --epochs 10");
    return !(argc == 2 && !strcmp(argv[1], "--help"));
  }
  return 0;
}

"""Run with python3 tests.py after compiling learn. All outputs are temporary."""

import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SMALL = ROOT / "answer_img_small"
SAMPLE = SMALL / "7" / "101.png"


def rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


class DigitTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)

    def learn(self, *args, fails=False):
        result = subprocess.run([ROOT / "learn", *args], cwd=self.work,
                                capture_output=True, text=True)
        # A crash (negative return code) must fail even for invalid input.
        if fails:
            self.assertGreater(result.returncode, 0, args)
        else:
            self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_comparison(self):
        out = self.work / "results"
        shapes = ["8", "8x4", "6x5x4", "none"]
        args = ["compare", "--data", SMALL, "--epochs", "2", "--out"]
        self.learn(*args, out, *shapes)
        summary = rows(out / "summary.csv")
        self.assertCountEqual([row["layers"] for row in summary], shapes)
        epochs = rows(out / "epochs.csv")
        matrices = rows(out / "confusion.csv")
        for row in summary:
            name = row["layers"]
            hidden = [] if name == "none" else list(map(int, name.split("x")))
            widths = [784, *hidden, 10]
            params = sum((a + 1) * b for a, b in zip(widths, widths[1:]))
            self.assertEqual(int(row["parameters"]), params)
            self.assertEqual((row["train_count"], row["validation_count"],
                              row["full_count"]), ("108", "12", "120"))
            self.assertFalse(row["test_accuracy"])
            matrix = [r for r in matrices if r["layers"] == name]
            self.assertEqual(len(matrix), 100)
            self.assertEqual(sum(int(r["count"]) for r in matrix), 12)
            correct = sum(int(r["count"]) for r in matrix if r["actual"] == r["predicted"])
            self.assertEqual(correct, int(row["validation_correct"]))
            self.assertAlmostEqual(float(row["validation_accuracy"]), 100 * correct / 12, delta=0.01)
            history = [r for r in epochs if r["layers"] == name]
            self.assertCountEqual([(r["phase"], r["epoch"]) for r in history],
                                  [("comparison", "1"), ("comparison", "2"),
                                   ("full", "1"), ("full", "2")])
            for entry in history:
                self.assertEqual(bool(entry["validation_accuracy"]), entry["phase"] == "comparison")
                self.assertGreater(float(entry["images_per_second"]), 0)
            prediction = self.learn("predict", out / f"{name}.bin", SAMPLE)
            self.assertRegex(prediction, r"Prediction: [0-9]\b")

        # Architecture order must not affect random initialization or shuffles.
        repeat = self.work / "repeat"
        self.learn(*args, repeat, *reversed(shapes))
        def scores(records):
            return {r["layers"]: (r["validation_accuracy"], r["validation_loss"]) for r in records}
        self.assertEqual(scores(summary), scores(rows(repeat / "summary.csv")))
        for shape in shapes:
            path = f"{shape}.bin"
            self.assertEqual((out / path).read_bytes(), (repeat / path).read_bytes())

        # A standalone full fit should give exactly the same weights.
        self.learn("train", "--data", SMALL, "--layers", "8x4", "--epochs", "2")
        self.assertEqual((out / "8x4.bin").read_bytes(),
                         (self.work / "digits.bin").read_bytes())
        self.assertEqual(self.learn(SMALL / "7", SAMPLE.name),
                         self.learn("predict", out / "8x4.bin", SAMPLE))

    def test_separate_test_set(self):
        train, test, out = (self.work / name for name in ("train", "test", "results"))
        for digit in map(str, range(10)):
            for i, image in enumerate(sorted((SMALL / digit).glob("*.png"))):
                folder = (test if i == 0 else train) / digit
                folder.mkdir(parents=True, exist_ok=True)
                (folder / image.name).symlink_to(image)
        self.learn("compare", "--data", train, "--test", test, "--out", out,
                   "--epochs", "1", "8", "8x4")
        evaluation = self.learn("evaluate", test, out / "8.bin", out / "8x4.bin")
        for row in rows(out / "summary.csv"):
            self.assertEqual((row["full_count"], row["test_count"]), ("110", "10"))
            self.assertAlmostEqual(float(row["test_accuracy"]), 10 * int(row["test_correct"]))
            matrix = [r for r in rows(out / "confusion.csv")
                      if r["phase"] == "test" and r["layers"] == row["layers"]]
            self.assertEqual(sum(int(r["count"]) for r in matrix), 10)
            self.assertIn(f"({row['test_correct']}/10)", evaluation)
        subprocess.run([sys.executable, ROOT / "report.py", out], check=True,
                       capture_output=True)
        self.assertIn("8x4.bin", (out / "index.html").read_text())
        self.learn("compare", "--data", train, "--test", train, fails=True)

    def test_single_model_and_invalid_inputs(self):
        self.learn("train", SMALL, "2", "8x4")
        model = self.work / "digits.bin"
        self.assertRegex(self.learn("predict", model, SAMPLE), r"Prediction: [0-9]\b")
        model.write_bytes(model.read_bytes()[:-1])
        self.learn("predict", model, SAMPLE, fails=True)
        for shape in ("0", "8x", "2xx4", "3x-1", "junk", "4097", "4096x4096",
                      "1x" * 32 + "1"):
            self.learn("train", SMALL, "1", shape, fails=True)
        self.learn("compare", "--data", SMALL, "8", "8", fails=True)
        self.learn("train", "--data", SMALL, "--rate", "nan", fails=True)


if __name__ == "__main__":
    unittest.main()

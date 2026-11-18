"""Offline checks of UVLM 4.3.0: no model, no GPU, no network. Run from the repository root:

    python tests/test_offline_v430.py

run_batch is driven with a stand-in for run_inference that returns scripted answers and records
model_ctx["last_generation"] as the real one does. What a real model does is checked by the campaign, not here.
"""
import ast
import json
import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd  # noqa: E402

import uvlm  # noqa: E402
from uvlm import batch, consensus, loader, parsers, prompts, utils  # noqa: E402

FAILED, N = [], [0]


def check(name, got, want):
    N[0] += 1
    if got != want:
        FAILED.append(f"{name}: got {got!r}, expected {want!r}")


assert pathlib.Path(uvlm.__file__).resolve().parent == ROOT / "uvlm", f"testing the wrong uvlm: {uvlm.__file__}"
check("version", uvlm.__version__, "4.3.0")
pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf8")
check("pyproject version", 'version = "4.3.0"' in pyproject, True)
check("VERSIONS entry", "v4.3.0" in (ROOT / "VERSIONS.txt").read_text(encoding="utf8").split("v4.2.0")[0], True)
check("README badge", "Version-v4.3.0" in (ROOT / "README.md").read_text(encoding="utf8"), True)

# every module parses as Python 3.9 (requires-python >= 3.9)
for f in sorted((ROOT / "uvlm").glob("*.py")):
    try:
        ast.parse(f.read_text(encoding="utf8"), feature_version=(3, 9))
        N[0] += 1
    except SyntaxError as e:
        FAILED.append(f"{f.name} does not parse as Python 3.9: {e}")

# ---------------------------------------------------------------- parsers
P = [("boolean", "yes", "1"), ("boolean", "No.", "0"), ("boolean", "1", "1"), ("boolean", "0", "0"),
     ("boolean", "Yes, a van is being unloaded", "1"), ("boolean", "A van is unloading on the left, so yes.", "1"),
     ("boolean", "No, nothing is being loaded.", "0"), ("boolean", "No vehicle is loading", "NA"),
     ("boolean", "A truck is present", "NA"), ("boolean", "Unknown", "NA"), ("boolean", "10", "NA"),
     ("boolean", "yes or no", "NA"), ("boolean", '{"answer": "yes"}', "1"), ("boolean", "No, wait, yes.", "NA"),
     ("numeric", "3", "3"), ("numeric", "0", "0"), ("numeric", "Answer: 4", "4"), ("numeric", "2-3", "NA"),
     ("numeric", "2 out of 4", "2"), ("numeric", "There are 3 vehicles.", "3"),
     ("numeric", "There are 3 vehicles: 2 cars and 1 truck", "NA"), ("numeric", "2 cars and 1 truck, so 3.", "3"),
     ("numeric", "1. A car\n2. A van\n3. A truck", "NA"), ("numeric", "3-wheeler parked", "NA"),
     ("numeric", "About 1/3 of the road is occupied.", "NA"), ("numeric", "Answer: 3\nConfidence score: 0.9", "3"),
     ("category", "Answer: commercial.", "commercial"), ("text", "  two   words ", "two words")]
for kind, raw, want in P:
    check(f"parse_response {kind} {raw!r}", parsers.parse_response(raw, kind), want)
for raw in [str(i) for i in range(0, 60)] + ["yes", "no", "true", "false", "Yes.", "No"]:
    kind = "boolean" if not raw[0].isdigit() else "numeric"
    check(f"bare answer {raw!r} unchanged", parsers.parse_response(raw, kind),
          {"yes": "1", "yes.": "1", "true": "1", "no": "0", "false": "0"}.get(raw.lower(), raw))
R = [("I see two trucks.\nANSWER: 2", "numeric", "2"), ("ANSWER: 3\nreason\nANSWER: 4", "numeric", "NA"),
     ("1. a\n2. b\n3. c\n4.", "numeric", "NA"), ("A van is unloading.\nANSWER: yes", "boolean", "1"),
     ("ANSWER: <integer>\nTwo trucks and a car.\nANSWER: 3", "numeric", "3"),
     ("The street has shops.", "category", "NA")]
for raw, kind, want in R:
    out = parsers.parse_advanced_reasoning_response(raw, kind)
    check(f"reasoning {raw[:40]!r}", out["answer"], want)
check("reasoning keys", sorted(parsers.parse_advanced_reasoning_response("ANSWER: 1", "numeric")), ["answer", "raw", "reasoning"])

# ---------------------------------------------------------------- consensus
c = consensus.compute_consensus
check("2,3,3 tol 0.5", c(["2", "3", "3"], "numeric", 0.5)["final_value"], "3")
check("3,3,2 tol 0.5", c(["3", "3", "2"], "numeric", 0.5)["final_value"], "3")
check("tie is no consensus", c(["3", "2"], "numeric")["consensus_reached"], False)
check("tie to the smaller", c(["3", "2"], "numeric")["final_value"], "2")
check("NA does not vote", c(["NA", "2", "NA"], "numeric")["final_value"], "2")
check("all NA", c(["NA", "NA"], "boolean")["final_value"], "NA")
check("None is an answer", c(["None", "None", "shop"], "category")["final_value"], "None")
check("reply keys", sorted(c(["1"], "boolean")), ["agreement_ratio", "all_values", "consensus_reached", "final_value"])
check("clear majority as 4.2.0", c(["1", "1", "0"], "boolean")["final_value"], "1")
check("rests_on_cut: value needs the cut run", consensus.rests_on_cut(["3", "9", "9"], [False, True, True], "numeric"), True)
check("rests_on_cut: complete runs carry it", consensus.rests_on_cut(["3", "3", "9"], [False, False, True], "numeric"), False)

# ---------------------------------------------------------------- truncation, directive, device_map
check("truncation unknown end = 4.2.0", utils.check_truncation(2, 2), (True, 2))
check("truncation: ended at the budget", utils.check_truncation(2, 2, True), (False, 2))
check("truncation: cut", utils.check_truncation(2, 2, False), (True, 2))
check("truncation: under the budget", utils.check_truncation(1, 2, False), (False, 1))
d = prompts.with_reasoning_directive("Count the cars.", "numeric")
check("directive appended", d.endswith(prompts.ADVANCED_REASONING_FORMATS["numeric"]), True)
check("directive not doubled", prompts.with_reasoning_directive(d, "numeric"), d)
check("no directive for text", prompts.with_reasoning_directive("Describe.", "text"), "Describe.")
check("device_map dict", loader._device_map_kwargs({"": 0})[0], {"device_map": {"": 0}})
check("device_map auto", loader._device_map_kwargs("auto")[0], {"device_map": "auto"})
check("device_map cuda0", loader._device_map_kwargs("cuda0")[0], {})
check("device_map offload", loader._device_map_kwargs("offload", "x")[0], {"device_map": "auto", "offload_folder": "x"})
for bad in ("cuda:0", {}, None):
    try:
        loader._device_map_kwargs(bad)
        FAILED.append(f"device_map {bad!r} accepted")
    except ValueError:
        N[0] += 1


# ---------------------------------------------------------------- run_batch with a stand-in model
class Fake:
    """Scripted answers: {image name: [answer, ...]} served in order; each answer is (text, tokens, ended) or
    an Exception to raise."""

    def __init__(self, script):
        self.script = {k: list(v) for k, v in script.items()}
        self.prompts = []

    def __call__(self, image_path, prompt, model_ctx, max_new_tokens=50, **kw):
        self.prompts.append(prompt)
        item = self.script[pathlib.Path(image_path).name].pop(0)
        if isinstance(item, Exception):
            raise item
        text, tokens, ended = item
        model_ctx["last_generation"] = {"tokens": tokens, "ended": ended, "max_new_tokens": max_new_tokens}
        return text, tokens


def batch_run(script, specs, folder, **kw):
    fake = Fake(script)
    real = batch.run_inference
    batch.run_inference = fake
    try:
        out = batch.run_batch({}, specs, str(folder), str(folder / "out.csv"), **kw)
    finally:
        batch.run_inference = real
    return out, fake


with tempfile.TemporaryDirectory() as tmp:
    folder = pathlib.Path(tmp)
    for name in ("a.jpg", "b.jpg", "c.jpg"):
        (folder / name).write_bytes(b"x")
    spec_b = {"column": "load", "prompt": "Is a vehicle loading?", "task_type": "boolean"}
    spec_n = {"column": "cars", "prompt": "How many cars?", "task_type": "numeric"}
    spec_c = {"column": "kind", "prompt": "Which kind?", "task_type": "category"}
    # one run each: parsing, and the cut-off flag that knows the end token
    df, _ = batch_run({"a.jpg": [("Yes, a van is being unloaded", 9, True), ("3", 2, True), ("None", 2, True)],
                       "b.jpg": [("No.", 2, True), ("2 cars and 1 truck, so", 2, False), ("shop", 2, True)],
                       "c.jpg": [("yes", 2, True), ("2-3", 3, True), ("N/A", 2, True)]},
                      [spec_b, spec_n, spec_c], folder, max_new_tokens=2)
    rows = df.set_index("image_name")
    check("batch: a yes with a sentence", rows.at["a.jpg", "load"], "1")
    check("batch: one-digit answer that ends at the budget is not cut", rows.at["a.jpg", "cars_truncated"], "NO")
    check("batch: an answer cut at the budget is flagged", rows.at["b.jpg", "cars_truncated"], "YES")
    check("batch: a range is NA", rows.at["c.jpg", "cars"], "NA")
    # rerun: "None" and "N/A" category answers are read back as written and not asked again
    df2, fake2 = batch_run({"a.jpg": [], "b.jpg": [("4", 1, True)], "c.jpg": [("3", 1, True)]},
                           [spec_b, spec_n, spec_c], folder, max_new_tokens=2)
    rows2 = df2.set_index("image_name")
    check("rerun: 'None' kept, not asked again", rows2.at["a.jpg", "kind"], "None")
    check("rerun: 'N/A' kept, not asked again", rows2.at["c.jpg", "kind"], "N/A")
    check("rerun: only the NA cells were asked again", len(fake2.prompts), 2)
    (folder / "out.csv").unlink()
    # several runs: the text kept is a run that gave the value kept; the flag needs the cut run
    spec_k = dict(spec_n, consensus_enabled=True, consensus_runs=3)
    df3, _ = batch_run({"a.jpg": [("2", 1, True), ("3", 2, False), ("3", 2, False)],
                        "b.jpg": [("4", 1, True), ("4", 1, True), ("9", 2, False)],
                        "c.jpg": [("1", 1, True), ("1", 1, True), ("1", 1, True)]}, [spec_k], folder, max_new_tokens=2)
    rows3 = df3.set_index("image_name")
    check("consensus: value", rows3.at["a.jpg", "cars"], "3")
    check("consensus: raw text from a run that gave the value", rows3.at["a.jpg", "cars_raw"], "3")
    check("consensus: value that needs cut runs is flagged", rows3.at["a.jpg", "cars_truncated"], "YES")
    check("consensus: complete runs carry the value, not flagged", rows3.at["b.jpg", "cars_truncated"], "NO")
    check("consensus: runs column", json.loads(rows3.at["b.jpg", "cars_runs"]), ["4", "4", "9"])
    (folder / "out.csv").unlink()
    # reasoning mode: the directive is added once
    spec_r = dict(spec_n, advanced_reasoning=True)
    _, fake4 = batch_run({k: [("Two cars.\nANSWER: 2", 9, True)] for k in ("a.jpg", "b.jpg", "c.jpg")}, [spec_r], folder)
    check("reasoning: directive appended", all(p.endswith(prompts.ADVANCED_REASONING_FORMATS["numeric"]) for p in fake4.prompts), True)
    (folder / "out.csv").unlink()
    spec_r2 = dict(spec_r, prompt="How many cars?\n" + prompts.ADVANCED_REASONING_FORMATS["numeric"])
    _, fake5 = batch_run({k: [("ANSWER: 2", 3, True)] for k in ("a.jpg", "b.jpg", "c.jpg")}, [spec_r2], folder)
    check("reasoning: directive already in the prompt is not doubled", fake5.prompts[0].count("ANSWER:"), 1)
    (folder / "out.csv").unlink()
    # failed calls: every call of the first two images fails -> stopped, CSV saved
    boom = RuntimeError("CUDA error: unknown error (stand-in)")
    try:
        batch_run({k: [boom] for k in ("a.jpg", "b.jpg", "c.jpg")}, [spec_n], folder)
        FAILED.append("a run whose first two images all fail was not stopped")
    except RuntimeError as e:
        N[0] += 1
        check("stop message names the error", "CUDA error" in str(e), True)
        saved = pd.read_csv(folder / "out.csv", dtype=str, keep_default_na=False)
        check("CSV saved before stopping, failed cells written", list(saved["cars"]), ["ERROR: CUDA error: unknown error (stand-in)"] * 2)
    (folder / "out.csv").unlink()
    df6, fake6 = batch_run({"a.jpg": [("1", 1, True)], "b.jpg": [boom], "c.jpg": [boom]}, [spec_n], folder)
    check("a failure after a success does not stop the run", len(fake6.prompts), 3)
    (folder / "out.csv").unlink()
    _, fake7 = batch_run({k: [boom] for k in ("a.jpg", "b.jpg", "c.jpg")}, [spec_n], folder, stop_after_failed_images=None)
    check("stop_after_failed_images=None keeps going", len(fake7.prompts), 3)

print(f"{N[0] - len(FAILED)} of {N[0]} checks passed")
for f in FAILED:
    print("  FAILED", f)
print("ALL PASS" if not FAILED else "FAILURES")
sys.exit(1 if FAILED else 0)

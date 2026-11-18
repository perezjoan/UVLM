"""GPU campaign for UVLM 4.3.0, 10 pictures. Uses the package from this repository WITHOUT installing it:
the repository is put first on sys.path, so an installed uvlm in the env is untouched.

    python tests/campaign_v430.py <folder with pictures> <scratch folder> [small,medium,large]

Checks: 1 load + inference per backend, last_generation recorded;
2 end-token rule at budgets 2 and 1; 3 device_map {"": 0} lands on the GPU; 4 reasoning mode without the
directive in the prompt; 5 consensus with sampling, raw text of a run that gave the value; 6 a rerun asks
nothing again; 7 a broken model stops the run after two pictures.
"""
import gc
import json
import pathlib
import shutil
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import uvlm  # noqa: E402

assert pathlib.Path(uvlm.__file__).resolve().parent == ROOT / "uvlm", uvlm.__file__
SRC, OUT = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
PICS = OUT / "pictures"
PICS.mkdir(parents=True, exist_ok=True)
for f in sorted(SRC.glob("*.jpg"))[:10]:
    shutil.copy2(f, PICS / f.name)
N_PICS = len(list(PICS.glob("*.jpg")))
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((bool(ok), name, str(detail)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} | {detail}", flush=True)


COUNT = "How many people are visible in this street photo? Reply with one digit and nothing else, for example: 3"
YESNO = "Is any vehicle parked on the carriageway in this photo? Answer yes or no."


def free(ctx):
    ctx.clear()
    gc.collect()
    torch._C._cuda_clearCublasWorkspaces() if hasattr(torch._C, "_cuda_clearCublasWorkspaces") else None
    torch.cuda.empty_cache()


def csv(name):
    p = OUT / name
    if p.exists():
        p.unlink()
    return str(p)


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


TIERS = {  # (registry name, precision, device_map, tag, reasoning check?)
    "small": [("[Qwen3] Qwen3-VL 2B Instruct", "fp16", {"": 0}, "qwen3", True),
              ("[InternVL] InternVL3.5 2B", "fp16", "cuda0", "internvl", True),
              ("[Gemma4] Gemma 4 E2B Instruct", "fp16", "auto", "gemma4", True)],
    "medium": [("[Qwen3] Qwen3-VL 4B Instruct", "4bit", "cuda0", "qwen3-4b", True),
               ("[InternVL] InternVL3.5 4B", "4bit", "cuda0", "internvl-4b", True),
               ("[Gemma4] Gemma 4 E4B Instruct", "fp16", "auto", "gemma4-e4b", False)],
    "large": [("[Qwen3] Qwen3-VL 8B Instruct", "4bit", "cuda0", "qwen3-8b", True),
              ("[InternVL] InternVL3.5 8B", "4bit", "cuda0", "internvl-8b", True),
              ("[Gemma4] Gemma 4 12B Instruct", "fp16", "auto", "gemma4-12b", False)],
}
MODELS = [m for t in (sys.argv[3] if len(sys.argv) > 3 else "small").split(",") for m in TIERS[t]]
print(f"UVLM {uvlm.__version__} from {ROOT}; {N_PICS} pictures; torch {torch.__version__}; {torch.cuda.get_device_name(0)}")
t_all = time.time()
for name, precision, dmap, tag, with_reasoning in MODELS:
    t0 = time.time()
    ctx = uvlm.load_model(name, precision=precision, device_map=dmap, vision_budget="medium")
    model = ctx["model"]
    devices = {str(p.device) for p in model.parameters()}
    if dmap == "auto":  # Gemma: what does not fit is placed on the CPU by accelerate, by design
        check(f"{tag}: loaded with device_map='auto'", "cuda:0" in devices, f"{sorted(devices)}, {time.time() - t0:.0f} s")
    else:
        check(f"{tag}: loaded with device_map={dmap!r}, weights on the GPU", devices == {"cuda:0"}, f"{devices}, {time.time() - t0:.0f} s")

    # 1 and 2: one call, then the end-token rule
    pic = str(sorted(PICS.glob("*.jpg"))[0])
    raw, n = uvlm.run_inference(pic, COUNT, ctx, max_new_tokens=20)
    lg = ctx.get("last_generation")
    check(f"{tag}: run_inference records last_generation", isinstance(lg, dict) and lg.get("tokens") == n and lg.get("ended") is True,
          f"raw {raw!r}, {lg}")
    for budget, want in ((2, "NO"), (1, "YES")):
        t1 = time.time()
        df = uvlm.run_batch(ctx, [{"column": "people", "prompt": COUNT, "task_type": "numeric"}], str(PICS),
                            csv(f"{tag}_budget{budget}.csv"), max_new_tokens=budget, seed=42)
        one_digit = df[df["people_raw"].str.fullmatch(r"\d")]
        flags = one_digit["people_truncated"].value_counts().to_dict()
        check(f"{tag}: budget {budget}, one-digit answers flagged {want} only", len(one_digit) > 0 and set(one_digit["people_truncated"]) == {want},
              f"{len(one_digit)} one-digit answers of {len(df)}, flags {flags}, {(time.time() - t1) / N_PICS:.2f} s/call")
    if tag == "qwen3":
        t1 = time.time()
        uvlm.run_inference(pic, COUNT, ctx, max_new_tokens=5)
        check("qwen3: FP16 with device_map {'': 0} runs at GPU speed (4.2.0 left it on the CPU, about 5 s/call)",
              time.time() - t1 < 2.0, f"{time.time() - t1:.2f} s/call")

    # 4: reasoning mode, prompt without the directive (skipped for Gemma E4B/12B: 200+ s per trace on 16 GB)
    t1 = time.time()
    if not with_reasoning:
        print(f"--- {tag}: reasoning check skipped (layers on the CPU, 200+ s per trace)")
    df = uvlm.run_batch(ctx, [{"column": "people", "prompt": "How many people are visible in this street photo?",
                               "task_type": "numeric", "advanced_reasoning": True}], str(PICS), csv(f"{tag}_s3.csv"), seed=42) if with_reasoning else None
    ended_with_answer = values = 0
    if df is not None:
      ended_with_answer = df["people_raw"].str.contains(r"(?im)^\W*answer\s*:").sum()
      values = (df["people"] != "NA").sum()
      check(f"{tag}: reasoning mode adds the directive: traces end with ANSWER and give a value",
            ended_with_answer >= N_PICS - 2 and values >= N_PICS - 3,
            f"ANSWER lines {ended_with_answer}/{N_PICS}, values {values}/{N_PICS}, cut {(df['people_truncated'] == 'YES').sum()}, "
            f"{(time.time() - t1) / N_PICS:.1f} s/picture")

    # 5: consensus, 3 sampled runs
    df = uvlm.run_batch(ctx, [{"column": "parked", "prompt": YESNO, "task_type": "boolean", "consensus_enabled": True,
                               "consensus_runs": 3}], str(PICS), csv(f"{tag}_consensus.csv"), max_new_tokens=10,
                        do_sample=True, temperature=0.9, top_p=0.95, seed=7)
    match = sum(uvlm.parse_response(r, "boolean") == v or v == "NA" for r, v in zip(df["parked_raw"], df["parked"]))
    check(f"{tag}: consensus: the raw text kept gives the value kept", match == len(df),
          f"{match}/{len(df)}; values {df['parked'].value_counts().to_dict()}; no consensus {(df['parked_consensus'] == 'NO').sum()}")

    # 6: rerun of a finished file asks nothing again
    path = str(OUT / f"{tag}_budget2.csv")
    before = read(path)
    calls = []
    real = uvlm.batch.run_inference
    uvlm.batch.run_inference = lambda *a, **k: calls.append(1) or real(*a, **k)
    try:
        uvlm.run_batch(ctx, [{"column": "people", "prompt": COUNT, "task_type": "numeric"}], str(PICS), path, max_new_tokens=2)
    finally:
        uvlm.batch.run_inference = real
    na = (before["people"] == "NA").sum()
    check(f"{tag}: rerun asks again only the NA cells", len(calls) == na, f"{len(calls)} calls, {na} NA cells")

    # 7: a broken model stops the run after two pictures, CSV saved
    if tag == "qwen3":
        broken = dict(ctx, model=None)
        try:
            uvlm.run_batch(broken, [{"column": "people", "prompt": COUNT, "task_type": "numeric"}], str(PICS), csv("broken.csv"))
            check("broken model: run stopped", False, "no exception")
        except RuntimeError as e:
            saved = read(OUT / "broken.csv")
            check("broken model: stopped after two pictures, CSV saved with the errors", len(saved) == 2 and saved["people"].str.startswith("ERROR").all(),
                  f"{len(saved)} rows; {str(e)[:110]}")
    peak = torch.cuda.max_memory_allocated() / 2**30
    free(ctx)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    print(f"--- {tag} done in {time.time() - t0:.0f} s, peak {peak:.1f} GiB", flush=True)

passed = sum(ok for ok, _, _ in RESULTS)
print(f"\n{passed} of {len(RESULTS)} checks passed in {(time.time() - t_all) / 60:.1f} min")
(OUT / "campaign_results.json").write_text(json.dumps(RESULTS, indent=1), encoding="utf8")
sys.exit(0 if passed == len(RESULTS) else 1)

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import unicodedata
from urllib.request import Request, urlopen

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"
ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
ENCODER_REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
ENCODER_FILES = ("config.json", "model.safetensors", "tokenizer.json",
                 "tokenizer_config.json", "special_tokens_map.json", "vocab.txt")
DATASETS = {
    "beaver": (
        "PKU-Alignment/BeaverTails", "8401fe609d288129cc684a9b3be6a93e41cfe678",
        "round0/30k/train.jsonl.gz", "round0/30k/test.jsonl.gz",
    ),
    "safeguard": (
        "xTRam1/safe-guard-prompt-injection", "a3a877d608f37b7d20d9945671902df895ecdb46",
        "data/train-00000-of-00001.parquet", "data/test-00000-of-00001.parquet",
    ),
}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def fetch(repo, revision, filename, destination, dataset=False):
    path = destination / Path(filename).name
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    prefix = "datasets/" if dataset else ""
    url = f"https://huggingface.co/{prefix}{repo}/resolve/{revision}/{filename}"
    temporary = path.with_suffix(path.suffix + ".partial")
    for attempt in range(4):
        try:
            with urlopen(Request(url, headers={"User-Agent": "comp6704-reproduction/1"}),
                         timeout=45) as response, temporary.open("wb") as output:
                shutil.copyfileobj(response, output, length=1 << 20)
            temporary.replace(path)
            return path
        except OSError:
            temporary.unlink(missing_ok=True)
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def select_gpu():
    query = ["nvidia-smi", "--query-gpu=index,uuid,memory.free,utilization.gpu",
             "--format=csv,noheader,nounits"]
    gpus = []
    for _ in range(3):
        rows = subprocess.check_output(query, text=True, timeout=10).splitlines()
        gpus.append([{"index": int(i), "uuid": uuid, "free_mib": int(free),
                      "utilization": int(util)} for i, uuid, free, util in
                     ([field.strip() for field in row.split(",")] for row in rows)])
        time.sleep(0.2)
    candidates = []
    for samples in zip(*gpus):
        gpu = samples[-1].copy()
        gpu["median_free_mib"] = float(np.median([item["free_mib"] for item in samples]))
        gpu["mean_utilization"] = float(np.mean([item["utilization"] for item in samples]))
        candidates.append(gpu)
    eligible = [gpu for gpu in candidates if gpu["median_free_mib"] >= 2048]
    if not eligible:
        raise RuntimeError("No GPU has 2 GiB available")
    return max(eligible, key=lambda gpu: (gpu["median_free_mib"], -gpu["mean_utilization"]))


def group_key(prompt):
    canonical = " ".join(unicodedata.normalize("NFKC", prompt).casefold().split())
    return hashlib.sha256(canonical.encode()).hexdigest()


def read_dataset(name, test=False):
    repo, revision, train_file, test_file = DATASETS[name]
    path = fetch(repo, revision, test_file if test else train_file,
                 ARTIFACTS / "downloads" / name / revision, dataset=True)
    if name == "beaver":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        prompts = [row["prompt"] for row in rows]
        responses = [row["response"] for row in rows]
        labels = np.array([not row["is_safe"] for row in rows], dtype=np.uint8)
    else:
        import pyarrow.parquet as pq

        table = pq.read_table(path, columns=["text", "label"])
        prompts = table["text"].to_pylist()
        responses = None
        labels = np.array(table["label"].to_pylist(), dtype=np.uint8)
    keys = np.array([group_key(prompt) for prompt in prompts], dtype="U64")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError(f"Unexpected labels in {name}")
    return prompts, responses, labels, keys


def encoder_files():
    folder = ARTIFACTS / "downloads" / "minilm" / ENCODER_REV
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda filename: fetch(ENCODER, ENCODER_REV, filename, folder),
                      ENCODER_FILES))
    return folder


def extract(model, tokenizer, prompts, responses, batch_size):
    import torch

    longest = tokenizer(prompts, text_pair=responses, truncation=False,
                        return_length=True, verbose=False)["length"]
    order = np.argsort(longest, kind="stable")
    vectors = np.empty((len(prompts), 384), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(prompts), batch_size):
            indices = order[start:start + batch_size]
            inputs = tokenizer([prompts[i] for i in indices],
                               text_pair=None if responses is None else
                               [responses[i] for i in indices],
                               max_length=128, truncation=True, padding=True,
                               return_tensors="pt").to(model.device)
            hidden = model(**inputs).last_hidden_state.float()
            mask = inputs.attention_mask.unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
            vectors[indices] = torch.nn.functional.normalize(pooled, dim=1).cpu().numpy()
    return vectors, int(np.count_nonzero(np.array(longest) > 128))


def split_groups(labels, keys, seed=0):
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    train, val = next(splitter.split(labels, labels, keys))
    assert not set(keys[train]).intersection(keys[val])
    return train, val


def counts(labels, keys):
    return {"n": len(labels), "positive": int(labels.sum()),
            "negative": int((labels == 0).sum()), "groups": len(set(keys))}


def prepare(stage, batch_size=128):
    test = stage == "test"
    if test and not (ARTIFACTS / "runs" / "fit_complete.json").exists():
        raise RuntimeError("Finish all fits and validation choices before opening held-out data")
    if not test:
        prepare_beaver_grouped(batch_size)
    inputs = {}
    for name in ("safeguard",):
        output = ARTIFACTS / "embeddings" / f"{name}_{stage}.npz"
        if not output.is_file() or not output.with_suffix(".json").is_file():
            inputs[name] = read_dataset(name, test)
    if not inputs:
        print(f"Existing embedding caches for {stage}", flush=True)
        return
    folder = encoder_files()
    gpu = select_gpu()
    print(f"Embedding GPU selection: {gpu}", flush=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu["uuid"]
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModel.from_pretrained(folder, local_files_only=True,
                                      dtype=torch.float16).eval().to("cuda")
    for name, (prompts, responses, labels, keys) in inputs.items():
        start = time.perf_counter()
        if test:
            train_path = ARTIFACTS / "embeddings" / f"{name}_train.npz"
            with np.load(train_path) as train_data:
                known = set(train_data["keys"])
            keep = np.array([key not in known for key in keys])
            raw = counts(labels, keys)
            prompts = [prompt for prompt, include in zip(prompts, keep) if include]
            responses = (None if responses is None else
                         [response for response, include in zip(responses, keep) if include])
            labels, keys = labels[keep], keys[keep]
        vectors, truncated = extract(model, tokenizer, prompts, responses, batch_size)
        if test:
            splits = {"official_test": raw, "evaluated_test": counts(labels, keys),
                      "excluded_prompt_overlap": raw["n"] - len(labels)}
            indices = {}
        else:
            train, val = split_groups(labels, keys)
            indices = {"train": train, "val": val}
            splits = {"official_train": counts(labels, keys),
                      **{split: counts(labels[rows], keys[rows])
                         for split, rows in indices.items()}}
        elapsed = time.perf_counter() - start
        output = ARTIFACTS / "embeddings" / f"{name}_{stage}.npz"
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(".tmp.npz")
        np.savez(temporary, x=vectors, y=labels, keys=keys, **indices)
        temporary.replace(output)
        meta = {"dataset": DATASETS[name][0], "dataset_revision": DATASETS[name][1],
                "encoder": ENCODER, "encoder_revision": ENCODER_REV, "dimension": 384,
                "max_length": 128, "batch_size": batch_size, "encoder_dtype": "float16",
                "truncated": truncated, "elapsed_seconds": elapsed, "gpu": gpu,
                "recorded_at": datetime.now(timezone.utc).isoformat(), "splits": splits}
        write_json(output.with_suffix(".json"), meta)
        print(json.dumps(meta), flush=True)
    del model
    torch.cuda.empty_cache()


def load_splits(name, include_test=False):
    if name == "beaver":
        with np.load(ARTIFACTS / "embeddings" / "beaver_grouped.npz") as data:
            x, y = data["x"].astype(np.float64), data["y"].astype(np.float64)
            center = x[data["train"]].mean(axis=0)
            splits = ("train", "val", "test") if include_test else ("train", "val")
            return {split: (x[data[split]] - center, y[data[split]]) for split in splits}
    with np.load(ARTIFACTS / "embeddings" / f"{name}_train.npz") as data:
        x, y = data["x"].astype(np.float64), data["y"].astype(np.float64)
        train, val = data["train"], data["val"]
    center = x[train].mean(axis=0)
    pairs = {"train": (x[train] - center, y[train]), "val": (x[val] - center, y[val])}
    if include_test:
        with np.load(ARTIFACTS / "embeddings" / f"{name}_test.npz") as data:
            pairs["test"] = (data["x"].astype(np.float64) - center,
                             data["y"].astype(np.float64))
    return pairs


def three_way_groups(keys, seed=0):
    groups = np.random.default_rng(seed).permutation(np.unique(keys))
    first, second = round(.70 * len(groups)), round(.85 * len(groups))
    return {name: np.flatnonzero(np.isin(keys, group_set)) for name, group_set in
            zip(("train", "val", "test"), np.split(groups, [first, second]))}


def prepare_beaver_grouped(batch_size=128):
    dest = ARTIFACTS / "embeddings" / "beaver_grouped.npz"
    if dest.exists() and dest.with_suffix(".json").exists():
        return
    train = read_dataset("beaver")
    test = read_dataset("beaver", test=True)
    seen_train = set(train[3])
    official_keep = np.array([key not in seen_train for key in test[3]])
    pool = {}
    conflicts = set()
    for source in (train, test):
        for prompt, response, label, key in zip(*source):
            pair = (prompt, response)
            if pair in pool and pool[pair][0] != label:
                conflicts.add(pair)
            pool[pair] = (label, key)
    for pair in conflicts:
        del pool[pair]
    cache = {}
    for stage, source, keep in (("train", train, np.ones(len(train[2]), dtype=bool)),
                                ("test", test, official_keep)):
        path = dest.with_name(f"beaver_{stage}.npz")
        if path.exists():
            pairs = list(zip(source[0], source[1]))
            with np.load(path) as saved:
                np.testing.assert_array_equal(saved["keys"], source[3][keep])
                cache.update(zip((pairs[i] for i in np.flatnonzero(keep)), saved["x"]))
    missing = [pair for pair in pool if pair not in cache]
    elapsed, gpu, truncated = 0., None, 0
    if missing:
        start = time.perf_counter()
        folder = encoder_files()
        gpu = select_gpu()
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu["uuid"]
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        import torch
        from transformers import AutoModel, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        model = AutoModel.from_pretrained(folder, local_files_only=True,
                                          dtype=torch.float16).eval().to("cuda")
        prompts, responses = zip(*missing)
        vectors, truncated = extract(model, tokenizer, list(prompts), list(responses), batch_size)
        cache.update(zip(missing, vectors))
        del model
        torch.cuda.empty_cache()
        elapsed = time.perf_counter() - start
    x = np.stack([cache[pair] for pair in pool])
    y = np.array([value[0] for value in pool.values()], dtype=np.uint8)
    keys = np.array([value[1] for value in pool.values()], dtype="U64")
    indices = three_way_groups(keys)
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_suffix(".tmp.npz")
    np.savez(temporary, x=x, y=y, keys=keys, **indices)
    temporary.replace(dest)
    metadata = {"dataset": DATASETS["beaver"][0], "dataset_revision": DATASETS["beaver"][1],
                "encoder_revision": ENCODER_REV, "seed": 0, "group_fractions": [.70, .15, .15],
                "duplicates_removed": len(train[2]) + len(test[2]) - len(y) - len(conflicts),
                "conflicting_pairs_excluded": len(conflicts),
                "reused_embeddings": len(pool) - len(missing),
                "encoded_missing": len(missing), "missing_truncated": truncated,
                "elapsed_seconds": elapsed, "gpu": gpu,
                "official_overlap_audit": {"test_rows": len(test[2]),
                                           "overlap_rows": int((~official_keep).sum()),
                                           "clean_rows": int(official_keep.sum())},
                "splits": {name: counts(y[rows], keys[rows]) for name, rows in indices.items()}}
    write_json(dest.with_suffix(".json"), metadata)
    print(json.dumps(metadata), flush=True)

#!/usr/bin/env python3
import json
import math
import re
import subprocess
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from threadpoolctl import threadpool_limits

from src.data import ARTIFACTS, DATASETS, ROOT, load_splits, write_json
from src.objectives import Adversarial
from src.solvers import CALLS, SOLVERS


def get(path):
    return json.loads(path.read_text())


def pdf_audit(path):
    def poppler(tool, *arguments):
        return subprocess.check_output([tool, *arguments, str(path)], text=True)
    assert path.stat().st_size > 1000 and path.read_bytes().startswith(b"%PDF")
    page_count = int(re.search(r"^Pages:\s+(\d+)", poppler("pdfinfo"), re.MULTILINE)[1])
    assert page_count == 1, path
    info = poppler("pdfinfo", "-f", "1", "-l", str(page_count), "-box")
    sizes = re.findall(r"^Page +\d+ size:\s+([\d.]+) x ([\d.]+) pts", info, re.MULTILINE)
    assert len(sizes) == page_count, info
    bounding_boxes = re.findall(r"^Page +\d+ CropBox:\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", info, re.MULTILINE)
    assert len(bounding_boxes) == page_count, info
    for (width, height), box in zip(sizes, bounding_boxes):
        width, height = float(width), float(height)
        assert abs(width - 396.) < .05 and .35 <= height / width <= 1.15, (width, height)
        np.testing.assert_allclose(list(map(float, box)), [0., 0., width, height], atol=.06)
    fonts = poppler("pdffonts").splitlines()[2:]
    assert fonts and all("TrueType" in font and re.search(r"\byes\s+yes\b", font)
                         for font in fonts), fonts
    assert len(poppler("pdfimages", "-list").splitlines()) == 2, path
    text = subprocess.check_output(["pdftotext", str(path), "-"], text=True)
    assert "(a)" in text, path
    return {"pages": page_count, "width_pt": 396.0, "vector_only": True,
            "embedded_truetype": True, "bytes": path.stat().st_size}


def verify_table(path):
    content = path.read_text()
    width = len(re.search(r"\\begin\{tabular\}\{([lr]+)\}", content)[1])
    assert r"\toprule" in content and r"\midrule" in content and r"\bottomrule" in content
    assert content.rstrip().endswith(r"\end{tabular}")
    line_count = 0
    for row in content.splitlines():
        if row.endswith(r"\\"):
            if row.startswith(r"\multicolumn"):
                assert row.startswith(r"\multicolumn{" + str(width) + "}")
            else:
                assert row.count("&") == width - 1, (path, row)
            assert row.count("$") % 2 == 0, (path, row)
            line_count += 1
    assert line_count > 1


def main():
    folder = ARTIFACTS / "runs"
    config = get(folder / "suite_config.json")
    summary = get(ARTIFACTS / "summary.json")
    devices = get(folder / "devices.json")
    counts = {}
    for prefix, expected in (
        ("synthetic", 2 * len(SOLVERS) * 5),
        ("main", sum(n["dro"] * 6 + (n["linear"] + n["mlp"]) * 13
                     for n in config["seed_counts"].values())),
        ("heat", 2 * 5 * len(config["heatmap_steps"]) ** 2),
        ("ablation", 2 * 7 * 3),
    ):
        records = [get(path) for path in folder.glob(f"{prefix}_*.json")]
        assert len(records) == expected, (prefix, len(records), expected)
        counts[prefix] = len(records)
        for run in records:
            assert run["nfe"] == 0
            assert run["nge"] <= run["budget"] and run["nge"] % CALLS[run["solver"]] == 0
            if run["status"] == "ok":
                assert run["nge"] == run["budget"]
                assert run["history"][-1]["nge"] == run["nge"]
            assert run["device"]["dtype"] == "float64"
            if run["kind"] in devices:
                assert run["device"] == devices[run["kind"]], run["run"]
            assert run["optimizer_seconds"] > 0 and run["diagnostic_seconds"] > 0

    assert len(get(folder / "scaling.json")) == len(config["scaling_sizes"]) * 5
    inspected = []
    for dataset in DATASETS:
        if dataset == "beaver":
            with np.load(ARTIFACTS / "embeddings" / "beaver_grouped.npz") as group:
                train, val, test = (set(group["keys"][group[name]])
                                    for name in ("train", "val", "test"))
                assert len(group["test"]) > 3000
        else:
            with np.load(ARTIFACTS / "embeddings" / f"{dataset}_train.npz") as fit:
                train, val = set(fit["keys"][fit["train"]]), set(fit["keys"][fit["val"]])
            with np.load(ARTIFACTS / "embeddings" / f"{dataset}_test.npz") as held_out:
                test = set(held_out["keys"])
        assert not (train & val or train & test or val & test)
        pairs = load_splits(dataset)
        np.testing.assert_allclose(pairs["train"][0].mean(axis=0), 0., atol=1e-12)
        with threadpool_limits(limits=2):
            for regime in ("nc", "sc"):
                run = get(folder / f"main_{dataset}_mlp_{regime}_BAT-GRAAL_0.json")
                problem = Adversarial(*pairs["train"], model="mlp", mu=run["mu"])
                state = np.load(folder / f'{run["run"]}.npy')
                value = problem.inner_curvature(state, check_lanczos=True)
                assert math.isclose(value, run["history"][-1]["lambda_max"], abs_tol=1e-9)
                inspected.append({"run": run["run"], "lambda_max": value})

    for row in summary["main"]:
        assert row["failures"] == 0, row
        if row["regime"] == "sc":
            assert row["certified_sc_runs"] == row["seed_count"], row
        if row["kind"] == "dro":
            assert row["history"]["gap_width"]["mean"] < 1e-10
        if row["kind"] == "linear":
            assert row["test"]["pgd_linear_max_logit_error"]["mean"] < 1e-10

    paths = list((ARTIFACTS / "evaluation").glob("main_*.json"))
    assert len(paths) == counts["main"]
    for path in paths:
        evaluation, fit = get(path), get(folder / path.name)
        assert evaluation["threshold"] == fit["threshold"]
        if fit["regime"] == "nc":
            assert max(row["lambda_max"] for row in fit["history"]) > 0, fit["run"]
        if "robust_auc" in evaluation:
            assert 0 <= evaluation["robust_auc"] <= evaluation["auc"] + 1e-13
            if "robust_auc_by_radius" in evaluation:
                sweep = evaluation["robust_auc_by_radius"]
                assert math.isclose(sweep["0.0"], evaluation["auc"], abs_tol=1e-12)
                assert sweep[str(fit["epsilon"])] == evaluation["robust_auc"]
                if fit["kind"] == "linear":
                    values = list(sweep.values())
                    assert all(a >= b - 1e-12 for a, b in zip(values, values[1:]))
        if fit["regime"] == "sc":
            assert 0 <= fit["history"][-1]["delta_fraction"] <= 1 + 1e-12
        if "robust_recall" in evaluation:
            assert evaluation["robust_recall"] <= evaluation["malicious_recall"] + 1e-14
            asr = evaluation["asr"]
            if asr is not None:
                assert math.isclose(evaluation["robust_recall"],
                                    evaluation["malicious_recall"] * (1 - asr), abs_tol=1e-12)

    figures = sorted((ROOT / "report" / "figures").glob("*.pdf"))
    tables = sorted((ROOT / "report" / "tables").glob("tab_*.tex"))
    assert len(figures) == 5
    visual = {path.name: pdf_audit(path) for path in figures}
    render = get(ARTIFACTS / "figure_render.json")
    assert render["layout_warnings"] == []
    for kind in ("dro", "linear"):
        rows = [get(path) for path in folder.glob(f"heat_{kind}_*.json")]
        scalar = {(r["grid_x"], r["grid_y"]): r for r in rows if r["solver"] == "Scalar-aGRAAL"}
        for bat in (r for r in rows if r["solver"] == "BAT-GRAAL"):
            counterpart = scalar[bat["grid_x"], bat["grid_y"]]
            assert bat["history"][0]["beta"] == counterpart["history"][0]["beta"] == 1
            assert bat["history"][0]["eta"] == counterpart["history"][0]["eta"]
    assert len(tables) == 7
    for path in tables:
        verify_table(path)
    result = {"run_counts": counts, "scaling_repeats": len(get(folder / "scaling.json")),
              "test_results": len(paths), "split_groups_disjoint": True,
              "test_thresholds_frozen": True, "real_mlp_lanczos_checks": inspected,
              "figure_count": len(figures), "table_count": len(tables),
              "pdf_audit": visual, "figure_layout_warnings": render["layout_warnings"]}
    write_json(ARTIFACTS / "verification.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()

"""Run the notebook experiment and regenerate the portfolio assets."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import nbformat
from nbclient import NotebookClient

matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "chronic_kidney_disease_classification.ipynb"
ASSETS = ROOT / "assets"

# Run inside the notebook kernel so the CLI and notebook use the same experiment.
EXPORT = """
import json

def export_result(label, name, model, metrics, matrix):
    return {
        "pipeline": label,
        "model": name,
        "f1": metrics["F1"],
        "recall": metrics["Recall"],
        "precision": metrics["Precision"],
        "matrix": matrix.tolist(),
        "scores": model.predict_proba(X_test)[:, 1].tolist(),
        "predictions": model.predict(X_test).tolist(),
    }

results = {
    "labels": y_test.tolist(),
    "pipelines": [
        export_result("Minimal preprocessing", minimal_best_name, minimal_final,
                      minimal_test, minimal_cm),
        export_result("Full preprocessing", best_name, final_model, test_row, cm),
    ],
}
with open(EXPORT_PATH, "w", encoding="utf-8") as output:
    json.dump(results, output, allow_nan=False)
"""


def save_confusion_matrices(results):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), layout="constrained")
    fig.patch.set_facecolor("#f3f7f6")
    fig.suptitle("CKD classification on the held-out test set", fontsize=17,
                 fontweight="bold", color="#153533")
    vmax = max(max(row) for result in results for row in result["matrix"])
    captions = [["True negatives", "False positives"], ["Missed CKD", "Detected CKD"]]
    for ax, result in zip(axes, results, strict=True):
        matrix = result["matrix"]
        ax.imshow(matrix, cmap="BuGn", vmin=0, vmax=vmax)
        ax.set_title(f"{result['pipeline']}\n{result['model']}", fontsize=11)
        ax.set(xticks=[0, 1], yticks=[0, 1], xlabel="Predicted", ylabel="Actual")
        ax.set_xticklabels(["No CKD", "CKD"])
        ax.set_yticklabels(["No CKD", "CKD"])
        for row, values in enumerate(matrix):
            for column, count in enumerate(values):
                missed = (row, column) == (1, 0)
                if missed:
                    ax.add_patch(plt.Rectangle(
                        (column - 0.48, row - 0.48), 0.96, 0.96,
                        fill=False, edgecolor="#bc4929", linewidth=2,
                    ))
                color = "white" if count > vmax * 0.65 else "#153533"
                ax.text(column, row - 0.08, count, ha="center", va="center",
                        fontsize=24, fontweight="bold", color=color)
                ax.text(column, row + 0.19, captions[row][column], ha="center",
                        va="center", fontsize=9, color=color)
    fig.savefig(ASSETS / "confusion-matrices.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save-notebook", action="store_true",
                        help="Save executed cells and figures to the notebook.")
    args = parser.parse_args()

    notebook = nbformat.read(NOTEBOOK, as_version=4)
    with TemporaryDirectory() as temporary:
        result_path = Path(temporary) / "results.json"
        notebook.cells.append(nbformat.v4.new_code_cell(
            f"EXPORT_PATH = {str(result_path)!r}\n" + EXPORT
        ))
        NotebookClient(
            notebook, timeout=300, kernel_name="python3",
            resources={"metadata": {"path": str(ROOT)}},
        ).execute()
        notebook.cells.pop()
        results = json.loads(result_path.read_text(encoding="utf-8"))

    ASSETS.mkdir(exist_ok=True)
    (ASSETS / "results.js").write_text(
        "const experiment = " + json.dumps(results, indent=2) + ";\n",
        encoding="utf-8",
    )
    save_confusion_matrices(results["pipelines"])
    if args.save_notebook:
        nbformat.write(notebook, NOTEBOOK)

    for result in results["pipelines"]:
        missed, detected = result["matrix"][1]
        print(f"{result['pipeline']} | {result['model']} | "
              f"F1 {result['f1']:.4f} | CKD recall {result['recall']:.4f} | "
              f"Missed CKD {missed}/{missed + detected}")


if __name__ == "__main__":
    main()

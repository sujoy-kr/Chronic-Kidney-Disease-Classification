const byId = (id) => document.getElementById(id);
const pipeline = byId("pipeline");
const threshold = byId("threshold");
let useModelDefault = true;

for (const [index, result] of experiment.pipelines.entries()) {
  pipeline.add(new Option(result.pipeline, index));
}

function formatRate(numerator, denominator) {
  return denominator ? `${(100 * numerator / denominator).toFixed(1)}%` : "N/A";
}

function render() {
  const result = experiment.pipelines[pipeline.value];
  const cutoff = Number(threshold.value);
  const matrix = [[0, 0], [0, 0]];

  experiment.labels.forEach((label, index) => {
    const predicted = useModelDefault
      ? result.predictions[index]
      : Number(result.scores[index] >= cutoff);
    matrix[label][predicted] += 1;
  });

  const [[tn, fp], [fn, tp]] = matrix;
  byId("model").textContent = `${result.model} | ${experiment.labels.length} test records`;
  byId("threshold-value").textContent = useModelDefault ? "(model default)" : cutoff.toFixed(2);
  byId("threshold-description").textContent = useModelDefault
    ? "Showing the model's original predictions. Move the slider to apply a score cutoff."
    : "Predict CKD when the model score is at or above this threshold.";
  byId("recall").textContent = formatRate(tp, tp + fn);
  byId("precision").textContent = formatRate(tp, tp + fp);
  byId("missed").textContent = `${fn} / ${fn + tp}`;

  for (const [id, count] of Object.entries({ tn, fp, fn, tp })) {
    byId(id).textContent = count;
  }
}

pipeline.addEventListener("change", render);
threshold.addEventListener("input", () => {
  useModelDefault = false;
  render();
});
byId("reset").addEventListener("click", () => {
  useModelDefault = true;
  threshold.value = "0.50";
  render();
});
render();

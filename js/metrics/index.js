// Evaluation Metrics — measure model performance

export const accuracy = (predicted, actual) => {
  if (predicted.length !== actual.length) throw new Error("Array length mismatch");
  const correct = predicted.filter((p, i) => p === actual[i]).length;
  return correct / predicted.length;
};

export const confusionMatrix = (predicted, actual, numClasses) => {
  const matrix = Array.from({ length: numClasses }, () => new Array(numClasses).fill(0));
  predicted.forEach((p, i) => matrix[actual[i]][p]++);
  return matrix;
};

export const precision = (predicted, actual, positiveClass = 1) => {
  const tp = predicted.filter((p, i) => p === positiveClass && actual[i] === positiveClass).length;
  const fp = predicted.filter((p, i) => p === positiveClass && actual[i] !== positiveClass).length;
  return tp + fp === 0 ? 0 : tp / (tp + fp);
};

export const recall = (predicted, actual, positiveClass = 1) => {
  const tp = predicted.filter((p, i) => p === positiveClass && actual[i] === positiveClass).length;
  const fn = predicted.filter((p, i) => p !== positiveClass && actual[i] === positiveClass).length;
  return tp + fn === 0 ? 0 : tp / (tp + fn);
};

export const f1Score = (predicted, actual, positiveClass = 1) => {
  const p = precision(predicted, actual, positiveClass);
  const r = recall(predicted, actual, positiveClass);
  return p + r === 0 ? 0 : (2 * p * r) / (p + r);
};

export const r2Score = (predicted, actual) => {
  const meanActual = actual.reduce((a, b) => a + b, 0) / actual.length;
  const ssTot = actual.reduce((acc, a) => acc + (a - meanActual) ** 2, 0);
  const ssRes = predicted.reduce((acc, p, i) => acc + (actual[i] - p) ** 2, 0);
  return 1 - ssRes / ssTot;
};

export const aucRoc = (scores, actual) => {
  const sorted = scores
    .map((s, i) => ({ score: s, label: actual[i] }))
    .sort((a, b) => b.score - a.score);
  const pos = actual.filter((a) => a === 1).length;
  const neg = actual.length - pos;
  let truePos = 0, falsePos = 0, auc = 0, prevFp = 0;
  sorted.forEach(({ label }) => {
    if (label === 1) truePos++;
    else {
      falsePos++;
      auc += truePos * (falsePos - prevFp);
      prevFp = falsePos;
    }
  });
  return pos * neg === 0 ? 0 : auc / (pos * neg);
};

export const logLoss = (predicted, actual, eps = 1e-15) => {
  const sum = predicted.reduce((acc, p, i) => {
    const clipped = Math.min(Math.max(p, eps), 1 - eps);
    return acc - (actual[i] * Math.log(clipped) + (1 - actual[i]) * Math.log(1 - clipped));
  }, 0);
  return sum / predicted.length;
};

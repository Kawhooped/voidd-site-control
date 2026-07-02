// Loss Functions — measure prediction error during training

export const mse = (predicted, actual) => {
  if (predicted.length !== actual.length) throw new Error("Array length mismatch");
  const sum = predicted.reduce((acc, p, i) => acc + (p - actual[i]) ** 2, 0);
  return sum / predicted.length;
};

export const mseDerivative = (predicted, actual) =>
  predicted.map((p, i) => (2 * (p - actual[i])) / predicted.length);

export const mae = (predicted, actual) => {
  if (predicted.length !== actual.length) throw new Error("Array length mismatch");
  const sum = predicted.reduce((acc, p, i) => acc + Math.abs(p - actual[i]), 0);
  return sum / predicted.length;
};

export const binaryCrossEntropy = (predicted, actual, eps = 1e-15) => {
  if (predicted.length !== actual.length) throw new Error("Array length mismatch");
  const sum = predicted.reduce((acc, p, i) => {
    const clipped = Math.min(Math.max(p, eps), 1 - eps);
    return acc - (actual[i] * Math.log(clipped) + (1 - actual[i]) * Math.log(1 - clipped));
  }, 0);
  return sum / predicted.length;
};

export const categoricalCrossEntropy = (predicted, actual, eps = 1e-15) => {
  if (predicted.length !== actual.length) throw new Error("Array length mismatch");
  return -predicted.reduce((acc, p, i) => acc + actual[i] * Math.log(Math.max(p, eps)), 0);
};

export const huberLoss = (predicted, actual, delta = 1.0) => {
  const sum = predicted.reduce((acc, p, i) => {
    const err = Math.abs(p - actual[i]);
    return acc + (err <= delta ? 0.5 * err ** 2 : delta * (err - 0.5 * delta));
  }, 0);
  return sum / predicted.length;
};

export const hingeLoss = (predicted, actual) => {
  const sum = predicted.reduce((acc, p, i) => acc + Math.max(0, 1 - actual[i] * p), 0);
  return sum / predicted.length;
};

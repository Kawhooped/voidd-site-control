// Activation Functions — core non-linearities for neural networks

export const sigmoid = (x) => 1 / (1 + Math.exp(-x));

export const sigmoidDerivative = (x) => {
  const s = sigmoid(x);
  return s * (1 - s);
};

export const relu = (x) => Math.max(0, x);

export const reluDerivative = (x) => (x > 0 ? 1 : 0);

export const leakyRelu = (x, alpha = 0.01) => (x > 0 ? x : alpha * x);

export const leakyReluDerivative = (x, alpha = 0.01) => (x > 0 ? 1 : alpha);

export const tanh = (x) => Math.tanh(x);

export const tanhDerivative = (x) => 1 - Math.tanh(x) ** 2;

export const softmax = (arr) => {
  const max = Math.max(...arr);
  const exps = arr.map((x) => Math.exp(x - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
};

export const elu = (x, alpha = 1.0) => (x >= 0 ? x : alpha * (Math.exp(x) - 1));

export const eluDerivative = (x, alpha = 1.0) => (x >= 0 ? 1 : alpha * Math.exp(x));

export const swish = (x) => x * sigmoid(x);

export const gelu = (x) => 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x ** 3)));

export const activate = (x, fn) => {
  const fns = { sigmoid, relu, leakyRelu, tanh, elu, swish, gelu };
  if (!fns[fn]) throw new Error(`Unknown activation: ${fn}`);
  return fns[fn](x);
};

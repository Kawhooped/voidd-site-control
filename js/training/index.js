// Training Helpers — learning rate schedules, gradient tools, optimizers

export const clipGradient = (grad, maxNorm) => {
  const norm = Math.sqrt(grad.reduce((acc, g) => acc + g ** 2, 0));
  if (norm > maxNorm) return grad.map((g) => (g * maxNorm) / norm);
  return grad;
};

export const stepDecay = (initialLr, epoch, dropRate = 0.5, epochDrop = 10) =>
  initialLr * Math.pow(dropRate, Math.floor(epoch / epochDrop));

export const exponentialDecay = (initialLr, epoch, decayRate = 0.96) =>
  initialLr * Math.pow(decayRate, epoch);

export const cosineAnnealingLr = (initialLr, epoch, maxEpochs) =>
  (initialLr / 2) * (1 + Math.cos((Math.PI * epoch) / maxEpochs));

export const warmupSchedule = (initialLr, epoch, warmupEpochs) => {
  if (epoch < warmupEpochs) return initialLr * (epoch / warmupEpochs);
  return initialLr;
};

// SGD with momentum
export const sgdStep = (params, grads, velocity, lr, momentum = 0.9) => {
  return params.map((p, i) => {
    velocity[i] = momentum * velocity[i] - lr * grads[i];
    return p + velocity[i];
  });
};

// Adam optimizer state update
export const adamStep = (params, grads, state, lr = 0.001, beta1 = 0.9, beta2 = 0.999, eps = 1e-8) => {
  state.t = (state.t || 0) + 1;
  state.m = state.m || new Array(params.length).fill(0);
  state.v = state.v || new Array(params.length).fill(0);

  return params.map((p, i) => {
    state.m[i] = beta1 * state.m[i] + (1 - beta1) * grads[i];
    state.v[i] = beta2 * state.v[i] + (1 - beta2) * grads[i] ** 2;
    const mHat = state.m[i] / (1 - beta1 ** state.t);
    const vHat = state.v[i] / (1 - beta2 ** state.t);
    return p - (lr * mHat) / (Math.sqrt(vHat) + eps);
  });
};

export const earlyStop = (losses, patience = 5) => {
  if (losses.length < patience) return false;
  const recent = losses.slice(-patience);
  return recent.every((l) => l >= recent[0]);
};

export const epsilonGreedy = (qValues, epsilon) => {
  if (Math.random() < epsilon) return Math.floor(Math.random() * qValues.length);
  return qValues.indexOf(Math.max(...qValues));
};

export const decayEpsilon = (epsilon, minEpsilon = 0.01, decayRate = 0.995) =>
  Math.max(minEpsilon, epsilon * decayRate);

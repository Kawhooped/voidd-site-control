// Data Utilities — preprocessing and transformation helpers

export const normalize = (arr) => {
  const min = Math.min(...arr);
  const max = Math.max(...arr);
  if (max === min) return arr.map(() => 0);
  return arr.map((x) => (x - min) / (max - min));
};

export const standardize = (arr) => {
  const mean = arr.reduce((a, b) => a + b, 0) / arr.length;
  const std = Math.sqrt(arr.reduce((acc, x) => acc + (x - mean) ** 2, 0) / arr.length);
  if (std === 0) return arr.map(() => 0);
  return arr.map((x) => (x - mean) / std);
};

export const oneHotEncode = (index, numClasses) => {
  const vec = new Array(numClasses).fill(0);
  vec[index] = 1;
  return vec;
};

export const shuffle = (arr) => {
  const out = [...arr];
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
};

export const batch = (arr, batchSize) => {
  const batches = [];
  for (let i = 0; i < arr.length; i += batchSize) {
    batches.push(arr.slice(i, i + batchSize));
  }
  return batches;
};

export const trainTestSplit = (X, y, testRatio = 0.2) => {
  const indices = shuffle([...Array(X.length).keys()]);
  const splitAt = Math.floor(X.length * (1 - testRatio));
  const trainIdx = indices.slice(0, splitAt);
  const testIdx = indices.slice(splitAt);
  return {
    xTrain: trainIdx.map((i) => X[i]),
    xTest: testIdx.map((i) => X[i]),
    yTrain: trainIdx.map((i) => y[i]),
    yTest: testIdx.map((i) => y[i]),
  };
};

export const flatten = (arr) => arr.flat(Infinity);

export const transpose = (matrix) =>
  matrix[0].map((_, colIndex) => matrix.map((row) => row[colIndex]));

export const padSequence = (seq, maxLen, padValue = 0) => {
  if (seq.length >= maxLen) return seq.slice(0, maxLen);
  return [...seq, ...new Array(maxLen - seq.length).fill(padValue)];
};

export const tokenize = (text) =>
  text.toLowerCase().replace(/[^a-z0-9\s]/g, "").split(/\s+/).filter(Boolean);

export const buildVocab = (texts) => {
  const vocab = {};
  let idx = 1;
  texts.forEach((text) =>
    tokenize(text).forEach((token) => {
      if (!vocab[token]) vocab[token] = idx++;
    })
  );
  return vocab;
};

export const textToSequence = (text, vocab) =>
  tokenize(text).map((token) => vocab[token] || 0);

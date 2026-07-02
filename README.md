# voidd-neural

An AI/ML utility library focused on neural networks and self-learning programs. Available in both **JavaScript** and **Python**. Built to be extended — grab what you need, add what you build.

---

## Modules

| Module | What it contains |
|--------|-----------------|
| `activation` | Sigmoid, ReLU, Leaky ReLU, Tanh, Softmax, ELU, Swish, GELU |
| `loss` | MSE, MAE, Binary/Categorical Cross-Entropy, Huber, Hinge |
| `data` | Normalize, standardize, batch, shuffle, train/test split, tokenize, vocab |
| `training` | Adam, SGD, gradient clipping, LR schedules, early stopping, epsilon-greedy |
| `metrics` | Accuracy, precision, recall, F1, R², AUC-ROC, log loss |
| `ai-api` | Claude chat, streaming, tool use, multi-turn conversations, retry logic |

---

## JavaScript Usage

```js
import { sigmoid, relu, softmax } from "./js/activation/index.js";
import { mse, binaryCrossEntropy } from "./js/loss/index.js";
import { normalize, batch, trainTestSplit } from "./js/data/index.js";
import { adamStep, epsilonGreedy, decayEpsilon } from "./js/training/index.js";
import { accuracy, f1Score } from "./js/metrics/index.js";
import { claudeChat, buildConversation } from "./js/ai-api/index.js";

// Activation
console.log(sigmoid(0.5));       // 0.622
console.log(softmax([1, 2, 3])); // [0.09, 0.245, 0.665]

// Loss
console.log(mse([0.8, 0.2], [1, 0])); // 0.04

// Data
const normalized = normalize([10, 20, 30, 40]);
const { xTrain, xTest, yTrain, yTest } = trainTestSplit(X, y, 0.2);

// Training — Adam optimizer
const state = {};
const updatedParams = adamStep(params, grads, state);

// Reinforcement learning
let epsilon = 1.0;
const action = epsilonGreedy(qValues, epsilon);
epsilon = decayEpsilon(epsilon);

// Claude API
const reply = await claudeChat("Explain backpropagation in one sentence.");

// Multi-turn conversation
const convo = buildConversation();
const r1 = await convo.send("What is a neural network?");
const r2 = await convo.send("How does it learn?");
```

---

## Python Usage

```python
from python.activation import sigmoid, relu, softmax
from python.loss import mse, binary_cross_entropy
from python.data import normalize, batch, train_test_split
from python.training import adam_step, epsilon_greedy, decay_epsilon
from python.metrics import accuracy, f1_score
from python.ai_api import claude_chat, Conversation

# Activation
print(sigmoid(0.5))        # 0.622
print(softmax([1, 2, 3]))  # [0.09, 0.245, 0.665]

# Loss
print(mse([0.8, 0.2], [1, 0]))  # 0.04

# Data
normalized = normalize([10, 20, 30, 40])
split = train_test_split(X, y, test_ratio=0.2)

# Training — Adam optimizer
state = {}
params = adam_step(params, grads, state)

# Reinforcement learning
epsilon = 1.0
action = epsilon_greedy(q_values, epsilon)
epsilon = decay_epsilon(epsilon)

# Claude API
reply = claude_chat("Explain backpropagation in one sentence.")

# Multi-turn conversation
convo = Conversation()
r1 = convo.send("What is a neural network?")
r2 = convo.send("How does it learn?")
```

---

## Environment Variables

```
ANTHROPIC_API_KEY=your_key_here
```

---

## Structure

```
voidd-site-control/
  js/
    activation/    ← JS activation functions
    loss/          ← JS loss functions
    data/          ← JS data utilities
    training/      ← JS training helpers & optimizers
    metrics/       ← JS evaluation metrics
    ai-api/        ← Claude API wrappers
  python/
    activation/    ← Python activation functions
    loss/          ← Python loss functions
    data/          ← Python data utilities
    training/      ← Python training helpers & optimizers
    metrics/       ← Python evaluation metrics
    ai_api/        ← Claude API wrappers
  docs/
  README.md
```

---

## Roadmap

- Matrix/vector math utilities
- Convolutional layer helpers
- Transformer attention utilities
- Reinforcement learning environments
- Model serialization helpers
- More Claude API patterns (agents, RAG, embeddings)

// AI API Helpers — wrappers for Claude and other model integrations

const CLAUDE_API_URL = "https://api.anthropic.com/v1/messages";

export const claudeChat = async (prompt, options = {}) => {
  const {
    model = "claude-sonnet-4-6",
    maxTokens = 1024,
    systemPrompt = "",
    apiKey = process.env.ANTHROPIC_API_KEY,
  } = options;

  if (!apiKey) throw new Error("ANTHROPIC_API_KEY is required");

  const body = {
    model,
    max_tokens: maxTokens,
    messages: [{ role: "user", content: prompt }],
  };

  if (systemPrompt) body.system = systemPrompt;

  const res = await fetch(CLAUDE_API_URL, {
    method: "POST",
    headers: {
      "x-api-key": apiKey,
      "anthropic-version": "2023-06-01",
      "content-type": "application/json",
    },
    body: JSON.stringify(body),
  });

  if (!res.ok) {
    const err = await res.text();
    throw new Error(`Claude API error ${res.status}: ${err}`);
  }

  const data = await res.json();
  return data.content[0].text;
};

export const claudeStream = async (prompt, onChunk, options = {}) => {
  const {
    model = "claude-sonnet-4-6",
    maxTokens = 1024,
    systemPrompt = "",
    apiKey = process.env.ANTHROPIC_API_KEY,
  } = options;

  if (!apiKey) throw new Error("ANTHROPIC_API_KEY is required");

  const body = {
    model,
    max_tokens: maxTokens,
    stream: true,
    messages: [{ role: "user", content: prompt }],
  };

  if (systemPrompt) body.system = systemPrompt;

  const res = await fetch(CLAUDE_API_URL, {
    method: "POST",
    headers: {
      "x-api-key": apiKey,
      "anthropic-version": "2023-06-01",
      "content-type": "application/json",
    },
    body: JSON.stringify(body),
  });

  if (!res.ok) throw new Error(`Claude API error ${res.status}`);

  const reader = res.body.getReader();
  const decoder = new TextDecoder();

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    const lines = decoder.decode(value).split("\n").filter((l) => l.startsWith("data: "));
    for (const line of lines) {
      try {
        const json = JSON.parse(line.slice(6));
        if (json.type === "content_block_delta") onChunk(json.delta.text);
      } catch (_) {}
    }
  }
};

export const claudeWithTools = async (prompt, tools, options = {}) => {
  const {
    model = "claude-sonnet-4-6",
    maxTokens = 2048,
    apiKey = process.env.ANTHROPIC_API_KEY,
  } = options;

  if (!apiKey) throw new Error("ANTHROPIC_API_KEY is required");

  const res = await fetch(CLAUDE_API_URL, {
    method: "POST",
    headers: {
      "x-api-key": apiKey,
      "anthropic-version": "2023-06-01",
      "content-type": "application/json",
    },
    body: JSON.stringify({
      model,
      max_tokens: maxTokens,
      tools,
      messages: [{ role: "user", content: prompt }],
    }),
  });

  if (!res.ok) throw new Error(`Claude API error ${res.status}`);
  return res.json();
};

export const retryWithBackoff = async (fn, maxRetries = 4, baseDelayMs = 500) => {
  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    try {
      return await fn();
    } catch (err) {
      if (attempt === maxRetries) throw err;
      await new Promise((r) => setTimeout(r, baseDelayMs * 2 ** attempt));
    }
  }
};

export const buildConversation = () => {
  const messages = [];
  return {
    add: (role, content) => messages.push({ role, content }),
    history: () => [...messages],
    send: async (userMessage, options = {}) => {
      messages.push({ role: "user", content: userMessage });
      const {
        model = "claude-sonnet-4-6",
        maxTokens = 1024,
        apiKey = process.env.ANTHROPIC_API_KEY,
      } = options;

      const res = await fetch(CLAUDE_API_URL, {
        method: "POST",
        headers: {
          "x-api-key": apiKey,
          "anthropic-version": "2023-06-01",
          "content-type": "application/json",
        },
        body: JSON.stringify({ model, max_tokens: maxTokens, messages }),
      });

      if (!res.ok) throw new Error(`Claude API error ${res.status}`);
      const data = await res.json();
      const reply = data.content[0].text;
      messages.push({ role: "assistant", content: reply });
      return reply;
    },
  };
};

# Problem Definition

## Research Question

Long-context language models are useful only if they can serve long prompts
and long generations without making decoding prohibitively slow. During
decoding, every new token reads the whole KV cache of the prompt, so decode
attention is memory-bound and its cost grows with context length. The question
this gym studies: **under a fixed, small per-step budget of KV-cache traffic
(a few percent of full attention), which parts of the long prompt's KV cache
should each attention head read at each decode step, so that the model's
outputs stay as close as possible to full attention?**

The model is frozen, and so are its prefill and its KV cache layout (64-token
pages). A method only decides which pages each KV head reads at each decode
step. It pays for every page it reads and for every byte of auxiliary metadata
it consults to make that decision.

## Why It Matters

Long-context workloads stress GPU memory bandwidth, prefill latency and decode
latency. If a serving system can skip most of the KV cache during decoding
while keeping answers stable, it can serve longer documents, larger batches and
longer generations at lower cost, without changing user-visible behaviour.
Skipping must happen at page granularity, because hardware-friendly KV layouts
(and quantized KV caches) favour large pages. Deciding what to skip must also
stay cheap, because the decision itself costs memory traffic.

## Success Criteria

A better method, at the same per-step work budget:

- keeps the next-token distribution closer to full attention on natural
  long-document tasks (government-report summarization, meeting-transcript
  question answering);
- still retrieves specific facts placed deep inside the long prompt; and
- degrades gracefully when the budget gets tighter.

All of this has to hold on held-out documents with needle facts phrased
differently from anything visible during development.

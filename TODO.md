# TODO

## Unbounded in-memory history

The summarizer and evaluator no longer read unbounded history: the summarizer
folds only the messages since its last recap into that recap (capped at
`MAX_SUMMARY_MESSAGES`), and the evaluator reads the run in
`EVAL_CHUNK_MESSAGES`-sized parts, carrying structured notes forward.

The orchestrator's `state["messages"]` list still grows without bound in
memory (append-only). That is a memory concern, not a context-window one.

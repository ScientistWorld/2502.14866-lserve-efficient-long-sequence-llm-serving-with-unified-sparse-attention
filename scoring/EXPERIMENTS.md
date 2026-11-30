# Experiment Overview

Every experiment runs the same frozen long-context LLM on the same long prompts
(8192 tokens) and asks one question: if each attention head may read only a
small, fixed share of the prompt's KV cache at each decode step, how close do
the model's outputs stay to full attention? The work budget is a hard
constraint. A run that reads more than the budget allows, per step or over the
episode, counts as failed and gets the worst value of every metric. Every score
is therefore a fidelity or accuracy measured at a fixed cost.

## decode_fidelity

The central serving trade-off on natural long-document tasks (summarizing a
government report, answering a query about a meeting transcript). At a budget
of 9% of full attention, it measures how far the next-token distribution
drifts from full attention while the model continues the reference answer. The
continuation depends on the whole document, not only on its beginning or end.
A cheap policy that keeps only nearby context drifts measurably.

## needle_retrieval

The same budget, measured on the hardest kind of long-context dependency:
reproducing a specific fact that appears once, deep inside the prompt, when
asked for it later. This separates policies that find the few relevant places
in a long context from policies that only keep recent or generally salient
context. On the hidden test, the facts are phrased differently from the
visible episodes, so success must come from attention to the content and not
from the format.

## tight_budget

Both measurements again at a tighter budget (5.9% of full attention), where
every page counts. This shows how gracefully a policy degrades when resources
shrink, and it leaves room to distinguish policies that are equally good at
the main budget.

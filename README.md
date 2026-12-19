# SecureBot---Cybersecurity-assistant
An AI assistant that answers web application security questions using OWASP's security guides, with a source for every answer.

## How retrieval is evaluated: our own judge, and Ragas only where it adds something

Every search configuration is scored with **MRR** and **MAP@10**. Relevance comes from an LLM judge
that reads each of a run's top 10 chunks next to the question and its reference answer and replies
`RELEVANT` or `NOT_RELEVANT`. [Ragas](https://docs.ragas.io/) is used too, but only from the
query-transform stage on. The table explains why we didn't use Ragas for everything:

| | Our relevance judge + MRR/MAP | Ragas for everything |
| --- | --- | --- |
| What gets scored | **Sections**: each chunk is mapped to its section, repeats dropped | **Chunks**, as retrieved |
| Fair across chunking strategies | Yes | No: cutting one section into three pieces earns three "relevant" hits for the same finding |
| LLM calls | Once per question + chunk, ever (cached) | Again on every run |
| Missed results lower the score | Yes: MAP divides by every relevant section any run found (pooling) | Context precision no; context recall yes |
| Control | Our versioned prompt, about 60 lines of code | Library prompts and metric names change between releases |
| Grades written answers | No | Yes: faithfulness, answer relevancy |

**Example.** The answer lives in one section, `Password Storage › Argon2id`. The hierarchical chunker
returns three small pieces of it in the top 3; the structure-aware chunker returns one chunk holding
all of it. Both found the same thing. Chunk-level scoring would rank the hierarchical chunker higher
only because it cuts finer; section-level scoring gives both the same score.

**So the split is:**

| Stage | Tool |
| --- | --- |
| Comparing search setups (tokenizer, chunking, keyword / semantic / hybrid, reranker, filter) | Our judge + MRR/MAP |
| Query transforms (rewrite, expand, HyDE) | Plus Ragas **context recall**: are all the reference facts in what was retrieved? |
| End-to-end answers | Plus Ragas **faithfulness** and **answer relevancy**, our citation accuracy and refusal accuracy |

The judge is the same model that writes the answers (GPT-6 Luna), a known self-grading bias, so 30
of its relevance labels are checked by hand and the agreement rate is reported with the results.

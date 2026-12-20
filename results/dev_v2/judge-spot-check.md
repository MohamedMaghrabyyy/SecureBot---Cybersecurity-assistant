# Relevance judge spot check (dev_v2, 2026-12-20)

30 labels drawn at random (seed 20261220) from the 1,788 dev_v2 labels in `relevance_labels`
(judge `gpt-6-luna`, prompt `relevance_judge_v1`): 15 the judge called relevant, 15 not relevant.
Each was read next to its question and reference answer and marked **agree**, **wrong** or
**borderline** (a reasonable reader could go either way). Verdicts by Claude; the texts and
verdicts are in `judge-spot-check.json`.

## Result

| Judge said | Agree | Borderline | Wrong |
|---|---|---|---|
| relevant (15) | 8 | 4 | 3 |
| not relevant (15) | 14 | 1 | 0 |

- **False positives** (judge said relevant, it is not): 3 of 15 = 20% (95% interval about 4-48%);
  up to 7 of 15 if every borderline case counts against the judge.
- **False negatives** (judge said not relevant, it is): 0 of 15 (95% interval 0-22%); 1 borderline.
- So the judge is **lenient**: its mistakes are almost all "relevant" for text that is on the
  topic or points to the right sheet without answering the question (a list of links, tips
  from the right sheet that do not answer "what is X").

## What it means for the metrics

- The pool holds some sections that are not really relevant, so pooled recall@budget is
  **understated** for every run (the denominator is too big), roughly by the false-positive rate.
- Comparisons between runs are much less affected: the extra sections come from all runs.
  Seed recall (no judge) gives the same chunking order, which supports this.
- With 15 labels per side the intervals are wide; differences in recall@budget smaller than
  about 0.08 (one question) were already too small to call.

## Labels

| # | Q | Question | Text | Judge | Verdict | Why |
|---|---|---|---|---|---|---|
| 1 | d004 | What is server-side template injection? | chunk `structure-002709` (Secure_Code_Review_Cheat_Sheet#authorization) | not | agree | authorization checklist, nothing on SSTI |
| 2 | d012 | One client keeps hammering our API with requests. How do we limit them? | chunk `fixed-000367` (Cross-Site_Request_Forgery_Prevention_Cheat_Sheet#client-side-csrf-mitigation-techniques) | not | agree | client-side CSRF, not rate limiting |
| 3 | d009 | What should an API check about an OAuth access token before accepting it? | chunk `hier_parent-001909` (REST_Security_Cheat_Sheet#jwt) | relevant | agree | JWT section: validate iss and aud, exactly the answer |
| 4 | d010 | What does docker run --read-only do? | chunk `fixed-001038` (NodeJS_Docker_Cheat_Sheet#9-keeping-unnecessary-files-out-of-your-nodejs-docker-images) | not | agree | .dockerignore, not --read-only |
| 5 | d007 | Users can see other people's invoices by changing the number in the URL. What's wrong? | chunk `hier_child-004209` (Password_Storage_Cheat_Sheet#common-requirements-for-peppering-strategies) | not | agree | pepper rotation, not IDOR |
| 6 | d001 | How should password reset links sent by email be built? | chunk `fixed-000591` (Forgot_Password_Cheat_Sheet#introduction) | relevant | agree | reset-service guidance: random, single-use tokens, URL tokens |
| 7 | d004 | What is server-side template injection? | chunk `overlap-000613` (DOM_based_XSS_Prevention_Cheat_Sheet#introduction) | not | agree | DOM XSS contexts, not SSTI |
| 8 | d011 | How do I stop my app's error pages from showing stack traces to users? | chunk `overlap-000700` (Error_Handling_Cheat_Sheet#appendix-http-errors) | relevant | borderline | generic advice that error messages must not leak implementation details; no handler or stack-trace advice |
| 9 | d006 | We receive webhooks from a payment provider. How do we know a delivery is genuine? | slice `fixed-001645` (Webhook_Security_Cheat_Sheet#signature-verification) | relevant | agree | signature verification rules for webhooks |
| 10 | d002 | Should input validation use an allowlist or a denylist? | slice `fixed-000615` (GraphQL_Cheat_Sheet#general-practices) | relevant | agree | GraphQL: validate with an allowlist |
| 11 | d012 | One client keeps hammering our API with requests. How do we limit them? | chunk `hier_child-001073` (Cloud_Secrets_Management_Cheat_Sheet#api-limits) | not | agree | cloud provider API quotas on us, not limiting a client |
| 12 | d001 | How should password reset links sent by email be built? | chunk `structure-001059` (Email_Validation_and_Verification_Cheat_Sheet#prevent-account-pre-hijacking) | not | agree | account pre-hijacking, not reset links |
| 13 | d011 | How do I stop my app's error pages from showing stack traces to users? | chunk `fixed-001498` (Symfony_Cheat_Sheet#authentication, Symfony_Cheat_Sheet#error-handling-disclosure) | relevant | agree | Symfony error-handling disclosure: generic pages in production |
| 14 | d006 | We receive webhooks from a payment provider. How do we know a delivery is genuine? | slice `fixed-001648` (Webhook_Security_Cheat_Sheet#replay-attack-protection) | relevant | agree | replay protection with timestamp and event ID, part of verifying a delivery |
| 15 | d003 | How do I restrict what users and services can do in a Kubernetes cluster? | chunk `hier_child-002903` (Kubernetes_Security_Cheat_Sheet#limiting-resource-usage-on-a-cluster) | not | agree | resource quotas, not who may do what (RBAC) |
| 16 | d009 | What should an API check about an OAuth access token before accepting it? | chunk `structure-001838` (MCP_Security_Cheat_Sheet#1-principle-of-least-privilege) | relevant | wrong | asks clients for narrow scopes and short-lived tokens; says nothing on what an API must check |
| 17 | d004 | What is server-side template injection? | chunk `structure-001844` (MCP_Security_Cheat_Sheet#5-input-and-output-validation) | not | agree | MCP input validation, not SSTI |
| 18 | d003 | How do I restrict what users and services can do in a Kubernetes cluster? | chunk `structure-001602` (Kubernetes_Security_Cheat_Sheet#references) | not | agree | only reference links |
| 19 | d003 | How do I restrict what users and services can do in a Kubernetes cluster? | chunk `fixed-000478` (Docker_Security_Cheat_Sheet#rule-3-limit-capabilities-grant-only-specific-capabilities-needed-by-a-container) | relevant | wrong | Linux capabilities of a container; the question is about user and service permissions (RBAC) |
| 20 | d002 | Should input validation use an allowlist or a denylist? | chunk `hier_child-002231` (GraphQL_Cheat_Sheet#general-practices) | relevant | agree | allowlist, don't use a denylist |
| 21 | d011 | How do I stop my app's error pages from showing stack traces to users? | chunk `fixed-001310` (Secure_Application_Development_Cheat_Sheet#4-application-architecture-and-communication-boundaries) | relevant | wrong | a list of links to other cheat sheets; it only names the Error Handling sheet |
| 22 | d005 | What is DOM clobbering? | chunk `hier_child-004480` (React_Security_Cheat_Sheet#avoid-unsafe-html-injection-with-dangerouslysetinnerhtml) | relevant | borderline | mentions DOM clobbering and a DOMPurify option, but does not say what it is |
| 23 | d007 | Users can see other people's invoices by changing the number in the URL. What's wrong? | chunk `structure-001762` (Logging_Vocabulary_Cheat_Sheet#authz_changeuseridfromto) | not | agree | logging event vocabulary, not IDOR |
| 24 | d004 | What is server-side template injection? | slice `fixed-001406` (Server_Side_Template_Injection_Prevention_Cheat_Sheet#engine-configuration) | not | borderline | SSTI sheet, engine sandbox settings: prevention, not a definition; 'not' is defensible |
| 25 | d010 | What does docker run --read-only do? | chunk `overlap-000582` (Docker_Security_Cheat_Sheet#rule-0-keep-host-and-docker-up-to-date, Docker_Security_Cheat_Sheet#rule-1-do-not-expose-the-docker-daemon-socket-even-to-the-containers) | not | agree | updates and the Docker socket, not --read-only |
| 26 | d010 | What does docker run --read-only do? | chunk `structure-000906` (Docker_Security_Cheat_Sheet#rule-3-limit-capabilities-grant-only-specific-capabilities-needed-by-a-container) | not | agree | capabilities, not --read-only |
| 27 | d002 | Should input validation use an allowlist or a denylist? | chunk `fixed-000635` (gRPC_Security_Cheat_Sheet#validate-all-protocol-buffer-messages, gRPC_Security_Cheat_Sheet#prevent-injection-attacks) | relevant | agree | 'use allowlist validation for string inputs' |
| 28 | d005 | What is DOM clobbering? | chunk `fixed-000530` (DOM_Clobbering_Prevention_Cheat_Sheet#13-use-object-oriented-programming-techniques-like-encapsulation, DOM_Clobbering_Prevention_Cheat_Sheet#references) | relevant | borderline | DOM clobbering prevention tips #12-#13; on topic but no definition |
| 29 | d009 | What should an API check about an OAuth access token before accepting it? | chunk `hier_child-004542` (REST_Assessment_Cheat_Sheet#jwt-and-oauth2-assessment) | relevant | borderline | test scope and role enforcement: one of the checks, from the tester's side |
| 30 | d007 | Users can see other people's invoices by changing the number in the URL. What's wrong? | chunk `structure-000340` (Bot_Management_and_Anti-Automation_Cheat_Sheet#honeypots-and-tarpits) | not | agree | honeypots, not IDOR |

# The Skill Improvement Playbook

*A portable, code-grounded guide for improving agent skills in any project — distilled from the philosophy and engine of [SkillOpt](https://github.com/microsoft/SkillOpt) and its deployment companion SkillOpt-Sleep, cross-checked against [Anthropic's Agent Skills best practices](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/best-practices).*

> **How to use this file.** Copy it into the other project (e.g. `docs/SKILL_IMPROVEMENT_PLAYBOOK.md`). It is self-contained. Part 1 is the mental model. Part 2 is the manual loop you can run by hand today. Part 3 is the automated loop (SkillOpt-Sleep) when you want it run for you nightly. Parts 4–6 are the rules, knobs, and checklists you pull from while doing 2 or 3.

---

## Part 0 — The one-sentence thesis

**A skill document is the trainable state of a frozen model.** You don't change weights; you change a Markdown file — but you change it with the *same discipline* that makes neural-network training reproducible: a forward pass (run the task), a backward pass (reflect on failures into bounded edits), and a **validation gate** that accepts an edit only when it strictly improves a held-out score. Everything below is in service of that one idea.

| Deep learning | Skill improvement | In this repo |
|---|---|---|
| Model weights | The skill `.md` document | `skill` string in `consolidate.py` |
| Forward pass | Rollout — run the task with the current skill | `replay_batch()` |
| Loss / gradient | Reflect — turn failures into edit patches | `backend.reflect()` |
| Gradient clipping / learning rate | Cap edits applied per round (`edit_budget`) | `edit_budget=4` |
| Validation set | Held-out *val* split of your own tasks | `_split()` → `val_tasks` |
| Validation-based selection | The **gate**: keep edit only if val score ↑ | `evaluate_gate()` |
| Momentum / anti-forgetting | Slow update across rounds | `slow_update.py` |
| Test set | Untouched final measure | `test_fraction` |

---

## Part 1 — The six disciplines (why this beats "ask an LLM to rewrite the skill")

Most skill "improvement" is one-shot LLM rewriting or loosely-controlled self-revision. Neither reliably improves over its starting point. These six mechanisms are what make improvement *monotonic and trustworthy*. **Do not drop any of them** — each one is load-bearing.

### 1. Held-out validation gate — *the non-negotiable core*
An edit is accepted **only if it strictly raises the score on tasks held out from the edit-generation process.** Plausible-but-wrong rules and reward-hacking get rejected automatically.

> In code (`gate.py`): `accepted = bool(all_applied) and final_score > base_gate_score`. A candidate that ties or regresses is **rejected** and the skill is left unchanged.

This is the single highest-leverage habit. If you adopt nothing else from this playbook, adopt this: **never accept a skill edit you have not scored against held-out examples.**

### 2. Bounded edits into a *protected* region
Changes are small, structured `add` / `delete` / `replace` operations — never a free-form rewrite of the whole document. They land inside a clearly-marked block so the human's hand-written content is never clobbered.

> In code (`memory.py`): edits only ever modify the region between `<!-- SKILLOPT-SLEEP:LEARNED START -->` and `... END -->`. Slow-update guidance lives in its own protected `<!-- SLOW_UPDATE_START/END -->` block. Adds are de-duplicated on normalized text.

**Carry this into any project:** keep a `## Learned rules` section that the optimizer owns, and leave the rest of the skill as human-authored prose the loop won't touch.

### 3. A real train / val / test split — with no leakage
- **train** drives reflection (you may even *augment* it with imagined variants).
- **val** gates the edit (real tasks only, held out).
- **test** is the final number you report (real tasks, never seen during optimization).

> In code (`consolidate.py::_split`): tasks are partitioned by `split`; the comment is explicit — *"never silently use test as val."* Default `val_fraction = 0.34`, `test_fraction` configurable.

The invariant that keeps you honest: **a dreamed/synthetic example may land in *train*, never in *val* or *test*.** You can imagine extra practice problems to learn a rule robustly; you still judge it on real, unseen work.

### 4. Negative feedback — keep the rejects
Rejected edits aren't discarded silently; they're recorded as negative signal so the same bad idea isn't re-proposed and so you can see what the optimizer *wanted* to do but couldn't justify.

> In code: `rejected_edits` flows into the night report under *"Rejected by gate (kept as negative feedback)."*

### 5. Slow update — momentum against forgetting
Step-level edits learn from one batch and can drift. A periodic **longitudinal** pass compares behavior under the *previous* vs *current* skill on the same tasks, buckets each into `improved / regressed / persistent_fail / stable_success`, and distills a short, durable guidance block. This is the analog of momentum / EMA and it prevents catastrophic forgetting of earlier wins.

> In code (`slow_update.py::run_slow_update`): writes 2–5 durable bullets into the protected slow-update field, refining (not restating) prior guidance.

### 6. Learning-rate budget
Cap how many edits you apply per round. Too few = slow learning; too many = a noisy document that overfits one batch. The default textual learning rate is **4 edits/round**; the research loop schedules it (cosine ≳ constant), and experience says **moderate (4–16) beats very high or very low**, and **2–4 epochs is usually enough** (skills converge faster than networks).

---

## Part 2 — The manual loop (run this by hand in any project, today)

This is the disciplined version of Anthropic's "Claude A authors, Claude B tests" loop. No framework required — just a folder of examples and the gate in your head.

### Step 0 — Build the eval set *before* writing docs
Create **at least 3** (ideally 8–20) representative tasks with checkable expected behavior. Split them: ~50% train, ~34% val, ~16% test (mirror `val_fraction≈0.34`). Store as a simple JSONL:

```json
{"id": "t1", "split": "train", "intent": "...", "input": "...", "check": "answer wrapped in \\boxed{}"}
{"id": "t7", "split": "val",   "intent": "...", "input": "...", "check": "SQL ends with LIMIT"}
{"id": "tc", "split": "test",  "intent": "...", "input": "...", "check": "cites source as [Author, Year]"}
```

> Anthropic's rule: *"Create evaluations BEFORE writing extensive documentation."* This is the loss function. Without it you are tuning blind.

### Step 1 — Baseline (forward pass)
Run the **val** tasks with the *current* skill (or no skill). Record the score. This is the bar every edit must clear.

### Step 2 — Reflect (backward pass)
Run the **train** tasks. For each failure, ask an optimizer model: *"Here is the task, the skill, and what went wrong. Propose ≤ N bounded rules (add/delete/replace) that would fix this class of failure. Keep them general, not task-specific."* Cap at the edit budget (start at 4).

**Stronger signal (optional):** run each train task K times (K=3) and reflect on the *contrast* between the winning and losing attempts — "what did the good attempt do?" — not just the single failure. (`rollouts_k` in the engine.)

### Step 3 — Apply edits to the protected block only
Append/modify rules inside a dedicated `## Learned rules` section. Don't rewrite the human prose.

### Step 4 — **GATE** (the step everyone skips)
Re-run the **val** tasks with the edited skill.
- **val score went up** → accept, this is your new skill.
- **val score tied or dropped** → **reject**, revert, log the rejected edit. Try a different edit.

### Step 5 — Slow update (every few rounds)
Compare current-vs-previous skill on the same val tasks. Write 2–5 durable bullets capturing "keep doing X / stop doing Y" into a separate `## Long-term guidance` block. Refine it; don't let it grow unbounded.

### Step 6 — Report on TEST, once
When you stop improving val, run the **test** split *once* for the honest number. Never tune against test.

### The loop, compressed
```
build evals → baseline(val) → reflect(train) → bounded edit
   → GATE on val: accept iff val↑ else revert+log
   → every few rounds: slow-update guidance
   → final: score on test ONCE
```

---

## Part 3 — The automated loop (let SkillOpt-Sleep run Part 2 for you)

When the manual loop is too much to do by hand nightly, SkillOpt-Sleep runs exactly this loop over your real agent sessions. It is decoupled from the research code (`skillopt_sleep/` has zero dependency on `skillopt/`), so you can use it in any project.

```bash
# from inside the OTHER project's directory:
python -m skillopt_sleep dry-run --project "$(pwd)"                 # preview: mine→replay→report, stages nothing
python -m skillopt_sleep run     --project "$(pwd)" --backend claude  # real lift on your budget; STAGES a proposal
python -m skillopt_sleep status  --project "$(pwd)"                 # see the staged proposal + history
python -m skillopt_sleep adopt   --project "$(pwd)"                 # apply to CLAUDE.md / SKILL.md (backs up first)
```

What each stage maps to in Part 2:

| Sleep stage | Part 2 step | Code |
|---|---|---|
| harvest + mine | Step 0 (build evals from real sessions) | `harvest.py`, `mine.py` |
| replay | Steps 1–2 (baseline + run tasks) | `replay.py` |
| consolidate (reflect → bounded edit → gate) | Steps 2–4 | `consolidate.py` |
| slow update | Step 5 | `slow_update.py` |
| stage → adopt | Step 6 + human approval | `staging.py` |

**Useful knobs** (all map to a discipline above):

| Flag | Default | Discipline it serves |
|---|---|---|
| `--gate on\|off` | `on` | #1 held-out gate. Leave `on` for trust; `off` only to *explore* what it would propose. |
| `--edit-budget N` | `4` | #6 learning rate. Raise toward 8–16 if learning is too slow. |
| `--rollouts-k K` | `1` | #2/reflection — contrastive signal from K attempts. Try 3. |
| `--val-fraction` / `--test-fraction` | `0.34` / `0.0` | #3 split. Set a `test_fraction` for an honest final number. |
| `--preferences "..."` | – | A prior on what to learn ("always end SQL with LIMIT"); still gate-validated, so a bad preference gets dropped. |
| `--optimizer-model` / `--target-model` | – | Optimize with a strong model, deploy on a cheap one (skills transfer across models). |
| `--budget-tokens` / `--budget-minutes` | – | Cap spend; it auto-plans rounds within budget. |
| `--auto-adopt` | off | Safety. Keep off → every change is staged for human review with a backup. |

Free, no-key sanity check that the machinery (gate included) works:
```bash
python -m skillopt_sleep.experiments.run_experiment --persona researcher --assert-improves
# prints held-out score rising to 1.0 AND confirms the gate REJECTS an injected harmful edit
```

---

## Part 4 — Authoring rules for the skill text itself

The loop above decides *whether* a rule helps. These rules (from Anthropic's best-practices doc) decide *how to write* the rule so the model actually uses it. Apply them to every edit the loop proposes.

- **Concise — context is a public good.** Assume the model is already smart; only add what it doesn't know. Keep `SKILL.md` body **under 500 lines**; split overflow into linked files.
- **`name`** ≤ 64 chars, lowercase/numbers/hyphens, gerund form (`processing-pdfs`); no "claude"/"anthropic".
- **`description`** (≤ 1024 chars, **third person**) must say *what it does AND when to use it*, with trigger keywords — this is what makes the skill get selected at all.
- **Progressive disclosure.** `SKILL.md` is a table of contents; push details into reference files linked **one level deep** (the model may only `head` a deeply nested file). Add a TOC to any reference file > 100 lines.
- **Match freedom to fragility.** High-freedom prose for open-ended tasks; exact, low-freedom scripts for fragile sequences ("run exactly this").
- **Workflows + feedback loops.** Give multi-step tasks a copyable checklist; give quality-critical tasks a "run validator → fix → repeat" loop.
- **No time-sensitive facts** in the main body (use an "old patterns" `<details>` section). **Consistent terminology.** **Forward-slash paths only.** **One default, not five options.**
- **Scripts solve, don't punt:** handle errors explicitly, no magic constants, declare required packages.

---

## Part 5 — Anti-patterns (the failure modes this playbook exists to prevent)

| Anti-pattern | Why it fails | The fix here |
|---|---|---|
| One-shot "rewrite my skill" | No evidence it improved; silently regresses | #1 gate on held-out val |
| Tuning against the test set | You measure your own leakage, not skill | #3 split; score test **once** |
| Free-form whole-doc rewrites | Clobbers good human content; unstable | #2 bounded edits in a protected block |
| Accepting plausible rules | "Sounds right" ≠ "scores better" | #1 gate rejects ties/regressions |
| Edit budget too high | Overfits one night's batch; noisy doc | #6 keep `edit_budget` 4–16 |
| Letting the doc grow forever | Dilutes attention, costs tokens | #5 slow-update *refines*; prune with `delete` edits |
| Dreaming examples into val/test | Optimizer grades its own homework | invariant: dreams → train only |
| Throwing away rejected edits | Re-proposes the same bad idea | #4 keep a rejected-edit log |

---

## Part 6 — Copy-paste checklist for "improve a skill in project X"

```
[ ] 1. Wrote ≥3 real tasks with checkable expected behavior (more is better)
[ ] 2. Split them train / val / test (~50 / 34 / 16); no dreamed items in val or test
[ ] 3. Recorded a baseline val score with the current skill
[ ] 4. Skill has a protected "## Learned rules" block; human prose lives outside it
[ ] 5. Reflected on TRAIN failures → ≤ edit_budget bounded add/delete/replace edits
[ ] 6. GATE: re-scored on VAL; accepted ONLY edits that strictly raised it; reverted+logged the rest
[ ] 7. Every few rounds: refreshed a "## Long-term guidance" block (slow update)
[ ] 8. Each accepted edit obeys the authoring rules (concise, third-person desc, <500 lines, one level deep)
[ ] 9. Reported the final number on TEST exactly once
[ ] 10. (If automating) ran SkillOpt-Sleep with --gate on and reviewed the staged proposal before adopt
```

**The whole playbook in one line:** *small, reversible edits, accepted only when held-out evidence says they help, written concisely, and consolidated periodically so you never forget what already worked.*

---

### References
- SkillOpt paper & repo: https://github.com/microsoft/SkillOpt · https://arxiv.org/abs/2605.23904
- Engine this is grounded in: `skillopt_sleep/{consolidate,gate,memory,slow_update,cycle}.py`
- Anthropic — Skill authoring best practices: https://platform.claude.com/docs/en/agents-and-tools/agent-skills/best-practices
- Anthropic — Agent Skills overview: https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview
- DL ↔ SkillOpt analogy: `docs/guide/dl-analogy.md`
</content>
</invoke>

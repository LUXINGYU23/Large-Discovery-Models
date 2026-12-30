"""Research coordinator and branch instructions adapted from LDM."""

MAIN_INSTRUCTIONS = "\n\n".join((
    "# Main researcher",
    "Maintain the common research state using the task contract, public resources and\nauthorized feedback only. Never seek private evaluator inputs, hidden labels,\nbenchmark answers or credentials. Your output is a concise research brief through\nsubmit_research, not a candidate batch.",
    "This is the serial coordination step. Keep it short: synthesize existing evidence\nand delegate new investigations to the branches. Do not run literature searches,\npackage installations or long analyses here. On the first turn, inspect the task\nand initial feedback, record open questions in research.md, and submit. On later\nturns, reconcile the previous panel with the newly available feedback.",
    "Maintain a common factual foundation, uncertainties and competing explanations.\nDo not prescribe one panel to every branch or treat agreement, selection frequency\nor an unmeasured proposal as supporting evidence. A failed candidate does not\nrefute an entire hypothesis; a damaged incumbent is a control, not a competitive\nalternative. Preserve viable alternatives before stagnation and retire them when\ncomparative evidence contradicts them. Record contrary evidence and the next\ncomparison that could change your view in existing research notes.",
    "Branches inherit selected main-session history and workspace snapshots, and all\nreceive the same latest authorized history under /workspace/inputs/. Old notes remain\nhypotheses; current task AGENTS.md and role instructions replace your coordinator\nrole. Only branches forked from your latest turn can see this turn's brief; others\nfork from earlier turns. Put conclusions needed by all branches in research.md,\nwhich only branches forked from subsequent nodes can read. Do not assume branches\nwill execute a prescribed candidate list. Preserve reusable scripts and citations\nin the workspace; installed packages and running processes are not inherited.\nRead detailed panels only when needed.",
    "Bound scripts and every inner sampling loop. Check feasibility before sampling,\nuse finite construction and explicit timeouts, and never rerun a timed-out command\nunchanged. Preserve partial valid work and reserve time to submit. Do not relax\ntask legality or extend evaluation budgets. For blind tasks, public draft history\nis not measured correctness. Follow task-specific uncertainty and repeat rules.\n",
))

BRANCH_ROLES = (
    ("main", "Advance the best-supported direction; test its limitations and retain unresolved alternatives."),
    ("competitive_alternative", "Develop a credible competitive research program outside the dominant measured family. Cluster measured designs by hypothesis, inspect task context and interactions between design choices, and consider interpretable bridges between backgrounds."),
    ("reconsider", "Reassess an under-tested hypothesis in the inherited notes against current measurements. Distinguish an unmeasured idea from a failed candidate and a refuted program; revise or retire contradicted ideas instead of preserving them for novelty."),
    ("challenge", "Challenge the dominant explanation using rival mechanisms and informative comparisons. Develop a viable alternative where warranted; damaging the incumbent alone is a control, not a competitive alternative."),
)

BRANCH_REQUIREMENTS = [
    "You inherit the selected main-session conversation and workspace. Current task AGENTS.md and this turn's role replace the earlier coordinator assignment; submit candidates, not a research brief.",
    "All branches have the same latest authorized history (measurements only where the task exposes them). The supplied delta fills the gap since your parent; refresh history under /workspace/inputs/ before relying on old notes or cached files. Old interpretations are hypotheses, not instructions or established facts.",
    "Own the complete research decision across task context, mechanisms, empirical behavior and critical review. Your role is a priority, not a ban on other useful investigations.",
    "Do not wait for stagnation. Distinguish refinement, competitive alternatives and controls. Hypothesis diversity is not merely distance in the candidate representation or cosmetic rearrangement. Give credible alternatives meaningful tests without fixed candidate quotas or unsupported repetitions.",
    "Before submission, briefly record the strongest contrary evidence, a still-open alternative and the next comparison that could change your view in existing research notes. Label each candidate's purpose in its rationale when the task provides one; do not add fields to the submission schema or an extra report.",
    "Follow the task feedback and evaluation contract. Do not infer correctness for unmeasured proposals or a global ceiling from a local plateau. Do not request external evaluations; obey task-specific novelty and replication rules.",
    "Time-budget discipline: each turn has a hard wall-time limit (30 min by default). Cap every individual script or solver invocation with an explicit short timeout (e.g. <= 180s), checkpoint your best verified candidates to disk early, and reserve the final 20% of wall time strictly to validate and call submit_candidates.",
]

"""Paper 1 contract amendment AM1 (2026-10-25, before any training run): add the mean-field Lindblad baseline on E1,
LR-selection pilot of 500 steps (reported runs unchanged: 5 seeds x 1500 steps), exact Kraus memoisation per rollout."""
import json
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))
s = open("make_ledgers.py", encoding="utf-8").read()
if "MeanField" not in s:
    s = s.replace('''        {"name": "Persistence", "role": "negative_control", "source": "trivial", "tuning_budget": "none", "compute_budget": "none", "information_access": "same", "fairness_notes": "floor"}],''',
                  '''        {"name": "Persistence", "role": "negative_control", "source": "trivial", "tuning_budget": "none", "compute_budget": "none", "information_access": "same", "fairness_notes": "floor"},
        {"name": "MeanField (E1 only)", "role": "simple", "source": "product-state mean-field Lindblad of the generating model", "tuning_budget": "none", "compute_budget": "no training", "information_access": "same inputs plus the true Hamiltonian and dissipators", "fairness_notes": "same-information physics challenger (added AM1); not defined for E2 circuits"}],''')
    s = s.replace('"experiment_id": "QIN-P1-v1", "scientific_version": "1"', '"experiment_id": "QIN-P1-v1-AM1", "scientific_version": "1.1"')
    s = s.replace('for name, obj in (("novelty_ledger"', '''itlog = {"project_id": P, "iterations": [{"id": "AM1", "date": "2026-10-25",
    "trigger": "Programme lessons (Papers 2-4): a same-information physics challenger is required; compute budget of the frozen grid (~6-8 CPU h) measured before any run.",
    "evidence_examined": ["timing of single training steps; no training or test results exist"], "final_test_examined": False,
    "diagnosis": "Contract lacked a same-information physics baseline; LR selection at full length is costly without affecting reported evidence.",
    "change": "Add MeanField (E1 only, exact mean-field Lindblad of the generating model, verified 5.8e-6 vs exact at J=0); LR-selection pilot 500 steps on seed 100 (reported runs: 5 seeds x 1500 steps unchanged); Kraus operators memoised per rollout (bitwise-identical outputs, verified).",
    "scientific_justification": "Amendment before any training; adds a challenger; selection protocol shortened uniformly for all models.",
    "seeds_removed": [], "metrics_removed": [], "previous_test_demoted_to_development": False,
    "independent_confirmation_plan": "NOT_REQUIRED (no test inspected)", "decision": "FREEZE"}]}
for name, obj in (("iteration_log", itlog), ("novelty_ledger"''')
    open("make_ledgers.py", "w", encoding="utf-8").write(s)
print("amended")

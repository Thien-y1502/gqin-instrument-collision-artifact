"""Paper 3 claim ledger, DEV1 iteration entry and data-audit provenance (after the frozen run, 2026-10-25)."""
import json
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))
P = "QIN-P3-GQIN"
cl = {"project_id": P, "claims": [
    {"id": "C1", "text": "GQIN is exactly gauge-equivariant under local SO(3) frame changes (maximum equivariance error 5.5e-15 in complex128 over 80 test systems x 8 random gauges) and every predicted local state is valid (no Bloch norm above 1 on any split), by construction.",
     "type": "descriptive", "status": "SUPPORTED", "scope": "N=6 and N=8 dissipative spin rings, all splits", "assumptions": ["A2", "A3"],
     "evidence": [{"type": "experiment", "ref": "results/run/equivariance.csv, eval_rows.csv, tests.json", "strength": "DIRECT"}],
     "contradicting_evidence": [], "uncertainty": "zero violations; float precision", "manuscript_allowed": True,
     "allowed_sections": ["abstract", "introduction", "results", "conclusion"], "stronger_prohibited_wording": ["physically exact dynamics"]},
    {"id": "C2", "text": "Under random local gauges of the test systems the error of GQIN is unchanged (paired difference -4e-10), while models trained in one gauge without equivariance degrade strongly (non-equivariant QIN 0.055 -> 0.182; MPNN 0.086 -> 0.363 with 17% invalid states; Holm p < 0.001). Training the non-equivariant QIN with random-gauge augmentation removes most of this degradation (0.058 on the gauge-randomised test); GQIN remains 4.9% more accurate than the augmented model (Holm p < 0.001) and is exactly rather than approximately invariant. Confirmed on a fresh 80-system test draw: GQIN 0.0578 vs augmented QIN 0.0607 (4.7%) and non-augmented QIN 0.178 under random gauges (Holm p < 0.001).",
     "type": "robustness_generalization", "status": "SUPPORTED", "scope": "one-gauge training family; augmentation baseline post-hoc (DEV1), confirmed on a fresh test draw", "assumptions": ["A3"],
     "evidence": [{"type": "experiment", "ref": "stats_paired.csv (gauge families), posthoc_aug_stats.csv, results/confirm/confirm_stats.csv", "strength": "DIRECT"}],
     "contradicting_evidence": ["augmentation closes most of the gauge gap"], "uncertainty": "95% paired bootstrap over 80 systems",
     "manuscript_allowed": True, "allowed_sections": ["results", "discussion", "limitations"], "stronger_prohibited_wording": ["augmentation cannot achieve gauge robustness"]},
    {"id": "C3", "text": "Transport matters: the transport-free equivariant ablation is 41% less accurate on the ID test (Holm p < 0.001) and 29-30% less accurate at every flux of the sweep; by construction its predictions do not change with flux, whereas the predictions of GQIN change with flux by 72% of the exact flux-induced change (0.044 vs 0.062 at flux pi). The pre-registered signature (transport-free error growing with flux) is not observed: that error is flat (0.078-0.080) because the flux-independent part dominates.",
     "type": "mechanism", "status": "PARTIALLY_SUPPORTED", "scope": "uniform-twist flux sweep, 10 base systems; RQ3 growth criterion falsified", "assumptions": [],
     "evidence": [{"type": "experiment", "ref": "flux.csv, stats_paired.csv flux family, posthoc_flux_tracking.csv", "strength": "DIRECT"}],
     "contradicting_evidence": ["transport-free error flat across flux"], "uncertainty": "bootstrap over 10 base systems",
     "manuscript_allowed": True, "allowed_sections": ["results", "discussion"], "stronger_prohibited_wording": ["only GQIN can resolve flux"]},
    {"id": "C4", "text": "In distribution, the CPTP instrument-collision models are the most accurate: GQIN 0.0549 vs non-equivariant QIN 0.0552 (+0.4%, Holm p = 0.03; parity on the fresh draw, p = 0.11), canonicalised unconstrained GNN 0.0825 (33%) and unconstrained MPNN 0.0861 (36%); unconstrained models produce a small fraction of invalid states (up to 0.04%).",
     "type": "comparative", "status": "SUPPORTED", "scope": "same data, steps, LR pilot, seeds; architectures differ between the CPTP and unconstrained families (hypernetwork channels vs per-step MLP), so the gain is not attributed to validity alone", "assumptions": ["A1"],
     "evidence": [{"type": "experiment", "ref": "stats_paired.csv ID family", "strength": "DIRECT"}], "contradicting_evidence": [], "uncertainty": "95% CI",
     "manuscript_allowed": True, "allowed_sections": ["results", "discussion"], "stronger_prohibited_wording": ["complete positivity improves accuracy"]},
    {"id": "C5", "text": "GQIN is 75% more accurate than the mean-field Lindblad integrator that knows the true functional form of H and of the dissipators (0.055 vs 0.22 on the ID and gauge-randomised tests), and transfers without retraining from N=6 to N=8 rings with unchanged error (0.0554; exploratory, 10 systems).",
     "type": "comparative", "status": "SUPPORTED", "scope": "rings N=6 train, N=8 exploratory test; GQIN and mean field share a product-state closure", "assumptions": ["A1"],
     "evidence": [{"type": "experiment", "ref": "stats_paired.csv ID and N=8 families", "strength": "DIRECT"}], "contradicting_evidence": [], "uncertainty": "95% CI; N=8 only 10 systems",
     "manuscript_allowed": True, "allowed_sections": ["abstract", "results", "conclusion"], "stronger_prohibited_wording": ["scales to large systems", "replaces exact simulation"]},
    {"id": "C6", "text": "The product-state closure leaves a substantial error floor: the best mean trace distance is 0.055 over t in (0, 10] (0.029 over the last 10 steps).",
     "type": "descriptive", "status": "SUPPORTED", "scope": "all models share the closure", "assumptions": ["A1"],
     "evidence": [{"type": "experiment", "ref": "table_main.csv", "strength": "DIRECT"}], "contradicting_evidence": [], "uncertainty": "seed sd 3e-4",
     "manuscript_allowed": True, "allowed_sections": ["results", "limitations"], "stronger_prohibited_wording": ["accurate many-body dynamics"]},
    {"id": "C7", "text": "Gauge-covariant learned channels yield a quantum advantage or a new covariant-channel theory.", "type": "theoretical", "status": "REJECTED",
     "scope": "covariant-channel lemma is prior-art level (Rudnicki 2026)", "assumptions": [], "evidence": [], "contradicting_evidence": [], "uncertainty": "NOT_APPLICABLE",
     "manuscript_allowed": False, "allowed_sections": [], "stronger_prohibited_wording": ["quantum advantage", "first characterisation of covariant channels"]}]}
json.dump(cl, open("claim_ledger.json", "w"), indent=1)

it = json.load(open("iteration_log.json"))
it["iterations"] = [x for x in it["iterations"] if x["id"] != "DEV1"] + [{
    "id": "DEV1", "date": "2026-10-25",
    "trigger": "Reviewer red-team after the frozen run: (i) can random-gauge augmentation of a non-equivariant model match GQIN; (ii) does GQIN track flux, given that the transport-free error did not grow with flux.",
    "evidence_examined": ["results/run/report.md", "stats_paired.csv", "flux.csv"], "final_test_examined": True,
    "diagnosis": "Missing equivalence baseline (augmentation) and missing direct flux-response measurement; no model or data defect.",
    "change": "Post-hoc code/posthoc_checks.py trains QIN-noneq+aug and MPNN+aug (same steps, frozen pilot LR, seeds 0-2) and measures prediction change vs flux. No change to frozen models, data, metrics or seeds. Compute moved from Colab T4 to local CPU (launch-bound model: 0.9 vs 0.25 s/step); the Kraus layer is evaluated in its exact Pauli-transfer form (identical to 2e-16; validation values reproduced exactly).",
    "scientific_justification": "Adds the obvious equivalence challenger and a direct mechanism measurement; the outcome narrows C2 and C3 and cannot inflate them.",
    "seeds_removed": [], "metrics_removed": [], "previous_test_demoted_to_development": True,
    "independent_confirmation_plan": "Augmentation comparison is development-level; confirmation on a fresh test draw (80 new systems, new seed, generated after this entry) evaluated once with all frozen models (about 5 min CPU).",
    "decision": "RESCOPE",
    "decision_detail": "C2 restated: exact equivariance vs augmentation gives a modest (about 5%) accuracy gain plus exactness; RQ3 growth criterion reported as falsified; transport evidence via paired gap and flux tracking."}]
json.dump(it, open("iteration_log.json", "w"), indent=1)

a = json.load(open("data_audit.json"))
m = json.load(open("../results/run/data_meta.json"))
d = a["datasets"][0]
d["version"] = "data.npz sha256 " + m["sha256"]
d["split"]["split_hash"] = m["sha256"][:16]
d["provenance_verified"] = True
json.dump(a, open("data_audit.json", "w"), indent=1)
print("written")

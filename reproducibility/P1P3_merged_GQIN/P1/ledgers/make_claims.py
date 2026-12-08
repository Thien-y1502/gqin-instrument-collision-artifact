"""Paper 1 claim ledger (2026-10-26) from results/analysis/tables.md (frozen contract v1-AM1, 5 seeds x 1500 steps,
Colab run; paired bootstrap over test trajectories, Holm). The user approved merging Paper 1 into Paper 3."""
import json
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))
T = "results/analysis/tables.md"


def claim(i, text, typ, status, scope, contra, sections, prohibited):
    return {"id": i, "text": text, "type": typ, "status": status, "scope": scope, "assumptions": [],
            "evidence": [{"type": "experiment", "ref": T + "; results/analysis/summary.json", "strength": "DIRECT"}],
            "contradicting_evidence": contra, "uncertainty": "5 seeds; paired bootstrap over 128 test trajectories, Holm", "manuscript_allowed": True,
            "allowed_sections": sections, "stronger_prohibited_wording": prohibited}


claims = [
    claim("C1", "On the dissipative XXZ ring the instrument-routed CPTP collision model (QIN) is less accurate than unconstrained message passing in the extrapolation horizon: trace distance 0.042 vs 0.027 (MPNN, Transformer), the baselines being 48-56% better (Holm p = 0.001); in N = 8 size transfer MPNN is 30% better (p = 0.02).",
          "comparative", "SUPPORTED", "negative result for the proposed cell; E1 spin ring", [], ["results", "discussion", "limitations"], ["QIN outperforms neural baselines"]),
    claim("C2", "On IBM Lagos noise-model circuits QIN is at parity with MPNN (-2.5%, p = 0.10), better than Transformer (-11%) and GRU-MPNN (-34%), and worse than NODE-MPNN (+23%; all Holm p = 0.001), with 2.9e3 vs 6.9e4 parameters.",
          "comparative", "SUPPORTED", "E2 device circuits", [], ["results"], ["state of the art on device data"]),
    claim("C3", "Instrument routing and complete positivity of the messages are not shown to matter: the fixed-routing (open-quantum-walk) variant is 2.9% better than state-dependent routing on E1 and at parity on E2, and the unconstrained (free) collision variant is 8.3% better on E1; removing interaction (LocalKraus) hurts on both (8.6% and 16.5%).",
          "mechanism", "SUPPORTED", "ablations at equal budget", ["routing variant comparisons differ in sign between E1 and E2 for QIN-value"], ["results", "discussion"], ["state-dependent routing is the key mechanism"]),
    claim("C4", "Physical validity does not separate the models on these tasks: unconstrained baselines produced no invalid single-site states (fraction 0.000 on E1 and E2), so the validity guarantee of QIN has no measurable accuracy or stability benefit here.",
          "descriptive", "SUPPORTED", "E1, E2", [], ["results", "limitations"], ["unconstrained baselines produce invalid states"]),
    claim("C5", "All learned models are far more accurate than the mean-field Lindblad dynamics of the generating model (QIN: 84% lower extrapolation error on E1, 91% for N = 8) and than persistence.",
          "comparative", "SUPPORTED", "E1", [], ["results"], ["better than exact simulation"]),
    claim("C6", "QIN is parameter-efficient (416 parameters on E1 vs 6.9e4 for MPNN) at 1.5x the extrapolation error of the best baseline.",
          "deployment_practicality", "SUPPORTED", "E1", [], ["results", "discussion"], ["more efficient overall"]),
    claim("C7", "The selected learning rate for most models is the largest value of the grid (0.01), so all models, QIN included, may be under-tuned; conclusions are bounded to the frozen grid.",
          "descriptive", "SUPPORTED", "limitation", [], ["limitations"], ["tuned to convergence"]),
]
claims.append(claim("C8", "Theorem 1 holds on all trained models (0 violations) but is quantitatively vacuous for interacting QIN layers: the certified per-step Lipschitz constant is 4.2-4.8 (E1) and 6.0-6.5 (E2), so the rollout bound grows exponentially (median tightness ratio ~1e7-1e17); it is informative only for the non-interacting LocalKraus layer (L = 0.70 on E1, tightness 1.4-1.6). Empirically, CP layers are close to non-expansive (maximum empirical Lipschitz 1.00-1.17 for the QIN family vs 1.32-1.90 for unconstrained MPNN/NODE/Transformer/GRU).",
    "theoretical", "SUPPORTED", "results/analysis/certificates.json (cert_analysis.py, Colab)", ["certificate vacuous for interacting layers"], ["results", "limitations"], ["certified stability", "tight certificate"]))
json.dump({"project_id": "QIN-P1", "claims": claims}, open("claim_ledger.json", "w"), indent=1)
print("written")

"""Verify saved bundles and measure test AP sensitivity, without model selection."""
from compare import sets, out, here, test, y, scores, logits, threadpool_limits
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score as ap

saved = pd.read_csv(out/"scores.csv",float_precision="round_trip")
lines = ["# Feature sensitivity", "", "Mean loss in historical AP after five random shuffles per field. Device indicators move together. Positive loss indicates reliance, not causality. Correlated features can distort these estimates.", ""]
with threadpool_limits(limits=1):
    for run in saved.columns[3:]:
        bundle = joblib.load(out/f"{run}.joblib")
        frame = sets[run[0]]
        assert list(frame)==bundle["features"]
        x = frame.to_numpy(dtype=float)[test]
        def score(arr):
            return bundle["calibrator"].predict_proba(logits(scores(bundle["model"],arr)))[:,1]
        np.testing.assert_allclose(score(x),saved[run],atol=1e-8)
        if run not in ("A_Logistic","B_XGBoost","C_Logistic"):
            continue
        groups = {}
        for i,key in enumerate(frame):
            groups.setdefault("device_type" if key.startswith("device_type") else key,[]).append(i)
        losses = {}
        baseline = ap(y[test],saved[run])
        for key,cols in groups.items():
            rng = np.random.default_rng(42)
            shuffled = x.copy()
            values = []
            for _ in range(5):
                shuffled[:,cols] = x[rng.permutation(len(x))][:,cols]
                values.append(ap(y[test],score(shuffled)))
            losses[key] = baseline-np.mean(values)
        lines.extend(["## "+run,"","| Field | AP loss |","|---|---|"])
        for k,v in sorted(losses.items(),key=lambda pair:-pair[1]):
            lines.append(f"| {k} | {v:.6f} |")
        lines.append("")
assert len(saved.columns)==15
(here/"sensitivity.md").write_text("\n".join(lines),encoding="utf-8")
print("All 12 bundles verified")

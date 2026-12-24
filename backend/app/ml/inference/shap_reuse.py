"""Bounded, model-local reuse of exact numerical TreeSHAP results."""
from collections import OrderedDict
import json
import logging

import numpy as np

from app.ml.inference.shap_jobs import ShapTask


class ExplanationCache:
    """Owned by one synchronous worker with an immutable loaded booster.

    TreeSHAP explores both children at a split. Matching only the leaf reached
    by normal prediction is insufficient. Compare against every split in every
    tree, including off-path nodes, and keep missing values in a separate bin.
    """

    def __init__(self, booster, capacity=8192):
        self.booster = booster
        self.capacity = capacity
        self.entries = OrderedDict()
        self.hits = self.misses = 0
        self.cuts = None
        try:
            model = json.loads(booster.save_raw(raw_format="json"))["learner"]["gradient_booster"]
            if model["name"] != "gbtree":
                return
            thresholds = {}
            for tree in model["model"]["trees"]:
                if any(tree["split_type"]):
                    return
                for child, index, split in zip(tree["left_children"], tree["split_indices"],
                                               tree["split_conditions"], strict=True):
                    if child >= 0:
                        thresholds.setdefault(index, set()).add(split)
            if thresholds and all(len(t) < 65535 and np.isfinite(list(t)).all()
                                  for t in thresholds.values()):
                self.cuts = [(i, np.array(sorted(t), dtype=np.float32))
                             for i, t in thresholds.items()]
        except Exception:
            logging.warning("Unknown booster format, using uncached TreeSHAP")

    def explain(self, task):
        matrix = task.matrix
        if (not self.cuts or task.booster is not self.booster or matrix.dtype != np.float32
                or np.isinf(matrix).any() or matrix.shape[1] != self.booster.num_features()):
            return task.compute_batch()
        bins = np.empty((len(matrix), len(self.cuts)), dtype=np.uint16)
        for j, (index, cuts) in enumerate(self.cuts):
            values = matrix[:, index]
            # XGBoost branches left for strictly smaller values.
            bins[:, j] = np.searchsorted(cuts, values, side="right")
            bins[np.isnan(values), j] = 65535
        keys = [(task.names, row.tobytes()) for row in bins]
        resolved, needed = {}, {}
        for i, key in enumerate(keys):
            if key in self.entries:
                self.entries.move_to_end(key)
                resolved[key] = self.entries[key]
            else:
                needed.setdefault(key, i)
        if needed:
            drivers = ShapTask(self.booster, task.names, matrix[list(needed.values())]).compute_batch()
            for key, result in zip(needed, drivers, strict=True):
                resolved[key] = self.entries[key] = result
                if len(self.entries) > self.capacity:
                    self.entries.popitem(last=False)
        self.misses += len(needed)
        self.hits += len(keys) - len(needed)
        return [[item.copy() for item in resolved[key]] for key in keys]

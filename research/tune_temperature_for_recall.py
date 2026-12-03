"""Grid-search temperature to maximise recall at tau=0.9 with a precision floor."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from sklearn.metrics import precision_score, recall_score

from vt_holter.config import PipelineConfig
from vt_holter.pretrained.ecg_fm import ECG_FM_Encoder
from vt_holter.pretrained.probe import ECG_FM_Probe, load_dataset

CKPT = Path(__file__).resolve().parent / "pretrained" / "mimic_iv_ecg_physionet_pretrained.pt"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", default="research/ecgfm_probe")
    parser.add_argument("--tau", type=float, default=0.9)
    parser.add_argument("--precision-floor", type=float, default=0.9)
    args = parser.parse_args()

    base = Path(args.probe)
    cfg = PipelineConfig.from_yaml()
    payload = torch.load(base / "probe.pt", map_location="cpu", weights_only=True)
    pool = payload.get("pool", "mean")
    encoder = ECG_FM_Encoder.from_checkpoint(CKPT, pool=pool)
    if "encoder" in payload:
        encoder.load_state_dict(payload["encoder"])
    model = ECG_FM_Probe(encoder)
    model.head.load_state_dict(payload["head"])
    model.eval()

    X, y, indices, _ = load_dataset(Path("research/vt_dataset"), cfg)
    chunks = []
    with torch.no_grad():
        for start in range(0, len(indices["val"]), 8):
            batch = indices["val"][start:start + 8]
            x = torch.as_tensor(np.asarray(X[batch]), dtype=torch.float32)
            chunks.append(model(x).squeeze(-1).numpy())
    logits = np.concatenate(chunks)
    truth = y[indices["val"]].astype(int)

    rows = []
    for temperature in np.linspace(0.2, 1.5, 60):
        probabilities = expit(logits / temperature)
        prediction = (probabilities >= args.tau).astype(int)
        precision = float(precision_score(truth, prediction, zero_division=0))
        recall = float(recall_score(truth, prediction, zero_division=0))
        rows.append({"temperature": round(float(temperature), 3),
                     "precision": precision, "recall": recall,
                     "n_accepted": int(prediction.sum())})
    feasible = [r for r in rows if r["precision"] >= args.precision_floor]
    best = max(feasible, key=lambda r: r["recall"]) if feasible else max(rows, key=lambda r: r["precision"])
    print(json.dumps({"tau": args.tau, "precision_floor": args.precision_floor,
                      "best": best, "top": sorted(rows, key=lambda r: -r["recall"])[:8]},
                     indent=2))


if __name__ == "__main__":
    main()

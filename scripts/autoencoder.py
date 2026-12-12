"""CPU autoencoder comparison for server metric anomalies."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from metricsad.data import load_csv, time_split
from metricsad.features import RollingFeatures
from metricsad.model import (
    best_f1_threshold,
    build_iforest_pipeline,
    evaluate,
    iforest_scores,
    split_xy,
)


class AutoEncoder(nn.Module):
    def __init__(self, d):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(d, 16),
            nn.ReLU(),
            nn.Linear(16, 6),
            nn.ReLU(),
        )

        self.decoder = nn.Sequential(
            nn.Linear(6, 16),
            nn.ReLU(),
            nn.Linear(16, d),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def recon_error(model, Z):
    model.eval()

    with torch.no_grad():
        x = torch.from_numpy(Z)

        return (
            (model(x) - x) ** 2
        ).mean(dim=1).numpy()


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(2)

    assert not torch.cuda.is_available()

    df = load_csv("data/metrics.csv")

    train, val, test = time_split(df)

    feat = RollingFeatures(window=12).fit(train)

    F_tr = feat.transform(train).to_numpy()
    F_val = feat.transform(val).to_numpy()
    F_te = feat.transform(test).to_numpy()

    normal = train["label"].to_numpy() == 0

    assert int(normal.sum()) == 13426

    scaler = StandardScaler().fit(F_tr[normal])

    Z_tr = scaler.transform(
        F_tr[normal]
    ).astype(np.float32)

    Z_val = scaler.transform(
        F_val
    ).astype(np.float32)

    Z_te = scaler.transform(
        F_te
    ).astype(np.float32)

    print("========== TRAINING DATA ==========")
    print("Normal training rows:", len(Z_tr))
    print("Excluded anomalous rows:", int((~normal).sum()))
    print("Validation rows:", len(Z_val))
    print("Test rows:", len(Z_te))
    print("Input features:", Z_tr.shape[1])

    model = AutoEncoder(Z_tr.shape[1])

    parameters = sum(
        p.numel() for p in model.parameters()
    )

    print("Trainable parameters:", parameters)

    opt = torch.optim.Adam(
        model.parameters(), lr=1e-3
    )

    loss_fn = nn.MSELoss()

    loader = DataLoader(
        TensorDataset(torch.from_numpy(Z_tr)),
        batch_size=256,
        shuffle=True,
    )

    history = []

    print("\n========== TRAIN ALL 20 EPOCHS ==========")

    for epoch in range(1, 21):
        model.train()

        total = 0.0

        for (xb,) in loader:
            opt.zero_grad()

            loss = loss_fn(model(xb), xb)

            loss.backward()
            opt.step()

            total += loss.item() * len(xb)

        mse = total / len(Z_tr)

        assert np.isfinite(mse)

        history.append({
            "epoch": epoch,
            "train_mse": float(mse),
        })

        print(
            f"epoch {epoch:02d}/20 "
            f"train MSE {mse:.6f}"
        )

    y_val = val["label"].to_numpy()
    y_te = test["label"].to_numpy()

    val_errors = recon_error(model, Z_val)
    test_errors = recon_error(model, Z_te)

    # Threshold selected on validation data only.
    thr, val_f1 = best_f1_threshold(
        y_val, val_errors
    )

    results = {
        "autoencoder": evaluate(
            y_te, test_errors, thr
        )
    }

    print("\n========== AUTOENCODER THRESHOLD ==========")
    print("Validation F1:", val_f1)
    print("Threshold:", thr)

    print("\n========== FIT ISOLATIONFOREST ==========")

    X_tr, _ = split_xy(train)
    X_val, _ = split_xy(val)
    X_te, _ = split_xy(test)

    iso = build_iforest_pipeline().fit(X_tr)

    s_val, _ = iforest_scores(iso, X_val)

    iso_thr, iso_val_f1 = best_f1_threshold(
        y_val, s_val
    )

    s_te, _ = iforest_scores(iso, X_te)

    results["isolation_forest"] = evaluate(
        y_te, s_te, iso_thr
    )

    # Reuse the original tuned RandomForest results.
    results["random_forest_tuned"] = json.loads(
        Path("reports/metrics.json").read_text()
    )["test"]

    print("\n========== SAVE AUTOENCODER ARTIFACTS ==========")

    torch.save(
        model.state_dict(),
        "models/autoencoder.pt",
    )

    joblib.dump(
        {
            "features": feat,
            "scaler": scaler,
        },
        "models/autoencoder_preprocess.joblib",
        compress=3,
    )

    joblib.dump(
        iso,
        "models/comparison_iforest.joblib",
        compress=3,
    )

    meta = {
        "author": "Tariq Hussain",
        "architecture": [27, 16, 6, 16, 27],
        "epochs": 20,
        "batch_size": 256,
        "learning_rate": 0.001,
        "parameters": parameters,
        "normal_training_rows": len(Z_tr),
        "excluded_anomalies": int((~normal).sum()),
        "window": 12,
        "threshold": thr,
        "validation_f1": val_f1,
        "isolation_forest_threshold": iso_thr,
        "isolation_forest_validation_f1": iso_val_f1,
        "torch_version": torch.__version__,
        "device": "cpu",
        "seed": 42,
    }

    for path, value in (
        ("models/autoencoder_meta.json", meta),
        ("reports/autoencoder-training.json", history),
        ("reports/comparison.json", results),
    ):
        Path(path).write_text(
            json.dumps(value, indent=2) + "\n"
        )

    predictions = test[
        ["timestamp", "host", "label"]
    ].copy()

    predictions["autoencoder_score"] = test_errors

    predictions["autoencoder_prediction"] = (
        test_errors >= thr
    ).astype(int)

    predictions["isolation_forest_score"] = s_te

    predictions["isolation_forest_prediction"] = (
        s_te >= iso_thr
    ).astype(int)

    predictions.to_csv(
        "reports/autoencoder_comparison_predictions.csv",
        index=False,
    )

    print("\nTest period comparison:")
    print(
        pd.DataFrame(results).T[[
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "average_precision",
        ]].round(6).to_string()
    )

    print("AUTOENCODER TRAINING: PASS")


if __name__ == "__main__":
    main()

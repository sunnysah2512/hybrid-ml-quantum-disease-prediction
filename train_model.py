from __future__ import annotations

import argparse
from pathlib import Path

from model_core import save_bundle, train_all
import pandas as pd

parser = argparse.ArgumentParser(description="Train the Hybrid AI + Quantum CDSS model.")
parser.add_argument("--data", required=True, help="CSV dataset path")
parser.add_argument("--target", default="disease", help="Target/disease column")
parser.add_argument("--no-quantum", action="store_true", help="Skip quantum model")
parser.add_argument("--output", default="artifacts/model_bundle.joblib", help="Output model path")
args = parser.parse_args()

path = Path(args.data)
df = pd.read_csv(path)
bundle = train_all(df, target=args.target, enable_quantum=not args.no_quantum)
save_bundle(bundle, args.output)
print(f"Saved model to {args.output}")
for name, metrics in bundle.metrics.items():
    if "accuracy" in metrics:
        print(f"{name}: accuracy={metrics['accuracy']:.4f}, f1={metrics['f1']:.4f}")

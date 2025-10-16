#!/usr/bin/env python3
import os, yaml, joblib, pandas as pd
from sklearn.metrics import accuracy_score, classification_report

def main(config_path):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    model_path = cfg['training']['model_path']
    proc = cfg['data']['processed_dir']
    test_path = os.path.join(proc, 'test.csv')
    metrics_path = cfg['evaluation']['metrics_path']
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)

    clf = joblib.load(model_path)
    df = pd.read_csv(test_path)
    X = df.drop(columns=['target'])
    y = df['target']

    preds = clf.predict(X)
    acc = accuracy_score(y, preds)
    report = classification_report(y, preds)
    with open(metrics_path, 'w') as f:
        f.write(f"accuracy: {acc:.4f}\n\n")
        f.write(report)
    print(f"Evaluation done. Accuracy={acc:.4f}. Metrics written to {metrics_path}")

if __name__ == "__main__":
    import sys
    cfg = sys.argv[1] if len(sys.argv)>1 else "config.yaml"
    main(cfg)

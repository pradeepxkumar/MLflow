#!/usr/bin/env python3
import os, yaml, joblib, pandas as pd
from sklearn.ensemble import RandomForestClassifier

def main(config_path):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    proc = cfg['data']['processed_dir']
    train_path = os.path.join(proc, 'train.csv')
    model_path = cfg['training']['model_path']
    os.makedirs(os.path.dirname(model_path), exist_ok=True)

    df = pd.read_csv(train_path)
    X = df.drop(columns=['target'])
    y = df['target']

    clf = RandomForestClassifier(n_estimators=cfg['training'].get('n_estimators',100),
                                 random_state=cfg['training'].get('random_state',42))
    clf.fit(X, y)
    joblib.dump(clf, model_path)
    print(f"Model trained and saved to {model_path}")

if __name__ == "__main__":
    import sys
    cfg = sys.argv[1] if len(sys.argv)>1 else "config.yaml"
    main(cfg)

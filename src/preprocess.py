#!/usr/bin/env python3
import os, yaml, argparse
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

def main(config_path):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    raw_dir = cfg['data']['raw_dir']
    processed_dir = cfg['data']['processed_dir']
    raw_file = os.path.join(raw_dir, cfg['data'].get('raw_file','iris_raw.csv'))
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(processed_dir, exist_ok=True)

    # If user provided csv, use it; otherwise make a sample iris csv
    if os.path.exists(raw_file):
        df = pd.read_csv(raw_file)
        print(f"Loaded raw CSV from {raw_file}")
    else:
        print("No raw CSV found; creating sample Iris dataset for demo.")
        iris = load_iris(as_frame=True)
        df = pd.concat([iris.data, iris.target.rename('target')], axis=1)
        df.to_csv(raw_file, index=False)
        print(f"Sample raw CSV saved to {raw_file}")

    # simple split and save
    test_size = cfg['preprocessing'].get('test_size', 0.2)
    rs = cfg['preprocessing'].get('random_state', 42)
    train, test = train_test_split(df, test_size=test_size, random_state=rs, stratify=df.get('target',None))
    train.to_csv(os.path.join(processed_dir, 'train.csv'), index=False)
    test.to_csv(os.path.join(processed_dir, 'test.csv'), index=False)
    print(f"Saved processed train/test to {processed_dir}")

if __name__ == "__main__":
    import sys
    cfg = sys.argv[1] if len(sys.argv)>1 else "config.yaml"
    main(cfg)

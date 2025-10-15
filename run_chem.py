import argparse
import yaml
from training.loop_chem import TrainConfig, train_eval

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="configs/chem_only_mitotox.yaml")
    args = p.parse_args()

    with open(args.config) as f:
        cfg_dict = yaml.safe_load(f)
    cfg = TrainConfig(**cfg_dict)
    train_eval(cfg)

if __name__ == "__main__":
    main()

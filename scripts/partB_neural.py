"""Train the neural challenger and compare the frozen models on the Part A test set."""

import pandas as pd
from threadpoolctl import threadpool_limits

from src.cleaning import DATA
from src.neural_eval import evaluate_test, fit_challenger, read_stage2
from src.neural_report import write_report


def main():
    with threadpool_limits(limits=1):
        train = pd.read_csv(DATA / "train.csv")
        pipeline, rule = read_stage2()
        network, decision, history, development = fit_challenger(train, pipeline, rule)
        print(f"Locked before test | serve={decision['recommendation']} | "
              f"neural cutoff={decision['threshold']:.2f}")
        test = pd.read_csv(DATA / "test.csv")
        results = evaluate_test(train, test, pipeline, network, decision)
    write_report(decision, history, development, results, len(test))
    print(f"Neural | best epoch={decision['best_epoch']} | stopped={decision['stop_epoch']} | "
          f"test PR-AUC={results.iloc[1]['PR-AUC']:.6f} | "
          f"INR/1000={results.iloc[1]['INR per 1,000']:.2f}")


if __name__ == "__main__":
    main()

"""Run Part B Stage 2 from the project root on CPU."""

import pandas as pd
from threadpoolctl import threadpool_limits

from src.cancel import select_and_save
from src.cancel_audit import evaluate
from src.cancel_explain import explain
from src.cancel_report import write_report
from src.cleaning import DATA


def main():
    with threadpool_limits(limits=1):
        train = pd.read_csv(DATA / "train.csv")
        model, rule, folds, ranking, sweep = select_and_save(train)
        print(f"Locked on training folds | {rule['model']} | threshold={rule['threshold']:.2f}")
        test = pd.read_csv(DATA / "test.csv")
        audit, boost = evaluate(train, test, model, rule)
        explanation = explain(boost, test)
    write_report(rule, folds, ranking, sweep, audit, explanation)
    print("PASS | Hand precision, recall and F1, root Gini and three raw-margin SHAP checks")
    print(f"Cancel | {rule['model']} | threshold={rule['threshold']:.2f} | "
          f"test PR-AUC={audit['test_ap']:.6f} | INR/1000={audit['costs'].iloc[0].inr_per_1000:.2f}")


if __name__ == "__main__":
    main()

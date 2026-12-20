"""Run customer segmentation, anomaly scoring and restaurant recommendations."""

import pandas as pd
from threadpoolctl import threadpool_limits

from src.anomalies import anomaly_analysis
from src.cleaning import DATA
from src.customer_report import write_report
from src.recommender import recommendation_analysis
from src.segmentation import segment_customers


def main():
    with threadpool_limits(limits=1):
        segments = segment_customers(pd.read_csv(DATA / "customers.csv"))
        anomalies = anomaly_analysis()
        ratings = recommendation_analysis()
    write_report(segments, anomalies, ratings)
    print(f"Part C | K={segments['elbow']} | PCs for 95%={segments['keep']} | "
          f"orders={anomalies['total']} | global RMSE={ratings['baseline']:.6f} | "
          f"item RMSE={ratings['item_rmse']:.6f}")


if __name__ == "__main__":
    main()

"""Fit and audit Part B Stage 1 from the repository root."""

from threadpoolctl import threadpool_limits

from src.eta import train_eta
from src.eta_report import write_eta_report


def main():
    # Avoid competing CPU thread pools on small notebook runtimes.
    with threadpool_limits(limits=1):
        search, linear, evaluation, final = train_eta()
    write_eta_report(search, linear, evaluation, final)
    reduction = 100 * (1 - final.test_rmse / evaluation["baseline"])
    print(f"ETA | {final.model} | RMSE={final.test_rmse:.6f} min | reduction={reduction:.4f}% | "
          f"log rows={len(search.runs) + 1}")
    assert final.test_rmse <= 0.7 * evaluation["baseline"], "30% RMSE target missed. Report the result."


if __name__ == "__main__":
    main()

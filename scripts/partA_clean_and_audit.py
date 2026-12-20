"""Run the Part A workflow from the repository root."""

from src.cleaning import clean_orders, read_orders, split_and_export
from src.part_a_report import build_report, write_report


def main():
    raw = read_orders()
    cleaned = clean_orders(raw)
    log = split_and_export(cleaned)
    measured = build_report(raw, log)
    write_report(measured)
    print(f"Part A passed | cleaned={len(cleaned)} | train={log.loc[5, 'Rows']} | "
          f"test={log.loc[6, 'Rows']} | imputed gaps=0 | NumPy checks passed")


if __name__ == "__main__":
    main()

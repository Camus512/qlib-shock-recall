"""Two price paths with equal closes and different loss timing. No data download."""
import pandas as pd

from shock_recall import shock_recall


def main():
    close = pd.Series(100.0, index=pd.RangeIndex(271))
    # Both histories have the same overnight drop and intraday recovery.
    opening = pd.Series(98.0, index=close.index)
    same_phase = shock_recall(close, opening).iloc[-1]
    # Now the most recent 20 sessions open higher and fall intraday.
    opening.iloc[-20:] = 102.0
    other_phase = shock_recall(close, opening).iloc[-1]
    print(f"Repeated overnight losses   {same_phase:6.2f}")
    print(f"Switched to intraday losses {other_phase:6.2f}")


if __name__ == "__main__":
    main()

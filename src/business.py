"""Business-impact metric used to pick the best model and the decision threshold.

Assumptions (edit to match your business):
  * Contacting a customer with a retention offer costs OFFER_COST.
  * A churner who receives the offer is retained with probability SAVE_RATE,
    and a retained customer is worth CUSTOMER_VALUE in future revenue.
"""
import numpy as np

OFFER_COST = 20.0
SAVE_RATE = 0.30
CUSTOMER_VALUE = 500.0


def net_benefit(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    contacted = y_pred == 1
    true_positives = np.sum(contacted & (y_true == 1))
    return float(true_positives * SAVE_RATE * CUSTOMER_VALUE - contacted.sum() * OFFER_COST)


def best_threshold(y_true, proba, grid=None):
    """Return (threshold, net_benefit) maximising expected profit."""
    grid = np.linspace(0.05, 0.95, 91) if grid is None else grid
    scores = [net_benefit(y_true, proba >= t) for t in grid]
    i = int(np.argmax(scores))
    return float(grid[i]), float(scores[i])

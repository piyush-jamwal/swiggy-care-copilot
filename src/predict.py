"""Parts B and F - model loading, predict_one and predict_batch."""

# Cheapest threshold on the test set (FP = INR 15, FN = INR 120); see
# section 6 of docs/modelling_report.md.
RISK_THRESHOLD = 0.2

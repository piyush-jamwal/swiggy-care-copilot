# Modelling Report

## 1. Customer segments

### Choosing K

K-Means was fitted on the standardised customer table (1,048 customers) with `random_state=42`.

| K | Inertia | Silhouette |
|---|---|---|
| 2 | 1473.63 | 0.5337 |
| 3 | 465.91 | 0.7000 |
| 4 | 362.45 | 0.5825 |
| 5 | 305.30 | 0.5770 |
| 6 | 260.36 | 0.4918 |

We chose K=3 after comparing inertia and silhouette score for K=2 to 6. K=3 has the highest silhouette score (0.70), so its clusters are the best separated. Inertia falls by 1,008 from K=2 to K=3 but by only 103 from K=3 to K=4, so the elbow is at K=3. K=6 has the lowest inertia (260.36), but inertia tends to fall as K grows, and its silhouette score is the lowest (0.49).

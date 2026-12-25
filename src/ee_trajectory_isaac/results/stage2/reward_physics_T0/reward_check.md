| motion | true | proxy | time | jerk2 | dimensionless | excess | return | discounted | progress | grasp | lift | exit | success | fail | excess | jerk | time | limit | pred |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline (straight, back) | 0.94 | 0.93 | 3.19 | 5.57 | 1974 | 0.07 | 22.53 | 17.65 | 4.91 | 2.91 | 3.18 | 5.11 | 9.30 | -0.27 | -0.12 | -0.99 | -1.05 | 0.00 | -0.43 |
| smooth pass 0.1 m/s | 0.97 | 0.96 | 3.43 | 6.42 | 3235 | 0.70 | 23.10 | 17.68 | 4.94 | 2.98 | 3.23 | 5.38 | 9.61 | -0.08 | -0.04 | -1.14 | -1.09 | 0.00 | -0.68 |
| brakes first | 1.00 | 1.00 | 3.64 | 8.80 | 7138 | 0.02 | 23.30 | 16.88 | 4.96 | 3.00 | 3.28 | 5.34 | 9.96 | 0.00 | -0.00 | -1.56 | -1.11 | 0.00 | -0.58 |
| hard stop at the grasp | 0.99 | 0.98 | 3.50 | 6.20 | 2963 | 0.97 | 22.57 | 17.08 | 4.82 | 2.99 | 3.26 | 6.06 | 9.77 | -0.04 | -1.17 | -1.11 | -1.08 | 0.00 | -0.93 |
| fast, high jerk | 0.95 | 0.94 | 3.14 | 5.61 | 2026 | 0.07 | 21.53 | 16.76 | 4.91 | 2.91 | 3.18 | 5.11 | 9.38 | -0.27 | -0.14 | -1.00 | -1.02 | 0.00 | -1.52 |
| deep | 0.94 | 0.93 | 4.75 | 9.03 | 13761 | 0.97 | 2.38 | 1.30 | 4.91 | 2.91 | 3.18 | 5.11 | 9.30 | -0.27 | -18.88 | -1.52 | -1.49 | 0.00 | -0.87 |
| hits the table | 0.00 | 0.00 | nan | nan | nan | 0.01 | -8.94 | -7.86 | 3.53 | 0.00 | 0.00 | 0.00 | 0.00 | -10.00 | -0.00 | -0.63 | -0.41 | 0.00 | -1.43 |
| knocks the object | 0.00 | 0.00 | nan | nan | nan | 0.48 | -40.06 | -17.41 | 4.48 | 0.00 | 0.00 | 0.00 | 0.00 | -0.31 | -37.48 | -0.86 | -4.37 | 0.00 | -1.51 |
| IR only (closes far away) | 0.00 | 0.00 | nan | nan | nan | 0.00 | -8.76 | -7.92 | 2.15 | 0.00 | 0.00 | 0.00 | 0.00 | -10.00 | -0.00 | -0.49 | -0.31 | 0.00 | -0.11 |
| empty closing (at the object) | 0.82 | 0.85 | 3.06 | 5.25 | 1604 | 0.07 | 20.04 | 15.79 | 4.76 | 2.79 | 2.94 | 4.61 | 8.48 | -1.25 | -0.02 | -0.91 | -0.95 | 0.00 | -0.42 |
| high grasp (tilts) | 0.22 | 0.22 | 3.41 | 5.98 | 2454 | 0.39 | 3.18 | 4.11 | 4.62 | 0.70 | 0.77 | 1.20 | 2.23 | 0.00 | -0.56 | -0.92 | -3.71 | 0.00 | -1.15 |
| drops the object | 0.00 | 0.00 | nan | nan | nan | 0.07 | -2.18 | -1.17 | 4.91 | 2.91 | 0.80 | 1.16 | 0.00 | -9.96 | -0.12 | -0.83 | -0.76 | 0.00 | -0.28 |
| still | 0.00 | 0.00 | nan | nan | nan | 0.00 | -5.11 | -2.93 | -0.04 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -0.55 | -4.50 | 0.00 | -0.02 |
| extremely slow | 0.59 | 0.58 | 8.88 | 0.19 | 4816 | 0.27 | -36.09 | -16.59 | 4.26 | 2.06 | 2.24 | 3.00 | 5.78 | -2.89 | -47.36 | -0.04 | -2.48 | 0.00 | -0.66 |
| postpones the grasp | 0.83 | 0.82 | 4.23 | 3.53 | 5158 | 0.15 | 17.21 | 12.87 | 4.79 | 2.61 | 2.84 | 4.45 | 8.20 | -0.66 | -2.25 | -0.56 | -1.55 | 0.00 | -0.65 |
| approach 1.2 s, exit 1.2 s | 0.95 | 0.95 | 3.09 | 5.59 | 1936 | 0.07 | 22.01 | 17.14 | 4.91 | 2.92 | 3.19 | 5.13 | 9.45 | -0.23 | -0.11 | -0.99 | -1.01 | 0.00 | -1.25 |
| approach 2.4 s, exit 2.2 s | 0.93 | 0.92 | 3.43 | 4.03 | 2006 | 0.08 | 22.65 | 17.43 | 4.89 | 2.88 | 3.16 | 5.02 | 9.18 | -0.31 | -0.27 | -0.72 | -1.15 | 0.00 | -0.03 |
| approach 3.2 s, exit 3.0 s | 0.88 | 0.88 | 4.38 | 1.23 | 2095 | 0.12 | 19.07 | 14.05 | 4.82 | 2.80 | 3.05 | 4.71 | 8.75 | -0.59 | -2.72 | -0.24 | -1.46 | 0.00 | -0.06 |
| approach 4.2 s, exit 4.0 s | 0.78 | 0.77 | 5.76 | 0.48 | 2606 | 0.15 | 10.95 | 7.69 | 4.64 | 2.51 | 2.74 | 4.17 | 7.70 | -1.29 | -7.41 | -0.10 | -1.85 | 0.00 | -0.15 |

failed checks: none

| w_jerk | w_excess | best pace | failed (undiscounted) |
|---|---|---|---|
| 0.5 | 4.0 | baseline (straight, back) | - |
| 0.5 | 8.0 | baseline (straight, back) | - |
| 0.5 | 16.0 | baseline (straight, back) | return: deep (successful episodes) > still, return: extremely slow (successful episodes) > still |
| 1.0 | 4.0 | baseline (straight, back) | - |
| 1.0 | 8.0 | baseline (straight, back) | - |
| 1.0 | 16.0 | baseline (straight, back) | return: deep (successful episodes) > still, return: extremely slow (successful episodes) > still |
| 2.0 | 4.0 | approach 2.4 s, exit 2.2 s | - |
| 2.0 | 8.0 | baseline (straight, back) | - |
| 2.0 | 16.0 | baseline (straight, back) | return: deep (successful episodes) > still, return: extremely slow (successful episodes) > still |
| 4.0 | 4.0 | approach 2.4 s, exit 2.2 s | - |
| 4.0 | 8.0 | approach 2.4 s, exit 2.2 s | - |
| 4.0 | 16.0 | baseline (straight, back) | return: deep (successful episodes) > still, return: extremely slow (successful episodes) > still |
| 8.0 | 4.0 | approach 2.4 s, exit 2.2 s | - |
| 8.0 | 8.0 | approach 2.4 s, exit 2.2 s | - |
| 8.0 | 16.0 | approach 2.4 s, exit 2.2 s | return: deep (successful episodes) > still, return: extremely slow (successful episodes) > still |

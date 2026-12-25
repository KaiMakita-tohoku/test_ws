| motion | true | proxy | time | jerk2 | dimensionless | excess | return | discounted | progress | grasp | lift | exit | success | fail | excess | jerk | time | pred |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline (straight, back) | 0.95 | 0.94 | 3.32 | 4.61 | 27712 | 0.09 | 23.35 | 18.13 | 4.95 | 2.89 | 3.18 | 5.02 | 9.38 | -0.16 | -0.08 | -0.20 | -1.13 | -0.50 |
| smooth pass 0.1 m/s | 0.98 | 0.97 | 3.57 | 5.09 | 25095 | 0.69 | 24.08 | 18.18 | 4.98 | 3.00 | 3.29 | 5.32 | 9.73 | 0.00 | -0.04 | -0.23 | -1.15 | -0.82 |
| brakes first | 1.00 | 0.99 | 3.84 | 9.29 | 49977 | 0.01 | 24.18 | 17.59 | 4.97 | 3.00 | 3.29 | 5.26 | 9.88 | 0.00 | -0.00 | -0.41 | -1.17 | -0.65 |
| hard stop at the grasp | 0.96 | 0.95 | 3.72 | 5.36 | 41871 | 0.96 | 22.23 | 16.62 | 4.87 | 2.93 | 3.20 | 5.81 | 9.53 | -0.23 | -1.50 | -0.24 | -1.15 | -1.00 |
| fast, high jerk | 0.96 | 0.95 | 3.24 | 6.74 | 18574 | 0.08 | 22.54 | 17.51 | 4.96 | 2.93 | 3.21 | 5.08 | 9.53 | -0.08 | -0.05 | -0.30 | -1.09 | -1.65 |
| deep | 0.95 | 0.94 | 4.91 | 7.28 | 20258 | 0.98 | 3.43 | 2.19 | 4.95 | 2.89 | 3.18 | 5.02 | 9.41 | -0.16 | -18.98 | -0.31 | -1.58 | -1.02 |
| hits the table | 0.00 | 0.00 | nan | nan | nan | 0.00 | -8.51 | -7.38 | 3.58 | 0.00 | 0.00 | 0.00 | 0.00 | -10.00 | 0.00 | -0.13 | -0.44 | -1.52 |
| knocks the object | 0.00 | 0.00 | nan | nan | nan | 0.52 | -38.89 | -16.30 | 4.53 | 0.00 | 0.00 | 0.00 | 0.00 | -0.16 | -37.20 | -0.17 | -4.44 | -1.46 |
| IR only (closes far away) | 0.00 | 0.00 | nan | nan | nan | 0.00 | -8.78 | -8.00 | 1.71 | 0.00 | 0.00 | 0.00 | 0.00 | -10.00 | 0.00 | -0.09 | -0.30 | -0.09 |
| empty closing (leaves early) | 0.95 | 0.94 | 3.21 | 4.37 | 26415 | 0.08 | 22.13 | 17.25 | 4.95 | 2.89 | 3.15 | 4.95 | 9.38 | -0.16 | -0.07 | -0.19 | -1.09 | -1.67 |
| high grasp (tilts) | 0.22 | 0.21 | 3.80 | 5.12 | 111721 | 0.41 | 3.76 | 4.57 | 4.65 | 0.68 | 0.74 | 1.12 | 2.15 | 0.00 | -0.53 | -0.19 | -3.75 | -1.11 |
| drops the object | 0.00 | 0.00 | nan | nan | nan | 0.09 | -1.69 | -0.66 | 4.95 | 2.89 | 0.72 | 0.97 | 0.00 | -9.80 | -0.08 | -0.17 | -0.86 | -0.31 |
| still | 0.00 | 0.00 | nan | nan | nan | 0.00 | -4.69 | -2.52 | -0.04 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -0.13 | -4.50 | -0.02 |
| extremely slow | 0.52 | 0.51 | 8.77 | 0.20 | 5865 | 0.35 | -34.55 | -16.34 | 4.31 | 1.85 | 2.03 | 2.73 | 5.12 | -2.62 | -44.67 | -0.01 | -2.63 | -0.65 |
| postpones the grasp | 0.72 | 0.71 | 4.34 | 3.10 | 43407 | 0.22 | 15.86 | 11.79 | 4.80 | 2.23 | 2.44 | 3.72 | 7.07 | -0.74 | -0.88 | -0.11 | -1.91 | -0.76 |
| approach 1.2 s, exit 1.2 s | 0.95 | 0.95 | 3.34 | 4.53 | 34221 | 0.09 | 22.65 | 17.47 | 4.96 | 2.92 | 3.20 | 5.06 | 9.45 | -0.08 | -0.07 | -0.20 | -1.14 | -1.46 |
| approach 2.4 s, exit 2.2 s | 0.93 | 0.92 | 3.47 | 3.94 | 48701 | 0.09 | 23.16 | 17.81 | 4.92 | 2.84 | 3.11 | 4.91 | 9.18 | -0.27 | -0.15 | -0.17 | -1.17 | -0.03 |
| approach 3.2 s, exit 3.0 s | 0.85 | 0.84 | 4.48 | 1.30 | 17132 | 0.13 | 20.31 | 14.58 | 4.81 | 2.64 | 2.89 | 4.48 | 8.36 | -0.62 | -0.58 | -0.06 | -1.56 | -0.04 |
| approach 4.2 s, exit 4.0 s | 0.71 | 0.71 | 5.67 | 0.54 | 5240 | 0.21 | 14.30 | 9.39 | 4.64 | 2.27 | 2.49 | 3.76 | 7.07 | -1.25 | -2.50 | -0.03 | -2.03 | -0.12 |

failed checks: none

| w_jerk | w_excess | best pace | failed (undiscounted) |
|---|---|---|---|
| 0.5 | 4.0 | baseline (straight, back) | - |
| 0.5 | 8.0 | baseline (straight, back) | - |
| 0.5 | 16.0 | baseline (straight, back) | return: deep (successful episodes) > still, return: extremely slow (successful episodes) > still |
| 1.0 | 4.0 | baseline (straight, back) | - |
| 1.0 | 8.0 | baseline (straight, back) | - |
| 1.0 | 16.0 | baseline (straight, back) | return: deep (successful episodes) > still, return: extremely slow (successful episodes) > still |
| 2.0 | 4.0 | baseline (straight, back) | - |
| 2.0 | 8.0 | baseline (straight, back) | - |
| 2.0 | 16.0 | baseline (straight, back) | return: deep (successful episodes) > still, return: extremely slow (successful episodes) > still |
| 4.0 | 4.0 | baseline (straight, back) | - |
| 4.0 | 8.0 | baseline (straight, back) | - |
| 4.0 | 16.0 | baseline (straight, back) | return: deep (successful episodes) > still, return: extremely slow (successful episodes) > still |
| 8.0 | 4.0 | approach 2.4 s, exit 2.2 s | - |
| 8.0 | 8.0 | approach 2.4 s, exit 2.2 s | - |
| 8.0 | 16.0 | baseline (straight, back) | return: deep (successful episodes) > still, return: extremely slow (successful episodes) > still |

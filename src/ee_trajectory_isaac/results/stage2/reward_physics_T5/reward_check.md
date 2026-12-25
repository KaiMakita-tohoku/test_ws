| motion | true | proxy | time | jerk2 | dimensionless | excess | return | discounted | progress | grasp | lift | exit | success | fail | excess | jerk | time | limit | pred |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline (straight, back) | 0.94 | 0.94 | 4.22 | 6.74 | 4700 | 0.18 | 18.95 | 13.57 | 4.88 | 2.82 | 3.10 | 4.41 | 9.41 | -0.20 | -2.32 | -1.23 | -1.37 | -0.13 | -0.43 |
| smooth pass 0.1 m/s | 0.98 | 0.98 | 4.33 | 7.47 | 6653 | 0.56 | 21.20 | 14.64 | 4.89 | 2.95 | 3.21 | 4.68 | 9.84 | -0.12 | -0.91 | -1.40 | -1.30 | -0.09 | -0.56 |
| brakes first | 1.00 | 1.00 | 4.19 | 11.00 | 10093 | 0.07 | 21.82 | 15.10 | 4.93 | 3.00 | 3.29 | 4.69 | 10.00 | 0.00 | -0.08 | -2.06 | -1.26 | -0.01 | -0.67 |
| hard stop at the grasp | 0.99 | 0.99 | 4.36 | 8.42 | 7394 | 0.98 | 19.61 | 13.44 | 4.79 | 2.96 | 3.24 | 5.13 | 9.88 | -0.04 | -2.55 | -1.60 | -1.33 | -0.06 | -0.82 |
| fast, high jerk | 0.95 | 0.95 | 4.19 | 6.60 | 4541 | 0.18 | 17.24 | 12.26 | 4.88 | 2.84 | 3.11 | 4.43 | 9.45 | -0.20 | -2.38 | -1.21 | -1.35 | -0.11 | -2.22 |
| deep | 0.94 | 0.94 | 5.57 | 9.08 | 19156 | 0.97 | 1.78 | 0.61 | 4.88 | 2.82 | 3.09 | 4.42 | 9.41 | -0.20 | -18.40 | -1.58 | -1.76 | -0.13 | -0.79 |
| hits the table | 0.00 | 0.00 | nan | nan | nan | 0.04 | -10.37 | -8.88 | 3.31 | 0.00 | 0.00 | 0.00 | 0.00 | -10.00 | -0.36 | -0.60 | -0.59 | -0.13 | -2.01 |
| knocks the object | 0.02 | 0.02 | 4.38 | 7.34 | 4857 | 0.60 | -52.68 | -22.98 | 4.46 | 0.07 | 0.06 | 0.08 | 0.16 | -0.31 | -50.97 | -0.80 | -4.33 | -0.13 | -0.97 |
| IR only (closes far away) | 0.00 | 0.00 | nan | nan | nan | 0.03 | -10.52 | -9.57 | 0.57 | 0.01 | 0.01 | 0.01 | 0.00 | -10.00 | -0.13 | -0.47 | -0.32 | -0.13 | -0.08 |
| empty closing (at the object) | 0.46 | 0.51 | 3.88 | 6.91 | 3539 | 0.14 | 8.38 | 5.86 | 4.70 | 2.16 | 1.88 | 2.50 | 5.08 | -4.92 | -0.56 | -1.00 | -1.03 | -0.13 | -0.30 |
| high grasp (tilts) | 0.21 | 0.22 | 4.49 | 6.44 | 5251 | 0.52 | 0.04 | 1.50 | 4.59 | 0.66 | 0.72 | 1.01 | 2.19 | -0.04 | -3.58 | -0.85 | -3.79 | -0.13 | -0.72 |
| drops the object | 0.00 | 0.00 | nan | nan | nan | 0.18 | -4.98 | -3.06 | 4.88 | 2.82 | 0.87 | 0.74 | 0.00 | -9.61 | -2.32 | -0.89 | -1.11 | -0.13 | -0.23 |
| still | 0.00 | 0.00 | nan | nan | nan | 0.00 | -7.30 | -4.42 | -0.35 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -1.33 | -0.97 | -4.50 | -0.01 | -0.14 |
| extremely slow | 0.73 | 0.73 | 10.04 | 0.68 | 14463 | 0.45 | -28.62 | -22.69 | 4.41 | 2.20 | 2.41 | 3.39 | 7.34 | -1.41 | -42.23 | -0.15 | -2.92 | -1.35 | -0.31 |
| postpones the grasp | 0.79 | 0.80 | 4.99 | 5.88 | 9887 | 0.35 | 10.55 | 7.89 | 4.84 | 2.39 | 2.62 | 3.72 | 7.97 | -0.27 | -7.01 | -0.95 | -1.99 | -0.12 | -0.63 |
| ignores the demanded exit | 0.14 | 0.13 | 4.96 | 5.50 | 3231 | 0.18 | 5.81 | 5.54 | 4.88 | 2.82 | 3.10 | 2.58 | 1.29 | -0.20 | -2.48 | -1.29 | -3.98 | -0.13 | -0.78 |
| approach 1.2 s, exit 1.2 s | 0.95 | 0.95 | 4.21 | 6.56 | 4567 | 0.16 | 17.64 | 12.78 | 4.89 | 2.85 | 3.12 | 4.46 | 9.49 | -0.16 | -2.85 | -1.21 | -1.36 | -0.13 | -1.45 |
| approach 2.4 s, exit 2.2 s | 0.93 | 0.93 | 4.41 | 4.62 | 4262 | 0.19 | 18.72 | 13.32 | 4.87 | 2.81 | 3.08 | 4.37 | 9.34 | -0.23 | -3.01 | -0.90 | -1.44 | -0.13 | -0.05 |
| approach 3.2 s, exit 3.0 s | 0.89 | 0.89 | 5.39 | 2.28 | 5475 | 0.25 | 15.44 | 10.23 | 4.84 | 2.66 | 2.91 | 4.13 | 8.87 | -0.31 | -5.15 | -0.50 | -1.82 | -0.16 | -0.04 |
| approach 4.2 s, exit 4.0 s | 0.86 | 0.86 | 6.86 | 1.35 | 8797 | 0.32 | 7.74 | 3.04 | 4.76 | 2.59 | 2.84 | 4.02 | 8.63 | -0.55 | -11.71 | -0.30 | -2.18 | -0.29 | -0.07 |

failed checks: return: extremely slow (successful episodes) > still, discounted: extremely slow (successful episodes) > still

| w_jerk | w_excess | best pace | failed (undiscounted) |
|---|---|---|---|
| 0.5 | 4.0 | baseline (straight, back) | - |
| 0.5 | 8.0 | baseline (straight, back) | return: extremely slow (successful episodes) > still |
| 0.5 | 16.0 | baseline (straight, back) | return: deep (successful episodes) > still, return: extremely slow (successful episodes) > still |
| 1.0 | 4.0 | baseline (straight, back) | - |
| 1.0 | 8.0 | baseline (straight, back) | return: extremely slow (successful episodes) > still |
| 1.0 | 16.0 | baseline (straight, back) | return: deep (successful episodes) > still, return: extremely slow (successful episodes) > still |
| 2.0 | 4.0 | baseline (straight, back) | - |
| 2.0 | 8.0 | baseline (straight, back) | return: extremely slow (successful episodes) > still |
| 2.0 | 16.0 | baseline (straight, back) | return: deep (successful episodes) > still, return: extremely slow (successful episodes) > still |
| 4.0 | 4.0 | approach 2.4 s, exit 2.2 s | - |
| 4.0 | 8.0 | baseline (straight, back) | return: extremely slow (successful episodes) > still |
| 4.0 | 16.0 | baseline (straight, back) | return: deep (successful episodes) > still, return: extremely slow (successful episodes) > still |
| 8.0 | 4.0 | approach 2.4 s, exit 2.2 s | - |
| 8.0 | 8.0 | approach 2.4 s, exit 2.2 s | return: extremely slow (successful episodes) > still |
| 8.0 | 16.0 | baseline (straight, back) | return: deep (successful episodes) > still, return: extremely slow (successful episodes) > still |

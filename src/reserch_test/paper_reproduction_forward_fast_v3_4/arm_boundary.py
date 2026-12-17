"""Braking-tail length that does not flip on FP64 rounding at integer ratios.

ratio=2*max|rate|/(accel*h). Under maximum acceleration from rest the rate is
k*accel*h, so ratio=2k is an exact integer in real arithmetic. ceil() then decided
between k and k+1 from the last-bit rounding, which differs between EAGER and
torch.compile. Fixture COMPILE_64lanes_rollout0, step 6, lane 43:
27.000000000000025 (EAGER) gave 28 and 26.999999999999986 (COMPILE) gave 27.

Values within BRAKE_RATIO_TOLERANCE above an integer are treated as that integer,
which moves the discontinuity from n to n+tolerance, away from the integers where
ratios accumulate. The tail decelerates by v/(L*h) and L>=ratio-tolerance>=1-tolerance,
so the deceleration is at most accel/2*(1+tolerance) < accel. The physical limit is not
relaxed, and the tail certificate still checks every tick.
"""
BRAKE_RATIO_TOLERANCE=1e-8


def braking_tick_count(rates, h, accel, stop_ticks):
    ratio=2*rates.abs().amax(-1)/(accel*h)
    length=(ratio-BRAKE_RATIO_TOLERANCE).ceil().clamp(1,stop_ticks)
    return ratio,length

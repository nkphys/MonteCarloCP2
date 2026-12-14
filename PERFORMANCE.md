# Performance checks

Measured locally on 2026-12-13 with g++ 13.3.0, C++11, -O3 and OpenMP. The original executable was compiled from the working-tree sources saved before these edits, including the user's existing snapshot-numbering fix.

## Short end-to-end comparison

Both programs used the same generated nearest-neighbour Hamiltonians, four replicas at T = 0.5, 0.8, 1.2, 1.8, 100 sweeps per replica, swap gap 10, WindowSize=0.2 and no snapshots. Full pair correlations were enabled in the updated code to retain the original output workload. Times include startup, sweeps, measurements and writing the full correlation file; each is the median of three runs.

The original loop actually measures two configurations when three are requested; the updated loop correctly measures three. O3 proposals and random streams differ, so these are runtime comparisons, not trajectory comparisons or measurements of statistically independent samples per second. Host load and filesystem costs affect these small timings.

| Lattice | Representation | Threads | Original (s) | Updated (s) | Speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| 16 × 16 | O3 | 1 | 0.656 | 0.144 | 4.56× |
| 16 × 16 | O3 | 4 | 0.557 | 0.110 | 5.05× |
| 16 × 16 | CP2 | 1 | 1.367 | 0.137 | 10.01× |
| 16 × 16 | CP2 | 4 | 0.861 | 0.126 | 6.84× |
| 8 × 8 × 8 | O3 | 1 | 2.166 | 0.511 | 4.24× |
| 8 × 8 × 8 | O3 | 4 | 1.640 | 0.465 | 3.53× |
| 8 × 8 × 8 | CP2 | 1 | 4.654 | 0.537 | 8.67× |
| 8 × 8 × 8 | CP2 | 4 | 3.738 | 0.517 | 7.23× |

## Larger 3D memory check

A periodic 32 × 32 × 32 O3 lattice, four replicas, four threads, 20 sweeps per replica and three measurements completed in 1.05 s with peak RSS 78,800 KiB (about 77 MiB), measured with /usr/bin/time. Correlation_Mode=none, snapshots disabled, and independent total-energy checks ran after every sweep. This was a capacity/correctness smoke test, not an equilibrated physics calculation.

For comparison, the original six dense correlation matrices alone require 48 GiB at this size. The new default has no dense pair matrices. Explicit Correlation_Mode=full still requires O(N^2) storage (four double arrays, about 32 GiB at this size), so use none or selected pairs for large systems.

## Numerical checks

- All eight automated test groups passed, including 12 combinations of dimension, representation and parallel mode in the reference-energy test.
- AddressSanitizer and UndefinedBehaviorSanitizer passed the same suite.
- The active program builds without warnings under -Wall -Wextra -Wpedantic.
- Independent O3 spins at h=1.3, T=0.7: measured <Sz> = 0.511569; exact classical value = 0.511502.
- Independent CP2 states in the same field: measured <Sz> = 0.293505; exact value for the sampled product-state measure = 0.293077.
- Independent O3 dimers at J=1, T=0.7: measured E/N = -0.212291; exact classical value = -0.210932.

The tests use fixed seeds and stated tolerances. They do not establish equilibration for a frustrated, critical or low-temperature production model. Replica ladders, proposal sizes, warm-up and sampling intervals should be assessed for the actual Hamiltonian.

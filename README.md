# LABS Bernasconi (`p19` / `labs-bernasconi`)

Low Autocorrelation Binary Sequences (LABS) upper-bound submission for target lengths `N ∈ {451, 455, 493, 527}`.

## Verified Results

Verified with `python3 -I task_pkg/tasks/labs-bernasconi/tests/check.py submission` (`submission/sequences.json`: `2,053` bytes < `8,192` bytes, `valid: true`):

- **Best Length**: `493` (`E = 18890`, `F = 6.4333`)
- **Overall Score**: `18.110905` (`68423/3778`)
- **Milestone**: `L0`

| Length `N` | Energy `E` | Merit Factor `F` | Exact `F` | Score | Milestone | Source |
|---:|---:|---:|:---|---:|:---:|:---|
| 451 | 16133 | 6.3039 | `203401/32266` | 17.679600 | L0 | `tabu-451 (short_N451_E16133.json)` |
| 455 | 16439 | 6.2968 | `207025/32878` | 17.655879 | L0 | `Leg(p=431, z=1, s=102, wrap)` |
| 493 | 18890 | 6.4333 | `243049/37780` | 18.110905 | L0 | `Leg(p=467, z=1, s=334, wrap)` |
| 527 | 21919 | 6.3353 | `277729/43838` | 17.784494 | L0 | `Leg(p=491, z=1, s=350, wrap)` |

## Tools Used

- **Agentic development & audit**: Google Antigravity (`agy`) CLI with Gemini models for solver iteration, packaging, and audit workflows.
- **C-accelerated search & verification kernels**: GCC-compiled (`gcc -O3 -march=native`) shared libraries ([labs_tabu.c](labs_tabu.c), [seed_exp_tabu.c](seed_exp_tabu.c), [ils_tabu.c](ils_tabu.c), [push20_p19.c](push20_p19.c)) featuring 64-bit bit-packed `__builtin_popcountll` exact energy evaluation, `O(n)` incremental tabu search, and `int16_t` dot-product 2-opt descent.
- **Algebraic sequence sweepers & orchestration**: Python 3 / NumPy ([algebraic_p19.py](algebraic_p19.py), [ils_legendre_p19.py](ils_legendre_p19.py), [push20_p19.py](push20_p19.py)) over cyclic Legendre sequences and Jacobi / modified-Jacobi sequences.
- **Validation & repository tooling**: Official exact integer/rational checker `task_pkg/tasks/labs-bernasconi/tests/check.py` and GitHub CLI (`gh`).

Contributor: Demetrio Belenky | Independent researcher | radiatus-generis | solver

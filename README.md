# XPv4 D=128 on the XENO-SHARPE (constrained Sharpe) lifting

**Global Sharpe-ratio maximization over 2^20 portfolios at D = 128**, with the
XPv4 dual AABB/ball page hierarchy, Dinkelbach iteration and a brute-force
FP32 oracle.

127-d portfolio weights `w_t` are lifted to 128 dims:

```
K_t       = [ w_t , -sigma_t ]
Q(lambda) = [ mu  , lambda  ]
<Q(lambda),K_t> = <mu,w_t> - lambda*sigma_t
<Q(lambda),K_t> > r_f  <=>  Sharpe(w_t) > lambda
Sharpe(w) = (<mu,w> - r_f) / sigma
```

Dinkelbach iterates `lambda <- Sharpe(argmax_t <Q(lambda),K_t>)` until it stops
moving, converging to the global best ratio. Each argmax is an XPv4 query over
pages of 256 and chunks of 16; each block stores the float box `[L,U]`, the
centroid `mu` and the exact radius `R = max_t ||K_t-mu||`, pruning with

```
UB(B) = min( sum_d max(Q_d L_B[d], Q_d U_B[d]),  <Q,mu_B> + |Q| R_B )
```

both provably `>= max_t <Q,K_t>`.

## Measured on this machine (i7-7660U, 2 cores, WSL Ubuntu, gcc 13.3)

```
Build+index: 5084.5 ms (D=128=127+norm, N=1048576, sigma=0.100, r_f=0.50)
Brute force Sharpe: 110.6 ms  max_ratio=11.368147 arg=123456 (needle=123456)
XPv4 Dinkelbach: 7.7 ms | 3 iters lambda=11.368147 arg=123456 | hits=1/1 | dlambda=0.00e+00
Softmax at lambda: cos=1.000000 dlogZ=0.000000
Bound check (UB >= true max): 0 violations over 69632 blocks
exit 0
```

- **Global optimum exact**: 3 Dinkelbach iterations reach the same best ratio
  and token as the exhaustive oracle.
- **Partition function at the final lambda**: XPv4 softmax matches brute force
  (`cos = 1.0`, `dlogZ = 0`).
- **Bound safety**: 0 violations over 4,096 pages + 65,536 chunks.

## Honest limits

- The bounds are evaluated in exact FP32 real arithmetic. This is the XPv4
  *algebra* (dual bound + hierarchy), not the int8 quantized production kernel.
- `DP`/`DC` are heuristic pruning margins, not a fidelity guarantee. The needle
  is `mu` here (ratio 11.37), so agreement is easy; perturb it to stress the
  Dinkelbach + pruning path.
- Risk is modelled as `sigma_t = ||w_t||` (a norm), not a full covariance
  `w^T Sigma w`; that keeps the oracle cheap but is a simplification.
- One synthetic dataset (page-clustered Gaussian weights). It is not a claim
  about a real market or optimizer.
- Dinkelbach convergence is empirical (3 iterations); there is no worst-case
  bound in this program.

## Build and run

Linux or WSL (POSIX):

```bash
gcc -O3 -march=native xp_sharpe_d128.c -o xp_sharpe_d128 -lm
./xp_sharpe_d128                 # DP=1 DC=0.5 SIGMA=0.1 RF=0.5
SIGMA=0.3 DP=0.5 DC=0.25 ./xp_sharpe_d128
```

or `./run.sh` / `make run`.

## License

MIT.

#!/usr/bin/env bash
set -e
gcc -O3 -march=native -Wall -Wextra xp_sharpe_d128.c -o /tmp/xp_sharpe_d128 -lm
exec /tmp/xp_sharpe_d128

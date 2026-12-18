# Komlos Discrepancy Constant C_24 Upper Bound (v2, Sextic Log-Concave Fiber)

## Certified Result

Unconditional all-dimension upper bound for every $d \ge 1$, every $n \ge 1$, and every $v_1, \dots, v_n \in \mathbb{R}^d$ with $\|v_j\|_2 \le 1$:

- **Sharp record**:
  $$C_{24} \le C_* = \frac{34191615925743}{5000000000000} = 6.8383231851486$$
- **Clean 11-decimal record**:
  $$C_{24} \le C_{\text{clean}} = \frac{136766463703}{20000000000} = 6.83832318515$$

### Improvements

- Strictly beats the live record in `constants/24a.md` (`341916161/50000000 = 6.83832322`, `[TirC24a2026]`) by `-3.48514e-8`.
- Strictly beats PR #1061 (`6.8383231852`) by `-5.14e-11`, and strictly breaks through the entire 2-parameter quartic variational barrier (`6.83832318514879...`), confirmed by negative control `NC3`.
- Matches the exact infinite-dimensional all-log-concave fiber variational limit on `(-3, 3)` (`C*_all_lc = 6.83832318514842...`) to 14 significant digits (within `+1.8e-13`).

## Method

1. **Sextic even log-concave fiber potential on `(-3, 3)`**:
   $$V(s) = c_1 s^2 + c_2 s^4 + c_3 s^6, \qquad c_1 = \frac{307225}{10^7}, \quad c_2 = \frac{7326}{10^9}, \quad c_3 = -\frac{113}{10^{10}},$$
   with $w_V(s) = Z_V^{-1} e^{-V(s)}$ on `(-3, 3)`. The verifier certifies $V''(s) \ge 0.06141754 > 0$ on `[-3, 3]` (strict convexity) and $V(3) \le 0.277088 < \pi/2$ (uniform log-ratio cap $|\kappa| < \pi/2$).
2. **Zero-Defect All-Dimension Weighted Cosine-Gaussian Dominance (`E == 0`)**:
   By strict convexity and evenness of $V$, for all $s_1, s_2 \in (-3, 3)$ with $|s_1 - s_2| = t = \frac{2C}{\pi} r > 0$,
   $$\gamma = \frac{|\kappa|}{r} < \beta_V(r) := \frac{2C}{\pi} \frac{V(3) - V(3 - t)}{t},$$
   which is strictly decreasing in $r$ with $\beta_V(0) = \frac{2C}{\pi} V'(3) \le 0.80585889 < \pi/3$. Across 12 rational cells covering `[0, 3*pi/C]`, the zero-float verifier certifies `POS_LB / NEG_UB >= 1.3562 > 1` everywhere.
3. **Exact 1D Reduction via Order-4 Taylor-Moment Expansion + 6th-Order Midpoint Jet Quadrature**:
   Writing $V(s) = c_1 s^2 + \Delta(s)$ with $\Delta(s) = c_2 s^4 + c_3 s^6$, the verifier certifies $|\Delta'(s)| \le 108 c_2$ on `[-3, 3]`, giving $|\delta(s_1, s_2)| \le \delta_{\max} := \frac{C}{\pi}(108 c_2)$. Expanding $\Phi(u_0 + \delta)$ to order 4 integrates $s_2$ analytically via the exact Gaussian moment recurrence
   $$I_m(a, b) = a^{m-1}\phi(a) - b^{m-1}\phi(b) + (m - 1) I_{m-2}(a, b),$$
   with elementary order-5 remainder $|\Phi^{(5)}(\xi)| \le 5$ (from $e^{\xi^2/2} \ge 1 + \frac{\xi^2}{2} + \frac{\xi^4}{8}$ and $\sqrt{2\pi} > 12/5$), bounding total truncation error by $\delta_{\max}^5 / 4 \le 3.8 \times 10^{-15}$. The outer 1D integrals on `[0, 3]` are certified via 6th-order Taylor-corrected midpoint quadrature using exact 7-tuple Taylor-coefficient jets in pure-integer interval arithmetic at scale `S = 10^36`.

## Verification

```bash
python3 -W error verify_c24a_v2.py
```

- Pure Python 3 standard library (`sys` only), 0 floats, 0 raw `/` divisions, 0 AST violations, 0 warnings.
- Runtime: ~9.9 s.
- 2/2 historical calibrations (`AS2026`, `TirC24a2026`) and 7/7 planted-error negative controls (`NC1`-`NC7`) verified.

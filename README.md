# 2FAST

**Two-Field Action Semianalytic Tool**

2FAST estimates the thermal bounce action for two canonical scalar fields with

\[
V(h,s)=-\frac{a_h}{2}h^2-\frac{a_s}{2}s^2
+\frac{\lambda_h}{4}h^4+\frac{\lambda_s}{4}s^4
+\frac{\lambda_{hs}}4 h^2s^2.
\]

Use Python 3.11 or newer with NumPy. Download `2FAST.py` and run it directly.

## Examples

The `free` mode accepts the five potential coefficients. This example selects the independent-center branch.

```bash
python3 2FAST.py free --a-h 1.6 --a-s 1 \
  --lambda-h 1 --lambda-s 1 --lambda-hs 4 --json
```

The `ssm` mode constructs the leading thermal-mass potential of the Z2-symmetric real-singlet extension of the Standard Model. Use GeV for masses and temperature.

```bash
python3 2FAST.py ssm --m-s 100 --lambda-s 0.1 \
  --lambda-hs 0.46 --temperature 80
```

Both modes support `--json`. The Python functions `estimate_quartic_action` and `estimate_ssm_action` return an `ActionEstimate`. Check `valid` before using `action`. A failed check returns no action and lists the failed conditions. For four-dimensional thermal input, `action` is \(S_3\) and `s3_over_t` is available if a temperature is provided. For dimensionally reduced input, omit the temperature and read `action` as the dimensionless exponent.

## Branch selection

At large radius the fields approach the false vacuum on the singlet axis. With positive coefficients, metastability and vacuum ordering require \(\eta>0\) and \(0<\epsilon<1\), where

\[
\gamma=\sqrt{\lambda_h/\lambda_s},\qquad
\eta=\frac{\lambda_{hs}}{2\sqrt{\lambda_h\lambda_s}}-1,\qquad
d=\frac{a_h}{\gamma a_s}-1,\qquad
\epsilon=d/\eta.
\]

The rows below describe disjoint empirical regions. Each row uses all the conditions in its cell. In the table, \(G\) means \(0.35<\gamma<2\), and \(E\) means \(\eta>0.7\), \(\gamma>1.5\) and \(\epsilon>0.8\) simultaneously.

| Nominal branch | Conditions |
|---|---|
| `conic` | \(\eta\ge1,\ \epsilon<0.4,\ d<1\) |
| `conic` | \(G,\ 0.4\le\eta<1,\ \epsilon<0.4\) |
| `moment` | \(G,\ \eta<0.8\), outside \(E\), and either \(\eta<0.4\) or \(\epsilon\ge0.4\) |
| `center` | \(G,\ 0.8\le\eta<4,\ 0.4\le\epsilon\le0.99995\) |
| `center` | \(G,\ E,\ \eta<0.8,\ \epsilon\le0.99995\) |
| `center` | \(0.18<\gamma\le0.35,\ 0.04<\eta<0.78,\ 0.035<\epsilon<0.95\) |

The conic formula uses a local wall balance. The moment formula determines the central excursion from integrated radial moments. The independent-center formula sets the initial wall position and bend from the thin-wall and small-amplitude limits. The logarithmic slope of the wall speed at the midpoint sets the asymmetry, which vanishes as the false vacuum loses stability. The estimator then determines both central values independently and compares two wall deformations after eliminating the radial scale. The shape parameters are explicit, so no grid search is needed. The remaining calculation uses radial quadrature and polynomial roots. No branch repeats a bounce solve or deforms the path to convergence.

For a direct `center` estimate, `diagnostics` includes `alpha`, `bend` and `beta`. With \(x=r\sqrt{a_s}/\ell_0\) and \(\ell_0\) given by `L_dimensionless`, the initial profile uses \(z=\alpha-\log\cosh x\) and \(\tan\theta=\exp(z+\beta\log\cosh z)\). The bend describes the initial path in field space. The central amplitudes and wall deformations are applied separately.

Within \(G\), the action changes smoothly from conic to moment or center over \(0.39<\epsilon<0.4\) for \(0.4\le\eta\le2.5\). For \(1.5<\gamma<2\) and \(0.7<\eta<0.8\), the moment-to-center interval is \(0.79<\epsilon\le0.8\). In these strips `branch` denotes the nominal region and `diagnostics.transition_weight` gives the contribution of the next formula. The moment branch also matches the soft-mode expansion over \(0.01<\xi<0.02\), with \(\xi=\gamma(1+\eta)^2(1-\epsilon)/(2+\eta)\). Below this interval the expansion supplies the full action. The two interpolation weights use the cubic smoothstep.

## Validation and scope

On 5,000 previously sampled quartic potentials, the mean absolute relative error against coupled radial solutions is 0.40% and 4,999 actions agree within 5%. On 3,072 points covering all three branches and their matching, the mean is 0.96% and the maximum is 4.40%. A separate test of the independent-center formula on 2,304 new potentials, including 768 targeted checks, gives a mean of 1.26% and a maximum of 3.19%. The samples cover different parameter ranges.

These errors describe integrated actions. They provide no pointwise bound on the action or reconstructed field values. Trial centers can saturate an axis. A temperature search should bracket roots only within connected parts of the domain and check the final residual. The program omits the one-loop prefactor.

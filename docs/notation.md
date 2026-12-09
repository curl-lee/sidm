# Notation and normalization

Use number phase-space density. Use one internally consistent system for all dimensional inputs. $L$, $V$ and $M_{\rm unit}$ denote length, velocity and mass units in the table.

| Symbol | Definition | Unit or domain |
|---|---|---|
| $M,m_\chi$ | Central and particle mass | $M_{\rm unit}$ |
| $n_\infty,\rho_\infty=m_\chi n_\infty$ | Number and mass density in the far-field bath | $L^{-3},M_{\rm unit} L^{-3}$ |
| $s,\sigma_\chi,\sigma_\chi/m_\chi$ | One-dimensional Maxwell dispersion, total elastic cross section, cross section per mass | $V,L^2,L^2/M_{\rm unit}$ |
| $\Psi=-\Phi,\varepsilon=v^2/2-\Psi,E=-\varepsilon$ | Relative potential, signed specific mechanical energy, positive specific binding on bound orbits | $V^2$, $\Phi(\infty)=0$ |
| $U$ | Positive specific mechanical energy of a free particle | $V^2$ |
| $j$ | Magnitude of specific angular momentum | $LV$ |
| $f_b,f_u$ | Bound and free number per position and velocity volume | $L^{-3}V^{-3}$ |
| $Q_0$ | Constant seed gain for the filled bath inside the local escape sphere | $L^{-3}V^{-3}/t$ |
| $T_r,p_X(r)$ | Full radial period; residence probability per radial length | $t,L^{-1}$ |
| $g=8\pi^2jT_r$ | Density of states per $\mathrm dE\,\mathrm dj$ | $L^2$ |
| $\mathcal N=g\bar f_b$ | Orbit number per $\mathrm dE\,\mathrm dj$ | number / $(LV^3)$ |
| $W,F_{\rm src}=\int p_X W\,\mathrm dr$ | Spatial collision window and orbital duty fraction | dimensionless |
| $r_h=GM/s^2,\lambda_\infty=(n_\infty\sigma_\chi)^{-1},\tau_s=\lambda_\infty/s$ | Influence radius, mean free path, collision time | $L,L,t$ |
| $R,x,\ell,T$ | $r/r_h,E/s^2,j/(r_hs),t/\tau_s$ | dimensionless |
| $\kappa,\eta_g$ | $r_h/\lambda_\infty,\rho_\infty r_h^3/M$ | dimensionless |
| $H_i,h_i,N_i$ | Thermal cell measure, occupation relative to it, $N_i=h_iH_i$ | cell number in $n_\infty r_h^3$ units |
| $N_*,\mathcal B$ | Total scaled bound number, positive binding sum $\sum_i N_i\langle x\rangle_i$ | physical mass $N_*\rho_\infty r_h^3$, binding energy scale $\rho_\infty r_h^3s^2$ |
| $u$ | Fractional position in allowed $\ell^2$ interval at fixed $x$ | $[0,1]$ |

The early occupation module takes signed mechanical energy (named `eps` or `E` in that archival API). The synthesis API and the evolution grid use positive binding. Phase I shell calculations can set $GM=Q_0=L_0=1$ and measure age in dynamical periods. A physical age in years, a multiple of the outer Kepler period and $T=t/\tau_s$ require different conversions. Phase II sometimes uses $y=\Psi/s^2$ or $v_{\rm esc}=1$ for local integrals. The late-time NPZ field `nu` is the local free density in units of $n_\infty$; `incidence` is a per-target collision frequency. [Data dictionary](../data/README.md)

The Phase 1 angular threshold is $B=(V_c^2+q^2-v_{\rm esc}^2)/(2qV_c)$. For a bound particle with specific binding $E$ and an unbound partner with mechanical energy $U$, the left panel of Phase 2 figure 2 plots $-B=(E-U)/(2qV_c)$. Positive abscissae select the self-capture branch. The same signed coordinate is $m/(qV_c)$ in the historical collision report. [Branch probabilities](../figures/phase2/01_bu_branches.pdf)

$\nu_a$ is a per-target participation frequency. $\mathcal R_a$ counts events per volume and time before the window is applied. The local number source is $W\sum_a \Delta N_{b,a}\mathcal R_a$. For two bound incoming particles each event contributes two participations. $G_1,G_2$ count bound outgoing particles per target or pair, respectively. Integrating the gains alone therefore gives their rate-weighted multiplicity.

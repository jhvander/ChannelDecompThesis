"""
Dynamic SABR model with time-dependent parameters (Appendix C).

    dF̂ = α(t) · σ̂ · F̂^β · dW₁
    dσ̂ = ν(t) · σ̂       · dW₂
    dW₁ · dW₂ = ρ(t) · dt

Parameters (α, ρ, ν) are piece-wise constant.  The effective medium theory
of Appendix C reduces the dynamic model to a *static* SABR with effective
parameters (ᾱ, ρ̄, ν̄) and an adjusted expiry T_eff.

Key equations
-------------
Time change            : Eq. C.5      τ = ∫₀ᵗ α²(s) ds
Transformed params     : Eq. C.8      ξ = ρν/α ,  η = ν/α
Effective ξ̄            : Eq. C.37     weighted average with (τ_N − τ)
Effective η̄²           : Eq. C.47     double integral via A(τ) = ∫₀^τ η dτ'
Effective time          : Eq. C.56a    correction for non-constant η
Mapping to physical     : α_eff, ρ_eff, ν_eff  from  ξ̄, η̄

η̄² via double integral  (Eq. C.47)
-------------------------------------
η̄² = (3 / τ_N³) · ∫₀^{τ_N} A(τ)² dτ   where  A(τ) = ∫₀^τ η(τ') dτ'

A(τ) is piece-wise linear; on each interval [τ_k, τ_{k+1}] with
A(τ_k) = A_k and slope η_k the inner integral evaluates analytically:
∫_{τ_k}^{τ_{k+1}} A(τ)² dτ = A_k²·Δ_k + A_k·η_k·Δ_k² + η_k²·Δ_k³/3
which gives an exact result for piece-wise-constant η.

Decompositions (thesis notation: γ→α slice level, η_thesis=ξ_code, ν̄_thesis=η_code)
-----------------------------------------------------------------------------------
* Proposition 1 — three-channel decomposition of Δξ̄ (effective skew).
  See decompose_xi_bar_analytical and reweighting_sensitivities.
* Proposition 2 — three-channel decomposition of Δη̄ (effective relative
  vol-of-vol).  See decompose_eta_bar_analytical and the closed-form
  weights / sensitivities phi_weights_eta and reweighting_sensitivities_eta.
* Corollary 1 — slice-level attribution of Δα_eff.  Single γ-driven channel.
  See decompose_alpha_eff_analytical.
* Combined Δσ_N decomposition at any strike — chain-rule composition of
  the three results above through the pricing chain.
  See decompose_sigma_N_analytical.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import List, Optional, Tuple

from .static import StaticSABR
from .core import normal_call, normal_put
from .config import DEFAULT_BETA


@dataclass(frozen=True)
class SABRSlice:
    """Parameters for one time interval in the piece-wise-constant schedule."""

    t_end: float    # end time of this interval
    gamma: float    # local vol level (γ in Hagan's notation)
    rho: float      # correlation
    nu: float       # vol-of-vol


class DynamicSABR:
    """
    Dynamic SABR model with piece-wise-constant parameters.

    Parameters
    ----------
    term_structure : list of (t_end, gamma, rho, nu) tuples
        Each tuple defines parameters constant on (t_{i−1}, t_i].
        Must be sorted by t_end.  Expiry T is the last t_end.
    beta : float
        CEV exponent (constant across all intervals).
    """

    def __init__(
        self,
        term_structure: List[Tuple[float, float, float, float]],
        beta: float = DEFAULT_BETA,
    ):
        if not term_structure:
            raise ValueError("term_structure cannot be empty")

        self.beta = beta
        self.slices: List[SABRSlice] = [
            SABRSlice(t, g, r, v) for t, g, r, v in term_structure
        ]
        self.slices.sort(key=lambda s: s.t_end)
        self.T = self.slices[-1].t_end

        self._build_grids()

    # ------------------------------------------------------------------
    # Internal grid construction
    # ------------------------------------------------------------------

    def _build_grids(self) -> None:
        """
        Compute the time-changed grid and transformed coefficients.

        τ_i = ∫₀^{t_i} γ²(s) ds          (Eq. C.5)
        ξ(τ) = ρ(t)·ν(t) / γ(t)          (Eq. C.8)
        η(τ) = ν(t) / γ(t)               (Eq. C.8)
        """
        tau = [0.0]
        t_prev = 0.0
        for s in self.slices:
            dt = s.t_end - t_prev
            tau.append(tau[-1] + s.gamma ** 2 * dt)
            t_prev = s.t_end

        self._tau = np.array(tau)
        self._xi = np.array([
            s.rho * s.nu / s.gamma if s.gamma > 0 else 0.0
            for s in self.slices
        ])
        self._eta = np.array([
            s.nu / s.gamma if s.gamma > 0 else 0.0
            for s in self.slices
        ])

    # ------------------------------------------------------------------
    # Effective parameters  (Appendix C, Section C.2)
    # ------------------------------------------------------------------

    def effective_params(self) -> dict:
        """
        Compute effective parameters via effective medium theory.

        Returns
        -------
        dict with keys:
            alpha_eff, rho_eff, nu_eff — effective static SABR params
            T_eff   — adjusted expiry incorporating time-dependence correction
            xi_bar  — effective ξ  (Eq. C.37)
            eta_bar — effective η
        """
        tau = self._tau
        N = len(self.slices)
        tau_N = tau[-1]
        tau_0 = tau[0]           # = 0 by construction
        total_tau = tau_N - tau_0

        # Degenerate case: all alphas essentially zero
        if total_tau < 1e-16:
            s = self.slices[0]
            return dict(
                alpha_eff=s.gamma,
                rho_eff=s.rho,
                nu_eff=s.nu,
                T_eff=self.T,
                xi_bar=s.rho * s.nu / s.gamma if s.gamma > 0 else 0.0,
                eta_bar=s.nu / s.gamma if s.gamma > 0 else 0.0,
            )

        # Helper: ∫_{τ_i}^{τ_{i+1}} (τ_N − s)^n ds
        def _weight(i: int, n: int) -> float:
            a, b = tau[i], tau[i + 1]
            return ((tau_N - a) ** (n + 1) - (tau_N - b) ** (n + 1)) / (n + 1)

        # ---- ξ̄  (Eq. C.37) ----
        xi_bar_num = sum(self._xi[i] * _weight(i, 1) for i in range(N))
        xi_bar = xi_bar_num / (0.5 * total_tau ** 2)

        # ---- η̄²  (Eq. C.47): η̄² = (3/τ_N³) · ∫₀^{τ_N} A(τ)² dτ ----
        # A(τ) = ∫₀^τ η(τ') dτ'  is piece-wise linear; integral exact analytically
        A_cumul = [0.0]
        for i in range(N):
            A_cumul.append(A_cumul[-1] + self._eta[i] * (tau[i + 1] - tau[i]))

        int_A_sq = 0.0
        for k in range(N):
            A_k   = A_cumul[k]
            eta_k = self._eta[k]
            Dk    = tau[k + 1] - tau[k]
            int_A_sq += A_k ** 2 * Dk + A_k * eta_k * Dk ** 2 + eta_k ** 2 * Dk ** 3 / 3.0

        eta_bar_sq = max(3.0 * int_A_sq / tau_N ** 3, 1e-16)
        eta_bar = np.sqrt(eta_bar_sq)

        # ---- Effective time correction  (Eq. C.56a / C.58d) ----
        #  δ̄ = ∫₀^{τ_N} τ̃ [η²(τ̃) − η̄²] dτ̃  /  (½ τ_N²)
        delta_num = 0.0
        for i in range(N):
            a, b = tau[i], tau[i + 1]
            w = 0.5 * (b ** 2 - a ** 2)             # ∫_a^b s ds
            delta_num += (self._eta[i] ** 2 - eta_bar_sq) * w

        delta_bar = delta_num / (0.5 * total_tau ** 2) if total_tau > 0 else 0.0

        # ---- Map back to physical parameters ----
        alpha_eff = np.sqrt(total_tau / self.T) if self.T > 0 else self.slices[0].gamma
        rho_eff = xi_bar / eta_bar if abs(eta_bar) > 1e-16 else 0.0
        rho_eff = float(np.clip(rho_eff, -0.9999, 0.9999))
        nu_eff = eta_bar * alpha_eff
        T_eff = self.T * (1 + 0.5 * delta_bar * total_tau)

        return dict(
            alpha_eff=alpha_eff,
            rho_eff=rho_eff,
            nu_eff=nu_eff,
            T_eff=T_eff,
            xi_bar=xi_bar,
            eta_bar=eta_bar,
        )

    def static_model(self) -> StaticSABR:
        """Return the equivalent static SABR model with effective params."""
        p = self.effective_params()
        return StaticSABR(
            alpha=p["alpha_eff"],
            beta=self.beta,
            rho=p["rho_eff"],
            nu=p["nu_eff"],
        )

    # ------------------------------------------------------------------
    # Implied vol & pricing
    # ------------------------------------------------------------------

    def implied_normal_vol(self, f: float, K: float) -> float:
        """Dynamic SABR implied normal vol  (Eq. C.59 with effective params)."""
        p = self.effective_params()
        model = StaticSABR(p["alpha_eff"], self.beta, p["rho_eff"], p["nu_eff"])
        return model.implied_normal_vol(f, K, p["T_eff"])

    def implied_vol(self, f: float, K: float) -> float:
        """Dynamic SABR implied Black vol  (Eq. C.59, Black version)."""
        p = self.effective_params()
        model = StaticSABR(p["alpha_eff"], self.beta, p["rho_eff"], p["nu_eff"])
        return model.implied_vol(f, K, p["T_eff"])

    def call_price(self, f: float, K: float, df: float = 1.0) -> float:
        """European call price under the dynamic SABR model."""
        p = self.effective_params()
        sigma_n = self.implied_normal_vol(f, K)
        return normal_call(f, K, sigma_n, p["T_eff"], df)

    def put_price(self, f: float, K: float, df: float = 1.0) -> float:
        """European put price under the dynamic SABR model."""
        p = self.effective_params()
        sigma_n = self.implied_normal_vol(f, K)
        return normal_put(f, K, sigma_n, p["T_eff"], df)

    def smile(
        self,
        f: float,
        strikes: Optional[np.ndarray] = None,
        n_strikes: int = 50,
        spread: float = 0.5,
        vol_type: str = "normal",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute the implied vol smile under the dynamic model."""
        if strikes is None:
            K_lo = max(f * (1 - spread), 1e-6)
            K_hi = f * (1 + spread)
            strikes = np.linspace(K_lo, K_hi, n_strikes)

        vol_func = (
            self.implied_normal_vol if vol_type == "normal" else self.implied_vol
        )
        vols = np.array([vol_func(f, K) for K in strikes])
        return strikes, vols

    # ------------------------------------------------------------------
    # Analytical sensitivities  (Proposition 1 in thesis)
    # ------------------------------------------------------------------

    def c37_weights(self) -> np.ndarray:
        """
        Normalised C.37 weights  w_i = 2 W_i / τ_N².

        These are the weights used by the effective medium theory to
        average ξ_i into ξ̄.  Near-expiry slices receive more weight.

        Returns
        -------
        Array of shape (N,) summing to 1.
        """
        tau = self._tau
        tau_N = tau[-1]
        N = len(self.slices)

        if tau_N < 1e-16:
            return np.ones(N) / N

        W = np.array([
            (tau_N - tau[i]) * (tau[i + 1] - tau[i])
            - (tau[i + 1] - tau[i]) ** 2 / 2
            for i in range(N)
        ])
        return 2.0 * W / tau_N ** 2

    def reweighting_sensitivities(self) -> np.ndarray:
        """
        Reweighting sensitivities  R_j = ∂ξ̄/∂γ_j |_{ξ fixed}.

        Measures how much ξ̄ changes when γ_j is perturbed, purely
        through the τ-clock reweighting (holding all local ξ_i constant).

        Formula:
            R_j = (2 δ_j / τ_N²) · [S_j − τ_N ξ̄]

        where δ_j = 2 γ_j Δt_j  and  S_j is the ξ-weighted residual
        vol-time from slice j onward.

        Returns
        -------
        Array of shape (N,).
        """
        tau = self._tau
        tau_N = tau[-1]
        N = len(self.slices)

        if tau_N < 1e-16:
            return np.zeros(N)

        xi_bar = self.effective_params()["xi_bar"]

        # δ_j = ∂τ_N/∂γ_j = 2 γ_j Δt_j
        t_ends = np.array([s.t_end for s in self.slices])
        t_starts = np.concatenate([[0.0], t_ends[:-1]])
        dt = t_ends - t_starts
        delta = 2.0 * np.array([s.gamma for s in self.slices]) * dt

        # Δτ_i = τ_{i+1} − τ_i
        dtau = np.diff(tau)

        # S_j = Σ_{i<j} ξ_i Δτ_i  +  ξ_j (τ_N − τ_{j−1})
        xi = self._xi
        cum_xi_dtau = np.concatenate([[0.0], np.cumsum(xi * dtau)])
        S = np.array([
            cum_xi_dtau[j] + xi[j] * (tau_N - tau[j])
            for j in range(N)
        ])

        R = (2.0 * delta / tau_N ** 2) * (S - tau_N * xi_bar)
        return R

    # ------------------------------------------------------------------
    # Proposition 2 sensitivities  (η̄ a.k.a. ν̄̄ in thesis notation)
    # ------------------------------------------------------------------

    def _A_cumul_and_J(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Helper for Proposition 2 sensitivities.

        Returns
        -------
        A_cumul : array of shape (N+1,)
            A_cumul[k] = A(τ_k) = Σ_{i=1..k} η_i Δτ_i,  with A_cumul[0] = 0.
            Thesis indexing: A_k = A_cumul[k] for k = 0..N.

        J : array of shape (N,)
            J[j-1] = J_j = ∫_{τ_j}^{τ_N} A(τ) dτ for thesis j = 1..N.
            Note J[N-1] = J_N = 0 (empty integration range).

        Method
        ------
        A is piece-wise linear: on slice k, A(τ) = A_{k-1} + η_k (τ − τ_{k-1}),
        so ∫_{τ_{k-1}}^{τ_k} A dτ = A_{k-1} Δτ_k + η_k Δτ_k² / 2.
        J_j = Σ_{k > j} of these per-slice integrals, computed via reverse cumsum.
        """
        tau = self._tau
        N = len(self.slices)
        dtau = np.diff(tau)
        eta = self._eta

        # Running total A_k = A(τ_k)
        A_cumul = np.concatenate([[0.0], np.cumsum(eta * dtau)])

        # Per-slice integrals  slice_int[k] = ∫_{τ_k}^{τ_{k+1}} A dτ  for k = 0..N-1
        slice_int = A_cumul[:-1] * dtau + eta * dtau ** 2 / 2.0

        # J[j-1] = J_j  = sum of slice_int[k] for k = j..N-1  (in Python indexing).
        # Build via reverse cumsum, then shift so that J[N-1] = 0.
        tail_sums = np.cumsum(slice_int[::-1])[::-1]   # tail_sums[k] = Σ_{m=k}^{N-1} slice_int[m]
        J = np.concatenate([tail_sums[1:], [0.0]])     # drop tail_sums[0], append 0 at end

        return A_cumul, J

    def phi_weights_eta(self) -> np.ndarray:
        """
        Direct-channel weights for the η̄² decomposition (Proposition 2).

        w̃_i = (6 / τ_N³) · Φ_i,    where
        Φ_i = A_{i-1} Δτ_i² / 2  +  η_i Δτ_i³ / 3  +  Δτ_i · J_i

        These are the per-slice sensitivities ∂η̄²/∂η_i |_{Δτ fixed} that
        play the same role for η̄² that the C.37 weights play for ξ̄.

        Returns
        -------
        Array of shape (N,).
        """
        tau = self._tau
        tau_N = tau[-1]
        N = len(self.slices)

        if tau_N < 1e-16:
            return np.zeros(N)

        A_cumul, J = self._A_cumul_and_J()
        dtau = np.diff(tau)
        eta = self._eta

        phi = (
            A_cumul[:-1] * dtau ** 2 / 2.0
            + eta * dtau ** 3 / 3.0
            + dtau * J
        )
        return 6.0 * phi / tau_N ** 3

    def reweighting_sensitivities_eta(self) -> np.ndarray:
        """
        Reweighting sensitivities for η̄² (Proposition 2):
            R̃_j = ∂(η̄²)/∂γ_j |_{η fixed}
                = δ_j · { (3/τ_N³) [A_j² + 2 η_j J_j]  −  3 η̄² / τ_N }

        where δ_j = 2 γ_j Δt_j.

        Returns
        -------
        Array of shape (N,).
        """
        tau = self._tau
        tau_N = tau[-1]
        N = len(self.slices)

        if tau_N < 1e-16:
            return np.zeros(N)

        eta_bar_sq = self.effective_params()["eta_bar"] ** 2
        A_cumul, J = self._A_cumul_and_J()
        eta = self._eta

        # A_j = A(τ_j) for j=1..N corresponds to A_cumul[1:N+1]
        A_j = A_cumul[1:]

        # δ_j
        t_ends = np.array([s.t_end for s in self.slices])
        t_starts = np.concatenate([[0.0], t_ends[:-1]])
        dt = t_ends - t_starts
        delta = 2.0 * np.array([s.gamma for s in self.slices]) * dt

        bracket = (3.0 / tau_N ** 3) * (A_j ** 2 + 2.0 * eta * J) - 3.0 * eta_bar_sq / tau_N
        return delta * bracket

    def alpha_eff_sensitivities(self) -> np.ndarray:
        """
        Slice-level sensitivities of α_eff to γ_j (Corollary 1):
            A_j = ∂α_eff/∂γ_j = γ_j Δt_j / (T α_eff) = δ_j / (2 T α_eff)

        Returns
        -------
        Array of shape (N,).
        """
        N = len(self.slices)
        if self.T <= 0:
            return np.zeros(N)

        alpha_eff = self.effective_params()["alpha_eff"]
        if alpha_eff < 1e-16:
            return np.zeros(N)

        t_ends = np.array([s.t_end for s in self.slices])
        t_starts = np.concatenate([[0.0], t_ends[:-1]])
        dt = t_ends - t_starts
        gamma = np.array([s.gamma for s in self.slices])

        return gamma * dt / (self.T * alpha_eff)

    def __repr__(self) -> str:
        p = self.effective_params()
        return (
            f"DynamicSABR(β={self.beta:.2f}, T={self.T:.3f}, "
            f"n_slices={len(self.slices)}, "
            f"α_eff={p['alpha_eff']:.6f}, ρ_eff={p['rho_eff']:.4f}, "
            f"ν_eff={p['nu_eff']:.4f})"
        )


# ======================================================================
# Analytical decomposition of Δξ̄  (Proposition 1)
# ======================================================================

def decompose_xi_bar_analytical(
    dyn_0: DynamicSABR,
    dyn_1: DynamicSABR,
) -> dict:
    """
    First-order analytical decomposition of Δξ̄ between two DynamicSABR models.

    Uses closed-form sensitivities (Proposition 1) instead of
    counterfactual model builds.

    Decomposition
    -------------
    Δξ̄ = direct + mechanical_dilution + reweighting + residual

    where:
      direct             = Σ_i w_i · [(ν_i/γ_i)Δρ_i + (ρ_i/γ_i)Δν_i]
      mechanical_dilution = −Σ_i w_i · (ξ_i/γ_i) · Δγ_i
      reweighting         = Σ_j R_j · Δγ_j
      residual            = Δξ̄ − (direct + mechanical + reweighting)
                          = O(||Δp||²)  (second-order remainder)

    The "direct" and "mechanical_dilution" terms together equal
    Σ_i w_i Δξ_i, which is the total effect of local ξ changes.

    Parameters
    ----------
    dyn_0, dyn_1 : DynamicSABR models at date 0 and date 1.
        Must have the same number of slices with matching t_end values.

    Returns
    -------
    dict with keys:
        d_xi_bar          : total change ξ̄₁ − ξ̄₀
        direct            : Σ w_i Δξ_i  (total local ξ effect)
        genuine           : contribution from Δρ_i, Δν_i only
        mechanical        : contribution from Δγ_i through ξ_i = ρν/γ
        reweighting       : Σ R_j Δγ_j  (τ-clock reshuffling)
        residual          : second-order remainder
        weights           : array of w_i
        R                 : array of R_j
        d_xi_local        : array of Δξ_i per slice
        d_gamma           : array of Δγ_i per slice
    """
    N = len(dyn_0.slices)
    if N != len(dyn_1.slices):
        raise ValueError(
            f"Slice count mismatch: {N} vs {len(dyn_1.slices)}"
        )

    eff_0 = dyn_0.effective_params()
    eff_1 = dyn_1.effective_params()
    d_xi_bar = eff_1["xi_bar"] - eff_0["xi_bar"]

    # Local parameter changes
    d_xi = dyn_1._xi - dyn_0._xi
    d_gamma = np.array([
        s1.gamma - s0.gamma
        for s0, s1 in zip(dyn_0.slices, dyn_1.slices)
    ])
    d_rho = np.array([
        s1.rho - s0.rho
        for s0, s1 in zip(dyn_0.slices, dyn_1.slices)
    ])
    d_nu = np.array([
        s1.nu - s0.nu
        for s0, s1 in zip(dyn_0.slices, dyn_1.slices)
    ])

    # C.37 weights and reweighting sensitivities (evaluated at date 0)
    w = dyn_0.c37_weights()
    R = dyn_0.reweighting_sensitivities()

    # Three-channel decomposition
    gamma_0 = np.array([s.gamma for s in dyn_0.slices])
    xi_0 = dyn_0._xi
    rho_0 = np.array([s.rho for s in dyn_0.slices])
    nu_0 = np.array([s.nu for s in dyn_0.slices])

    # Genuine: Σ w_i [(ν_i/γ_i)Δρ_i + (ρ_i/γ_i)Δν_i]
    genuine = float(np.sum(
        w * (nu_0 / gamma_0 * d_rho + rho_0 / gamma_0 * d_nu)
    ))

    # Mechanical dilution: −Σ w_i (ξ_i/γ_i) Δγ_i
    mechanical = float(np.sum(-w * xi_0 / gamma_0 * d_gamma))

    # Direct = genuine + mechanical = Σ w_i Δξ_i
    direct = float(np.sum(w * d_xi))

    # Reweighting: Σ R_j Δγ_j
    reweighting = float(np.sum(R * d_gamma))

    # Residual: pure second-order remainder
    residual = d_xi_bar - direct - reweighting

    return dict(
        d_xi_bar=d_xi_bar,
        direct=direct,
        genuine=genuine,
        mechanical=mechanical,
        reweighting=reweighting,
        residual=residual,
        weights=w,
        R=R,
        d_xi_local=d_xi,
        d_gamma=d_gamma,
    )

# ======================================================================
# Analytical decomposition of Δα_eff  (Corollary 1)
# ======================================================================

def decompose_alpha_eff_analytical(
    dyn_0: DynamicSABR,
    dyn_1: DynamicSABR,
) -> dict:
    """
    First-order slice-level attribution of Δα_eff (Corollary 1).

    α_eff = sqrt(τ_N / T) depends on the slice parameters only through γ
    (via τ_N = Σ γ_i² Δt_i).  Only ρ, ν do not enter; there is therefore
    a single γ-driven channel — no genuine/mechanical split is possible
    at this level.  We label the contribution as "mechanical" in the
    combined σ_N decomposition for consistency with the channel taxonomy
    of Propositions 1 and 2.

    Decomposition
    -------------
    Δα_eff ≈ Σ_j A_j · Δγ_j,    A_j = γ_j Δt_j / (T α_eff)

    Parameters
    ----------
    dyn_0, dyn_1 : DynamicSABR models at date 0 and date 1.

    Returns
    -------
    dict with keys:
        d_alpha_eff     : total change α_eff,1 − α_eff,0
        contributions   : array of A_j · Δγ_j per slice
        slice_sens      : array of A_j evaluated at date 0
        residual        : second-order remainder
        d_gamma         : array of Δγ_i per slice
    """
    N = len(dyn_0.slices)
    if N != len(dyn_1.slices):
        raise ValueError(
            f"Slice count mismatch: {N} vs {len(dyn_1.slices)}"
        )

    eff_0 = dyn_0.effective_params()
    eff_1 = dyn_1.effective_params()
    d_alpha_eff = eff_1["alpha_eff"] - eff_0["alpha_eff"]

    d_gamma = np.array([
        s1.gamma - s0.gamma
        for s0, s1 in zip(dyn_0.slices, dyn_1.slices)
    ])

    A_j = dyn_0.alpha_eff_sensitivities()
    contributions = A_j * d_gamma
    total = float(np.sum(contributions))
    residual = d_alpha_eff - total

    return dict(
        d_alpha_eff=d_alpha_eff,
        contributions=contributions,
        slice_sens=A_j,
        total=total,
        residual=residual,
        d_gamma=d_gamma,
    )


# ======================================================================
# Analytical decomposition of Δη̄  (Proposition 2)
# ======================================================================
# Thesis notation: ν̄̄ is the effective relative vol-of-vol; in the code
# variable name it is `eta_bar` (matching Hagan's η̄ in Eq. C.47), which
# corresponds to the thesis ν̄̄.  We work on η̄² internally (cleaner
# algebra) and convert to η̄ via dη̄ = dη̄² / (2 η̄).

def decompose_eta_bar_analytical(
    dyn_0: DynamicSABR,
    dyn_1: DynamicSABR,
    return_squared: bool = False,
) -> dict:
    """
    First-order analytical decomposition of Δη̄ (Proposition 2).

    Decomposes the change in the effective relative vol-of-vol η̄
    (thesis ν̄̄) into three channels.  We derive in η̄² coordinates and
    convert to η̄ for the output (unless return_squared=True).

    Decomposition (η̄² form)
    ------------------------
    Δη̄² ≈ genuine + mechanical + reweighting + residual

      genuine     = Σ_i w̃_i · (1/γ_i) · Δν_i
      mechanical  = −Σ_i w̃_i · (η_i / γ_i) · Δγ_i
      reweighting = Σ_j R̃_j · Δγ_j
      residual    = Δη̄² − (genuine + mechanical + reweighting)

    where w̃_i are the closed-form direct weights from phi_weights_eta and
    R̃_j are the reweighting sensitivities from reweighting_sensitivities_eta,
    both evaluated at date 0.

    For the η̄ (non-squared) form, every channel is divided by 2 η̄(date 0).

    Parameters
    ----------
    dyn_0, dyn_1   : DynamicSABR models at date 0 and date 1.
    return_squared : if True, return channel contributions to η̄² (no
                     conversion to η̄).  Default False.

    Returns
    -------
    dict with keys:
        d_eta_bar       : total Δη̄ (or Δη̄² if return_squared)
        genuine         : Δν-driven contribution
        mechanical      : Δγ-through-denominator contribution
        reweighting     : Δγ-through-clock contribution
        residual        : second-order remainder
        phi_weights     : array of w̃_i
        R_eta           : array of R̃_j
        d_gamma, d_nu   : per-slice parameter changes
    """
    N = len(dyn_0.slices)
    if N != len(dyn_1.slices):
        raise ValueError(
            f"Slice count mismatch: {N} vs {len(dyn_1.slices)}"
        )

    eff_0 = dyn_0.effective_params()
    eff_1 = dyn_1.effective_params()
    eta_bar_0 = eff_0["eta_bar"]
    eta_bar_1 = eff_1["eta_bar"]

    if return_squared:
        d_total = eta_bar_1 ** 2 - eta_bar_0 ** 2
        scale = 1.0
    else:
        d_total = eta_bar_1 - eta_bar_0
        # convert dη̄² → dη̄ via 1 / (2 η̄)
        scale = 1.0 / (2.0 * eta_bar_0) if eta_bar_0 > 1e-12 else 0.0

    d_gamma = np.array([
        s1.gamma - s0.gamma
        for s0, s1 in zip(dyn_0.slices, dyn_1.slices)
    ])
    d_nu = np.array([
        s1.nu - s0.nu
        for s0, s1 in zip(dyn_0.slices, dyn_1.slices)
    ])

    w_tilde = dyn_0.phi_weights_eta()
    R_tilde = dyn_0.reweighting_sensitivities_eta()

    gamma_0 = np.array([s.gamma for s in dyn_0.slices])
    eta_0 = dyn_0._eta  # ν̄ in thesis = η in code

    genuine_sq = float(np.sum(w_tilde / gamma_0 * d_nu))
    mechanical_sq = float(np.sum(-w_tilde * eta_0 / gamma_0 * d_gamma))
    reweighting_sq = float(np.sum(R_tilde * d_gamma))

    genuine = scale * genuine_sq
    mechanical = scale * mechanical_sq
    reweighting = scale * reweighting_sq
    residual = d_total - (genuine + mechanical + reweighting)

    return dict(
        d_eta_bar=d_total,
        genuine=genuine,
        mechanical=mechanical,
        reweighting=reweighting,
        residual=residual,
        phi_weights=w_tilde,
        R_eta=R_tilde,
        d_gamma=d_gamma,
        d_nu=d_nu,
    )


# ======================================================================
# Combined Δσ_N decomposition at any strike  (chain-rule composition)
# ======================================================================

def _sigma_N_partials(
    static_model: "StaticSABR",
    strike: float,
    forward: float,
    T_eff: float,
    bump_alpha: float = 1e-5,
    bump_rho: float = 1e-5,
    bump_nu: float = 1e-5,
    bump_T: float = 1e-5,
) -> dict:
    """
    Finite-difference partials of σ_N w.r.t. the static-equivalent
    parameters, evaluated at a single strike.

    Uses central differences with small relative bumps.

    Returns
    -------
    dict with keys: d_alpha, d_rho, d_nu, d_T
        ∂σ_N/∂α_eff, ∂σ_N/∂ρ_eff, ∂σ_N/∂ν_eff, ∂σ_N/∂T_eff at strike K.
    """
    a, b, r, v = static_model.alpha, static_model.beta, static_model.rho, static_model.nu

    def _vol(alpha, rho, nu, T):
        m = StaticSABR(alpha=alpha, beta=b, rho=rho, nu=nu)
        return m.implied_normal_vol(forward, strike, T)

    # α_eff: relative bump
    ha = max(bump_alpha * abs(a), 1e-10)
    d_alpha = (_vol(a + ha, r, v, T_eff) - _vol(a - ha, r, v, T_eff)) / (2 * ha)

    # ρ_eff: absolute bump (since |ρ| can be small)
    hr = bump_rho
    # Guard against bumping outside (-1, 1)
    rp = min(r + hr, 0.9999)
    rm = max(r - hr, -0.9999)
    d_rho = (_vol(a, rp, v, T_eff) - _vol(a, rm, v, T_eff)) / (rp - rm)

    # ν_eff: relative bump
    hv = max(bump_nu * abs(v), 1e-10)
    d_nu = (_vol(a, r, v + hv, T_eff) - _vol(a, r, max(v - hv, 0.0), T_eff)) / (
        hv + min(hv, v)  # handles ν − h < 0 corner
    )

    # T_eff: relative bump
    hT = max(bump_T * abs(T_eff), 1e-10)
    d_T = (_vol(a, r, v, T_eff + hT) - _vol(a, r, v, T_eff - hT)) / (2 * hT)

    return dict(d_alpha=d_alpha, d_rho=d_rho, d_nu=d_nu, d_T=d_T)


def decompose_sigma_N_analytical(
    dyn_0: DynamicSABR,
    dyn_1: DynamicSABR,
    forward: float,
    strikes: np.ndarray,
) -> dict:
    """
    First-order strike-level decomposition of Δσ_N at given strikes.

    Combines Corollary 1, Proposition 1 (ξ̄), and Proposition 2 (η̄)
    via the static-pricing chain:

        σ_N = σ_N(α_eff, ρ_eff, ν_eff, T_eff;  K)
        ρ_eff = ξ̄ / η̄,    ν_eff = η̄ · α_eff

    Channel assignment
    ------------------
    * genuine     : contributions driven by Δρ_i, Δν_i.
    * mechanical  : contributions driven by Δγ_i (a) directly through
                    α_eff (Corollary 1), (b) through the denominator of
                    ξ_i = ρν/γ (Prop 1 mechanical), (c) through the
                    denominator of η_i = ν/γ (Prop 2 mechanical).
    * reweighting : contributions driven by Δγ_i through the τ-clock
                    (Prop 1 reweighting + Prop 2 reweighting).
    * residual    : observed Δσ_N − (gen + mech + rew).  Absorbs the
                    T_eff piece and the second-order Taylor remainder.

    Parameters
    ----------
    dyn_0, dyn_1 : DynamicSABR models at date 0 and date 1.
    forward      : forward rate (assumed unchanged between dates, or use
                   a date-0 forward — the partials are first-order so the
                   choice only affects the residual).
    strikes      : array of strikes at which to decompose Δσ_N.

    Returns
    -------
    dict with arrays indexed by strike:
        d_sigma_obs   : Δσ_N observed (model_1 − model_0) at each strike
        genuine       : genuine-channel contribution per strike
        mechanical    : mechanical-channel contribution per strike
        reweighting   : reweighting-channel contribution per strike
        residual      : reconstruction residual per strike
        P_alpha       : level pricing-chain factor P_α(K) per strike
        P_xi          : skew pricing-chain factor P_ξ(K) per strike
        P_eta         : curvature pricing-chain factor P_η(K) per strike
    """
    if len(dyn_0.slices) != len(dyn_1.slices):
        raise ValueError("Slice count mismatch")

    strikes = np.asarray(strikes, dtype=float)
    nK = strikes.size

    # --- date-0 effective params (used to build partials and factors) ---
    eff_0 = dyn_0.effective_params()
    alpha_eff_0 = eff_0["alpha_eff"]
    rho_eff_0 = eff_0["rho_eff"]
    nu_eff_0 = eff_0["nu_eff"]
    T_eff_0 = eff_0["T_eff"]
    xi_bar_0 = eff_0["xi_bar"]
    eta_bar_0 = eff_0["eta_bar"]

    static_0 = StaticSABR(alpha_eff_0, dyn_0.beta, rho_eff_0, nu_eff_0)
    static_1 = dyn_1.static_model()
    T_eff_1 = dyn_1.effective_params()["T_eff"]

    # --- decompositions of the three intermediate quantities ---
    dec_alpha = decompose_alpha_eff_analytical(dyn_0, dyn_1)
    dec_xi = decompose_xi_bar_analytical(dyn_0, dyn_1)
    dec_eta = decompose_eta_bar_analytical(dyn_0, dyn_1, return_squared=False)

    # Scalar contributions per channel for each intermediate quantity:
    # d_alpha_eff: only "mechanical" (Corollary 1 → label as mechanical)
    d_alpha_mech = dec_alpha["total"]
    d_alpha_total = dec_alpha["d_alpha_eff"]

    # d_xi_bar: three channels
    d_xi_gen = dec_xi["genuine"]
    d_xi_mech = dec_xi["mechanical"]
    d_xi_rew = dec_xi["reweighting"]
    d_xi_total = dec_xi["d_xi_bar"]

    # d_eta_bar: three channels
    d_eta_gen = dec_eta["genuine"]
    d_eta_mech = dec_eta["mechanical"]
    d_eta_rew = dec_eta["reweighting"]
    d_eta_total = dec_eta["d_eta_bar"]

    # --- per-strike chain-rule loop ---
    d_sigma_obs = np.zeros(nK)
    genuine = np.zeros(nK)
    mechanical = np.zeros(nK)
    reweighting = np.zeros(nK)
    P_alpha = np.zeros(nK)
    P_xi = np.zeros(nK)
    P_eta = np.zeros(nK)

    for k, K in enumerate(strikes):
        # Observed Δσ_N
        sigma_0 = static_0.implied_normal_vol(forward, K, T_eff_0)
        sigma_1 = static_1.implied_normal_vol(forward, K, T_eff_1)
        d_sigma_obs[k] = sigma_1 - sigma_0

        # Partials at date 0
        partials = _sigma_N_partials(static_0, K, forward, T_eff_0)
        ds_da = partials["d_alpha"]
        ds_dr = partials["d_rho"]
        ds_dv = partials["d_nu"]
        # ds_dT not used directly; folded into residual.

        # Pricing-chain factors P_α, P_ξ, P_η  (using ξ̄, η̄ coordinates).
        # Note: thesis notation maps P_eta (skew, on Δξ̄) and P_{ν̄̄} (curv,
        # on Δη̄ here in code).  We name them P_xi (for Δξ̄) and P_eta
        # (for Δη̄) to match the code's variable names.
        P_a = ds_da + eta_bar_0 * ds_dv
        P_x = ds_dr / eta_bar_0 if eta_bar_0 > 1e-12 else 0.0
        P_e = alpha_eff_0 * ds_dv - (rho_eff_0 / eta_bar_0) * ds_dr if eta_bar_0 > 1e-12 else alpha_eff_0 * ds_dv

        P_alpha[k] = P_a
        P_xi[k] = P_x
        P_eta[k] = P_e

        # Channel contributions
        genuine[k] = P_x * d_xi_gen + P_e * d_eta_gen
        mechanical[k] = P_a * d_alpha_mech + P_x * d_xi_mech + P_e * d_eta_mech
        reweighting[k] = P_x * d_xi_rew + P_e * d_eta_rew

    residual = d_sigma_obs - (genuine + mechanical + reweighting)

    return dict(
        strikes=strikes,
        d_sigma_obs=d_sigma_obs,
        genuine=genuine,
        mechanical=mechanical,
        reweighting=reweighting,
        residual=residual,
        P_alpha=P_alpha,
        P_xi=P_xi,
        P_eta=P_eta,
        # Also forward the intermediate scalar decompositions (useful for diagnostics)
        d_alpha_eff=d_alpha_total,
        d_xi_bar=d_xi_total,
        d_eta_bar=d_eta_total,
    )
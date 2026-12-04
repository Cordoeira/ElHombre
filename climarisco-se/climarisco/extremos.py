"""Artigo 1: extremos de chuva e estiagem condicionados ao ENSO.

1. GEV hierárquica bayesiana com covariável ENSO na locação (NumPyro/NUTS).
2. HMM não homogêneo (NHMM) de chuva diária multissítio, com o ENSO modulando
   as transições entre regimes; verossimilhança marginal pelo algoritmo forward.
3. SPI e cadeia de Markov de classes de seca condicionada à fase do ENSO.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from jax.scipy.special import logsumexp
from scipy import stats
from scipy.optimize import minimize

from .inferencia import rodar_nuts


# ------------------------------------------------------------------ GEV hierárquica
def gev_logpdf(y, loc, scale, xi, eps=1e-5):
    """log-densidade da GEV, com o limite de Gumbel quando |xi| < eps (1/xi é singular em zero
    e zero está dentro do suporte da priori)."""
    z = (y - loc) / scale
    perto_zero = jnp.abs(xi) < eps
    xi_s = jnp.where(perto_zero, 1.0, xi)
    t = 1.0 + xi_s * z
    seguro = jnp.where(t > 0, t, 1.0)
    lp_gev = jnp.where(t > 0, -jnp.log(scale) - (1.0 + 1.0 / xi_s) * jnp.log(seguro) - seguro ** (-1.0 / xi_s), -jnp.inf)
    lp_gumbel = -jnp.log(scale) - z - jnp.exp(-z)
    return jnp.where(perto_zero, lp_gumbel, lp_gev)


def modelo_gev(y, x, elev):
    """y: (S, T) máximos; x: (T,) índice ENSO; elev: (S,) covariável espacial padronizada.
    mu_s(t) = mu_s + beta_s * x_t;  mu_s ~ N(mu0 + g*elev_s, tau_mu);  beta_s ~ N(beta0, tau_beta);
    log sigma_s ~ N(lsig0, tau_sig);  xi comum."""
    S = y.shape[0]
    esc = jnp.nanstd(y)
    mu0 = numpyro.sample("mu0", dist.Normal(jnp.nanmean(y), 2 * esc))
    g = numpyro.sample("g_mu", dist.Normal(0.0, esc))
    tau_mu = numpyro.sample("tau_mu", dist.HalfNormal(esc))
    beta0 = numpyro.sample("beta0", dist.Normal(0.0, esc / 2))
    tau_beta = numpyro.sample("tau_beta", dist.HalfNormal(esc / 2))
    lsig0 = numpyro.sample("lsig0", dist.Normal(jnp.log(esc), 1.0))
    tau_sig = numpyro.sample("tau_sig", dist.HalfNormal(0.5))
    xi = numpyro.sample("xi", dist.TruncatedNormal(0.1, 0.15, low=-0.3, high=0.5))
    with numpyro.plate("estacao", S):
        zm = numpyro.sample("z_mu", dist.Normal(0, 1))
        zb = numpyro.sample("z_beta", dist.Normal(0, 1))
        zs = numpyro.sample("z_sig", dist.Normal(0, 1))
    mu = numpyro.deterministic("mu", mu0 + g * elev + tau_mu * zm)
    beta = numpyro.deterministic("beta", beta0 + tau_beta * zb)
    sig = numpyro.deterministic("sigma", jnp.exp(lsig0 + tau_sig * zs))
    loc = mu[:, None] + beta[:, None] * x[None, :]
    lp = gev_logpdf(y, loc, sig[:, None], xi)
    numpyro.factor("veross", jnp.sum(jnp.where(jnp.isnan(y), 0.0, lp)))


def ajustar_gev(y, x, elev, aquec=800, amostras=800, cadeias=2, seed=0):
    S = y.shape[0]
    ini = dict(mu0=float(np.nanmean(y)) - 0.5 * float(np.nanstd(y)), xi=0.1, g_mu=0.0, beta0=0.0,
               lsig0=float(np.log(np.nanstd(y))), z_mu=np.zeros(S), z_beta=np.zeros(S), z_sig=np.zeros(S))
    return rodar_nuts(modelo_gev, jnp.asarray(y), jnp.asarray(x), jnp.asarray(elev),
                      aquec=aquec, amostras=amostras, cadeias=cadeias, seed=seed, inicial=ini)


def nivel_retorno(mu, sigma, xi, T):
    """Quantil GEV de período de retorno T (anos)."""
    yp = -np.log(1 - 1 / T)
    return mu - sigma / xi * (1 - yp ** (-xi))


def beta_mv_por_estacao(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Linha de base sem hierarquia: máxima verossimilhança da GEV com covariável, estação a estação."""
    out = []
    for ys in y:
        nll = lambda p: -np.sum(stats.genextreme.logpdf(ys, c=-p[3], loc=p[0] + p[1] * x, scale=np.exp(p[2])))  # noqa: E731
        o = minimize(nll, [ys.mean() - 8, 0.0, np.log(ys.std()), 0.1], method="Nelder-Mead",
                     options=dict(maxiter=4000, xatol=1e-4, fatol=1e-6))
        out.append(o.x[1])
    return np.array(out)


# ------------------------------------------------------------------ NHMM
def _log_emissao(y, logit_p, forma, media):
    """log p(y_t | z_t = k) para todos os k. y: (..., S). Devolve (..., K)."""
    chove = y > 0
    lp_occ = jnp.where(chove[..., None, :], jax.nn.log_sigmoid(logit_p), jax.nn.log_sigmoid(-logit_p))
    ys = jnp.where(chove, y, 1.0)[..., None, :]
    lp_q = dist.Gamma(forma[:, None], (forma / media)[:, None]).log_prob(ys)
    return jnp.sum(lp_occ + jnp.where(chove[..., None, :], lp_q, 0.0), axis=-1)


def _forward(log_e, log_P, log_pi0):
    """log p(y_1..T) de uma sequência. log_e: (T, K); log_P: (K, K)."""
    def passo(alfa, le):
        return logsumexp(alfa[:, None] + log_P, axis=0) + le, None
    alfa, _ = jax.lax.scan(passo, log_pi0 + log_e[0], log_e[1:])
    return logsumexp(alfa)


def modelo_nhmm(y, x, K=3):
    """y: (N, D, S) chuva diária em N temporadas; x: (N,) índice ENSO da temporada.
    P(z_t = j | z_{t-1} = i, x) = softmax_j(a_ij + b_j * x), com b_0 = 0."""
    N, D, S = y.shape
    a = numpyro.sample("a", dist.Normal(0, 2).expand([K, K]).to_event(2))
    b_livre = numpyro.sample("b_livre", dist.Normal(0, 1).expand([K - 1]).to_event(1))
    b = numpyro.deterministic("b", jnp.concatenate([jnp.zeros(1), b_livre]))
    logit_p = numpyro.sample("logit_p", dist.Normal(0, 2).expand([K, S]).to_event(2))
    forma = numpyro.sample("forma", dist.Gamma(2.0, 2.0).expand([K]).to_event(1))
    # médias ordenadas (identifica os estados): incrementos positivos
    inc = numpyro.sample("inc", dist.LogNormal(jnp.log(jnp.array([2.0, 6.0, 15.0])[:K]), 1.0).to_event(1))
    media = numpyro.deterministic("media", jnp.cumsum(inc))
    log_pi0 = jax.nn.log_softmax(numpyro.sample("pi0", dist.Normal(0, 2).expand([K]).to_event(1)))
    log_e = _log_emissao(y, logit_p, forma, media)                      # (N, D, K)
    log_P = jax.nn.log_softmax(a[None] + b[None, None, :] * x[:, None, None], axis=-1)  # (N, K, K)
    ll = jax.vmap(_forward, in_axes=(0, 0, None))(log_e, log_P, log_pi0)
    numpyro.factor("veross", jnp.sum(ll))


def ajustar_nhmm(y, x, K=3, aquec=400, amostras=400, cadeias=2, seed=0):
    # inicialização: ocupações secas/úmidas distintas por estado
    ini = dict(logit_p=np.tile(np.linspace(-2, 2, K)[:, None], (1, y.shape[2])),
               a=2.0 * np.eye(K), b_livre=np.zeros(K - 1), forma=np.ones(K),
               inc=np.array([2.0, 6.0, 15.0])[:K], pi0=np.zeros(K))
    return rodar_nuts(modelo_nhmm, jnp.asarray(y), jnp.asarray(x), K, aquec=aquec, amostras=amostras,
                      cadeias=cadeias, seed=seed, inicial=ini, alvo_aceite=0.8, profundidade=7)


def matriz_nhmm(a, b, x):
    """Matriz de transição para um valor x do índice. a: (..., K, K); b: (..., K)."""
    lg = a + b[..., None, :] * x
    e = np.exp(lg - lg.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def frequencia_regimes(a, b, xs) -> np.ndarray:
    """Distribuição estacionária dos regimes para cada x em `xs`.
    Resolve pi (P - I) = 0 com soma 1 por mínimos quadrados, em lote.
    a: (..., K, K), b: (..., K). Devolve (len(xs), ..., K)."""
    out = []
    for x in np.atleast_1d(xs):
        P = matriz_nhmm(a, b, x)
        K = P.shape[-1]
        A = np.concatenate([np.swapaxes(P, -1, -2) - np.eye(K), np.ones(P.shape[:-2] + (1, K))], axis=-2)
        rhs = np.zeros(P.shape[:-2] + (K + 1, 1)); rhs[..., -1, 0] = 1.0
        pi = np.linalg.solve(np.swapaxes(A, -1, -2) @ A, np.swapaxes(A, -1, -2) @ rhs)[..., 0]
        out.append(pi)
    return np.array(out)


# ------------------------------------------------------------------ SPI e seca
def spi(chuva: np.ndarray, mes: np.ndarray, escala: int = 3) -> np.ndarray:
    """SPI por ajuste gama a cada mês do calendário (McKee et al., 1993), com massa em zero."""
    ac = np.convolve(chuva, np.ones(escala), mode="full")[: len(chuva)]
    ac[: escala - 1] = np.nan
    out = np.full(len(chuva), np.nan)
    for m in range(1, 13):
        idx = (mes == m) & ~np.isnan(ac)
        v = ac[idx]
        q0 = np.mean(v == 0)
        a, _, sc = stats.gamma.fit(v[v > 0], floc=0)
        cdf = q0 + (1 - q0) * stats.gamma.cdf(v, a, scale=sc)
        out[idx] = stats.norm.ppf(np.clip(cdf, 1e-4, 1 - 1e-4))
    return out


def classe_seca(s: np.ndarray) -> np.ndarray:
    """0 = sem seca (SPI > -1), 1 = moderada (-1,5 < SPI <= -1), 2 = severa ou extrema (SPI <= -1,5)."""
    return np.where(np.isnan(s), -1, np.select([s <= -1.5, s <= -1.0], [2, 1], default=0))


def contagens_seca_por_fase(classe: np.ndarray, fase: np.ndarray, n_fases: int = 3, k: int = 3) -> np.ndarray:
    """Contagens de transição entre classes de seca, separadas pela fase do ENSO no mês de destino.
    Devolve (n_fases, k, k). Meses sem SPI (classe -1) são ignorados."""
    a, b, f = classe[:-1], classe[1:], fase[1:]
    ok = (a >= 0) & (b >= 0)
    c = np.zeros((n_fases, k, k))
    np.add.at(c, (f[ok], a[ok], b[ok]), 1)
    return c


# ================================================================== variante para uma única série real
def modelo_gev_simples(y, x):
    """Máximos anuais de uma única série: mu(t) = mu0 + beta * x_t, sigma e xi constantes."""
    esc = jnp.std(y)
    mu0 = numpyro.sample("mu0", dist.Normal(jnp.mean(y), 2 * esc))
    beta = numpyro.sample("beta", dist.Normal(0.0, esc))
    sigma = numpyro.sample("sigma", dist.LogNormal(jnp.log(esc), 1.0))
    xi = numpyro.sample("xi", dist.TruncatedNormal(0.1, 0.15, low=-0.3, high=0.5))
    numpyro.factor("veross", jnp.sum(gev_logpdf(y, mu0 + beta * x, sigma, xi)))


def ajustar_gev_simples(y, x, aquec=1000, amostras=1000, cadeias=2, seed=0):
    ini = dict(mu0=float(np.mean(y)) - 0.5 * float(np.std(y)), beta=0.0, sigma=float(np.std(y)), xi=0.1)
    return rodar_nuts(modelo_gev_simples, jnp.asarray(y), jnp.asarray(x), aquec=aquec, amostras=amostras,
                      cadeias=cadeias, seed=seed, inicial=ini)


def gev_cdf(y, mu, sigma, xi):
    t = np.maximum(1 + xi * (y - mu) / sigma, 1e-12)
    return np.exp(-t ** (-1 / xi))


def simular_nhmm(a, b, logit_p, forma, media, pi0, x, n_dias, rng):
    """Simula chuva diária do NHMM para cada temporada com índice x[i]. Parâmetros de UMA amostra.
    Devolve (len(x), n_dias, S)."""
    K, S = logit_p.shape
    p = 1 / (1 + np.exp(-logit_p))
    p0 = np.exp(pi0 - pi0.max()); p0 /= p0.sum()
    out = np.zeros((len(x), n_dias, S))
    for i, xi_ in enumerate(x):
        P = matriz_nhmm(a, b, xi_)
        z = rng.choice(K, p=p0)
        for t in range(n_dias):
            if t > 0:
                z = rng.choice(K, p=P[z])
            chove = rng.random(S) < p[z]
            out[i, t] = np.where(chove, rng.gamma(forma[z], media[z] / forma[z], S), 0.0)
    return out

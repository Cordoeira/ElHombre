"""Artigo 3: perdas econômicas com desastres hidrológicos e quebra de safra.

1. Frequência e severidade hierárquicas (binomial negativa + lognormal) por município e ano,
   com extremo de chuva local e ENSO como covariáveis; perda agregada por simulação e perda
   anual esperada em forma fechada.
2. Painel bayesiano de produtividade agrícola com resposta quadrática ao SPI e
   inclinações por UF; efeito do ENSO mediado pelo SPI.
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist

from .inferencia import rodar_nuts

PARAMETROS_PERDAS = ["a0", "a_chuva", "a_enso", "phi", "m0", "m_expo", "m_chuva", "s"]


# ------------------------------------------------------------------ desastres
def modelo_perdas(mun, chuva, enso, n, n_mun, ev_mun, ev_expo, ev_chuva, log_perda):
    a0 = numpyro.sample("a0", dist.Normal(0, 2))
    a_chuva = numpyro.sample("a_chuva", dist.Normal(0, 1))
    a_enso = numpyro.sample("a_enso", dist.Normal(0, 1))
    tau = numpyro.sample("tau_mun", dist.HalfNormal(1))
    phi = numpyro.sample("phi", dist.Gamma(2, 0.5))
    with numpyro.plate("municipios", n_mun):
        zu = numpyro.sample("z_u", dist.Normal(0, 1))
    u = numpyro.deterministic("u", tau * zu)
    lam = jnp.exp(a0 + a_chuva * chuva + a_enso * enso + u[mun])
    numpyro.sample("n", dist.NegativeBinomial2(lam, phi), obs=n)
    m0 = numpyro.sample("m0", dist.Normal(jnp.mean(log_perda), 3))
    m_expo = numpyro.sample("m_expo", dist.Normal(0, 1))
    m_chuva = numpyro.sample("m_chuva", dist.Normal(0, 1))
    s = numpyro.sample("s", dist.HalfNormal(2))
    numpyro.sample("log_perda", dist.Normal(m0 + m_expo * ev_expo + m_chuva * ev_chuva, s), obs=log_perda)


def ajustar_perdas(painel, eventos, **kw):
    ev = eventos.merge(painel[["mun", "ano", "chuva", "expo"]], on=["mun", "ano"])
    n_mun = int(painel["mun"].max()) + 1
    return rodar_nuts(modelo_perdas, jnp.asarray(painel["mun"].to_numpy()), jnp.asarray(painel["chuva"].to_numpy()),
                      jnp.asarray(painel["enso"].to_numpy()), jnp.asarray(painel["n"].to_numpy()), n_mun,
                      jnp.asarray(ev["mun"].to_numpy()), jnp.asarray(ev["expo"].to_numpy()),
                      jnp.asarray(ev["chuva"].to_numpy()), jnp.asarray(np.log(ev["perda"].to_numpy())), **kw)


def perda_esperada(par: dict, expo: np.ndarray, x: float, ligacao_chuva: float = 0.25) -> np.ndarray:
    """Perda agregada anual esperada sob ENSO = x, em forma fechada, uma por amostra de parâmetros.

    Com R ~ N(l x, 1), N | R ~ BinNeg de média lambda(R) e log L | R ~ N(mu(R), s^2), independentes dado R:
        E[S] = sum_i exp(a0 + a_enso x + u_i + m0 + m_expo E_i + s^2/2) * E[exp((a_chuva + m_chuva) R)]
        E[exp(k R)] = exp(k l x + k^2 / 2)
    Não tem ruído de Monte Carlo e serve de conferência para `simular_agregado`."""
    g = lambda k: np.atleast_1d(par[k])  # noqa: E731
    k = g("a_chuva") + g("m_chuva")
    por_mun = np.exp(np.atleast_2d(par["u"]) + g("m_expo")[:, None] * expo[None, :]).sum(1)
    return np.exp(g("a0") + g("a_enso") * x + g("m0") + g("s") ** 2 / 2 + k * ligacao_chuva * x + k ** 2 / 2) * por_mun


def simular_agregado(par: dict, expo: np.ndarray, x: float, ligacao_chuva: float = 0.25,
                     n_anos: int = 1, seed: int = 0, lote: int = 4_000_000) -> np.ndarray:
    """Perda agregada anual (soma dos municípios) sob índice ENSO = x. Devolve (n_amostras, n_anos).

    `par` traz vetores de amostras a posteriori (ou a verdade, com um único elemento).
    O extremo de chuva local é sorteado como N(ligacao_chuva * x, 1); no artigo ele vem do
    simulador de extremos do Artigo 1. Os anos são simulados em lote (sem laço em Python por
    ano); `lote` limita o número de células município-ano por pedaço para conter a memória."""
    rng = np.random.default_rng(seed)
    g = lambda k: np.atleast_1d(par[k])[:, None, None]  # noqa: E731
    u = np.atleast_2d(par["u"])[:, None, :]
    S, M = u.shape[0], len(expo)
    out = np.empty((S, n_anos))
    passo = max(1, lote // (S * M))
    for ini in range(0, n_anos, passo):
        A = min(passo, n_anos - ini)
        chuva = ligacao_chuva * x + rng.standard_normal((S, A, M))
        lam = np.exp(g("a0") + g("a_chuva") * chuva + g("a_enso") * x + u)
        phi = g("phi")
        n = rng.negative_binomial(phi, phi / (phi + lam))
        mu = g("m0") + g("m_expo") * expo[None, None, :] + g("m_chuva") * chuva
        sd = np.broadcast_to(g("s"), mu.shape)
        tot = np.zeros((S, A, M))
        for k in range(1, int(n.max()) + 1):                 # soma de n lognormais: só onde n >= k
            m = n >= k
            tot[m] += np.exp(rng.normal(mu[m], sd[m]))
        out[:, ini:ini + A] = tot.sum(-1)
    return out


# ------------------------------------------------------------------ safras
def modelo_safra(mun, uf, t, spi, n_mun, n_uf, log_prod=None):
    """t = ano centrado na média do período (tira a correlação entre intercepto e tendência)."""
    alfa0 = numpyro.sample("alfa0", dist.Normal(1, 2))
    tau_a = numpyro.sample("tau_a", dist.HalfNormal(1))
    tend = numpyro.sample("tend", dist.Normal(0, 0.1))
    b1_0 = numpyro.sample("b1_0", dist.Normal(0, 0.5))
    tau_b = numpyro.sample("tau_b", dist.HalfNormal(0.3))
    b2 = numpyro.sample("b2", dist.Normal(0, 0.3))
    s = numpyro.sample("s", dist.HalfNormal(0.5))
    with numpyro.plate("ufs", n_uf):
        b1 = numpyro.sample("b1", dist.Normal(b1_0, tau_b))
    # Parametrização centrada: com dezenas de anos por município os efeitos são bem identificados
    # pelos dados, e a forma não centrada (z * tau) mistura mal.
    with numpyro.plate("municipios", n_mun):
        alfa = numpyro.sample("alfa", dist.Normal(alfa0, tau_a))
    media = alfa[mun] + tend * t + b1[uf] * spi + b2 * spi ** 2
    numpyro.sample("log_prod", dist.Normal(media, s), obs=log_prod)


def ajustar_safra(painel, **kw):
    p = painel
    return rodar_nuts(modelo_safra, jnp.asarray(p["mun"].to_numpy()), jnp.asarray(p["uf"].to_numpy()),
                      jnp.asarray((p["ano"] - p["ano"].mean()).to_numpy()), jnp.asarray(p["spi"].to_numpy()),
                      int(p["mun"].max()) + 1, int(p["uf"].max()) + 1, log_prod=jnp.asarray(p["log_prod"].to_numpy()), **kw)


def modelo_spi_enso(uf, enso, n_uf, spi=None):
    g0 = numpyro.sample("g0", dist.Normal(0, 1))
    tau_g = numpyro.sample("tau_g", dist.HalfNormal(0.5))
    s = numpyro.sample("s_spi", dist.HalfNormal(2))
    with numpyro.plate("ufs", n_uf):
        g = numpyro.sample("g", dist.Normal(g0, tau_g))
    numpyro.sample("spi", dist.Normal(g[uf] * enso, s), obs=spi)


def ajustar_spi_enso(painel, **kw):
    p = painel
    return rodar_nuts(modelo_spi_enso, jnp.asarray(p["uf"].to_numpy()), jnp.asarray(p["enso"].to_numpy()),
                      int(p["uf"].max()) + 1, spi=jnp.asarray(p["spi"].to_numpy()), **kw)


def efeito_enso_na_safra(b1, b2, g, s_spi, x: float) -> np.ndarray:
    """Variação percentual esperada da produtividade sob ENSO = x em relação a x = 0,
    integrando o SPI ~ N(g*x, s_spi): E[exp(b1*S + b2*S^2)] tem forma fechada para S normal."""
    def esp(m, sd):
        den = 1 - 2 * b2 * sd ** 2
        return np.exp((b1 * m + b2 * m ** 2 + 0.5 * b1 ** 2 * sd ** 2) / den) / np.sqrt(den)
    return 100 * (esp(g * x, s_spi) / esp(0.0 * g, s_spi) - 1)


# ================================================================== variantes para dados reais
# Diferem das versões de simulação porque o dado real não traz exposição nem chuva local por
# município, tem mudança de regime de notificação em 2013 e choques comuns a todos os municípios.
def modelo_frequencia_real(mun, ano, enso, pos2013, tend_pre, n, n_mun, n_anos):
    """Registros por município e ano hidrológico.
    log lambda = a0 + u_mun + a_enso * ENSO_ano + a_reg * [ano >= 2013] + a_tend * tend_pre_ano + w_ano
    tend_pre = décadas até 2013 (negativa antes, zero depois): absorve o crescimento do registro histórico.
    w_ano (choque comum do ano) impede que 35 anos de ENSO sejam tratados como milhares de observações."""
    a0 = numpyro.sample("a0", dist.Normal(-1, 2))
    a_enso = numpyro.sample("a_enso", dist.Normal(0, 1))
    a_reg = numpyro.sample("a_reg", dist.Normal(0, 2))
    a_tend = numpyro.sample("a_tend", dist.Normal(0, 2))
    tau_u = numpyro.sample("tau_mun", dist.HalfNormal(1.5))
    tau_w = numpyro.sample("tau_ano", dist.HalfNormal(1.5))
    phi = numpyro.sample("phi", dist.Gamma(2, 0.5))
    with numpyro.plate("municipios", n_mun):
        u = numpyro.sample("u", dist.Normal(0, tau_u))
    with numpyro.plate("anos", n_anos):
        zw = numpyro.sample("z_w", dist.Normal(0, 1))
    w = numpyro.deterministic("w", tau_w * zw)
    lam = jnp.exp(a0 + u[mun] + a_enso * enso[ano] + a_reg * pos2013[ano] + a_tend * tend_pre[ano] + w[ano])
    numpyro.sample("n", dist.NegativeBinomial2(lam, phi), obs=n)


def ajustar_frequencia_real(painel, enso_ano, pos2013, tend_pre, **kw):
    """painel: colunas mun (0..M-1), ano_idx (0..T-1), n. enso_ano, pos2013 e tend_pre: vetores de tamanho T."""
    return rodar_nuts(modelo_frequencia_real, jnp.asarray(painel["mun"].to_numpy()), jnp.asarray(painel["ano_idx"].to_numpy()),
                      jnp.asarray(enso_ano), jnp.asarray(pos2013, dtype=float), jnp.asarray(tend_pre, dtype=float),
                      jnp.asarray(painel["n"].to_numpy()), int(painel["mun"].max()) + 1, len(enso_ano), **kw)


def simular_ano_real(af: dict, sv: dict, x: float, p_valor: float, n_sim: int = 2000, seed: int = 0):
    """Preditiva de UM ano no regime atual de notificação (pós-2013) sob ENSO = x: sorteia o choque do ano,
    as contagens por município, quais registros informam valor e o prejuízo de cada um.
    Devolve (registros no estado, prejuízo informado no estado), cada um com n_sim valores."""
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(af["a0"]), n_sim)
    j = rng.integers(0, len(sv["m0"]), n_sim)
    M = af["u"].shape[1]
    w = rng.normal(0, af["tau_ano"][i])
    q = rng.normal(0, sv["tau_ano"][j])
    lam = np.exp(af["a0"][i, None] + af["a_reg"][i, None] + af["u"][i] + af["a_enso"][i, None] * x + w[:, None])
    phi = af["phi"][i, None]
    n = rng.negative_binomial(phi, phi / (phi + lam))
    k = rng.binomial(n, p_valor)
    mu = sv["m0"][j, None] + sv["m_enso"][j, None] * x + sv["v"][j] + q[:, None]
    sd = np.broadcast_to(sv["s"][j, None], (n_sim, M))
    tot = np.zeros((n_sim, M))
    for c in range(1, int(k.max()) + 1):
        m = k >= c
        tot[m] += np.exp(rng.normal(mu[m], sd[m]))
    return n.sum(1), tot.sum(1)


def modelo_severidade_real(mun, ano, enso, log_perda, n_mun, n_anos):
    """Prejuízo informado por registro (só registros com valor > 0).
    log L = m0 + m_enso * ENSO_ano + v_mun + q_ano + erro normal (lognormal, para a média existir;
    a cauda deve ser conferida nos resíduos e, se preciso, emendada com GPD)."""
    m0 = numpyro.sample("m0", dist.Normal(jnp.mean(log_perda), 3))
    m_enso = numpyro.sample("m_enso", dist.Normal(0, 1))
    tau_v = numpyro.sample("tau_mun", dist.HalfNormal(1.5))
    tau_q = numpyro.sample("tau_ano", dist.HalfNormal(1.5))
    s = numpyro.sample("s", dist.HalfNormal(3))
    with numpyro.plate("municipios", n_mun):
        zv = numpyro.sample("z_v", dist.Normal(0, 1))
    with numpyro.plate("anos", n_anos):
        zq = numpyro.sample("z_q", dist.Normal(0, 1))
    v = numpyro.deterministic("v", tau_v * zv)
    q = numpyro.deterministic("q", tau_q * zq)
    numpyro.sample("log_perda", dist.Normal(m0 + m_enso * enso[ano] + v[mun] + q[ano], s), obs=log_perda)


def ajustar_severidade_real(eventos, enso_ano, n_mun, **kw):
    """eventos: colunas mun, ano_idx, prejuizo (> 0)."""
    return rodar_nuts(modelo_severidade_real, jnp.asarray(eventos["mun"].to_numpy()), jnp.asarray(eventos["ano_idx"].to_numpy()),
                      jnp.asarray(enso_ano), jnp.asarray(np.log(eventos["prejuizo"].to_numpy())), n_mun, len(enso_ano), **kw)


def modelo_safra_uf(uf, t, enso, y, n_uf):
    """Segundo estágio do painel de safras: efeito UF x ano do log-rendimento (já sem o efeito fixo
    municipal) contra tendência quadrática por UF e ENSO, com inclinação do ENSO hierárquica por UF.
    Com menos de três UFs a dispersão entre UFs não é identificável: a priori dela fica bem mais estreita."""
    b0 = numpyro.sample("b0", dist.Normal(0, 0.2))
    tau_b = numpyro.sample("tau_b", dist.HalfNormal(0.1 if n_uf >= 3 else 0.02))
    with numpyro.plate("ufs", n_uf):
        g0 = numpyro.sample("g0", dist.Normal(0, 1))
        g1 = numpyro.sample("g1", dist.Normal(0, 1))
        g2 = numpyro.sample("g2", dist.Normal(0, 1))
        zb = numpyro.sample("z_b", dist.Normal(0, 1))
        s = numpyro.sample("s", dist.HalfNormal(0.3))
    b = numpyro.deterministic("b", b0 + tau_b * zb)
    numpyro.sample("y", dist.Normal(g0[uf] + g1[uf] * t + g2[uf] * t ** 2 + b[uf] * enso, s[uf]), obs=y)


def ajustar_safra_uf(tab, **kw):
    """tab: colunas uf_idx, t (ano padronizado), enso, y."""
    return rodar_nuts(modelo_safra_uf, jnp.asarray(tab["uf_idx"].to_numpy()), jnp.asarray(tab["t"].to_numpy()),
                      jnp.asarray(tab["enso"].to_numpy()), jnp.asarray(tab["y"].to_numpy()), int(tab["uf_idx"].max()) + 1, **kw)


def efeito_uf_ano(pam, cultura: str, ano_ini: int = 1990, min_anos: int = 30):
    """Primeiro estágio: log-rendimento por município, sem a média do município, agregado por UF e ano.
    Só entram municípios com pelo menos `min_anos` anos no período, para o painel ficar quase balanceado."""
    d = pam[(pam["cultura"] == cultura) & (pam["ano"] >= ano_ini)].copy()
    d["ly"] = np.log(d["rendimento_kg_ha"])
    d = d[d.groupby("cod_ibge")["ano"].transform("count") >= min_anos]
    d["ly_dm"] = d["ly"] - d.groupby("cod_ibge")["ly"].transform("mean")
    g = d.groupby(["uf", "ano"]).agg(y=("ly_dm", "mean"), n_mun=("cod_ibge", "nunique")).reset_index()
    return g, int(d["cod_ibge"].nunique())


# ================================================================== variantes com exposição (população) e dano material
# Usadas em scripts/17_perdas_exposicao.py. Diferem das "reais" acima em três pontos: a população do
# município entra como covariável na frequência e na severidade; a resposta da severidade é a perda
# total (danos materiais + prejuízos), que só o arquivo oficial do Atlas traz; e o erro da severidade
# é t de Student, para que registros discrepantes não dominem a média.
def modelo_frequencia_expo(mun, ano, lpop, enso, pos2013, tend_pre, n, n_mun, n_anos):
    """log lambda = a0 + a_pop * log(pop/pop_ref) + u_mun + a_enso * ENSO + a_reg * [ano >= 2013] + a_tend * tend_pre + w_ano.
    `lpop` é por célula município-ano. a_pop = 1 seria taxa proporcional à população."""
    a0 = numpyro.sample("a0", dist.Normal(-1, 2))
    a_pop = numpyro.sample("a_pop", dist.Normal(0.5, 1))
    a_enso = numpyro.sample("a_enso", dist.Normal(0, 1))
    a_reg = numpyro.sample("a_reg", dist.Normal(0, 2))
    a_tend = numpyro.sample("a_tend", dist.Normal(0, 2))
    tau_u = numpyro.sample("tau_mun", dist.HalfNormal(1.5))
    tau_w = numpyro.sample("tau_ano", dist.HalfNormal(1.5))
    phi = numpyro.sample("phi", dist.Gamma(2, 0.5))
    with numpyro.plate("municipios", n_mun):
        zu = numpyro.sample("z_u", dist.Normal(0, 1))
    with numpyro.plate("anos", n_anos):
        zw = numpyro.sample("z_w", dist.Normal(0, 1))
    u = numpyro.deterministic("u", tau_u * zu)
    w = numpyro.deterministic("w", tau_w * zw)
    lam = jnp.exp(a0 + a_pop * lpop + u[mun] + a_enso * enso[ano] + a_reg * pos2013[ano] + a_tend * tend_pre[ano] + w[ano])
    numpyro.sample("n", dist.NegativeBinomial2(lam, phi), obs=n)


def ajustar_frequencia_expo(painel, enso_ano, pos2013, tend_pre, **kw):
    """painel: colunas mun, ano_idx, lpop, n."""
    return rodar_nuts(modelo_frequencia_expo, jnp.asarray(painel["mun"].to_numpy()), jnp.asarray(painel["ano_idx"].to_numpy()),
                      jnp.asarray(painel["lpop"].to_numpy()), jnp.asarray(enso_ano), jnp.asarray(pos2013, dtype=float),
                      jnp.asarray(tend_pre, dtype=float), jnp.asarray(painel["n"].to_numpy()), int(painel["mun"].max()) + 1,
                      len(enso_ano), **kw)


def modelo_severidade_expo(mun, ano, lpop, enso, t_dec, log_perda, n_mun, n_anos):
    """log L = m0 + m_pop * log(pop/pop_ref) + m_enso * ENSO + m_t * t + v_mun + q_ano + erro t de Student.
    `t_dec` (décadas desde o meio do período) absorve o nível de preços e a mudança do que se registra:
    os valores entram como informados, sem deflacionar, porque a moeda do Atlas não está confirmada."""
    m0 = numpyro.sample("m0", dist.Normal(jnp.mean(log_perda), 3))
    m_pop = numpyro.sample("m_pop", dist.Normal(0, 1))
    m_enso = numpyro.sample("m_enso", dist.Normal(0, 1))
    m_t = numpyro.sample("m_t", dist.Normal(0, 2))
    tau_v = numpyro.sample("tau_mun", dist.HalfNormal(1.5))
    tau_q = numpyro.sample("tau_ano", dist.HalfNormal(1.5))
    s = numpyro.sample("s", dist.HalfNormal(3))
    nu = numpyro.sample("nu", dist.Gamma(2.0, 0.1))
    with numpyro.plate("municipios", n_mun):
        zv = numpyro.sample("z_v", dist.Normal(0, 1))
    with numpyro.plate("anos", n_anos):
        zq = numpyro.sample("z_q", dist.Normal(0, 1))
    v = numpyro.deterministic("v", tau_v * zv)
    q = numpyro.deterministic("q", tau_q * zq)
    media = m0 + m_pop * lpop + m_enso * enso[ano] + m_t * t_dec[ano] + v[mun] + q[ano]
    numpyro.sample("log_perda", dist.StudentT(nu, media, s), obs=log_perda)


def ajustar_severidade_expo(eventos, enso_ano, t_dec, n_mun, **kw):
    """eventos: colunas mun, ano_idx, lpop, perda (> 0)."""
    return rodar_nuts(modelo_severidade_expo, jnp.asarray(eventos["mun"].to_numpy()), jnp.asarray(eventos["ano_idx"].to_numpy()),
                      jnp.asarray(eventos["lpop"].to_numpy()), jnp.asarray(enso_ano), jnp.asarray(t_dec, dtype=float),
                      jnp.asarray(np.log(eventos["perda"].to_numpy())), n_mun, len(enso_ano), **kw)


# ================================================================== cauda das perdas: distribuição generalizada de Pareto
def modelo_cauda_gpd(z, lpop, z_teto=None):
    """Excedentes relativos acima do limiar u, z = (L - u) / u > 0, com distribuição generalizada de Pareto:
        z ~ GPD(escala = exp(s0 + s_pop * lpop), forma = xi).
    xi > 0 é cauda pesada; com xi >= 1 a média não existe, e com xi >= 0,5 a variância não existe. A escala
    cresce (ou não) com a população do município; a forma é comum.

    `z_teto`: teto do excedente relativo de cada registro (a perda não pode passar da exposição do
    município). Com ele a verossimilhança é a da GPD truncada à direita, f(z) / F(z_teto): o que se
    observa são perdas que só podiam ir até o teto."""
    xi = numpyro.sample("xi", dist.TruncatedNormal(0.5, 0.75, low=-0.5, high=3.0))
    s0 = numpyro.sample("s0", dist.Normal(0.0, 2.0))
    s_pop = numpyro.sample("s_pop", dist.Normal(0.0, 0.5))
    # O NumPyro instalado não traz a GPD: a log-densidade entra por `factor`. Com |xi| pequeno vale o
    # limite exponencial; fora do suporte (1 + xi z / escala <= 0) a densidade é zero.
    escala = jnp.exp(s0 + s_pop * lpop)
    perto_zero = jnp.abs(xi) < 1e-5
    xi_s = jnp.where(perto_zero, 1.0, xi)
    t = 1.0 + xi_s * z / escala
    lp = jnp.where(t > 0, -jnp.log(escala) - (1.0 + 1.0 / xi_s) * jnp.log(jnp.where(t > 0, t, 1.0)), -jnp.inf)
    numpyro.factor("veross", jnp.sum(jnp.where(perto_zero, -jnp.log(escala) - z / escala, lp)))
    if z_teto is not None:
        tt = 1.0 + xi_s * z_teto / escala
        F = jnp.where(perto_zero, 1 - jnp.exp(-z_teto / escala), 1 - jnp.where(tt > 0, tt, 1.0) ** (-1.0 / xi_s))
        F = jnp.where((tt > 0) | perto_zero, F, 1.0)             # xi < 0 com teto além do limite superior: sem truncamento
        numpyro.factor("truncamento", -jnp.sum(jnp.log(jnp.clip(F, 1e-12, 1.0))))


def ajustar_cauda_gpd(z, lpop, z_teto=None, **kw):
    return rodar_nuts(modelo_cauda_gpd, jnp.asarray(z), jnp.asarray(lpop), None if z_teto is None else jnp.asarray(z_teto),
                      inicial=dict(xi=0.5, s0=0.0, s_pop=0.0), **kw)


def gpd_acumulada(z, escala, xi):
    xi = np.where(np.abs(xi) < 1e-8, 1e-8, xi)
    return 1 - np.maximum(1 + xi * z / escala, 1e-300) ** (-1 / xi)


def gpd_quantil(p, escala, xi):
    """Quantil da GPD (locação zero) para probabilidade acumulada p; vale no limite xi -> 0."""
    xi = np.where(np.abs(xi) < 1e-8, 1e-8, xi)
    return escala / xi * ((1 - p) ** (-xi) - 1)


def gpd_sortear(rng, escala, xi, tamanho=None, z_teto=None):
    """Sorteia excedentes da GPD; com `z_teto`, da GPD truncada à direita nesse valor."""
    p = rng.random(tamanho if tamanho is not None else np.shape(escala))
    if z_teto is not None:
        p = p * gpd_acumulada(z_teto, escala, xi)
    return gpd_quantil(p, escala, xi)

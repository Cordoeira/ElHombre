"""Geradores de dados SINTÉTICOS com verdade conhecida.

Servem para o estudo de simulação (recuperação de parâmetros) e para testar o
pipeline de ponta a ponta. Nada que sai daqui é resultado empírico. A covariável
ENSO, quando usada, é a série real do ONI; os tamanhos de efeito são escolhidos
aqui e estão documentados em cada função.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import genextreme


def gev_maximos(x_enso: np.ndarray, n_est: int = 30, seed: int = 0, par: dict | None = None):
    """Máximos sazonais de chuva diária (mm) em n_est estações.
    mu_s(t) = mu_s + beta_s * x_t ; sigma_s ; xi comum.
    `par` substitui os valores ilustrativos por valores calibrados em dado real (calibracao_extremos.json)."""
    rng = np.random.default_rng(seed)
    elev = rng.uniform(0, 1.8, n_est)                       # km
    v = dict(mu0=62.0, g_mu=12.0, tau_mu=6.0, beta0=3.0, tau_beta=3.0,
             lsig0=np.log(18.0), tau_sig=0.15, xi=0.12)
    v.update(par or {})
    mu = v["mu0"] + v["g_mu"] * elev + rng.normal(0, v["tau_mu"], n_est)
    beta = rng.normal(v["beta0"], v["tau_beta"], n_est)
    sig = np.exp(rng.normal(v["lsig0"], v["tau_sig"], n_est))
    loc = mu[:, None] + beta[:, None] * x_enso[None, :]
    y = genextreme.rvs(c=-v["xi"], loc=loc, scale=sig[:, None], random_state=rng)
    return dict(y=y, elev=elev, x=x_enso, verdade=dict(v, mu=mu, beta=beta, sig=sig))


def nhmm_diario(x_enso: np.ndarray, n_dias: int = 120, n_est: int = 8, seed: int = 0, par: dict | None = None):
    """Chuva diária multissítio gerada por HMM não homogêneo de 3 estados
    (seco, chuva moderada, chuva organizada/intensa).
    P(z_t = j | z_{t-1} = i, x) proporcional a exp(a_ij + b_j * x)."""
    rng = np.random.default_rng(seed)
    K = 3
    a = np.log(np.array([[0.75, 0.20, 0.05], [0.30, 0.55, 0.15], [0.15, 0.40, 0.45]]))
    b = np.array([0.0, 0.25, 0.60])                         # efeito do ENSO no estado de destino
    p_base = np.array([0.08, 0.55, 0.92])
    media = np.array([2.0, 9.0, 28.0]); forma = np.array([0.7, 0.9, 1.3])
    if par:                                                  # valores calibrados em dado real
        a, b, p_base = np.array(par["a"]), np.array(par["b"]), np.array(par["p"])
        media, forma = np.array(par["media"]), np.array(par["forma"])
    p = np.clip(p_base[:, None] + rng.normal(0, 0.04, (K, n_est)), 0.02, 0.98)
    Y, Z = [], []
    for x in x_enso:
        lg = a + b[None, :] * x
        P = np.exp(lg) / np.exp(lg).sum(1, keepdims=True)
        z = np.empty(n_dias, int); z[0] = rng.choice(K, p=[0.6, 0.3, 0.1])
        for t in range(1, n_dias):
            z[t] = rng.choice(K, p=P[z[t - 1]])
        chove = rng.random((n_dias, n_est)) < p[z]
        qtd = rng.gamma(forma[z][:, None], (media / forma)[z][:, None], (n_dias, n_est))
        Y.append(np.where(chove, np.maximum(qtd, 0.1), 0.0)); Z.append(z)
    return dict(y=np.array(Y), z=np.array(Z), x=x_enso, verdade=dict(a=a, b=b, p=p, media=media, forma=forma))


def chuva_mensal(indice_mensal: np.ndarray, mes: np.ndarray, efeito: float = -0.18, seed: int = 0) -> np.ndarray:
    """Chuva mensal (mm) com ciclo anual e efeito multiplicativo do ENSO na média
    (efeito < 0: El Niño reduz a chuva; valor ilustrativo, não é estimativa regional)."""
    rng = np.random.default_rng(seed)
    clim = 110 + 95 * np.cos(2 * np.pi * (mes - 0.5) / 12)  # máximo em dez-jan, mínimo no inverno
    m = clim * np.exp(efeito * indice_mensal)
    ar = np.zeros(len(mes))                                  # persistência mensal (AR1) na anomalia
    for t in range(1, len(mes)):
        ar[t] = 0.35 * ar[t - 1] + rng.normal(0, 0.35)
    return rng.gamma(4.0, m * np.exp(ar) / 4.0)


def encostas(n_celulas: int = 4000, n_eventos: int = 160, seed: int = 0) -> pd.DataFrame:
    """Painel célula x evento de chuva com deslizamentos gerados por um processo físico
    (talude infinito com poropressão transiente) mais heterogeneidade não observada.

    Cada célula tem atributos estáticos observáveis (declividade, espessura de solo,
    cobertura, curvatura, bloco espacial) e parâmetros geotécnicos NÃO observáveis
    (coesão, atrito, condutividade), que variam em torno de médias por litologia.
    Cada evento tem intensidade, duração e chuva antecedente. A ruptura ocorre quando
    o fator de segurança mínimo do evento cai abaixo de 1."""
    rng = np.random.default_rng(seed)
    lado = int(np.sqrt(n_celulas))
    n_celulas = lado * lado
    ix, iy = np.meshgrid(np.arange(lado), np.arange(lado))
    bloco = (ix // (lado // 5)) * 5 + (iy // (lado // 5))    # 25 blocos espaciais
    campo = rng.normal(0, 1, (5, 5)).repeat(lado // 5, 0).repeat(lado // 5, 1)[:lado, :lado]
    decl = np.clip(28 + 9 * campo + rng.normal(0, 7, (lado, lado)), 3, 62)      # graus
    esp = np.clip(2.4 - 0.025 * decl + rng.normal(0, 0.35, (lado, lado)), 0.4, 4.0)  # m
    curv = rng.normal(0, 1, (lado, lado))                    # > 0 côncava (converge fluxo)
    lito = rng.integers(0, 3, (5, 5)).repeat(lado // 5, 0).repeat(lado // 5, 1)[:lado, :lado]
    urb = (rng.random((lado, lado)) < 0.25 + 0.1 * (campo > 0)).astype(int)
    coes = np.clip(np.array([7.0, 10.0, 13.0])[lito] - 3.0 * urb + rng.normal(0, 2.0, (lado, lado)), 1.0, None)  # kPa
    phi = np.radians(np.array([30.0, 33.0, 36.0])[lito] + rng.normal(0, 2.0, (lado, lado)))
    ks = np.exp(np.log(np.array([0.9, 0.5, 0.3])[lito]) + rng.normal(0, 0.4, (lado, lado)))  # m/dia
    # nenhuma encosta existente é instável a seco: eleva a coesão até FS seco >= 1,05 a 1,25
    gs_, b_ = 18.0, np.radians(decl)
    fs_min = rng.uniform(1.05, 1.25, (lado, lado))
    c_min = fs_min * gs_ * esp * np.sin(b_) * np.cos(b_) - gs_ * esp * np.cos(b_) ** 2 * np.tan(phi)
    coes = np.maximum(coes, c_min)

    dur = np.exp(rng.normal(np.log(18), 0.8, n_eventos)).clip(1, 120)           # h
    inten = np.exp(rng.normal(np.log(4.5), 0.9, n_eventos)) * (dur / 18) ** -0.45  # mm/h
    antec = rng.gamma(2.0, 30.0, n_eventos)                                      # mm em 15 dias
    ano = np.sort(rng.integers(2000, 2024, n_eventos))
    # variação espacial da chuva dentro do evento (núcleo convectivo)
    cx, cy = rng.uniform(0, lado, n_eventos), rng.uniform(0, lado, n_eventos)
    reg = []
    gw, gs = 9.81, 18.0                                       # kN/m3
    b = np.radians(decl)
    for e in range(n_eventos):
        dist2 = (ix - cx[e]) ** 2 + (iy - cy[e]) ** 2
        fator = 0.45 + 0.9 * np.exp(-dist2 / (2 * (0.35 * lado) ** 2))
        i_loc = inten[e] * fator
        total = i_loc * dur[e]                                # mm
        # saturação relativa m = h_w / espessura: recarga limitada por Ks, drenagem lateral, convergência
        infil = np.minimum(i_loc * 24 / 1000, ks) * dur[e] / 24          # m infiltrados
        m_sat = np.clip((0.0035 * antec[e] + infil / 0.30) / esp * (1 + 0.25 * curv) * np.exp(-0.012 * dur[e] * ks), 0, 1)
        fs = (coes + (gs - m_sat * gw) * esp * np.cos(b) ** 2 * np.tan(phi)) / (gs * esp * np.sin(b) * np.cos(b))
        y = (fs + rng.normal(0, 0.05, fs.shape) < 1.0).astype(int)
        reg.append(pd.DataFrame(dict(evento=e, ano=ano[e], celula=np.arange(n_celulas), bloco=bloco.ravel(),
                                     declividade=decl.ravel(), espessura=esp.ravel(), curvatura=curv.ravel(),
                                     litologia=lito.ravel(), urbano=urb.ravel(),
                                     intensidade=i_loc.ravel(), duracao=dur[e], total=total.ravel(),
                                     antecedente=antec[e], desliza=y.ravel())))
    return pd.concat(reg, ignore_index=True)


def perdas_municipais(x_enso: np.ndarray, anos: np.ndarray, n_mun: int = 92, seed: int = 0, par: dict | None = None):
    """Registros anuais de desastres hidrológicos por município, no formato do S2iD/Atlas:
    número de eventos (binomial negativa) e perda por evento (lognormal).
    Frequência depende do extremo de chuva local e do ENSO; severidade, da exposição."""
    rng = np.random.default_rng(seed)
    v = dict(a0=-0.9, a_chuva=0.55, a_enso=0.20, tau_mun=0.5, phi=2.5,
             m0=13.2, m_expo=0.75, m_chuva=0.35, s=1.25)
    v.update(par or {})                                      # valores calibrados em dado real
    lpop = rng.normal(10.6, 1.2, n_mun)                      # log população
    expo = (lpop - lpop.mean()) / lpop.std()
    u = rng.normal(0, v["tau_mun"], n_mun)
    T = len(anos)
    chuva = 0.25 * x_enso[None, :] + rng.normal(0, 1, (n_mun, T))   # extremo local padronizado (ex.: Rx1day)
    lam = np.exp(v["a0"] + v["a_chuva"] * chuva + v["a_enso"] * x_enso[None, :] + u[:, None])
    n = rng.negative_binomial(v["phi"], v["phi"] / (v["phi"] + lam))
    reg = []
    for i in range(n_mun):
        for t in range(T):
            for _ in range(n[i, t]):
                perda = np.exp(rng.normal(v["m0"] + v["m_expo"] * expo[i] + v["m_chuva"] * chuva[i, t], v["s"]))
                reg.append((i, anos[t], perda))
    eventos = pd.DataFrame(reg, columns=["mun", "ano", "perda"])
    painel = pd.DataFrame(dict(mun=np.repeat(np.arange(n_mun), T), ano=np.tile(anos, n_mun),
                               n=n.ravel(), chuva=chuva.ravel(), enso=np.tile(x_enso, n_mun),
                               expo=np.repeat(expo, T)))
    return dict(painel=painel, eventos=eventos, verdade=dict(v, u=u))


def safras(x_enso: np.ndarray, anos: np.ndarray, n_mun: int = 150, n_uf: int = 4, seed: int = 0):
    """Painel município x ano de produtividade (t/ha), no formato da PAM/IBGE.
    log y = tendência tecnológica + b1_uf*SPI + b2*SPI^2 + efeito do município + ruído.
    O SPI local da fase crítica depende do ENSO com sinal que varia por UF."""
    rng = np.random.default_rng(seed)
    v = dict(b1=np.array([0.10, 0.07, 0.13, 0.05]), b2=-0.045, tend=0.018, s=0.10,
             g_enso=np.array([-0.35, -0.10, 0.15, -0.25]))
    uf = rng.integers(0, n_uf, n_mun)
    base = rng.normal(1.0, 0.15, n_mun)
    T = len(anos)
    spi = v["g_enso"][uf][:, None] * x_enso[None, :] + rng.normal(0, 0.95, (n_mun, T))
    ly = (base[:, None] + v["tend"] * (anos - anos[0])[None, :] + v["b1"][uf][:, None] * spi
          + v["b2"] * spi ** 2 + rng.normal(0, v["s"], (n_mun, T)))
    df = pd.DataFrame(dict(mun=np.repeat(np.arange(n_mun), T), uf=np.repeat(uf, T), ano=np.tile(anos, n_mun),
                           spi=spi.ravel(), enso=np.tile(x_enso, n_mun), log_prod=ly.ravel()))
    return dict(painel=df, verdade=v)

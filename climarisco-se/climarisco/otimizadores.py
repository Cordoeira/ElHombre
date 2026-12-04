"""Otimizadores que o optax instalado não traz, para o comparativo de treino das redes.

`soap()` reimplementa em JAX o SOAP (Vyas et al., 2024, "SOAP: Improving and Stabilizing Shampoo
using Adam"), seguindo passo a passo a implementação oficial em PyTorch (nikhilvyas/SOAP,
`soap.py`, lida em 01/12/2026). É o Adam rodado na base dos autovetores do pré-condicionador do
Shampoo. Para cada matriz de pesos W, com gradiente G:
  L <- b L + (1-b) G G^T,  R <- b R + (1-b) G^T G     (a cada passo, depois da atualização de W)
  G' = QL^T G QR                                       (gradiente na base rodada)
  M <- b1 M + (1-b1) G',  V <- b2 V + (1-b2) G'^2      (os dois momentos ficam na base rodada)
  W <- W - lr sqrt(1-b2^t)/(1-b1^t) QL [M/(sqrt(V)+eps)] QR^T
A cada `frequencia` passos a base é renovada por uma iteração de potência seguida de QR; M é
levado à base nova e V é só reordenado pela ordem dos autovalores estimados. A primeira chamada
só monta L, R e a base (autovetores exatos) e não altera os pesos, para que o gradiente nunca seja
projetado numa base construída com ele mesmo. Vetores (vieses) recebem Adam simples.

Diferenças em relação ao original: sem decaimento de pesos, sem `merge_dims` e sem limite de
dimensão, que não se aplicam a uma rede densa pequena.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax


class EstadoSoap(NamedTuple):
    chamadas: jnp.ndarray       # quantas vezes update() já rodou
    passo: jnp.ndarray          # passos com atualização de pesos (a primeira chamada não conta)
    m: optax.Params             # primeiro momento, na base rodada
    v: optax.Params             # segundo momento, na base rodada
    fatores: tuple              # por folha: (L, R) ou ()
    bases: tuple                # por folha: (QL, QR) ou ()


def _autovetores(a):
    """Autovetores em ordem decrescente de autovalor."""
    _, q = jnp.linalg.eigh(a + 1e-30 * jnp.eye(a.shape[0], dtype=a.dtype))
    return q[:, ::-1]


def _renovar(gg, q, v, eixo):
    """Uma iteração de potência + QR; reordena V ao longo do eixo pela estimativa dos autovalores."""
    ordem = jnp.argsort(-jnp.diag(q.T @ gg @ q))
    q_novo, _ = jnp.linalg.qr(gg @ q[:, ordem])
    return q_novo, jnp.take(v, ordem, axis=eixo)


def soap(taxa, b1: float = 0.95, b2: float = 0.95, eps: float = 1e-8, frequencia: int = 10) -> optax.GradientTransformation:
    """`taxa`: número ou função do passo (agenda do optax)."""
    agenda = taxa if callable(taxa) else (lambda _: taxa)

    def init(params):
        folhas = jax.tree_util.tree_leaves(params)
        fat = tuple((jnp.zeros((f.shape[0],) * 2, f.dtype), jnp.zeros((f.shape[1],) * 2, f.dtype)) if f.ndim == 2 else () for f in folhas)
        bas = tuple((jnp.eye(f.shape[0], dtype=f.dtype), jnp.eye(f.shape[1], dtype=f.dtype)) if f.ndim == 2 else () for f in folhas)
        zeros = jax.tree_util.tree_map(jnp.zeros_like, params)
        return EstadoSoap(jnp.zeros([], jnp.int32), jnp.zeros([], jnp.int32), zeros, zeros, fat, bas)

    def update(grads, estado, params=None):
        del params
        folhas, arvore = jax.tree_util.tree_flatten(grads)
        ms, vs = jax.tree_util.tree_leaves(estado.m), jax.tree_util.tree_leaves(estado.v)
        primeira = estado.chamadas == 0
        passo = jnp.where(primeira, estado.passo, estado.passo + 1)
        t = passo.astype(folhas[0].dtype)
        tam = agenda(passo) * jnp.sqrt(1 - b2 ** t) / jnp.maximum(1 - b1 ** t, 1e-30)
        renova = (~primeira) & (passo % frequencia == 0)
        ups, nm, nv, nfat, nbas = [], [], [], [], []
        for g, m, v, fat, bas in zip(folhas, ms, vs, estado.fatores, estado.bases):
            if g.ndim != 2:                                 # vetor: Adam simples (pulando a primeira chamada)
                m2 = jnp.where(primeira, m, b1 * m + (1 - b1) * g)
                v2 = jnp.where(primeira, v, b2 * v + (1 - b2) * g * g)
                ups.append(jnp.where(primeira, 0.0, -tam * m2 / (jnp.sqrt(v2) + eps)))
                nm.append(m2); nv.append(v2); nfat.append(()); nbas.append(())
                continue
            (L, R), (QL, QR) = fat, bas
            # passo de Adam na base atual, construída só com gradientes anteriores
            gp = QL.T @ g @ QR
            m2 = jnp.where(primeira, m, b1 * m + (1 - b1) * gp)
            v2 = jnp.where(primeira, v, b2 * v + (1 - b2) * gp * gp)
            ups.append(jnp.where(primeira, 0.0, -tam * (QL @ (m2 / (jnp.sqrt(v2) + eps)) @ QR.T)))
            # pré-condicionador: momento volta ao espaço original, L e R recebem o gradiente atual,
            # a base é montada (primeira chamada) ou renovada, e o momento entra na base nova
            m_orig = QL @ m2 @ QR.T
            L2, R2 = b2 * L + (1 - b2) * g @ g.T, b2 * R + (1 - b2) * g.T @ g

            def montar(_):
                return _autovetores(L2), _autovetores(R2), v2

            def manter_ou_renovar(_):
                def renovar(_):
                    ql, va = _renovar(L2, QL, v2, 0)
                    qr, vb = _renovar(R2, QR, va, 1)
                    return ql, qr, vb
                return jax.lax.cond(renova, renovar, lambda _: (QL, QR, v2), None)

            QL2, QR2, v3 = jax.lax.cond(primeira, montar, manter_ou_renovar, None)
            nm.append(jnp.where(primeira, m2, QL2.T @ m_orig @ QR2)); nv.append(v3)
            nfat.append((L2, R2)); nbas.append((QL2, QR2))
        refaz = lambda xs: jax.tree_util.tree_unflatten(arvore, xs)  # noqa: E731
        return refaz(ups), EstadoSoap(estado.chamadas + 1, passo, refaz(nm), refaz(nv), tuple(nfat), tuple(nbas))

    return optax.GradientTransformation(init, update)

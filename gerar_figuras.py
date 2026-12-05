"""Figuras da secao de resultados e validacao (um PDF por figura), a partir dos arquivos de outputs/hough_bracol/.

Uso (na raiz do repositorio):
  python -P src/gerar_figuras.py
  python -P src/gerar_figuras.py --pasta outputs/hough_bracol --saida outputs/figuras

Le: predicoes_teste.csv, cv_oof.csv, teste_intervalos_confianca.csv, resultados_teste.json (passo 1) e
doencas_predicoes_teste.csv, doencas_cv_oof.csv, doencas_teste.json (passo 2). Nao treina nem pontua nada: so desenha o
que ja foi gravado. Os PDFs saem com texto editavel (fonte embutida como TrueType), para abrir no Canva ou no Illustrator.

Figuras:
  01_matriz_confusao_passo1    saudavel ou doenca: teste e fora da dobra
  02_metricas_passo1           acerto, doencas achadas, saudaveis certas e F1, com IC 95% no teste
  03_probabilidades_passo1     P(doenca) de cada folha do teste, por classe real
  04_roc_passo1                curva ROC: teste e fora da dobra
  05_ap_por_doenca             precisao media por doenca: arvores, ConvNeXt-Tiny e a fusao
  06_f1_por_doenca             F1 por doenca (limiares da fusao): teste com IC 95% e fora da dobra
  07_matrizes_por_doenca       uma matriz de confusao 2x2 por doenca (fusao, teste)
  08_precisao_revocacao        curvas precisao x revocacao por doenca, com o ponto do limiar escolhido
  09_acerto_exato              acerto do conjunto exato de doencas, por numero de doencas da folha
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_curve

DOENCAS = ["miner", "rust", "phoma", "cercospora"]
NOMES = {"miner": "Bicho-mineiro", "rust": "Ferrugem", "phoma": "Phoma", "cercospora": "Cercosporiose"}
LIMITE_INCERTO = 0.60
SEED = 42
B_BOOTSTRAP = 2000

# ---------------------------------------------------------------- paleta (verde escuro do poster + neutros)
VERDE_ESCURO = "#2C5A3C"
VERDE_MEDIO = "#6B9477"
VERDE_CLARO = "#B4CDB9"
VERDE_FUNDO = "#F3F6F3"
GRAFITE = "#2E3A33"  # texto
CINZA = "#7A857E"
CINZA_CLARO = "#D5DBD7"
BRONZE = "#A8692B"  # unico acento quente: erros e pontos de destaque
CMAP_VERDE = LinearSegmentedColormap.from_list("verde_poster", [VERDE_FUNDO, VERDE_CLARO, VERDE_ESCURO])


def configurar_estilo():
    instaladas = {f.name for f in font_manager.fontManager.ttflist}
    familia = next((f for f in ("Poppins", "Calibri", "Carlito", "Arial", "Liberation Sans", "DejaVu Sans")
                    if f in instaladas), "DejaVu Sans")
    plt.rcParams.update({
        "font.family": familia, "font.size": 13, "axes.titlesize": 14, "axes.titleweight": "bold",
        "axes.labelsize": 13, "axes.edgecolor": GRAFITE, "axes.labelcolor": GRAFITE, "text.color": GRAFITE,
        "xtick.color": GRAFITE, "ytick.color": GRAFITE, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": CINZA_CLARO, "grid.linewidth": 0.7, "axes.axisbelow": True,
        "legend.frameon": False, "legend.fontsize": 12, "figure.dpi": 100, "savefig.bbox": "tight",
        "pdf.fonttype": 42, "ps.fonttype": 42,  # texto editavel no PDF
    })


def salvar(fig, saida, nome):
    arq = Path(saida) / f"{nome}.pdf"
    fig.savefig(arq)
    plt.close(fig)
    print(f"gravado: {arq}")


# ---------------------------------------------------------------- leitura
def ler(pasta):
    pasta = Path(pasta)
    faltam = [a for a in ("predicoes_teste.csv", "cv_oof.csv", "teste_intervalos_confianca.csv", "resultados_teste.json",
                          "doencas_predicoes_teste.csv", "doencas_cv_oof.csv", "doencas_teste.json")
              if not (pasta / a).exists()]
    if faltam:
        raise SystemExit(f"faltam arquivos em {pasta}: {', '.join(faltam)}")
    return {
        "pred1": pd.read_csv(pasta / "predicoes_teste.csv"), "oof1": pd.read_csv(pasta / "cv_oof.csv"),
        "ic1": pd.read_csv(pasta / "teste_intervalos_confianca.csv", index_col=0),
        "pred2": pd.read_csv(pasta / "doencas_predicoes_teste.csv"), "oof2": pd.read_csv(pasta / "doencas_cv_oof.csv"),
        "res1": json.loads((pasta / "resultados_teste.json").read_text(encoding="utf-8")),
        "res2": json.loads((pasta / "doencas_teste.json").read_text(encoding="utf-8")),
    }


# ---------------------------------------------------------------- metricas
def matriz_binaria(y, pred):
    y, pred = np.asarray(y, bool), np.asarray(pred, bool)
    return np.array([[(~y & ~pred).sum(), (~y & pred).sum()], [(y & ~pred).sum(), (y & pred).sum()]])


def metricas_binarias(y, pred):
    (tn, fp), (fn, tp) = matriz_binaria(y, pred)
    div = lambda a, b: a / b if b else float("nan")
    return {"Acerto": div(tp + tn, tp + tn + fp + fn), "Doenças achadas": div(tp, tp + fn),
            "Saudáveis certas": div(tn, tn + fp), "F1": div(2 * tp, 2 * tp + fp + fn)}


def f1_por_coluna(y, pred):
    """F1 de cada coluna (doenca) de y e pred (n, k) booleanos."""
    y, pred = np.asarray(y, bool), np.asarray(pred, bool)
    tp, fp, fn = (y & pred).sum(0), (~y & pred).sum(0), (y & ~pred).sum(0)
    return np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros(y.shape[1]), where=(2 * tp + fp + fn) > 0)


def bootstrap_f1(y, pred, grupos, b=B_BOOTSTRAP, seed=SEED):
    """IC 95% do F1 de cada doenca e do F1 macro, reamostrando grupos (quase-copias ficam juntas)."""
    rng = np.random.default_rng(seed)
    unicos = np.unique(grupos)
    por_grupo = [np.flatnonzero(grupos == g) for g in unicos]
    amostras = []
    for _ in range(b):
        i = np.concatenate([por_grupo[k] for k in rng.integers(0, len(unicos), len(unicos))])
        f = f1_por_coluna(y[i], pred[i])
        amostras.append(np.r_[f, f.mean()])
    return np.percentile(np.array(amostras), [2.5, 97.5], axis=0)  # (2, k + 1)


def dados_passo2(df, limiares):
    """y (n, 4), as probabilidades de cada modelo (n, 4) e as previsoes da fusao pelos limiares."""
    y = df[[f"y_{d}" for d in DOENCAS]].to_numpy(int)
    probs = {"Árvores": df[[f"p_arvores_{d}" for d in DOENCAS]].to_numpy(float),
             "ConvNeXt-Tiny": df[[f"p_convnext_{d}" for d in DOENCAS]].to_numpy(float),
             "Fusão": df[[f"p_{d}" for d in DOENCAS]].to_numpy(float)}
    pred = probs["Fusão"] >= np.array([limiares[d] for d in DOENCAS])
    return y, probs, pred


# ---------------------------------------------------------------- desenho
def desenhar_matriz(ax, cm, rotulos, titulo=None):
    cm = np.asarray(cm)
    pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    ax.imshow(pct, cmap=CMAP_VERDE, vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n({pct[i, j]:.0%})", ha="center", va="center", fontweight="bold",
                    color="white" if pct[i, j] > 0.5 else GRAFITE)
    ax.set_xticks([0, 1], rotulos)
    ax.set_yticks([0, 1], rotulos, rotation=90, va="center")
    ax.set_xlabel("Previsto")
    ax.set_ylabel("Real")
    ax.grid(False)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    if titulo:
        ax.set_title(titulo)


def fig_matriz_passo1(d, saida):
    rot = ["Saudável", "Doença"]
    te, oof = d["pred1"], d["oof1"]
    fig, eixos = plt.subplots(1, 2, figsize=(9.5, 4.6))
    for ax, df, titulo in ((eixos[0], te, f"Teste ({len(te)} folhas)"),
                           (eixos[1], oof, f"Fora da dobra ({len(oof)} folhas)")):
        desenhar_matriz(ax, matriz_binaria(df["classe"] != "healthy", df["p_disease"] >= 0.5), rot, titulo)
    fig.tight_layout()
    salvar(fig, saida, "01_matriz_confusao_passo1")


def fig_metricas_passo1(d, saida):
    te, oof, ic = d["pred1"], d["oof1"], d["ic1"]
    m_te = metricas_binarias(te["classe"] != "healthy", te["p_disease"] >= 0.5)
    m_oof = metricas_binarias(oof["classe"] != "healthy", oof["p_disease"] >= 0.5)
    linha_ic = {"Acerto": "acuracia", "Doenças achadas": "sensibilidade", "Saudáveis certas": "especificidade", "F1": "f1"}
    nomes = list(linha_ic)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for k, nome in enumerate(nomes):
        y = len(nomes) - 1 - k
        est, lo, hi = (ic.loc[linha_ic[nome], c] for c in ("estimativa", "IC95_inf", "IC95_sup"))
        ax.errorbar(est, y + 0.13, xerr=[[est - lo], [hi - est]], fmt="o", color=VERDE_ESCURO, ms=9, capsize=4, lw=2)
        ax.text(min(hi, 1.0) + 0.002, y + 0.13, f"{est:.1%}", va="center", fontsize=11, color=VERDE_ESCURO,
                fontweight="bold")
        ax.plot(m_oof[nome], y - 0.17, "D", color=CINZA, ms=7)
    ax.set_yticks(range(len(nomes)), nomes[::-1])
    baixo = min(ic["IC95_inf"].min(), min(m_oof.values())) - 0.02
    ax.set_xlim(baixo, 1.02)
    ax.set_xticks(np.arange(np.ceil(baixo * 100) / 100, 1.0001, 0.01))  # nada acima de 100%
    ax.set_xlabel("Valor da métrica")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Line2D([], [], marker="o", color=VERDE_ESCURO, ls="-", ms=9, label="Teste (IC 95%)"),
                       Line2D([], [], marker="D", color=CINZA, ls="", ms=7, label="Fora da dobra")],
              loc="lower left", ncol=2, bbox_to_anchor=(0, 1.0))
    fig.tight_layout()
    salvar(fig, saida, "02_metricas_passo1")


def fig_probabilidades_passo1(d, saida):
    te = d["pred1"]
    y, p = (te["classe"] != "healthy").to_numpy(), te["p_disease"].to_numpy()
    erro = (p >= 0.5) != y
    rng = np.random.default_rng(SEED)
    fig, ax = plt.subplots(figsize=(6.2, 5))
    ax.axhspan(1 - LIMITE_INCERTO, LIMITE_INCERTO, color=CINZA_CLARO, alpha=0.55, lw=0)
    ax.axhline(0.5, color=CINZA, lw=1, ls="--")
    for k, (cond, cor) in enumerate(((~y, CINZA), (y, VERDE_ESCURO))):
        x = k + rng.uniform(-0.2, 0.2, int(cond.sum()))
        ax.scatter(x, p[cond], s=34, color=cor, alpha=0.8, lw=0, zorder=3)
        ax.scatter(x[erro[cond]], p[cond][erro[cond]], s=150, facecolor="none", edgecolor=BRONZE, lw=2.2, zorder=4)
    ax.set_xticks([0, 1], [f"Saudável\n(n = {int((~y).sum())})", f"Doença\n(n = {int(y.sum())})"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(-0.04, 1.04)
    ax.set_xlabel("Classe real")
    ax.set_ylabel("P(doença) prevista")
    ax.grid(axis="x", visible=False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=CINZA_CLARO, alpha=0.55, label="Faixa “incerto” (40–60%)"),
                       Line2D([], [], marker="o", ls="", mfc="none", mec=BRONZE, mew=2.2, ms=11, label="Folha errada")],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1, fontsize=11)
    fig.tight_layout()
    salvar(fig, saida, "03_probabilidades_passo1")


def fig_roc_passo1(d, saida):
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.plot([0, 1], [0, 1], color=CINZA_CLARO, ls="--", lw=1.5)
    for df, nome, cor, lw in ((d["oof1"], "Fora da dobra", VERDE_MEDIO, 2.2), (d["pred1"], "Teste", VERDE_ESCURO, 2.8)):
        fpr, tpr, _ = roc_curve(df["classe"] != "healthy", df["p_disease"])
        ax.plot(fpr, tpr, color=cor, lw=lw, label=f"{nome} (AUC = {auc(fpr, tpr):.3f})")
    ax.set_xlim(-0.01, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Taxa de falsos positivos")
    ax.set_ylabel("Taxa de verdadeiros positivos")
    ax.legend(loc="lower right")
    fig.tight_layout()
    salvar(fig, saida, "04_roc_passo1")


ESTILO_MODELO = {"Árvores": ("s", CINZA), "ConvNeXt-Tiny": ("^", VERDE_MEDIO), "Fusão": ("o", VERDE_ESCURO)}


def fig_ap_por_doenca(d, saida):
    y, probs, _ = dados_passo2(d["pred2"], d["res2"]["limiares"])
    ap = {m: [average_precision_score(y[:, j], p[:, j]) for j in range(4)] for m, p in probs.items()}
    linhas = [NOMES[x] for x in DOENCAS] + ["Média"]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for i, nome in enumerate(linhas):
        v = [ap[m][i] if i < 4 else np.mean(ap[m]) for m in probs]
        yy = len(linhas) - 1 - i
        ax.plot([min(v), max(v)], [yy, yy], color=CINZA_CLARO, lw=3, zorder=1)
    for m, (marca, cor) in ESTILO_MODELO.items():
        v = ap[m] + [np.mean(ap[m])]
        ax.scatter(v, range(len(linhas) - 1, -1, -1), marker=marca, s=110 if m == "Fusão" else 80, color=cor, zorder=3,
                   label="Árvores + ConvNeXt-Tiny" if m == "Fusão" else m, lw=0)
    ax.set_yticks(range(len(linhas)), linhas[::-1])
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.set_xlabel("Precisão média (AP)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", ncol=3, bbox_to_anchor=(0, 1.0), columnspacing=1.2, handletextpad=0.3)
    fig.tight_layout()
    salvar(fig, saida, "05_ap_por_doenca")


def fig_f1_por_doenca(d, saida):
    lim = d["res2"]["limiares"]
    y_te, _, pred_te = dados_passo2(d["pred2"], lim)
    y_oof, _, pred_oof = dados_passo2(d["oof2"], lim)
    grupos = d["pred2"].merge(d["pred1"][["id", "grupo"]], on="id", how="left")["grupo"]
    grupos = np.where(grupos.isna(), d["pred2"]["id"], grupos)
    f_te, f_oof = f1_por_coluna(y_te, pred_te), f1_por_coluna(y_oof, pred_oof)
    f_te, f_oof = np.r_[f_te, f_te.mean()], np.r_[f_oof, f_oof.mean()]
    ic = bootstrap_f1(y_te, pred_te, grupos)
    rotulos = [NOMES[x] for x in DOENCAS] + ["Macro"]
    x, w = np.arange(len(rotulos)), 0.36
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(x - w / 2, f_te, w, color=VERDE_ESCURO, label="Teste (IC 95%)", zorder=3)
    ax.errorbar(x - w / 2, f_te, yerr=[f_te - ic[0], ic[1] - f_te], fmt="none", ecolor=GRAFITE, capsize=4, lw=1.5, zorder=4)
    ax.bar(x + w / 2, f_oof, w, color=VERDE_CLARO, label="Fora da dobra", zorder=3)
    for xi, v, hi in zip(x - w / 2, f_te, ic[1]):
        ax.text(xi, hi + 0.015, f"{v:.2f}", ha="center", fontsize=11, fontweight="bold", color=VERDE_ESCURO)
    for xi, v in zip(x + w / 2, f_oof):
        ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", fontsize=11, color=CINZA)
    ax.set_xticks(x, rotulos)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("F1")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", ncol=2, bbox_to_anchor=(0, 1.0))
    fig.tight_layout()
    salvar(fig, saida, "06_f1_por_doenca")


def fig_matrizes_por_doenca(d, saida):
    y, _, pred = dados_passo2(d["pred2"], d["res2"]["limiares"])
    fig, eixos = plt.subplots(1, 4, figsize=(16, 4.6))
    for j, (ax, doenca) in enumerate(zip(eixos, DOENCAS)):
        desenhar_matriz(ax, matriz_binaria(y[:, j], pred[:, j]), ["Ausente", "Presente"], NOMES[doenca])
        if j:
            ax.set_ylabel("")
    fig.tight_layout()
    salvar(fig, saida, "07_matrizes_por_doenca")


def fig_precisao_revocacao(d, saida):
    lim = d["res2"]["limiares"]
    y, probs, pred = dados_passo2(d["pred2"], lim)
    fig, eixos = plt.subplots(2, 2, figsize=(9.5, 8), sharex=True, sharey=True)
    estilo = {"Árvores": (CINZA, 1.8), "ConvNeXt-Tiny": (VERDE_MEDIO, 2.0), "Fusão": (VERDE_ESCURO, 3.0)}
    for j, (ax, doenca) in enumerate(zip(eixos.ravel(), DOENCAS)):
        for m, (cor, lw) in estilo.items():
            prec, rev, _ = precision_recall_curve(y[:, j], probs[m][:, j])
            ax.plot(rev, prec, color=cor, lw=lw)
        tp, fp, fn = (y[:, j] & pred[:, j]).sum(), (~y[:, j].astype(bool) & pred[:, j]).sum(), \
            (y[:, j] & ~pred[:, j]).sum()
        ax.scatter([tp / (tp + fn)], [tp / (tp + fp) if tp + fp else 0], s=120, color=BRONZE, zorder=5,
                   edgecolor="white", lw=1.5)
        ax.set_title(f"{NOMES[doenca]} ({int(y[:, j].sum())} folhas)")
        ax.set_xlim(0, 1.01)
        ax.set_ylim(0, 1.04)
        if j % 2 == 0:
            ax.set_ylabel("Precisão")
        if j >= 2:
            ax.set_xlabel("Revocação")
    fig.legend(handles=[Line2D([], [], color=estilo["Árvores"][0], lw=2, label="Árvores"),
                        Line2D([], [], color=estilo["ConvNeXt-Tiny"][0], lw=2, label="ConvNeXt-Tiny"),
                        Line2D([], [], color=estilo["Fusão"][0], lw=3, label="Fusão"),
                        Line2D([], [], marker="o", ls="", color=BRONZE, ms=10, label="Limiar escolhido")],
               loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    salvar(fig, saida, "08_precisao_revocacao")


def fig_acerto_exato(d, saida):
    y, _, pred = dados_passo2(d["pred2"], d["res2"]["limiares"])
    n_doencas = y.sum(1)
    exato = (pred == y.astype(bool)).all(1)
    grupos = [("1 doença", n_doencas == 1), ("2 ou mais", n_doencas >= 2), ("Todas as folhas", n_doencas >= 1)]
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    for k, (nome, m) in enumerate(grupos):
        v = exato[m].mean()
        ax.bar(k, v, 0.55, color=VERDE_ESCURO if k == 2 else VERDE_MEDIO, zorder=3)
        ax.text(k, v + 0.02, f"{v:.0%}", ha="center", fontweight="bold", color=VERDE_ESCURO)
        ax.text(k, 0.03, f"n = {int(m.sum())}", ha="center", color="white", fontsize=11)
    ax.set_xticks(range(3), [g[0] for g in grupos])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Conjunto exato de doenças certo")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Doenças reais da folha")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    salvar(fig, saida, "09_acerto_exato")


# ---------------------------------------------------------------- conferencia com os json
def conferir(d):
    """Imprime os numeros recalculados ao lado dos que estao nos json (para ver que os arquivos batem)."""
    r1, r2 = d["res1"]["teste"], d["res2"]
    te = d["pred1"]
    (tn, fp), (fn, tp) = matriz_binaria(te["classe"] != "healthy", te["p_disease"] >= 0.5)
    print(f"passo 1 (teste): vp/fn/fp/vn recalculado {tp}/{fn}/{fp}/{tn} | json {r1['vp']}/{r1['fn']}/{r1['fp']}/{r1['vn']}")
    y, probs, pred = dados_passo2(d["pred2"], r2["limiares"])
    mais_provavel = y[np.arange(len(y)), probs["Fusão"].argmax(1)].astype(bool).mean()
    print(f"passo 2 (teste): F1 macro {f1_por_coluna(y, pred).mean():.4f} (json {r2['f1_macro']:.4f}) | acerto exato "
          f"{(pred == y.astype(bool)).all(1).mean():.4f} (json {r2['acerto_exato']:.4f}) | mais provavel "
          f"{mais_provavel:.4f} (json {r2['acerto_mais_provavel']:.4f})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pasta", default="outputs/hough_bracol", help="onde estao os csv e json dos resultados")
    ap.add_argument("--saida", default="outputs/figuras", help="onde gravar os PDFs")
    args = ap.parse_args(argv)
    configurar_estilo()
    d = ler(args.pasta)
    Path(args.saida).mkdir(parents=True, exist_ok=True)
    conferir(d)
    for fig in (fig_matriz_passo1, fig_metricas_passo1, fig_probabilidades_passo1, fig_roc_passo1, fig_ap_por_doenca,
                fig_f1_por_doenca, fig_matrizes_por_doenca, fig_precisao_revocacao, fig_acerto_exato):
        fig(d, args.saida)


if __name__ == "__main__":
    main()

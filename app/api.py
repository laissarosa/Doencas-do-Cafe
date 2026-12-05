"""API local para o aplicativo Android (Cordova): recebe a foto em base64 e devolve o diagnostico em JSON, com a mesma
logica do app.py (passo 1, doencas, severidade, circulos desenhados).

Uso (na raiz do repositorio; copie este arquivo para app/api.py):
  python -P app/api.py [--host 0.0.0.0] [--porta 5000] [--sem-sam] [--sem-convnext]
O celular e o computador precisam estar na mesma rede; no celular, informe http://<IP do computador>:<porta>."""
import argparse
import base64
import sys
import threading
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent / "src"))
sys.path.insert(0, str(AQUI))

from flask import Flask, jsonify, request  # noqa: E402

import app as base  # noqa: E402  (app/app.py)
from comum import LIMITE_INCERTO  # noqa: E402


def resultado(img, r):
    """Mesmo dicionario que app.py monta para a pagina, com o rodape junto."""
    k = base.classificar(r["p"])
    sev = None
    if k["doenca"] and r.get("area_lesao") is not None:
        nivel = base.severidade(r["area_lesao"])
        sev = {"nivel": nivel, "nome": base.SEVERIDADES[nivel], "area": r["area_lesao"],
               "niveis": [{"nome": n, "faixa": f} for n, f in zip(base.SEVERIDADES, base.FAIXAS_SEVERIDADE)],
               "sobre": base.SEVERIDADE_SOBRE}
    doencas, provaveis = (base.por_doenca(r["p_doencas"], r["limiares_doencas"]) if r.get("p_doencas") else (None, []))
    return {"doenca": k["doenca"], "incerto": k["incerto"], "limite": LIMITE_INCERTO,
            "resposta": "Doença" if k["doenca"] else base.NOMES[base.SAUDAVEL],
            "p_resposta": k["p_doenca"] if k["doenca"] else k["p_saudavel"],
            "p_saudavel": k["p_saudavel"], "p_doenca": k["p_doenca"], "doencas": doencas, "provaveis": provaveis,
            "com_convnext": bool(r.get("p_doencas_convnext")),
            "legenda": [{"chave": c, "nome": base.NOMES.get(c) or base.NOMES_DOENCAS.get(c, c), "cor": base.cor_css(c)}
                        for c in base.classes_dos_circulos(r)],
            "n_circulos": len(r["circulos"]), "aviso": r["aviso"],
            "imagem": base.para_data_uri(base.desenhar_classes(img, r), 900), "severidade": sev,
            "rodape": base.TREINADO_EM}


def criar_api(diagnosticador=None, usar_sam=True, usar_convnext=True):
    api = Flask(__name__)
    api.config["MAX_CONTENT_LENGTH"] = base.MAX_BYTES
    estado = {"diag": diagnosticador}
    trava = threading.Lock()

    def diag():
        if estado["diag"] is None:
            from hough_inferir import Diagnosticador
            estado["diag"] = Diagnosticador(artefato=base.ARTEFATO, usar_sam=usar_sam, usar_convnext=usar_convnext,
                                            doencas=base.ARTEFATO_DOENCAS)
        return estado["diag"]

    @api.after_request
    def cors(resp):  # o app Cordova roda em outra origem (http://localhost)
        resp.headers["Access-Control-Allow-Origin"] = "*"
        resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
        resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        return resp

    @api.get("/api/ping")
    def ping():
        return jsonify(ok=True)

    @api.route("/api/analisar", methods=["POST", "OPTIONS"])
    def analisar():
        if request.method == "OPTIONS":
            return "", 204
        dados = request.get_json(silent=True) or {}
        if not dados.get("imagem"):
            return jsonify(erro="envie a foto em base64 no campo 'imagem'"), 400
        try:
            img = base.ler_imagem(base64.b64decode(dados["imagem"].split(",")[-1]))
            with trava:
                r = diag().diagnosticar(img)
            return jsonify(resultado(img, r))
        except ValueError as e:
            return jsonify(erro=str(e)), 400
        except Exception:
            api.logger.exception("falha ao analisar a foto")
            return jsonify(erro="falha interna ao analisar a foto (o motivo está no terminal da API)"), 500

    return api


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="0.0.0.0", help="0.0.0.0 deixa o celular, na mesma rede, falar com o computador")
    ap.add_argument("--porta", type=int, default=5000)
    ap.add_argument("--sem-sam", action="store_true")
    ap.add_argument("--sem-convnext", action="store_true")
    a = ap.parse_args(argv)
    criar_api(usar_sam=not a.sem_sam, usar_convnext=not a.sem_convnext).run(host=a.host, port=a.porta)


if __name__ == "__main__":
    main()

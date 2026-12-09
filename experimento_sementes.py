"""Passos 1 e 2 do ROADMAP.md, sem humano no meio.

Passo 1 — confirmar o piso de ruido: treinar o MESMO lote de 32 frames com sementes
diferentes e medir a dispersao do erro contra as 8 reguas. Ate 2026-08-23 o numero do
projeto vinha de UM treino, e a dispersao medida (1,77 pp com a regra da borda) era maior
que o alvo (+-1 %). Com a regra do centro caiu para 0,41 pp em 3 treinos. Tres nao
confirma nada: este script roda mais cinco.

Passo 2 — recalibrar peso ja existente pela regra nova (`--recalibrar <id>`), sem treinar.
O peso de producao t20260818T015626 usa conf 0,31, que era a BORDA do plato 0,31-0,47.

Por que ele fala com o Estudio por HTTP em vez de importar treino.py:

1. So existe uma GPU e um `runs/detect/runs/ovo/`. Com o servidor no ar, um segundo
   processo treinando por fora briga pelos dois. Pela API tudo entra no mesmo processo,
   serializado pelos locks que ja existem la (_TREINO_LOCK, _INFERENCIA).
2. A rota de medir ja grava o ponto na curva, a conf calibrada em treinos.jsonl e o
   evento. Reimplementar isso aqui seria a quinta ocorrencia de "a mesma regra em dois
   lugares" que o ROADMAP.md manda fechar.

Uso:
    python estudio.py                          # o servidor precisa estar no ar
    python experimento_sementes.py             # Passo 1: treina as 5 sementes e mede
    python experimento_sementes.py --recalibrar t20260818T015626   # Passo 2
    python experimento_sementes.py --autoteste
"""
import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request

# Sementes NOVAS. 20260801/02/03 ja foram treinadas em 23/08 e estao em
# estudio/treinos.jsonl -- repeti-las nao acrescenta ponto nenhum, so gasta GPU.
SEMENTES = [20260804, 20260805, 20260806, 20260807, 20260808]

ALVO_PP = 1.0  # criterio de aceite do projeto: erro assinado <= 1 %

# Amplitude do erro entre treinos do MESMO lote, so trocando a semente. Sao os dois
# numeros de referencia, ambos MEDIDOS contra as mesmas 8 reguas:
#
#   regra da BORDA do plato (ate 23/08) -> 1,77 pp com n=3, e 1 dos 3 REPROVAVA no alvo
#   regra do CENTRO do plato (atual)    -> 0,82 pp com n=8, e os 8 passam
#
# O 0,41 pp que o ROADMAP.md anunciava era a mesma regra com n=3: amostra pequena e
# otimista. Com 8 pontos a dispersao real e o DOBRO disso -- e continua abaixo dos 2 pp
# de largura da faixa de aceite, que e o que decide.
AMPLITUDE_BORDA_PP = 1.77
AMPLITUDE_CENTRO_PP = 0.82

PORTA = 8531            # mesma constante de estudio.PORTA
BASE = "http://localhost:%d" % PORTA

# Um treino medido: 207 s. A calibracao varre 99 confiancas na validacao. Folga larga de
# proposito -- o custo de um timeout curto aqui e perder um treino ja pago.
ESPERA_TREINO_S = 1800
ESPERA_MEDICAO_S = 3600
INTERVALO_POLL_S = 15


def _pedir(caminho, corpo=None, timeout=60):
    req = urllib.request.Request(
        BASE + caminho, method="POST" if corpo is not None else "GET",
        data=json.dumps(corpo).encode("utf-8") if corpo is not None else None,
        headers={"Content-Type": "application/json"} if corpo is not None else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        return json.loads(e.read())  # a API responde erro em JSON tambem
    except urllib.error.URLError as e:
        sys.exit("o Estudio nao respondeu em %s (%s).\nsuba com: python estudio.py"
                 % (BASE, e.reason))


def esperar_treino(treino_id):
    """Devolve o dict do treino concluido. Levanta se o Estudio reportar erro.

    Poll e nao callback porque a API do Estudio e assim: /api/treino/iniciar volta na
    hora e o treino roda numa thread."""
    limite = time.time() + ESPERA_TREINO_S
    while time.time() < limite:
        estado = _pedir("/api/treino/estado")
        if estado.get("id") == treino_id and estado.get("status") == "concluido":
            return estado["dados"]
        if estado.get("id") == treino_id and estado.get("status") == "erro":
            raise RuntimeError("treino %s falhou: %s" % (treino_id, estado.get("mensagem")))
        time.sleep(INTERVALO_POLL_S)
    raise TimeoutError(
        "treino %s passou de %d s sem concluir. Sintoma conhecido (armadilha 7 do "
        "ROADMAP.md): results.csv parado e varios python.exe vivos."
        % (treino_id, ESPERA_TREINO_S))


def calibrar_e_medir(peso):
    """Calibra na validacao do peso, le o CENTRO do plato e mede contra as 8 reguas.

    Nao escolhe limiar nenhum por conta propria: a regra do plato mora em
    estudio._detectar_plato() e chega pronta na resposta da calibracao. Se o peso nao
    tiver plato, nao ha limiar defensavel e a rodada morre aqui em vez de chutar um --
    chutar limiar foi o bug de 22/08 (+13,1 %)."""
    cal = _pedir("/api/avaliacao/calibrar", {"peso": peso}, timeout=ESPERA_MEDICAO_S)
    if cal.get("erro"):
        raise RuntimeError("calibracao recusada: %s" % cal["erro"])
    plato = cal.get("plato")
    if not plato:
        raise RuntimeError("sem plato para %s: o limiar estaria fazendo o trabalho que a "
                           "qualidade do modelo deveria fazer" % peso)
    med = _pedir("/api/avaliacao/medir", {"peso": peso, "conf": plato["recomendado"]},
                 timeout=ESPERA_MEDICAO_S)
    if med.get("erro"):
        raise RuntimeError("medicao recusada: %s" % med["erro"])
    if med.get("vazio"):
        raise RuntimeError("nenhuma regua no disco -- sem regua nao ha medicao, so opiniao")
    return {"conf": plato["recomendado"], "plato": (plato["conf_min"], plato["conf_max"]),
            "erro_pp": med["erro_total"] * 100,
            "faltou": med["faltou"], "sobrou": med["sobrou"]}


def rodada(semente):
    inicio = _pedir("/api/treino/iniciar", {"semente": semente}, timeout=120)
    if inicio.get("erro"):
        raise RuntimeError("treino recusado: %s" % inicio["erro"])
    treino_id = inicio["id"]
    p = inicio["preview"]
    print("  semente %d -> treino %s (%d treino / %d val, %d passos)"
          % (semente, treino_id, p["n_treino"], p["n_val"], p["passos_gradiente"]),
          flush=True)
    dados = esperar_treino(treino_id)
    print("    treinado, mAP50 %s" % dados["mAP50"], flush=True)
    r = calibrar_e_medir(dados["peso"])
    r.update(semente=semente, treino_id=treino_id, mAP50=dados["mAP50"])
    print("    plato %.2f-%.2f, conf %.2f, erro %+.2f %%"
          % (r["plato"][0], r["plato"][1], r["conf"], r["erro_pp"]), flush=True)
    return r


def resumo(erros_pp, alvo_pp=ALVO_PP):
    """Mediana, amplitude e quantos passam. A amplitude e o numero que interessa: ela e
    o piso de ruido do procedimento, e nenhuma diferenca menor que ela pode ser atribuida
    a mais dado, a outro modelo ou a outro hiperparametro (armadilha 5 do ROADMAP.md)."""
    return {"n": len(erros_pp),
            "mediana_pp": round(statistics.median(erros_pp), 2),
            "amplitude_pp": round(max(erros_pp) - min(erros_pp), 2),
            "passam": sum(1 for e in erros_pp if abs(e) <= alvo_pp)}


def pesos_registrados(caminho="estudio/treinos.jsonl"):
    """id -> caminho do peso, lido de estudio/treinos.jsonl (fonte unica)."""
    pesos = {}
    with open(caminho, encoding="utf-8") as f:
        for linha in f:
            t = json.loads(linha)
            if t.get("peso"):
                pesos[t["id"]] = t["peso"]
    return pesos


def imprimir(resultados):
    print("\n| semente/peso | conf | erro vs regua |")
    print("|---|---|---|")
    for r in resultados:
        print("| %s | %.2f | %+.2f %% |"
              % (r.get("semente") or r["treino_id"], r["conf"], r["erro_pp"]))
    s = resumo([r["erro_pp"] for r in resultados])
    print("\nn=%d  mediana %+.2f pp  amplitude %.2f pp  passam no alvo de +-%.0f %%: %d/%d"
          % (s["n"], s["mediana_pp"], s["amplitude_pp"], ALVO_PP, s["passam"], s["n"]))
    # O criterio de aprovacao e "nenhum treino reprova", NAO "a amplitude ficou abaixo de
    # um limite". Amplitude e diagnostico: ela diz o quanto do numero e do procedimento e
    # nao do metodo. Quem decide e o alvo, e ele e por treino.
    print("referencia medida: %.2f pp com a regra do centro (n=8), %.2f pp com a regra da "
          "borda (n=3)." % (AMPLITUDE_CENTRO_PP, AMPLITUDE_BORDA_PP))
    if s["passam"] < s["n"]:
        print("REPROVOU: %d de %d treinos estouram o alvo de +-%.0f %%. O metodo produz "
              "detector que passa e detector que nao passa a partir do MESMO dado -- "
              "nenhum numero isolado de treino pode ser apresentado ao cliente."
              % (s["n"] - s["passam"], s["n"], ALVO_PP))
    else:
        print("PASSOU: os %d treinos ficam dentro de +-%.0f %%. O numero a declarar e a "
              "MEDIANA sobre os %d, nunca o melhor deles." % (s["n"], ALVO_PP, s["n"]))
    print("\nescreva isto no REGISTRO.md antes de fechar a sessao (Lei 2).")


def autoteste():
    # Os OITO treinos do lote de 32 frames pela regra do centro, medidos em 23/08.
    # Se este assert cair, alguem mexeu no resumo() ou nos numeros do registro.
    oito = [-0.68, -0.55, -0.27, 0.00, 0.14, -0.41, -0.68, -0.68]
    s8 = resumo(oito)
    assert s8 == {"n": 8, "mediana_pp": -0.48, "amplitude_pp": 0.82, "passam": 8}, s8
    assert s8["amplitude_pp"] == AMPLITUDE_CENTRO_PP
    # Os tres primeiros, isolados: e a amostra de n=3 que dava 0,41 pp e parecia melhor
    # do que e. Fica no teste para lembrar que amostra pequena mente para o lado bom.
    s = resumo(oito[:3])
    assert s == {"n": 3, "mediana_pp": -0.55, "amplitude_pp": 0.41, "passam": 3}, s
    assert s["amplitude_pp"] < s8["amplitude_pp"], "n=3 tem que parecer melhor que n=8"
    # Os mesmos tres pela regra da BORDA: um reprova e a amplitude estoura o alvo.
    s_borda = resumo([-0.68, -0.41, 1.09])
    assert s_borda["amplitude_pp"] == 1.77 and s_borda["passam"] == 2, s_borda
    assert s_borda["amplitude_pp"] > ALVO_PP, "a amplitude da borda tem que estourar o alvo"
    # Um unico ponto tem amplitude zero -- e por isso que um treino nunca foi o metodo.
    assert resumo([-0.68])["amplitude_pp"] == 0.0
    assert set(pesos_registrados()) >= {"t20260818T015626"}, "peso de producao sumiu"
    print("autoteste ok")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sementes", type=int, nargs="+", default=SEMENTES)
    p.add_argument("--recalibrar", nargs="+", metavar="TREINO_ID",
                   help="so calibra e mede pesos ja treinados (Passo 2), sem treinar")
    p.add_argument("--autoteste", action="store_true")
    a = p.parse_args()

    if a.autoteste:
        autoteste()
        sys.exit()

    resultados = []
    if a.recalibrar:
        pesos = pesos_registrados()
        for tid in a.recalibrar:
            if tid not in pesos:
                sys.exit("%s nao esta em estudio/treinos.jsonl" % tid)
            print("  recalibrando %s" % tid, flush=True)
            r = calibrar_e_medir(pesos[tid])
            r["treino_id"] = tid
            print("    plato %.2f-%.2f, conf %.2f, erro %+.2f %%"
                  % (r["plato"][0], r["plato"][1], r["conf"], r["erro_pp"]), flush=True)
            resultados.append(r)
    else:
        for semente in a.sementes:
            resultados.append(rodada(semente))
    imprimir(resultados)

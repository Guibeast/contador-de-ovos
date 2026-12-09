"""Mede o erro do contador.py contra a verdade-terreno de rotular.py --regua.

    python avaliar.py
    python avaliar.py --autoteste

Metrica primaria: ERRO ASSINADO, nao absoluto. O risco dominante do projeto e
subcontagem sistematica por oclusao — dois ovos colados viram um, sempre para menos,
nunca se cancela. Um erro absoluto de 1% feito de +1% num frame e -1% noutro e um
sistema quebrado que a metrica errada aprovaria (PLANO.md secao 7).

Alem do erro de contagem, decompoe em faltou/sobrou por pareamento ponto a ponto:
saber que o erro e -8% nao diz o que consertar; saber que sao 9 ovos nao detectados e
1 detectado a mais, sim.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

PASTA_REGUA = Path("verdade")
PASTA_DATASET = Path("dataset")  # mesma pasta que treino.PASTA/rotular.PASTA_DATASET;
# constante propria (nao importada) para ser monkeypatchavel isoladamente em teste,
# mesma convencao ja usada por PASTA_REGUA neste arquivo.
RAIO_PAREAMENTO_PX = 55  # ~metade da largura do ovo: mais que isso ja e outro ovo

# Ovo cortado pela borda superior/inferior da ROI aparece como uma fatia: o detector
# segmenta a fatia, o humano nao clica nela (nao da para ver que e ovo), e a diferenca
# entra como falso positivo. Medido nos frames 8210 e 17166: 9 das 16 deteccoes
# sobrando estavam em y > 1050 ou y < 30, ou seja, coladas na borda.
# Isso NAO e erro de contagem: a linha de contagem fica em y=540 e a janela tem ~50 px
# de altura, entao nada a 500 px de distancia dela e contado. Medir a ROI inteira mede
# um artefato que a producao nunca conta — e inverteu o sinal do erro, que e a unica
# coisa que a metrica precisa acertar.
from contador import na_zona, zona_rotulo  # noqa: E402


def ler_csv(caminho):
    with open(caminho, newline="", encoding="utf-8") as f:
        linhas = [l for l in f if not l.lstrip().startswith("#")]
    return [(float(r["x"]), float(r["y"])) for r in csv.DictReader(linhas)]


def ler_cabecalho(caminho):
    with open(caminho, encoding="utf-8") as f:
        primeira = f.readline()
    if not primeira.lstrip().startswith("#"):
        return {}
    return dict(p.split("=", 1) for p in primeira.lstrip("# ").split() if "=" in p)


def parear(verdade, detectado, raio=RAIO_PAREAMENTO_PX):
    """Pareamento guloso do mais proximo. Devolve (pareados, faltou, sobrou).

    Guloso basta: os ovos estao a ~92 px uns dos outros e o raio e 55 px, entao cada
    ponto da verdade tem no maximo um candidato plausivel. Pareamento otimo (hungaro)
    resolveria empates que nesta geometria nao existem.
    """
    livres = list(range(len(detectado)))
    pareados = 0
    for vx, vy in verdade:
        if not livres:
            break
        d = [np.hypot(detectado[i][0] - vx, detectado[i][1] - vy) for i in livres]
        j = int(np.argmin(d))
        if d[j] <= raio:
            livres.pop(j)
            pareados += 1
    return pareados, len(verdade) - pareados, len(livres)


def erro_assinado(detectado, verdade):
    return (detectado - verdade) / verdade if verdade else float("nan")


def coletar():
    """Agrupa os CSVs de regua por (video, frame). Varios contadores no mesmo frame
    viram a divergencia da propria regua."""
    grupos = {}
    for caminho in sorted(PASTA_REGUA.glob("*.csv")):
        meta = ler_cabecalho(caminho)
        if "video" not in meta or "frame" not in meta:
            print(f"aviso: {caminho.name} sem cabecalho de procedencia, ignorado")
            continue
        chave = (meta["video"], int(meta["frame"]))
        grupos.setdefault(chave, []).append((meta.get("contador", "?"), ler_csv(caminho)))
    return grupos


def calibrar_confianca(confs=None, lista_val=None):
    """Varre CONF_MINIMA contra a validacao — rotulo humano nunca visto no treino,
    mas que NAO e a regua. Calibrar so aqui, nunca na regua: ela e o unico conjunto de
    teste do projeto, e escolher o limiar que a acerta mede a escolha do limiar, nao o
    detector (REGISTRO.md, 2026-08-01 — quase virou fraude estatistica).

    `lista_val` e a validacao DO PESO que esta carregado, tirada do snapshot que o
    treino gravou. Passe sempre que existir: a dataset/val.txt viva e re-sorteada a cada
    frame novo rotulado (treino.split), entao ela deixa de corresponder ao peso antigo e
    a calibracao passa a medir o modelo contra o proprio treino. Sem o parametro cai na
    val.txt viva, que e o comportamento certo logo depois de treinar e o unico possivel
    para um peso sem snapshot.

    Precisa de um modelo ja carregado com contador.usar_modelo() antes de chamar.
    Devolve [{"conf", "verdade", "detectado", "erro"}], um ponto por confianca."""
    import cv2
    import contador as C

    if lista_val:
        imagens = list(lista_val)
    else:
        val_txt = PASTA_DATASET / "val.txt"
        if not val_txt.exists():
            sys.exit("sem dataset/val.txt — rode treino.py --split (ou o botao Treinar) primeiro")
        imagens = [l for l in val_txt.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not imagens:
        sys.exit("a lista de validacao esta vazia")

    pares = []
    for caminho in imagens:
        recorte = cv2.imread(caminho)
        if recorte is None:
            continue
        rotulo = PASTA_DATASET / "labels" / f"{Path(caminho).stem}.txt"
        n_verdade = (len([l for l in rotulo.read_text(encoding="utf-8").splitlines() if l.strip()])
                     if rotulo.exists() else 0)
        pares.append((recorte, n_verdade))

    if confs is None:
        confs = [round(0.01 * i, 2) for i in range(1, 100)]  # 0,01 a 0,99

    conf_original = C.CONF_MINIMA
    resultados = []
    try:
        for c in confs:
            C.CONF_MINIMA = c
            v = d = 0
            for recorte, n_verdade in pares:
                h, w = recorte.shape[:2]
                achados = C.detectar(recorte, roi=(0, 0, w, h))
                v += n_verdade
                d += len(achados)
            resultados.append({"conf": c, "verdade": v, "detectado": d,
                                "erro": erro_assinado(d, v)})
    finally:
        C.CONF_MINIMA = conf_original
    return resultados


def medir():
    """Uma linha por frame com regua. Separado de avaliar() para o painel.py consumir
    os mesmos numeros que o terminal imprime, sem reimplementar o pareamento."""
    from contador import AREA_SUSPEITA, ROI, detectar
    import cv2

    linhas = []
    for (video, frame), contagens in sorted(coletar().items(), key=lambda k: k[0][1]):
        cap = cv2.VideoCapture(video)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, img = cap.read()
        cap.release()
        if not ok:
            continue
        achados = detectar(img)
        det = na_zona([(a.cx, a.cy) for a in achados], ROI)
        verdade = na_zona(contagens[0][1], ROI)
        _, faltou, sobrou = parear(verdade, det)
        ns = [len(na_zona(p, ROI)) for _, p in contagens]
        linhas.append({
            "video": video, "frame": frame,
            "verdade": len(verdade), "detectado": len(det),
            "erro": erro_assinado(len(det), len(verdade)),
            "faltou": faltou, "sobrou": sobrou,
            "colados": sum(1 for a in achados if a.area > AREA_SUSPEITA),
            "contadores": [c for c, _ in contagens],
            "divergencia": (max(ns) - min(ns)) / max(ns) if len(ns) > 1 else None,
        })
    return linhas


def medir_fluxo(video=None):
    """Confere o TOTAL DE FLUXO da contagem ao vivo contra a regua, por conservacao.

    O problema que isto resolve: a Contagem ao Vivo devolve um total de FLUXO (quantos
    ovos atravessaram a linha num intervalo — ~490 em 20 s) e a regua e uma DENSIDADE DE
    QUADRO (quantos ovos ha numa foto — ~94). Sao grandezas diferentes. Ate 2026-08-22 a
    tela punha as duas lado a lado numa tabela, o que nao mede nada, e o resultado e que
    o total de fluxo NUNCA tinha sido conferido contra verdade-terreno nenhuma.

    O truque e que a esteira e um corpo rigido, entao o fluxo e dedutivel da densidade:
    se o ovo anda `px_por_frame` por frame de video, todo ovo que esta na zona de rotulo
    do frame F cruza a linha de contagem entre F - (LINHA - topo)/px e
    F + (fundo - LINHA)/px. Contar o fluxo nessa janela tem que dar a regua de F. Nao e
    estimativa: e conservacao de ovo. Com a geometria de hoje (zona 59..1021, linha 540,
    8,25 px por frame de video) a janela e F-58 .. F+58.

    A janela e ALINHADA A GRADE de subamostragem (multiplos de `salto` a partir de
    `inicio`): frames_do_video() anda de `salto` em `salto`, entao um inicio fora da
    grade desloca a janela em ate `salto` frames de video — ~49 px, meio ovo, ~5% da
    zona.

    LEIA O AGREGADO, NAO A LINHA. O teste tem um piso de resolucao de ~+-2,5% POR
    FRAME que nao e erro do contador: a janela so pode ter um numero INTEIRO de frames
    processados, e 962 px de zona / 49,5 px por frame = 19,43. Com 19 frames a janela
    cobre 940 px (2,2% a menos que a zona); com 20, cobre 990 px (2,9% a mais). Nao ha
    escolha exata. A fase varia de regua para regua, entao o vies se cancela no total e
    nao na linha.

    Medido em 2026-08-22, peso t20260818T015626, conf 0,31, 8 reguas / 731 ovos:
    agregado +0,7%; por frame de -5,2% a +10,6%. Alinhar a grade tirou os piores casos
    (o frame 12600 saiu de -6,4% para -1,1%) e nao mudou o agregado. Nao tente apertar a
    dispersao por frame com interpolacao de sub-frame: o numero que o projeto usa e o
    agregado, e ele ja esta dentro do alvo de +-1%.

    Precisa do modelo ja carregado (usar_modelo) — ou nenhum, para medir a baseline.
    Devolve [{"frame", "verdade", "fluxo", "erro", "n_proc"}].
    """
    import cv2
    import contador as C

    video = video or "10mindeesteira.mp4"
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 29.83
    cap.release()
    salto = max(1, round(fps / C.FPS_PROC))
    px_por_frame = C.DESLOC_NOMINAL_PX / salto

    _, zy, _, zh = C.zona_rotulo()
    antes = int(round((C.LINHA_CONTAGEM - zy) / px_por_frame))
    depois = int(round((zy + zh - C.LINHA_CONTAGEM) / px_por_frame))
    n_proc = max(1, round((antes + depois) / salto))

    linhas = []
    for (v, frame), contagens in sorted(coletar().items(), key=lambda k: k[0][1]):
        if v != video:
            continue
        verdade = len(na_zona(contagens[0][1]))
        # Alinha o inicio na grade: o primeiro multiplo de `salto` a partir de 0 que fica
        # em ou depois de frame-antes. Sem isso a janela escorrega meio ovo por regua.
        inicio = ((frame - antes + salto - 1) // salto) * salto
        ct = C.rodar(C.frames_do_video(video, limite=n_proc, inicio=inicio))
        linhas.append({"frame": frame, "verdade": verdade, "fluxo": ct.total,
                        "erro": erro_assinado(ct.total, verdade),
                        "n_proc": ct.frames, "inicio": inicio})
    return linhas


def avaliar():
    from contador import ROI

    grupos = coletar()
    if not grupos:
        sys.exit(f"nenhuma regua em {PASTA_REGUA}/ — rode rotular.py --regua primeiro")

    zx, zy, zw, zh = zona_rotulo(ROI)
    print(f"zona avaliada: x {zx}-{zx + zw}, y {zy}-{zy + zh} — o quadrado verde do"
          " rotular.py.\nSo ovo INTEIRO dentro dela conta, e o filtro vale para os dois"
          " lados: verdade e deteccao.\n")
    print(f"{'frame':>8} {'verdade':>8} {'detect':>7} {'erro':>8} {'faltou':>7} "
          f"{'sobrou':>7} {'colados':>8}  regua")
    print("-" * 76)

    erros, soma_v, soma_d = [], 0, 0
    for r in medir():
        # Verdade do frame: a primeira contagem. As demais so medem a divergencia.
        erros.append(r["erro"])
        soma_v += r["verdade"]
        soma_d += r["detectado"]

        if r["divergencia"] is not None:
            nota = f"{len(r['contadores'])} contadores, divergencia {r['divergencia']:.2%}"
            if r["divergencia"] > 0.002:
                nota += "  ACIMA DE 0,2% — revisar em conjunto"
        else:
            nota = f"1 contador ({r['contadores'][0]}) — sem dupla contagem"

        print(f"{r['frame']:>8} {r['verdade']:>8} {r['detectado']:>7} {r['erro']:>+7.1%} "
              f"{r['faltou']:>7} {r['sobrou']:>7} {r['colados']:>8}  {nota}")

    print("-" * 76)
    print(f"{'TOTAL':>8} {soma_v:>8} {soma_d:>7} {erro_assinado(soma_d, soma_v):>+7.1%}")
    if len(erros) > 1:
        # pior = maior em modulo. min() so seria o pior se todo erro fosse negativo —
        # era o que eu supunha ao escrever, e a primeira medicao real deu erro positivo.
        pior = max(erros, key=abs)
        print(f"\nerro medio {np.mean(erros):+.1%}  |  pior frame {pior:+.1%}"
              f"  |  desvio {np.std(erros):.1%}")
        if all(e < 0 for e in erros):
            print("VIES NEGATIVO EM TODOS OS FRAMES: subcontagem sistematica, nao ruido."
                  "\nE o risco 1 do RELATORIO.md — acumula ao longo do turno, nao se cancela.")


def autoteste():
    verdade = [(100, 100), (200, 100), (300, 100), (400, 100)]

    # deteccao perfeita
    p, falta, sobra = parear(verdade, verdade)
    assert (p, falta, sobra) == (4, 0, 0), (p, falta, sobra)
    assert erro_assinado(4, 4) == 0.0

    # um ovo nao detectado: erro negativo, 1 faltou, 0 sobrou
    p, falta, sobra = parear(verdade, verdade[:3])
    assert (p, falta, sobra) == (3, 1, 0), (p, falta, sobra)
    assert abs(erro_assinado(3, 4) - (-0.25)) < 1e-9

    # deteccao espuria longe de tudo: 0 faltou, 1 sobrou, erro positivo
    p, falta, sobra = parear(verdade, verdade + [(900, 900)])
    assert (p, falta, sobra) == (4, 0, 1), (p, falta, sobra)
    assert abs(erro_assinado(5, 4) - 0.25) < 1e-9

    # deslocamento dentro do raio ainda pareia; fora, nao
    assert parear([(100, 100)], [(100 + RAIO_PAREAMENTO_PX - 1, 100)])[0] == 1
    assert parear([(100, 100)], [(100 + RAIO_PAREAMENTO_PX + 1, 100)]) == (0, 1, 1)

    # o caso que importa: par colado detectado como um so ovo
    p, falta, sobra = parear([(100, 100), (190, 100)], [(145, 100)])
    assert (p, falta, sobra) == (1, 1, 0), (p, falta, sobra)

    print("autoteste ok — pareamento, erro assinado, faltou/sobrou, par colado")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--modelo", help="peso .pt do detector treinado; sem isso, usa a baseline")
    p.add_argument("--conf", type=float,
                   help="limiar de confianca DESTE peso (obrigatorio com --modelo); "
                        "campo conf_calibrada em estudio/treinos.jsonl")
    p.add_argument("--autoteste", action="store_true")
    a = p.parse_args()
    if a.autoteste:
        autoteste()
    else:
        if a.modelo:
            from contador import usar_modelo
            if a.conf is None:
                p.error("--modelo exige --conf: o limiar e propriedade do peso "
                        "(ver REGISTRO.md 2026-08-22)")
            usar_modelo(a.modelo, a.conf)
            print(f"detector: {a.modelo} (conf {a.conf})\n")
        else:
            print("detector: baseline classica (Otsu + watershed)\n")
        avaliar()

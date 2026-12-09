"""Conta ovos na esteira principal. Baseline classica: Otsu + watershed + fluxo por janela.

Uso:
    python contador.py 10mindeesteira.mp4
    python contador.py 10mindeesteira.mp4 --overlay saida.mp4
    python contador.py 10mindeesteira.mp4 --frame 8210 --csv deteccoes.csv
    python contador.py 10mindeesteira.mp4 --calibrar
    python contador.py --definir-roi 10mindeesteira.mp4
    python contador.py --autoteste

Este e o degrau 1 do PLANO.md. Nao ha persistencia, banco nem watchdog: le um arquivo,
imprime um total. Persistencia e requisito de appliance (Fase 3), nao de MVP.
"""

import argparse
import csv
import sys
from typing import NamedTuple

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# CALIBRACAO. Todo valor daqui depende do mundo fisico e muda na proxima granja.
# Rode `--calibrar` num video novo para remedir. Lei 4 do CLAUDE.md.
# ---------------------------------------------------------------------------

# Zona util da esteira no quadro 1920x1080. Fora dela ha parede clara e piso de
# concreto, ambos mais brilhantes que os roletes: Otsu no quadro inteiro segmenta o
# piso junto com os ovos.
#
# x0=435 e MEDIDO, nao inspecionado. A borda esquerda da esteira e uma guia lateral
# branca, da mesma cor do ovo — Otsu nao tem como separa-la por brilho. O que a separa
# e a PERSISTENCIA: a guia e clara em 66-80% dos frames, uma coluna de esteira so e
# clara quando passa ovo (17-36%). Caminhando da esquerda enquanto o pixel for claro,
# em 30 frames espacados de 5 s, a guia termina em x=389 (p99; p90=384, p95=386).
# Como a guia e a parede fisica da esteira, um ovo real nao pode ter centro a menos de
# meia largura dela: 389 + 46 = 435. Confirmado pelas deteccoes por coluna em 8 frames
# — 18 em x 380-419, ZERO em 420-459, ovo real so a partir de 460.
# Antes era 375, no meio da guia, e as deteccoes espurias dela entravam na contagem.
#
# 2026-08-03 — x1 alargado de 1515 para 1700. A borda direita nunca tinha sido medida,
# so herdada de uma ROI quadrada de 1080x1080, e cortava esteira util: inspecao do frame
# 15000 mostra ovo INTEIRO com centro em x=1581, fora da ROI antiga. A guia direita
# (mesma estrutura da esquerda) comeca em x~1747; menos meia largura de ovo da 1701.
#
# NAO usar o quadro inteiro, embora seja o pedido natural: medido em 8 frames da reserva,
# 435-1515 da 100,5 deteccoes/frame, 435-1700 da 101,1 e 0-1920 da 110,1. As ~9,6
# deteccoes/frame que o quadro inteiro acrescenta sao a escada metalica a esquerda
# (x 240-435) e o piso de concreto com casca de ovo a direita (x>1740) — ambos mais
# claros que os roletes, ambos segmentados pelo Otsu. Alargar ate a esteira recupera
# +0,6%; alargar ate o quadro inteiro injeta +9,5% de lixo.
# ESTE LIMITE E DO WATERSHED, NAO DO PROJETO: um detector treinado so dispara em ovo e
# nao tem esse modo de falha — quando houver peso validado, remedir com ROI = quadro
# inteiro e comparar contra regua antes de trocar.
ROI = (435, 0, 1265, 1080)  # x, y, largura, altura

# Ovo: MEDIDO na saida do proprio pipeline (`--calibrar`), nao derivado da geometria.
# O RELATORIO.md secao 3 estima o ovo como elipse de 135x105 px = 11.133 px2, mas
# depois do Otsu e da abertura morfologica a regiao que o watershed devolve tem area
# mediana de 6.600 px2 — 1,7x menor. Calibrar por geometria de catalogo em vez de por
# medicao poe todo limiar de area 1,7x errado, e foi exatamente o que aconteceu na
# primeira versao deste arquivo.
# Metodo: mediana da area das regioes do watershed nos frames 746, 8210 e 17166 de
# 10mindeesteira.mp4 (medianas 6744 / 6588 / 6400; p10 ~4.800; p90 ~8.700).
AREA_OVO_PX = 6600

# Raio efetivo: menor pico observado da transformada de distancia num frame denso
# (46,9 no frame 8210; 52,2 e 58,3 nos outros dois). Usa-se o menor porque semente
# calibrada pelo pico maior desaparece justamente nos frames mais cheios.
RAIO_EFETIVO_PX = 47

# Semente do watershed: ponto interno a mais de FRAC_SEMENTE raios da borda. Fracao
# do RAIO, nao do maximo do blob: a receita padrao dos tutoriais (fracao do maximo)
# quebra quando os blobs tem tamanhos diferentes — num blob de 3 ovos colados o maximo
# sobe e as sementes dos ovos individuais somem.
# ponytail: 0,6 fica no meio do platou medido — de 0,4 a 0,7 do raio a contagem no
# frame 8210 varia so entre 97 e 104 regioes; em 0,8 desaba para 43. Separa pares
# sobrepostos ate ~15 px; sobreposicao maior tem o ponto de sela acima do limiar, as
# duas sementes viram uma e o par conta como UM ovo — e cai no contador de suspeitos.
# Esse e o teto conhecido da baseline classica (PLANO.md secao 4); quem o levanta e o
# detector treinado, nao um limiar melhor.
FRAC_SEMENTE = 0.6

# Descarta pena, sujeira e respingo. Nao ha limite superior de proposito: blob grande
# demais e o modo de falha dominante do projeto e vira diagnostico, nao lixo.
AREA_MIN = 0.35 * AREA_OVO_PX      # 2.310 — bem abaixo do p10 medido (~4.800)
AREA_SUSPEITA = 1.6 * AREA_OVO_PX  # 10.560 — acima do p90 medido (~8.700)

# Caixa do ovo para rotulagem (rotular.py). Ovo e rigido, de tamanho quase constante e
# visto de cima por camera fixa: a caixa fica determinada so pelo centro clicado, entao
# rotular e clicar num ponto — nao ha canto para arrastar.
# ponytail: a metrica do projeto e CONTAGEM, nao IoU. Caixa alguns px folgada nao muda
# o numero. Se um dia IoU importar, ai sim se paga um editor de caixa de verdade.
CAIXA_OVO_PX = (92, 118)  # largura, altura — elipse de eixos 46x59 que reproduz AREA_OVO_PX

# Zona de rotulagem: retangulo dentro da ROI com uma meia-altura de ovo de folga em
# todos os lados. A regra para quem rotula passa a ser UMA so, sem excecao lateral:
#
#     "marque todo ovo INTEIRO dentro do quadrado"
#
# Ovo cortado pela borda do quadro vira fatia: o detector segmenta a fatia, o humano nao
# clica porque nao da para ver que e ovo, e a diferenca entra como falso positivo. Na
# primeira medicao real isso INVERTEU o sinal do erro (+3,6% aparente contra -1,7% real),
# que e a unica coisa que essa metrica precisa acertar.
# ponytail: a folga lateral tambem esconde os falsos positivos que a estrutura metalica
# da borda gera. Isso e bug de enquadramento e se conserta estreitando a ROI, nao
# escondendo na avaliacao — segue como pendencia no REGISTRO.md.
# 2026-08-03 — A FOLGA VIROU SO VERTICAL. Antes eram 59 px nos quatro lados.
#
# Vertical continua obrigatoria: o topo e a base do QUADRO cortam ovo ao meio de verdade.
# O detector segmenta a fatia, o humano nao clica (nao da para ver que e ovo), e a
# diferenca entra como falso positivo do detector — na primeira medicao real isso
# INVERTEU o sinal do erro (+3,6% aparente contra -1,7% real).
#
# Lateral deixou de fazer sentido quando a ROI passou a terminar na guia FISICA da esteira
# (x0=435 medido, x1=1700 medido). A guia e uma parede: nao existe ovo pela metade na
# borda lateral, porque nao cabe ovo ali. A folga lateral entao nao protegia de nada e
# escondia os falsos positivos que a estrutura de borda gera — pendencia registrada em
# 2026-08-01 ("se conserta estreitando a ROI, nao escondendo na avaliacao"), fechada aqui.
# Consequencia: a zona avaliada passa a ser exatamente a largura que a producao conta.
MARGEM_ZONA_PX = CAIXA_OVO_PX[1] // 2  # 59


def zona_rotulo(roi=ROI):
    """Retangulo (x, y, w, h) absoluto onde ovo inteiro deve ser marcado e avaliado.
    Folga so em cima e embaixo — ver MARGEM_ZONA_PX."""
    x, y, w, h = roi
    m = MARGEM_ZONA_PX
    return x, y + m, w, h - 2 * m


def na_zona(pontos, roi=ROI):
    zx, zy, zw, zh = zona_rotulo(roi)
    return [p for p in pontos if zx <= p[0] <= zx + zw and zy <= p[1] <= zy + zh]

# 5 fps basta: a 8,29 px/frame o ovo desloca ~50 px entre frames processados, ainda
# 1/3 do proprio comprimento. Medido, e e o que o concorrente faz.
FPS_PROC = 5.0

# Deslocamento da esteira por frame processado: 8,29 px/frame x (29,83 / 5) = 49,5.
# Medido por cv2.phaseCorrelate (RELATORIO.md secao 3). E so o valor nominal: o real
# e remedido a cada frame, porque esteira de granja varia de velocidade com a carga.
DESLOC_NOMINAL_PX = 49.5

# Linha de contagem (y absoluto). Conta-se o FLUXO por uma janela de altura igual ao
# deslocamento do frame: um ovo cujo centroide esta em [LINHA, LINHA + dy) estava
# acima da linha no frame anterior, logo acabou de atravessar. Cada ovo passa pela
# janela exatamente uma vez — sem rastrear nada.
LINHA_CONTAGEM = 540


# ---------------------------------------------------------------------------
# CANAL DE DIAGNOSTICO (2026-08-23). Marca ovo para revisao humana. NUNCA entra em `total`.
#
# Por que RANKING e nunca limiar: passam 91.440 ovos/hora (medido: 25,4/s). Qualquer regra
# que dispare em 1% marca 914 ovos/hora, e ninguem revisa isso. Fila top-N da volume fixo
# por construcao. Ha um segundo motivo, fisico: o RELATORIO.md mediu variacao de 21% da
# iluminacao em 10 min, e limiar absoluto de saturacao deriva junto com a luz. Ranking
# dentro da propria rodada compara ovo com ovo do mesmo minuto.
#
# Por que DOIS sinais sem nota combinada: somar saturacao com confianca exigiria inventar
# um peso entre grandezas de escalas diferentes. Cada um ranqueia sozinho e a fila e a
# uniao dos dois topos — se um sinal se revelar inutil, o outro continua de pe.
# ---------------------------------------------------------------------------

# Fracao da caixa usada para medir cor: o MIOLO. A borda da caixa pega rolete escuro e
# vizinho, e contaminaria a estatistica justamente nos casos densos, que sao a maioria.
FRACAO_MIOLO = 0.5

# Faixa de matiz da gema em HSV do OpenCV (H vai de 0 a 179, entao 15-45 e o amarelo-laranja).
# Medido nas deteccoes reais: casca inteira tem fracao amarela mediana de 0,000 e p99 de
# 0,015; o extremo observado deu 0,846. E o sinal mais bem separado que existe de graca.
HUE_GEMA = (15, 45)
SAT_GEMA_MIN = 60

# Tamanho da fila de revisao. E um ORCAMENTO DE ATENCAO HUMANA, nao um limiar de deteccao:
# a ~1 s por miniatura, 100 marcas sao ~2 min de revisao. O pingo laranja ao vivo e a fila
# sao a MESMA coisa — o ovo esta laranja se, e so se, ele esta na fila neste momento.
# Duas definicoes de "anomalo" seria a quinta regra duplicada do projeto.
FILA_ANOMALIAS = 100

# Teto proporcional, alem do teto absoluto. Uma fila de revisao tem que ser uma MINORIA da
# populacao, senao nao e fila — e a rodada inteira com outro nome.
# MEDIDO na verificacao de 2026-08-23: uma rodada de 6 s tem 155 cruzamentos, e "os 100
# mais estranhos" marcava 65% dos ovos. Com o teto de 5% a mesma rodada marca 7, e uma de
# 10 min (~15.000 ovos) continua marcando os 100 do teto absoluto.
FRACAO_MAX_FILA = 0.05

# Sinais que ranqueiam, e a direcao de cada um. True = valor ALTO e que e suspeito.
# `conf` entra invertida: o ovo estranho e aquele que o detector reconhece MAL.
SINAIS_ANOMALIA = {"amarelo": True, "saturacao": True, "conf": False}


def sinal_cor(recorte_cor, cx, cy, roi=ROI):
    """(saturacao mediana, fracao amarela) do miolo da caixa de um ovo.

    `cx, cy` vem em coordenadas absolutas do quadro, como tudo que `detectar()` devolve;
    `recorte_cor` e o recorte da ROI. A conversao entre os dois fica aqui dentro para nao
    virar a quinta regra duplicada do projeto.

    Devolve (None, None) se a caixa cair fora do recorte — acontece na borda e nao e erro."""
    lx, ly = int(cx - roi[0]), int(cy - roi[1])
    mx, my = int(CAIXA_OVO_PX[0] * FRACAO_MIOLO / 2), int(CAIXA_OVO_PX[1] * FRACAO_MIOLO / 2)
    miolo = recorte_cor[max(0, ly - my):ly + my, max(0, lx - mx):lx + mx]
    if miolo.size == 0:
        return None, None
    hsv = cv2.cvtColor(miolo, cv2.COLOR_BGR2HSV)
    h, s = hsv[:, :, 0], hsv[:, :, 1]
    amarelo = float(((h >= HUE_GEMA[0]) & (h <= HUE_GEMA[1]) & (s > SAT_GEMA_MIN)).mean())
    return float(np.median(s)), amarelo


def ovos_no_blob(area):
    """Quantos ovos um blob provavelmente contem, pela area.

    Abaixo de AREA_SUSPEITA vale sempre 1 — o portao existe para nao arredondar ovo
    normal gordo para 2. A area de ovo isolado tem p90 = 8.426 px2 (medido em 8 frames
    da reserva); 8.426/6.600 = 1,28, entao sem portao um ovo grande sozinho ja seria
    contado como dois. Acima do portao, o numero de ovos e a razao arredondada.

    ponytail: area e o unico sinal que a baseline tem. Nao separa dois ovos empilhados
    em profundidade (a area vista e de um so) nem tres em linha reta com o do meio quase
    escondido. O teto disso e o detector treinado; ate la, e uma ESTIMATIVA e tem que ser
    reportada como tal — por isso `total` continua cru e a correcao vive num campo a
    parte, nunca somada em silencio.
    """
    return max(1, int(round(area / AREA_OVO_PX))) if area > AREA_SUSPEITA else 1


# ---------------------------------------------------------------------------
# Deteccao
# ---------------------------------------------------------------------------

class Achado(NamedTuple):
    """Uma deteccao. NamedTuple e nao tupla crua porque sinal novo vira campo novo sem
    quebrar quem le — a alternativa (alargar a tupla) obriga a caçar todo desempacotamento
    posicional do repositorio a cada sinal, e ja foi assim uma vez."""
    cx: float
    cy: float
    area: float
    conf: float = None  # None na baseline: watershed nao tem confianca, e inventar uma seria mentira


class Cruzamento(NamedTuple):
    """Um ovo no instante em que cruzou a linha — o unico evento por ovo que existe.

    Os campos depois de `frame` sao o CANAL DE DIAGNOSTICO (2026-08-23). Nenhum deles
    entra em `total`, por decisao: enquanto ninguem souber se ovo quebrado sai da conta
    (pergunta de negocio em aberto, CONTEXTO.md nº 7), medir e contar ficam separados."""
    id: int
    cx: float
    cy: float
    frame: int
    conf: float = None
    saturacao: float = None
    amarelo: float = None


def recortar(frame, roi=ROI):
    x, y, w, h = roi
    return frame[y:y + h, x:x + w]


# Detector treinado (degrau 2). Quando carregado, substitui o watershed em TODO consumidor
# — avaliar.py, painel.py e a contagem — sem que nenhum deles mude de assinatura. E o
# ponto de troca: os dois degraus tem que ser medidos pelo mesmo caminho, contra a mesma
# regua, ou a comparacao entre eles nao vale nada.
_MODELO = None
# Limiar de confianca do detector. Calibrado na VALIDACAO (dataset/val.txt) — NAO nas 3
# reguas: elas sao o unico conjunto de teste do projeto, e escolher o limiar que minimiza
# o erro nelas mede a escolha do limiar, nao o detector.
#
# A ESCALA DE CONFIANCA E DO MODELO, NAO DO PROBLEMA. O modelo do lote 1 (32 imagens de
# treino) tinha otimo em 0,40; o do lote 2 (8 imagens) tem otimo em 0,05, porque com menos
# passos de gradiente a cabeca de classificacao satura mais baixo. Comparar os dois
# numeros nao significa nada — o que se compara e o erro contra a regua depois de cada um
# ser calibrado no proprio conjunto de validacao. RECALIBRAR A CADA LOTE NOVO.
#
# NAO EXISTE VALOR PADRAO. Ate 2026-08-22 esta constante nascia com 0,05 — o otimo do
# lote 2 do v1, ja arquivado — e quatro lugares diferentes a sobrescreviam sem restaurar.
# A Contagem ao Vivo era a unica consumidora que nunca escrevia, entao ela herdava o
# limiar da tela anterior: 0,05 num servidor recem-subido, 0,45 depois da Rotulagem,
# 0,31 depois da Avaliacao. Medido nas 8 reguas com o peso t20260818T015626, mesmo
# codigo e mesmo video: 0,05 conta +13,1%, 0,31 conta +0,7%.
#
# Agora ela so existe depois de usar_modelo(), que exige a conf junto. `None` aqui
# significa "nenhum peso carregado" e faz detectar() estourar alto em vez de contar
# errado em silencio.
CONF_MINIMA = None


def usar_modelo(caminho, conf):
    """Carrega o peso E o limiar de confianca dele, num ato so.

    `conf` e OBRIGATORIA e vem junto porque a confianca e propriedade do PESO, nao do
    chamador: a escala de confianca e do modelo, nao do problema (o lote 1 tinha otimo
    em 0,40 e o lote 2 em 0,05, com o mesmo detector e o mesmo ovo). Separar os dois
    permitia trocar o modelo e ficar com o limiar do modelo anterior — que e exatamente
    o bug de 2026-08-22. Com um parametro obrigatorio isso deixa de ser possivel de
    escrever."""
    from ultralytics import YOLO

    global _MODELO, CONF_MINIMA
    _MODELO = YOLO(caminho)
    CONF_MINIMA = float(conf)
    return _MODELO


def _detectar_modelo(frame, roi):
    if CONF_MINIMA is None:
        raise RuntimeError(
            "modelo carregado sem limiar de confianca. Use usar_modelo(caminho, conf) — "
            "a conf vem do peso (conf_calibrada em estudio/treinos.jsonl), nunca de um "
            "padrao. Ver REGISTRO.md 2026-08-22.")
    x, y, _, _ = roi
    r = _MODELO.predict(recortar(frame, roi), conf=CONF_MINIMA, verbose=False)[0]
    achados = []
    caixas = r.boxes.xywh.cpu().numpy()
    # A confianca ja vinha do YOLO e era JOGADA FORA ate 2026-08-23. E o unico sinal de
    # "isto nao se parece com o que eu treinei" que sai de graca da inferencia que ja
    # acontece. Medido: mediana 0,833, p1 0,401 — cauda estreita mas utilizavel.
    confs = r.boxes.conf.cpu().numpy()
    for (cx, cy, w, h), conf in zip(caixas, confs):
        # Area da ELIPSE inscrita, nao da caixa: AREA_SUSPEITA foi calibrada contra areas
        # de regiao do watershed, e caixa cheia inflaria tudo em 4/pi (27%), fazendo todo
        # ovo normal parecer blob colado.
        achados.append(Achado(float(cx) + x, float(cy) + y, float(w * h) * np.pi / 4,
                               float(conf)))
    return achados


def confianca_maxima(frame, roi=ROI):
    """Maior score de confianca entre as deteccoes do modelo carregado (0.0 se nao
    houver modelo ou nenhuma deteccao). So para diagnostico (Estudio, secao 5 do
    PRD_ESTUDIO.md) — alerta de saturacao da cabeca de classificacao: aconteceu no
    lote 2, confianca maxima 0,045 por falta de passos de gradiente (REGISTRO.md,
    2026-08-01)."""
    if _MODELO is None:
        return 0.0
    r = _MODELO.predict(recortar(frame, roi), conf=0.001, verbose=False)[0]
    confs = r.boxes.conf.cpu().numpy()
    return float(confs.max()) if len(confs) else 0.0


def detectar(frame, roi=ROI):
    """Devolve [(cx, cy, area)] em coordenadas absolutas do quadro."""
    if _MODELO is not None:
        return _detectar_modelo(frame, roi)
    x, y, _, _ = roi
    recorte = recortar(frame, roi)

    cinza = cv2.cvtColor(recorte, cv2.COLOR_BGR2GRAY)
    cinza = cv2.GaussianBlur(cinza, (5, 5), 0)
    _, mascara = cv2.threshold(cinza, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    nucleo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, nucleo, iterations=2)

    dist = cv2.distanceTransform(mascara, cv2.DIST_L2, 5)
    _, sementes = cv2.threshold(dist, FRAC_SEMENTE * RAIO_EFETIVO_PX, 255, cv2.THRESH_BINARY)
    sementes = sementes.astype(np.uint8)

    n, marcadores = cv2.connectedComponents(sementes)
    if n <= 1:
        return []

    # watershed pinta o fundo com 1 e as regioes de 2 em diante; -1 e a fronteira.
    # O miolo da mascara que nao virou semente precisa ficar em 0 ("desconhecido"):
    # e a area que o algoritmo tem que inundar. Marcar tudo como fundo faz cada ovo
    # ficar do tamanho da semente e sumir no filtro de area.
    marcadores = marcadores + 1
    marcadores[(mascara == 255) & (sementes == 0)] = 0
    cv2.watershed(recorte, marcadores)

    # Area e centroide de todos os rotulos em 3 passadas, nao uma por rotulo: varrer a
    # imagem 100 vezes por frame custa ~1 s/frame e inviabiliza os 10 minutos de video.
    plano = marcadores.ravel()
    dentro = plano > 1  # -1 e fronteira, 1 e fundo
    if not dentro.any():
        return []
    rotulos = plano[dentro]
    lin, col = np.divmod(np.flatnonzero(dentro), recorte.shape[1])
    areas = np.bincount(rotulos, minlength=n + 2).astype(float)
    soma_x = np.bincount(rotulos, weights=col, minlength=n + 2)
    soma_y = np.bincount(rotulos, weights=lin, minlength=n + 2)

    achados = []
    for rotulo in range(2, n + 1):
        area = areas[rotulo]
        if area < AREA_MIN:
            continue
        achados.append(Achado(soma_x[rotulo] / area + x, soma_y[rotulo] / area + y, area))
    return achados


# ---------------------------------------------------------------------------
# Contagem por fluxo
# ---------------------------------------------------------------------------

class Contador:
    """Conta ovos que atravessam LINHA_CONTAGEM, sem rastrear individuos.

    Por que sem rastreamento: a primeira versao associava deteccoes entre frames por
    vizinho mais proximo e contava travessia de par de linhas — o padrao do incumbente.
    Na esteira densa isso perdeu 52% dos ovos (contou 130 onde passaram ~272). A causa
    e estrutural: a 5 fps o ovo anda 49,5 px e os vizinhos estao a ~92 px, entao a
    associacao troca de dono com frequencia; toda trilha que quebra depois da primeira
    linha nunca mais e contada. Aumentar fps reduz o problema e multiplica o custo.

    O fluxo por janela nao tem esse modo de falha: a esteira e um corpo rigido, o
    deslocamento por frame e medivel (phaseCorrelate), e um ovo com centroide em
    [LINHA, LINHA + dy) estava necessariamente acima da linha no frame anterior.
    Cada ovo cruza a janela uma vez, por construcao geometrica.

    ponytail: o teto aqui e o jitter do centroide (+-3 px) nas bordas da janela, que
    da erro aleatorio de ~1% e nao acumula direcao. O erro que acumula continua sendo
    a oclusao (par colado conta como um) — medido a parte em `suspeitos`.
    """

    def __init__(self):
        # 2026-08-03 — direita/esquerda REMOVIDOS a pedido do usuario: o produto entrega
        # um numero so, o total da esteira. A divisao por X_DIVISA nunca foi validada
        # contra regua (nenhuma regua registrou de que lado o ovo estava) e sustentava
        # uma constante fisica a mais para calibrar em cada instalacao nova.
        self.total = 0
        # Ovos que a baseline provavelmente perdeu dentro de blobs colados que CRUZARAM a
        # linha. Nunca somado a `total` — quem quiser a correcao le `total_estimado`.
        self.amontoados = 0
        self.blobs_amontoados = 0
        self.suspeitos = 0
        self.deteccoes = 0
        self.frames = 0
        self._cinza_anterior = None
        self.dy = DESLOC_NOMINAL_PX
        # PRD_ESTUDIO.md secao 2.6 — "principio do meio do ovo", terceiro braco: o ovo
        # ganha um ID SEQUENCIAL no instante em que cruza LINHA_CONTAGEM. Isto NAO
        # reabre tracking (decisao de 2026-08-01: rastreamento por vizinho mais proximo
        # perdeu 52% dos ovos na esteira densa, descartado). Nao ha associacao entre
        # frames — o ID nasce no MESMO evento geometrico unico que incrementa o total,
        # e morre junto com ele. Puramente aditivo: quem nao le
        # cruzamentos_no_frame/historico_ids nao percebe diferenca no comportamento
        # antigo, e total continua sendo o numero de cruzamentos.
        self.proximo_id = 1
        self.cruzamentos_no_frame = []  # [Cruzamento] — so os deste passo(), p/ overlay ao vivo
        self.historico_ids = []  # [Cruzamento] — nunca limpo, p/ auditoria e busca por ID
        # IDs que estao no topo do ranking de anomalia do que ja passou NESTA rodada. E o
        # que acende o pingo laranja. Conjunto e nao lista: desenhar() consulta por id.
        self.anomalos = set()

    @property
    def total_estimado(self):
        """Total cru mais os ovos estimados dentro dos blobs colados. E ESTIMATIVA:
        nao existe regua hoje que diga qual dos dois esta mais perto da verdade."""
        return self.total + self.amontoados

    @property
    def frac_suspeita(self):
        return self.suspeitos / self.deteccoes if self.deteccoes else 0.0

    def _medir_deslocamento(self, cinza):
        anterior, self._cinza_anterior = self._cinza_anterior, cinza
        if anterior is None or anterior.shape != cinza.shape:
            return DESLOC_NOMINAL_PX
        (_, dy), _ = cv2.phaseCorrelate(anterior, cinza)
        # Guarda de sanidade: esteira parada, frame vazio ou correlacao ruim devolvem
        # valores absurdos, e janela absurda conta errado. Fora da faixa, usa o nominal.
        if not (0.5 * DESLOC_NOMINAL_PX <= abs(dy) <= 1.5 * DESLOC_NOMINAL_PX):
            return DESLOC_NOMINAL_PX
        return abs(dy)

    def fila_anomalias(self, quantos=FILA_ANOMALIAS):
        """Os cruzamentos que valem revisao humana, do mais suspeito para o menos.

        NAO existe nota combinada, de proposito. Somar saturacao com confianca exigiria
        inventar um peso entre grandezas de escalas diferentes, e esse peso seria a coisa
        menos defensavel do projeto. Cada sinal ranqueia sozinho; a fila e a uniao dos
        topos, ordenada pela MELHOR posicao que o ovo alcancou em qualquer sinal.

        Posicao e nao valor porque posicao nao tem unidade: um ovo que e o 1o mais amarelo
        vem antes de um que e o 7o menos confiante, sem precisar comparar 0,84 com 18,5.

        Cada marca carrega o `motivo` — quem revisa precisa saber por que aquilo esta ali,
        senao olha 100 ovos aparentemente normais sem saber o que procurar."""
        quantos = min(quantos, max(1, int(len(self.historico_ids) * FRACAO_MAX_FILA)))
        melhor = {}
        for campo, alto_e_suspeito in SINAIS_ANOMALIA.items():
            vals = [(getattr(h, campo), h.id) for h in self.historico_ids
                    if getattr(h, campo) is not None]
            if not vals:
                continue
            # Um sinal so pode marcar quem esta ESTRITAMENTE fora do tipico dele. Sem esta
            # linha, sinal sem alcance dinamico ainda elege um "topo" por desempate de
            # ordem de chegada — medido em 2026-08-23: numa rodada de 20 s, 501 ovos, TODOS
            # com amarelo = 0,000, a fila trazia os ovos #1 e #2 com `motivo: amarelo,
            # valor: 0.0`. Isso e ruido com cara de achado, e manda o revisor olhar ovo
            # normal. Quando o sinal nao discrimina, ele nao marca ninguem — e certo.
            tipico = sorted(v for v, _ in vals)[len(vals) // 2]
            vals = [(v, i) for v, i in vals
                    if (v > tipico if alto_e_suspeito else v < tipico)]
            if not vals:
                continue
            vals.sort(key=lambda t: -t[0] if alto_e_suspeito else t[0])
            for posicao, (valor, id_ovo) in enumerate(vals[:quantos]):
                if id_ovo not in melhor or posicao < melhor[id_ovo][0]:
                    melhor[id_ovo] = (posicao, campo, valor)
        ordem = sorted(melhor.items(), key=lambda kv: (kv[1][0], kv[0]))[:quantos]
        return [{"id": i, "posicao": p, "motivo": campo, "valor": round(float(v), 4)}
                for i, (p, campo, v) in ordem]

    def passo(self, achados, recorte_cinza, recorte_cor=None):
        """`recorte_cor` liga o canal de diagnostico. Ausente = comportamento de antes,
        bit a bit — e o que o autoteste exige, porque contagem e diagnostico nao podem
        se misturar."""
        self.dy = self._medir_deslocamento(recorte_cinza)
        self.frames += 1
        self.cruzamentos_no_frame = []
        # A heuristica de blob colado e da BASELINE, so. Decisao de 18/08 e 22/08 ("o
        # detector separa ovo encostado sozinho, colados = 0 nas reguas") que ate
        # 2026-08-23 estava escrita no ROADMAP.md mas nao no codigo. Medido: com detector
        # a area mediana e 1,33x a calibracao (a caixa e de tamanho fixo, o watershed nao),
        # entao AREA_SUSPEITA vira 1,20x do ovo e raspa a cauda do tamanho NORMAL — ovo
        # fantasma a ~0,14%, para cima, sistematico.
        baseline = _MODELO is None
        for a in achados:
            self.deteccoes += 1
            if baseline and a.area > AREA_SUSPEITA:
                self.suspeitos += 1
            if LINHA_CONTAGEM <= a.cy < LINHA_CONTAGEM + self.dy:
                id_ovo = self.proximo_id
                self.proximo_id += 1
                sat, amarelo = (sinal_cor(recorte_cor, a.cx, a.cy)
                                 if recorte_cor is not None else (None, None))
                c = Cruzamento(id_ovo, a.cx, a.cy, self.frames, a.conf, sat, amarelo)
                self.cruzamentos_no_frame.append(c)
                self.historico_ids.append(c)
                self.total += 1
                if baseline:
                    n = ovos_no_blob(a.area)
                    if n > 1:
                        self.blobs_amontoados += 1
                        self.amontoados += n - 1
        # Recalcula a fila so quando algo cruzou — sem cruzamento ela nao pode ter mudado.
        if recorte_cor is not None and self.cruzamentos_no_frame:
            self.anomalos = {m["id"] for m in self.fila_anomalias()}


# ---------------------------------------------------------------------------
# Execucao
# ---------------------------------------------------------------------------

def desenhar(frame, achados, contador):
    x, y, w, h = ROI
    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)
    janela = int(round(contador.dy))
    cv2.rectangle(frame, (x, LINHA_CONTAGEM), (x + w, LINHA_CONTAGEM + janela), (0, 255, 0), 2)
    # IDs deste passo (secao 2.6): mesmo (cx,cy) de `achados`, sem transformacao no
    # meio — dict por identidade de valor e seguro aqui.
    ids_no_frame = {(c.cx, c.cy): c.id for c in contador.cruzamentos_no_frame}
    # LARANJA MUDOU DE SIGNIFICADO em 2026-08-23. Era "area acima de AREA_SUSPEITA", um
    # limiar calibrado no watershed e aplicado tambem ao detector, onde media outra coisa
    # (medido: com detector so 0,14% acendiam, e nenhum era ovo colado — eram as caixas
    # mais gordas da cauda normal). Agora e "esta no topo do ranking de anomalia desta
    # rodada", que e o que a revisao humana precisa achar.
    baseline = _MODELO is None
    for a in achados:
        contando = LINHA_CONTAGEM <= a.cy < LINHA_CONTAGEM + contador.dy
        id_ovo = ids_no_frame.get((a.cx, a.cy))
        marcado = (id_ovo in contador.anomalos) or (baseline and a.area > AREA_SUSPEITA)
        cor = (0, 140, 255) if marcado else (255, 255, 0)
        cv2.circle(frame, (int(a.cx), int(a.cy)), 12 if contando else 6, cor, -1)
        if id_ovo is not None:
            cv2.putText(frame, f"#{id_ovo}", (int(a.cx) + 14, int(a.cy) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
            cv2.putText(frame, f"#{id_ovo}", (int(a.cx) + 14, int(a.cy) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    texto = (f"total {contador.total}" if not baseline else
             f"total {contador.total}  +amontoados est {contador.amontoados}"
             f"  = {contador.total_estimado}")
    rodape = (f"marcados {len(contador.anomalos)}  dy {contador.dy:.1f}" if not baseline else
              f"blobs colados {contador.frac_suspeita:.1%}  dy {contador.dy:.1f}")
    for t, py, esc in ((texto, 60, 1.1), (rodape, 105, 0.8)):
        cv2.putText(frame, t, (20, py), cv2.FONT_HERSHEY_SIMPLEX, esc, (0, 0, 0), 5)
        cv2.putText(frame, t, (20, py), cv2.FONT_HERSHEY_SIMPLEX, esc, (255, 255, 255), 2)
    return frame


def salto_de_fps(fps, fps_proc=FPS_PROC):
    """Quantos frames do ARQUIVO cabem em um frame processado.

    Existe como funcao, e nao como uma linha dentro de frames_do_video(), porque duas
    partes do sistema precisam da MESMA conta: quem subamostra (aqui) e quem desfaz a
    subamostragem para achar um ovo pelo ID (estudio.py). Escrever a conta duas vezes e
    a armadilha 3 do ROADMAP.md — a mesma regra em dois lugares, divergindo em silencio.
    Ja mordeu este projeto quatro vezes."""
    return max(1, round((fps or 30.0) / fps_proc))


def frame_no_video(n_processado, inicio, salto):
    """Frame do arquivo que gerou o n-esimo frame processado.

    `n_processado` comeca em 1, porque e o que `Contador.frames` vale quando o cruzamento
    e gravado em `historico_ids` (o contador incrementa ANTES de olhar os achados)."""
    return inicio + (n_processado - 1) * salto


def frames_do_video(caminho, fps_proc=FPS_PROC, limite=None, inicio=0):
    """Gera frames ja subamostrados, a partir do frame `inicio` (0 = do comeco, como
    sempre — default preserva o comportamento antigo). Usa grab() nos descartados:
    nao decodifica a toa."""
    cap = cv2.VideoCapture(str(caminho))
    if not cap.isOpened():
        sys.exit(f"nao consegui abrir {caminho}")
    if inicio:
        cap.set(cv2.CAP_PROP_POS_FRAMES, inicio)
    salto = salto_de_fps(cap.get(cv2.CAP_PROP_FPS), fps_proc)
    i = lidos = 0
    while True:
        if i % salto:
            if not cap.grab():
                break
        else:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
            lidos += 1
            if limite and lidos >= limite:
                break
        i += 1
    cap.release()


def rodar(frames, overlay=None, progresso=False, cada_frame=None, ao_vivo=None,
          diagnostico=True):
    """cada_frame(n, contador) e chamado apos cada passo — e como o painel.py extrai a
    serie temporal sem reimplementar o laco.

    ao_vivo(n, contador, frame_desenhado) e chamado apos cada passo com o frame JA com
    o overlay desenhado (a mesma desenhar() do --overlay, sem redesenhar duas vezes) —
    e como a Contagem ao Vivo do Estudio mostra o video processando (PRD_ESTUDIO.md,
    tela 7) sem duplicar logica de desenho. Default None preserva o comportamento
    antigo por completo."""
    contador = Contador()
    escritor = None
    for n, frame in enumerate(frames):
        achados = detectar(frame)
        recorte = recortar(frame)
        contador.passo(achados, np.float32(cv2.cvtColor(recorte, cv2.COLOR_BGR2GRAY)),
                        recorte_cor=recorte if diagnostico else None)
        if cada_frame:
            cada_frame(n, contador)
        desenhado = None
        if overlay or ao_vivo:
            desenhado = desenhar(frame, achados, contador)
        if overlay:
            if escritor is None:
                h, w = desenhado.shape[:2]
                escritor = cv2.VideoWriter(
                    str(overlay), cv2.VideoWriter_fourcc(*"mp4v"), FPS_PROC, (w, h))
            escritor.write(desenhado)
        if ao_vivo:
            ao_vivo(n, contador, desenhado)
        if progresso and n and n % 250 == 0:
            print(f"  frame {n:5d}  total {contador.total}", flush=True)
    if escritor:
        escritor.release()
    return contador


# ---------------------------------------------------------------------------
# Calibracao
# ---------------------------------------------------------------------------

def calibrar(video, quantos=8):
    """Remede as constantes fisicas num video novo. Rodar em toda instalacao nova."""
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    areas, picos, desloc, anterior = [], [], [], None
    for i in range(quantos):
        cap.set(cv2.CAP_PROP_POS_FRAMES, round((i + 0.5) * total / quantos))
        ok, frame = cap.read()
        if not ok:
            continue
        recorte = recortar(frame)
        cinza = cv2.GaussianBlur(cv2.cvtColor(recorte, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        _, m = cv2.threshold(cinza, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        nucleo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, nucleo, iterations=2)
        picos.append(float(cv2.distanceTransform(m, cv2.DIST_L2, 5).max()))
        areas += [a.area for a in detectar(frame)]
        if anterior is not None:
            desloc.append(abs(cv2.phaseCorrelate(anterior, np.float32(cinza))[0][1]))
        anterior = np.float32(cinza)
    cap.release()

    print(f"amostras: {quantos} frames de {video}")
    print(f"AREA_OVO_PX       = {int(np.median(areas))}      # mediana de {len(areas)} regioes"
          f" (p10 {int(np.percentile(areas, 10))}, p90 {int(np.percentile(areas, 90))})")
    print(f"RAIO_EFETIVO_PX   = {int(min(picos))}        # menor pico da dist. transform"
          f" (faixa {min(picos):.0f}-{max(picos):.0f})")
    if desloc:
        print(f"DESLOC_NOMINAL_PX = {np.median(desloc):.1f}     # mediana do phaseCorrelate"
              f" entre frames espacados — NAO use, so confere a ordem de grandeza")
    print("\ncole os valores no topo de contador.py")


# ---------------------------------------------------------------------------
# Autoteste
# ---------------------------------------------------------------------------

# Eixos que reproduzem a AREA_OVO_PX medida (pi * 46 * 59 = 8.526 px2 antes da
# abertura). Sao do teste, nao do pipeline: servem para o ovo sintetico cair na mesma
# faixa de area do ovo real, senao o teste valida um regime que nao existe.
_SEMI_MENOR, _SEMI_MAIOR = 46, 59


_COR_CASCA = (240, 240, 240)
_COR_GEMA = (40, 190, 235)  # BGR de gema — matiz ~22 em HSV, dentro de HUE_GEMA


def _frame_sintetico(centros, gema=()):
    """Fundo preto, elipses brancas do tamanho medido do ovo.

    `gema` marca quais centros saem com cor de gema em vez de casca — e o ovo quebrado
    sintetico do autoteste do canal de diagnostico."""
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    for cx, cy in centros:
        cv2.ellipse(frame, (int(cx), int(cy)), (_SEMI_MENOR, _SEMI_MAIOR), 0, 0, 360,
                    _COR_GEMA if (cx, cy) in gema else _COR_CASCA, -1)
    return frame


def autoteste():
    # Sem modelo carregado, confianca_maxima() nao pode estourar nem inventar numero.
    assert confianca_maxima(_frame_sintetico([(700, 300)])) == 0.0

    # Guarda de calibracao: se alguem mexer nas constantes de area sem remedir, o ovo
    # isolado sai do intervalo valido e o teste avisa antes de virar erro silencioso.
    isolados = detectar(_frame_sintetico([(700, 300), (1000, 300)]))
    assert len(isolados) == 2, f"deteccao de ovos isolados falhou: {len(isolados)}"
    for a in isolados:
        assert AREA_MIN < a.area < AREA_SUSPEITA, f"ovo isolado com area fora da faixa: {a.area}"
        assert a.conf is None, "baseline nao tem confianca: inventar uma seria mentira"

    # Par encostado (5 px de sobreposicao) TEM que ser partido: e o caso comum na
    # esteira densa e o modo de falha dominante do projeto.
    n_colados = len(detectar(_frame_sintetico([(1000, 300), (1000 + 2 * _SEMI_MENOR - 5, 300)])))
    assert n_colados == 2, f"watershed nao partiu o par encostado: achou {n_colados}"

    # Teto conhecido, em teste executavel: sobreposicao profunda NAO e separavel pela
    # baseline. O que se exige aqui nao e acertar — e nao mentir: o blob tem que sair
    # marcado como suspeito, para o erro aparecer no diagnostico em vez de sumir.
    fundidos = detectar(_frame_sintetico([(1000, 300), (1000 + _SEMI_MENOR, 300)]))
    assert len(fundidos) == 1, f"esperava par profundo fundido, achou {len(fundidos)}"
    assert fundidos[0].area > AREA_SUSPEITA, "par fundido nao foi marcado como suspeito"

    # Guarda da estimativa de amontoado: ovo isolado NUNCA pode virar 2 (senao a
    # correcao infla a contagem no regime normal), e o par profundo fundido TEM que
    # virar 2 (senao a correcao nao serve para nada).
    assert ovos_no_blob(isolados[0].area) == 1, "ovo isolado nao pode contar como 2"
    assert ovos_no_blob(8426) == 1, "p90 da area de ovo isolado nao pode contar como 2"
    assert ovos_no_blob(fundidos[0].area) == 2, \
        f"par fundido tinha que estimar 2 ovos, estimou {ovos_no_blob(fundidos[0].area)}"

    # Contagem: 4 ovos descendo em posicoes distintas da esteira. Cada um pode cruzar a
    # linha uma unica vez — o teste falha tanto se perder quanto se duplicar. Os dois
    # ultimos estao encostados a 5 px: o watershed os separa, logo contam 2, e nenhum
    # deles pode entrar na estimativa de amontoado.
    iniciais = [(700, -200), (1450, -200), (1000, -200), (1000 + 2 * _SEMI_MENOR - 5, -200)]

    def sequencia():
        for i in range(60):
            yield _frame_sintetico([(cx, cy + i * DESLOC_NOMINAL_PX) for cx, cy in iniciais])

    ao_vivo_chamadas = []
    c = rodar(sequencia(), ao_vivo=lambda n, ct, fr: ao_vivo_chamadas.append((n, fr.shape)))
    assert c.total == 4, f"total: {c.total} != 4"
    assert c.amontoados == 0, f"4 ovos separaveis nao podem gerar amontoado: {c.amontoados}"
    assert c.total_estimado == 4, f"total_estimado: {c.total_estimado} != 4"
    assert len(ao_vivo_chamadas) == 60, "ao_vivo tem que ser chamado uma vez por frame"

    # Par profundo (sobreposicao de meio ovo) cruzando a linha: o watershed devolve UM
    # blob, entao total = 1 e a estimativa tem que recuperar o ovo escondido.
    def sequencia_fundida():
        for i in range(60):
            yield _frame_sintetico([(1000, -200 + i * DESLOC_NOMINAL_PX),
                                    (1000 + _SEMI_MENOR, -200 + i * DESLOC_NOMINAL_PX)])

    cf = rodar(sequencia_fundida())
    assert cf.total == 1, f"par fundido tinha que dar 1 cruzamento, deu {cf.total}"
    assert cf.amontoados == 1, f"estimativa nao recuperou o ovo escondido: {cf.amontoados}"
    assert cf.total_estimado == 2, f"total_estimado: {cf.total_estimado} != 2"

    # PRD_ESTUDIO.md secao 2.6 — ID por cruzamento: estritamente sequencial, sem
    # repeticao, total = ultimo ID atribuido. NAO e tracking: cada ID nasce e morre no
    # mesmo evento geometrico unico que incrementa o total.
    assert c.total == c.proximo_id - 1, "total tem que ser exatamente o ultimo ID atribuido"
    ids_vistos = [h.id for h in c.historico_ids]
    assert ids_vistos == list(range(1, c.total + 1)), \
        f"IDs tem que ser sequenciais sem repeticao: {ids_vistos}"

    # Achar o ovo pelo ID depende de duas identidades, e as duas sao testaveis sem video:
    # (1) o ID e o INDICE do cruzamento, entao historico_ids[N-1] e o ovo N — e o que
    # torna a busca O(1) e dispensa qualquer estrutura de indice;
    # (2) o n gravado junto e o numero do frame PROCESSADO, e frame_no_video() o traduz
    # de volta para o frame do arquivo. Se alguem trocar a base de 1 para 0 em qualquer
    # um dos dois lados, a tela passa a mostrar o frame errado sem errar nada visivel.
    assert c.historico_ids[0][0] == 1 and c.historico_ids[-1][0] == c.total
    assert all(c.historico_ids[k][0] == k + 1 for k in range(c.total)), \
        "historico_ids fora de ordem: a busca por ID indexa direto e passaria a mentir"
    # ---------------------------------------------------------------------
    # Canal de diagnostico (2026-08-23). O que este bloco tem que provar, em ordem de
    # importancia: (1) marcar NAO muda a contagem; (2) o sinal separa o ovo estranho;
    # (3) a fila e um orcamento, nao um limiar.
    # ---------------------------------------------------------------------
    quebrado = (1450, -200)
    iniciais_q = [(700, -200), quebrado, (1000, -200), (1000 + 2 * _SEMI_MENOR - 5, -200)]

    def sequencia_quebrado():
        for i in range(60):
            yield _frame_sintetico(
                [(cx, cy + i * DESLOC_NOMINAL_PX) for cx, cy in iniciais_q],
                gema=[(quebrado[0], quebrado[1] + i * DESLOC_NOMINAL_PX)])

    cq = rodar(sequencia_quebrado())
    cs = rodar(sequencia_quebrado(), diagnostico=False)
    # (1) A GARANTIA CENTRAL do canal: ligar o diagnostico nao move o numero. Se este
    # assert cair, marcar ovo passou a contaminar contar ovo, que e a unica coisa que o
    # produto entrega.
    assert cq.total == cs.total == 4, (cq.total, cs.total)
    assert [h.id for h in cq.historico_ids] == [h.id for h in cs.historico_ids]
    assert all(h.saturacao is None for h in cs.historico_ids), \
        "sem recorte_cor nao pode haver sinal de cor — o canal tem que ficar desligado"

    # (2) O ovo de gema tem que ser o mais amarelo dos quatro, com folga.
    por_id = {h.id: h for h in cq.historico_ids}
    amarelos = sorted(((h.amarelo, h.id) for h in cq.historico_ids), reverse=True)
    id_gema = amarelos[0][1]
    assert amarelos[0][0] > 0.5, f"gema sintetica devia saturar o sinal: {amarelos[0][0]}"
    assert amarelos[1][0] < 0.05, f"casca normal nao pode ter amarelo: {amarelos[1][0]}"
    assert por_id[id_gema].saturacao > max(
        h.saturacao for h in cq.historico_ids if h.id != id_gema)

    # (3) A fila e um ORCAMENTO com DOIS tetos: o absoluto (FILA_ANOMALIAS) e o
    # proporcional (FRACAO_MAX_FILA). Com 4 cruzamentos o proporcional manda, e pedir 99
    # continua devolvendo 1 — senao "os mais estranhos" viraria "todos".
    # O mais suspeito vem primeiro, com o motivo dito: sem o motivo, quem revisa olha 100
    # ovos sem saber o que procurar.
    fila = cq.fila_anomalias(quantos=2)
    assert len(fila) == 1, f"teto proporcional nao aplicado em 4 ovos: {fila}"
    assert fila[0]["id"] == id_gema, fila
    assert fila[0]["motivo"] in ("amarelo", "saturacao"), fila[0]
    assert len(cq.fila_anomalias(quantos=99)) == 1, "pedir mais nao pode furar o teto"
    assert cq.fila_anomalias(quantos=99)[0]["id"] == id_gema
    assert id_gema in cq.anomalos, "o ovo da fila tem que estar aceso ao vivo"

    # Baseline nao tem confianca, entao a confianca nao pode ranquear nada aqui.
    assert all(h.conf is None for h in cq.historico_ids)

    # Sinal SEM alcance dinamico nao pode marcar ninguem. Quatro ovos normais, todos com
    # amarelo 0,000: a fila tem que sair VAZIA, e nao trazer o primeiro da lista por
    # desempate de ordem de chegada (defeito real, visto numa rodada de 501 ovos).
    cn = rodar(sequencia())
    assert cn.total == 4
    assert all(h.amarelo == 0.0 for h in cn.historico_ids), \
        [h.amarelo for h in cn.historico_ids]
    fila_vazia = [m for m in cn.fila_anomalias(quantos=99) if m["motivo"] == "amarelo"]
    assert not fila_vazia, f"sinal sem alcance marcou alguem por empate: {fila_vazia}"

    assert salto_de_fps(30.0) == 6 and salto_de_fps(0) == 6, "fps ausente cai em 30"
    assert salto_de_fps(29.97) == 6 and salto_de_fps(5.0) == 1
    assert frame_no_video(1, 12528, 6) == 12528, "o 1o frame processado E o frame inicial"
    assert frame_no_video(2, 12528, 6) == 12534

    # Sem ao_vivo nem overlay, comportamento tem que ser IDENTICO ao de antes —
    # cruzamentos_no_frame/historico_ids sao aditivos, ninguem e obrigado a ler.
    c2 = rodar(sequencia())
    assert (c2.total, c2.amontoados) == (c.total, c.amontoados)

    print("autoteste ok — 4 ovos contados uma vez cada sem lado, par encostado partido,"
          " par profundo fundido recuperado pela estimativa de amontoado (1 + 1 = 2),"
          " ovo isolado nunca vira 2, IDs sequenciais por cruzamento, ao_vivo aditivo,"
          " ID indexa direto no historico e frame_no_video() volta ao frame do arquivo,"
          " canal de diagnostico separa o ovo de gema SEM mexer no total")


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("video", nargs="?")
    p.add_argument("--overlay", help="grava mp4 com ROI, janela de contagem e deteccoes")
    p.add_argument("--frame", type=int, help="processa so este frame e imprime as deteccoes")
    p.add_argument("--csv", help="destino do CSV com --frame")
    p.add_argument("--limite", type=int, help="processa so os N primeiros frames")
    p.add_argument("--inicio", type=int, default=0, help="frame do video onde comecar")
    p.add_argument("--calibrar", action="store_true", help="remede as constantes fisicas")
    p.add_argument("--definir-roi", action="store_true", help="seleciona a ROI na tela")
    p.add_argument("--modelo", help="peso .pt do detector treinado; sem isso, usa a baseline")
    p.add_argument("--conf", type=float,
                   help="limiar de confianca DESTE peso (obrigatorio com --modelo). "
                        "Sai da calibracao na validacao — campo conf_calibrada em "
                        "estudio/treinos.jsonl. Nao ha valor padrao: o limiar e do peso")
    p.add_argument("--autoteste", action="store_true")
    a = p.parse_args()

    if a.autoteste:
        autoteste()
        sys.exit()
    if not a.video:
        p.error("passe um video ou --autoteste")

    if a.modelo:
        if a.conf is None:
            p.error("--modelo exige --conf: o limiar e propriedade do peso. Pegue o "
                    "conf_calibrada dele em estudio/treinos.jsonl, ou calibre na "
                    "validacao pelo Estudio (aba Avaliacao, passo 1)")
        usar_modelo(a.modelo, a.conf)
        print(f"detector: {a.modelo} (conf {a.conf})")

    if a.calibrar:
        calibrar(a.video)
        sys.exit()

    if a.definir_roi:
        cap = cv2.VideoCapture(a.video)
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) // 2)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            sys.exit("nao consegui ler o frame do meio")
        r = cv2.selectROI("arraste a ROI e tecle ENTER", frame, showCrosshair=False)
        cv2.destroyAllWindows()
        print(f"ROI = {tuple(int(v) for v in r)}   # cole no topo de contador.py")
        sys.exit()

    if a.frame is not None:
        cap = cv2.VideoCapture(a.video)
        cap.set(cv2.CAP_PROP_POS_FRAMES, a.frame)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            sys.exit(f"nao consegui ler o frame {a.frame}")
        achados = detectar(frame)
        suspeitos = sum(1 for a in achados if a.area > AREA_SUSPEITA)
        print(f"frame {a.frame}: {len(achados)} deteccoes, {suspeitos} suspeitas de ovo colado")
        if a.csv:
            with open(a.csv, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["x", "y", "area"])
                w.writerows([(round(a.cx, 1), round(a.cy, 1), round(a.area)) for a in achados])
            print(f"csv: {a.csv}")
        sys.exit()

    print(f"processando {a.video} a {FPS_PROC} fps...")
    c = rodar(frames_do_video(a.video, limite=a.limite, inicio=a.inicio),
              overlay=a.overlay, progresso=True)
    print()
    print(f"frames:     {c.frames}")
    print(f"total:      {c.total}       (cru: 1 por blob que cruzou a linha)")
    print(f"amontoados: +{c.amontoados}      (est. por area, em {c.blobs_amontoados} blobs)")
    print(f"total est.: {c.total_estimado}       ESTIMATIVA — nao ha regua que confirme")
    print(f"colados:    {c.frac_suspeita:.1%} das deteccoes acima de {AREA_SUSPEITA:.0f} px2")
    if a.overlay:
        print(f"overlay:    {a.overlay}")

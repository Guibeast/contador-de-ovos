"""Degrau 2 do PLANO.md: detector treinado, porque a baseline classica falhou COM NUMERO.

A baseline erra -2,4% contra a regua (alvo 1%), e a causa e estrutural: ovo colado em ovo
vira um blob so. Watershed separa por forma; um detector aprende a aparencia do ovo
individual e nao depende do vale de contato aparecer na transformada de distancia.

Etapas, nesta ordem:

    python treino.py --preparar --frames 40   escolhe frames e pre-anota com a baseline
    python treino.py --rotular                voce corrige um por um (continua de onde parou)
    python treino.py --split                  monta train/val + data.yaml
    python treino.py --treinar                treina o YOLO nano
    python treino.py --autoteste

Por que lote pequeno e nao os 300 frames do PLANO.md secao 5: o plano manda parar quando a
curva erro x lote achatar, e nao da para saber onde ela achata sem o primeiro ponto. 40
frames x ~90 ovos = ~3.600 instancias, o suficiente para o primeiro sinal. Corrigir 300
frames antes de saber se 40 ja resolvem e o gasto que o proprio plano manda evitar.

Por que NAO treinar direto na pre-anotacao sem correcao humana: o modelo aprenderia a
reproduzir os erros da baseline, inclusive a oclusao — que e exatamente o que viemos
consertar. Pseudo-rotulo aqui treina o defeito.
"""

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np

import contador as C
import rotular as R

PASTA = Path("dataset")
LISTA = PASTA / "lote.txt"
VIDEO_PADRAO = "10mindeesteira.mp4"

# Quantos frames de video separam duas medicoes de deslocamento. A 8,3 px/frame isso da
# ~83 px por medicao — grande o bastante para o phaseCorrelate ter sinal, pequeno o
# bastante para a velocidade nao mudar dentro do intervalo (a esteira varia 30% ao longo
# dos 7 min, mas suavemente). Medir de 1 em 1 daria o mesmo resultado e custaria 10x.
PASSO_MEDICAO = 10

# Velocidade da esteira no ritmo NATIVO do video (nao no de processamento). Medida por
# phaseCorrelate entre pares de frames consecutivos em 40 pontos ao longo dos 7 min de
# 10mindeesteira.mp4: mediana 8,34 px/frame, faixa 7,08 a 9,61 (30% de variacao pico a
# pico). So serve de referencia para a guarda de sanidade — o corte usa o valor MEDIDO em
# cada intervalo, nunca este. Remedir em toda instalacao nova.
VELOCIDADE_MEDIANA_PX_FRAME = 8.34

# Fronteira treino/teste: 0:00-7:00 treina, 7:00-10:00 e reserva de teste e nunca vira
# dataset. Medida, nao arredondada: o video roda a 29,828395689781280 fps, entao
# 7 x 60 x 29,8283957 = 12.528,0 -> frame 12528. A justificativa completa (por que a
# divisao e GEOMETRICA e nao aleatoria: dois frames a 50 de distancia compartilham ~62%
# dos mesmos ovos, entao sortear treino/teste vazaria) esta no PLANO_SEMANA.md, segunda.
#
# 2026-08-17: a constante VEIO do estudio.py para ca, e virou o DEFAULT de
# escolher_frames(). Antes o default era None = video inteiro, e so o Estudio passava a
# fronteira — quem chamasse `treino.py --preparar` pela linha de comando puxava frame da
# reserva para o treino sem aviso nenhum. Guarda em caller nao protege: protege so o
# caller que lembrou. E a mesma familia do bug da margem duplicada em rotular.py
# (REGISTRO.md, 2026-08-17 tarde).
FRAME_RESERVA_TESTE = 12528


def cortar_sem_repeticao(video, inicio=0, fim=None, progresso=None):
    """Indices de frame em que NENHUM ovo aparece duas vezes, e nenhum ovo fica de fora.

    Por que nao serve cortar a cada N frames: a esteira varia 30% de velocidade ao longo
    dos 7 min (medido: 7,08 a 9,61 px/frame, mediana 8,34). Com passo fixo em tempo, o
    trecho lento repete ovo e o trecho rapido pula ovo, e nao da para saber qual dos dois
    aconteceu sem olhar frame a frame.

    O que este corte faz: acumula o deslocamento REAL medido por phaseCorrelate e marca um
    frame novo toda vez que a esteira andou exatamente uma ALTURA DE ZONA.

    Por que altura da zona (962 px) e nao altura do quadro (1080 px): o ovo so e rotulado
    quando o centro dele cai dentro do quadrado verde, que tem 59 px de folga em cima e
    embaixo. A faixa util de cada frame e portanto 1080 - 2x59 = 962 px. Espacando por
    1080 os ovos que caem nas folgas nao seriam rotulados em frame nenhum; espacando por
    962 as zonas se encaixam sem sobra e sem buraco, e cada ovo da esteira cai na zona de
    exatamente um frame.

    progresso(frac) e opcional — a tela do Estudio usa para a barra.
    """
    _, zy, _, zh = C.zona_rotulo()
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fim = total if fim is None else min(total, fim)
    x, y, w, h = C.ROI

    cortes, acumulado, passos = [inicio], 0.0, []
    cap.set(cv2.CAP_PROP_POS_FRAMES, inicio)
    ok, quadro = cap.read()
    if not ok:
        cap.release()
        return cortes
    cinza = lambda im: np.float32(cv2.cvtColor(im[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY))
    anterior, n = cinza(quadro), inicio

    while n + PASSO_MEDICAO < fim:
        for _ in range(PASSO_MEDICAO - 1):
            cap.grab()  # nao decodifica o que nao vai ser medido
        ok, quadro = cap.read()
        if not ok:
            break
        atual = cinza(quadro)
        (_, dy), _resp = cv2.phaseCorrelate(anterior, atual)
        dy = abs(dy)
        # Guarda: correlacao ruim (ovo escorregando, luz mudando, esteira parada) devolve
        # numero absurdo, e um numero absurdo aqui desalinha TODOS os cortes seguintes.
        # Fora de 0,5x a 1,5x do nominal do intervalo, usa a mediana do que ja foi medido.
        esperado = VELOCIDADE_MEDIANA_PX_FRAME * PASSO_MEDICAO
        if not (0.5 * esperado <= dy <= 1.5 * esperado):
            dy = float(np.median(passos)) if passos else esperado
        passos.append(dy)

        anterior, n = atual, n + PASSO_MEDICAO
        acumulado += dy
        while acumulado >= zh:
            # Interpola dentro do intervalo medido: o corte cai no frame em que a esteira
            # completou zh px, nao no fim do intervalo de 10 frames. Sem isso o erro seria
            # de ate 83 px (8,6% da zona) e se acumularia corte a corte.
            sobra = acumulado - zh
            frame_corte = int(round(n - sobra / (dy / PASSO_MEDICAO)))
            if frame_corte > cortes[-1] and frame_corte < fim:
                cortes.append(frame_corte)
            acumulado = sobra
        if progresso and n % (PASSO_MEDICAO * 50) == 0:
            progresso((n - inicio) / max(1, fim - inicio))
    cap.release()
    return cortes

FRACAO_VAL = 0.2
SEMENTE = 20260801  # split reprodutivel: mesmo lote, mesma divisao, entre execucoes


def cortes_cacheados(video, inicio=0, fim=None, progresso=None):
    """cortar_sem_repeticao() com cache em disco. Medir os 7 min leva ~3 min de CPU, e o
    resultado so muda se o VIDEO mudar — nao pode rodar a cada clique de botao no
    Estudio. O nome do cache carrega video, inicio, fim e a altura da zona: mexer em
    MARGEM_ZONA_PX ou na ROI invalida o cache sozinho, em vez de servir corte velho que
    nao encaixa mais."""
    _, _, _, zh = C.zona_rotulo()
    marca = f"{Path(video).stem}_{inicio}_{fim}_z{zh}"
    arquivo = PASTA / f"cortes_{marca}.txt"
    if arquivo.exists():
        return [int(l) for l in arquivo.read_text().split()]
    cortes = cortar_sem_repeticao(video, inicio, fim, progresso=progresso)
    PASTA.mkdir(parents=True, exist_ok=True)
    arquivo.write_text("\n".join(str(c) for c in cortes), encoding="utf-8")
    return cortes


def escolher_frames(video, quantos, fim_janela=FRAME_RESERVA_TESTE):
    """Frames sem ovo repetido entre si e que NAO sejam regua — regua e conjunto de teste.

    fim_janela (Estudio, PRD_ESTUDIO.md secao 2.7): so escolhe frames com indice <
    fim_janela. Reserva o resto do video (a partir dali) para a Contagem ao Vivo e para a
    regua, que nunca podem rodar sobre dado que o modelo treinou. Passe None de proposito
    para varrer o video inteiro — nao ha uso legitimo disso na rotulagem de treino.

    2026-08-03: os candidatos passaram a vir de cortes_cacheados() (deslocamento medido)
    em vez de um passo fixo em segundos. O passo fixo supunha velocidade constante e a
    esteira varia 30%, entao ele ora repetia ovo ora pulava ovo."""
    candidatos = [i for i in cortes_cacheados(video, 0, fim_janela)
                  if not R.ja_e_regua(video, i)]
    if len(candidatos) < quantos:
        print(f"aviso: so {len(candidatos)} frames sem ovo repetido disponiveis nesta "
              f"janela, pedidos {quantos}")
        return candidatos
    return _ordem_espalhada(candidatos)[:quantos]


def _ordem_espalhada(candidatos):
    """Ordena por afastamento maximo: o proximo frame e sempre o mais distante dos ja
    escolhidos.

    Duas propriedades, e as duas sao necessarias:

    1. Os N primeiros cobrem o video inteiro, nao o comeco dele. A iluminacao varia 21%
       ao longo dos 10 min (RELATORIO.md secao 3); um lote pequeno tirado so do inicio ve
       uma condicao de luz so. Com 40 frames isso era detalhe, com 10 nao e.
    2. Os N primeiros sao SUBCONJUNTO dos N+1 primeiros. E o que permite crescer o lote
       aos poucos: pedir 20 depois de rotular 10 mantem os 10 e acrescenta 10 novos, em
       vez de sortear outro conjunto e jogar fora o trabalho ja feito.

    Fatiar a lista em passos iguais da a propriedade 1 e falha na 2 — o passo muda quando
    'quantos' muda, e o conjunto inteiro se desloca.
    """
    if len(candidatos) < 2:
        return list(candidatos)
    ordem = [candidatos[0], candidatos[-1]]
    restantes = [c for c in candidatos if c not in ordem]
    while restantes:
        prox = max(restantes, key=lambda c: min(abs(c - o) for o in ordem))
        ordem.append(prox)
        restantes.remove(prox)
    return ordem


def preparar(video, quantos, fim_janela=FRAME_RESERVA_TESTE):
    """fim_janela: repassado a escolher_frames. O default e a reserva de teste, nao None —
    repassar None aqui anulava o default de escolher_frames e devolvia o vazamento."""
    PASTA.mkdir(parents=True, exist_ok=True)
    frames = escolher_frames(video, quantos, fim_janela=fim_janela)
    LISTA.write_text("\n".join(f"{video}\t{f}" for f in frames), encoding="utf-8")
    print(f"{len(frames)} frames escolhidos -> {LISTA}")
    print("cortados por deslocamento medido: nenhum ovo aparece em dois frames;"
          " frames de regua excluidos (viram conjunto de teste)")
    print(f"\nagora rode:  python treino.py --rotular")
    return frames


def pendentes():
    if not LISTA.exists():
        sys.exit("nenhum lote preparado — rode --preparar primeiro")
    itens = []
    for linha in LISTA.read_text(encoding="utf-8").splitlines():
        if not linha.strip():
            continue
        video, frame = linha.split("\t")
        base = R._nome_base(video, int(frame))
        if not (PASTA / "labels" / f"{base}.txt").exists():
            itens.append((video, int(frame)))
    return itens


# Confianca da PRE-ANOTACAO. Comecou em 0,25 pela logica de que ovo perdido custa mais que
# caixa sobrando — e isso estava errado na pratica, porque so vale enquanto o excesso for
# pequeno. Medido na ROI inteira dos 3 frames de regua (a zona tem 250 ovos e a ROI e 1,26x
# a area dela, logo ~315 esperados):
#
#   conf    lixo na margem alem da area    ovos perdidos por 250
#   0,25            +34                            6
#   0,40            +13                           11
#   0,45             +6                           14
#   0,50             +2                           15
#
# A 0,25 sao ~19 caixas falsas por frame, e cada uma exige decidir "isto e ovo?" antes de
# apagar — a decisao e mais cara que o clique. A 0,45 o lixo cai 6x e o custo sao ~5 ovos
# a mais para achar no olho. O lixo se concentra na MARGEM porque o lote 1 nao tinha
# nenhum ovo de borda: ali o detector nunca aprendeu nada. Isso deve melhorar sozinho
# quando o primeiro lote com ovo de borda entrar no treino — remedir entao.
CONF_PRE_ANOTACAO = 0.45
PESOS_PADRAO = Path("runs/detect/runs/ovo/weights/best.pt")


def rotular_lote(escala=0.6, pesos=None, conf=None):
    """Abre cada frame pre-anotado. Voce apaga o que sobrou, clica no que faltou, aperta
    's'. Continua de onde parou: um lote nao se faz de uma sentada.

    Pre-anota com o detector treinado quando existe peso, senao com o watershed. O
    detector perde metade dos ovos que o watershed perde, e ovo perdido e o erro caro
    para quem rotula."""
    conf = CONF_PRE_ANOTACAO if conf is None else conf
    pesos = Path(pesos) if pesos else PESOS_PADRAO
    if pesos.exists():
        C.usar_modelo(str(pesos), conf)
        print(f"pre-anotacao pelo detector {pesos} (conf {conf})")
        print("muito ovo falso? suba com --conf 0.55.  faltando ovo? desca com --conf 0.35.")
    else:
        print(f"sem peso em {pesos} — pre-anotacao pelo watershed")

    fila = pendentes()
    if not fila:
        print("lote completo — rode: python treino.py --split")
        return
    print(f"{len(fila)} frames pendentes. 's' salva e vai para o proximo, 'q' para a sessao.")
    print("REGRA: clique no CENTRO de todo ovo cujo centro esteja na imagem,"
          " inclusive ovo cortado pela borda.\n")
    for i, (video, frame) in enumerate(fila, 1):
        pre = [(a.cx, a.cy) for a in C.detectar(R.ler_frame(video, frame))]
        print(f"[{i}/{len(fila)}] frame {frame} — {len(pre)} pre-anotados")
        pontos, recorte = R.rotular(video, frame, pre, escala)
        if pontos is None:
            print(f"parou em {i - 1}/{len(fila)}. Rode --rotular de novo para continuar.")
            return
        R.salvar_dataset(R._nome_base(video, frame), pontos, recorte)
        mexeu = len(pontos) - len(pre)
        print(f"      salvo com {len(pontos)} ovos (pre-anotacao dava {len(pre)}, saldo {mexeu:+d})")
    print("\nlote completo — rode: python treino.py --split")


def split(semente=SEMENTE, quantos=None):
    """Divide os rotulos em treino e validacao.

    `semente` e parametro, e nao mais so a constante, por causa do EXPERIMENTO A (piso de
    ruido, REGISTRO.md 2026-08-23): treinar o MESMO lote com divisoes diferentes e medir a
    dispersao do resultado. Sem essa dispersao nenhum ponto da curva de aprendizado tem
    barra de erro, e a armadilha 4 do ROADMAP.md volta a acontecer — ler diferenca de
    instrumento como diferenca de modelo. O default e a constante, entao todo uso antigo
    continua identico.

    `quantos` corta o lote nos N primeiros da ordem embaralhada. Como a ordem so depende
    da semente, os lotes ficam ANINHADOS: os 8 estao dentro dos 16, que estao dentro dos
    24. Isso importa — curva feita com lotes disjuntos mistura "mais dado" com "outro
    dado", e a inclinacao deixa de significar o que se quer ler nela."""
    rotulos = sorted((PASTA / "labels").glob("*.txt"))
    if not rotulos:
        sys.exit("nenhum rotulo em dataset/labels — rode --rotular primeiro")
    imagens = [str((PASTA / "images" / f"{r.stem}.jpg").resolve()) for r in rotulos]
    random.Random(semente).shuffle(imagens)
    if quantos:
        if quantos > len(imagens):
            sys.exit(f"pedidos {quantos} frames, so ha {len(imagens)} rotulados")
        imagens = imagens[:quantos]
    corte = max(1, int(len(imagens) * FRACAO_VAL))
    val, treino = imagens[:corte], imagens[corte:]
    (PASTA / "val.txt").write_text("\n".join(val), encoding="utf-8")
    (PASTA / "train.txt").write_text("\n".join(treino), encoding="utf-8")
    (PASTA / "data.yaml").write_text(
        f"path: {PASTA.resolve()}\ntrain: train.txt\nval: val.txt\n"
        "names:\n  0: ovo\n", encoding="utf-8")

    n = sum(len(Path(r).read_text(encoding="utf-8").split("\n")) for r in rotulos)
    print(f"{len(treino)} treino / {len(val)} validacao — ~{n} instancias de ovo")
    print("ATENCAO: validacao sai do MESMO video, entao ela mede ajuste, nao generalizacao"
          "\npara outra granja. O numero que decide continua sendo avaliar.py contra a regua,"
          "\nque usa frames nunca vistos no treino.")
    print(f"\nagora rode:  python treino.py --treinar")


BATCH = 8

# Peso base de onde todo treino parte. Constante nomeada, e nao literal na assinatura de
# treinar(), porque o Estudio precisa MOSTRAR qual e antes de disparar o treino e gravar
# qual foi depois — tres lugares lendo o mesmo valor. Havia dois .pt no disco (yolo11n e
# yolo26n) e nenhum registro de qual produziu o peso atual: todos os registros de
# treinos.jsonl saiam com "modelo": None (achado de 2026-08-23).
MODELO_PADRAO = "yolo11n.pt"


def epocas_efetivas(epocas, n_treino):
    """O que treina o modelo e o numero de PASSOS de gradiente, nao de epocas: com 8
    imagens e batch 8 cada epoca vale UM passo. O lote 1 (32 imagens) dava 4 passos por
    epoca, entao as mesmas 80 epocas renderam 320 passos la e 80 aqui. Medido: a 80
    epocas o lote 2 saiu com confianca MAXIMA de 0,045 — detectava o ovo (recall 0,985)
    e nao sabia dizer que era ovo, o que zera qualquer limiar util. Por isso as epocas
    crescem quando o lote encolhe.

    Funcao separada de treinar() para o Estudio poder mostrar a MESMA conta antes de
    disparar o treino, sem reimplementar a formula (PRD_ESTUDIO.md secao 2.2)."""
    return max(epocas, int(epocas * 32 / max(1, n_treino)))


def passos_gradiente(epocas, n_treino, batch=BATCH):
    return epocas * max(1, n_treino) // batch


def _contar_imagens(lista_txt):
    """Conta LINHAS do arquivo de lista (um caminho absoluto por linha), nunca
    palavras: split() bare quebra por qualquer espaco, e o caminho deste projeto TEM
    espaco ("Area de Trabalho"). Bug real, medido no treino da Fase 2 do Estudio
    (2026-08-02): a contagem por split() dava 12 para 4 imagens reais (cada caminho
    virava 3 tokens), o que ENCOLHIA epocas_efetivas na proporcao inversa."""
    if not lista_txt.exists():
        return 0
    return len([l for l in lista_txt.read_text(encoding="utf-8").splitlines() if l.strip()])


def treinar(epocas=80, imgsz=960, modelo=MODELO_PADRAO):
    """imgsz=960 e nao 640: o recorte da ROI tem 1080 px de largura e o ovo tem ~92 px.
    A 640 o ovo cai para ~54 px, ainda detectavel, mas o que precisamos e separar ovos
    ENCOSTADOS — e a fronteira entre dois ovos colados e o primeiro detalhe que some ao
    reduzir. Se 960 couber na GPU, nao ha razao para pagar essa perda.

    Devolve um dict com os numeros usados (n_treino, epocas, passos) — o Estudio grava
    isso em treinos.jsonl em vez de reanalisar stdout."""
    from ultralytics import YOLO

    dados = PASTA / "data.yaml"
    if not dados.exists():
        sys.exit("sem data.yaml — rode --split primeiro")
    n_treino = _contar_imagens(PASTA / "train.txt")
    epocas_ef = epocas_efetivas(epocas, n_treino)
    passos = passos_gradiente(epocas_ef, n_treino)
    print(f"{n_treino} imagens de treino -> {epocas_ef} epocas (~{passos} passos de gradiente)")
    # A paciencia acompanha a escala: 20 epocas de paciencia sao 20 passos num lote
    # pequeno, e o treino morre antes de convergir.
    # workers=0 — o carregamento roda no proprio processo, sem subprocesso nenhum.
    #
    # MEDIDO em 2026-08-23, e nao e preferencia: o Estudio dispara o treino de dentro de
    # uma THREAD do servidor HTTP, e no Windows o Ultralytics gera os workers por spawn
    # (cada um reimporta torch e registra na CUDA). O primeiro treino da fila passou em
    # 207 s; o SEGUNDO travou — 10 min sem escrever uma linha de results.csv, GPU a 2% e
    # 26 processos filhos vivos e ociosos presos na GPU. Nao e lentidao, e impasse na
    # abertura do dataloader.
    #
    # Custo de tirar os workers: nenhum aqui. O lote tem dezenas de imagens e a etapa cara
    # e a GPU, nao a leitura — worker existe para alimentar treino grande.
    #
    # Isto NAO muda o resultado do treino, so quem carrega o dado: a ordem e semeada e os
    # gradientes sao os mesmos. Por isso os pontos medidos antes e depois desta linha
    # continuam comparaveis entre si.
    YOLO(modelo).train(data=str(dados.resolve()), epochs=epocas_ef, imgsz=imgsz,
                       batch=BATCH, device=0, project="runs", name="ovo", exist_ok=True,
                       patience=max(20, epocas_ef // 4), workers=0)
    # O caminho vem de PESOS_PADRAO e nao escrito a mao: o Ultralytics resolve
    # project="runs" relativo ao runs_dir DELE, entao o save_dir real e
    # runs/detect/runs/ovo/ — nao o runs/ovo/ que estas duas linhas anunciavam ate
    # 2026-08-17. Mensagem que manda o leitor a um caminho inexistente e pior que
    # mensagem nenhuma.
    print(f"\ntreinado. O peso fica em {PESOS_PADRAO}")
    print(f"agora mede contra a regua:  python avaliar.py --modelo {PESOS_PADRAO}")
    # `modelo` volta no dict porque ate 2026-08-23 ninguem gravava com que peso base o
    # treino saiu: treinos.jsonl tinha "modelo": None em todos os registros, e ha mais de
    # um .pt no disco (yolo11n e yolo26n). Numero sem procedencia nao entra (Lei 3), e
    # curva de aprendizado comparando pontos de modelos base diferentes nao mede nada.
    return {"n_treino": n_treino, "epocas_pedidas": epocas, "epocas_efetivas": epocas_ef,
            "passos_gradiente": passos, "imgsz": imgsz, "batch": BATCH, "modelo": modelo}


def autoteste():
    import tempfile
    global PASTA, LISTA
    tmp = Path(tempfile.mkdtemp())
    PASTA, LISTA = tmp, tmp / "lote.txt"
    (PASTA / "labels").mkdir(parents=True)
    (PASTA / "images").mkdir(parents=True)

    # Lote cresce sem refazer trabalho: os N primeiros tem que ser subconjunto dos N+k
    # primeiros, senao pedir 20 depois de rotular 10 sorteia outro conjunto e joga fora
    # os 10 ja feitos. E tem que cobrir o video todo, nao so o comeco.
    cand = list(range(0, 1000, 10))
    ordem = _ordem_espalhada(cand)
    assert sorted(ordem) == cand, "ordem espalhada perdeu ou duplicou candidato"
    for n in (2, 5, 10, 25):
        assert set(ordem[:n]) <= set(ordem[:n + 1]), f"prefixo {n} nao e subconjunto de {n+1}"
    assert max(ordem[:6]) - min(ordem[:6]) >= 0.9 * (cand[-1] - cand[0]), \
        "lote pequeno ficou concentrado num trecho do video"
    assert _ordem_espalhada(cand) == ordem, "ordem espalhada nao e deterministica"

    # --- Corte sem ovo repetido (2026-08-03) -------------------------------------
    # Roda sobre o cache do video real: medir de novo custa 3 min e o que precisa ser
    # garantido e a PROPRIEDADE do corte, nao o ato de medir.
    _, _, _, zh = C.zona_rotulo()
    cortes = cortes_cacheados(VIDEO_PADRAO, 0, 12528)
    assert cortes == sorted(set(cortes)), "cortes tem que ser crescentes e sem repeticao"
    passos_frames = [b - a for a, b in zip(cortes, cortes[1:])]

    # A invariante que o corte existe para garantir: entre dois cortes a esteira anda uma
    # altura de zona. Se andasse menos, ovo apareceria em dois frames (dataset com o mesmo
    # ovo duas vezes, e o modelo decora em vez de generalizar). Se andasse mais, ovo
    # nenhum seria rotulado naquela faixa. A tolerancia de 12% cobre o erro de interpolar
    # dentro do intervalo de PASSO_MEDICAO frames.
    for p in passos_frames:
        andado = p * VELOCIDADE_MEDIANA_PX_FRAME
        assert 0.88 * zh <= andado <= 1.12 * zh, \
            f"corte de {p} frames anda {andado:.0f} px, fora da zona de {zh} px"

    # O passo NAO pode ser constante: se fosse, a medicao nao estaria sendo usada e
    # tinhamos voltado ao passo fixo que a esteira de velocidade variavel desalinha.
    assert len(set(passos_frames)) > 1, \
        "passo constante — o deslocamento medido nao esta sendo usado"

    # Cache: segunda chamada devolve o mesmo, sem remedir.
    assert cortes_cacheados(VIDEO_PADRAO, 0, 12528) == cortes, "cache divergiu"

    # A zona perdeu a folga lateral (decisao de 2026-08-03) e tem que cobrir a largura
    # INTEIRA da ROI — senao a avaliacao volta a medir uma faixa mais estreita que a
    # producao conta, que foi o bug que derrubou as reguas v2.
    zx, _, zw, _ = C.zona_rotulo()
    assert (zx, zw) == (C.ROI[0], C.ROI[2]), "folga lateral voltou para a zona"

    # Frame que ja e regua nunca entra no dataset: treinar no proprio teste nao mede nada.
    reguas = sorted(Path("verdade").glob("10mindeesteira_f*_anotador.csv"))
    if reguas:
        escolhidos = escolher_frames(VIDEO_PADRAO, 200)
        for r in reguas:
            n = int(r.stem.split("_f")[1].split("_")[0])
            assert n not in escolhidos, f"frame de regua {n} vazou para o dataset"

    # Regressao do bug real medido na Fase 2 do Estudio: caminho absoluto com espaco
    # ("Area de Trabalho") nao pode inflar a contagem de imagens de treino.
    (PASTA / "_teste_espaco.txt").write_text(
        "C:\\Users\\x\\Area de Trabalho\\a.jpg\nC:\\Users\\x\\Area de Trabalho\\b.jpg\n",
        encoding="utf-8")
    assert _contar_imagens(PASTA / "_teste_espaco.txt") == 2, \
        "contagem de imagens quebrou com espaco no caminho"

    # fim_janela restringe ao prefixo do video (reserva de teste, PRD_ESTUDIO.md 2.7).
    # Desde 2026-08-17 ele e o DEFAULT: a guarda do vazamento mora no default, nao no
    # caller, senao protege so o caller que lembrou — foi assim que a CLI vazava.
    com_janela = escolher_frames(VIDEO_PADRAO, 999999, fim_janela=FRAME_RESERVA_TESTE)
    assert com_janela and max(com_janela) < FRAME_RESERVA_TESTE, \
        "fim_janela vazou frame da reserva"
    assert escolher_frames(VIDEO_PADRAO, 999999) == com_janela, \
        "o default de escolher_frames deixou de ser a reserva de teste"
    assert max(escolher_frames(VIDEO_PADRAO, 999999, fim_janela=None)) >= FRAME_RESERVA_TESTE, \
        "fim_janela=None parou de varrer o video inteiro — o escape hatch sumiu"

    # Nao ha mais guarda de espacamento em segundos aqui: quem garante que dois frames
    # nao repetem ovo e cortar_sem_repeticao(), que mede o deslocamento real e tem guarda
    # propria neste mesmo autoteste. O que escolher_frames() deve garantir e mais fraco e
    # e o que se testa: toda escolha sai da lista de cortes, sem inventar indice.
    cortes = set(cortes_cacheados(VIDEO_PADRAO, 0, None))
    assert set(escolher_frames(VIDEO_PADRAO, 10)) <= cortes, \
        "escolher_frames devolveu frame que nao esta na lista de cortes"

    # pendentes() so lista o que ainda nao tem rotulo — e o que faz --rotular continuar.
    LISTA.write_text("v.mp4\t10\nv.mp4\t20", encoding="utf-8")
    assert len(pendentes()) == 2
    (PASTA / "labels" / f"{R._nome_base('v.mp4', 10)}.txt").write_text("0 .5 .5 .1 .1")
    assert pendentes() == [("v.mp4", 20)], pendentes()

    # split reprodutivel e disjunto
    for i in range(10):
        (PASTA / "labels" / f"i{i}.txt").write_text("0 .5 .5 .1 .1")
        (PASTA / "images" / f"i{i}.jpg").write_text("x")
    split()
    tr = set((PASTA / "train.txt").read_text(encoding="utf-8").split("\n"))
    va = set((PASTA / "val.txt").read_text(encoding="utf-8").split("\n"))
    assert not (tr & va), "imagem em treino E validacao — metrica de validacao mentiria"
    assert va, "validacao vazia"
    split()
    assert va == set((PASTA / "val.txt").read_text(encoding="utf-8").split("\n")), \
        "split nao reprodutivel entre execucoes"

    # Curva de aprendizado (EXPERIMENTO B): os lotes tem que ser ANINHADOS. Se o lote de 4
    # nao estiver contido no de 6, a curva compara "mais dado" com "outro dado" e a
    # inclinacao deixa de responder a pergunta que a curva existe para responder.
    def _lote(n, semente=SEMENTE):
        split(semente=semente, quantos=n)
        return set((PASTA / "train.txt").read_text(encoding="utf-8").split("\n")) | \
               set((PASTA / "val.txt").read_text(encoding="utf-8").split("\n"))

    l4, l6, l10 = _lote(4), _lote(6), _lote(10)
    assert len(l4) == 4 and len(l6) == 6 and len(l10) == 10, (len(l4), len(l6), len(l10))
    assert l4 < l6 < l10, "lotes da curva nao sao aninhados"

    # Semente diferente TEM que dar divisao diferente, senao o EXPERIMENTO A (piso de
    # ruido) mede zero por construcao e a curva sai sem barra de erro.
    split(semente=SEMENTE)
    va_a = (PASTA / "val.txt").read_text(encoding="utf-8")
    split(semente=SEMENTE + 1)
    assert va_a != (PASTA / "val.txt").read_text(encoding="utf-8"), \
        "semente nova deu a mesma validacao: o piso de ruido sairia falsamente zero"
    split()  # devolve o estado ao default, para nao vazar para o resto do autoteste

    print("autoteste ok — regua fora do dataset, espacamento, retomada, split disjunto,"
          " lotes da curva aninhados, semente muda a divisao")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--video", default=VIDEO_PADRAO)
    p.add_argument("--preparar", action="store_true")
    p.add_argument("--frames", type=int, default=40)
    p.add_argument("--rotular", action="store_true")
    p.add_argument("--split", action="store_true")
    p.add_argument("--treinar", action="store_true")
    p.add_argument("--epocas", type=int, default=80)
    p.add_argument("--escala", type=float, default=0.6)
    p.add_argument("--pesos", help="detector para pre-anotar (padrao: o ultimo treinado)")
    p.add_argument("--conf", type=float,
                   help=f"confianca da pre-anotacao (padrao {CONF_PRE_ANOTACAO}); "
                        "suba se vier ovo falso, desca se faltar ovo")
    p.add_argument("--autoteste", action="store_true")
    a = p.parse_args()

    if a.autoteste:
        autoteste()
    elif a.preparar:
        preparar(a.video, a.frames)
    elif a.rotular:
        rotular_lote(a.escala, a.pesos, a.conf)
    elif a.split:
        split()
    elif a.treinar:
        treinar(a.epocas)
    else:
        p.error("escolha uma etapa: --preparar, --rotular, --split, --treinar")

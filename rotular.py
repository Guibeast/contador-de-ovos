"""Marca ovos num frame com o mouse. Serve para duas coisas diferentes.

    --regua       verdade-terreno: tela limpa, zero assistencia, clique tudo do zero.
                  E a referencia contra a qual o contador e medido. Se ela vier
                  assistida pelo modelo, herda os erros dele — que sao justamente os
                  que queremos medir (PLANO.md secao 3).
                  Regra unica: CLIQUE NO CENTRO DO OVO. Vale se o centro cair dentro
                  do quadrado verde, ainda que metade do ovo fique para fora. Clique
                  fora do quadrado e recusado. E a mesma regra que na_zona() aplica a
                  deteccao — se as duas divergirem, o erro medido troca de sinal.

    --dataset     rotulo de treino: carrega as deteccoes do contador.py como pontos
                  ja postos, e voce so apaga o que sobrou e clica no que faltou.
                  Corrigir e 5-10x mais rapido que rotular do zero.

Os dois conjuntos sao disjuntos por construcao: um frame usado como regua nunca vira
treino, e o script recusa. Modelo avaliado no proprio dado de treino nao mede nada.

Uso:
    python rotular.py 10mindeesteira.mp4 --frame 8210 --regua --contador anotador
    python contador.py 10mindeesteira.mp4 --frame 3000 --csv _pre.csv
    python rotular.py 10mindeesteira.mp4 --frame 3000 --dataset --pre _pre.csv
    python rotular.py --autoteste

Teclas:  clique esq = marca ovo | clique dir = apaga o mais proximo
         z = desfaz | s = salva | q = sai sem salvar | +/- = zoom
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

from contador import CAIXA_OVO_PX, MARGEM_ZONA_PX, ROI, na_zona, recortar, zona_rotulo

PASTA_REGUA = Path("verdade")
PASTA_DATASET = Path("dataset")
RAIO_CLIQUE_PX = 60  # tolerancia do clique direito para achar o ponto a apagar


def _nome_base(video, frame):
    return f"{Path(video).stem}_f{frame}"


def caminho_regua(video, frame, contador):
    return PASTA_REGUA / f"{_nome_base(video, frame)}_{contador}.csv"


def ja_e_regua(video, frame):
    """Existe alguma contagem de referencia deste frame? Entao ele nao pode virar treino."""
    return any(PASTA_REGUA.glob(f"{_nome_base(video, frame)}_*.csv"))


def ler_pontos(caminho):
    """Le tanto a regua quanto o CSV do contador.py. Ignora a linha de procedencia."""
    with open(caminho, newline="", encoding="utf-8") as f:
        linhas = [l for l in f if not l.lstrip().startswith("#")]
    return [(float(r["x"]), float(r["y"])) for r in csv.DictReader(linhas)]


def salvar_regua(caminho, pontos, video, frame, contador):
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([f"# video={video} frame={frame} contador={contador} n={len(pontos)}"])
        w.writerow(["x", "y"])
        w.writerows([(round(x, 1), round(y, 1)) for x, y in pontos])


def salvar_dataset(base, pontos, recorte):
    """Grava o recorte da ROI e os rotulos YOLO normalizados pelo recorte.

    Normaliza pelo RECORTE e nao pelo quadro inteiro porque e o recorte que o detector
    vai receber em producao. Rotulo normalizado pela imagem errada treina o modelo
    para uma geometria que nunca vai existir.
    """
    (PASTA_DATASET / "images").mkdir(parents=True, exist_ok=True)
    (PASTA_DATASET / "labels").mkdir(parents=True, exist_ok=True)
    h, w = recorte.shape[:2]
    cv2.imwrite(str(PASTA_DATASET / "images" / f"{base}.jpg"), recorte,
                [cv2.IMWRITE_JPEG_QUALITY, 92])
    cx_ovo, cy_ovo = CAIXA_OVO_PX
    with open(PASTA_DATASET / "labels" / f"{base}.txt", "w", encoding="utf-8") as f:
        for x, y in pontos:
            f.write(f"0 {x / w:.6f} {y / h:.6f} {cx_ovo / w:.6f} {cy_ovo / h:.6f}\n")


class Tela:
    """Estado da rotulagem. Coordenadas guardadas sempre no recorte em resolucao plena;
    a escala e so de exibicao, senao o zoom vira erro de rotulo."""

    def __init__(self, recorte, pontos=(), escala=0.6, so_na_zona=False):
        self.recorte = recorte
        self.pontos = list(pontos)
        self.escala = escala
        self.desfeitos = []
        self.so_na_zona = so_na_zona

    def zona(self):
        """Zona em coordenadas do recorte. Derivada de zona_rotulo() de proposito: e a
        MESMA funcao que na_zona() aplica a deteccao em avaliar.py. Recalcular a margem
        aqui a mao foi exatamente o bug: em 2026-08-03 a folga lateral saiu de
        zona_rotulo() e ficou aqui, entao o humano era PROIBIDO de clicar nos 59 px de
        cada lateral enquanto a deteccao naquela faixa continuava contando. Erro medido
        vira falso positivo do sistema por construcao."""
        zx, zy, zw, zh = zona_rotulo(ROI)
        return zx - ROI[0], zy - ROI[1], zw, zh

    def dentro_da_zona(self, x, y):
        zx, zy, zw, zh = self.zona()
        return zx <= x <= zx + zw and zy <= y <= zy + zh

    def clique(self, evento, sx, sy, *_):
        x, y = sx / self.escala, sy / self.escala
        if evento == cv2.EVENT_LBUTTONDOWN:
            # Na regua o clique fora da zona e recusado, nao so desencorajado: a regra
            # em texto ja falhou uma vez. Dois contadores do f8210 divergiram 13,95%
            # porque "ovo INTEIRO dentro do quadrado" foi lido como "caixa inteira
            # dentro" por um e "centro dentro" pelo outro — e na_zona() usa o centro.
            # Os 12 ovos em disputa estavam todos a <=42,7 px da borda. Fora da faixa
            # ambigua os dois bateram 73 a 73, 0,00%.
            if self.so_na_zona and not self.dentro_da_zona(x, y):
                return
            self.pontos.append((x, y))
            self.desfeitos.clear()
        elif evento == cv2.EVENT_RBUTTONDOWN and self.pontos:
            d = [np.hypot(px - x, py - y) for px, py in self.pontos]
            i = int(np.argmin(d))
            if d[i] < RAIO_CLIQUE_PX:
                self.desfeitos.append(("apagado", i, self.pontos.pop(i)))

    def desfazer(self):
        if self.desfeitos:
            _, i, p = self.desfeitos.pop()
            self.pontos.insert(i, p)
        elif self.pontos:
            self.pontos.pop()

    def render(self, legenda=True):
        """legenda=False omite o texto desenhado por cima da foto. A janela do OpenCV
        precisa dele (nao tem outro lugar para por), o Estudio nao: la o contador e a
        regra ja estao em HTML ao lado, e texto queimado no JPEG so tapa ovo."""
        img = self.recorte.copy()
        # O quadrado da zona so existe na REGUA. La a pergunta e "o centro cai dentro do
        # quadrado?", e na_zona() aplica o mesmo filtro a deteccao, entao os dois lados
        # ficam comparaveis — e para isso a margem precisa estar visivel.
        #
        # No DATASET nao ha quadrado: tela limpa, e a regra passa a ser "o centro do ovo
        # esta na imagem?". Ovo cortado pela borda com centro visivel ENTRA no treino.
        # Isso reverte a decisao de 2026-08-01 ("ovo cortado pela borda nao deve ser
        # rotulado"), e a razao e que aquela decisao mirava a fatia fina: um ovo com o
        # centro dentro do quadro esta pelo menos metade visivel, e a fatia fina tem o
        # centro FORA, logo continua excluida pela propria regra do centro. As duas
        # decisoes nunca discordaram de geometria, so de redacao.
        if self.so_na_zona:
            zx, zy, zw, zh = self.zona()
            escuro = (img * 0.4).astype(img.dtype)
            escuro[zy:zy + zh, zx:zx + zw] = img[zy:zy + zh, zx:zx + zw]
            img = escuro
            cv2.rectangle(img, (zx, zy), (zx + zw, zy + zh), (0, 255, 0), 2)
        cx, cy = CAIXA_OVO_PX
        for x, y in self.pontos:
            cv2.circle(img, (int(x), int(y)), 7, (0, 255, 255), -1)
            cv2.rectangle(img, (int(x - cx / 2), int(y - cy / 2)),
                          (int(x + cx / 2), int(y + cy / 2)), (0, 200, 255), 1)
        img = cv2.resize(img, None, fx=self.escala, fy=self.escala,
                         interpolation=cv2.INTER_AREA)
        if not legenda:
            return img
        regra = ("clique no CENTRO do ovo — vale se o centro cair no quadrado,"
                 " mesmo com metade do ovo para fora")
        livre = ("clique no CENTRO de todo ovo — vale se o CENTRO estiver na imagem,"
                 " mesmo com o ovo cortado pela borda")
        linhas = [f"{len(self.pontos)} ovos   [esq marca | dir apaga | z desfaz | s salva | q sai]",
                  regra if self.so_na_zona else livre]
        for i, txt in enumerate(linhas):
            y = 30 + i * 26
            cv2.putText(img, txt, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
            cv2.putText(img, txt, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        return img


def ler_frame(video, indice):
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, indice)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        sys.exit(f"nao consegui ler o frame {indice} de {video}")
    return frame


def rotular(video, indice, pontos_iniciais=(), escala=0.6, so_na_zona=False):
    recorte = recortar(ler_frame(video, indice), ROI)
    x0, y0 = ROI[0], ROI[1]
    tela = Tela(recorte, [(px - x0, py - y0) for px, py in pontos_iniciais], escala,
                so_na_zona)

    janela = f"{Path(video).name} frame {indice}"
    cv2.namedWindow(janela)
    cv2.setMouseCallback(janela, tela.clique)
    while True:
        cv2.imshow(janela, tela.render())
        k = cv2.waitKey(20) & 0xFF
        if k == ord("q"):
            cv2.destroyAllWindows()
            return None, recorte
        if k == ord("s"):
            cv2.destroyAllWindows()
            return tela.pontos, recorte
        if k == ord("z"):
            tela.desfazer()
        elif k in (ord("+"), ord("=")):
            tela.escala = min(1.2, tela.escala + 0.1)
        elif k == ord("-"):
            tela.escala = max(0.3, tela.escala - 0.1)


# ---------------------------------------------------------------------------

def autoteste():
    import tempfile

    global PASTA_REGUA, PASTA_DATASET
    tmp = Path(tempfile.mkdtemp())
    PASTA_REGUA, PASTA_DATASET = tmp / "verdade", tmp / "dataset"

    recorte = np.zeros((1080, 1140, 3), dtype=np.uint8)
    tela = Tela(recorte, escala=0.5)

    # clique esquerdo em coordenada de TELA vira coordenada de RECORTE dividida pela
    # escala: se isso quebrar, todo rotulo sai deslocado e o modelo treina torto.
    tela.clique(cv2.EVENT_LBUTTONDOWN, 100, 200)
    assert tela.pontos == [(200.0, 400.0)], tela.pontos

    tela.clique(cv2.EVENT_LBUTTONDOWN, 300, 300)
    assert len(tela.pontos) == 2
    tela.desfazer()
    assert len(tela.pontos) == 1, "z nao desfez o ultimo clique"

    # clique direito perto apaga; longe nao apaga
    tela.clique(cv2.EVENT_RBUTTONDOWN, 500, 500)
    assert len(tela.pontos) == 1, "clique direito longe apagou ponto que nao devia"
    tela.clique(cv2.EVENT_RBUTTONDOWN, 100, 200)
    assert tela.pontos == [], "clique direito perto nao apagou"
    tela.desfazer()
    assert len(tela.pontos) == 1, "z nao restaurou o ponto apagado"

    # Guarda de zona da regua: o centro na borda do quadrado VALE (metade do ovo pode
    # ficar de fora), um pixel alem NAO. Foi a leitura errada dessa fronteira que
    # produziu 13,95% de divergencia entre dois contadores no f8210.
    m = MARGEM_ZONA_PX
    h, w = recorte.shape[:2]
    guardada = Tela(recorte, escala=1.0, so_na_zona=True)
    for x, y, vale in ((0, m, True), (w, h - m, True), (w // 2, h // 2, True),
                       (0, h // 2, True), (w, h // 2, True),
                       (w // 2, m - 1, False), (w // 2, h - m + 1, False)):
        antes = len(guardada.pontos)
        guardada.clique(cv2.EVENT_LBUTTONDOWN, x, y)
        aceitou = len(guardada.pontos) > antes
        assert aceitou == vale, f"clique em ({x},{y}): aceitou={aceitou}, esperado={vale}"
    assert len(guardada.pontos) == 5, guardada.pontos

    # A invariante que importa: a guarda do clique humano e o filtro que avaliar.py
    # aplica a deteccao tem que concordar PONTO A PONTO. Se divergirem, o erro medido
    # troca de sinal sem ninguem perceber — foi o que aconteceu na faixa lateral.
    for x, y in ((0, 0), (0, m), (w, h - m), (w // 2, h // 2), (w, h // 2), (w // 2, h)):
        p_abs = (x + ROI[0], y + ROI[1])
        assert guardada.dentro_da_zona(x, y) == bool(na_zona([p_abs], ROI)), \
            f"guarda do clique e na_zona() divergem em {p_abs}"

    # No dataset a guarda fica desligada: ovo de borda precisa entrar no treino.
    livre = Tela(recorte, escala=1.0, so_na_zona=False)
    livre.clique(cv2.EVENT_LBUTTONDOWN, m - 1, h // 2)
    assert len(livre.pontos) == 1, "modo dataset recusou clique de borda"

    # Tela limpa no dataset: sem quadrado e sem escurecer a margem. O canto tem que sair
    # com o brilho original, senao a margem voltou e quem rotula evita clicar nela — foi
    # assim que o lote 1 ficou sem nenhum ovo de borda.
    sem_zona = Tela(recorte, escala=1.0, so_na_zona=False).render()
    com_zona = Tela(recorte, escala=1.0, so_na_zona=True).render()
    assert (sem_zona[2, 2] == recorte[2, 2]).all(), "modo dataset ainda escurece a margem"
    assert (sem_zona != com_zona).any(), "modo regua perdeu o quadrado da zona"

    # legenda=False e o que o Estudio usa: sem texto queimado por cima da foto. A faixa
    # de cima tem que sair identica ao recorte, senao voltou a tapar ovo.
    limpa = Tela(recorte, escala=1.0, so_na_zona=False).render(legenda=False)
    assert (limpa == recorte).all(), "render(legenda=False) ainda desenha na imagem"
    assert (limpa != sem_zona).any(), "render(legenda=True) parou de desenhar a legenda"

    salvar_regua(caminho_regua("v.mp4", 7, "teste"), [(10, 20), (30, 40)], "v.mp4", 7, "teste")
    assert ler_pontos(caminho_regua("v.mp4", 7, "teste")) == [(10.0, 20.0), (30.0, 40.0)]
    assert ja_e_regua("v.mp4", 7), "frame de regua nao foi reconhecido como tal"
    assert not ja_e_regua("v.mp4", 8)

    salvar_dataset("v_f8", [(570.0, 540.0)], recorte)
    linha = (PASTA_DATASET / "labels" / "v_f8.txt").read_text().split()
    assert linha[0] == "0", linha
    assert abs(float(linha[1]) - 0.5) < 1e-6, f"x normalizado errado: {linha[1]}"
    assert abs(float(linha[2]) - 0.5) < 1e-6, f"y normalizado errado: {linha[2]}"
    assert abs(float(linha[3]) - CAIXA_OVO_PX[0] / 1140) < 1e-6
    assert (PASTA_DATASET / "images" / "v_f8.jpg").exists()

    print("autoteste ok — clique, escala, desfazer, apagar, csv de regua e rotulo YOLO")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("video", nargs="?")
    p.add_argument("--frame", type=int)
    p.add_argument("--regua", action="store_true", help="verdade-terreno, sem assistencia")
    p.add_argument("--dataset", action="store_true", help="rotulo de treino")
    p.add_argument("--pre", help="CSV do contador.py para corrigir (so com --dataset)")
    p.add_argument("--contador", default="anon", help="quem contou (para a dupla contagem)")
    p.add_argument("--escala", type=float, default=0.6)
    p.add_argument("--autoteste", action="store_true")
    a = p.parse_args()

    if a.autoteste:
        autoteste()
        sys.exit()
    if not a.video or a.frame is None:
        p.error("passe o video, --frame N e --regua ou --dataset")
    if a.regua == a.dataset:
        p.error("escolha exatamente um: --regua ou --dataset")

    iniciais = []
    if a.regua:
        destino = caminho_regua(a.video, a.frame, a.contador)
        if destino.exists():
            sys.exit(f"{destino} ja existe — apague ou use outro --contador")
    else:
        if ja_e_regua(a.video, a.frame):
            sys.exit(f"frame {a.frame} ja e regua: nao pode virar treino "
                     "(conjuntos disjuntos, PLANO.md secao 5)")
        if a.pre:
            iniciais = ler_pontos(a.pre)
            print(f"{len(iniciais)} deteccoes carregadas de {a.pre} — apague o que sobrou,"
                  " clique no que faltou")

    # A guarda de zona so vale para a regua. No dataset o clique e livre de proposito:
    # o detector precisa ver ovo cortado pela borda para nao alucinar nela em producao.
    pontos, recorte = rotular(a.video, a.frame, iniciais, a.escala, so_na_zona=a.regua)
    if pontos is None:
        print("saiu sem salvar")
        sys.exit()

    if a.regua:
        salvar_regua(destino, [(x + ROI[0], y + ROI[1]) for x, y in pontos],
                     a.video, a.frame, a.contador)
        print(f"{len(pontos)} ovos -> {destino}")
    else:
        base = _nome_base(a.video, a.frame)
        salvar_dataset(base, pontos, recorte)
        print(f"{len(pontos)} ovos -> {PASTA_DATASET}/images/{base}.jpg + labels/{base}.txt")

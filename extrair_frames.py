"""Extrai frames de um video da esteira para analise visual.

Uso:
    python extrair_frames.py video.mp4
    python extrair_frames.py video.mp4 --amostras 12 --rajada 6
    python extrair_frames.py --autoteste
"""

import argparse
import sys
from pathlib import Path

import cv2

LARGURA_MAX = 1280


def _salvar(frame, destino):
    h, w = frame.shape[:2]
    if w > LARGURA_MAX:
        frame = cv2.resize(frame, (LARGURA_MAX, round(h * LARGURA_MAX / w)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(destino), frame, [cv2.IMWRITE_JPEG_QUALITY, 88])


def _ler(cap, indice):
    cap.set(cv2.CAP_PROP_POS_FRAMES, indice)
    ok, frame = cap.read()
    return frame if ok else None


def folha_de_contato(pasta, destino, colunas=4, celula=420):
    """Junta as amostras numa grade unica: 1 imagem para triar em vez de N."""
    import numpy as np

    arquivos = sorted(pasta.glob("amostra_*.jpg"))
    if not arquivos:
        return None

    minis = []
    for f in arquivos:
        img = cv2.imread(str(f))
        h, w = img.shape[:2]
        img = cv2.resize(img, (celula, round(h * celula / w)), interpolation=cv2.INTER_AREA)
        cv2.putText(img, f.stem, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(img, f.stem, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
        minis.append(img)

    altura = max(m.shape[0] for m in minis)
    linhas = []
    for i in range(0, len(minis), colunas):
        faixa = minis[i:i + colunas]
        faixa = [np.pad(m, ((0, altura - m.shape[0]), (0, 0), (0, 0))) for m in faixa]
        while len(faixa) < colunas:
            faixa.append(np.zeros((altura, celula, 3), dtype=np.uint8))
        linhas.append(np.hstack(faixa))

    cv2.imwrite(str(destino), np.vstack(linhas), [cv2.IMWRITE_JPEG_QUALITY, 82])
    return destino


def extrair(video, saida, amostras=10, rajada=6):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"nao consegui abrir {video}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    saida.mkdir(parents=True, exist_ok=True)

    # amostras espalhadas: iluminacao, angulo, densidade de ovos ao longo do video
    escritos = 0
    for i in range(amostras):
        idx = round((i + 0.5) * total / amostras)
        frame = _ler(cap, idx)
        if frame is not None:
            _salvar(frame, saida / f"amostra_{i:02d}_f{idx}.jpg")
            escritos += 1

    # rajada consecutiva no meio: mede quanto o ovo anda por frame -> velocidade da esteira
    inicio = max(0, total // 2)
    consecutivos = 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, inicio)
    for i in range(rajada):
        ok, frame = cap.read()
        if not ok:
            break
        _salvar(frame, saida / f"rajada_{i:02d}_f{inicio + i}.jpg")
        consecutivos += 1

    cap.release()
    folha_de_contato(saida, saida / "contato.jpg")

    print(f"video:      {video}")
    print(f"resolucao:  {w}x{h}")
    print(f"fps:        {fps:.2f}")
    print(f"frames:     {total}  (~{total / fps:.1f}s)" if fps else f"frames: {total}")
    print(f"salvos:     {escritos} amostras + {consecutivos} da rajada em {saida}/")
    return escritos, consecutivos


def autoteste():
    import tempfile
    import numpy as np

    tmp = Path(tempfile.mkdtemp())
    video = tmp / "fake.mp4"
    vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 240))
    for i in range(90):
        quadro = np.full((240, 320, 3), i * 2 % 256, dtype=np.uint8)
        vw.write(quadro)
    vw.release()

    amostras, rajada = extrair(video, tmp / "frames", amostras=5, rajada=4)
    assert amostras == 5, amostras
    assert rajada == 4, rajada
    assert len(list((tmp / "frames").glob("amostra_*.jpg"))) == 5
    assert len(list((tmp / "frames").glob("rajada_*.jpg"))) == 4
    assert (tmp / "frames" / "contato.jpg").exists()
    print("autoteste ok")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("video", nargs="?")
    p.add_argument("--saida", default="frames")
    p.add_argument("--amostras", type=int, default=10)
    p.add_argument("--rajada", type=int, default=6)
    p.add_argument("--autoteste", action="store_true")
    a = p.parse_args()

    if a.autoteste:
        autoteste()
    elif not a.video:
        p.error("passe um video, uma pasta, ou --autoteste")
    elif (alvo := Path(a.video)).is_dir():
        videos = sorted(v for e in ("*.mp4", "*.mov", "*.avi", "*.mkv") for v in alvo.glob(e))
        if not videos:
            sys.exit(f"nenhum video em {alvo}")
        for v in videos:
            extrair(v, Path(a.saida) / v.stem, a.amostras, a.rajada)
            print()
    else:
        extrair(alvo, Path(a.saida), a.amostras, a.rajada)

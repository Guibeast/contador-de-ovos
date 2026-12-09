"""Acompanha o treino em andamento, em uma linha por epoca.

Por que este arquivo existe: o Estudio sobe com `-WindowStyle Hidden`, entao o stdout do
Ultralytics — que e onde a barra de progresso dele aparece — e descartado. O progresso
real nao se perde: o YOLO grava `results.csv` no fim de CADA epoca. Este script so le
esse arquivo. Nao fala com o servidor, nao segura nada, pode ser aberto e fechado no meio
do treino sem risco.

Uso, em outro terminal, enquanto o treino roda:

    python acompanhar_treino.py

    epoca  12/102   12%  mAP50 0.412  prec 0.55  rev 0.61   faltam ~2min00s
    epoca  13/102   13%  mAP50 0.487  prec 0.61  rev 0.66   faltam ~1min58s
    ...
    terminou na epoca 98 de 102 (parada antecipada) — 2min43s

Autoteste:  python acompanhar_treino.py --autoteste
"""
import csv
import sys
import time
from pathlib import Path

import treino

# O caminho real do save_dir do Ultralytics, que NAO e o `project="runs"` pedido: ele
# resolve project relativo ao runs_dir da propria biblioteca. Vem de treino.PESOS_PADRAO
# para nao virar a mesma regra escrita em dois lugares — o padrao de bug que ja apareceu
# tres vezes neste projeto (ver RETOMAR.md).
PASTA_TREINO = treino.PESOS_PADRAO.parent.parent
RESULTADOS = PASTA_TREINO / "results.csv"
ARGS = PASTA_TREINO / "args.yaml"

# De quanto em quanto tempo reler o arquivo. 3 s porque uma epoca deste lote leva ~1,4 s
# e nao ha valor em imprimir mais rapido do que o olho le.
INTERVALO_S = 3.0
# Depois de quanto tempo sem epoca nova considerar que acabou. Generoso de proposito: a
# ultima epoca do YOLO e seguida da validacao final, que demora mais que uma epoca comum.
OCIOSO_ATE_DESISTIR_S = 60.0


def epocas_pedidas():
    """Le `epochs:` do args.yaml. Sem parser de YAML: o arquivo e uma linha por chave e
    puxar o PyYAML para ler um inteiro nao se paga."""
    if not ARGS.exists():
        return None
    for linha in ARGS.read_text(encoding="utf-8").splitlines():
        if linha.startswith("epochs:"):
            return int(linha.split(":", 1)[1].strip())
    return None


def ler_epocas(caminho=None):
    """Devolve a lista de epocas ja gravadas, como dicts.

    Le por DictReader e nao por indice de coluna: a ordem das colunas do results.csv muda
    entre versoes do Ultralytics, e indice fixo quebra em silencio (mostra o numero errado
    em vez de dar erro)."""
    caminho = caminho or RESULTADOS
    if not Path(caminho).exists():
        return []
    with open(caminho, encoding="utf-8") as f:
        return [{k.strip(): v for k, v in linha.items() if k} for linha in csv.DictReader(f)]


def _dur(segundos):
    segundos = int(segundos)
    return f"{segundos // 60}min{segundos % 60:02d}s"


def formatar(linha, total):
    """Uma epoca vira uma linha de texto. Separada do loop para o autoteste poder cobrar
    a formatacao sem precisar de um treino rodando."""
    e = int(float(linha["epoch"]))
    decorrido = float(linha["time"])
    pct = f"{100 * e // total:3d}%" if total else "  ?%"
    # ETA pela media ate agora, nao pela ultima epoca: a primeira epoca inclui o
    # aquecimento da GPU e o cache do dataset, entao a media e mais estavel que a marginal.
    falta = f"faltam ~{_dur((total - e) * decorrido / e)}" if total and e else ""
    return (f"epoca {e:3d}/{total or '?'} {pct}"
            f"  mAP50 {float(linha['metrics/mAP50(B)']):.3f}"
            f"  prec {float(linha['metrics/precision(B)']):.2f}"
            f"  rev {float(linha['metrics/recall(B)']):.2f}   {falta}")


def acompanhar():
    total = epocas_pedidas()
    if not RESULTADOS.exists():
        print(f"nada em {RESULTADOS}")
        print("o treino ainda nao comecou a escrever (ele leva ~30 s no setup) ou nao esta rodando.")
        return
    vistas = 0
    ultima_mudanca = time.monotonic()
    while True:
        linhas = ler_epocas()
        for linha in linhas[vistas:]:
            print(formatar(linha, total))
        if len(linhas) > vistas:
            vistas = len(linhas)
            ultima_mudanca = time.monotonic()
        if total and vistas >= total:
            print(f"terminou as {total} epocas — {_dur(float(linhas[-1]['time']))}")
            return
        if time.monotonic() - ultima_mudanca > OCIOSO_ATE_DESISTIR_S:
            fim = f"terminou na epoca {vistas} de {total} (parada antecipada)" if total else "parou"
            print(f"{fim} — {_dur(float(linhas[-1]['time']))}")
            return
        time.sleep(INTERVALO_S)


def autoteste():
    import tempfile

    cab = ("epoch,time,train/box_loss,metrics/precision(B),metrics/recall(B),"
           "metrics/mAP50(B),metrics/mAP50-95(B)")
    with tempfile.TemporaryDirectory() as d:
        csv_falso = Path(d) / "results.csv"
        csv_falso.write_text(f"{cab}\n1,10.0,1.5,0.5,0.6,0.4,0.2\n2,20.0,1.4,0.55,0.65,0.45,0.25\n",
                             encoding="utf-8")
        linhas = ler_epocas(csv_falso)
        assert len(linhas) == 2, linhas
        assert linhas[1]["metrics/mAP50(B)"] == "0.45"

        # A ETA vem da MEDIA: 20 s em 2 epocas = 10 s/epoca, faltam 8 epocas = 80 s.
        texto = formatar(linhas[1], total=10)
        assert "epoca   2/10  20%" in texto, texto
        assert "mAP50 0.450" in texto, texto
        assert "faltam ~1min20s" in texto, texto

        # Sem total conhecido (args.yaml ausente) nao inventa porcentagem nem previsao.
        sem_total = formatar(linhas[1], total=None)
        assert "?%" in sem_total and "faltam" not in sem_total, sem_total

    # A pasta observada tem que ser a MESMA de onde treino.py le o peso. Se alguem mudar
    # o save_dir e esquecer deste script, o assert cai aqui em vez de o script ficar
    # eternamente "esperando o treino comecar" contra uma pasta morta.
    assert RESULTADOS.parent == treino.PESOS_PADRAO.parent.parent, RESULTADOS
    assert RESULTADOS.name == "results.csv"

    print("autoteste ok")


if __name__ == "__main__":
    autoteste() if "--autoteste" in sys.argv else acompanhar()

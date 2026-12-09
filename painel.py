"""Sandbox de inspecao: roda o contador sobre um video gravado e gera uma pagina HTML.

    python painel.py 10mindeesteira.mp4 --limite 150
    python painel.py --autoteste

Abre sozinho no navegador. Nao ha servidor, nao ha upload, nao ha dependencia nova:
os videos tem 1,5 GB e ja estao no disco desta maquina, entao "subir arquivo" seria dor
sem ganho. A pagina referencia o mp4 de overlay ao lado dela.

ISTO NAO E O DISPLAY DE PRODUCAO. O CLAUDE.md congela display web, SQLite e watchdog no
trilho de hardware (Fase 3). Aqui e "sandbox sobre video gravado", que e trilho software
e esta ativo: ferramenta para OLHAR o algoritmo, nao para operar a granja. A diferenca
pratica: nada aqui persiste estado nem sobrevive ao fechar a aba.
"""

import argparse
import html as _html
import sys
import webbrowser
from pathlib import Path

import contador as C

# Alvo do PLANO.md secao 7. Provisorio: vira contratual so quando houver verdade-terreno
# nos tres regimes de densidade, e hoje so o denso foi medido.
ALVO_ERRO = 0.01


def coletar_serie(video, limite, overlay):
    """Roda o contador guardando o total a cada frame processado."""
    serie = []
    ct = C.rodar(C.frames_do_video(video, limite=limite), overlay=overlay,
                 cada_frame=lambda n, c: serie.append((n, c.total, c.amontoados)))
    return ct, serie


def taxa_por_janela(serie, janela=25):
    """Ovos/s em janelas de `janela` frames. Mostra se a vazao e estavel ou tem picos —
    media global esconde exatamente isso."""
    pontos = []
    for i in range(janela, len(serie), janela):
        d = serie[i][1] - serie[i - janela][1]
        pontos.append((serie[i][0] / C.FPS_PROC, d / (janela / C.FPS_PROC)))
    return pontos


def svg(pontos, titulo, cor="#4ade80", altura=170, unidade="", unidade_x="s",
        zerar_y=True):
    """Grafico de linha em SVG puro. Sem biblioteca: sao duas series de numeros.

    `unidade_x` e `zerar_y` existem porque este mesmo grafico serve duas coisas
    diferentes. Nas series do painel o eixo X e tempo em segundos e o zero do eixo Y
    importa (vazao de ovos/s). Nas curvas de loss do treino o eixo X e EPOCA e o zero
    nao importa — uma loss que cai de 1,98 para 0,90 fica achatada na metade de cima do
    quadro se o eixo comecar em zero, e a unica pergunta que a curva existe para
    responder ("a validacao esta subindo?") fica invisivel. Ate 2026-08-22 a tela de
    Metricas usava os padroes daqui e rotulava 98 epocas como "98 s".

    Os padroes preservam todo o uso antigo."""
    if len(pontos) < 2:
        return f'<div class="vazio">{_html.escape(titulo)}: dados insuficientes</div>'
    largura = 640
    xs, ys = [p[0] for p in pontos], [p[1] for p in pontos]
    x0, x1, y1 = min(xs), max(xs), max(ys)
    y0 = min(min(ys), 0) if zerar_y else min(ys)
    ex = lambda v: 46 + (v - x0) / (x1 - x0 or 1) * (largura - 60)
    ey = lambda v: altura - 26 - (v - y0) / (y1 - y0 or 1) * (altura - 46)
    caminho = " ".join(f"{'M' if i == 0 else 'L'}{ex(x):.1f},{ey(y):.1f}"
                       for i, (x, y) in enumerate(pontos))
    # Casas decimais pela AMPLITUDE, nao fixas: com ":.0f" uma loss de 1,98 a 0,90 gera
    # tres rotulos "2, 1, 1" e o eixo deixa de informar.
    casas = 0 if (y1 - y0) >= 5 else (1 if (y1 - y0) >= 0.5 else 2)
    grade = "".join(
        f'<line x1="46" y1="{ey(y0 + (y1 - y0) * f):.1f}" x2="{largura - 14}" '
        f'y2="{ey(y0 + (y1 - y0) * f):.1f}" class="g"/>'
        f'<text x="40" y="{ey(y0 + (y1 - y0) * f) + 4:.1f}" class="rot" text-anchor="end">'
        f'{y0 + (y1 - y0) * f:.{casas}f}</text>' for f in (0, 0.5, 1))
    return f"""<figure><figcaption>{_html.escape(titulo)}</figcaption>
<svg viewBox="0 0 {largura} {altura}" preserveAspectRatio="none">{grade}
<path d="{caminho}" fill="none" stroke="{cor}" stroke-width="2"/>
<text x="46" y="{altura - 8}" class="rot">{x0:.0f} {_html.escape(unidade_x)}</text>
<text x="{largura - 14}" y="{altura - 8}" class="rot" text-anchor="end">{x1:.0f} {_html.escape(unidade_x)}</text>
</svg><span class="un">{_html.escape(unidade)}</span></figure>"""


def cartao(valor, rotulo, nota="", tom=""):
    return (f'<div class="c {tom}"><b>{_html.escape(str(valor))}</b>'
            f'<span>{_html.escape(rotulo)}</span>'
            f'{f"<i>{_html.escape(nota)}</i>" if nota else ""}</div>')


def montar_html(video, ct, serie, overlay, medicoes):
    # Os tres cartoes de blob colado sao da BASELINE, so. Com detector eles sao
    # estruturalmente zero (a heuristica de area nao roda — decisao de 18/08 e 22/08,
    # implementada no contador em 23/08), e "0,0% de borroes" numa tela le como MEDIDO
    # ZERO quando na verdade e NAO MEDIDO. Numero que nao foi medido nao vai para a tela.
    blocos_amontoado = "" if C._MODELO is not None else "\n".join([
        cartao(f"+{ct.amontoados}", "ovos amontoados (est.)",
               f"{ct.blobs_amontoados} blobs valendo mais de 1 ovo"),
        cartao(ct.total_estimado, "total com amontoados",
               f"{(ct.total_estimado / ct.total - 1) if ct.total else 0:+.1%} sobre o cru — ESTIMATIVA"),
        cartao(f"{ct.frac_suspeita:.1%}", "borroes de ovo colado",
               "cada um pode ser 2 ovos contados como 1",
               "ruim" if ct.frac_suspeita > 0.05 else "ok"),
    ])
    # O laranja mudou de significado em 2026-08-23 e a legenda tem que acompanhar:
    # na baseline continua sendo blob grande demais; com detector e "esta na fila de
    # revisao desta rodada" (ranking de anomalia, nao limiar de area).
    legenda_laranja = (
        "Laranja = blob grande demais para ser um ovo so, que entra na estimativa de "
        "amontoado." if C._MODELO is None else
        "Laranja = ovo na fila de revisao desta rodada (os mais estranhos por cor ou por "
        "confianca do detector). A fila NAO altera a contagem.")
    seg = len(serie) / C.FPS_PROC
    vazao = ct.total / seg if seg else 0

    if medicoes:
        v = sum(m["verdade"] for m in medicoes)
        d = sum(m["detectado"] for m in medicoes)
        erro = (d - v) / v if v else 0
        tom = "ok" if abs(erro) <= ALVO_ERRO else "ruim"
        bloco_erro = cartao(f"{erro:+.1%}", "erro contra contagem manual",
                            f"alvo {ALVO_ERRO:.0%} — {'passa' if tom == 'ok' else 'NAO passa'}",
                            tom)
        linhas = ""
        for m in medicoes:
            quem = "/".join(m["contadores"])
            if m["divergencia"] is not None:
                quem += f" — divergencia {m['divergencia']:.1%}"
            classe = "ruim" if abs(m["erro"]) > ALVO_ERRO else "ok"
            linhas += (
                f"<tr><td>{m['frame']}</td><td>{m['verdade']}</td><td>{m['detectado']}</td>"
                f'<td class="{classe}">{m["erro"]:+.1%}</td>'
                f"<td>{m['faltou']}</td><td>{m['sobrou']}</td><td>{m['colados']}</td>"
                f"<td>{_html.escape(quem)}</td></tr>")
        tabela = f"""<h2>Erro contra contagem manual</h2>
<p class="leg">Cada linha e um frame que um humano contou clicando ovo a ovo.
<b>faltou</b> = ovo que existe e o algoritmo nao viu (quase sempre ovo colado em outro).
<b>sobrou</b> = ele viu ovo onde nao havia. <b>colados</b> = borroes grandes demais para
ser um ovo so — e a causa raiz da subcontagem.</p>
<table><tr><th>frame</th><th>verdade</th><th>detectou</th><th>erro</th><th>faltou</th>
<th>sobrou</th><th>colados</th><th>quem contou</th></tr>{linhas}</table>"""
    else:
        bloco_erro = cartao("—", "erro contra contagem manual", "nenhuma regua ainda")
        tabela = ""

    return f"""<!doctype html><meta charset="utf-8">
<title>Contador de ovos — {_html.escape(Path(video).name)}</title>
<style>
:root{{color-scheme:dark}}
body{{font:15px/1.55 system-ui,sans-serif;background:#0f1115;color:#e6e8eb;margin:0;padding:28px}}
h1{{font-size:21px;margin:0 0 4px}} h2{{font-size:16px;margin:30px 0 10px;color:#9aa4b2}}
.sub{{color:#7c8698;margin:0 0 22px;font-size:13px}}
.grid{{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(170px,1fr))}}
.c{{background:#171a21;border:1px solid #232833;border-radius:10px;padding:14px 16px}}
.c b{{display:block;font-size:26px;letter-spacing:-.5px}}
.c span{{color:#8b95a7;font-size:12px}} .c i{{display:block;color:#6b7486;font-size:11px;margin-top:5px;font-style:normal}}
.c.ok b{{color:#4ade80}} .c.ruim b{{color:#f87171}}
td.ok{{color:#4ade80}} td.ruim{{color:#f87171}}
video{{width:100%;max-width:880px;border-radius:10px;border:1px solid #232833;margin-top:8px}}
table{{border-collapse:collapse;width:100%;max-width:880px;font-size:13px}}
th,td{{text-align:right;padding:7px 10px;border-bottom:1px solid #232833}}
th{{color:#8b95a7;font-weight:600}} td:last-child,th:last-child{{text-align:left}}
figure{{margin:0;background:#171a21;border:1px solid #232833;border-radius:10px;padding:12px 14px}}
figcaption{{color:#9aa4b2;font-size:12px;margin-bottom:6px}}
svg{{width:100%;height:170px;display:block}}
.g{{stroke:#232833;stroke-width:1}} .rot{{fill:#6b7486;font-size:10px}}
.un{{color:#6b7486;font-size:11px}}
.leg{{color:#8b95a7;font-size:13px;max-width:880px}}
.leg b{{color:#c3cad6}}
.av{{background:#1c1710;border:1px solid #3d3016;border-radius:10px;padding:12px 16px;
max-width:880px;color:#e8c98a;font-size:13px;margin-top:26px}}
code{{background:#171a21;padding:2px 6px;border-radius:4px;font-size:12px}}
</style>
<h1>Contador de ovos — {_html.escape(Path(video).name)}</h1>
<p class="sub">{len(serie)} frames processados a {C.FPS_PROC:.0f} fps = {seg:.0f} s de esteira.
Sandbox sobre video gravado: nao ha camera neste projeto ainda.</p>

<div class="grid">
{cartao(ct.total, "ovos contados", "cru: 1 por blob que cruzou a linha")}
{bloco_erro}
{cartao(f"{vazao:.1f}/s", "vazao", f"{vazao * 3600:,.0f} por hora".replace(",", "."))}
{blocos_amontoado}
</div>

<h2>O algoritmo em acao</h2>
<p class="leg">Retangulo = area analisada. Faixa verde = linha onde ele conta.
Circulos = cada ovo detectado neste frame. {legenda_laranja}</p>
<video src="{_html.escape(Path(overlay).name)}" controls loop muted></video>

<h2>Contagem ao longo do tempo</h2>
{svg([(n / C.FPS_PROC, t) for n, t, _ in serie], "Total acumulado", "#60a5fa", unidade="ovos")}
<div style="height:12px"></div>
{svg(taxa_por_janela(serie), "Vazao instantanea (janelas de 5 s)", "#4ade80", unidade="ovos/s")}

{tabela}

<h2>Calibracao usada</h2>
<p class="leg">Todo valor abaixo depende do mundo fisico e muda na proxima granja.
Rode <code>python contador.py VIDEO --calibrar</code> para remedir.</p>
<table>
<tr><th>area analisada (ROI)</th><td>x {C.ROI[0]}-{C.ROI[0] + C.ROI[2]}, y {C.ROI[1]}-{C.ROI[1] + C.ROI[3]}</td></tr>
<tr><th>linha de contagem</th><td>y = {C.LINHA_CONTAGEM}</td></tr>
<tr><th>area do ovo</th><td>{C.AREA_OVO_PX} px²</td></tr>
<tr><th>limiar de borrao suspeito</th><td>{C.AREA_SUSPEITA:.0f} px² (1,6x o ovo)</td></tr>
<tr><th>deslocamento da esteira</th><td>{C.DESLOC_NOMINAL_PX} px por frame processado</td></tr>
</table>

<div class="av"><b>Como ler estes numeros.</b> O erro contra contagem manual e o unico
numero que vale para decidir se o produto funciona; os demais sao diagnostico.
Vazao e ovos/s parecem precisos mas herdam o erro do algoritmo — se ele subconta 2%,
a vazao esta 2% baixa tambem. O erro so foi medido no regime denso e num video so.</div>
"""


def gerar(video, limite, saida):
    saida = Path(saida)
    overlay = saida.with_name(saida.stem + "_video.mp4")
    print(f"processando {video}...")
    ct, serie = coletar_serie(video, limite, str(overlay))
    if not serie:
        sys.exit("nenhum frame processado")
    try:
        from avaliar import medir
        medicoes = medir()
    except Exception as e:  # regua ausente nao pode derrubar o painel inteiro
        print(f"aviso: nao consegui medir contra a regua ({e})")
        medicoes = []
    saida.write_text(montar_html(video, ct, serie, overlay, medicoes), encoding="utf-8")
    print(f"{ct.total} ovos — painel em {saida}")
    return saida


def autoteste():
    class FakeCt:
        frac_suspeita = 0.064
        total, amontoados, blobs_amontoados, total_estimado = 100, 7, 7, 107

    serie = [(n, n * 2, n) for n in range(60)]

    # A taxa e derivada de diferenca de acumulado: 2 ovos por frame a 5 fps = 10 ovos/s.
    t = taxa_por_janela(serie, janela=25)
    assert t and all(abs(v - 10.0) < 1e-6 for _, v in t), t

    # Grafico com dado insuficiente nao pode explodir — o painel tem que abrir mesmo
    # quando o video e curto demais.
    assert "insuficientes" in svg([], "x")
    assert "<path" in svg([(0, 0), (1, 5)], "x")

    # Serie constante: y1 == y0 dividiria por zero na escala.
    assert "<path" in svg([(0, 3), (1, 3), (2, 3)], "plana")

    med = [{"video": "v.mp4", "frame": 1, "verdade": 100, "detectado": 98, "erro": -0.02,
            "faltou": 3, "sobrou": 1, "colados": 5, "contadores": ["a", "b"],
            "divergencia": 0.0}]
    pagina = montar_html("v.mp4", FakeCt(), serie, "o.mp4", med)
    assert "-2.0%" in pagina, "erro agregado nao apareceu"
    assert "NAO passa" in pagina, "erro de 2% deveria reprovar contra o alvo de 1%"
    assert 'src="o.mp4"' in pagina

    # Sem regua o painel ainda tem que montar, so sem o bloco de erro.
    assert "nenhuma regua" in montar_html("v.mp4", FakeCt(), serie, "o.mp4", [])

    # A estimativa de amontoado tem que aparecer como numero separado, nunca fundida no
    # total cru — e o que torna a correcao auditavel.
    assert "+7" in pagina and "107" in pagina, "cartoes de amontoado sumiram do painel"
    assert "direita" not in pagina, "divisao direita/esquerda foi removida do produto"

    # Erro dentro do alvo aprova.
    med[0].update(verdade=100, detectado=100, erro=0.0)
    assert "NAO passa" not in montar_html("v.mp4", FakeCt(), serie, "o.mp4", med)

    print("autoteste ok — taxa, grafico degenerado, html com e sem regua, alvo de erro")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("video", nargs="?")
    p.add_argument("--limite", type=int, default=150, help="frames processados")
    p.add_argument("--saida", default="painel.html")
    p.add_argument("--nao-abrir", action="store_true")
    p.add_argument("--modelo", help="peso .pt do detector treinado; sem isso, usa a baseline")
    p.add_argument("--conf", type=float,
                   help="limiar de confianca DESTE peso (obrigatorio com --modelo); "
                        "campo conf_calibrada em estudio/treinos.jsonl")
    p.add_argument("--autoteste", action="store_true")
    a = p.parse_args()

    if a.autoteste:
        autoteste()
        sys.exit()
    if not a.video:
        p.error("passe o video")
    if a.modelo:
        if a.conf is None:
            p.error("--modelo exige --conf: o limiar e propriedade do peso "
                    "(ver REGISTRO.md 2026-08-22)")
        C.usar_modelo(a.modelo, a.conf)
        print(f"detector: {a.modelo} (conf {a.conf})")
    destino = gerar(a.video, a.limite, a.saida)
    if not a.nao_abrir:
        webbrowser.open(destino.resolve().as_uri())

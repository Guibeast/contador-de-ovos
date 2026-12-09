"""Estudio do Contador de Ovos — painel local de rotulagem, treino e avaliacao.

    python estudio.py                 abre http://localhost:8531
    python estudio.py --autoteste

ISTO NAO E O DISPLAY DE PRODUCAO DA GRANJA. O CLAUDE.md congela SQLite, watchdog e
display de producao no trilho de hardware (Fase 3 do PLANO.md), que segue CONGELADO —
nao existe camera ainda. O Estudio e ferramenta de DESENVOLVIMENTO sobre video gravado
(`10mindeesteira.mp4`), trilho software, ativo. Estado vive em arquivos simples
(JSON/JSONL/CSV) dentro de `estudio/`; nada aqui precisa sobreviver a um reinicio da
granja. Mesma distincao ja registrada para o `painel.py` — nao redecidir.

O Estudio e CASCA, nao CEREBRO (PRD_ESTUDIO.md secao 2.2). Proibido reimplementar
logica que ja existe em contador.py / rotular.py / treino.py / avaliar.py / painel.py.
Este arquivo so ORQUESTRA: le formulario, chama a funcao dona, devolve o resultado.
Se os numeros da UI algum dia divergirem das CLIs, o bug esta aqui, nao la — os dois
caminhos tem que ser o MESMO caminho, ou nada e comparavel entre um treino e outro.

Zero terminal na operacao normal (PRD_ESTUDIO.md secao 2.4): gerar frame, rotular,
treinar, calibrar, avaliar e assistir a contagem acontecem todos pelo navegador. O
terminal so existe para `python estudio.py` e para os autotestes.
"""

import argparse
import base64
import http.server
import json
import shutil
import socket
import sys
import threading
import time
import traceback
import webbrowser
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2

import contador as C
import rotular as R
import treino as T
import avaliar as A
import painel as P

# ---------------------------------------------------------------------------
# Constantes do Estudio. Fisicas ou de arquitetura — as duas classes ficam visiveis
# aqui, nunca enterradas dentro de funcao (Lei 4 do CLAUDE.md).
# ---------------------------------------------------------------------------

PORTA = 8531
VIDEO_PADRAO = T.VIDEO_PADRAO  # "10mindeesteira.mp4" — dono do nome e o treino.py

# Reserva de teste (PRD_ESTUDIO.md secao 2.7, decisao do usuario em 2026-08-02):
# 0:00-7:00 e janela de treino, 7:00-10:00 e reserva — nunca vira dataset, e o palco
# da Contagem ao Vivo ("o robo nunca viu isso"). O numero e MEDIDO (7 min x 29,8283957
# fps = 12528) e a justificativa esta no treino.py, que e quem escolhe frame.
# 2026-08-17: deixou de ser definido aqui. Duas copias da fronteira em dois arquivos e a
# mesma familia do bug da margem duplicada (REGISTRO.md, 2026-08-17 tarde) — as copias
# divergem e o vazamento treino/teste nao aparece em teste nenhum.
FRAME_RESERVA_TESTE = T.FRAME_RESERVA_TESTE

PASTA_ESTUDIO = Path("estudio")
EVENTOS = PASTA_ESTUDIO / "eventos.jsonl"
TREINOS_JSONL = PASTA_ESTUDIO / "treinos.jsonl"
CURVA_LOTE = PASTA_ESTUDIO / "curva_lote.csv"
MARCAS_JSONL = PASTA_ESTUDIO / "marcas.jsonl"
PASTA_TREINOS_SNAPSHOT = PASTA_ESTUDIO / "treinos"

CURVA_CABECALHO = "n_frames_rotulados,treino_id,conf,erro_regua_pct,faltou,sobrou,origem\n"

# Detector compartilhado: um objeto YOLO so, em contador._MODELO, e um servidor com uma
# thread por requisicao. A documentacao do Ultralytics
# (docs/en/guides/yolo-thread-safe-inference.md) diz para NAO compartilhar uma instancia
# entre threads — corrompe o estado interno. Aqui era pior que corromper: a Contagem ao
# Vivo roda numa thread por minutos, e abrir Metricas ou Avaliacao no meio TROCAVA o
# modelo e o limiar embaixo dela.
#
# Segurado durante a OPERACAO INTEIRA, nunca por frame: um lock por frame deixaria o
# modelo ser trocado entre dois frames da mesma contagem, que e o mesmo bug com passos
# menores.
#
# ponytail: um lock global basta para um Estudio de um usuario so. Um lock por peso
# (ou uma instancia por thread, como a doc sugere) so se um dia rodar duas contagens
# ao mesmo tempo — hoje a UI nem oferece.
_INFERENCIA = threading.Lock()


# ---------------------------------------------------------------------------
# estudio/eventos.jsonl — trilha de auditoria por maquina (PRD_ESTUDIO.md secao 3.2).
# Toda acao relevante grava uma linha; nenhuma excecao falha em silencio (rubrica
# criterio 5).
# ---------------------------------------------------------------------------

def registrar_evento(evento, **campos):
    PASTA_ESTUDIO.mkdir(parents=True, exist_ok=True)
    linha = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "evento": evento, **campos}
    with open(EVENTOS, "a", encoding="utf-8") as f:
        f.write(json.dumps(linha, ensure_ascii=False) + "\n")
    return linha


def ler_eventos(limite=50):
    if not EVENTOS.exists():
        return []
    linhas = EVENTOS.read_text(encoding="utf-8").splitlines()
    return [json.loads(l) for l in linhas[-limite:] if l.strip()][::-1]


def registrar_erro(onde, excecao):
    """Erro vira evento com traceback, nunca excecao engolida em silencio — foi
    exatamente a falta disso que deixou o lote 1 virar pseudo-rotulo sem ninguem notar
    (REGISTRO.md, 2026-08-01)."""
    return registrar_evento("erro", onde=onde, mensagem=str(excecao),
                             traceback=traceback.format_exc())


# ---------------------------------------------------------------------------
# estudio/treinos.jsonl — um registro por treino concluido (PRD_ESTUDIO.md secao 3.2).
# ---------------------------------------------------------------------------

def registrar_treino(dados):
    PASTA_ESTUDIO.mkdir(parents=True, exist_ok=True)
    with open(TREINOS_JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps(dados, ensure_ascii=False) + "\n")


def ultima_rodada():
    """A rodada mais recente gravada. Existe para a folha de contato abrir sozinha depois
    de um restart do servidor — sem isso a revisao de ontem so seria alcancavel por quem
    soubesse decorar o id da rodada."""
    if not MARCAS_JSONL.exists():
        return None
    for linha in reversed(MARCAS_JSONL.read_text(encoding="utf-8").splitlines()):
        if linha.strip():
            return json.loads(linha).get("rodada")
    return None


def registrar_marcas(rodada, marcas):
    """Grava a fila de revisao de uma rodada. Append-only, como todo jsonl daqui.

    Isto e CADERNO DE LABORATORIO, nao a persistencia de producao da Fase 3: nao ha
    retomada apos queda, nao ha indice, nao ha SQLite. O que ele guarda e o unico dado
    rotulado sobre ovo quebrado que o projeto vai ter — sem isso a revisao morre quando o
    servidor reinicia, e a pergunta "existe ovo quebrado neste video?" fica sem resposta
    de novo."""
    PASTA_ESTUDIO.mkdir(parents=True, exist_ok=True)
    with open(MARCAS_JSONL, "a", encoding="utf-8") as f:
        for m in marcas:
            f.write(json.dumps({"rodada": rodada, **m}, ensure_ascii=False) + "\n")


def ler_marcas(rodada=None):
    """Marcas gravadas, com o ULTIMO veredito de cada uma aplicado por cima.

    O arquivo e append-only, entao rever um ovo grava linha nova em vez de editar a
    antiga — quem le tem que reduzir por (rodada, id), e essa reducao mora aqui, numa
    funcao so. Espalhar essa regra pelas telas seria a mesma armadilha de sempre."""
    if not MARCAS_JSONL.exists():
        return []
    por_chave = {}
    for linha in MARCAS_JSONL.read_text(encoding="utf-8").splitlines():
        if not linha.strip():
            continue
        m = json.loads(linha)
        if rodada is not None and m.get("rodada") != rodada:
            continue
        por_chave.setdefault((m["rodada"], m["id"]), {}).update(m)
    return sorted(por_chave.values(), key=lambda m: m.get("posicao", 0))


def ler_treinos():
    if not TREINOS_JSONL.exists():
        return []
    return [json.loads(l) for l in TREINOS_JSONL.read_text(encoding="utf-8").splitlines()
            if l.strip()]


def atualizar_treino(treino_id, **campos):
    """Reescreve o registro de um treino (ex.: preencher conf_calibrada e erro_regua
    depois da calibracao/avaliacao, que acontecem em telas separadas do treino)."""
    treinos = ler_treinos()
    for t in treinos:
        if t.get("id") == treino_id:
            t.update(campos)
    PASTA_ESTUDIO.mkdir(parents=True, exist_ok=True)
    with open(TREINOS_JSONL, "w", encoding="utf-8") as f:
        for t in treinos:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# estudio/curva_lote.csv — a curva erro x lote que decide quando parar de rotular.
# ---------------------------------------------------------------------------

def _garantir_curva():
    """Cria o CSV so com o cabecalho se ele ainda nao existe. Nunca sobrescreve: a curva
    e append-only, mesma lei do REGISTRO.md.

    2026-08-16 — os 2 pontos historicos v1 sairam do codigo. Eles ja estao gravados em
    estudio/curva_lote.csv desde 2026-08-02 com origem="arquivado_v1"; mante-los tambem
    como constante Python era a mesma historia em dois lugares, e o do codigo nunca mais
    seria executado (o arquivo existe). Os numeros e o metodo deles vivem no REGISTRO.md,
    entradas de 2026-08-01."""
    if CURVA_LOTE.exists():
        return False
    PASTA_ESTUDIO.mkdir(parents=True, exist_ok=True)
    CURVA_LOTE.write_text(CURVA_CABECALHO, encoding="utf-8")
    return True


def ler_curva():
    if not CURVA_LOTE.exists():
        return []
    linhas = CURVA_LOTE.read_text(encoding="utf-8").splitlines()
    if len(linhas) < 2:
        return []
    campos = linhas[0].split(",")
    return [dict(zip(campos, l.split(","))) for l in linhas[1:] if l.strip()]


def adicionar_ponto_curva(n_frames_rotulados, treino_id, conf, erro_regua_pct, faltou,
                           sobrou, origem="v2"):
    _garantir_curva()
    with open(CURVA_LOTE, "a", encoding="utf-8") as f:
        f.write(f"{n_frames_rotulados},{treino_id},{conf},{erro_regua_pct},{faltou},"
                f"{sobrou},{origem}\n")
    registrar_evento("ponto_curva_adicionado", n_frames_rotulados=n_frames_rotulados,
                      treino_id=treino_id, erro_regua_pct=erro_regua_pct)


# ---------------------------------------------------------------------------
# Arquivamento v1 (PRD_ESTUDIO.md secao 2.5). Passo explicito, executado uma vez,
# idempotente: se _arquivo_v1/ ja existe, so confere e loga — nunca reexecuta o move.
# ---------------------------------------------------------------------------

_LEIA_V1 = """Arquivo v1 — recomeco de 2026-08-02
=====================================

O que esta aqui
----------------
dataset/   -- dataset de treino v1 (lote 2 + dataset/_lote1_pseudo/, ja arquivado antes
             por outro motivo -- ver REGISTRO.md, 2026-08-01 "O lote 1 era pseudo-rotulo").
runs/      -- pesos e metricas de treino v1.
verdade/   -- as reguas v1 (~250 ovos de clique humano).

Por que foi arquivado (nao apagado)
------------------------------------
Decisao do usuario em 2026-08-02 (REGISTRO.md, "PRD v2: recomeco do zero..." e "Reguas
v1 arquivadas tambem: o recomeco agora e total"): as reguas v1 foram feitas enquanto a
regra de rotulagem ainda estava sendo descoberta (a redacao mudou de interpretacao duas
vezes em 2026-08-01) e o usuario nao confia que aplicou o principio do centro de forma
consistente. Regra do projeto: evidencia nao se destroi.

Numeros historicos (referencia -- historia, nao baseline; NAO comparaveis com v2):
baseline (watershed) -2,4% | lote 1 (pseudo, 40 fr.) -2,4% | lote 2 (curado, 10 fr.) +2,0%
Metodo de cada numero: REGISTRO.md, entradas de 2026-08-01.
"""


# 2026-08-16 — arquivar_v1() REMOVIDA. Era migracao one-shot: mover dataset/, runs/ e
# verdade/ para _arquivo_v1/ no recomeco do zero. Rodou em 2026-08-02, a pasta existe, e
# desde entao a funcao so era chamada a cada boot para conferir que a pasta existe e
# devolver []. O texto do LEIA.txt continua acima porque o arquivo que ele explica
# continua no disco; a rotina que o escreveu nao tem mais o que fazer.


# ---------------------------------------------------------------------------
# Estado real do projeto, lido do disco a cada chamada — nunca cacheado, senao a tela
# mente assim que algo muda por fora do Estudio.
# ---------------------------------------------------------------------------

def _n_instancias(pasta_labels):
    """Conta linhas nao vazias nos .txt de rotulo YOLO. So contagem administrativa
    para o cartao do dashboard — nao e a logica de treino/avaliacao (essa mora nos
    modulos donos), so soma o que ja esta gravado em disco."""
    total = 0
    for arq in pasta_labels.glob("*.txt"):
        total += _n_instancias_de(arq)
    return total


def _n_instancias_de(arq):
    """Instancias de UM arquivo de rotulo. Separada porque o registro de treino conta as
    instancias do lote (as imagens que entraram no split), e nao da pasta inteira."""
    if not arq.exists():
        return 0
    return sum(1 for l in arq.read_text(encoding="utf-8").splitlines() if l.strip())


def estado():
    labels = R.PASTA_DATASET / "labels"
    n_frames = len(list(labels.glob("*.txt"))) if labels.exists() else 0
    n_instancias = _n_instancias(labels) if labels.exists() else 0

    teto_janela = len(T.escolher_frames(VIDEO_PADRAO, 999999, fim_janela=FRAME_RESERVA_TESTE))

    grupos_regua = A.coletar() if R.PASTA_REGUA.exists() else {}
    reguas = [{"video": v, "frame": f, "contadores": [c for c, _ in cs]}
              for (v, f), cs in sorted(grupos_regua.items(), key=lambda k: k[0][1])]
    n_regua_reserva = sum(1 for r in reguas if r["frame"] >= FRAME_RESERVA_TESTE)

    treinos = ler_treinos()
    ultimo_treino = treinos[-1] if treinos else None

    return {
        "dataset": {"n_frames": n_frames, "n_instancias": n_instancias,
                    "teto_janela_treino": teto_janela},
        "reguas": {"n_frames_regua": len(reguas), "n_na_reserva_teste": n_regua_reserva,
                   "lista": reguas},
        "ultimo_treino": ultimo_treino,
        "curva": ler_curva(),
        "eventos_recentes": ler_eventos(20),
        "frame_reserva_teste": FRAME_RESERVA_TESTE,
    }


# ---------------------------------------------------------------------------
# HTML — casca comum (tema escuro, mesmo precedente do painel.py) + tela Visao Geral.
# Sem framework, sem biblioteca de grafico: SVG e JS vanilla embutidos.
# ---------------------------------------------------------------------------

_TELAS = [
    ("/", "Visão geral"),
    ("/roadmap", "Roadmap"),
    ("/rotulagem", "Rotulagem"),
    ("/treino", "Treino"),
    ("/avaliacao", "Avaliação"),
    ("/metricas", "Métricas"),
    ("/tutorial", "Tutorial"),
    ("/contagem-ao-vivo", "Contagem ao vivo"),
]

# Sistema de design do Estudio. Tudo por token (--cor-*, --esp-*) e nao por hex solto
# no meio da pagina: quando a proxima sessao quiser mudar a cor de "erro", muda em UM
# lugar. Mesma razao da Lei 4 do CLAUDE.md aplicada a CSS.
#
# Fonte: pilha do sistema, nao webfont de CDN. O Estudio e ferramenta local e tem que
# abrir igual com a maquina offline; um @import de fonte externa e uma dependencia de
# rede escondida (e o PRD_ESTUDIO.md secao 2.1 proibe dependencia nova).
# Numeros usam variant-numeric tabular: metrica que muda por polling (contador ao vivo,
# progresso de treino) nao pode dancar de largura a cada atualizacao.
_CSS = """
:root{
  color-scheme:dark;
  --cor-fundo:#0b0f17; --cor-fundo-alt:#0f1420;
  --cor-sup:#141b28; --cor-sup-alta:#1a2231; --cor-borda:#243044; --cor-borda-forte:#31405a;
  --cor-txt:#eef2f8; --cor-txt-2:#9fadc2; --cor-txt-3:#6c7d95;
  --cor-acao:#22c55e; --cor-acao-esc:#16a34a; --cor-acao-fraca:#0f2a1b;
  --cor-alerta:#f5b342; --cor-alerta-fraca:#241a08; --cor-alerta-borda:#4a3714;
  --cor-erro:#f87171; --cor-erro-fraca:#2a1414; --cor-erro-borda:#4d2020;
  --cor-link:#7dd3fc;
  --r-p:6px; --r:10px; --r-g:14px;
  --esp-1:4px; --esp-2:8px; --esp-3:12px; --esp-4:16px; --esp-5:24px; --esp-6:32px;
  --sombra:0 1px 2px rgba(0,0,0,.4),0 8px 24px -12px rgba(0,0,0,.7);
  --mono:ui-monospace,"Cascadia Mono","Cascadia Code",Consolas,"SF Mono",monospace;
  --transicao:140ms cubic-bezier(.4,0,.2,1);
}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;font:15px/1.6 system-ui,-apple-system,"Segoe UI",sans-serif;
  background:var(--cor-fundo);color:var(--cor-txt);
  background-image:radial-gradient(1200px 500px at 50% -240px,#16203100,#0b0f17 70%);}
::selection{background:var(--cor-acao);color:#04140a}

/* Foco visivel sempre: teclado e cidadao de primeira classe, e a barra de espaco
   precisa alcancar salvar/desfazer sem o mouse durante a rotulagem. */
:focus-visible{outline:2px solid var(--cor-acao);outline-offset:2px;border-radius:var(--r-p)}

/* --- navegacao --- */
nav{display:flex;gap:var(--esp-1);align-items:center;padding:0 var(--esp-5);
  background:rgba(15,20,32,.82);backdrop-filter:blur(12px);
  border-bottom:1px solid var(--cor-borda);position:sticky;top:0;z-index:40;
  overflow-x:auto;scrollbar-width:none}
nav::-webkit-scrollbar{display:none}
nav .marca{display:flex;align-items:center;gap:var(--esp-2);padding-right:var(--esp-4);
  margin-right:var(--esp-2);border-right:1px solid var(--cor-borda);
  font-weight:650;font-size:13px;letter-spacing:.2px;white-space:nowrap;color:var(--cor-txt)}
nav .marca svg{color:var(--cor-acao);flex:none}
nav a{display:flex;align-items:center;gap:7px;color:var(--cor-txt-2);text-decoration:none;
  padding:15px var(--esp-3);font-size:13px;font-weight:500;white-space:nowrap;
  border-bottom:2px solid transparent;transition:color var(--transicao),
  border-color var(--transicao),background var(--transicao)}
nav a svg{width:15px;height:15px;flex:none;opacity:.75}
nav a:hover{color:var(--cor-txt);background:rgba(255,255,255,.03)}
nav a.on{color:var(--cor-txt);border-bottom-color:var(--cor-acao)}
nav a.on svg{color:var(--cor-acao);opacity:1}

/* --- estrutura --- */
main{padding:var(--esp-6) var(--esp-5) 72px;max-width:1200px;margin:0 auto}
h1{font-size:26px;line-height:1.25;margin:0 0 var(--esp-2);letter-spacing:-.4px;font-weight:640}
h2{font-size:13px;margin:var(--esp-6) 0 var(--esp-3);color:var(--cor-txt-2);
  text-transform:uppercase;letter-spacing:.09em;font-weight:650}
.sub{color:var(--cor-txt-2);margin:0 0 var(--esp-5);font-size:14px;max-width:78ch}
p{max-width:78ch}

/* --- cartoes de metrica --- */
.grid{display:grid;gap:var(--esp-3);grid-template-columns:repeat(auto-fit,minmax(190px,1fr))}
.c{background:linear-gradient(180deg,var(--cor-sup-alta),var(--cor-sup));
  border:1px solid var(--cor-borda);border-radius:var(--r-g);padding:var(--esp-4) var(--esp-4) 15px;
  box-shadow:var(--sombra);position:relative;overflow:hidden;
  transition:border-color var(--transicao),transform var(--transicao)}
.c::before{content:"";position:absolute;inset:0 0 auto;height:2px;background:var(--cor-borda-forte)}
.c.ok::before{background:linear-gradient(90deg,var(--cor-acao),transparent)}
.c.ruim::before{background:linear-gradient(90deg,var(--cor-erro),transparent)}
.c:hover{border-color:var(--cor-borda-forte);transform:translateY(-1px)}
.c b{display:block;font-size:30px;line-height:1.15;letter-spacing:-1px;font-weight:640;
  font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
.c span{display:block;color:var(--cor-txt-2);font-size:12.5px;margin-top:var(--esp-1)}
.c i{display:block;color:var(--cor-txt-3);font-size:11.5px;margin-top:7px;font-style:normal;
  line-height:1.45}
.c.ok b{color:var(--cor-acao)} .c.ruim b{color:var(--cor-erro)} .c.neutro b{color:var(--cor-txt-2)}

/* --- tabelas --- */
.tab-rolo{overflow-x:auto;border:1px solid var(--cor-borda);border-radius:var(--r);
  background:var(--cor-sup)}
table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:10px var(--esp-3);border-bottom:1px solid var(--cor-borda)}
th{color:var(--cor-txt-2);font-weight:600;font-size:11.5px;text-transform:uppercase;
  letter-spacing:.06em;background:var(--cor-fundo-alt);position:sticky;top:0}
tr:last-child td{border-bottom:none}
tbody tr:hover td,table tr:hover td{background:rgba(255,255,255,.02)}
td:last-child,th:last-child{text-align:left}
td.ok{color:var(--cor-acao)} td.ruim{color:var(--cor-erro)}

/* --- texto auxiliar, avisos, vazios --- */
.leg{color:var(--cor-txt-2);font-size:13px;max-width:78ch;line-height:1.6}
.leg b{color:var(--cor-txt)}
.av{background:var(--cor-alerta-fraca);border:1px solid var(--cor-alerta-borda);
  border-left:3px solid var(--cor-alerta);border-radius:var(--r);
  padding:var(--esp-3) var(--esp-4);max-width:78ch;color:#f0d9a8;font-size:13.5px;
  margin:var(--esp-4) 0;line-height:1.6}
.av b{color:var(--cor-alerta)}
.vazio{background:var(--cor-fundo-alt);border:1px dashed var(--cor-borda-forte);
  border-radius:var(--r);padding:var(--esp-6) var(--esp-5);color:var(--cor-txt-3);
  font-size:13.5px;text-align:center}
code{background:var(--cor-fundo-alt);border:1px solid var(--cor-borda);padding:2px 6px;
  border-radius:var(--r-p);font-size:12px;font-family:var(--mono);color:#cbd5e1}
a{color:var(--cor-link);text-decoration-color:rgba(125,211,252,.35);text-underline-offset:3px}
a:hover{text-decoration-color:currentColor}

/* --- botoes: alvo minimo de 44px de altura util, estado desabilitado semantico --- */
button{background:var(--cor-acao);color:#04140a;border:1px solid transparent;
  border-radius:var(--r);padding:11px 18px;font-size:13.5px;font-weight:640;
  font-family:inherit;cursor:pointer;min-height:40px;
  transition:background var(--transicao),transform var(--transicao),opacity var(--transicao)}
button:hover:not(:disabled){background:#2fd66d}
button:active:not(:disabled){transform:scale(.985)}
button:disabled{opacity:.42;cursor:not-allowed}
button.secundario{background:var(--cor-sup-alta);color:var(--cor-txt);border-color:var(--cor-borda-forte)}
button.secundario:hover:not(:disabled){background:#212b3d}

/* --- campos --- */
input,select{background:var(--cor-fundo-alt);border:1px solid var(--cor-borda);
  border-radius:var(--r-p);color:var(--cor-txt);padding:9px 11px;font-size:13.5px;
  font-family:inherit;min-height:38px;transition:border-color var(--transicao)}
input:hover,select:hover{border-color:var(--cor-borda-forte)}
input[type=number]{font-variant-numeric:tabular-nums}
label{font-size:12.5px;color:var(--cor-txt-2)}

/* --- fluxo de eventos --- */
.ev{font-size:12px;color:var(--cor-txt-2);padding:8px var(--esp-3);
  border-bottom:1px solid var(--cor-borda);font-family:var(--mono);line-height:1.5;
  overflow-wrap:anywhere}
.ev:last-child{border-bottom:none}
.ev b{color:var(--cor-txt);font-weight:640;font-family:system-ui,sans-serif}
.ev.erro{background:var(--cor-erro-fraca)} .ev.erro b{color:var(--cor-erro)}
.lista-ev{border:1px solid var(--cor-borda);border-radius:var(--r);background:var(--cor-sup);
  max-height:420px;overflow-y:auto}

/* --- selo de estado --- */
.selo{display:inline-flex;align-items:center;gap:6px;padding:3px 9px;border-radius:999px;
  font-size:11.5px;font-weight:600;border:1px solid var(--cor-borda-forte);
  background:var(--cor-fundo-alt);color:var(--cor-txt-2);vertical-align:middle}
.selo.ok{color:var(--cor-acao);border-color:rgba(34,197,94,.35);background:var(--cor-acao-fraca)}
.selo.ruim{color:var(--cor-erro);border-color:var(--cor-erro-borda);background:var(--cor-erro-fraca)}
.selo::before{content:"";width:6px;height:6px;border-radius:50%;background:currentColor}

::-webkit-scrollbar{width:11px;height:11px}
::-webkit-scrollbar-track{background:var(--cor-fundo)}
::-webkit-scrollbar-thumb{background:var(--cor-borda);border-radius:99px;
  border:3px solid var(--cor-fundo)}
::-webkit-scrollbar-thumb:hover{background:var(--cor-borda-forte)}

@media (max-width:640px){
  main{padding:var(--esp-5) var(--esp-4) 56px}
  h1{font-size:22px} .c b{font-size:25px}
  nav{padding:0 var(--esp-3)}
}
/* Movimento e enfeite, nao informacao: quem pediu menos movimento recebe menos. */
@media (prefers-reduced-motion:reduce){
  *{animation-duration:.01ms!important;transition-duration:.01ms!important}
  .c:hover{transform:none}
}
"""

# Icones em SVG inline (traco 1.75, mesma familia geometrica). Nao e emoji: emoji muda
# de desenho por sistema operacional e nao herda cor do tema.
_ICONES = {
    "/": '<path d="M3 12h5l2-6 4 12 2-6h5"/>',
    "/roadmap": '<path d="M4 6h10M4 12h16M4 18h7"/><circle cx="18" cy="6" r="2"/>',
    "/rotulagem": '<circle cx="12" cy="12" r="3.2"/><path d="M3 12a9 9 0 0 1 9-9m9 9a9 9 0 0 1-9 9"/>',
    "/treino": '<path d="M4 19V9m5 10V5m5 14v-7m5 7V8"/>',
    "/avaliacao": '<path d="M9 11l2.5 2.5L20 5"/><path d="M20 12v7H4V5h11"/>',
    "/metricas": '<path d="M4 18l5-6 4 3 6.5-8"/><path d="M4 4v16h16"/>',
    "/tutorial": '<path d="M4 5.5A2.5 2.5 0 0 1 6.5 3H19v15H6.5A2.5 2.5 0 0 0 4 20.5z"/><path d="M9 8h6"/>',
    "/contagem-ao-vivo": '<circle cx="12" cy="12" r="3"/><path d="M2.5 12S6 5.5 12 5.5 21.5 12 21.5 12 18 18.5 12 18.5 2.5 12 2.5 12z"/>',
}


def _icone(rota):
    d = _ICONES.get(rota, "")
    return (f'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" '
            f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{d}</svg>')


def _nav(rota_atual):
    atual = ' class="on" aria-current="page"'
    itens = "".join(
        f'<a href="{r}"{atual if r == rota_atual else ""}>{_icone(r)}{t}</a>'
        for r, t in _TELAS)
    marca = ('<div class="marca">'
             '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" '
             'stroke="currentColor" stroke-width="1.9" aria-hidden="true">'
             '<ellipse cx="12" cy="13.5" rx="6.5" ry="8"/></svg>Estúdio</div>')
    return f'<nav aria-label="Telas do Estúdio">{marca}{itens}</nav>'


def _pagina(rota_atual, titulo, corpo, script=""):
    # viewport: sem essa meta o navegador de celular renderiza a 980px e encolhe tudo.
    # lang=pt-BR: leitor de tela precisa saber o idioma para pronunciar certo.
    return f"""<!doctype html><html lang="pt-BR"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{titulo} — Estúdio do Contador de Ovos</title>
<style>{_CSS}</style>
{_nav(rota_atual)}
<main>{corpo}</main>
{f"<script>{script}</script>" if script else ""}
"""


def _cartao(valor, rotulo, nota="", tom="neutro"):
    import html as _h
    return (f'<div class="c {tom}"><b>{_h.escape(str(valor))}</b>'
            f'<span>{_h.escape(rotulo)}</span>'
            f'{f"<i>{_h.escape(nota)}</i>" if nota else ""}</div>')


def _leitura_curva(curva):
    """Leitura automatica da curva erro x lote (PLANO.md secao 5): compara os dois
    ultimos pontos de origem v2 (a curva do recomeco, nao a historia arquivada)."""
    v2 = [p for p in curva if p["origem"] != "arquivado_v1"]
    if len(v2) < 2:
        return None
    b = v2[-1]
    # Compara com o ultimo ponto de LOTE DIFERENTE. Dois pontos com o mesmo
    # n_frames_rotulados nao formam curva: e o mesmo modelo medido duas vezes, e a
    # diferenca entre eles e do INSTRUMENTO, nao do lote. Caso real de 2026-08-22: o
    # peso de 31 frames deu -0,18% contra 6 reguas e -0,68% contra 8 — meio ponto
    # percentual so por a regua ter crescido. Ler isso como "piorou, investigue o dado"
    # mandaria a proxima sessao cacar um problema que nao existe.
    a = next((p for p in reversed(v2[:-1])
              if p["n_frames_rotulados"] != b["n_frames_rotulados"]), None)
    if a is None:
        return ("mesmo lote medido mais de uma vez — a diferença entre os pontos é da "
                "régua, não do modelo. Só um lote novo move a curva.")
    delta = abs(float(b["erro_regua_pct"])) - abs(float(a["erro_regua_pct"]))
    if delta < -0.2:
        return "melhorando → rotular mais tende a pagar."
    if abs(delta) <= 0.2:
        return "achatou → pare de rotular, o gargalo mudou (PLANO.md seção 5)."
    return "piorou → investigar antes de rotular mais (dado ruim entrando no lote?)."


def _bloco_curva(curva):
    import html as _h
    cabecalho = """<h2>Curva erro &times; lote</h2>
<p class="leg">Cada linha é um treino medido contra a régua — é a curva que decide quando
parar de rotular (<code>PLANO.md</code> §5). Pontos marcados <code>arquivado_v1</code> são
história: foram medidos contra as réguas antigas, que já foram arquivadas, então
<b>não são comparáveis</b> com nada medido daqui pra frente (ver
<code>_arquivo_v1/LEIA.txt</code>).</p>"""
    if not curva:
        return (cabecalho + '<div class="vazio">Nenhum ponto ainda. Um ponto nasce '
                'quando um treino é medido contra a régua na tela Avaliação.</div>')
    linhas_curva = "".join(
        f"<tr><td>{p['n_frames_rotulados']}</td><td>{p['treino_id']}</td>"
        f"<td>{float(p['conf']):.2f}</td>"
        f"<td class=\"{'ok' if abs(float(p['erro_regua_pct'])) <= 1.0 else 'ruim'}\">"
        f"{float(p['erro_regua_pct']):+.1f}%</td>"
        f"<td>{p['faltou']}</td><td>{p['sobrou']}</td><td>{_h.escape(p['origem'])}</td></tr>"
        for p in curva)
    leitura = _leitura_curva(curva)
    nota = f'<p class="leg"><b>Leitura automática:</b> {leitura}</p>' if leitura else ""
    return f"""{cabecalho}{nota}
<div class="tab-rolo"><table><tr><th>frames</th><th>treino</th><th>conf</th>
<th>erro régua</th><th>faltou</th><th>sobrou</th><th>origem</th></tr>
{linhas_curva}</table></div>"""


def pagina_visao_geral():
    import html as _h
    e = estado()

    frames_txt = f"{e['dataset']['n_frames']} / {e['dataset']['teto_janela_treino']}"
    cartoes = [
        _cartao(frames_txt, "frames rotulados / teto da janela de treino",
                "teto medido: janela 0:00–7:00, espaçamento de 6 s entre frames"),
        _cartao(e["dataset"]["n_instancias"], "instâncias de ovo no dataset",
                "um clique humano no centro de cada ovo"),
        _cartao(e["reguas"]["n_frames_regua"], "réguas (verdade-terreno)",
                f"{e['reguas']['n_na_reserva_teste']} na reserva de teste",
                "ruim" if e["reguas"]["n_frames_regua"] == 0 else "ok"),
    ]

    if e["ultimo_treino"]:
        t = e["ultimo_treino"]
        erro = t.get("erro_regua")
        if erro is not None:
            tom = "ok" if abs(erro) <= P.ALVO_ERRO else "ruim"
            cartoes.append(_cartao(f"{erro:+.1%}", "erro do último treino contra a régua",
                                    f"alvo ±{P.ALVO_ERRO:.0%} — é este o número que decide "
                                    "o projeto", tom))
        else:
            cartoes.append(_cartao(t["id"], "último treino",
                                    "ainda sem medição contra régua", "neutro"))
    else:
        cartoes.append(_cartao("—", "último treino",
                               "nenhum treino ainda — o dataset está vazio"))

    if e["reguas"]["n_frames_regua"] == 0:
        aviso = ('<div class="av"><b>Sem régua ainda — comece por aqui.</b> As réguas v1 '
                 'foram arquivadas (ver <code>_arquivo_v1/LEIA.txt</code>). Sem régua não '
                 'há medição, só opinião: nenhum número de treino significa nada até '
                 'existir contagem humana para comparar. Primeira tarefa: abra '
                 '<a href="/rotulagem">Rotulagem</a>, aba <b>Régua</b>, e crie pelo menos '
                 '3 réguas — sendo <b>1 dentro da reserva de teste</b> '
                 f'(frame ≥ {FRAME_RESERVA_TESTE}), que é a que confere a contagem ao '
                 'vivo.</div>')
    else:
        aviso = ""

    bloco_curva = _bloco_curva(e["curva"])

    if e["eventos_recentes"]:
        linhas_ev = '<div class="lista-ev">' + "".join(
            f'<div class="ev {"erro" if ev["evento"] == "erro" else ""}">'
            f'{_h.escape(ev["ts"])} — <b>{_h.escape(ev["evento"])}</b> '
            f'{_h.escape(json.dumps({k: v for k, v in ev.items() if k not in ("ts", "evento")}, ensure_ascii=False))}'
            f'</div>' for ev in e["eventos_recentes"][:15]) + '</div>'
    else:
        linhas_ev = '<div class="vazio">Nenhum evento ainda.</div>'

    corpo = f"""<h1>Estúdio do Contador de Ovos</h1>
<p class="sub">Painel local de rotulagem, treino e avaliação. Trilho <b>software</b>:
100% sobre vídeo gravado — não existe câmera neste projeto ainda, e nada aqui sai
desta máquina.</p>
{aviso}
<div class="grid">{"".join(cartoes)}</div>
{bloco_curva}
<h2>Eventos recentes</h2>
<p class="leg">Tudo que o Estúdio faz é gravado em <code>estudio/eventos.jsonl</code>,
inclusive erro com traceback. É por aqui que uma sessão futura descobre o que aconteceu
sem ter que perguntar.</p>
{linhas_ev}"""
    return _pagina("/", "Visão geral", corpo)


_ROTULAGEM_CSS = """
.duas-colunas{display:grid;grid-template-columns:minmax(230px,290px) 1fr;
  gap:var(--esp-5);align-items:start}
/* Barra de progresso do lote. Existe porque durante 3 h de clique a pergunta que se faz
   o tempo todo e "quanto falta", e contar item de lista nao responde isso. */
.progresso{height:6px;background:var(--cor-fundo-alt);border-radius:99px;overflow:hidden;
  margin-top:6px}
.progresso i{display:block;height:100%;background:var(--cor-acao);border-radius:99px;
  transition:width var(--transicao)}
.lista-fila .item.aberto{background:var(--cor-acao-fraca);
  box-shadow:inset 3px 0 0 var(--cor-acao)}
.lista-fila .item.proximo span:first-child{color:var(--cor-txt);font-weight:600}
.chk-pre{display:flex;align-items:center;gap:8px;margin-top:14px;font-size:13px;
  flex-wrap:wrap}
.chk-pre input{width:16px;height:16px;margin:0}
/* Esta e a tela de EXECUCAO, nao de leitura: o cabecalho cede altura e largura para a
   foto. Medido com Playwright numa janela de 1920x1080 — com o cabecalho padrao sobravam
   604 px de foto e ~380 px do lado direito ficavam vazios. */
main{max-width:1800px}
h1{font-size:23px;margin:0 0 4px}
.sub{margin:0 0 12px;font-size:13px}
.tabs{margin-bottom:14px}
.painel{background:var(--cor-sup);border:1px solid var(--cor-borda);
  border-radius:var(--r-g);padding:var(--esp-4);box-shadow:var(--sombra)}
.lista-fila{max-height:460px;overflow-y:auto;background:var(--cor-sup);
  border:1px solid var(--cor-borda);border-radius:var(--r)}
.lista-fila .item{display:flex;justify-content:space-between;align-items:center;gap:var(--esp-2);
  padding:10px var(--esp-3);border-bottom:1px solid var(--cor-borda);font-size:13px;
  transition:background var(--transicao)}
.lista-fila .item:last-child{border-bottom:none}
.lista-fila .item:hover{background:rgba(255,255,255,.025)}
.lista-fila button{padding:6px 12px;font-size:12px;min-height:32px}
.form-regua{background:var(--cor-sup);border:1px solid var(--cor-borda);
  border-radius:var(--r-g);padding:var(--esp-4);margin-top:var(--esp-3);box-shadow:var(--sombra)}
.form-regua label{display:block;margin:var(--esp-3) 0 5px}
.form-regua input{width:100%}
.tela-wrap{background:var(--cor-sup);border:1px solid var(--cor-borda);
  border-radius:var(--r-g);padding:var(--esp-4);box-shadow:var(--sombra)}
/* A foto cabe na tela por ALTURA, nao por largura: o recorte e 1265x1080 (quase quadrado)
   e ajustar por largura dentro da coluna estourava a altura e obrigava a rolar durante o
   clique — perder o lugar no meio de 100 ovos custa mais que qualquer pixel de zoom. */
.tela-scroll{overflow:auto;max-height:86vh;border:1px solid var(--cor-borda);
  border-radius:var(--r);background:#000;display:flex;justify-content:center}
.tela-scroll img{display:block;cursor:crosshair;margin:0 auto;max-width:none}
.barra{display:flex;gap:var(--esp-3);align-items:center;flex-wrap:wrap;
  margin-bottom:var(--esp-3)}
.barra .contadores{font-size:13px;color:var(--cor-txt-2);display:flex;gap:var(--esp-4);
  flex-wrap:wrap;align-items:baseline}
.barra .contadores b{color:var(--cor-txt);font-size:20px;font-weight:640;
  font-variant-numeric:tabular-nums;margin-left:5px}
.aviso-saldo{background:var(--cor-alerta-fraca);border:1px solid var(--cor-alerta-borda);
  border-left:3px solid var(--cor-alerta);color:#f0d9a8;border-radius:var(--r);
  padding:var(--esp-3) var(--esp-4);margin-top:var(--esp-3);font-size:13px;line-height:1.6}
.ok-msg{background:var(--cor-acao-fraca);border:1px solid rgba(34,197,94,.3);
  border-left:3px solid var(--cor-acao);color:#a7e9bd;border-radius:var(--r);
  padding:var(--esp-3) var(--esp-4);margin-top:var(--esp-3);font-size:13px}
.tabs{display:inline-flex;gap:var(--esp-1);margin-bottom:var(--esp-5);padding:var(--esp-1);
  background:var(--cor-fundo-alt);border:1px solid var(--cor-borda);border-radius:var(--r)}
.tabs button{background:transparent;color:var(--cor-txt-2);border:1px solid transparent;
  min-height:36px;padding:8px 16px;font-weight:600}
.tabs button:hover:not(.on){background:rgba(255,255,255,.04);color:var(--cor-txt)}
.tabs button.on{background:var(--cor-sup-alta);color:var(--cor-txt);
  border-color:var(--cor-borda-forte);box-shadow:0 1px 2px rgba(0,0,0,.3)}

/* Imagem ainda sem src nao pode aparecer como icone de imagem quebrada: ate a primeira
   contagem rodar, o lugar dela mostra o estado vazio explicando o que vai acontecer. */
img:not([src]){display:none}
.palco-vazio{display:flex;align-items:center;justify-content:center;min-height:280px;
  color:var(--cor-txt-3);font-size:13.5px;text-align:center;padding:var(--esp-5);
  line-height:1.6}
img[src] ~ .palco-vazio{display:none}

/* Folha de contato da fila de revisao. Grade automatica: quem revisa varre com os olhos,
   entao as miniaturas tem que caber lado a lado sem rolagem horizontal. */
#folhaContato{display:grid;gap:var(--esp-3);
  grid-template-columns:repeat(auto-fill,minmax(150px,1fr))}
#folhaContato.vazio{display:block}
.marca{margin:0;background:var(--cor-fundo-alt);border:1px solid var(--cor-borda);
  border-radius:var(--r);overflow:hidden}
.marca.revisada{border-color:var(--cor-acao);opacity:.55}
.marca img{width:100%;display:block}
.marca figcaption{padding:6px 8px;font-size:12px;line-height:1.5}
.marca figcaption .leg{display:block}
.marca .botoes{display:flex;gap:4px;margin-top:6px}
.marca .botoes button{padding:4px 6px;font-size:11px;min-height:26px;flex:1}
.marca figcaption i{color:var(--cor-acao);font-style:normal;font-weight:600}

/* O seletor de arquivo nativo do Windows nao aceita estilo; o padrao e escondê-lo e
   vestir o <label> que o dispara — continua sendo o input real, entao teclado,
   leitor de tela e o dialogo do sistema seguem funcionando igual. */
.arq{position:absolute;width:1px;height:1px;opacity:0;pointer-events:none}
.arq-rotulo{display:inline-flex;align-items:center;gap:var(--esp-2);cursor:pointer;
  background:var(--cor-sup-alta);border:1px dashed var(--cor-borda-forte);
  border-radius:var(--r);padding:11px 16px;font-size:13.5px;color:var(--cor-txt);
  min-height:40px;transition:border-color var(--transicao),background var(--transicao)}
.arq-rotulo:hover{border-color:var(--cor-acao);background:#212b3d}
.arq:focus-visible + .arq-rotulo{outline:2px solid var(--cor-acao);outline-offset:2px}
.arq-nome{color:var(--cor-txt-2);font-size:13px}

@media (max-width:900px){.duas-colunas{grid-template-columns:1fr}}
"""


def pagina_rotulagem():
    poluicao = """<div class="tab-rolo" style="max-width:440px"><table>
<tr><th>conf</th><th>lixo na margem</th><th>ovos perdidos / 250</th></tr>
<tr><td>0,25</td><td>+34</td><td>6</td></tr>
<tr><td>0,40</td><td>+13</td><td>11</td></tr>
<tr><td><b>0,45 (padrão)</b></td><td>+6</td><td>14</td></tr>
<tr><td>0,50</td><td>+2</td><td>15</td></tr>
</table></div>"""

    corpo = f"""<h1>Rotulagem</h1>
<p class="sub">Clique no <b>centro</b> de cada ovo. Dataset: vale todo ovo com o centro na
imagem, mesmo cortado pela borda. Régua: só dentro do quadrado verde.</p>

<div class="tabs" role="tablist">
<button id="tabDataset" class="on" role="tab" onclick="mudarModo('dataset')">Dataset (treino)</button>
<button id="tabRegua" role="tab" onclick="mudarModo('regua')">Régua (verdade-terreno)</button>
</div>

<div class="duas-colunas">
<div>
  <div id="painelDataset">
    <div class="painel">
      <div id="totalLote" class="leg"></div>
      <label class="chk-pre"><input id="usarPre" type="checkbox"> pré-anotação
        <span class="leg" id="legPre">desligada — clique no frio</span></label>
      <details style="margin-top:14px">
        <summary class="leg">crescer o lote e confiança da pré-anotação</summary>
        <div class="barra" style="margin-top:12px">
          <button onclick="gerarFrames(5)">+5 frames</button>
          <button class="secundario" onclick="gerarFrames(10)">+10</button>
          <button class="secundario" onclick="gerarFrames(20)">+20</button>
        </div>
        <p class="leg">Só da janela de treino (frame &lt; {FRAME_RESERVA_TESTE}). Crescer o
        lote nunca refaz trabalho.</p>
        <label for="confPre" style="display:block;margin-top:14px">confiança da pré-anotação
          <input id="confPre" type="number" step="0.05" min="0" max="1" value="0.45"
                 style="width:82px;margin-left:8px">
        </label>
        <p class="leg" style="margin-top:10px">Caixa falsa na margem por limiar (medido,
        <code>REGISTRO.md</code> 2026-08-01):</p>
        {poluicao}
      </details>
    </div>
    <h2>Fila</h2>
    <div id="fila" class="lista-fila"><div class="vazio">carregando…</div></div>
  </div>
  <div id="painelRegua" style="display:none">
    <div class="form-regua">
      <p class="leg" style="margin-top:0">Só frame &ge; {FRAME_RESERVA_TESTE} (reserva de
      teste). Dupla contagem = mesmo frame, nome de contador diferente.</p>
      <label for="rVideo">vídeo</label><input id="rVideo" value="{VIDEO_PADRAO}">
      <label for="rFrame">frame</label>
      <input id="rFrame" type="number" value="{FRAME_RESERVA_TESTE}">
      <label for="rContador">contador (seu nome ou apelido)</label>
      <input id="rContador" value="" autocomplete="off">
      <div style="margin-top:16px"><button onclick="abrirRegua()">Abrir frame</button></div>
    </div>
    <h2>Réguas existentes</h2>
    <div id="listaReguas" class="lista-fila"><div class="vazio">carregando…</div></div>
  </div>
</div>

<div class="tela-wrap">
  <div class="barra">
    <div class="contadores">
      <span>ovos<b id="nOvos">—</b></span>
      <span>saldo vs. pré-anotação<b id="nSaldo">—</b></span>
    </div>
  </div>
  <div class="barra">
    <button class="secundario" onclick="zoom(-10)">− zoom</button>
    <button class="secundario" onclick="zoom(10)">+ zoom</button>
    <span id="zoomTxt" class="leg">100%</span>
    <button class="secundario" onclick="desfazer()">desfazer (z)</button>
    <button id="btnSalvar" onclick="salvar()" disabled>Salvar e ir para o próximo</button>
    <span class="leg">esq marca &middot; dir apaga &middot; z desfaz</span>
  </div>
  <div class="tela-scroll">
    <img id="tela" alt="frame para rotular">
    <div class="palco-vazio">Escolha um frame na fila ao lado para começar a clicar.</div>
  </div>
  <div id="mensagem"></div>
</div>
</div>"""

    script = f"const FRAME_RESERVA_TESTE = {FRAME_RESERVA_TESTE};\n" + r"""
let modo = 'dataset', sessaoAberta = false, larguraNatural = 0, zoomPct = 100;
let frameAberto = null;
// A foto e ajustada por ALTURA (ver .tela-scroll no CSS): o recorte e 1265x1080, quase
// quadrado, e encaixar por largura estourava a altura. O zoom multiplica a altura medida.
const ALTURA_MINIMA_PX = 320;
// O que fica ABAIXO da foto e tambem ocupa altura: borda do quadro, padding do painel e a
// area de mensagem do "salvo — abrindo frame N". Medido com Playwright: sem descontar
// isso a pagina fechava em 1151 px numa janela de 1080 e voltava a rolar.
const RESPIRO_PX = 96;

function j(url, corpo) {
  return fetch(url, {method: corpo ? 'POST' : 'GET',
    headers: corpo ? {'Content-Type': 'application/json'} : {},
    body: corpo ? JSON.stringify(corpo) : undefined}).then(r => r.json());
}

function mudarModo(m) {
  modo = m;
  document.getElementById('tabDataset').className = m === 'dataset' ? 'on' : '';
  document.getElementById('tabRegua').className = m === 'regua' ? 'on' : '';
  document.getElementById('painelDataset').style.display = m === 'dataset' ? '' : 'none';
  document.getElementById('painelRegua').style.display = m === 'regua' ? '' : 'none';
}

function carregarFila() {
  return j('/api/rotulagem/fila').then(d => {
    const feitos = d.total_lote - d.pendentes.length;
    const pct = d.total_lote ? Math.round(100 * feitos / d.total_lote) : 0;
    document.getElementById('totalLote').innerHTML =
      `<b style="font-size:20px;color:var(--cor-txt)">${feitos}</b> de ${d.total_lote} frames prontos
       <div class="progresso"><i style="width:${pct}%"></i></div>`;
    const el = document.getElementById('fila');
    if (!d.pendentes.length) {
      el.innerHTML = '<div class="vazio">Lote inteiro rotulado. Use "crescer o lote" para sortear mais.</div>';
      return d;
    }
    // O primeiro pendente e marcado como proximo, e o que estiver aberto fica destacado:
    // durante 3 h de clique a tela precisa responder "onde eu estou" sem ninguem contar.
    el.innerHTML = d.pendentes.map((p, i) => {
      const aberto = p.frame === frameAberto;
      const cls = aberto ? ' aberto' : (i === 0 ? ' proximo' : '');
      return `<div class="item${cls}"><span>frame ${p.frame}${aberto ? ' — aberto' : ''}</span>
       <button onclick="abrirDataset('${p.video}', ${p.frame})">abrir</button></div>`;
    }).join('');
    return d;
  });
}

function carregarReguas() {
  j('/api/estado').then(e => {
    const el = document.getElementById('listaReguas');
    const lista = e.reguas.lista;
    if (!lista.length) { el.innerHTML = '<div class="vazio">Nenhuma régua ainda — é a primeira tarefa do recomeço.</div>'; return; }
    el.innerHTML = lista.map(r =>
      `<div class="item"><span>frame ${r.frame} ${r.frame >= FRAME_RESERVA_TESTE ? '(reserva)' : ''}</span>
       <span class="leg">${r.contadores.join(', ')}</span></div>`).join('');
  });
}

function gerarFrames(n) {
  j('/api/rotulagem/gerar_frames', {n}).then(d => {
    document.getElementById('totalLote').textContent = `${d.total_lote} frames no lote atual`;
    carregarFila();
  });
}

function abrirDataset(video, frame) {
  const conf = parseFloat(document.getElementById('confPre').value || '0.45');
  const pre = document.getElementById('usarPre').checked;
  frameAberto = frame;
  j('/api/rotulagem/abrir', {video, frame, modo: 'dataset', conf, pre})
    .then(mostrarSessao).then(carregarFila);
}

function abrirRegua() {
  const video = document.getElementById('rVideo').value;
  const frame = parseInt(document.getElementById('rFrame').value, 10);
  const contador = document.getElementById('rContador').value;
  if (!contador.trim()) { alert('preencha o nome do contador — é ele que separa a dupla contagem'); return; }
  j('/api/rotulagem/abrir', {video, frame, modo: 'regua', contador}).then(mostrarSessao);
}

let nPre = 0;
function mostrarSessao(d) {
  document.getElementById('mensagem').innerHTML = '';
  if (d.erro) { document.getElementById('mensagem').innerHTML = `<div class="aviso-saldo">${d.erro}</div>`; return; }
  sessaoAberta = true;
  nPre = d.n_pre !== undefined ? d.n_pre : nPre;
  larguraNatural = d.largura || larguraNatural;
  atualizarImagem(d);
  aplicarZoom();
  document.getElementById('btnSalvar').disabled = false;
}

function atualizarImagem(d) {
  document.getElementById('tela').src = 'data:image/jpeg;base64,' + d.imagem_b64;
  document.getElementById('nOvos').textContent = d.n_pontos;
  const saldo = d.n_pontos - nPre;
  document.getElementById('nSaldo').textContent = (saldo >= 0 ? '+' : '') + saldo;
}

function coordsClique(e) {
  const img = document.getElementById('tela');
  const r = img.getBoundingClientRect();
  const escalaX = img.naturalWidth / r.width, escalaY = img.naturalHeight / r.height;
  return {x: (e.clientX - r.left) * escalaX, y: (e.clientY - r.top) * escalaY};
}

document.addEventListener('DOMContentLoaded', () => {
  const img = document.getElementById('tela');
  img.addEventListener('click', e => {
    if (!sessaoAberta) return;
    const {x, y} = coordsClique(e);
    j('/api/rotulagem/clique', {tipo: 'esq', x, y}).then(atualizarImagem);
  });
  img.addEventListener('contextmenu', e => {
    e.preventDefault();
    if (!sessaoAberta) return;
    const {x, y} = coordsClique(e);
    j('/api/rotulagem/clique', {tipo: 'dir', x, y}).then(atualizarImagem);
  });
  document.addEventListener('keydown', e => { if (e.key === 'z' && sessaoAberta) desfazer(); });
  window.addEventListener('resize', () => { if (sessaoAberta) aplicarZoom(); });
  document.getElementById('usarPre').addEventListener('change', e => {
    document.getElementById('legPre').textContent = e.target.checked
      ? 'LIGADA — só depois do 1º treino; saldo zero = você só aprovou'
      : 'desligada — clique no frio';
  });
  carregarFila();
  carregarReguas();
});

function desfazer() {
  if (!sessaoAberta) return;
  j('/api/rotulagem/desfazer', {}).then(atualizarImagem);
}

function zoom(delta) {
  zoomPct = Math.max(50, Math.min(250, zoomPct + delta));
  aplicarZoom();
}

function aplicarZoom() {
  const img = document.getElementById('tela');
  const wrap = document.querySelector('.tela-scroll');
  // A altura disponivel e MEDIDA, nao fixada em vh: o cabecalho muda de altura conforme a
  // largura da janela, e uma constante que erre por 200 px devolve exatamente o scroll que
  // esta tela existe para nao ter. Medido com Playwright em 1920x1080: 82vh dava 886 px de
  // foto e 1357 px de pagina numa janela de 1080 — rolava.
  const topoDoc = wrap.getBoundingClientRect().top + window.scrollY;
  const disponivel = Math.max(ALTURA_MINIMA_PX, window.innerHeight - topoDoc - RESPIRO_PX);
  img.style.height = (disponivel * zoomPct / 100) + 'px';
  img.style.width = 'auto';
  document.getElementById('zoomTxt').textContent = zoomPct + '%';
}

function salvar() {
  if (!sessaoAberta) return;
  j('/api/rotulagem/salvar', {}).then(d => {
    const msg = document.getElementById('mensagem');
    if (d.erro) { msg.innerHTML = `<div class="aviso-saldo">${d.erro}</div>`; return; }
    sessaoAberta = false;
    frameAberto = null;
    document.getElementById('btnSalvar').disabled = true;
    carregarReguas();
    carregarFila().then(f => {
      // Saldo zero = "voce so aprovou, nao curou" (PLANO_SEMANA.md, quarta). Nesse caso a
      // tela PARA de propósito: avancar sozinho esconderia justamente o aviso que precisa
      // ser lido, e foi assim que o lote 1 virou pseudo-rotulo sem ninguem notar.
      if (d.aviso) { msg.innerHTML = `<div class="aviso-saldo">${d.aviso}</div>`; return; }
      if (modo !== 'dataset' || !f.pendentes.length) {
        msg.innerHTML = `<div class="ok-msg">salvo.</div>`;
        return;
      }
      const p = f.pendentes[0];
      msg.innerHTML = `<div class="ok-msg">salvo — abrindo frame ${p.frame}</div>`;
      abrirDataset(p.video, p.frame);
    });
  });
}
"""
    return _pagina("/rotulagem", "Rotulagem", corpo, script).replace(
        "</style>", _ROTULAGEM_CSS + "</style>")


def pagina_treino():
    corpo = """<h1>Treino</h1>
<p class="sub">Um treino real do YOLO11n sobre o dataset atual, com um botão só. Os
números abaixo são os que <code>treino.treinar()</code> vai <b>de fato</b> aplicar — a
tela lê, nunca recalcula por conta. Repare em <b>passos de gradiente</b>, não em épocas:
época não é a unidade de treino. Em 2026-08-01, 8 imagens com batch 8 davam 1 passo por
época, e 80 épocas viraram 80 passos: o modelo saiu com confiança máxima de 0,045,
inútil (<code>REGISTRO.md</code>).</p>

<div id="antes"><div class="vazio">carregando…</div></div>

<h2>Progresso</h2>
<div id="progresso" class="vazio">Nenhum treino rodando.</div>

<h2>Resultado</h2>
<div id="resultado" class="vazio">Nenhum treino concluído ainda nesta sessão.</div>
"""
    script = r"""
function j(url, corpo) {
  return fetch(url, {method: corpo ? 'POST' : 'GET',
    headers: corpo ? {'Content-Type': 'application/json'} : {},
    body: corpo ? JSON.stringify(corpo) : undefined}).then(r => r.json());
}

function carregarPreview() {
  j('/api/treino/preview').then(p => {
    const el = document.getElementById('antes');
    if (p.erro) { el.innerHTML = `<div class="vazio">${p.erro}</div>`; return; }
    el.innerHTML = `<div class="grid">
      <div class="c"><b>${p.n_treino}</b><span>imagens de treino</span></div>
      <div class="c"><b>${p.n_val}</b><span>imagens de validação</span>
        <i>saem do mesmo vídeo: medem ajuste, não generalização</i></div>
      <div class="c"><b>${p.n_instancias}</b><span>instâncias de ovo</span></div>
      <div class="c"><b>${p.epocas_efetivas}</b><span>épocas efetivas</span>
        <i>você pediu ${p.epocas_pedidas}; foram escaladas pelo tamanho do lote</i></div>
      <div class="c ok"><b>${p.passos_gradiente}</b><span>passos de gradiente</span>
        <i>a unidade que importa de verdade</i></div>
      <div class="c"><b>${p.imgsz}</b><span>imgsz (px)</span>
        <i>960 e não 640: a fronteira entre dois ovos colados é o primeiro detalhe
        que some ao reduzir</i></div>
    </div>
    <div style="margin-top:20px"><button id="btnTreinar" onclick="iniciar()">Treinar agora</button></div>`;
  });
}

function iniciar() {
  const btn = document.getElementById('btnTreinar');
  if (btn) btn.disabled = true;
  j('/api/treino/iniciar', {}).then(r => {
    if (r.erro) { alert(r.erro); if (btn) btn.disabled = false; return; }
    poll();
  });
}

function poll() {
  j('/api/treino/estado').then(e => {
    const prog = document.getElementById('progresso');
    if (e.status === 'ocioso') {
      prog.innerHTML = '<div class="vazio">Nenhum treino rodando.</div>';
      return;
    }
    const meta = e.preview || {};
    const n = e.progresso.length;
    prog.className = '';
    prog.innerHTML = `<div class="tab-rolo"><table>
      <tr><th>época</th><th>box_loss treino</th><th>cls_loss treino</th>
      <th>box_loss val</th><th>cls_loss val</th><th>mAP50</th></tr>` +
      e.progresso.slice(-8).map(r => `<tr><td>${r.epoch}</td>
        <td>${r['train/box_loss'] || ''}</td><td>${r['train/cls_loss'] || ''}</td>
        <td>${r['val/box_loss'] || ''}</td><td>${r['val/cls_loss'] || ''}</td>
        <td>${r['metrics/mAP50(B)'] || ''}</td></tr>`).join('') + `</table></div>
      <p class="leg">${n} de ${meta.epocas_efetivas || '?'} épocas registradas.
      Loss de treino e de validação caindo juntas = ainda aprendendo; validação subindo
      com treino caindo = decorando (ver <a href="/metricas">Métricas</a>).</p>`;

    if (e.status === 'rodando') {
      setTimeout(poll, 3000);
    } else if (e.status === 'concluido') {
      const d = e.dados;
      const res = document.getElementById('resultado');
      res.className = '';
      res.innerHTML = `<div class="grid">
        <div class="c ok"><b>${d.peso.split(/[\\/]/).pop()}</b><span>peso salvo</span>
          <i>${d.id}</i></div>
        <div class="c"><b>${d.mAP50 || '?'}</b><span>mAP50 (validação)</span>
          <i>métrica de treino, não do projeto: o lote 1 teve mAP50 0,983 e empatou com a
          baseline em −2,4% de contagem</i></div>
        <div class="c"><b>${d.precisao || '?'}</b><span>precisão</span></div>
        <div class="c"><b>${d.revocacao || '?'}</b><span>revocação</span></div>
      </div>
      <p class="leg" style="margin-top:14px"><b>Este treino ainda não tem número que
      valha:</b> mAP não decide nada aqui. Vá para
      <a href="/avaliacao">Avaliação</a> — calibre a confiança na validação e só então
      meça contra a régua. Sandbox visual deste peso:
      <a href="/${e.sandbox || ''}" target="_blank">abrir</a>.</p>`;
      const btn = document.getElementById('btnTreinar');
      if (btn) btn.disabled = false;
      carregarPreview();
    } else if (e.status === 'erro') {
      document.getElementById('resultado').className = '';
      document.getElementById('resultado').innerHTML =
        `<div class="aviso-saldo"><b>O treino falhou:</b> ${e.mensagem}
         <br>O traceback completo está em <code>estudio/eventos.jsonl</code>.</div>`;
      const btn = document.getElementById('btnTreinar');
      if (btn) btn.disabled = false;
    }
  });
}

document.addEventListener('DOMContentLoaded', () => { carregarPreview(); poll(); });
"""
    return _pagina("/treino", "Treino", corpo, script).replace(
        "</style>", _ROTULAGEM_CSS + "</style>")


def pagina_avaliacao():
    corpo = """<h1>Avaliação e calibração</h1>
<p class="sub">Dois passos, e a ordem não é decorativa. Escolher o limiar de confiança
olhando a régua seria <b>fraude estatística</b>: a régua é o único conjunto de teste do
projeto, e ajustar um parâmetro nela faz o resultado medir a sua escolha, não o detector.
Por isso o passo 1 só aceita <code>dataset/val.txt</code>, e não existe campo nesta tela
para apontar para a régua. Já quase aconteceu em 2026-08-01: 0,35 calibrado na régua
contra 0,40 na validação — 2 pontos percentuais, o suficiente para trocar "reprovado"
por "aprovado".</p>

<div class="painel" style="max-width:560px">
  <label for="peso">peso a avaliar</label>
  <div style="margin-top:6px">
    <select id="peso" style="width:100%">
      <option value="baseline">baseline (watershed, sem peso)</option>
    </select>
  </div>
</div>

<h2>Passo 1 — calibrar a confiança na validação</h2>
<p class="leg">Varre o limiar <code>CONF_MINIMA</code> contra
<code>dataset/val.txt</code> e mostra onde o erro fica estável — o <b>platô</b>. Platô
largo significa que o modelo separa ovo de fundo com folga. Sem platô, o limiar está
fazendo o trabalho que a qualidade do modelo deveria fazer, e qualquer número dali é
frágil (foi o caso do lote 1: 0,05 de confiança mexia o erro em 3 pontos percentuais).
O valor ótimo muda a cada treino — recalibre sempre.</p>
<button onclick="calibrar()">Calibrar na validação</button>
<div id="calibracao" class="vazio" style="margin-top:16px">Ainda não calibrado.</div>

<h2>Passo 2 — medir contra a régua</h2>
<p class="leg">Agora sim, com a confiança já fixada no passo 1. <b>Este é o número que
decide o projeto</b> — não o mAP do treino.</p>
<div class="barra">
  <label for="confFixada">confiança fixada
    <input id="confFixada" type="number" step="0.01" min="0" max="1" value="0.40"
           style="width:88px;margin-left:8px">
  </label>
  <button onclick="medir()">Medir contra a régua</button>
</div>
<div id="medicao" class="vazio" style="margin-top:16px">Ainda não medido.</div>

<h2>Comparar dois pesos num frame</h2>
<p class="leg">Mesma imagem, os dois modelos desenhados por cima: onde eles discordam é
onde vale olhar. <b>Laranja = peso A, vermelho = peso B.</b></p>
<div class="barra">
  <label>peso A<br><select id="pesoA"></select></label>
  <label>peso B<br><select id="pesoB"></select></label>
  <label>frame<br><input id="frameComparar" type="number" placeholder="ex. 12528"
    style="width:150px"></label>
  <button class="secundario" onclick="comparar()">Comparar</button>
</div>
<div id="comparacao"></div>
"""
    script = r"""
function j(url, corpo) {
  return fetch(url, {method: corpo ? 'POST' : 'GET',
    headers: corpo ? {'Content-Type': 'application/json'} : {},
    body: corpo ? JSON.stringify(corpo) : undefined}).then(r => r.json());
}

function carregarPesos() {
  j('/api/avaliacao/pesos').then(d => {
    const opcoes = '<option value="baseline">baseline (watershed, sem peso)</option>' +
      d.pesos.map(p => `<option value="${p.peso}">${p.treino_id} (mAP50 ${p.mAP50 || '?'})</option>`).join('');
    document.getElementById('peso').innerHTML = opcoes;
    document.getElementById('pesoA').innerHTML = opcoes;
    document.getElementById('pesoB').innerHTML = opcoes;
  });
}

function calibrar() {
  const peso = document.getElementById('peso').value;
  const el = document.getElementById('calibracao');
  el.className = ''; el.textContent = 'calibrando…';
  j('/api/avaliacao/calibrar', {peso}).then(d => {
    if (d.erro) { el.className = 'vazio'; el.textContent = d.erro; return; }
    const linhas = d.resultados.map(r =>
      `<tr><td>${r.conf.toFixed(2)}</td><td>${(r.erro * 100).toFixed(1)}%</td></tr>`).join('');
    let plato = `<div class="aviso-saldo"><b>Sem platô.</b> O erro não fica estável em
      nenhuma faixa de confiança, então o limiar está fazendo o trabalho que a qualidade
      do modelo deveria fazer. Qualquer valor escolhido aqui é frágil — o caminho é mais
      dado curado, não um limiar melhor.</div>`;
    if (d.plato) {
      plato = `<div class="ok-msg"><b>Platô de ${d.plato.conf_min.toFixed(2)} a
        ${d.plato.conf_max.toFixed(2)}</b> (largura ${d.plato.largura.toFixed(2)}), com
        erro de ${(d.plato.erro_no_plato*100).toFixed(1)}% na validação.
        Confiança recomendada: <b>${d.plato.recomendado.toFixed(2)}</b> — já preenchida
        no passo 2.</div>`;
      document.getElementById('confFixada').value = d.plato.recomendado.toFixed(2);
    }
    el.innerHTML = plato + `<details style="margin-top:12px">
      <summary class="leg" style="cursor:pointer">tabela completa (${d.resultados.length} pontos de confiança)</summary>
      <div class="tab-rolo" style="margin-top:8px;max-height:320px;overflow-y:auto">
      <table><tr><th>conf</th><th>erro na validação</th></tr>${linhas}</table></div></details>`;
  });
}

function medir() {
  const peso = document.getElementById('peso').value;
  const conf = parseFloat(document.getElementById('confFixada').value);
  const el = document.getElementById('medicao');
  el.className = ''; el.textContent = 'medindo…';
  j('/api/avaliacao/medir', {peso, conf}).then(d => {
    if (d.vazio) { el.className = 'vazio'; el.textContent = d.mensagem; return; }
    const tom = Math.abs(d.erro_total) <= 0.01 ? 'ok' : 'ruim';
    const linhas = d.linhas.map(l =>
      `<tr><td>${l.frame}</td><td>${l.verdade}</td><td>${l.detectado}</td>
       <td class="${Math.abs(l.erro) <= 0.01 ? 'ok' : 'ruim'}">${(l.erro*100).toFixed(1)}%</td>
       <td>${l.faltou}</td><td>${l.sobrou}</td></tr>`).join('');
    el.innerHTML = `<div class="grid">
      <div class="c ${tom}"><b>${(d.erro_total*100).toFixed(1)}%</b>
        <span>erro total contra a régua</span>
        <i>alvo ±1%. Sinal negativo = contou menos ovos que o humano</i></div>
      <div class="c"><b>${d.faltou}</b><span>faltou</span>
        <i>ovo que o humano marcou e o detector não achou — tipicamente oclusão</i></div>
      <div class="c"><b>${d.sobrou}</b><span>sobrou</span>
        <i>detecção sem ovo humano correspondente</i></div>
    </div>
    <div class="tab-rolo" style="margin-top:16px"><table>
      <tr><th>frame</th><th>verdade</th><th>detectou</th>
      <th>erro</th><th>faltou</th><th>sobrou</th></tr>${linhas}</table></div>
    <p class="leg" style="margin-top:10px">Ponto novo adicionado à curva erro × lote —
      veja em <a href="/">Visão geral</a> ou <a href="/metricas">Métricas</a>. É a curva
      que responde "vale a pena rotular mais?".</p>`;
  });
}

function comparar() {
  const peso_a = document.getElementById('pesoA').value;
  const peso_b = document.getElementById('pesoB').value;
  const frame = parseInt(document.getElementById('frameComparar').value, 10);
  if (!frame && frame !== 0) { alert('informe o número do frame'); return; }
  const el = document.getElementById('comparacao');
  el.textContent = 'comparando…';
  j('/api/avaliacao/comparar', {peso_a, peso_b, frame}).then(d => {
    el.innerHTML = `<p class="leg"><b>A:</b> ${d.n_a} detecções &nbsp;&nbsp;
      <b>B:</b> ${d.n_b} detecções &nbsp;&nbsp; diferença: ${d.n_b - d.n_a}</p>
      <img alt="frame ${frame} com as detecções dos dois pesos sobrepostas"
        style="max-width:100%;border-radius:10px;border:1px solid var(--cor-borda)"
        src="data:image/jpeg;base64,${d.imagem_b64}">`;
  });
}

document.addEventListener('DOMContentLoaded', carregarPesos);
"""
    return _pagina("/avaliacao", "Avaliação", corpo, script).replace(
        "</style>", _ROTULAGEM_CSS + "</style>")


# ---------------------------------------------------------------------------
# Tela 5 — Metricas e diagnostico (PRD_ESTUDIO.md secao 5). "Numero sem explicacao e
# proibido" (Lei 3) — cada bloco carrega a frase que diz o que o numero significa.
# ---------------------------------------------------------------------------

def _saude_dataset():
    labels_dir = R.PASTA_DATASET / "labels"
    imgs_dir = R.PASTA_DATASET / "images"
    if not labels_dir.exists() or not any(labels_dir.glob("*.txt")):
        return None
    contagens, n_borda, frames_info = [], 0, []
    for lbl in sorted(labels_dir.glob("*.txt")):
        linhas = [l for l in lbl.read_text(encoding="utf-8").splitlines() if l.strip()]
        contagens.append(len(linhas))
        img_path = imgs_dir / f"{lbl.stem}.jpg"
        if img_path.exists():
            img = cv2.imread(str(img_path))
            if img is None:
                continue  # jpg corrompido/ilegivel -- nao pode derrubar a tela inteira
            h, w = img.shape[:2]
            m = C.MARGEM_ZONA_PX
            for linha in linhas:
                partes = linha.split()
                cx, cy = float(partes[1]) * w, float(partes[2]) * h
                if cx < m or cx > w - m or cy < m or cy > h - m:
                    n_borda += 1
        try:
            frame_num = int(lbl.stem.rsplit("_f", 1)[1])
        except (IndexError, ValueError):
            frame_num = None
        frames_info.append({"frame": frame_num, "n_ovos": len(linhas)})

    eventos_rotulo = [e for e in ler_eventos(2000) if e["evento"] == "frame_rotulado"]
    n_saldo_zero = sum(1 for e in eventos_rotulo if e.get("saldo_zero"))

    return {
        "n_frames": len(contagens), "n_instancias": sum(contagens),
        "media_por_frame": round(sum(contagens) / len(contagens), 1) if contagens else 0,
        "min_por_frame": min(contagens) if contagens else 0,
        "max_por_frame": max(contagens) if contagens else 0,
        "n_ovos_borda": n_borda,
        "pct_saldo_zero": (n_saldo_zero / len(eventos_rotulo)) if eventos_rotulo else None,
        "n_eventos_rotulo": len(eventos_rotulo),
        "frames": sorted(frames_info, key=lambda f: f["frame"] or 0),
    }


def _diagnostico_loss(progresso):
    if len(progresso) < 4:
        return None

    def serie(col):
        vals = []
        for r in progresso:
            try:
                vals.append(float(r.get(col, "")))
            except ValueError:
                pass
        return vals

    val, tre = serie("val/box_loss"), serie("train/box_loss")
    if len(val) < 4 or len(tre) < 4:
        return None
    janela = max(1, len(val) // 4)
    val_ini, val_fim = sum(val[:janela]) / janela, sum(val[-janela:]) / janela
    tre_ini, tre_fim = sum(tre[:janela]) / janela, sum(tre[-janela:]) / janela
    tre_caindo = tre_fim < tre_ini * 0.98
    val_caindo = val_fim < val_ini * 0.98
    val_subindo = val_fim > val_ini * 1.02
    if tre_caindo and val_subindo:
        return ("OVERFITTING: a loss de treino caiu mas a de validacao subiu -- o modelo"
                " esta decorando os frames de treino. Mais dado ou parar mais cedo.")
    if tre_caindo and val_caindo:
        return "AINDA APRENDENDO: treino e validacao caindo juntas."
    return "CONVERGIU (ou platô): as duas curvas pararam de se mexer."


def medir_confianca_maxima(peso, imagens):
    """Maior confianca do modelo entre as imagens de validacao — diagnostico de
    saturacao da cabeca de classificacao (secao 5 do PRD_ESTUDIO.md; caso real,
    REGISTRO.md 2026-08-01: lote 2 saiu com 0,045 por falta de passos de gradiente).

    Chamada UMA VEZ, no fim do treino, e o resultado vira campo de treinos.jsonl. Ate
    2026-08-22 ela rodava dentro de pagina_metricas(), ou seja, carregava o YOLO do
    disco e fazia inferencia a CADA visita da tela, com o navegador esperando: 4,4 s a
    frio. O eventos.jsonl tem cinco "WinError 10053" (conexao abortada pelo cliente) em
    GET /metricas no mesmo segundo, 2026-08-20 23:34:57 — o navegador desistiu cinco
    vezes, e cinco YOLO() simultaneos disputaram a mesma GPU reescrevendo a global
    contador._MODELO.

    A confianca maxima e propriedade do TREINO, nao da visita. Medir de novo a cada
    abertura de tela era refazer uma conta cujo resultado nao muda."""
    if not peso or not imagens:
        return None
    maior = 0.0
    for caminho in imagens:
        img = cv2.imread(caminho)
        if img is None:
            continue
        h, w = img.shape[:2]
        maior = max(maior, C.confianca_maxima(img, roi=(0, 0, w, h)))
    return round(maior, 4)


def pagina_metricas():
    import html as _h
    saude = _saude_dataset()
    treinos = ler_treinos()
    ultimo = treinos[-1] if treinos else None
    progresso = _ler_progresso_treino(ultimo["id"]) if ultimo else []
    diagnostico = _diagnostico_loss(progresso)

    if saude is None:
        bloco_saude = ('<div class="vazio">Nenhum frame rotulado ainda. Comece em '
                        '<a href="/rotulagem">Rotulagem</a>.</div>')
    else:
        extremos_nota = ""
        if saude["n_frames"] and not (60 <= saude["media_por_frame"] <= 130):
            extremos_nota = " — fora da faixa 60–130 do regime denso, vale olhar o frame"
        pct = saude["pct_saldo_zero"]
        pct_txt = f"{pct:.0%}" if pct is not None else "—"
        bloco_saude = f"""<div class="grid">
{_cartao(saude['n_frames'], 'frames rotulados')}
{_cartao(saude['n_instancias'], 'instâncias de ovo')}
{_cartao(f"{saude['media_por_frame']:.1f}", 'ovos por frame (média)',
          f"mínimo {saude['min_por_frame']}, máximo {saude['max_por_frame']}{extremos_nota}")}
{_cartao(saude['n_ovos_borda'], 'ovos de borda',
          'centro perto do limite do quadro — o lote 1 tinha zero deles, e por isso o '
          'modelo alucinava na margem')}
{_cartao(pct_txt, 'frames salvos sem nenhuma correção',
          'medida de pseudo-rótulo: no lote 1 foram 35 de 40, e o treino aprendeu a '
          'imitar a baseline em vez de corrigi-la',
          'ruim' if (pct or 0) > 0.5 else 'neutro')}
</div>"""

    if ultimo:
        mapa50 = ultimo.get("mAP50")
        aviso_map = ('<div class="av"><b>mAP mede caixa, não contagem.</b> É métrica de '
                     'treino, não do projeto: o lote 1 teve mAP50 de 0,983 e mesmo assim '
                     'empatou com a baseline em −2,4% de erro de contagem. O número que '
                     'decide é o erro contra a régua, na tela '
                     '<a href="/avaliacao">Avaliação</a>.</div>')

        # Lido do disco, nunca recalculado: esta pagina nao carrega modelo (ver
        # medir_confianca_maxima). Render virou leitura pura — 4,4 s -> ~0,4 s.
        conf_max = ultimo.get("confianca_maxima")
        if conf_max is None:
            cartao_conf_max = _cartao('—', 'confiança máxima na validação',
                                      'medida no fim do treino; treinos anteriores a '
                                      '2026-08-22 não têm o campo — treine de novo para '
                                      'preenchê-lo')
        else:
            satura = conf_max < 0.3
            cartao_conf_max = _cartao(
                f"{conf_max:.3f}", "confiança máxima na validação",
                "abaixo de 0,3: a cabeça de classificação saturou — ele acha os ovos mas "
                "não sabe afirmar que são ovos. Faltou passo de gradiente "
                "(REGISTRO.md, lote 2: 0,045)"
                if satura else "acima de 0,3: sem sinal de saturação",
                "ruim" if satura else "ok")

        bloco_map = f"""<div class="grid">
{_cartao(mapa50 or '—', 'mAP50 (validação)')}
{_cartao(ultimo.get('mAP50_95') or '—', 'mAP50-95 (validação)')}
{_cartao(ultimo.get('precisao') or '—', 'precisão (validação)',
          'das caixas que ele desenhou, quantas eram ovo mesmo')}
{_cartao(ultimo.get('revocacao') or '—', 'revocação (validação)',
          'dos ovos que existiam, quantos ele achou')}
{cartao_conf_max}
</div>{aviso_map}"""

        diag_html = (f'<div class="{"aviso-saldo" if "OVERFITTING" in diagnostico else "ok-msg"}">'
                      f'{_h.escape(diagnostico)}</div>') if diagnostico else \
            '<div class="vazio">Poucas épocas registradas ainda para diagnosticar tendência.</div>'

        def serie(col):
            pts = []
            for r in progresso:
                try:
                    pts.append((float(r["epoch"]), float(r[col])))
                except (KeyError, ValueError):
                    pass
            return pts

        graficos = "".join(
            P.svg(serie(col), titulo, cor, unidade_x="época", zerar_y=False)
            for col, titulo, cor in [
                ("train/box_loss", "Loss de caixa — treino", "#22c55e"),
                ("val/box_loss", "Loss de caixa — validação", "#f87171"),
                ("train/cls_loss", "Loss de classe — treino", "#22c55e"),
                ("val/cls_loss", "Loss de classe — validação", "#f87171"),
            ])

        bloco_treino = f"""<h2>Último treino ({_h.escape(ultimo['id'])})</h2>
{bloco_map}
<h2>Diagnóstico: está decorando ou aprendendo?</h2>
<p class="leg">Regra de leitura: validação subindo enquanto o treino cai →
<b>overfitting</b>, o modelo está decorando os frames de treino (mais dado, ou parar
antes). As duas caindo juntas → ainda aprendendo. As duas planas → convergiu.</p>
{diag_html}
<h2>Curvas de loss (treino &times; validação)</h2>
<div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(300px,1fr))">{graficos}</div>"""
    else:
        bloco_treino = ('<div class="vazio">Nenhum treino ainda. Rotule alguns frames e '
                        'treine em <a href="/treino">Treino</a>.</div>')

    corpo = f"""<h1>Métricas e diagnóstico</h1>
<p class="sub">Número sem explicação é proibido neste projeto (Lei 3 do
<code>CLAUDE.md</code>): cada bloco carrega a frase que diz o que ele significa e de
onde ele veio.</p>

<h2>Saúde do dataset</h2>
{bloco_saude}

{bloco_treino}

{_bloco_curva(ler_curva())}

<h2>Curva erro &times; confiança na validação</h2>
<p class="leg">Platô largo = o modelo separa ovo de fundo com folga. Sem platô = o
limiar está fazendo o trabalho que a qualidade do modelo deveria fazer — foi o caso do
lote 1, onde 0,05 de confiança movia o erro em 3 pontos percentuais
(<code>REGISTRO.md</code>, 2026-08-01).</p>
<div class="barra">
  <select id="pesoMetricas"></select>
  <button class="secundario" onclick="calibrarAqui()">Calibrar na validação</button>
</div>
<div id="calibracaoMetricas" class="vazio" style="margin-top:16px">Ainda não calibrado.</div>
"""
    script = r"""
function j(url, corpo) {
  return fetch(url, {method: corpo ? 'POST' : 'GET',
    headers: corpo ? {'Content-Type': 'application/json'} : {},
    body: corpo ? JSON.stringify(corpo) : undefined}).then(r => r.json());
}
function carregarPesosMetricas() {
  j('/api/avaliacao/pesos').then(d => {
    document.getElementById('pesoMetricas').innerHTML = d.pesos.length
      ? d.pesos.map(p => `<option value="${p.peso}">${p.treino_id}</option>`).join('')
      : '<option value="baseline">baseline (sem peso treinado)</option>';
  });
}
function calibrarAqui() {
  const peso = document.getElementById('pesoMetricas').value;
  const el = document.getElementById('calibracaoMetricas');
  el.className = ''; el.textContent = 'calibrando…';
  j('/api/avaliacao/calibrar', {peso}).then(d => {
    if (d.erro) { el.className = 'vazio'; el.textContent = d.erro; return; }
    el.innerHTML = d.plato
      ? `<div class="ok-msg"><b>Platô de ${d.plato.conf_min.toFixed(2)} a ${d.plato.conf_max.toFixed(2)}</b>
         (largura ${d.plato.largura.toFixed(2)}), erro de ${(d.plato.erro_no_plato*100).toFixed(1)}%
         na validação.</div>`
      : `<div class="aviso-saldo"><b>Sem platô.</b> A curva é íngreme o tempo todo: o
         limiar está fazendo o trabalho que a qualidade do modelo deveria fazer.</div>`;
  });
}
document.addEventListener('DOMContentLoaded', carregarPesosMetricas);
"""
    return _pagina("/metricas", "Métricas", corpo, script).replace(
        "</style>", _ROTULAGEM_CSS + "</style>")


def _rota_pagina_metricas(h, rota):
    h._responder(pagina_metricas())


# ---------------------------------------------------------------------------
# Servidor HTTP — stdlib pura, roteamento manual. Cada rota fica num bloco pequeno;
# qualquer excecao vira evento de erro com traceback em vez de estourar em silencio.
# ---------------------------------------------------------------------------

class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass  # silencioso: eventos.jsonl e o log que importa, nao o stderr do terminal

    def _corpo_json(self):
        n = int(self.headers.get("Content-Length", 0))
        if not n:
            return {}
        return json.loads(self.rfile.read(n) or b"{}")

    def _responder(self, corpo, status=200, tipo="text/html; charset=utf-8"):
        dados = corpo if isinstance(corpo, (bytes, bytearray)) else corpo.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", tipo)
        self.send_header("Content-Length", str(len(dados)))
        self.end_headers()
        self.wfile.write(dados)

    def _json(self, obj, status=200):
        self._responder(json.dumps(obj, ensure_ascii=False), status, "application/json")

    def _despachar(self, metodo):
        rota = urlparse(self.path).path
        try:
            tabela = ROTAS_GET if metodo == "GET" else ROTAS_POST
            for padrao, funcao in tabela:
                if padrao == rota:
                    funcao(self, rota)
                    return
            if metodo == "GET" and rota.startswith("/estudio/"):
                _rota_estatica_estudio(self, rota)
                return
            self._responder("nao encontrado", 404)
        except Exception as e:
            registrar_erro(f"{metodo} {rota}", e)
            self._json({"erro": str(e)}, 500)

    def do_GET(self):
        self._despachar("GET")

    def do_POST(self):
        self._despachar("POST")


def _rota_visao_geral(h, rota):
    h._responder(pagina_visao_geral())


def _rota_api_estado(h, rota):
    h._json(estado())


def _rota_api_eventos(h, rota):
    qs = parse_qs(urlparse(h.path).query)
    limite = int(qs.get("limite", ["50"])[0])
    h._json(ler_eventos(limite))


ROTAS_GET = [
    ("/", _rota_visao_geral),
    ("/api/estado", _rota_api_estado),
    ("/api/eventos", _rota_api_eventos),
]
ROTAS_POST = []


# ---------------------------------------------------------------------------
# FASE 1 — Rotulagem no navegador (PRD_ESTUDIO.md secao 4.2).
#
# A sessao de rotulagem ativa e um unico rotular.Tela guardado em memoria
# (_SESSAO) — mesma classe que o rotular.py de terminal usa, com a MESMA guarda de
# zona e o MESMO metodo de clique/desfazer. O navegador nao reimplementa nada disso:
# manda coordenada, recebe a imagem ja desenhada por Tela.render(). Isso garante que
# a UI e o terminal nunca podem divergir no que aceitam ou como desenham — sao a
# mesma chamada de funcao.
#
# Uso local, um usuario (PRD secao 2.1): uma sessao global e suficiente, protegida por
# lock porque o navegador pode disparar clique + salvar quase juntos.
# ---------------------------------------------------------------------------

_SESSAO = {}
_LOCK = threading.Lock()


def _codificar_jpeg(img):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("falha ao codificar frame em JPEG")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _rota_pagina_rotulagem(h, rota):
    h._responder(pagina_rotulagem())


def _rota_api_fila(h, rota):
    if not T.LISTA.exists():
        h._json({"pendentes": [], "total_lote": 0})
        return
    # Defesa extra da invariante 2.3.1 (frame de regua nunca aparece na fila de
    # treino): T.pendentes() ja filtra pelo lote.txt, que ja excluiu regua na hora de
    # escolher_frames(); refiltrar aqui cobre o caso raro de uma regua nova ter sido
    # criada DEPOIS que o frame ja estava no lote.
    pend = [(v, f) for v, f in T.pendentes() if not R.ja_e_regua(v, f)]
    total = len([l for l in T.LISTA.read_text(encoding="utf-8").splitlines() if l.strip()])
    h._json({"pendentes": [{"video": v, "frame": f} for v, f in pend], "total_lote": total})


def _rota_api_gerar_frames(h, rota):
    corpo = h._corpo_json()
    n = int(corpo.get("n", 5))
    if n not in (5, 10, 20):
        h._json({"erro": "n tem que ser 5, 10 ou 20"}, 400)
        return
    atual = 0
    if T.LISTA.exists():
        atual = len([l for l in T.LISTA.read_text(encoding="utf-8").splitlines() if l.strip()])
    frames = T.preparar(VIDEO_PADRAO, atual + n, fim_janela=FRAME_RESERVA_TESTE)
    registrar_evento("lote_crescido", pedido=n, total_lote_antes=atual, total_lote=len(frames))
    h._json({"total_lote": len(frames)})


def _rota_api_rotulagem_abrir(h, rota):
    corpo = h._corpo_json()
    video = corpo.get("video") or VIDEO_PADRAO
    frame = int(corpo["frame"])
    modo = corpo.get("modo", "dataset")
    if modo not in ("dataset", "regua"):
        h._json({"erro": "modo tem que ser dataset ou regua"}, 400)
        return
    conf = float(corpo.get("conf") or T.CONF_PRE_ANOTACAO)
    contador_nome = (corpo.get("contador") or "anon").strip() or "anon"

    if modo == "dataset" and R.ja_e_regua(video, frame):
        h._json({"erro": f"frame {frame} ja e regua: nao pode virar treino "
                           "(conjuntos disjuntos, PRD_ESTUDIO.md secao 2.3)"}, 400)
        return
    if modo == "regua":
        destino = R.caminho_regua(video, frame, contador_nome)
        if destino.exists():
            h._json({"erro": f"{destino} ja existe -- use outro nome de contador"}, 400)
            return

    quadro = R.ler_frame(video, frame)
    recorte = C.recortar(quadro, C.ROI)
    x0, y0 = C.ROI[0], C.ROI[1]

    pre_abs = []
    pesos_usado = None
    # A pre-anotacao e OPCIONAL e nasce DESLIGADA. Ate 2026-08-17 ela era obrigatoria: a
    # tela nao tinha como desliga-la, entao a regra "os 30 primeiros no frio"
    # (PLANO_SEMANA.md, terca) era inexecutavel pelo Estudio — o usuario nao tinha como
    # obedecer. Sem peso treinado a pre-anotacao e a saida da baseline, que erra -2,6% e
    # perde 5,8% dos ovos por oclusao; aceita-la ensina ao detector exatamente o erro que
    # ele existe para corrigir. Foi assim que o lote 1 virou pseudo-rotulo em 01/08.
    if modo == "dataset" and bool(corpo.get("pre")):
        # Mesma escolha de pre-anotacao do treino.rotular_lote(): detector treinado se
        # existir peso, senao a baseline classica. So orquestra — quem detecta e
        # contador.detectar(), sempre.
        pesos = T.PESOS_PADRAO
        with _INFERENCIA:
            if pesos.exists():
                # A conf da PRE-ANOTACAO nao e a conf calibrada: sao criterios
                # diferentes. Aqui o custo e humano — 0,45 foi escolhido medindo caixa
                # falsa por frame (treino.py, CONF_PRE_ANOTACAO), porque apagar lixo
                # custa mais que clicar no que faltou. A calibrada minimiza erro de
                # CONTAGEM. Por isso ela vem no corpo do pedido e nao de _carregar_peso().
                C.usar_modelo(str(pesos), conf)
                pesos_usado = str(pesos)
            pre_abs = [(a.cx, a.cy) for a in C.detectar(quadro)]

    pontos_iniciais = [(px - x0, py - y0) for px, py in pre_abs]
    tela = R.Tela(recorte, pontos_iniciais, escala=1.0, so_na_zona=(modo == "regua"))

    with _LOCK:
        _SESSAO.clear()
        _SESSAO.update(tela=tela, video=video, frame=frame, modo=modo,
                        contador=contador_nome, n_pre=len(pontos_iniciais))

    registrar_evento("frame_aberto", video=video, frame=frame, modo=modo,
                      n_pre=len(pontos_iniciais), pesos=pesos_usado, conf=conf)
    h._json({"imagem_b64": _codificar_jpeg(tela.render(legenda=False)), "n_pontos": len(tela.pontos),
             "n_pre": len(pontos_iniciais), "largura": recorte.shape[1],
             "altura": recorte.shape[0], "pontos": [list(p) for p in tela.pontos]})


def _rota_api_rotulagem_clique(h, rota):
    corpo = h._corpo_json()
    with _LOCK:
        tela = _SESSAO.get("tela")
        if tela is None:
            h._json({"erro": "nenhuma sessao de rotulagem aberta"}, 400)
            return
        evt = cv2.EVENT_LBUTTONDOWN if corpo.get("tipo") == "esq" else cv2.EVENT_RBUTTONDOWN
        tela.clique(evt, float(corpo["x"]), float(corpo["y"]))
        h._json({"imagem_b64": _codificar_jpeg(tela.render(legenda=False)), "n_pontos": len(tela.pontos),
                 "pontos": [list(p) for p in tela.pontos]})


def _rota_api_rotulagem_desfazer(h, rota):
    with _LOCK:
        tela = _SESSAO.get("tela")
        if tela is None:
            h._json({"erro": "nenhuma sessao de rotulagem aberta"}, 400)
            return
        tela.desfazer()
        h._json({"imagem_b64": _codificar_jpeg(tela.render(legenda=False)), "n_pontos": len(tela.pontos),
                 "pontos": [list(p) for p in tela.pontos]})


def _rota_api_rotulagem_salvar(h, rota):
    with _LOCK:
        s = dict(_SESSAO)
    tela = s.get("tela")
    if tela is None:
        h._json({"erro": "nenhuma sessao de rotulagem aberta"}, 400)
        return
    video, frame, modo = s["video"], s["frame"], s["modo"]

    if modo == "dataset":
        base = R._nome_base(video, frame)
        R.salvar_dataset(base, tela.pontos, tela.recorte)
        saldo = len(tela.pontos) - s["n_pre"]
        # Invariante 2.3.4: frame salvo com saldo 0 e o modo de falha que transformou
        # o lote 1 em pseudo-rotulo sem ninguem perceber (REGISTRO.md, 2026-08-01). O
        # saldo vai gravado no log SEMPRE, corrigido ou nao — o aviso e so visivel.
        registrar_evento("frame_rotulado", video=video, frame=frame, n_ovos=len(tela.pontos),
                          n_pre=s["n_pre"], saldo=saldo, saldo_zero=(saldo == 0))
        resposta = {"ok": True, "saldo": saldo,
                    "aviso": "voce nao corrigiu nada -- curou mesmo?" if saldo == 0 else None}
    else:
        contador_nome = s["contador"]
        destino = R.caminho_regua(video, frame, contador_nome)
        pontos_abs = [(x + C.ROI[0], y + C.ROI[1]) for x, y in tela.pontos]
        R.salvar_regua(destino, pontos_abs, video, frame, contador_nome)
        na_reserva = frame >= FRAME_RESERVA_TESTE
        registrar_evento("regua_criada", video=video, frame=frame, contador=contador_nome,
                          n_ovos=len(tela.pontos), na_reserva_teste=na_reserva)
        resposta = {"ok": True, "n_ovos": len(tela.pontos), "na_reserva_teste": na_reserva}

    with _LOCK:
        _SESSAO.clear()
    h._json(resposta)


ROTAS_GET += [("/rotulagem", _rota_pagina_rotulagem), ("/api/rotulagem/fila", _rota_api_fila)]
ROTAS_POST += [
    ("/api/rotulagem/gerar_frames", _rota_api_gerar_frames),
    ("/api/rotulagem/abrir", _rota_api_rotulagem_abrir),
    ("/api/rotulagem/clique", _rota_api_rotulagem_clique),
    ("/api/rotulagem/desfazer", _rota_api_rotulagem_desfazer),
    ("/api/rotulagem/salvar", _rota_api_rotulagem_salvar),
]


# ---------------------------------------------------------------------------
# FASE 2 — Treino com um botao (PRD_ESTUDIO.md secao 4.3).
#
# O treino roda numa thread porque a chamada e sincrona e bloqueante (YOLO().train());
# "ao vivo" aqui significa poll no runs/ovo/results.csv que o ultralytics vai
# escrevendo epoca a epoca — mesmo precedente simples do painel.py (nao ha
# progresso "empurrado", so estado lido de novo a cada poll do navegador).
# ---------------------------------------------------------------------------

_TREINO_LOCK = threading.Lock()
_TREINO_ESTADO = {"status": "ocioso"}


def _ler_progresso_treino(treino_id=None):
    """As epocas do results.csv que o YOLO grava. Sem `treino_id`, le o results.csv VIVO
    (o do treino que esta rodando agora, ou o do ultimo que rodou). Com `treino_id`, le a
    copia congelada em estudio/treinos/<id>/ — porque o Ultralytics reusa a mesma pasta
    (exist_ok=True) e todo treino sobrescreve o results.csv do anterior, entao sem a
    copia a tela de Metricas mostraria a curva do ULTIMO treino para qualquer treino
    selecionado, sem avisar."""
    caminho = T.PESOS_PADRAO.parents[1] / "results.csv"
    if treino_id:
        congelado = PASTA_TREINOS_SNAPSHOT / treino_id / "results.csv"
        if congelado.exists():
            caminho = congelado
    if not caminho.exists():
        return []
    import csv as _csv
    with open(caminho, encoding="utf-8", newline="") as f:
        linhas = list(_csv.DictReader(f))
    return [{k.strip(): v.strip() for k, v in l.items()} for l in linhas]


def _preview_treino(quantos=None, semente=None, modelo=None):
    """So le o que treino.split()/epocas_efetivas() ja calculam — nenhuma conta nova.

    Chama T.split() mesmo sendo uma rota GET (achado da revisao final): e proposital
    e seguro porque split() e deterministico (SEMENTE fixa, testado em treino.py) —
    reescrever train.txt/val.txt com o mesmo conteudo nao muda nada que o usuario
    possa perceber, e e o unico jeito de mostrar n_treino/epocas atualizados sem
    duplicar a logica de split em outro lugar.

    `quantos`/`semente`/`modelo` sao os tres botoes dos experimentos de 2026-08-23
    (curva de aprendizado, piso de ruido, modelo maior). Todos default None = o
    comportamento de sempre."""
    labels = R.PASTA_DATASET / "labels"
    if not labels.exists() or not any(labels.glob("*.txt")):
        return None
    T.split(semente=semente if semente is not None else T.SEMENTE, quantos=quantos)
    n_treino = len([l for l in (T.PASTA / "train.txt").read_text(encoding="utf-8")
                     .splitlines() if l.strip()])
    n_val = len([l for l in (T.PASTA / "val.txt").read_text(encoding="utf-8")
                  .splitlines() if l.strip()])
    epocas_pedidas = 80
    epocas_ef = T.epocas_efetivas(epocas_pedidas, n_treino)
    # Instancias do LOTE que vai treinar, nao de tudo que ha no disco. Quando `quantos`
    # corta o lote (curva de aprendizado), contar a pasta inteira gravaria "8 frames,
    # 3.166 instancias" no registro — um numero que se contradiz sozinho e manda a
    # proxima sessao para o lugar errado (Lei 3).
    n_instancias = sum(
        _n_instancias_de(labels / (Path(c).stem + ".txt"))
        for lista in ("train.txt", "val.txt")
        for c in (T.PASTA / lista).read_text(encoding="utf-8").splitlines() if c.strip())
    return {"n_treino": n_treino, "n_val": n_val, "n_instancias": n_instancias,
            "epocas_pedidas": epocas_pedidas, "epocas_efetivas": epocas_ef,
            "passos_gradiente": T.passos_gradiente(epocas_ef, n_treino), "imgsz": 960,
            "batch": T.BATCH,
            "semente": semente if semente is not None else T.SEMENTE,
            "lote_pedido": quantos, "modelo": modelo or T.MODELO_PADRAO}


def _thread_treinar(treino_id, preview):
    global _TREINO_ESTADO
    try:
        resultado = T.treinar(epocas=preview["epocas_pedidas"], imgsz=preview["imgsz"],
                               modelo=preview["modelo"])
        metricas = _ler_progresso_treino()
        ultima = metricas[-1] if metricas else {}

        # Cada treino fica com o PROPRIO peso. O Ultralytics grava sempre em
        # runs/detect/runs/ovo/ (project="runs", name="ovo", exist_ok=True), entao todo
        # treino sobrescrevia o anterior: o seletor "peso" da Avaliacao e da Contagem
        # listava N treinos que apontavam todos para o MESMO arquivo, e escolher um
        # treino antigo era impossivel sem a tela avisar. Copiar 5 MB e mais barato que
        # reconfigurar project/name em seis pontos de uso e quebrar a CLI.
        pasta_snap = PASTA_TREINOS_SNAPSHOT / treino_id
        pasta_snap.mkdir(parents=True, exist_ok=True)
        shutil.copy(T.PESOS_PADRAO, pasta_snap / "best.pt")
        csv_treino = T.PESOS_PADRAO.parents[1] / "results.csv"
        if csv_treino.exists():
            shutil.copy(csv_treino, pasta_snap / "results.csv")
        peso = str(pasta_snap / "best.pt")

        (pasta_snap / "imagens.txt").write_text(
            "# train\n" + (T.PASTA / "train.txt").read_text(encoding="utf-8") +
            "\n# val\n" + (T.PASTA / "val.txt").read_text(encoding="utf-8"), encoding="utf-8")
        imagens_val = [l for l in (T.PASTA / "val.txt").read_text(encoding="utf-8")
                       .splitlines() if l.strip()]

        dados = {
            "id": treino_id, "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            # n_frames = o LOTE QUE TREINOU (treino + validacao), nunca os rotulos que
            # estao no disco agora. E o eixo X da curva erro x lote, e a curva responde
            # "quantos frames produziram este erro?". Com o lote cortado pela curva de
            # aprendizado (quantos=8), ler o disco poria um treino de 8 frames na
            # abscissa 32 — armadilha 4 do ROADMAP.md numa roupa nova. Sem corte os dois
            # valores sao identicos, entao nada muda para o treino normal.
            "n_frames": resultado["n_treino"] + preview["n_val"],
            "n_instancias": preview["n_instancias"],
            "n_treino": resultado["n_treino"], "n_val": preview["n_val"],
            "semente": preview["semente"], "lote_pedido": preview["lote_pedido"],
            "modelo": resultado["modelo"],
            "epocas_pedidas": resultado["epocas_pedidas"],
            "epocas_efetivas": resultado["epocas_efetivas"],
            "passos_gradiente": resultado["passos_gradiente"], "imgsz": resultado["imgsz"],
            "batch": resultado["batch"], "peso": peso,
            "mAP50": ultima.get("metrics/mAP50(B)"), "mAP50_95": ultima.get("metrics/mAP50-95(B)"),
            "precisao": ultima.get("metrics/precision(B)"), "revocacao": ultima.get("metrics/recall(B)"),
            "conf_calibrada": None, "erro_regua": None,
        }
        with _INFERENCIA:
            # Medida aqui, uma vez, e nao a cada abertura da tela de Metricas.
            C.usar_modelo(peso, T.CONF_PRE_ANOTACAO)
            dados["confianca_maxima"] = medir_confianca_maxima(peso, imagens_val)
        registrar_treino(dados)

        registrar_evento("treino_concluido", treino_id=treino_id, peso=peso,
                          mAP50=dados["mAP50"],
                          confianca_maxima=dados["confianca_maxima"])

        sandbox_rel = None
        try:
          with _INFERENCIA:
            # CONF_PRE_ANOTACAO e nao a calibrada: o peso acabou de nascer e ainda nao
            # foi calibrado (isso e o passo seguinte, na Avaliacao). O sandbox e uma
            # inspecao QUALITATIVA — serve para ver se o detector achou os ovos, nao
            # para tirar numero de contagem dali. O numero sai da Avaliacao.
            C.usar_modelo(peso, T.CONF_PRE_ANOTACAO)
            saida = PASTA_ESTUDIO / "treinos" / treino_id / "sandbox.html"
            P.gerar(VIDEO_PADRAO, limite=150, saida=str(saida))
            sandbox_rel = saida.as_posix()
        except BaseException as e:
            # BaseException, nao Exception: painel.gerar() (e o que ele chama por
            # baixo) usa sys.exit() para erro de operador, que e SystemExit — nao um
            # Exception normal. Sem isso o sandbox falhando mata a thread em silencio
            # e a UI fica presa em "rodando" para sempre (achado da revisao final).
            registrar_erro("sandbox_pos_treino", e)

        with _TREINO_LOCK:
            _TREINO_ESTADO = {"status": "concluido", "id": treino_id, "dados": dados,
                               "sandbox": sandbox_rel}
    except BaseException as e:
        # idem: treino.split()/treinar() tambem usam sys.exit() (SystemExit) para
        # erro de operador -- "except Exception" deixava isso passar direto e matar
        # a thread sem registrar nada, travando a tela de Treino em "rodando".
        registrar_erro("treino", e)
        with _TREINO_LOCK:
            _TREINO_ESTADO = {"status": "erro", "id": treino_id, "mensagem": str(e)}


def _rota_api_treino_preview(h, rota):
    # Abrir a tela de Treino no meio de um treino NAO pode reescrever train.txt/val.txt:
    # _preview_treino() chama T.split(), e com os experimentos de lote o split deixou de
    # ser sempre o mesmo. Devolver o preview congelado do treino em curso mostra o que
    # esta realmente treinando, em vez de recalcular outro.
    with _TREINO_LOCK:
        if _TREINO_ESTADO.get("status") == "rodando" and _TREINO_ESTADO.get("preview"):
            h._json(_TREINO_ESTADO["preview"])
            return
    preview = _preview_treino()
    if preview is None:
        h._json({"erro": "sem nenhum frame rotulado ainda -- va em Rotulagem primeiro"}, 400)
        return
    h._json(preview)


def _rota_api_treino_iniciar(h, rota):
    corpo = h._corpo_json()
    with _TREINO_LOCK:
        if _TREINO_ESTADO.get("status") == "rodando":
            h._json({"erro": "ja ha um treino em andamento"}, 400)
            return
        # Os tres botoes dos experimentos de 2026-08-23. Ausentes = treino normal.
        preview = _preview_treino(quantos=corpo.get("lote"), semente=corpo.get("semente"),
                                   modelo=corpo.get("modelo"))
        if preview is None:
            h._json({"erro": "sem nenhum frame rotulado ainda -- va em Rotulagem primeiro"}, 400)
            return
        treino_id = datetime.now(timezone.utc).strftime("t%Y%m%dT%H%M%S")
        _TREINO_ESTADO.clear()
        _TREINO_ESTADO.update(status="rodando", id=treino_id, preview=preview)
        registrar_evento("treino_iniciado", treino_id=treino_id, **preview)
        fio = threading.Thread(target=_thread_treinar, args=(treino_id, preview), daemon=True)
        fio.start()
    h._json({"id": treino_id, "preview": preview})


def _rota_api_treino_estado(h, rota):
    with _TREINO_LOCK:
        resposta = dict(_TREINO_ESTADO)
    resposta["progresso"] = _ler_progresso_treino()
    h._json(resposta)


def _rota_pagina_treino(h, rota):
    h._responder(pagina_treino())


_TIPOS_MIME_ESTATICO = {".html": "text/html; charset=utf-8", ".mp4": "video/mp4",
                         ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
                         ".csv": "text/csv; charset=utf-8"}


def _rota_estatica_estudio(h, rota):
    """Serve o sandbox (painel.gerar()) e seus arquivos-irmaos de dentro de estudio/.
    So estudio/, nunca o resto do disco — guarda de travessia de caminho."""
    rel = rota[len("/estudio/"):]
    raiz = PASTA_ESTUDIO.resolve()
    caminho = (raiz / rel).resolve()
    if raiz != caminho and raiz not in caminho.parents:
        h._responder("proibido", 403)
        return
    if not caminho.is_file():
        h._responder("nao encontrado", 404)
        return
    tipo = _TIPOS_MIME_ESTATICO.get(caminho.suffix.lower(), "application/octet-stream")
    h._responder(caminho.read_bytes(), 200, tipo)


ROTAS_GET += [("/treino", _rota_pagina_treino), ("/api/treino/preview", _rota_api_treino_preview),
              ("/api/treino/estado", _rota_api_treino_estado)]
ROTAS_POST += [("/api/treino/iniciar", _rota_api_treino_iniciar)]


# ---------------------------------------------------------------------------
# FASE 3 — Avaliacao, calibracao e diagnostico (PRD_ESTUDIO.md secao 4.4).
#
# Dois passos, nesta ordem, e a ordem e a garantia contra fraude estatistica
# (REGISTRO.md, 2026-08-01): (1) calibrar so em dataset/val.txt — rotulo humano nunca
# visto no treino, mas que NAO e regua; (2) medir contra a regua com a conf ja fixada.
# A tela nunca oferece varrer confianca contra a regua — nao existe campo pra isso.
# ---------------------------------------------------------------------------

def _detectar_plato(resultados, tolerancia_pp=0.5, min_pontos=3):
    """Maior trecho consecutivo onde o erro varia menos que tolerancia_pp entre
    vizinhos. None se nao houver trecho de pelo menos min_pontos assim — e o proprio
    lote 1 (REGISTRO.md, 2026-08-01): curva intera, sem platô, o limiar fazendo o
    trabalho que a qualidade do modelo deveria fazer."""
    if len(resultados) < min_pontos:
        return None
    erros_pp = [r["erro"] * 100 for r in resultados]
    melhor = None
    i, n = 0, len(resultados)
    while i < n - 1:
        j = i
        while j + 1 < n and abs(erros_pp[j + 1] - erros_pp[j]) <= tolerancia_pp:
            j += 1
        if j - i + 1 >= min_pontos:
            largura = resultados[j]["conf"] - resultados[i]["conf"]
            if melhor is None or largura > melhor[2]:
                melhor = (i, j, largura)
        i = j + 1 if j > i else i + 1
    if melhor is None:
        return None
    i, j, largura = melhor
    # CENTRO do plato, nao a borda. Mudanca de 2026-08-23, e ela tem numero:
    #
    # Ate hoje se recomendava `resultados[i]["conf"]` — a borda ESQUERDA, o limiar mais
    # permissivo do trecho estavel. Borda de plato e, por definicao, o ponto onde o
    # comportamento comeca a mudar; escolher a borda e ficar a um passo do precipicio.
    #
    # MEDIDO em tres pesos treinados com os MESMOS 32 frames, variando so a divisao
    # treino/validacao, contra as mesmas 8 reguas:
    #
    #   regra "borda"  -> erros -0,68% / -0,41% / +1,09%   amplitude 1,77 pp
    #   regra "centro" -> erros -0,68% / -0,55% / -0,27%   amplitude 0,41 pp
    #
    # Com a borda, um dos tres REPROVA no alvo de +-1%. Com o centro, os tres passam e a
    # dispersao cai 4x. O caso que decide e o terceiro peso: ele tem cauda de falso
    # positivo em confianca baixa (+24,35% a conf 0,20) e a borda o entregava em 0,56,
    # em cima da cauda; no centro (0,69) ele mede -0,27%.
    #
    # A regra foi escolhida A PRIORI, por robustez, e olha SO o plato que sai da
    # validacao — a regua apenas julgou depois. Ainda assim: n=3 pesos e duas regras
    # julgadas contra as mesmas 8 reguas e evidencia sugestiva, nao conclusiva.
    meio = (resultados[i]["conf"] + resultados[j]["conf"]) / 2
    k = min(range(i, j + 1), key=lambda x: abs(resultados[x]["conf"] - meio))
    return {"conf_min": resultados[i]["conf"], "conf_max": resultados[j]["conf"],
            "largura": round(largura, 2), "recomendado": resultados[k]["conf"],
            "erro_no_plato": resultados[k]["erro"]}


class _SemCalibracao(Exception):
    """Peso treinado que nunca passou pela calibracao na validacao. Nao ha limiar
    defensavel para ele, e chutar um foi o bug de 2026-08-22 (+13,1%)."""


def conf_do_peso(peso):
    """O limiar calibrado deste peso, lido de treinos.jsonl. None se nao houver.

    Fonte unica da verdade sobre confianca. O campo `conf_calibrada` ja e gravado por
    atualizar_treino() no fim da Avaliacao — esta funcao so o le de volta, em vez de
    cada chamador lembrar (ou esquecer) de setar C.CONF_MINIMA por conta propria.

    Percorre ao contrario porque varios treinos podem apontar para o mesmo arquivo de
    peso quando ele foi gravado antes da copia por treino (ver _thread_treinar): o
    ultimo e o que corresponde ao .pt que esta no disco agora."""
    for t in reversed(ler_treinos()):
        if t.get("peso") == peso and t.get("conf_calibrada") is not None:
            return float(t["conf_calibrada"])
    return None


def _val_do_peso(peso):
    """A lista de validacao COM QUE ESTE PESO FOI TREINADO, do snapshot em
    estudio/treinos/<id>/imagens.txt. None se nao houver snapshot (peso do v1).

    Por que nao usar dataset/val.txt: treino.split() embaralha TODAS as imagens com
    semente fixa, entao ele e deterministico so enquanto o conjunto de rotulos nao muda.
    No instante em que o frame 32 for rotulado, o sorteio redistribui tudo, e a val.txt
    passa a conter imagens que um peso ja treinado VIU no treino. Calibrar nela seria
    medir o modelo contra o proprio gabarito.

    Conferido em 2026-08-22: contaminacao zero hoje (a val.txt atual bate com o snapshot
    do t20260818T015626). E bomba armada, nao explodida — e o snapshot que a desarma ja
    era escrito o tempo todo."""
    for t in reversed(ler_treinos()):
        if t.get("peso") != peso:
            continue
        snap = PASTA_TREINOS_SNAPSHOT / t["id"] / "imagens.txt"
        if not snap.exists():
            return None
        texto = snap.read_text(encoding="utf-8")
        if "# val" not in texto:
            return None
        return [l.strip() for l in texto.split("# val", 1)[1].splitlines() if l.strip()]
    return None


def _carregar_peso(peso, conf=None):
    """Ponto UNICO de troca de detector do Estudio. Carrega o peso junto com o limiar
    dele — nunca so o peso.

    Por que existe assim: ate 2026-08-22 esta funcao trocava so o modelo, e cada
    chamador era responsavel por setar C.CONF_MINIMA. A Contagem ao Vivo nao setava,
    entao rodava com o limiar que a tela anterior tivesse deixado na global. Medido nas
    8 reguas, mesmo peso e mesmo video: 0,05 (o padrao antigo do modulo) conta +13,1%;
    0,31 (o calibrado) conta +0,7%. E a quarta ocorrencia do padrao "mesma regra em dois
    lugares" que o RETOMAR.md manda fechar unificando na funcao que aplica a regra.

    `conf` explicita so para quem tem criterio proprio de limiar — a varredura da
    calibracao, que ainda nao tem valor calibrado por definicao."""
    if not peso or peso == "baseline":
        C._MODELO = None
        C.CONF_MINIMA = None
        return None
    if conf is None:
        conf = conf_do_peso(peso)
        if conf is None:
            raise _SemCalibracao(peso)
    C.usar_modelo(peso, conf)
    return conf


def _rota_api_avaliacao_pesos(h, rota):
    treinos = ler_treinos()
    pesos = [{"treino_id": t["id"], "peso": t.get("peso"), "ts": t.get("ts"),
              "mAP50": t.get("mAP50")} for t in treinos if t.get("peso")]
    h._json({"pesos": pesos})


def _rota_api_avaliacao_calibrar(h, rota):
    corpo = h._corpo_json()
    peso = corpo.get("peso")
    if not peso or peso == "baseline":
        h._json({"erro": "calibracao de confianca so faz sentido com um peso treinado"}, 400)
        return
    with _INFERENCIA:
        # conf explicita: a calibracao e justamente quem AINDA nao sabe o limiar. Ela
        # varre de 0,01 a 0,99 e restaura no fim (avaliar.calibrar_confianca), entao o
        # valor de carga nao chega a ser usado — mas precisa existir, porque nao ha
        # padrao no contador.
        _carregar_peso(peso, conf=0.01)
        resultados = A.calibrar_confianca(lista_val=_val_do_peso(peso))
    plato = _detectar_plato(resultados)
    registrar_evento("calibracao", peso=peso, plato=plato,
                      conf_max=max((r["conf"] for r in resultados), default=None))
    h._json({"resultados": resultados, "plato": plato})


# Abaixo disto o treino colapsou e o peso nao e um detector — nao e "um detector pior".
# MEDIDO em 2026-08-23: o treino com yolo11s divergiu (mAP50 subiu a 0,976 na epoca 3 e
# desabou para 0,00095 na 27, com o learning rate ainda em aquecimento), e mediu-se
# **+158,96%** contra as reguas — 1.893 deteccoes para 731 ovos. Esse ponto entrou na
# curva erro x lote e fica la para sempre, porque a curva e append-only.
# O limiar e frouxo de proposito: os pesos saudaveis deste projeto ficam entre 0,95 e 0,99,
# entao 0,5 separa "detector ruim" de "detector que nao existe" sem risco de recusar um
# peso legitimo.
MAP50_COLAPSO = 0.5


def _map50_do_peso(peso):
    t = next((t for t in reversed(ler_treinos()) if t.get("peso") == peso), None)
    try:
        return float((t or {}).get("mAP50"))
    except (TypeError, ValueError):
        return None


def _rota_api_avaliacao_medir(h, rota):
    corpo = h._corpo_json()
    peso = corpo.get("peso")
    conf = corpo.get("conf")
    # Guarda que faltava. Medir um peso colapsado nao devolve um numero ruim: devolve
    # LIXO com cara de medicao, e ele fica gravado na curva, no treinos.jsonl e nos
    # eventos. E a mesma familia do bug de 22/08 (limiar chutado) — o problema nunca foi o
    # numero ser feio, e ele ser apresentado como se significasse alguma coisa.
    mAP = _map50_do_peso(peso) if peso and peso != "baseline" else None
    if mAP is not None and mAP < MAP50_COLAPSO and not corpo.get("medir_mesmo_assim"):
        h._json({"erro": f"este peso tem mAP50 {mAP:.5f}, abaixo de {MAP50_COLAPSO}: o "
                          "treino colapsou e ele nao e um detector. Medir isso poe um "
                          "ponto sem significado numa curva que e append-only. Veja a "
                          "curva de loss na aba Metricas; provavelmente e divergencia de "
                          "learning rate. Para medir assim mesmo, mande "
                          "medir_mesmo_assim: true."}, 400)
        return
    with _INFERENCIA:
        # A conf vem do formulario porque este e o passo que a ESCOLHE — o usuario
        # acabou de ler o plato na calibracao. Dali em diante ela fica gravada no peso
        # (atualizar_treino, no fim desta funcao) e nenhuma outra tela precisa perguntar.
        conf_usada = _carregar_peso(peso, conf=float(conf) if conf is not None else None)
        linhas = A.medir()
    # conf_usada e nao C.CONF_MINIMA: fora do lock a global ja pode ser de outra
    # operacao, e o que se grava tem que ser o limiar que produziu ESTAS linhas.
    if not linhas:
        h._json({"vazio": True,
                  "mensagem": "crie reguas primeiro -- sem regua nao ha medicao, so opiniao"})
        return
    soma_v = sum(l["verdade"] for l in linhas)
    soma_d = sum(l["detectado"] for l in linhas)
    erro_total = A.erro_assinado(soma_d, soma_v)
    faltou = sum(l["faltou"] for l in linhas)
    sobrou = sum(l["sobrou"] for l in linhas)

    # reversed: o mais recente. Antes de 2026-08-22 varios treinos apontavam para o
    # mesmo best.pt, e o primeiro casamento era o treino mais VELHO — a conf calibrada
    # ia parar na linha errada de treinos.jsonl.
    treino = next((t for t in reversed(ler_treinos()) if t.get("peso") == peso), None)
    treino_id = treino["id"] if treino else None
    # n_frames do TREINO, nao do dataset de agora. A curva erro x lote responde "quantos
    # frames de treino produziram este erro?" — e o dataset costuma ter crescido entre o
    # treino e a medicao (em 22/08 o peso era de 31 frames e o disco ja tinha 32). Usar
    # a contagem de hoje coloca o ponto na abscissa errada e a curva mente.
    n_frames = (treino or {}).get("n_frames") or estado()["dataset"]["n_frames"]
    adicionar_ponto_curva(n_frames, treino_id or (peso or "baseline"), conf_usada,
                           round(erro_total * 100, 2), faltou, sobrou, origem="v2")
    if treino_id:
        atualizar_treino(treino_id, conf_calibrada=conf_usada, erro_regua=erro_total)
    registrar_evento("avaliacao", peso=peso, conf=conf_usada, erro_total=erro_total,
                      faltou=faltou, sobrou=sobrou, n_frames_regua=len(linhas))
    h._json({"linhas": linhas, "verdade_total": soma_v, "detectado_total": soma_d,
             "erro_total": erro_total, "faltou": faltou, "sobrou": sobrou})


def _rota_api_avaliacao_comparar(h, rota):
    corpo = h._corpo_json()
    video = corpo.get("video") or VIDEO_PADRAO
    frame = int(corpo["frame"])
    quadro = R.ler_frame(video, frame)
    x0, y0 = C.ROI[0], C.ROI[1]
    recorte = C.recortar(quadro, C.ROI).copy()

    with _INFERENCIA:
        _carregar_peso(corpo.get("peso_a"))
        det_a = C.detectar(quadro)
        _carregar_peso(corpo.get("peso_b"))
        det_b = C.detectar(quadro)

    for cx, cy, _ in det_a:
        cv2.circle(recorte, (int(cx - x0), int(cy - y0)), 11, (0, 165, 255), 2)
    for cx, cy, _ in det_b:
        cv2.circle(recorte, (int(cx - x0), int(cy - y0)), 6, (255, 90, 90), 2)
    registrar_evento("comparacao_pesos", video=video, frame=frame,
                      peso_a=corpo.get("peso_a"), peso_b=corpo.get("peso_b"),
                      n_a=len(det_a), n_b=len(det_b))
    h._json({"imagem_b64": _codificar_jpeg(recorte), "n_a": len(det_a), "n_b": len(det_b)})


def _rota_pagina_avaliacao(h, rota):
    h._responder(pagina_avaliacao())


ROTAS_GET += [("/avaliacao", _rota_pagina_avaliacao), ("/api/avaliacao/pesos", _rota_api_avaliacao_pesos)]
ROTAS_POST += [
    ("/api/avaliacao/calibrar", _rota_api_avaliacao_calibrar),
    ("/api/avaliacao/medir", _rota_api_avaliacao_medir),
    ("/api/avaliacao/comparar", _rota_api_avaliacao_comparar),
]
ROTAS_GET.append(("/metricas", _rota_pagina_metricas))


# ---------------------------------------------------------------------------
def pagina_contagem_ao_vivo():
    corpo = f"""<h1>Contagem ao vivo</h1>
<p class="sub">O teste de verdade: rodar o contador num trecho que o modelo
<b>nunca viu no treino</b>. A reserva vai de 7:00 a 10:00 do
<code>10mindeesteira.mp4</code> (frame &ge; {FRAME_RESERVA_TESTE}); 0:00–7:00 é a janela
de treino e não vale como demonstração, porque ali o modelo já viu tudo.</p>

<div class="tabs" role="tablist">
  <button id="tabReserva" class="on" role="tab" onclick="mudarFonte('reserva')">Trecho da reserva</button>
  <button id="tabClipe" role="tab" onclick="mudarFonte('clipe')">Enviar um vídeo</button>
</div>

<div id="fonteReserva">
  <div class="painel" style="max-width:760px">
    <div class="barra" style="margin-bottom:0">
      <label>frame inicial<br><input id="frameInicio" type="number"
        value="{FRAME_RESERVA_TESTE}" min="{FRAME_RESERVA_TESTE}" style="width:130px"></label>
      <label>duração (s)<br><input id="duracaoS" type="number" value="20" min="0"
        style="width:100px"></label>
      <label>peso<br><select id="pesoContagem"><option value="">baseline (sem treino)</option></select></label>
      <button id="btnRodar" onclick="iniciar()">Rodar contagem</button>
      <button class="secundario" id="btnParar" onclick="parar()" disabled>Parar</button>
    </div>
    <p class="leg" style="margin:12px 0 0">Duração <code>0</code> processa até o fim do
    vídeo. O servidor recusa frame inicial abaixo de {FRAME_RESERVA_TESTE} — é uma guarda
    de propósito: dentro da janela de treino a contagem não prova nada.</p>
  </div>
</div>

<div id="fonteClipe" style="display:none">
  <div class="painel" style="max-width:760px">
    <p class="leg" style="margin-top:0">Envie um <code>.mp4</code> e o contador roda nele
    do começo ao fim, com o overlay e a contagem real. O arquivo é gravado em
    <code>estudio/uploads/</code> nesta máquina — <b>nada sai daqui</b>.</p>

    <div id="blocoReserva" class="av" style="margin-top:0"></div>

    <div class="barra" style="margin-top:6px">
      <input id="arquivoClipe" class="arq" type="file" accept="video/mp4"
             onchange="mostrarNome()">
      <label class="arq-rotulo" for="arquivoClipe">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor"
             stroke-width="1.8" stroke-linecap="round" aria-hidden="true">
          <path d="M12 16V4m0 0L7 9m5-5l5 5"/><path d="M4 17v2a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-2"/>
        </svg>Escolher arquivo de vídeo</label>
      <span id="nomeArquivo" class="arq-nome">nenhum arquivo escolhido</span>
      <button class="secundario" onclick="enviarClipe()">Enviar</button>
    </div>
    <div id="statusUpload" class="leg"></div>

    <div class="barra" style="margin-top:16px;padding-top:16px;border-top:1px solid var(--cor-borda)">
      <label>peso<br><select id="pesoClipe"><option value="">baseline (sem treino)</option></select></label>
      <button id="btnRodarClipe" onclick="iniciar(true)" disabled>Rodar no clipe enviado</button>
      <button class="secundario" onclick="parar()">Parar</button>
    </div>
  </div>
</div>

<h2>Ao vivo</h2>
<div class="grid" style="max-width:960px">
  <div class="c ok"><b id="cTotal">—</b><span>ovos contados</span>
    <i id="cEstado">parado</i></div>
  <div class="c"><b id="cVazao">—</b><span>vazão (ovos/s)</span>
    <i>total ÷ tempo de vídeo decorrido</i></div>
  <div class="c"><b id="cFrames">—</b><span>frames processados</span>
    <i>a {C.FPS_PROC} fps de processamento</i></div>
</div>

<div class="tela-wrap" style="max-width:960px;margin-top:16px">
  <div class="tela-scroll" style="max-height:64vh">
    <img id="telaVivo" alt="frame com o overlay da contagem" style="width:100%">
    <div class="palco-vazio">O vídeo com o overlay aparece aqui assim que a contagem
      começar — um frame novo a cada ~0,4 s.</div>
  </div>
  <p class="leg" style="margin:12px 0 0">A janela verde é a linha de contagem. Cada ovo
  recebe um <b>#número</b> no instante em que o <b>centro</b> dele cruza a janela — o
  mesmo princípio do rótulo e da contagem. Isso <b>não é rastreamento entre frames</b>:
  é um evento geométrico que acontece uma vez só por ovo (rastreamento foi testado e
  descartado em 2026-08-01, perdia 52% dos ovos na esteira densa).</p>
</div>

<h2>Fila de revisão — os ovos mais estranhos da rodada</h2>
<div class="painel" style="max-width:960px">
  <p class="leg" style="margin-top:0">O pingo <b style="color:#ff8c00">laranja</b> na tela
  acima marca os ovos desta fila. São no máximo <b>100 por rodada</b>, e isso é um
  <b>orçamento de atenção</b>, não um limiar de detecção: passam ~91.440 ovos por hora
  nessa esteira, então qualquer regra de "marque o que passar de X" produziria milhares de
  marcas por hora e ninguém revisaria nenhuma.</p>
  <p class="leg" style="margin:6px 0 0">Três sinais ranqueiam, cada um por conta própria, e
  a fila é a união dos topos: <b>amarelo</b> (fração de pixels cor de gema no miolo do
  ovo), <b>saturação</b> (casca inteira é quase cinza) e <b>confiança</b> — invertida,
  porque o ovo estranho é o que o detector reconhece mal. Não há nota combinada: somar
  saturação com confiança exigiria inventar um peso entre grandezas de escalas diferentes.</p>
  <div class="av" style="margin-top:12px"><b>Isto não é um detector de ovo quebrado.</b>
  Ninguém nunca olhou um ovo quebrado deste vídeo — a fila é um amostrador para você
  descobrir se existe algum, e quantos. O que você marcar aqui vira o primeiro dado
  rotulado de ovo quebrado do projeto.</div>
  <div class="barra" style="margin-top:12px">
    <button onclick="carregarMarcas()">Carregar a fila da última rodada</button>
    <span id="placarMarcas" class="leg"></span>
  </div>
  <div id="folhaContato" class="vazio" style="margin-top:12px">Nenhuma rodada revisada
    nesta sessão.</div>
</div>

<h2>Achar um ovo pelo número</h2>
<div class="painel" style="max-width:960px">
  <div class="barra" style="margin-bottom:0">
    <label>número do ovo<br><input id="idOvo" type="number" min="1" style="width:130px"
      onkeydown="if(event.key==='Enter')acharOvo()"></label>
    <button onclick="acharOvo()">Achar este ovo</button>
  </div>
  <p class="leg" style="margin:12px 0 0">Devolve o <b>frame do vídeo</b> em que aquele
  ovo cruzou a linha, com o centro marcado. Funciona durante a contagem e continua
  funcionando depois que ela termina ou é parada — enquanto o servidor não for
  reiniciado.</p>
  <p class="leg" style="margin:6px 0 0">Não é busca: o <b>#N é a ordem do cruzamento</b>,
  então o ovo 500 é o 500º registro da trilha, lido direto. O ponto vermelho é o mesmo
  centroide que a contagem usou — não há segunda detecção aqui, senão a tela mostraria
  algo diferente do que foi contado.</p>
  <div id="achadoInfo" class="leg" style="margin-top:12px"></div>
  <div class="tela-wrap" style="margin-top:8px">
    <div class="tela-scroll" style="max-height:64vh">
      <img id="telaOvo" alt="frame do vídeo com o ovo marcado" style="width:100%">
      <div class="palco-vazio">Digite um número de ovo acima.</div>
    </div>
  </div>
</div>

<h2>Resumo do trecho</h2>
<div id="resumo" class="vazio">Nenhuma contagem rodada ainda nesta sessão.</div>
"""
    script = r"""
let uploadNome = null, fonte = 'reserva';
function j(url, corpo) {
  return fetch(url, {method: corpo !== undefined ? 'POST' : 'GET',
    headers: corpo !== undefined ? {'Content-Type': 'application/json'} : {},
    body: corpo !== undefined ? JSON.stringify(corpo) : undefined}).then(r => r.json());
}
function el(id) { return document.getElementById(id); }

function mudarFonte(f) {
  fonte = f;
  el('tabReserva').className = f === 'reserva' ? 'on' : '';
  el('tabClipe').className = f === 'clipe' ? 'on' : '';
  el('fonteReserva').style.display = f === 'reserva' ? '' : 'none';
  el('fonteClipe').style.display = f === 'clipe' ? '' : 'none';
}

function carregarPesos() {
  j('/api/avaliacao/pesos').then(d => {
    const op = '<option value="">baseline (sem treino)</option>' +
      d.pesos.map(p => `<option value="${p.peso}">${p.treino_id} (mAP50 ${p.mAP50})</option>`).join('');
    el('pesoContagem').innerHTML = op;
    el('pesoClipe').innerHTML = op;
  });
}

// O clipe da reserva e um arquivo de video separado, cortado do 10mindeesteira.mp4.
// Existe para ensaiar o fluxo real ("chegou um video, quantos ovos tem?") pelo mesmo
// caminho de upload que um video de granja novo usaria.
function carregarReserva() {
  j('/api/reserva/estado').then(e => {
    const b = el('blocoReserva');
    if (e.status === 'rodando') {
      const pct = e.total ? Math.round(100 * e.n / e.total) : 0;
      b.innerHTML = `<b>Cortando o clipe da reserva…</b> ${e.n} de ${e.total} frames (${pct}%).`;
      setTimeout(carregarReserva, 1200); return;
    }
    if (e.status === 'existe' || e.status === 'concluido') {
      b.innerHTML = `<b>O clipe da reserva já está pronto:</b> <code>${e.destino}</code>
        (${e.mb} MB${e.duracao_s ? ', ' + e.duracao_s + ' s' : ''}). Ele fica na pasta do
        projeto — escolha esse arquivo no seletor abaixo para enviá-lo.`;
      return;
    }
    if (e.status === 'erro') { b.innerHTML = `<b>Falhou ao cortar:</b> ${e.mensagem}`; return; }
    b.innerHTML = `Não existe ainda um arquivo com os 3 min da reserva.
      <button class="secundario" style="margin-left:8px" onclick="cortarReserva()">Gerar clipe da reserva</button>`;
  });
}
function cortarReserva() {
  j('/api/reserva/cortar', {}).then(d => {
    if (d.erro) { alert(d.erro); return; }
    carregarReserva();
  });
}

function mostrarNome() {
  const arq = el('arquivoClipe').files[0];
  el('nomeArquivo').textContent = arq
    ? `${arq.name} (${(arq.size/1e6).toFixed(0)} MB)` : 'nenhum arquivo escolhido';
}

function enviarClipe() {
  const arq = el('arquivoClipe').files[0];
  if (!arq) { alert('escolha um arquivo de vídeo primeiro'); return; }
  el('statusUpload').textContent = `enviando ${(arq.size/1e6).toFixed(0)} MB…`;
  fetch('/api/contagem/upload', {method: 'POST', body: arq}).then(r => r.json()).then(d => {
    if (d.erro) { el('statusUpload').textContent = d.erro; return; }
    uploadNome = d.upload;
    el('statusUpload').innerHTML = `<span class="selo ok">enviado</span> ${d.upload}`;
    el('btnRodarClipe').disabled = false;
  }).catch(err => { el('statusUpload').textContent = 'falhou: ' + err; });
}

function iniciar(doClipe) {
  const corpo = doClipe
    ? {upload: uploadNome, duracao_s: 0, peso: el('pesoClipe').value || null}
    : {frame_inicio: parseInt(el('frameInicio').value, 10),
       duracao_s: parseFloat(el('duracaoS').value),
       peso: el('pesoContagem').value || null};
  if (doClipe && !uploadNome) { alert('envie um vídeo primeiro'); return; }
  j('/api/contagem/iniciar', corpo).then(d => {
    if (d.erro) { alert(d.erro); return; }
    el('btnRodar').disabled = true; el('btnRodarClipe').disabled = true;
    el('btnParar').disabled = false;
    el('resumo').className = 'vazio';
    el('resumo').textContent = 'processando…';
    poll();
  });
}
function parar() { j('/api/contagem/parar', {}); }

let rodadaAtual = null;

function carregarMarcas() {
  el('folhaContato').className = '';
  el('folhaContato').textContent = 'carregando as miniaturas...';
  j('/api/contagem/marcas').then(d => {
    if (d.erro || d.vazio) {
      el('folhaContato').className = 'vazio';
      el('folhaContato').textContent = d.erro || d.mensagem;
      return;
    }
    if (d.sem_video) {
      el('folhaContato').className = 'vazio';
      el('folhaContato').textContent =
        `a rodada ${d.rodada} tem ${d.marcas.length} marcas, mas o vídeo de origem não ` +
        `está mais no disco — sem ele não dá para recortar as miniaturas`;
      return;
    }
    rodadaAtual = d.rodada;
    el('folhaContato').innerHTML = d.marcas.map(m => `
      <figure class="marca" id="marca${m.id}">
        <img src="data:image/jpeg;base64,${m.imagem_b64}" alt="ovo #${m.id}">
        <figcaption>
          <b>#${m.id}</b> · ${m.motivo} ${m.valor}
          <span class="leg">frame ${m.frame}</span>
          <span class="botoes">
            <button onclick="votar(${m.id},'quebrado')">quebrado</button>
            <button onclick="votar(${m.id},'normal')">normal</button>
            <button onclick="votar(${m.id},'nao_da_para_ver')">?</button>
          </span>
          <i id="v${m.id}">${m.veredito || ''}</i>
        </figcaption>
      </figure>`).join('');
    placar(d.marcas);
  });
}

function placar(marcas) {
  const c = {};
  marcas.forEach(m => { if (m.veredito) c[m.veredito] = (c[m.veredito] || 0) + 1; });
  const revisados = Object.values(c).reduce((a, b) => a + b, 0);
  el('placarMarcas').textContent =
    `${marcas.length} marcas · ${revisados} revisadas · ${c.quebrado || 0} quebradas`;
}

function votar(id, veredito) {
  j('/api/contagem/veredito', {rodada: rodadaAtual, id: id, veredito: veredito}).then(d => {
    if (d.erro) { alert(d.erro); return; }
    el('v' + id).textContent = veredito;
    el('marca' + id).classList.add('revisada');
    const c = d.contagem || {};
    const revisados = Object.values(c).reduce((a, b) => a + b, 0);
    el('placarMarcas').textContent =
      `${revisados} revisadas · ${c.quebrado || 0} quebradas`;
  });
}

function acharOvo() {
  const n = el('idOvo').value;
  if (!n) return;
  el('achadoInfo').textContent = 'procurando o ovo #' + n + '...';
  j('/api/contagem/ovo?id=' + encodeURIComponent(n)).then(d => {
    if (d.erro) {
      el('achadoInfo').innerHTML = '<b>' + d.erro + '</b>';
      el('telaOvo').removeAttribute('src');
      return;
    }
    const n = v => (v === null || v === undefined) ? '—' : (+v).toFixed(3);
    el('achadoInfo').innerHTML = `ovo <b>#${d.id}</b> de ${d.contados} contados —
      cruzou a linha no <b>frame ${d.frame_video}</b> de <code>${d.fonte}</code>
      (${d.tempo_s} s), centro em x=${d.x} y=${d.y}.
      Frame processado nº ${d.frame_processado}.<br>
      confiança ${n(d.conf)} · saturação ${n(d.saturacao)} · amarelo ${n(d.amarelo)}
      ${d.marcado ? '· <b style="color:#ff8c00">na fila de revisão</b>' : ''}`;
    el('telaOvo').src = 'data:image/jpeg;base64,' + d.imagem_b64;
  });
}

function poll() {
  j('/api/contagem/estado').then(e => {
    if (e.status === 'ocioso') return;
    el('cTotal').textContent = e.total ?? '—';
    el('cVazao').textContent = e.vazao ?? '—';
    el('cFrames').textContent = e.n_processados ?? '—';
    el('cEstado').textContent = e.status;
    if (e.imagem_b64) el('telaVivo').src = 'data:image/jpeg;base64,' + e.imagem_b64;
    if (e.status === 'rodando') { setTimeout(poll, 400); return; }
    el('btnRodar').disabled = false;
    el('btnRodarClipe').disabled = !uploadNome;
    el('btnParar').disabled = true;
    if (e.status === 'concluido') { mostrarResumo(e); }
    else if (e.status === 'parado') {
      el('resumo').className = 'av';
      el('resumo').innerHTML = `<b>Parado por você.</b> Contou ${e.total} ovos nos
        ${e.n_processados} frames que chegou a processar — é contagem parcial, não o
        total do trecho.`;
    } else if (e.status === 'erro') {
      el('resumo').className = 'aviso-saldo';
      el('resumo').innerHTML = `<b>Falhou:</b> ${e.mensagem}
        <br>O traceback completo está em <code>estudio/eventos.jsonl</code>.`;
    }
  });
}

function mostrarResumo(e) {
  // Os cartões de amontoados só existem para a baseline: com o detector a heurística
  // de blob colado não dispara (colados = 0 nas 6 réguas, REGISTRO.md 2026-08-18) e um
  // "+0" na tela é ruído. O servidor nem manda os campos quando há detector.
  const baseline = !e.com_detector ? `
    <div class="c"><b>+${e.amontoados}</b><span>ovos amontoados (est.)</span>
      <i>em ${e.blobs_amontoados} borrões grandes demais para um ovo só. Total com a
      correção: <b>${e.total_estimado}</b> — é ESTIMATIVA por área, não medição</i></div>
    <div class="c"><b>${(e.colados_pct*100).toFixed(1)}%</b><span>borrões de ovo colado</span>
      <i>fração das detecções grandes demais para um ovo só</i></div>` : '';
  el('resumo').className = '';
  el('resumo').innerHTML = `<div class="grid">
    <div class="c ok"><b>${e.total}</b><span>total contado</span>
      <i>${e.n_ids} IDs atribuídos — se os dois números batem, nenhum ovo foi contado duas vezes</i></div>
    <div class="c"><b>${e.com_detector ? e.conf.toFixed(2) : '—'}</b><span>confiança usada</span>
      <i>${e.com_detector
          ? 'a calibrada deste peso, lida de treinos.jsonl. Ela vem do peso, não da tela: até 22/08 a contagem herdava o limiar da tela anterior e contava +13,1%'
          : 'baseline clássica (Otsu + watershed) não usa limiar de confiança'}</i></div>
    <div class="c"><b>${e.n_frames}</b><span>frames processados</span></div>
    ${baseline}
  </div>
  <h2>Este total está certo?</h2>
  <p class="leg">O total acima é <b>fluxo</b>: ovos que atravessaram a linha durante o
  trecho. A régua é <b>densidade de quadro</b>: ovos numa foto. São grandezas diferentes
  e não dá para comparar uma com a outra — até 22/08 esta tela mostrava as duas lado a
  lado, o que não media nada.<br><br>
  A conferência que <i>funciona</i> usa conservação: a esteira é um corpo rígido e anda
  8,25&nbsp;px por frame de vídeo, então <b>todo ovo que está na zona do frame F cruza a
  linha entre F−58 e F+58</b>. Contar o fluxo nessa janela tem que dar a régua de F.
  Isso compara fluxo com fluxo.</p>
  <div class="barra"><button class="secundario" onclick="conferir()">Conferir o fluxo contra as réguas</button></div>
  <div id="conferencia" class="leg" style="margin-top:12px"></div>`;
}

function conferir() {
  const c = el('conferencia');
  c.textContent = 'rodando o contador em torno de cada régua… leva ~1 min';
  const peso = fonte === 'clipe' ? el('pesoClipe').value : el('pesoContagem').value;
  j('/api/contagem/conferir', {peso: peso || null}).then(d => {
    if (d.erro) { c.innerHTML = `<span class="ruim">${d.erro}</span>`; return; }
    if (d.vazio) { c.textContent = d.mensagem; return; }
    const pp = (d.erro_total*100);
    c.innerHTML = `<div class="${Math.abs(pp) <= 1 ? 'ok-msg' : 'aviso-saldo'}">
      <b>${d.fluxo_total} contados contra ${d.verdade_total} da régua — erro
      ${pp >= 0 ? '+' : ''}${pp.toFixed(1)}%</b> em ${d.linhas.length} réguas.
      Alvo do projeto: ±1%.</div>
      <div class="tab-rolo" style="margin-top:12px"><table>
      <tr><th>frame</th><th>régua</th><th>fluxo</th><th>erro</th></tr>` +
      d.linhas.map(l => `<tr><td>${l.frame}</td><td>${l.verdade}</td><td>${l.fluxo}</td>
        <td>${(l.erro*100 >= 0 ? '+' : '')}${(l.erro*100).toFixed(1)}%</td></tr>`).join('') +
      `</table></div>
      <p class="leg"><b>Leia o total, não a linha.</b> Cada linha carrega ±2,5% de piso
      de resolução que não é erro do contador: a janela só pode ter um número inteiro de
      frames processados, e 962&nbsp;px de zona ÷ 49,5&nbsp;px por frame = 19,43. Não
      existe escolha exata. A fase varia de régua para régua, então o viés se cancela no
      total e não na linha.</p>`;
  });
}

document.addEventListener('DOMContentLoaded', () => { carregarPesos(); carregarReserva(); });
"""
    return _pagina("/contagem-ao-vivo", "Contagem ao vivo", corpo, script).replace(
        "</style>", _ROTULAGEM_CSS + "</style>")


# ---------------------------------------------------------------------------
# FASE 5 — Tutorial integrado (PRD_ESTUDIO.md secao 6). Pagina estatica, escrita para
# o junior que chegou hoje (Lei 3 do CLAUDE.md): todo numero aqui tem procedencia no
# REGISTRO.md/RELATORIO.md/PLANO.md, nada de exemplo generico de gato/cachorro.
# ---------------------------------------------------------------------------

def pagina_tutorial():
    corpo = f"""<h1>Tutorial — como este projeto treina um detector de ovos</h1>
<p class="sub">Escrito para quem chegou hoje. Cada número aqui aconteceu de verdade
neste projeto e tem onde foi medido — procure <code>REGISTRO.md</code> pela data
citada se quiser o método completo.</p>

<h2>1. O ciclo completo, em uma figura</h2>
<p class="leg">
<b>Rotular</b> (tela <a href="/rotulagem">Rotulagem</a>, botão "gerar frames novos")
&rarr; <b>treinar</b> (tela <a href="/treino">Treino</a>, botão "Treinar" — ele já faz o
split treino/validação por baixo) &rarr; <b>calibrar na validação</b> (tela
<a href="/avaliacao">Avaliação</a>, passo 1) &rarr; <b>medir na régua</b> (Avaliação,
passo 2) &rarr; <b>decidir</b>: a curva em <a href="/metricas">Métricas</a> subiu?
Rotule mais. Achatou? Pare — o gargalo virou outra coisa (imgsz, densidade, régua
incompleta). Cada seta deste ciclo é um botão do Estúdio; nenhuma etapa da operação
normal precisa de terminal.</p>

<h2>2. O que é fine-tuning, e o que são pesos</h2>
<p class="leg">Uma rede neural é uma função com milhões de números ajustáveis — os
<b>pesos</b>. Antes de qualquer treino deste projeto, baixamos <code>yolo11n.pt</code>,
que já vem ajustado no COCO (80 classes genéricas: pessoa, cachorro, carro...). Ele já
sabe "o que é uma borda", "o que é uma forma oval", "o que é textura lisa" — conceitos
que servem para qualquer objeto. <b>Fine-tuning</b> é continuar ajustando esses MESMOS
pesos com poucas dezenas de imagens de ovo, em vez de começar do zero (que pediria
milhões de imagens). É por isso que 4-10 frames rotulados já produzem um detector
razoável aqui. <b>best.pt</b> é o peso do momento em que o erro de validação foi menor
durante o treino; <b>last.pt</b> é o peso da última época, que pode já estar pior
(decorando demais) — o Estúdio sempre usa o <code>best.pt</code>.</p>

<h2>3. Época, passo de gradiente, batch — e por que passo é a unidade que importa</h2>
<p class="leg"><b>Batch</b> é quantas imagens o modelo olha de uma vez antes de
ajustar os pesos (aqui, 8). Cada ajuste é um <b>passo de gradiente</b>. Uma
<b>época</b> é "passar por todas as imagens de treino uma vez" — e é aqui que a
armadilha mora: <b>com 8 imagens de treino e batch 8, uma época inteira é UM passo
só.</b> Caso real (REGISTRO.md, 2026-08-01, lote 2): treinamos 80 épocas — o mesmo
número que tinha funcionado com 32 imagens (onde 80 épocas eram 320 passos) — e o
modelo saiu com <b>confiança máxima de 0,045</b>: ele achava os ovos (recall 0,985)
mas não conseguia dizer "tenho certeza que é ovo", porque teve passos de menos para
aprender isso. <b>Época não é a unidade de treino; passo é.</b> Por isso
<code>treino.epocas_efetivas()</code> escala as épocas pedidas pelo tamanho do lote —
a tela <a href="/treino">Treino</a> mostra os passos de gradiente ANTES de você clicar
"Treinar", exatamente para essa conta nunca mais passar despercebida.</p>

<h2>4. imgsz — por que 960 e não 640</h2>
<p class="leg">O recorte que o detector recebe tem 1080 px de largura e cada ovo tem
~92 px. A 640 px de entrada (o padrão do YOLO), o ovo cairia para ~54 px — ainda dá
para ver que é um ovo, mas o primeiro detalhe que some ao reduzir resolução é
exatamente a <b>fronteira entre dois ovos encostados</b>, que é o problema que este
projeto existe para resolver (a baseline clássica erra −2,4% por isso). Por isso o
Estúdio treina a <code>imgsz=960</code>: custa mais GPU, mas a RTX 4070 deste projeto
aguenta, e não há razão para pagar essa perda de propósito.</p>

<h2>5. Confiança e calibração — por que calibrar na régua seria fraude</h2>
<p class="leg">Cada detecção sai do modelo com um número de 0 a 1 — a <b>confiança</b>.
<code>CONF_MINIMA</code> é o corte: abaixo disso, a detecção é descartada. O valor
ótimo <b>muda a cada treino</b>, porque a escala de confiança é do modelo, não do
problema — o lote 1 (32 imagens) tinha ótimo em 0,40; o lote 2 (8 imagens, poucos
passos) tinha ótimo em 0,05. Comparar os dois números direto não significa nada.
<b>O caso real que quase virou erro metodológico</b> (REGISTRO.md, 2026-08-01): a
primeira tentativa de calibrar encontrou 0,35 varrendo contra as 3 réguas — dentro do
alvo. Isso teria sido <b>fraude estatística</b>: a régua é o único conjunto de teste
do projeto, e escolher nela o limiar que minimiza o erro faz o número medir a escolha
do limiar, não o detector. Calibrado corretamente em <code>dataset/val.txt</code> (nunca
visto no treino, mas que não é o teste), o ótimo real era 0,40 — 2 pontos percentuais
de diferença, o suficiente para trocar "aprovado" por "reprovado". <b>Por isso a tela
<a href="/avaliacao">Avaliação</a> nem tem campo para varrer confiança contra a
régua.</b></p>

<h2>6. Treino, validação e teste — quem é quem aqui</h2>
<p class="leg"><b>Treino</b> e <b>validação</b> saem do MESMO lote rotulado (o Estúdio
separa 20% para validação a cada <code>split()</code>) — os dois vêm da mesma fonte,
então validação mede só <b>ajuste</b>, nunca generalização para outra granja.
<b>Teste</b> são as réguas — cliques humanos, do zero, em frames que o modelo NUNCA
viu, nem para treinar nem para validar. Misturar as duas coisas destrói a medição:
se você calibra no teste, deixa de ter teste. É a mesma razão do item 5 acima.</p>

<h2>7. Overfitting e underfitting — os sinais nas curvas</h2>
<p class="leg">Na tela <a href="/metricas">Métricas</a>: se a loss de <b>treino</b>
continua caindo mas a de <b>validação</b> sobe, o modelo está decorando os frames de
treino em vez de aprender o padrão — é <b>overfitting</b>; a resposta aqui é mais
frames (mais variedade) ou parar o treino mais cedo, nunca "treinar mais". Se as duas
caem juntas, ele ainda está aprendendo — deixe rodar. Se as duas estão planas, ele
convergiu — treinar mais não muda nada; se o erro contra a régua ainda está ruim, o
gargalo é outro (dado, imgsz, densidade), não tempo de treino.</p>

<h2>8. mAP vs. erro de contagem — a métrica bonita não é a do produto</h2>
<p class="leg">O caso que define esta lição (REGISTRO.md, 2026-08-01): o lote 1 saiu
com <b>mAP50 = 0,983</b> — um número de treino excelente — e ainda assim
<b>empatou com a baseline em −2,4% de erro de contagem</b>. mAP mede sobreposição de
caixa (IoU); contagem mede se o número de ovos bate. Um modelo pode acertar a caixa
quase sempre e ainda errar sistematicamente a contagem (por exemplo, sempre fundindo
o mesmo tipo de par colado). <b>O número que decide se o projeto funciona é sempre o
erro contra a régua — nunca o mAP.</b> É por isso que a tela Métricas mostra o mAP com
o aviso obrigatório ao lado dele.</p>

<h2>9. Como rotular bem</h2>
<p class="leg"><b>A regra é uma frase:</b> clique no CENTRO de todo ovo cujo centro
esteja na imagem — <b>inclusive ovo colado em outro, inclusive ovo cortado pela
borda.</b> Pular ovo colado é a causa raiz histórica do −2,4%: o lote 1 foi rotulado
"só mandando", sem corrigir a pré-anotação — 35 de 40 frames saíram com ZERO correção
humana (medido comparando o rótulo salvo com a pré-anotação refeita). O modelo treinou
imitando o watershed com fidelidade, erros de oclusão inclusos. O lote 2, com
curadoria real (72 pontos adicionados, 140 apagados em 982 — 21,6% de mudança), fez a
subcontagem por oclusão <b>sumir</b> (faltou=0 nos 3 frames de régua). <b>Dez frames
curados de verdade bateram quarenta frames "só mandados".</b> É por isso que o Estúdio
avisa "você não corrigiu nada — curou mesmo?" sempre que um frame é salvo com saldo
zero: é exatamente o modo de falha do lote 1, agora visível na hora.</p>

<h2>10. O princípio do meio do ovo</h2>
<p class="leg">A mesma regra geométrica aparece em três lugares do projeto, e é por
isso que ela é chamada de princípio unificador:</p>
<ol class="leg">
<li><b>Rótulo:</b> o clique É o centro do ovo; vale todo ovo cujo centro está na
imagem.</li>
<li><b>Contagem:</b> o ovo é contado no instante em que o CENTRO cruza a janela da
linha de contagem (janela de altura igual ao deslocamento por frame — cerca de
50 px). Metade do ovo já passou = conta.</li>
<li><b>Identidade:</b> nesse mesmo instante de cruzamento, o ovo recebe um número
sequencial (visível na tela <a href="/contagem-ao-vivo">Contagem ao vivo</a>, preso ao
centro dele).</li>
</ol>
<p class="leg"><b>O item 3 não é rastreamento.</b> A primeira versão deste projeto
tentou rastrear ovo entre frames associando por vizinho mais próximo (o mesmo padrão
do sistema já instalado na granja, par de linhas) — na esteira densa isso <b>perdeu 52% dos ovos</b>
(contou 130 onde a densidade indicava ~272), porque a 5 fps o ovo anda 49,5 px e os
vizinhos estão a só ~92 px: a associação trocava de dono o tempo todo, e toda trilha
que quebrava depois da primeira linha nunca mais era contada. O ID por cruzamento não
tem esse risco: a esteira é um corpo rígido, o deslocamento é medido a cada frame
(<code>cv2.phaseCorrelate</code>), e um centro na janela <b>necessariamente</b> estava
acima dela no frame anterior — cada ovo cruza a janela exatamente uma vez, por
construção geométrica, sem comparar nada entre frames.</p>

<h2>11. Por que existe uma reserva de teste no vídeo</h2>
<p class="leg">Um modelo nunca pode ser demonstrado no dado em que treinou — isso não
prova nada sobre a capacidade dele, só que ele decorou o que viu. Por isso o vídeo de
10 minutos foi dividido: <b>0:00–7:00 é janela de treino</b> (de onde o botão "gerar
frames novos" sorteia), <b>7:00–10:00 é a reserva</b> — nenhum frame de lá nunca vira
dataset, sob nenhum pretexto. A tela <a href="/contagem-ao-vivo">Contagem ao vivo</a>
só roda dentro da reserva (frame &ge; {FRAME_RESERVA_TESTE}) exatamente para poder
responder honestamente "mas ele funciona em vídeo que nunca viu?" — é a resposta a
essa pergunta, não decoração.</p>

<h2>12. Limites atuais deste projeto — para não prometer o que não foi medido</h2>
<ul class="leg">
<li><b>~71 frames independentes</b> na janela de treino (espaçamento de 6 s, medido).
Pedir mais que isso não sorteia frame novo — precisa de filmagem nova com câmera
fixa, o que abriria o trilho de hardware, hoje congelado.</li>
<li><b>Um vídeo só, um regime de densidade só</b> (denso, ~65% de cobertura). As
mídias de celular mostram regime esparso e médio, mas não têm câmera fixa nem duração
suficiente para virar dataset.</li>
<li><b>Validação mede ajuste, não generalização</b> (item 6) — o número que fala sobre
generalização é sempre o erro contra a régua, medido em frames nunca vistos.</li>
<li><b>Sem régua nova, não há medição nenhuma</b> — as réguas v1 foram arquivadas
(<code>_arquivo_v1/LEIA.txt</code>) porque a regra de rotulagem mudou de
interpretação enquanto elas eram feitas. Criar réguas v2 é a primeira tarefa real
deste projeto no Estúdio.</li>
</ul>
"""
    return _pagina("/tutorial", "Tutorial", corpo)


# ---------------------------------------------------------------------------
# Roadmap (2026-08-22). Uma fonte, dois destinos: o texto vive em ROADMAP.md, que se le
# sem servidor no ar, e esta pagina o renderiza com o ESTADO REAL carimbado em cima.
#
# Nada de reescrever o roadmap em HTML aqui: duas copias do mesmo texto divergem em
# silencio, que e o padrao que ja mordeu este projeto quatro vezes.
# ---------------------------------------------------------------------------

ROADMAP_MD = Path("ROADMAP.md")


def _estado_carimbado():
    """Os cartoes de estado real que vao no topo do Roadmap.

    Lidos de estado()/treinos.jsonl, nunca escritos a mao no ROADMAP.md: o texto do
    arquivo envelhece, estes numeros nao. Se os dois discordarem, quem manda e este
    bloco — ele veio do disco agora."""
    e = estado()
    t = e["ultimo_treino"] or {}
    erro = t.get("erro_regua")
    conf = t.get("conf_calibrada")
    cartoes = [
        _cartao(e["dataset"]["n_frames"], "frames rotulados",
                f"{e['dataset']['n_instancias']} instâncias de ovo"),
        _cartao(e["reguas"]["n_frames_regua"], "réguas (verdade-terreno)",
                f"{e['reguas']['n_na_reserva_teste']} na reserva de teste — é o passo 1",
                "ruim" if e["reguas"]["n_frames_regua"] < 3 else "ok"),
    ]
    if erro is not None:
        cartoes.append(_cartao(
            f"{erro:+.1%}", "erro por quadro contra a régua",
            f"alvo ±{P.ALVO_ERRO:.0%} — é o número que decide o projeto",
            "ok" if abs(erro) <= P.ALVO_ERRO else "ruim"))
    else:
        cartoes.append(_cartao("—", "erro contra a régua",
                                "nenhuma medição ainda — Avaliação, passo 2"))
    cartoes.append(_cartao(
        f"{conf:.2f}" if conf else "—", "confiança calibrada do peso",
        "vem do peso e é o que a Contagem ao Vivo usa sozinha. Sem ela a contagem é "
        "recusada, em vez de chutar um limiar (foi o bug de 22/08)",
        "ok" if conf else "ruim"))
    return f'<div class="grid">{"".join(cartoes)}</div>'


def pagina_roadmap():
    if not ROADMAP_MD.exists():
        corpo = ('<h1>Roadmap</h1><div class="vazio">O arquivo <code>ROADMAP.md</code> '
                 'não está na pasta do projeto. Ele é a fonte desta tela.</div>')
        return _pagina("/roadmap", "Roadmap", corpo)

    # markdown-it-py ja vem instalado junto do Ultralytics — nenhuma dependencia nova.
    # 'commonmark' e nao 'gfm-like' porque o preset gfm liga linkify, que exige o pacote
    # linkify-it-py (nao instalado) e estoura no render.
    from markdown_it import MarkdownIt

    texto = ROADMAP_MD.read_text(encoding="utf-8")
    html_md = MarkdownIt("commonmark").enable("table").enable("strikethrough").render(texto)
    corpo = f"""<h1>Roadmap</h1>
<p class="sub">Fonte: <code>ROADMAP.md</code> na pasta do projeto — o mesmo texto,
legível sem servidor no ar. Os cartões abaixo são lidos do disco agora; o texto que vem
depois deles é escrito à mão. <b>Se os dois discordarem, os cartões estão certos.</b></p>
{_estado_carimbado()}
<div class="doc">{html_md}</div>"""
    return _pagina("/roadmap", "Roadmap", corpo).replace(
        "</style>", _ROTULAGEM_CSS + _ROADMAP_CSS + "</style>")


_ROADMAP_CSS = """
.doc{max-width:78ch;margin-top:28px}
.doc h1{font-size:1.5rem;margin:32px 0 8px}
.doc h2{font-size:1.2rem;margin:34px 0 10px;padding-top:14px;
        border-top:1px solid var(--cor-borda)}
.doc h3{font-size:1.02rem;margin:24px 0 6px;color:var(--cor-txt)}
.doc p,.doc li{line-height:1.65;color:var(--cor-txt-2)}
.doc ul,.doc ol{padding-left:22px}
.doc li{margin:5px 0}
.doc strong{color:var(--cor-txt)}
.doc table{width:100%;border-collapse:collapse;margin:14px 0;font-size:.92rem;
           display:block;overflow-x:auto}
.doc th,.doc td{border:1px solid var(--cor-borda);padding:7px 10px;text-align:left;
                vertical-align:top;color:var(--cor-txt-2)}
.doc th{background:var(--cor-sup-alta);color:var(--cor-txt)}
.doc blockquote{margin:16px 0;padding:10px 16px;border-left:3px solid var(--cor-alerta);
                background:var(--cor-alerta-fraca);border-radius:0 var(--r-p) var(--r-p) 0}
.doc blockquote p{margin:0}
.doc pre{background:var(--cor-sup);border:1px solid var(--cor-borda);
         padding:12px;overflow-x:auto;border-radius:var(--r-p)}
.doc code{background:var(--cor-sup-alta);padding:1px 5px;border-radius:4px;
          font-size:.9em;color:var(--cor-txt)}
.doc pre code{background:none;padding:0}
.doc a{color:var(--cor-link)}
.doc hr{border:0;border-top:1px solid var(--cor-borda);margin:30px 0}
"""


def _rota_pagina_roadmap(h, rota):
    h._responder(pagina_roadmap())


def _rota_pagina_tutorial(h, rota):
    h._responder(pagina_tutorial())


ROTAS_GET.append(("/tutorial", _rota_pagina_tutorial))
ROTAS_GET.append(("/roadmap", _rota_pagina_roadmap))


# ---------------------------------------------------------------------------
# FASE 4 — Contagem ao vivo (PRD_ESTUDIO.md secao 4, tela 7; secao 2.6).
#
# Roda numa thread (mesmo precedente do treino) porque contador.rodar() e sincrono e
# bloqueante. "Ao vivo" e o navegador fazendo poll de /api/contagem/estado — a mesma
# tecnica de progresso do treino, so que aqui cada poll tambem traz o frame com
# overlay (via o parametro NOVO ao_vivo= de rodar(), que so desenha uma vez e entrega
# pros dois consumidores).
# ---------------------------------------------------------------------------

_CONTAGEM_LOCK = threading.Lock()
_CONTAGEM_ESTADO = {"status": "ocioso"}

# De onde a busca por ID le. Fica FORA de _CONTAGEM_ESTADO de proposito: aquele dict e
# serializado inteiro em JSON a cada poll do navegador (a cada 400 ms), e a trilha tem
# um registro por ovo — mandar 500 tuplas de 4 numeros por poll para uma tela que
# consulta UM ovo por vez seria trafego puro. Aqui a busca acontece no servidor e sobe
# so o ovo pedido.
# `ids` guarda a REFERENCIA para Contador.historico_ids, que cresce sozinha durante a
# contagem: por isso a busca funciona com a contagem rodando, e sobrevive ao "Parar".
_CONTAGEM_IDS = {"fonte": None, "inicio": 0, "ids": [], "rodada": None, "anomalos": set()}
PASTA_UPLOADS = PASTA_ESTUDIO / "uploads"

# Arquivo da reserva de teste cortado para fora do video de 10 min. Existe para o
# usuario poder ENVIAR o trecho pelo navegador como se fosse um video novo de granja —
# e o ensaio do fluxo real de producao ("chegou um video, quantos ovos tem nele?").
# Fica na raiz do projeto, e nao em estudio/uploads/, porque quem vai procura-lo no
# seletor de arquivos do navegador e uma pessoa, nao o servidor.
CLIPE_RESERVA = Path("reserva_7a10min.mp4")
_CORTE_LOCK = threading.Lock()
_CORTE_ESTADO = {"status": "ocioso"}


def cortar_reserva(video=None, inicio=FRAME_RESERVA_TESTE, destino=CLIPE_RESERVA,
                   progresso=None):
    """Escreve num arquivo novo os frames de `inicio` ate o fim do video — a reserva de
    teste (7:00-10:00) recortada, sem tocar no original.

    Reescreve os frames com o VideoWriter do OpenCV em vez de copiar o fluxo comprimido
    (corte sem recodificar exigiria ffmpeg, que nao esta no PATH — ver CONTEXTO.md).
    Consequencia assumida: o clipe e uma recodificacao, entao NAO serve para medir
    qualidade de imagem contra o original; serve para o que foi pedido, que e ter um
    arquivo de video da reserva para enviar pelo navegador."""
    video = video or VIDEO_PADRAO
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"nao consegui abrir {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 29.83
    largura = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    altura = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - inicio
    cap.set(cv2.CAP_PROP_POS_FRAMES, inicio)
    escritor = cv2.VideoWriter(str(destino), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                               (largura, altura))
    if not escritor.isOpened():
        cap.release()
        raise RuntimeError(f"nao consegui escrever {destino}")
    n = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            escritor.write(frame)
            n += 1
            if progresso and n % 60 == 0:
                progresso(n, total)
    finally:
        cap.release()
        escritor.release()
    registrar_evento("clipe_reserva_gerado", destino=str(destino), frame_inicio=inicio,
                     n_frames=n, fps=round(fps, 4),
                     mb=round(Path(destino).stat().st_size / 1e6, 1))
    return {"destino": str(destino), "n_frames": n, "fps": fps,
            "duracao_s": round(n / fps, 1),
            "mb": round(Path(destino).stat().st_size / 1e6, 1)}


def _thread_cortar():
    global _CORTE_ESTADO
    try:
        def progresso(n, total):
            with _CORTE_LOCK:
                _CORTE_ESTADO.update(n=n, total=total)
        r = cortar_reserva(progresso=progresso)
        with _CORTE_LOCK:
            _CORTE_ESTADO = {"status": "concluido", **r}
    except BaseException as e:
        registrar_erro("cortar_reserva", e)
        with _CORTE_LOCK:
            _CORTE_ESTADO = {"status": "erro", "mensagem": str(e)}


def _rota_api_reserva_cortar(h, rota):
    with _CORTE_LOCK:
        if _CORTE_ESTADO.get("status") == "rodando":
            h._json({"erro": "ja esta cortando"}, 400)
            return
        _CORTE_ESTADO.clear()
        _CORTE_ESTADO.update(status="rodando", n=0, total=0)
        threading.Thread(target=_thread_cortar, daemon=True).start()
    h._json({"ok": True})


def _rota_api_reserva_estado(h, rota):
    with _CORTE_LOCK:
        e = dict(_CORTE_ESTADO)
    if e.get("status") == "ocioso" and CLIPE_RESERVA.exists():
        e = {"status": "existe", "destino": str(CLIPE_RESERVA),
             "mb": round(CLIPE_RESERVA.stat().st_size / 1e6, 1)}
    h._json(e)


# _regua_no_trecho() foi REMOVIDA em 2026-08-22. Ela rodava avaliar.medir() no fim de
# TODA contagem (8 aberturas do video de 1,5 GB + 8 inferencias) para montar a tabela
# "Contra a regua deste trecho" — que comparava grandezas diferentes: a regua conta ovos
# NUMA FOTO (densidade de quadro, ~94) e a contagem ao vivo conta ovos que ATRAVESSARAM
# a linha num intervalo (fluxo, ~490 em 20 s). Ler uma ao lado da outra nao mede nada.
# Quem confere o total de fluxo agora e avaliar.medir_fluxo(), que compara fluxo com
# fluxo pela conservacao de ovos na esteira.


# Milissegundos entre dois quadros enviados para a tela. O navegador faz poll a cada
# 400 ms; codificar JPEG de um quadro 1920x1080 a CADA frame processado era jogar
# ~metade do trabalho fora dentro do laco de contagem.
INTERVALO_QUADRO_MS = 300


class _Cancelado(Exception):
    """Sinal de 'Parar' vindo da UI. Precisa ser excecao para interromper o laco de
    contador.rodar(), que nao tem como perguntar se deve parar: so devolver do callback
    fazia a tela congelar enquanto o video inteiro continuava sendo processado."""


def _thread_contagem(fonte, video_nome, inicio, limite, peso):
    global _CONTAGEM_ESTADO
    # Identidade da rodada. A fila de marcas e sempre DE UMA RODADA: o ranking compara ovo
    # com ovo do mesmo trecho, e misturar rodadas com iluminacao diferente compararia
    # coisas medidas sob luzes diferentes (o RELATORIO.md mediu 21% de variacao em 10 min).
    rodada_id = datetime.now(timezone.utc).strftime("r%Y%m%dT%H%M%S")
    try:
      # _INFERENCIA segurado pela contagem INTEIRA: se a Avaliacao ou a Rotulagem
      # trocasse o modelo no meio, os primeiros frames seriam contados com um detector
      # e os ultimos com outro, e o total nao seria de ninguem.
      with _INFERENCIA:
        conf_usada = _carregar_peso(peso)
        com_detector = conf_usada is not None

        ultimo_quadro = [0.0]
        # O Contador nasce dentro de C.rodar(), entao a unica forma de alcanca-lo daqui e
        # guardar a referencia que o callback recebe. Serve para fechar a fila tambem
        # quando o usuario aperta "Parar" — o cancelamento sobe como excecao de dentro do
        # laco, e sem isso a revisao de uma rodada interrompida se perderia.
        contador_ref = []

        def fechar_fila(ct):
            """Grava a fila de revisao desta rodada. So no FIM: durante a contagem o
            ranking muda a cada ovo que passa, e marca provisoria encheria o caderno de
            linhas que a proxima passagem contradiz."""
            marcas = ct.fila_anomalias()
            if not marcas:
                return []
            por_id = {h.id: h for h in ct.historico_ids}
            # `fonte` e `inicio` vao gravados em CADA marca, e nao lidos do estado da
            # contagem na hora de revisar. Sem isso, abrir a fila de uma rodada antiga
            # recortaria os quadros do video da rodada ATUAL — miniatura errada, com cara
            # de certa, que e o pior tipo de erro que esta tela pode cometer.
            marcas = [{**m, "frame": por_id[m["id"]].frame, "x": round(por_id[m["id"]].cx),
                       "y": round(por_id[m["id"]].cy), "conf": por_id[m["id"]].conf,
                       "saturacao": por_id[m["id"]].saturacao,
                       "amarelo": por_id[m["id"]].amarelo, "veredito": None,
                       "fonte": str(fonte), "inicio": inicio}
                      for m in marcas]
            registrar_marcas(rodada_id, marcas)
            return marcas

        def ao_vivo(n, ct, frame_desenhado):
            if not contador_ref:
                contador_ref.append(ct)
            agora = time.monotonic()
            manda_quadro = (agora - ultimo_quadro[0]) * 1000 >= INTERVALO_QUADRO_MS
            with _CONTAGEM_LOCK:
                if _CONTAGEM_ESTADO.get("status") != "rodando":
                    raise _Cancelado()
                # Reatribuir todo frame em vez de so no primeiro: e uma escrita de dict,
                # ruido perto de uma inferencia, e nao depende de adivinhar qual chamada
                # e a primeira (`rodar()` cria o Contador la dentro, ninguem aqui tem
                # acesso a ele antes).
                _CONTAGEM_IDS.update(fonte=fonte, inicio=inicio, ids=ct.historico_ids,
                                      rodada=rodada_id, anomalos=ct.anomalos)
                _CONTAGEM_ESTADO.update(
                    n_processados=n + 1, total=ct.total,
                    vazao=round(ct.total / ((n + 1) / C.FPS_PROC), 2),
                    novos_ids=[c.id for c in ct.cruzamentos_no_frame],
                    **({} if com_detector else
                       {"amontoados": ct.amontoados, "total_estimado": ct.total_estimado,
                        "colados_pct": ct.frac_suspeita}))
                if manda_quadro:
                    ultimo_quadro[0] = agora
                    _CONTAGEM_ESTADO["imagem_b64"] = _codificar_jpeg(frame_desenhado)

        try:
            ct = C.rodar(C.frames_do_video(fonte, limite=limite, inicio=inicio),
                         ao_vivo=ao_vivo)
        except _Cancelado:
            marcas = fechar_fila(contador_ref[0]) if contador_ref else []
            registrar_evento("contagem_ao_vivo_parada", video=video_nome, inicio=inicio,
                              rodada=rodada_id, n_marcas=len(marcas))
            with _CONTAGEM_LOCK:
                _CONTAGEM_ESTADO.update(status="parado", rodada=rodada_id,
                                         n_marcas=len(marcas))
            return
        resumo = {"status": "concluido", "total": ct.total, "conf": conf_usada,
                  "com_detector": com_detector,
                  # A estimativa de blob colado e muleta da BASELINE. Com o detector ela
                  # nao dispara (colados = 0 nas 6 reguas, REGISTRO.md 2026-08-18) e um
                  # cartao "+0 ovos amontoados" na tela e ruido. Autorizado em 22/08.
                  **({} if com_detector else
                     {"amontoados": ct.amontoados,
                      "blobs_amontoados": ct.blobs_amontoados,
                      "total_estimado": ct.total_estimado,
                      "colados_pct": ct.frac_suspeita}),
                  "n_frames": ct.frames, "n_ids": ct.proximo_id - 1}

        marcas = fechar_fila(ct)
        resumo["rodada"] = rodada_id
        resumo["n_marcas"] = len(marcas)
        registrar_evento("contagem_ao_vivo_concluida", video=video_nome, inicio=inicio,
                          total=ct.total, conf=conf_usada, n_frames=ct.frames,
                          rodada=rodada_id, n_marcas=len(marcas))
        with _CONTAGEM_LOCK:
            _CONTAGEM_ESTADO.update(resumo)
    except BaseException as e:
        # BaseException, nao Exception: contador.frames_do_video() usa sys.exit()
        # (SystemExit) quando nao consegue abrir o video -- sem isso a thread morria
        # em silencio e a tela de Contagem ao vivo ficava presa em "rodando" para
        # sempre (achado da revisao final).
        registrar_erro("contagem_ao_vivo", e)
        with _CONTAGEM_LOCK:
            _CONTAGEM_ESTADO = {"status": "erro", "mensagem": str(e)}


def _rota_api_contagem_iniciar(h, rota):
    corpo = h._corpo_json()
    with _CONTAGEM_LOCK:
        if _CONTAGEM_ESTADO.get("status") == "rodando":
            h._json({"erro": "ja ha uma contagem ao vivo em andamento"}, 400)
            return
        # Guarda que faltava, e e a causa raiz do bug de 2026-08-22: contar com um peso
        # sem limiar calibrado nao produz um numero pior, produz um numero SEM
        # SIGNIFICADO — e ele saia na tela com a mesma cara de um numero medido. Medido
        # nas 8 reguas com o mesmo peso: 0,05 (o padrao que vazava) conta +13,1%, 0,31
        # (o calibrado) conta +0,7%.
        peso_pedido = corpo.get("peso")
        if peso_pedido and peso_pedido != "baseline" and conf_do_peso(peso_pedido) is None:
            h._json({"erro": "este peso nunca foi calibrado, entao nao existe limiar de "
                              "confianca defensavel para ele. Va em Avaliacao e rode o "
                              "passo 1 (calibrar na validacao) e o passo 2 (medir contra "
                              "a regua) — o limiar fica gravado no peso e a contagem "
                              "passa a usa-lo sozinha."}, 400)
            return
        video_nome = corpo.get("video") or VIDEO_PADRAO
        upload = corpo.get("upload")
        inicio = int(corpo.get("frame_inicio", FRAME_RESERVA_TESTE))
        duracao_s = float(corpo.get("duracao_s", 20) or 0)
        # duracao <= 0 significa "processe o clipe inteiro" — frames_do_video() ja
        # trata limite=None assim. E o padrao de quem sobe um clipe: ele quer ver o
        # clipe todo contado, nao os primeiros 20 s dele.
        limite = max(1, round(duracao_s * C.FPS_PROC)) if duracao_s > 0 else None

        if upload:
            fonte = str(PASTA_UPLOADS / upload)
            if not Path(fonte).exists():
                h._json({"erro": f"upload {upload} nao encontrado"}, 400)
                return
            # Um clipe enviado comeca no proprio frame 0. Herdar o frame_inicio da
            # reserva (12528) faria cap.set() pular para depois do fim de um clipe de
            # 3 min (~5.400 frames): zero frame lido, contagem 0, tela vazia sem erro.
            # Era exatamente esse o sintoma de "upload nao funciona".
            inicio = 0
            video_nome_evento = None  # clipe externo: reserva de teste nao se aplica
        else:
            # Invariante 2.7: a Contagem ao Vivo so pode provar "o robo nunca viu
            # isso" dentro da reserva de teste. Fora dela a UI nem oferece o campo.
            if inicio < FRAME_RESERVA_TESTE:
                h._json({"erro": f"frame tem que estar na reserva de teste "
                                   f"(>= {FRAME_RESERVA_TESTE}) -- 0:00-7:00 e janela de"
                                   " treino, o modelo ja viu"}, 400)
                return
            fonte = video_nome
            video_nome_evento = video_nome

        _CONTAGEM_ESTADO.clear()
        _CONTAGEM_ESTADO.update(status="rodando", n_processados=0, total=0,
                                 amontoados=0, total_estimado=0, novos_ids=[])
        registrar_evento("contagem_ao_vivo_iniciada", video=video_nome_evento,
                          inicio=inicio, duracao_s=duracao_s, peso=corpo.get("peso"))
        fio = threading.Thread(target=_thread_contagem,
                                args=(fonte, video_nome_evento, inicio, limite, corpo.get("peso")),
                                daemon=True)
        fio.start()
    h._json({"ok": True})


def _rota_api_contagem_conferir(h, rota):
    """Confere o total de fluxo contra a regua por conservacao (avaliar.medir_fluxo).

    E a unica conferencia possivel do numero que a Contagem ao Vivo mostra. A tabela
    antiga comparava o fluxo do trecho com a densidade de um quadro — grandezas
    diferentes, nao media nada."""
    corpo = h._corpo_json()
    peso = corpo.get("peso") or None
    if peso and peso != "baseline" and conf_do_peso(peso) is None:
        h._json({"erro": "peso sem calibracao: calibre e meca na Avaliacao primeiro"}, 400)
        return
    with _INFERENCIA:
        conf = _carregar_peso(peso)
        linhas = A.medir_fluxo()
    if not linhas:
        h._json({"vazio": True, "mensagem": "sem regua no video padrao — crie reguas em "
                                              "Rotulagem > Regua"})
        return
    soma_v = sum(l["verdade"] for l in linhas)
    soma_f = sum(l["fluxo"] for l in linhas)
    erro = A.erro_assinado(soma_f, soma_v)
    registrar_evento("conferencia_fluxo", peso=peso, conf=conf, verdade=soma_v,
                      fluxo=soma_f, erro=erro, n_reguas=len(linhas))
    h._json({"linhas": linhas, "verdade_total": soma_v, "fluxo_total": soma_f,
             "erro_total": erro, "conf": conf})


def _rota_api_contagem_parar(h, rota):
    with _CONTAGEM_LOCK:
        if _CONTAGEM_ESTADO.get("status") == "rodando":
            _CONTAGEM_ESTADO["status"] = "parado"
    h._json({"ok": True})


def _rota_api_contagem_estado(h, rota):
    with _CONTAGEM_LOCK:
        h._json(dict(_CONTAGEM_ESTADO))


def _marcar_ovo(frame, cx, cy, id_ovo):
    """Marca no frame o ovo que recebeu `id_ovo`, no ponto exato que a contagem gravou.

    NAO redetecta nada. Rodar `detectar()` de novo aqui seria mais bonito e estaria
    errado: a tela tem que mostrar o que foi CONTADO, e uma segunda inferencia (outro
    peso carregado, outro limiar) pode devolver um centroide diferente ou nem devolver.
    O (cx, cy) vem de `historico_ids`.

    So a LINHA e desenhada, nao a janela de contagem. A janela tem altura `dy` MEDIDA
    naquele frame pelo phaseCorrelate, e `historico_ids` nao guarda o dy — desenhar a
    janela com o valor nominal seria mostrar uma medicao que nao foi a daquele frame.
    A linha basta para a leitura que importa: o ovo esta logo abaixo dela."""
    x, y, w, alt = C.ROI
    cv2.rectangle(frame, (x, y), (x + w, y + alt), (0, 255, 255), 2)
    cv2.line(frame, (x, C.LINHA_CONTAGEM), (x + w, C.LINHA_CONTAGEM), (0, 255, 0), 2)
    cx, cy = int(cx), int(cy)
    cv2.circle(frame, (cx, cy), 58, (0, 0, 255), 3)
    for dx, dy in ((1, 0), (0, 1)):
        cv2.line(frame, (cx - 100 * dx, cy - 100 * dy), (cx - 66 * dx, cy - 66 * dy),
                 (0, 0, 255), 3)
        cv2.line(frame, (cx + 66 * dx, cy + 66 * dy), (cx + 100 * dx, cy + 100 * dy),
                 (0, 0, 255), 3)
    for cor, esp in (((0, 0, 0), 7), ((255, 255, 255), 2)):
        cv2.putText(frame, f"#{id_ovo}", (cx + 66, cy - 66),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, cor, esp)
    return frame


def _rota_api_contagem_ovo(h, rota):
    """Acha o ovo #N da contagem atual e devolve o frame em que ele cruzou a linha.

    Busca em O(1) e sem estrutura de indice nenhuma, porque o ID NAO e um apelido: ele e
    o proprio numero de ordem do cruzamento (`contador.Contador.passo`), entao o ovo N
    esta em `historico_ids[N-1]`. O assert existe para o dia em que alguem mexer nisso —
    e a unica coisa que da sentido ao numero que aparece na tela.

    Isto tambem NAO reabre rastreamento (descartado em 01/08, perdia 52% dos ovos): nao
    ha associacao entre frames aqui. O ID mora num frame so, e este e o frame."""
    pedido = parse_qs(urlparse(h.path).query).get("id", [""])[0].strip()
    if not pedido.isdigit() or int(pedido) < 1:
        h._json({"erro": "informe o numero do ovo (o #N da tela), a partir de 1"}, 400)
        return
    n = int(pedido)
    with _CONTAGEM_LOCK:
        fonte, inicio = _CONTAGEM_IDS["fonte"], _CONTAGEM_IDS["inicio"]
        trilha = _CONTAGEM_IDS["ids"]
        anomalos = set(_CONTAGEM_IDS["anomalos"])
        contados = len(trilha)
        registro = trilha[n - 1] if n <= contados else None
    if fonte is None:
        h._json({"erro": "nenhuma contagem rodou nesta sessao do servidor — rode uma "
                          "contagem primeiro"}, 400)
        return
    if registro is None:
        h._json({"erro": f"a contagem atual tem {contados} ovos; nao existe #{n}"}, 400)
        return
    id_ovo, cx, cy, n_processado = registro.id, registro.cx, registro.cy, registro.frame
    assert id_ovo == n, ("historico_ids fora de ordem: o ID deixou de ser o indice do "
                          f"cruzamento (#{n} caiu no registro de #{id_ovo})")

    cap = cv2.VideoCapture(str(fonte))
    if not cap.isOpened():
        h._json({"erro": f"nao consegui reabrir {fonte}"}, 400)
        return
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_video = C.frame_no_video(n_processado, inicio, C.salto_de_fps(fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_video)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        h._json({"erro": f"nao consegui ler o frame {frame_video} de {fonte}"}, 400)
        return
    h._json({"id": id_ovo, "frame_video": frame_video, "frame_processado": n_processado,
             "tempo_s": round(frame_video / fps, 2), "x": round(cx), "y": round(cy),
             "contados": contados, "fonte": Path(fonte).name,
             # Atributos do canal de diagnostico. Vem do registro, nao de uma segunda
             # medicao — sao os valores que produziram (ou nao) a marca laranja.
             "conf": registro.conf, "saturacao": registro.saturacao,
             "amarelo": registro.amarelo, "marcado": id_ovo in anomalos,
             "imagem_b64": _codificar_jpeg(_marcar_ovo(frame, cx, cy, id_ovo))})


RECORTE_MARCA_PX = 220  # lado do recorte da miniatura: ovo de 135 px com folga p/ ver o entorno


def _rota_api_contagem_marcas(h, rota):
    """Folha de contato da fila de revisao: uma miniatura por marca.

    Abre o video UMA vez e le os frames em ordem crescente. Reabrir por marca custaria 100
    aberturas de um arquivo de 1,5 GB — o mesmo erro que _regua_no_trecho() cometia antes
    de ser removida em 22/08."""
    rodada = parse_qs(urlparse(h.path).query).get("rodada", [""])[0].strip()
    with _CONTAGEM_LOCK:
        rodada = rodada or _CONTAGEM_IDS["rodada"]
    rodada = rodada or ultima_rodada()
    marcas = ler_marcas(rodada) if rodada else []
    if not marcas:
        h._json({"vazio": True, "rodada": rodada,
                  "mensagem": "nenhuma marca ainda — rode uma contagem ate o fim"})
        return
    # A origem vem da MARCA, nunca do estado da contagem: assim a fila de uma rodada
    # antiga continua correta depois de outra contagem ter rodado por cima.
    fonte, inicio = marcas[0].get("fonte"), marcas[0].get("inicio", 0)
    if not fonte or not Path(fonte).exists():
        h._json({"rodada": rodada, "marcas": marcas, "sem_video": True})
        return

    cap = cv2.VideoCapture(str(fonte))
    if not cap.isOpened():
        h._json({"erro": f"nao consegui reabrir {fonte}"}, 400)
        return
    salto = C.salto_de_fps(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    saida, meio = [], RECORTE_MARCA_PX // 2
    for m in sorted(marcas, key=lambda m: m["frame"]):
        cap.set(cv2.CAP_PROP_POS_FRAMES, C.frame_no_video(m["frame"], inicio, salto))
        ok, frame = cap.read()
        if not ok:
            continue
        y0, x0 = max(0, m["y"] - meio), max(0, m["x"] - meio)
        recorte = frame[y0:m["y"] + meio, x0:m["x"] + meio]
        if recorte.size:
            saida.append({**m, "imagem_b64": _codificar_jpeg(recorte)})
    cap.release()
    saida.sort(key=lambda m: m["posicao"])
    h._json({"rodada": rodada, "marcas": saida})


def _rota_api_contagem_veredito(h, rota):
    """Grava o que o humano viu numa marca. E o unico dado rotulado sobre ovo quebrado
    que o projeto tem — e o que decide, depois, se vale treinar uma segunda classe."""
    corpo = h._corpo_json()
    veredito = corpo.get("veredito")
    if veredito not in ("quebrado", "normal", "nao_da_para_ver"):
        h._json({"erro": "veredito tem que ser quebrado, normal ou nao_da_para_ver"}, 400)
        return
    rodada, id_ovo = corpo.get("rodada"), corpo.get("id")
    if not rodada or not isinstance(id_ovo, int):
        h._json({"erro": "informe rodada e id"}, 400)
        return
    registrar_marcas(rodada, [{"id": id_ovo, "veredito": veredito}])
    registrar_evento("veredito_marca", rodada=rodada, id=id_ovo, veredito=veredito)
    contagem = {}
    for m in ler_marcas(rodada):
        contagem[m.get("veredito")] = contagem.get(m.get("veredito"), 0) + 1
    h._json({"ok": True, "contagem": contagem})


def _rota_api_contagem_upload(h, rota):
    n = int(h.headers.get("Content-Length", 0))
    if not n:
        h._json({"erro": "corpo vazio"}, 400)
        return
    PASTA_UPLOADS.mkdir(parents=True, exist_ok=True)
    nome = f"clipe_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}.mp4"
    with open(PASTA_UPLOADS / nome, "wb") as f:
        restante = n
        while restante > 0:
            pedaco = h.rfile.read(min(65536, restante))
            if not pedaco:
                break
            f.write(pedaco)
            restante -= len(pedaco)
    registrar_evento("clipe_recebido", nome=nome, bytes=n)
    h._json({"upload": nome})


def _rota_pagina_contagem(h, rota):
    h._responder(pagina_contagem_ao_vivo())


ROTAS_GET += [("/contagem-ao-vivo", _rota_pagina_contagem),
              ("/api/contagem/estado", _rota_api_contagem_estado),
              ("/api/contagem/ovo", _rota_api_contagem_ovo),
              ("/api/contagem/marcas", _rota_api_contagem_marcas),
              ("/api/reserva/estado", _rota_api_reserva_estado)]
ROTAS_POST += [
    ("/api/contagem/iniciar", _rota_api_contagem_iniciar),
    ("/api/contagem/conferir", _rota_api_contagem_conferir),
    ("/api/contagem/parar", _rota_api_contagem_parar),
    ("/api/contagem/upload", _rota_api_contagem_upload),
    ("/api/contagem/veredito", _rota_api_contagem_veredito),
    ("/api/reserva/cortar", _rota_api_reserva_cortar),
]


class _Servidor(http.server.ThreadingHTTPServer):
    # http.server liga allow_reuse_address por padrao. No Windows isso deixa um SEGUNDO
    # servidor "subir" na mesma porta sem erro nenhum — e quem responde continua sendo o
    # primeiro. O sintoma e cruel: voce edita o codigo, reinicia, recarrega o navegador e
    # ve a versao velha, sem nenhuma mensagem de erro em lugar nenhum. Foi exatamente
    # isso que aconteceu nesta maquina (um servidor das 04:51 respondendo por cima de um
    # das 12:04). Desligado: subir duas vezes agora falha alto, dizendo o que fazer.
    allow_reuse_address = False


def criar_servidor(porta=PORTA):
    return _Servidor(("localhost", porta), Handler)


def servir(porta=PORTA, abrir_navegador=True):
    _garantir_curva()
    try:
        servidor = criar_servidor(porta)
    except OSError:
        sys.exit(f"a porta {porta} ja esta ocupada — provavelmente por um Estudio que "
                 f"ficou aberto de antes.\nfeche a outra janela (Ctrl+C nela) ou rode "
                 f"com outra porta:  python estudio.py --porta {porta + 1}")
    porta_real = servidor.server_address[1]
    print(f"Estudio em http://localhost:{porta_real}  (Ctrl+C para parar)")
    if abrir_navegador:
        webbrowser.open(f"http://localhost:{porta_real}")
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        servidor.server_close()


# ---------------------------------------------------------------------------
# Autoteste
# ---------------------------------------------------------------------------

def _porta_livre(servidor):
    return servidor.server_address[1]


def _esperar_servidor(porta, tentativas=50):
    for _ in range(tentativas):
        try:
            with socket.create_connection(("localhost", porta), timeout=0.2):
                return True
        except OSError:
            threading.Event().wait(0.05)
    return False


def autoteste():
    import tempfile
    import urllib.request

    global PASTA_ESTUDIO, EVENTOS, TREINOS_JSONL, CURVA_LOTE, MARCAS_JSONL
    tmp = Path(tempfile.mkdtemp())
    PASTA_ESTUDIO, EVENTOS = tmp, tmp / "eventos.jsonl"
    TREINOS_JSONL, CURVA_LOTE = tmp / "treinos.jsonl", tmp / "curva_lote.csv"
    MARCAS_JSONL = tmp / "marcas.jsonl"

    # eventos.jsonl: grava e rele, mais recente primeiro
    registrar_evento("teste_a", n=1)
    registrar_evento("teste_b", n=2)
    lidos = ler_eventos()
    assert [e["evento"] for e in lidos] == ["teste_b", "teste_a"], lidos
    assert lidos[0]["n"] == 2

    # registrar_erro nunca falha em silencio: o traceback vai junto
    try:
        1 / 0
    except ZeroDivisionError as e:
        ev = registrar_erro("teste", e)
    assert ev["evento"] == "erro" and "ZeroDivisionError" in ev["traceback"], ev

    # curva: cria o cabecalho uma vez so, e ponto novo nunca reescreve o que ja estava.
    # A guarda que importa e essa — a curva e append-only, como o REGISTRO.md.
    assert _garantir_curva() is True
    assert _garantir_curva() is False, "curva foi recriada por cima de si mesma"
    adicionar_ponto_curva(5, "t1", 0.30, -0.5, 0, 1, origem="v2")
    adicionar_ponto_curva(9, "t2", 0.20, -0.3, 0, 1, origem="v2")
    curva = ler_curva()
    assert [p["treino_id"] for p in curva] == ["t1", "t2"], \
        f"ponto novo apagou ponto antigo da curva: {curva}"

    # treinos.jsonl: grava, rele, atualiza campo depois (calibracao/avaliacao chegam
    # em telas separadas do treino em si)
    registrar_treino({"id": "t1", "n_frames": 5, "erro_regua": None})
    atualizar_treino("t1", erro_regua=-0.008, conf_calibrada=0.3)
    t = ler_treinos()[0]
    assert t["erro_regua"] == -0.008 and t["conf_calibrada"] == 0.3, t

    # servidor de verdade, numa porta efemera: bate na API real, confere contra o
    # disco real do projeto (fora do tmp) — e o que o gate da Fase 0 pede.
    servidor = criar_servidor(0)
    porta = _porta_livre(servidor)
    fio = threading.Thread(target=servidor.serve_forever, daemon=True)
    fio.start()
    assert _esperar_servidor(porta), "servidor nao respondeu a tempo"
    try:
        with urllib.request.urlopen(f"http://localhost:{porta}/") as r:
            assert r.status == 200
            inicial = r.read().decode("utf-8")
        # A pagina e servida em UTF-8 e o texto tem acento; comparar em bytes ASCII
        # quebrava aqui sem nada estar errado de fato. Decodifica e confere o titulo
        # inteiro, mais a meta de viewport (sem ela o layout desanda no celular).
        assert "Estúdio do Contador de Ovos" in inicial, inicial[:300]
        assert 'name="viewport"' in inicial, "pagina sem meta viewport"

        # ------------------------------------------------------------------
        # Sintaxe do JavaScript de TODAS as telas.
        #
        # Existe por causa de um bug real: a tela de Rotulagem tinha um ${...} aninhado
        # dentro de outro template literal. Python nao ve nada de errado nisso (e so uma
        # string), o servidor responde 200 e o HTML chega inteiro — mas o navegador nao
        # consegue nem PARSEAR o <script>, entao NENHUMA funcao da pagina existe: a fila
        # fica em "carregando..." para sempre e nenhum botao responde. Foi assim que o
        # Estudio "abria e nao funcionava", sem um unico erro do lado do Python.
        #
        # Nenhum teste em Python pega isso. Quem parseia JavaScript e um motor de
        # JavaScript, entao o autoteste chama `node --check`.
        # ------------------------------------------------------------------
        import re as _re
        import subprocess

        tem_node = shutil.which("node") is not None
        if not tem_node:
            print("AVISO: node nao encontrado — a sintaxe do JS das telas NAO foi "
                  "verificada. Instale o Node para esta guarda valer.")
        for rota_tela, _ in _TELAS:
            with urllib.request.urlopen(f"http://localhost:{porta}{rota_tela}") as r:
                html_tela = r.read().decode("utf-8")
            assert "<main>" in html_tela, f"{rota_tela} nao devolveu pagina"
            if not tem_node:
                continue
            for js in _re.findall(r"<script>(.*?)</script>", html_tela, _re.S):
                arq_js = Path(tempfile.mkdtemp()) / "tela.mjs"
                arq_js.write_text(js, encoding="utf-8")
                p = subprocess.run(["node", "--check", str(arq_js)],
                                   capture_output=True, text=True)
                assert p.returncode == 0, \
                    f"JS invalido na tela {rota_tela}:\n{p.stderr}"

        # Roadmap: e uma tela SOBRE o ROADMAP.md, nao uma segunda copia dele. Se o
        # conteudo do arquivo parar de aparecer na pagina, alguem reescreveu o texto em
        # HTML e as duas copias vao divergir em silencio — o padrao que este projeto ja
        # repetiu quatro vezes.
        with urllib.request.urlopen(f"http://localhost:{porta}/roadmap") as r:
            roadmap_html = r.read().decode("utf-8")
        if ROADMAP_MD.exists():
            assert "O que fazer agora, em ordem" in roadmap_html, \
                "a pagina /roadmap nao esta renderizando o conteudo do ROADMAP.md"
            assert "<table>" in roadmap_html, "tabelas do markdown nao renderizaram"
            assert "réguas (verdade-terreno)" in roadmap_html, \
                "o carimbo de estado real sumiu do topo do Roadmap"

        # Fase 5: tutorial tem que existir e citar os numeros reais do projeto, nao
        # exemplo generico (Lei 3 do CLAUDE.md).
        with urllib.request.urlopen(f"http://localhost:{porta}/tutorial") as r:
            tutorial_html = r.read().decode("utf-8")
        for termo in ("0,045", "52%", "2,4%", str(FRAME_RESERVA_TESTE), "mAP50"):
            assert termo in tutorial_html, f"tutorial sem o numero/termo {termo!r}"

        with urllib.request.urlopen(f"http://localhost:{porta}/api/estado") as r:
            resp = json.loads(r.read())
        labels = R.PASTA_DATASET / "labels"
        esperado = len(list(labels.glob("*.txt"))) if labels.exists() else 0
        assert resp["dataset"]["n_frames"] == esperado, \
            f"estado da API ({resp['dataset']['n_frames']}) nao bate com o disco ({esperado})"

        registrar_evento("autoteste_ping", nota="verificacao fase 0")
        with urllib.request.urlopen(f"http://localhost:{porta}/api/estado") as r:
            resp2 = json.loads(r.read())
        assert any(e["evento"] == "autoteste_ping" for e in resp2["eventos_recentes"]), \
            "evento gravado nao apareceu relido pela API"

        # -----------------------------------------------------------------
        # FASE 1 — rotulagem pelo navegador. dataset/verdade isolados num tmp para
        # nao sujar o projeto real; usa frames de verdade de VIDEO_PADRAO porque nao
        # da para sintetizar um .mp4 rapido aqui (o servidor le video de disco).
        # -----------------------------------------------------------------
        tmp3 = Path(tempfile.mkdtemp())
        R_dataset_orig, R_regua_orig = R.PASTA_DATASET, R.PASTA_REGUA
        T_pasta_orig, T_lista_orig = T.PASTA, T.LISTA
        R.PASTA_DATASET, R.PASTA_REGUA = tmp3 / "dataset", tmp3 / "verdade"
        T.PASTA, T.LISTA = tmp3 / "dataset", tmp3 / "dataset" / "lote.txt"

        def _post(caminho, corpo):
            req = urllib.request.Request(
                f"http://localhost:{porta}{caminho}", method="POST",
                data=json.dumps(corpo).encode("utf-8"),
                headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                return json.loads(e.read())  # erros tambem respondem JSON (ex.: {"erro": ...})

        def _get(caminho):
            try:
                with urllib.request.urlopen(f"http://localhost:{porta}{caminho}") as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                return json.loads(e.read())  # igual ao _post: erro tambem responde JSON

        try:
            frames = T.preparar(VIDEO_PADRAO, 3, fim_janela=FRAME_RESERVA_TESTE)
            assert len(frames) == 3 and max(frames) < FRAME_RESERVA_TESTE

            fila = _get("/api/rotulagem/fila")
            assert fila["total_lote"] == 3
            assert {p["frame"] for p in fila["pendentes"]} == set(frames)

            # invariante 2.3.1: regua criada DEPOIS que o frame ja estava no lote
            # ainda assim tem que sumir da fila — nao so a escolha original filtra.
            alvo_regua_no_lote = frames[0]
            R.salvar_regua(R.caminho_regua(VIDEO_PADRAO, alvo_regua_no_lote, "x"),
                            [(500.0, 500.0)], VIDEO_PADRAO, alvo_regua_no_lote, "x")
            fila2 = _get("/api/rotulagem/fila")
            assert alvo_regua_no_lote not in {p["frame"] for p in fila2["pendentes"]}, \
                "frame que virou regua depois de estar no lote vazou para a fila"
            assert len(fila2["pendentes"]) == 2

            # rotular pelo navegador produz o MESMO rotulo que rotular.salvar_dataset()
            # chamado direto com os mesmos pontos — e o gate literal da Fase 1.
            alvo_dataset = frames[1]
            aberto = _post("/api/rotulagem/abrir",
                            {"video": VIDEO_PADRAO, "frame": alvo_dataset, "modo": "dataset",
                             "conf": 0.45})
            assert "erro" not in aberto, aberto
            depois_clique = _post("/api/rotulagem/clique", {"tipo": "esq", "x": 300.0, "y": 300.0})
            assert len(depois_clique["pontos"]) == len(aberto["pontos"]) + 1
            salvo = _post("/api/rotulagem/salvar", {})
            assert salvo["ok"]

            base = R._nome_base(VIDEO_PADRAO, alvo_dataset)
            rotulo_http = (R.PASTA_DATASET / "labels" / f"{base}.txt").read_text(encoding="utf-8")
            recorte_check = C.recortar(R.ler_frame(VIDEO_PADRAO, alvo_dataset), C.ROI)
            R.salvar_dataset("comparacao", [tuple(p) for p in depois_clique["pontos"]],
                              recorte_check)
            rotulo_direto = (R.PASTA_DATASET / "labels" / "comparacao.txt").read_text(
                encoding="utf-8")
            assert rotulo_http == rotulo_direto, \
                "rotulo salvo pelo navegador difere do salvo por chamada direta -- mesmos" \
                " pontos deviam dar o mesmo arquivo"
            assert (R.PASTA_DATASET / "images" / f"{base}.jpg").exists()

            # saldo sempre logado, corrigido ou nao (invariante 2.3.4)
            eventos_rotulo = [e for e in ler_eventos(200) if e["evento"] == "frame_rotulado"]
            assert eventos_rotulo and "saldo" in eventos_rotulo[0], \
                "saldo nao foi gravado no evento de frame rotulado"

            # guarda de zona no modo regua: fora do quadrado verde e recusado, dentro
            # e aceito — mesma Tela, mesma guarda do rotular.py de terminal.
            alvo_regua = FRAME_RESERVA_TESTE + 100
            aberto_r = _post("/api/rotulagem/abrir",
                              {"video": VIDEO_PADRAO, "frame": alvo_regua, "modo": "regua",
                               "contador": "autoteste"})
            assert aberto_r["n_pontos"] == 0
            fora = _post("/api/rotulagem/clique", {"tipo": "esq", "x": 0.0, "y": 0.0})
            assert fora["n_pontos"] == 0, "guarda de zona da regua aceitou clique fora do quadrado"
            w, h = C.ROI[2], C.ROI[3]
            dentro = _post("/api/rotulagem/clique", {"tipo": "esq", "x": w / 2, "y": h / 2})
            assert dentro["n_pontos"] == 1, "guarda de zona da regua recusou clique dentro do quadrado"
            salvo_r = _post("/api/rotulagem/salvar", {})
            assert salvo_r["ok"] and salvo_r["na_reserva_teste"] is True
            destino_regua = R.caminho_regua(VIDEO_PADRAO, alvo_regua, "autoteste")
            assert destino_regua.exists()
            assert len(R.ler_pontos(destino_regua)) == 1

            # -----------------------------------------------------------------
            # FASE 2 — plumbing do treino (sem YOLO real: mesmo precedente do
            # treino.py, cuja propria autoteste tambem nao chama treinar() —
            # muito lento pra rodar a cada `--autoteste`. O treino real de verdade
            # foi rodado manualmente nesta sessao e esta registrado no REGISTRO.md).
            # -----------------------------------------------------------------
            T_pesos_orig = T.PESOS_PADRAO
            T.PESOS_PADRAO = tmp3 / "runs" / "ovo" / "weights" / "best.pt"
            try:
                assert _ler_progresso_treino() == [], "sem results.csv, progresso tem que ser []"
                T.PESOS_PADRAO.parent.mkdir(parents=True)
                # cabecalho com espacos depois da virgula, como o ultralytics realmente
                # escreve — se _ler_progresso_treino() nao normalizar, as chaves nao batem.
                (T.PESOS_PADRAO.parents[1] / "results.csv").write_text(
                    "epoch,      time,  train/box_loss,   val/box_loss\n"
                    "1,1.1,0.9,0.95\n2,2.2,0.7,0.80\n", encoding="utf-8")
                progresso = _ler_progresso_treino()
                assert len(progresso) == 2 and progresso[0]["epoch"] == "1", progresso
                assert progresso[1]["train/box_loss"] == "0.7", progresso[1]

                preview = _preview_treino()
                assert preview is not None and preview["n_treino"] >= 1, preview
                assert preview["epocas_efetivas"] == T.epocas_efetivas(80, preview["n_treino"])
            finally:
                T.PESOS_PADRAO = T_pesos_orig

            # rejeita treino simultaneo — nao existe ORM/fila aqui, so um dict com lock
            with _TREINO_LOCK:
                _TREINO_ESTADO.clear()
                _TREINO_ESTADO.update(status="rodando", id="fake")
            resp_ocupado = _post("/api/treino/iniciar", {})
            assert "erro" in resp_ocupado, "treino simultaneo deveria ser recusado"
            with _TREINO_LOCK:
                _TREINO_ESTADO.clear()
                _TREINO_ESTADO.update(status="ocioso")

            # -----------------------------------------------------------------
            # FASE 3 — calibracao e avaliacao. _detectar_plato() com numero sintetico
            # (nao precisa de modelo real) e avaliacao contra regua isolada, comparando
            # com avaliar.medir() chamado direto — o gate literal da Fase 3.
            # -----------------------------------------------------------------
            plato_devia_achar = _detectar_plato(
                [{"conf": c / 100, "erro": 0.10} for c in range(10, 40)] +
                [{"conf": c / 100, "erro": 0.30} for c in range(40, 60)])
            assert plato_devia_achar is not None
            assert abs(plato_devia_achar["conf_min"] - 0.10) < 1e-9
            assert abs(plato_devia_achar["conf_max"] - 0.39) < 1e-9
            # A recomendacao e o CENTRO do plato, nunca a borda (mudanca de 23/08, medida:
            # borda dava 1,77 pp de dispersao entre tres pesos do mesmo lote, centro da
            # 0,41 pp). Sem este assert a regra volta a ser a borda em silencio, e o
            # sintoma seria um treino em cada tres reprovando sem explicacao.
            assert abs(plato_devia_achar["recomendado"] - 0.245) < 0.01, \
                f"a recomendacao saiu do centro do plato: {plato_devia_achar}"
            assert (plato_devia_achar["conf_min"] < plato_devia_achar["recomendado"]
                    < plato_devia_achar["conf_max"])

            sem_plato = _detectar_plato(
                [{"conf": c / 100, "erro": c * 1.0} for c in range(10, 40)])
            assert sem_plato is None, "curva estritamente crescente nao pode ter plato"

            A_dataset_orig, A_regua_orig = A.PASTA_DATASET, A.PASTA_REGUA
            # "sem regua" testado ISOLADO (pasta vazia de verdade): o fluxo ja criou
            # reguas mais acima neste mesmo teste, entao reaproveitar tmp3/verdade
            # aqui daria falso negativo.
            A.PASTA_DATASET, A.PASTA_REGUA = R.PASTA_DATASET, tmp3 / "verdade_vazia"
            sem_regua = _post("/api/avaliacao/medir", {"peso": None, "conf": 0.05})
            assert sem_regua.get("vazio") is True, sem_regua

            A.PASTA_REGUA = R.PASTA_REGUA
            try:
                regua_medicao = R.caminho_regua(VIDEO_PADRAO, alvo_regua, "medicao")
                R.salvar_regua(regua_medicao, [(700.0, 500.0)], VIDEO_PADRAO, alvo_regua, "medicao")
                direto = A.medir()
                assert direto, "regua criada mas avaliar.medir() nao achou nada"
                resp_medir = _post("/api/avaliacao/medir", {"peso": None, "conf": 0.05})
                assert not resp_medir.get("vazio")
                assert resp_medir["verdade_total"] == sum(l["verdade"] for l in direto)
                assert resp_medir["detectado_total"] == sum(l["detectado"] for l in direto)
                assert abs(resp_medir["erro_total"] -
                           A.erro_assinado(resp_medir["detectado_total"],
                                            resp_medir["verdade_total"])) < 1e-9, \
                    "erro exibido na UI difere do erro do avaliar.py com o mesmo peso e conf"

                curva_depois = ler_curva()
                assert any(p["origem"] == "v2" for p in curva_depois), \
                    "avaliacao nao adicionou ponto novo na curva"
            finally:
                A.PASTA_DATASET, A.PASTA_REGUA = A_dataset_orig, A_regua_orig

            # -----------------------------------------------------------------
            # FASE 4 — contagem ao vivo. Roda de verdade (baseline, rapido: 2 s de
            # video) sobre o VIDEO_PADRAO real — so le video, nao escreve em
            # dataset/verdade, entao nao precisa de isolamento em tmp.
            # -----------------------------------------------------------------
            fora_da_reserva = _post("/api/contagem/iniciar",
                                     {"frame_inicio": 0, "duracao_s": 2})
            assert "erro" in fora_da_reserva, \
                "contagem ao vivo fora da reserva deveria ser recusada"

            # Guarda de contagem simultanea. 2026-08-16 — este teste ANTES iniciava uma
            # contagem de 2 s e mandava a segunda logo atras, esperando ser recusado.
            # Virou corrida e esta maquina passou a perder: 10 frames processam em menos
            # tempo que um round-trip HTTP em localhost, entao a primeira ja estava
            # "concluido" quando a segunda chegava, e nao havia o que recusar. O teste
            # falhava sem que a guarda tivesse defeito nenhum.
            # Agora o estado "rodando" e posto na mao: e exatamente a condicao que a
            # guarda le, e o resultado nao depende da velocidade do computador.
            with _CONTAGEM_LOCK:
                _CONTAGEM_ESTADO.clear()
                _CONTAGEM_ESTADO["status"] = "rodando"
            resp_ocupada = _post("/api/contagem/iniciar",
                                  {"frame_inicio": FRAME_RESERVA_TESTE, "duracao_s": 2})
            assert "erro" in resp_ocupada, "contagem simultanea deveria ser recusada"
            with _CONTAGEM_LOCK:
                _CONTAGEM_ESTADO.clear()
                _CONTAGEM_ESTADO["status"] = "ocioso"

            resp_iniciar = _post("/api/contagem/iniciar",
                                  {"frame_inicio": FRAME_RESERVA_TESTE, "duracao_s": 2})
            assert resp_iniciar.get("ok"), resp_iniciar

            for _ in range(100):
                estado_vivo = _get("/api/contagem/estado")
                if estado_vivo["status"] != "rodando":
                    break
                threading.Event().wait(0.1)
            assert estado_vivo["status"] == "concluido", estado_vivo
            assert estado_vivo["total"] == estado_vivo["n_ids"], \
                "total tem que ser exatamente o numero de IDs atribuidos"
            # A estimativa de amontoado e SEMPRE um acrescimo, nunca uma reducao, e
            # nunca pode ser fundida no total cru — os dois numeros viajam separados.
            assert estado_vivo["amontoados"] >= 0
            assert (estado_vivo["total_estimado"]
                    == estado_vivo["total"] + estado_vivo["amontoados"])
            # Esta contagem foi na baseline (peso None), entao os campos de amontoado
            # existem. Com detector eles nao vem — a heuristica e muleta da baseline.
            assert estado_vivo["com_detector"] is False
            assert estado_vivo["conf"] is None, \
                "baseline nao usa limiar de confianca: tem que vir None, nunca um numero"

            # -----------------------------------------------------------------
            # A REGRA QUE ESTE PROJETO JA QUEBROU QUATRO VEZES: uma regra escrita em
            # dois lugares, e as copias divergindo em silencio. Aqui a regra e "qual
            # limiar de confianca a contagem usa".
            #
            # Ate 2026-08-22 a Contagem ao Vivo nao setava CONF_MINIMA — herdava o que
            # a tela anterior tivesse deixado na global. Medido nas 8 reguas com o
            # mesmo peso: 0,05 (o padrao do modulo) conta +13,1%, 0,31 (o calibrado)
            # conta +0,7%. O mesmo botao dava tres respostas.
            #
            # Este assert prova que passar pela Rotulagem (que carrega o detector com
            # CONF_PRE_ANOTACAO) nao contamina mais a contagem seguinte.
            C._MODELO, C.CONF_MINIMA = None, 0.9  # simula global suja de outra tela
            with _CONTAGEM_LOCK:
                _CONTAGEM_ESTADO.clear()
                _CONTAGEM_ESTADO["status"] = "ocioso"
            resp_sujo = _post("/api/contagem/iniciar",
                               {"frame_inicio": FRAME_RESERVA_TESTE, "duracao_s": 2})
            assert resp_sujo.get("ok"), resp_sujo
            for _ in range(100):
                estado_sujo = _get("/api/contagem/estado")
                if estado_sujo["status"] != "rodando":
                    break
                threading.Event().wait(0.1)
            assert estado_sujo["status"] == "concluido", estado_sujo
            assert estado_sujo["total"] == estado_vivo["total"], (
                "a contagem mudou de resultado por causa do estado deixado por outra "
                "tela — a conf voltou a ser do chamador em vez de ser do peso "
                f"({estado_sujo['total']} != {estado_vivo['total']})")

            # Peso treinado sem calibracao tem que ser RECUSADO, nao chutado.
            resp_sem_cal = _post("/api/contagem/iniciar",
                                  {"frame_inicio": FRAME_RESERVA_TESTE, "duracao_s": 2,
                                   "peso": "peso_que_nunca_foi_calibrado.pt"})
            assert "erro" in resp_sem_cal and "calibrad" in resp_sem_cal["erro"], \
                "peso sem conf_calibrada tinha que ser recusado com explicacao"

            # mesmo trecho, mesmo caminho direto (contador.rodar) -- e o proprio
            # caminho que a rota chama por baixo, entao bater confirma que a API nao
            # reimplementou nada.
            ct_direto = C.rodar(C.frames_do_video(
                VIDEO_PADRAO, limite=round(2 * C.FPS_PROC), inicio=FRAME_RESERVA_TESTE))
            assert ct_direto.total == estado_vivo["total"], \
                "contagem via navegador difere da mesma chamada direta a contador.rodar()"

            # -----------------------------------------------------------------
            # Achar o ovo pelo ID. O assert que vale nao e "a rota respondeu 200" — e
            # que o frame devolvido e MESMO aquele em que o ovo cruzou.
            #
            # Como se prova sem olhar a tela: roda-se detectar() no frame que a rota
            # aponta e exige-se uma deteccao no (x, y) que ela marcou. A esteira anda
            # 49,5 px por frame processado, e o ovo tem 135 px — errar UM frame
            # processado na conta ja tira o ovo do lugar por mais de um terco do
            # tamanho dele, e este teste falha. E a mesma familia de bug do frame_inicio
            # que vazava para o upload: sem erro nenhum, so o quadro errado na tela.
            # -----------------------------------------------------------------
            import numpy as np

            achado = _get("/api/contagem/ovo?id=1")
            assert "erro" not in achado, achado
            assert achado["id"] == 1 and achado["contados"] == estado_sujo["total"]
            cap_fps = cv2.VideoCapture(str(VIDEO_PADRAO))
            fps_v = cap_fps.get(cv2.CAP_PROP_FPS) or 30.0
            cap_fps.release()
            assert achado["frame_video"] == C.frame_no_video(
                achado["frame_processado"], FRAME_RESERVA_TESTE, C.salto_de_fps(fps_v))

            cap_ovo = cv2.VideoCapture(str(VIDEO_PADRAO))
            cap_ovo.set(cv2.CAP_PROP_POS_FRAMES, achado["frame_video"])
            ok_ovo, frame_ovo = cap_ovo.read()
            cap_ovo.release()
            assert ok_ovo
            perto = [(a.cx, a.cy) for a in C.detectar(frame_ovo)
                     if abs(a.cx - achado["x"]) <= 3 and abs(a.cy - achado["y"]) <= 3]
            assert perto, (
                f"a rota diz que o ovo #1 esta em ({achado['x']}, {achado['y']}) do "
                f"frame {achado['frame_video']}, mas detectar() nesse frame nao acha "
                "nada ali — a traducao frame processado -> frame do arquivo esta errada")

            # A imagem tem que ser o frame inteiro, marcado — nao um recorte.
            img_ovo = cv2.imdecode(
                np.frombuffer(base64.b64decode(achado["imagem_b64"]), np.uint8),
                cv2.IMREAD_COLOR)
            assert img_ovo.shape == frame_ovo.shape, img_ovo.shape

            # Fora da faixa e entrada invalida sao ERRO explicado, nunca imagem errada.
            assert "erro" in _get(f"/api/contagem/ovo?id={estado_sujo['total'] + 1}")
            assert "erro" in _get("/api/contagem/ovo?id=0")
            assert "erro" in _get("/api/contagem/ovo?id=abc")

            # -----------------------------------------------------------------
            # Fila de revisao. O que precisa ser provado: ela e um ORCAMENTO (nunca passa
            # do teto), aponta para ovos que existem, e o veredito humano SOBREVIVE —
            # marcas.jsonl e append-only, entao rever um ovo grava linha nova e quem le
            # tem que reduzir por (rodada, id). Se essa reducao quebrar, a revisao de
            # ontem reaparece em branco e o trabalho humano se perde em silencio.
            # -----------------------------------------------------------------
            fila = _get("/api/contagem/marcas")
            assert not fila.get("erro"), fila
            marcas = fila.get("marcas", [])
            assert marcas, "contagem real sem nenhuma marca — o canal nao rodou"
            assert len(marcas) <= C.FILA_ANOMALIAS, len(marcas)
            assert [m["posicao"] for m in marcas] == sorted(m["posicao"] for m in marcas)
            assert all(1 <= m["id"] <= estado_sujo["total"] for m in marcas)
            assert all(m["imagem_b64"] for m in marcas), "marca sem miniatura"
            assert all(m["motivo"] in C.SINAIS_ANOMALIA for m in marcas)

            alvo = marcas[0]["id"]
            v = _post("/api/contagem/veredito",
                       {"rodada": fila["rodada"], "id": alvo, "veredito": "quebrado"})
            assert v.get("ok"), v
            revistas = {m["id"]: m for m in ler_marcas(fila["rodada"])}
            assert revistas[alvo]["veredito"] == "quebrado", revistas[alvo]
            assert revistas[alvo]["motivo"] == marcas[0]["motivo"], \
                "o veredito apagou o resto da marca em vez de completa-la"
            assert "erro" in _post("/api/contagem/veredito",
                                    {"rodada": fila["rodada"], "id": alvo, "veredito": "sei la"})

            # -----------------------------------------------------------------
            # Clipe enviado pelo navegador tem que comecar no frame 0 dele.
            #
            # Guarda de regressao de um bug real: a rota herdava o frame_inicio do
            # formulario da reserva (12528) tambem para o upload. Num clipe de 3 min
            # (~5.400 frames) isso posiciona o leitor DEPOIS do fim do arquivo: zero
            # frame lido, contagem 0, tela vazia — e nenhum erro em lugar nenhum.
            # Era este o sintoma de "fiz upload e nao aconteceu nada".
            # -----------------------------------------------------------------
            tmp_clipe = Path(tempfile.mkdtemp()) / "clipinho.mp4"
            cap_o = cv2.VideoCapture(str(VIDEO_PADRAO))
            cap_o.set(cv2.CAP_PROP_POS_FRAMES, FRAME_RESERVA_TESTE)
            larg = int(cap_o.get(cv2.CAP_PROP_FRAME_WIDTH))
            alt = int(cap_o.get(cv2.CAP_PROP_FRAME_HEIGHT))
            esc = cv2.VideoWriter(str(tmp_clipe), cv2.VideoWriter_fourcc(*"mp4v"),
                                  cap_o.get(cv2.CAP_PROP_FPS) or 30.0, (larg, alt))
            for _ in range(40):  # muito menos que FRAME_RESERVA_TESTE, de proposito
                ok_f, frame_f = cap_o.read()
                if not ok_f:
                    break
                esc.write(frame_f)
            cap_o.release()
            esc.release()

            req_up = urllib.request.Request(
                f"http://localhost:{porta}/api/contagem/upload", method="POST",
                data=tmp_clipe.read_bytes(),
                headers={"Content-Type": "application/octet-stream"})
            with urllib.request.urlopen(req_up) as r:
                nome_up = json.loads(r.read())["upload"]

            resp_up = _post("/api/contagem/iniciar", {"upload": nome_up, "duracao_s": 0})
            assert resp_up.get("ok"), resp_up
            for _ in range(200):
                estado_up = _get("/api/contagem/estado")
                if estado_up["status"] != "rodando":
                    break
                threading.Event().wait(0.1)
            assert estado_up["status"] == "concluido", estado_up
            assert estado_up["n_frames"] > 0, \
                ("clipe enviado processou 0 frames — o frame inicial da reserva vazou "
                 "para o upload de novo")
            assert estado_up["total"] == estado_up["n_ids"]
            (PASTA_UPLOADS / nome_up).unlink(missing_ok=True)
        finally:
            R.PASTA_DATASET, R.PASTA_REGUA = R_dataset_orig, R_regua_orig
            T.PASTA, T.LISTA = T_pasta_orig, T_lista_orig
            C._MODELO = None
    finally:
        servidor.shutdown()
        servidor.server_close()

    print("autoteste ok — eventos, curva append-only, treinos,"
          " servidor real respondendo e estado batendo com o disco, rotulagem via"
          " navegador identica a chamada direta, regua fora da fila, guarda de zona,"
          " progresso de treino parseado, treino simultaneo recusado, deteccao de"
          " plato, avaliacao vazia sem regua e identica ao avaliar.py com regua,"
          " sintaxe do JS de todas as telas conferida com node --check,"
          " roadmap renderizado do ROADMAP.md com o estado real carimbado,"
          " conf herdada do PESO e nao da tela anterior (guarda do bug de 22/08),"
          " peso sem calibracao recusado em vez de chutado,"
          " clipe enviado processado desde o frame 0 dele,"
          " contagem ao vivo recusada fora da reserva, simultanea recusada, e"
          " identica a chamada direta de contador.rodar(),"
          " busca de ovo por ID caindo no frame certo do arquivo (conferida por"
          " detectar() no ponto marcado), fila de revisao dentro do orcamento e"
          " veredito humano sobrevivendo ao append-only")


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--porta", type=int, default=PORTA)
    p.add_argument("--nao-abrir", action="store_true")
    p.add_argument("--autoteste", action="store_true")
    a = p.parse_args()

    if a.autoteste:
        autoteste()
        sys.exit()

    servir(a.porta, abrir_navegador=not a.nao_abrir)
